"""Point 5 (§6): see the whole run as one trace, with MLflow.

A trace is a tree of timed steps for one run of a program. Each step is a
span. MLflow is an open-source tool that stores traces and shows them in a
web page. `mlflow.dspy.autolog()` registers a callback of MLflow's own, so
it receives the same events as the InboxCallback of §4.

This script needs one more package:

    pip install mlflow

It writes the traces to a SQLite file beside this script, so no server has
to run first. To look at the traces in a browser afterwards:

    mlflow ui --backend-store-uri sqlite:///mlflow.db

The script runs the charged-twice email through the observed inbox with the
Refine loop, cache off. It then reads the trace back and prints the tree.
"""

import logging
import os

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")    # MLflow prints a note for coding agents

import dspy
import mlflow

logging.getLogger("mlflow").setLevel(logging.WARNING)       # no progress lines in the output

from common import EMAIL, HERE, HINT_LM, STATE, TASK_LM, ObservedInbox, refine_inbox

mlflow.set_tracking_uri(f"sqlite:///{HERE / 'mlflow.db'}")
mlflow.set_experiment("session-10")

dspy.configure(lm=TASK_LM)
mlflow.dspy.autolog()                     # the line that matters

dspy.configure_cache(enable_disk_cache=False, enable_memory_cache=False)
inbox = refine_inbox(inbox=ObservedInbox())
with dspy.context(lm=HINT_LM):
    pred = inbox(email=EMAIL)

# MLflow writes a trace in the background. `flush=True` waits for the write.
trace = mlflow.get_trace(mlflow.get_last_active_trace_id(), flush=True)
spans = trace.data.spans
children: dict = {}
for span in spans:
    children.setdefault(span.parent_id, []).append(span)

lines = []


def detail(span) -> str:
    """What a span says about itself: the output fields of a module, or the model of a call."""
    signature = span.get_attribute("signature")
    if signature:
        return "-> " + signature.split("->")[-1].strip()
    model = span.get_attribute("mlflow.llm.model")
    return model.split("/")[-1] if model else ""


def show(span, depth: int = 0):
    if span.span_type == "PARSER":            # the adapter's format and parse steps: two for each call
        return
    milliseconds = (span.end_time_ns - span.start_time_ns) / 1e6
    usage = span.get_attribute("mlflow.chat.tokenUsage") or {}
    tokens = f"  {usage['total_tokens']:,d} tokens" if usage else ""
    label = f"{'  ' * depth}{span.name}"
    lines.append(f"{label:32s} {milliseconds:>6.0f} ms  {detail(span)}{tokens}".rstrip())
    for child in sorted(children.get(span.span_id, []), key=lambda s: s.start_time_ns):
        show(child, depth + 1)


for root in children.get(None, []):
    show(root)

print("--- the trace of one email, as a tree ---")
print("\n".join(lines))

print("\n--- what the trace holds ---")
print(f"spans                 : {len(spans)}, of which {sum(s.span_type == 'PARSER' for s in spans)} are adapter steps, not shown")
print(f"spans with tokens     : {sum(bool(s.get_attribute('mlflow.chat.tokenUsage')) for s in spans)}")
print(f"spans with a cost     : {sum(bool(s.get_attribute('mlflow.llm.cost')) for s in spans)}")
print(f"tokens for the trace  : {getattr(trace.info, 'token_usage', None)}")
own = {model.split("/")[-1]: usage["total_tokens"] for model, usage in pred.get_lm_usage().items()}
print(f"DSPy's own count      : {own}")

STATE.mkdir(exist_ok=True)
(STATE / "trace-tree.txt").write_text("\n".join(lines) + "\n")
print(f"\nsaved the tree to {STATE.name}/trace-tree.txt")
print("to open the web page : mlflow ui --backend-store-uri sqlite:///mlflow.db")
