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

import dspy
import mlflow

from common import EMAIL, HERE, HINT_LM, STATE, TASK_LM, ObservedInbox, refine_inbox

mlflow.set_tracking_uri(f"sqlite:///{HERE / 'mlflow.db'}")
mlflow.set_experiment("session-10")

dspy.configure(lm=TASK_LM)
mlflow.dspy.autolog()                     # the line that matters

dspy.configure_cache(enable_disk_cache=False, enable_memory_cache=False)
inbox = refine_inbox(inbox=ObservedInbox())
with dspy.context(lm=HINT_LM):
    pred = inbox(email=EMAIL)

trace = mlflow.get_trace(mlflow.get_last_active_trace_id())
spans = trace.data.spans
children: dict = {}
for span in spans:
    children.setdefault(span.parent_id, []).append(span)

lines = []


def show(span, depth: int = 0):
    milliseconds = (span.end_time_ns - span.start_time_ns) / 1e6
    usage = span.get_attribute("mlflow.chat.tokenUsage") or {}
    tokens = f"{usage.get('total_tokens', 0):>6,d} tokens" if usage else ""
    cost = span.get_attribute("mlflow.llm.cost")
    label = f"{'  ' * depth}{span.name}"
    lines.append(f"{label:44s} {span.span_type or '':11s} {milliseconds:>7.0f} ms {tokens}"
                 f"{'  cost ' + str(cost) if cost else ''}".rstrip())
    for child in sorted(children.get(span.span_id, []), key=lambda s: s.start_time_ns):
        show(child, depth + 1)


for root in children.get(None, []):
    show(root)

print("--- the trace of one email, as a tree ---")
print("\n".join(lines))

print("\n--- what the trace holds ---")
print(f"spans                 : {len(spans)}")
print(f"spans with tokens     : {sum(bool(s.get_attribute('mlflow.chat.tokenUsage')) for s in spans)}")
print(f"spans with a cost     : {sum(bool(s.get_attribute('mlflow.llm.cost')) for s in spans)}")
print(f"tokens for the trace  : {getattr(trace.info, 'token_usage', None)}")
print(f"DSPy's own count      : {pred.get_lm_usage()}")

STATE.mkdir(exist_ok=True)
(STATE / "trace-tree.txt").write_text("\n".join(lines) + "\n")
print(f"\nsaved the tree to {STATE.name}/trace-tree.txt")
print("to open the web page : mlflow ui --backend-store-uri sqlite:///mlflow.db")
