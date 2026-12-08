"""Point 3 (§4): record the loop with a callback.

A callback is an object with methods that DSPy calls when a step starts and
when it ends. `InboxCallback` in common.py keeps one record for each email:
the triage labels, every draft, every judge verdict, and every hint.

Session 9 needed two workarounds for these facts. A Recorder replaced the
reward function to count attempts, and a search through the call history
found the hints. This script uses neither.

The script has three parts:
  1. the raw events of the charged-twice email, with no filter
  2. the record of the same email: its steps, and then its attempts
  3. the "what one email costs" table of Session 9 §6, for the Refine program
     with larger-model hints: six test emails, three runs
"""

import json
import textwrap

import dspy
from dspy.utils.callback import BaseCallback

from common import (EMAIL, HINT_LM, STATE, TASK_LM, InboxCallback, attempts_of, load_emails,
                    refine_inbox, wrapped)

class EventLog(BaseCallback):
    """Keeps one line for every event that DSPy sends, with no filter.

    It shows what a callback receives before InboxCallback picks the events
    that matter. A line is indented by the depth of the call it belongs to.
    """

    def __init__(self):
        self.lines: list[str] = []
        self.depth = 0

    def _start(self, kind: str, what: str):
        self.lines.append(f"{'  ' * self.depth}{kind}_start  {what}")
        self.depth += 1

    def _end(self, kind: str, what: str = ""):
        self.depth -= 1
        self.lines.append(f"{'  ' * self.depth}{kind}_end    {what}".rstrip())

    def on_module_start(self, call_id, instance, inputs):
        signature = getattr(getattr(instance, "signature", None), "__name__", "")
        self._start("on_module", type(instance).__name__ + (f" ({signature})" if signature else ""))

    def on_module_end(self, call_id, outputs, exception):
        fields = ", ".join(outputs.keys()) if isinstance(outputs, dspy.Prediction) else ""
        self._end("on_module", f"-> {fields}" if fields else "")

    def on_lm_start(self, call_id, instance, inputs):
        self._start("on_lm", instance.model.split("/")[-1])

    def on_lm_end(self, call_id, outputs, exception):
        self._end("on_lm")

    def on_adapter_format_start(self, call_id, instance, inputs):
        self._start("on_adapter_format", "")

    def on_adapter_format_end(self, call_id, outputs, exception):
        self._end("on_adapter_format")

    def on_adapter_parse_start(self, call_id, instance, inputs):
        self._start("on_adapter_parse", "")

    def on_adapter_parse_end(self, call_id, outputs, exception):
        self._end("on_adapter_parse")


# The two lines that matter. Every program in this process now reports to `tracker`.
tracker = InboxCallback()
log = EventLog()
dspy.configure(lm=TASK_LM, callbacks=[tracker, log])

inbox = refine_inbox()
with dspy.context(lm=HINT_LM):
    pred = inbox(email=EMAIL)

record = tracker.records[-1]

print("--- every event that DSPy sent for one email: the first 12 ---")
for line in log.lines[:12]:
    print(line.rstrip())
print(f"... {len(log.lines) - 12} more events, {len(log.lines)} in all\n")

print("--- the steps of one record, in the order they ran ---")
for step in record["steps"]:
    detail = json.dumps({key: value for key, value in step.items() if key != "step"})
    print(f"  {step['step']:7s} {detail if len(detail) <= 74 else detail[:70] + ' ...'}")

print("\n--- the same record, grouped by attempt ---")
print(f"email : {record['email']}")
for number, attempt in enumerate(attempts_of(record), 1):
    if attempt["reward"] is not None:
        seen = f"reward {attempt['reward']:.2f}"
    elif attempt["verdicts"]:
        seen = "judge " + "/".join("yes" if v else "no" for v in attempt["verdicts"])
    else:
        seen = "no judge call"
    print(wrapped(f"  attempt {number}  {seen:13s}  ", attempt["reply"]))
    if attempt["hint"]:
        print(wrapped("  hint: ", textwrap.shorten(attempt["hint"], 230, placeholder=" ...")))
print(wrapped("  sent  : ", pred.reply))

print("\n--- model calls for this email ---")
for model, count in record["calls"].items():
    print(f"  {model:32s} {count}")

print("\n--- test split: three runs, counted by the callback ---")
testset = load_emails("test")
RUNS = [0, 100, 200]          # the rollout_id each run starts from, as in Session 9
per_run = []
for start in RUNS:
    task_lm = TASK_LM.copy(rollout_id=start) if start else TASK_LM
    program = refine_inbox(task_lm)
    first = len(tracker.records)
    with dspy.context(lm=HINT_LM):
        for example in testset:
            program(email=example.email)
    per_run.append(tracker.records[first:])

n = len(testset)
print(f"{'run':>3s} {'attempts':>9s} {'hints':>6s} {'judge calls':>12s}")
totals = []
for number, records in enumerate(per_run, 1):
    steps = [step["step"] for r in records for step in r["steps"]]
    row = [steps.count("draft") / n, steps.count("hint") / n, steps.count("judge") / n]
    totals.append(row)
    print(f"{number:>3d} {row[0]:>9.1f} {row[1]:>6.1f} {row[2]:>12.1f}")
mean = [sum(column) / len(RUNS) for column in zip(*totals)]
print(f"{'mean':>4s}{mean[0]:>9.1f} {mean[1]:>6.1f} {mean[2]:>12.1f}")
print("Session 9 §6, measured with the Recorder and the history search:")
print(f"{'':>4s}{2.5:>9.1f} {1.5:>6.1f} {3.7:>12.1f}")

print("\n--- run 1, each email: what the callback saw of each attempt ---")
print(f"{'attempt 1':>13s} {'attempt 2':>13s} {'attempt 3':>13s} | email")
for r in per_run[0]:
    cells = []
    for attempt in attempts_of(r):
        if attempt["reward"] is not None:
            cells.append(f"reward {attempt['reward']:.2f}")
        elif attempt["verdicts"]:
            cells.append("judge " + "/".join("yes" if v else "no" for v in attempt["verdicts"]))
        else:
            cells.append("no judge call")
    cells += [""] * (3 - len(cells))
    print(" ".join(f"{cell:>13s}" for cell in cells) + f" | {r['email'][:40]}")

STATE.mkdir(exist_ok=True)
(STATE / "callback-records.json").write_text(json.dumps(per_run, indent=2))
print(f"\nsaved {sum(len(r) for r in per_run)} records to {STATE.name}/callback-records.json")

assert len(tracker.records) == 1 + len(RUNS) * n, "one record for each email"
assert all(r["steps"][0]["step"] == "triage" for r in tracker.records)
