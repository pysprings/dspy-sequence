"""Point 4 (§5): observe the search.

`search` is a retriever: a plain Python object. DSPy sends callback events
for modules, model calls, and tools. A plain object is none of these, so the
callback of §4 has no step for the search.

This script shows the gap and two repairs:
  1. read `prediction.context`, which the program already returns
  2. wrap the retriever in dspy.Tool, so that DSPy reports the step
"""

import dspy

from common import (EMAIL, HINT_LM, TASK_LM, GroundedInbox, InboxCallback, ObservedInbox,
                    refine_inbox, wrapped)

tracker = InboxCallback()
dspy.configure(lm=TASK_LM, callbacks=[tracker])


def step_names(record: dict) -> str:
    return ", ".join(step["step"] for step in record["steps"])


print("--- the grounded inbox: the steps that the callback saw ---")
plain = GroundedInbox()
before = plain(email=EMAIL)
print(step_names(tracker.records[-1]))
print(f"type of search : {type(plain.search).__module__}.{type(plain.search).__name__}")
print(f"is it a dspy.Module? {isinstance(plain.search, dspy.Module)}   a dspy.Tool? {isinstance(plain.search, dspy.Tool)}")

print("\n--- repair 1: the program returns the passages ---")
for number, passage in enumerate(before.context, 1):
    print(wrapped(f"  {number}. ", passage))

print("\n--- repair 2: wrap the retriever in dspy.Tool ---")
observed = ObservedInbox()
after = observed(email=EMAIL)
record = tracker.records[-1]
print(step_names(record))
search = next(step for step in record["steps"] if step["step"] == "search_help_center")
print(wrapped("  query    : ", search["inputs"]["query"]))
for number, passage in enumerate(search["outputs"], 1):
    print(f"  passage {number}: {passage[:68]} ...")

print("\n--- the wrapper does not change the program ---")
print(f"predictors before : {[name for name, _ in plain.named_predictors()]}")
print(f"predictors after  : {[name for name, _ in observed.named_predictors()]}")
print(f"same passages : {before.context == after.context}")
print(f"same reply    : {before.reply == after.reply}")

print("\n--- the observed inbox with the Refine loop ---")
looped = refine_inbox(inbox=ObservedInbox())
with dspy.context(lm=HINT_LM):
    looped(email=EMAIL)
print(wrapped("", step_names(tracker.records[-1])))

assert "search_help_center" not in step_names(tracker.records[0])
assert before.context == after.context and before.reply == after.reply
