"""Point 1 (§2): read one model call with dspy.inspect_history.

DSPy keeps every model call of the process in one list, the global history.
`dspy.inspect_history(n)` prints the last n calls: the prompt that went to the
model and the text that came back.

This script runs the charged-twice email through the Refine program. It then
prints one line for each call in the history, and one call in full: the
second draft, which received a hint.

Refine copies the model for each attempt, and each copy has a history of its
own. So the last lines compare the global history with the history of each
model object.
"""

import io
import re

import dspy
from dspy.clients.base_lm import GLOBAL_HISTORY

from common import EMAIL, HINT_LM, TASK_LM, refine_inbox

dspy.configure(lm=TASK_LM)

inbox = refine_inbox()
with dspy.context(lm=HINT_LM):
    pred = inbox(email=EMAIL)

# The one call that this section teaches. `file=` sends the text to a buffer
# so that this script can cut it up. Without it, the text goes to the screen.
buffer = io.StringIO()
dspy.inspect_history(n=20, file=buffer)

text = re.sub(r"\x1b\[[0-9;]*m", "", buffer.getvalue())        # remove the color codes
calls = [c.strip() for c in re.split(r"\n\[\d{4}-\d\d-\d\dT[\d:.]+\]\n", text) if c.strip()]

print("--- one line for each call in the history ---")
print(f"{'call':>4s}  {'characters':>10s}  first output field")
for number, call in enumerate(calls, 1):
    response = call.split("Response:")[-1]
    first_field = re.search(r"\[\[ ## (\w+) ## \]\]", response).group(1)
    print(f"{number:>4d}  {len(call):>10d}  {first_field}")


def shorten(block: str, width: int = 84) -> str:
    """Cut each line at `width` columns so that the block fits a slide."""
    return "\n".join(line if len(line) <= width else line[: width - 4] + " ..." for line in block.splitlines())


print("\n--- call 1 in full, as inspect_history prints it: the triage call ---")
print(shorten(calls[0]))

hinted = next(c for c in calls if "[[ ## hint_ ## ]]\n" in c.split("User message:")[-1]
              and "program_code" not in c)
user_message = hinted.split("User message:")[1].split("Respond with the corresponding")[0].strip()
response = hinted.split("Response:")[1].strip()

print("\n--- the second draft, as inspect_history prints it: the user message ---")
print(shorten(user_message))
print("\n--- the second draft: the response ---")
print(shorten(response))

print("\n--- where the calls are kept ---")
print(f"the global history         : {len(GLOBAL_HISTORY):>2d} calls")
print(f"the task model's history   : {len(TASK_LM.history):>2d} calls")
print(f"the larger model's history : {len(HINT_LM.history):>2d} calls")
