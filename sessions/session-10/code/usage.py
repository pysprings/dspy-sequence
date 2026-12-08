"""Point 2 (§3): count the tokens of every model call.

`dspy.configure(track_usage=True)` makes DSPy add up the tokens of every
model call inside a program. `prediction.get_lm_usage()` returns the totals,
one entry for each model.

The script has three parts:
  1. one email with the cache off, so that every call is a real call
  2. the same email with the cache on, so that every call is a cache hit
  3. the six test emails with the cache off: tokens and dollars for each

Session 9 found its cost with `spent()`, which adds up the `cost` field of
the global call history. Parts 1 and 2 print both figures.
"""

import json

import dspy
from dspy.clients.base_lm import GLOBAL_HISTORY

from common import EMAIL, HINT_LM, PRICES, STATE, TASK_LM, dollars, load_emails, refine_inbox


def spent() -> float:
    """Session 9's workaround: add up the `cost` field of every history entry."""
    return sum((entry.get("cost") or 0.0) for entry in GLOBAL_HISTORY)


def show(usage: dict):
    """One row for each model: the tokens in, the tokens out, and the dollars."""
    print(f"  {'model':32s} {'tokens in':>10s} {'tokens out':>11s} {'dollars':>9s}")
    for model, tokens in usage.items():
        print(f"  {model:32s} {tokens['prompt_tokens']:>10,d} {tokens['completion_tokens']:>11,d} "
              f"{dollars({model: tokens}):>9.5f}")
    if not usage:
        print("  (no entries)")
    print(f"  {'total':32s} {'':>10s} {'':>11s} {dollars(usage):>9.5f}")


# The line that matters.
dspy.configure(lm=TASK_LM, track_usage=True)

inbox = refine_inbox()

print("--- the price table: dollars for one million tokens ---")
for name, (price_in, price_out) in PRICES.items():
    print(f"  {name:14s} in {price_in:.2f}   out {price_out:.2f}")

print("\n--- one email, cache off: every call is a real call ---")
dspy.configure_cache(enable_disk_cache=False, enable_memory_cache=False)
with dspy.context(lm=HINT_LM):
    live = inbox(email=EMAIL)
live_usage = live.get_lm_usage()
show(live_usage)
print(f"  Session 9's spent() for this run : {spent():.5f}")

print("\n--- the same email, cache on: every call is a cache hit ---")
dspy.configure_cache(enable_disk_cache=True, enable_memory_cache=True)
with dspy.context(lm=HINT_LM):
    inbox(email=EMAIL)                    # this run fills the cache if it is empty
    before = spent()
    cached = inbox(email=EMAIL)           # this run reads every call from the cache
cached_usage = cached.get_lm_usage()
show(cached_usage)
print(f"  Session 9's spent() for this run : {spent() - before:.5f}")

print("\n--- the last call of the cached run, in the history ---")
print(f"  usage : {GLOBAL_HISTORY[-1]['usage']}")
print(f"  cost  : {GLOBAL_HISTORY[-1]['cost']}")

print("\n--- the six test emails, cache off ---")
dspy.configure_cache(enable_disk_cache=False, enable_memory_cache=False)
testset = load_emails("test")
rows = []
print(f"  {'nano in':>8s} {'nano out':>9s} {'mini in':>8s} {'mini out':>9s} {'dollars':>9s} | email")
for example in testset:
    with dspy.context(lm=HINT_LM):
        usage = inbox(email=example.email).get_lm_usage()
    nano = usage.get(TASK_LM.model, {})
    mini = usage.get(HINT_LM.model, {})
    rows.append({"email": example.email, "usage": usage, "dollars": dollars(usage)})
    print(f"  {nano.get('prompt_tokens', 0):>8,d} {nano.get('completion_tokens', 0):>9,d} "
          f"{mini.get('prompt_tokens', 0):>8,d} {mini.get('completion_tokens', 0):>9,d} "
          f"{dollars(usage):>9.5f} | {example.email[:36]}")
mean = sum(row["dollars"] for row in rows) / len(rows)
print(f"mean for one email : ${mean:.5f}     for 1,000 emails : ${1000 * mean:.2f}")
share = sum(dollars({m: u}) for row in rows for m, u in row["usage"].items() if m == HINT_LM.model)
print(f"share of the larger model (judge and hints) : {100 * share / sum(row['dollars'] for row in rows):.0f}%")

STATE.mkdir(exist_ok=True)
(STATE / "usage.json").write_text(json.dumps(rows, indent=2, default=str))
print(f"\nsaved the usage of {len(rows)} emails to {STATE.name}/usage.json")

assert live_usage, "a real call reports its tokens"
assert not cached_usage, "a cache hit reports no tokens"
