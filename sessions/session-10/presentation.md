# Session 10: Trackers - Production Observability
*DSPy Mastery Series - Month 10*

<style>pre { font-size: 0.9em; }</style>

## 1. Opening: Ask the Program What It Did

### Where We Are

![The full DSPy map: a Foundation band (LM, Examples, Signatures), a Core band (Adapters, Modules, Metrics), an Advanced band (Optimizers, Advanced Modules, Assertions), and a Production band (Trackers), connected top to bottom.](assets/images/dspy-architecture.png)

We are at the last box of the map: Trackers, in the Production band.

Session 6 gave us a metric. It scores the output of a program after
the run. Session 9 gave us a reward function. It scores one reply
inside the run. Both score the output.

Today we record what the program did. A **tracker** is a tool that
reports which steps ran, what each step received and returned, and
what each step cost.

### The system so far

Planbook is a fictional project management product. Its customers
send email to a support address. Our program reads one such email and
writes the first reply. Session 8 named the program the **grounded
inbox**, because it reads a knowledge base before it writes. Session
9 put a retry loop, `dspy.Refine`, around the step that writes the
reply.

The program has these parts:

| Part | What it is | From |
|---|---|---|
| `triage` | a predictor that labels the email with a category and an urgency | Session 5 |
| `extract` | a predictor that writes a one-line ticket, for bug reports only | Session 5 |
| `search` | a retriever: plain Python that finds three knowledge base passages | Session 8 |
| `draft` | a predictor, of the kind `ChainOfThought`, that writes the reply from the email, the category, and the passages | Session 8 |
| reward function | plain Python that scores one reply from 0.0 to 1.0, with a rule and a judge | Session 9 |
| judge | a predictor inside the reward function that answers two yes/no questions; each answer is a **verdict** | Session 6 |
| `Refine` | a loop that runs `draft` up to three times and keeps the best reply | Session 9 |
| hint writer | a hidden predictor in `Refine` that writes a hint after a low reward | Session 9 |

A **predictor** is a step that calls the language model with a
prompt. The **task model**, `gpt-4.1-nano`, runs `triage`, `extract`,
and `draft`. The **larger model**, `gpt-4.1-mini`, runs the judge
and the hint writer.

A **redirect** is a reply that tells the customer to email support.
The customer has already done that. So the rule in the reward
function gives a redirect a reward of 0.0, and the judge does not
run.

Two more names come from earlier sessions:

- The **charged-twice email** is our main example: "I was charged
  twice for my March invoice. Please refund the duplicate."
- The **test emails** are six of our 36 emails. Sessions 7 to 9
  measured every program on them.

### What Session 9 could not see

Session 9 needed three facts about a run. DSPy returned none of
them, so the code used a workaround for each:

| Fact | The workaround in Session 9 | Its fault |
|---|---|---|
| the text of a hint | search DSPy's list of past model calls for a phrase from the hint writer's instructions | it breaks when DSPy changes that phrase |
| the attempts for each email | replace the reward function with a recorder object after `Refine` is built | the swap must come after the build, because `Refine` reads the reward's source code |
| the cost | a function, `spent()`, that adds up the `cost` field of every entry in the same list | it counts a cached call at full price, and it cannot split the cost by email |

Today's tools replace all three workarounds.

### What we want to observe

This diagram is the plan for the session. It shows the program and
six numbered markers. Each marker shows an **observation point**, a
place where we want to observe the program.

![The grounded inbox with its Refine loop. An email goes to triage, extract, and search. Draft writes a reply. The reward function scores it with a rule and then the judge. On a low reward, the hint writer sends a hint back to draft. Six numbered markers show where this session observes the program: 1 at the model call of draft, 2 on every predictor, 3 at the loop, 4 at the output of search, 5 around the whole run, and 6 at the reply to the customer.](assets/images/observation-points.svg)

We take the points in order. Each section adds one tool, and one
more point becomes visible:

| Point | Where | What we want to see | The tool | Section |
|---|---|---|---|---|
| 1 | the model call of `draft` | the prompt and the raw reply | `dspy.inspect_history` | §2 |
| 2 | every predictor | the tokens that each model uses, and their cost | `track_usage` | §3 |
| 3 | the `Refine` loop | each attempt, its reward, and its hint | a callback | §4 |
| 4 | the output of `search` | the passages that came back | `dspy.Tool` and the callback | §5 |
| 5 | the whole run | every step, in order, with its time | MLflow tracing | §6 |
| 6 | the reply to the customer | the reply as it forms, piece by piece | `dspy.streamify` | §7 |

Each section ends with what its tool still does not show. That gap
is the reason for the next point.

**Session Goals:**

- Read the prompt and the raw reply of any model call
- Count the tokens of one email, and turn them into dollars
- Write a callback that records every attempt, verdict, and hint
- Make a plain Python step visible to DSPy
- Read one run as a trace
- Stream a reply, and say why a retry loop stops the stream
- Name four things a tracker does not do

### Version notes

This session's code and numbers use DSPy 3.3.0, as Session 9 did:

```bash
pip install "dspy==3.3.0"
```

DSPy 3.5.0 is the current release. We did not run today's scripts on
it. Its upgrade guide and a report in MLflow's issue tracker describe
these changes for today's topic:

- **Usage has new field names.** 3.3.0 reports `prompt_tokens` and
  `completion_tokens`. 3.5.0 reports `input_tokens` and
  `output_tokens`. Its totals already include the tokens that the
  provider read from its own prompt cache.
- **An unknown cost is `None`.** It is not zero.
- **Every prompt changes.** The default adapter is `XMLAdapter`, so
  the text that `inspect_history` prints has a different format.
- **Some routes do not stream pieces.** DSPy can call a model
  through a library named LiteLLM. The guide says that LiteLLM's
  text and Responses routes can finish inside `streamify` with no
  pieces.

### How today's numbers were made

Today's scripts are of two kinds:

| Scripts | Model calls | Their numbers |
|---|---|---|
| `inspect-history.py`, `callback.py`, `observe-search.py` | none: they replay Session 9's calls from the DSPy cache | the same on every run, and the same as Session 9 |
| `usage.py`, `stream.py`, `trace.py` | real calls, with the cache off | different on every run, because each reply is a new sample |

So the charged-twice email takes three attempts in §2 and §4, which
replay Session 9. It takes two attempts in §6, which is a new run.

`code/run-live.sh` runs the second group and saves the output under
`code/state`. One run of all three makes about 100 model calls and
costs about 3 cents.

## 2. Point 1: One Model Call

![The observation diagram with marker 1 ringed: the model call of draft. The other five markers are faint.](assets/images/observation-points-1.svg)

### What we do

We run the charged-twice email through the `Refine` program. Then we
read what went to the model and what came back.

DSPy keeps every model call of the process in one list. We call it
the **global history**. `dspy.inspect_history(n)` prints the last n
calls of the global history.

### The code

```python
inbox = refine_inbox()                  # the grounded inbox with Refine around draft
with dspy.context(lm=HINT_LM):          # the larger model writes the hints
    pred = inbox(email=EMAIL)

dspy.inspect_history(n=20)
```

`refine_inbox()` is in `code/common.py`. It builds the program as
Session 9 did.

### The output

The global history holds ten calls, so `n=20` prints all of them.
The full text does not fit on a slide. `code/inspect-history.py`
sends the text to a buffer and prints one line for each call:

```
--- one line for each call in the history ---
call  characters  first output field
   1        1230  category
   2        2569  reasoning
   3       11416  discussion
   4        3643  reasoning
   5        1362  verdict
   6        1339  verdict
   7       12363  discussion
   8        3559  reasoning
   9        1367  verdict
  10        1345  verdict
```

One email made ten model calls. The first output field tells us
which predictor made each call:

| Calls | Predictor | How we know |
|---|---|---|
| 1 | `triage` | it writes `category` |
| 2, 4, 8 | `draft`, three attempts | `draft` is a `ChainOfThought`, which writes `reasoning` first |
| 3, 7 | hint writer | it writes `discussion` first |
| 5, 6, 9, 10 | judge | it writes `verdict` |

Attempt 1 has no judge call after it. The reply was a redirect, so
the rule in the reward function returned 0.0 before the judge ran.

Here is call 4, the second draft. The script cuts each line at 84
columns:

```
--- the second draft, as inspect_history prints it: the user message ---
[[ ## email ## ]]
I was charged twice for my March invoice. Please refund the duplicate.

[[ ## category ## ]]
billing

[[ ## context ## ]]
["Report a suspected duplicate charge to support@planbook.example and include bo ...

[[ ## hint_ ## ]]
The predict module made a mistake by redirecting the customer to email support a ...

--- the second draft: the response ---
[[ ## reasoning ## ]]
The customer has already contacted support regarding the duplicate charge, so th ...

[[ ## reply ## ]]
Thank you for reporting the duplicate charge. We are currently reviewing your ac ...

[[ ## completed ## ]]
```

This is the text that the model received and returned, with long
lines cut. Session 4 showed how an adapter turns a signature into
this format. Session 9 said that a hint arrives as one more input
field named `hint_`. The output shows that field.

### Where the calls are kept

```
--- where the calls are kept ---
the global history         : 10 calls
the task model's history   :  1 calls
the larger model's history :  6 calls
```

Each model object also has a history of its own, and
`lm.inspect_history()` prints it. The task model's history holds one
call, the `triage` call. The three drafts are missing. `Refine`
copies the model for each attempt, and each copy keeps its own
history.

Use `dspy.inspect_history`, which reads the global history. It holds
all ten calls.

### What it shows

- **The prompt is not hidden.** Any call of the process can be read
  in full, with one line of code.
- **The hint calls are long.** Calls 3 and 7 have more than 11,000
  characters each. They carry the source code of the module and of
  the reward function. A draft has about 3,000.
- **The global history has no names.** We worked out the predictor
  from the first output field. The global history does not say which
  step made a call.

### What it still does not show

- **The cost.** The text has no token count.
- **The steps that are not model calls.** `search` ran, and the
  global history has no entry for it.
- **The run.** The list is flat. Calls from two emails follow each
  other with no line between them.

## 3. Point 2: Every Model Call

![The observation diagram with marker 1 plain and marker 2 ringed. Marker 2 sits on each of the five predictors: triage, extract, draft, the judge, and the hint writer.](assets/images/observation-points-2.svg)

### What we do

We count the tokens that one email uses. **Usage** is the token
count of a model call: the tokens that went in and the tokens that
came out. With one setting, DSPy adds up the usage of every call
inside a program.

### The code

```python
dspy.configure(lm=TASK_LM, track_usage=True)       # the line that matters

inbox = refine_inbox()
with dspy.context(lm=HINT_LM):
    pred = inbox(email=EMAIL)

usage = pred.get_lm_usage()
```

`get_lm_usage()` returns a dictionary with one entry for each model:

```python
{"openrouter/openai/gpt-4.1-nano": {"prompt_tokens": ..., "completion_tokens": ..., ...},
 "openrouter/openai/gpt-4.1-mini": {"prompt_tokens": ..., "completion_tokens": ..., ...}}
```

A token count is not a cost. `code/common.py` has a price table and
a function, `dollars(usage)`, that multiplies the token counts by
the prices:

```python
PRICES = {                           # dollars for one million tokens: (input, output)
    "gpt-4.1-nano": (0.10, 0.40),
    "gpt-4.1-mini": (0.40, 1.60),
}
```

These are the list prices of the two models. Check them before you
rely on a figure.

### The output

`code/usage.py` runs the email twice. The first run has the cache
off, so every call is a real call:

```
--- one email, cache off: every call is a real call ---
  model                             tokens in  tokens out   dollars
  openrouter/openai/gpt-4.1-nano        1,335         251   0.00023
  openrouter/openai/gpt-4.1-mini        3,155         403   0.00191
  total                                                     0.00214
  Session 9's spent() for this run : 0.00214
```

One email cost about a fifth of a cent. The last line is from
`spent()`, Session 9's function that adds up the `cost` field of the
global history. It agrees with the price table, so the prices in
the table are right for this run.

The second run has the cache on, so every call is a cache hit:

```
--- the same email, cache on: every call is a cache hit ---
  model                             tokens in  tokens out   dollars
  (no entries)
  total                                                     0.00000
  Session 9's spent() for this run : 0.00360

--- the last call of the cached run, in the history ---
  usage : {}
  cost  : 0.0001364
```

### A cache hit has no usage

On a cache hit, `get_lm_usage()` returns an empty dictionary. DSPy
adds no usage for a call that it did not make.

The global history differs. Its `cost` field keeps the price of the
first, real call. `spent()` adds up that field. So it reports
$0.00360 for a run that made no call.

The cache holds the calls that Session 9 made for this email. That
run took three attempts and cost $0.00360.

Both figures are useful, and they answer different questions:

| Question | Read |
|---|---|
| What did this run cost me? | `get_lm_usage()`, which leaves out the cache hits |
| What does this run cost with an empty cache? | the `cost` field of the global history |

In production the first question matters. If the program answers
the same email twice, you pay for one run.

### The test result

The script then runs the six test emails with the cache off:

```
--- the six test emails, cache off ---
   nano in  nano out  mini in  mini out   dollars | email
     2,161       479    5,706       763   0.00391 | URGENT: the export button crashes th
     1,944       455    5,578       806   0.00390 | My card was declined but you still m
     1,261       260    2,631       281   0.00173 | I was charged twice for my March inv
     1,519       303    3,179       386   0.00216 | Minor thing: the settings page missp
     1,234       240    3,179       304   0.00198 | Could you add a CSV export option so
     1,246       246    3,135       333   0.00201 | Just wanted to say the new dashboard
mean for one email : $0.00261     for 1,000 emails : $2.61
share of the larger model (judge and hints) : 89%
```

The cost of one email ranges from $0.0017 to $0.0039. The two most
expensive emails used about twice the tokens of the others. The
count does not say how many attempts each email took. §4 shows how
to record every attempt.

The larger model takes 89% of the cost. The task model writes every
label and every reply, and it takes 11%. Session 9 said that a
reward function costs money on every email. This is the amount: the
judge and the hint writer cost eight times as much as the rest of
the program.

### The provider can report the cost

Our calls go through OpenRouter. With OpenRouter, each entry of the
usage also has a `cost` field:

```python
{"openrouter/openai/gpt-4.1-nano": {"prompt_tokens": 2161, "completion_tokens": 479,
                                    "total_tokens": 2640, "cost": 0.0004077, ...},
 "openrouter/openai/gpt-4.1-mini": {"prompt_tokens": 5706, "completion_tokens": 763,
                                    "total_tokens": 6469, "cost": 0.0035032, ...}}
```

That is the usage of the first test email. The two costs add up to
$0.00391, the figure that the price table gave. Read the `cost`
field when your provider sends it. Keep a price table for a provider
that sends only tokens.

### What it shows

- **One setting counts every call.** That includes the judge inside
  the reward function and the hidden hint writer.
- **Usage is split by model.** The larger model does the judging and
  the hint writing. Session 9 said that it makes about five calls
  for each email, at four times the price for each token.
- **A count needs a price.** DSPy adds up tokens. The dollars come
  from a price table or from the provider's own `cost` field.

We delete `spent()`, the cost workaround.

### What it still does not show

- **Which attempt used the tokens.** Usage is one total for each
  model. It does not say if a reply took one attempt or three.
- **What happened in the loop.** The count does not hold a reply, a
  reward, or a hint.

## 4. Point 3: The Loop

![The observation diagram with markers 1 and 2 plain and marker 3 ringed. Marker 3 points at the path from the reward function to the hint writer and back to draft.](assets/images/observation-points-3.svg)

### What we do

We record every attempt of the loop: the reply, the judge's
verdicts, and the hint.

A **callback** is an object with methods that DSPy calls when a step
starts and when it ends. Each call of such a method is an **event**,
and each method is a **handler**. DSPy sends these events:

| Handlers | DSPy calls them around |
|---|---|
| `on_module_start`, `on_module_end` | every module, and every predictor is a module |
| `on_lm_start`, `on_lm_end` | every model call |
| `on_tool_start`, `on_tool_end` | every `dspy.Tool` |
| `on_adapter_format_start`, `on_adapter_parse_start`, and the matching `_end` handlers | the adapter's two steps |
| `on_evaluate_start`, `on_evaluate_end` | every `dspy.Evaluate` run |

### The code

Two lines register a callback for every program in the process:

```python
tracker = InboxCallback()
dspy.configure(lm=TASK_LM, callbacks=[tracker])
```

`InboxCallback` is in `code/common.py`. It builds one record for
each email. Here is the part that names a step. DSPy passes the
module that is about to run, and the callback reads its signature:

```python
STEP_NAMES = {"TriageEmail": "triage", "ExtractTicket": "extract",
              "AssessReply": "judge", "OfferFeedback": "hint"}

def on_module_start(self, call_id, instance, inputs):
    record = self._record_for(call_id, inputs)
    signature = getattr(instance, "signature", None)
    name = STEP_NAMES.get(getattr(signature, "__name__", ""))
    if isinstance(instance, dspy.ChainOfThought):
        name = "draft"
    if name is None:
        return
    step = {"step": name}
    if name == "hint":               # the hint writer receives the reward as text
        step["reward"] = float(inputs["kwargs"]["reward_value"])
    self._open(call_id, record, step)
```

`OfferFeedback` is the signature of the hint writer. Session 9 found
the hint writer by a phrase in its prompt. A signature is a class
that we can import, so this check does not depend on the wording of
a prompt.

When the step ends, DSPy passes its output:

```python
def on_module_end(self, call_id, outputs, exception):
    ...
    if step["step"] == "draft":
        step.update(reply=outputs.reply)
    elif step["step"] == "judge":
        step.update(verdict=outputs.verdict)
    elif step["step"] == "hint":
        step.update(hint=" ".join(outputs.advice.values()))
```

Every event has a `call_id`. The callback uses it to match an end
with its start, and to find the email that a step belongs to.

### The output

`code/callback.py` runs the charged-twice email. The record holds
ten steps, in the order they ran:

```
--- the steps of one record, in the order they ran ---
  triage  {"category": "billing", "urgency": "high"}
  draft   {"reply": "Thank you for bringing this to our attention. Please email  ...
  hint    {"reward": 0.0, "hint": "The predict module made a mistake by redirect ...
  draft   {"reply": "Thank you for reporting the duplicate charge. We are curren ...
  judge   {"verdict": false}
  judge   {"verdict": true}
  hint    {"reward": 0.5, "hint": "Prior mistake scenario: None in this case sin ...
  draft   {"reply": "Thank you for bringing this to our attention. We have flagg ...
  judge   {"verdict": true}
  judge   {"verdict": true}
```

These are the ten calls of §2, and each one now has a name. The
same record, grouped by attempt:

```
--- the same record, grouped by attempt ---
email : I was charged twice for my March invoice. Please refund the duplicate.
  attempt 1  reward 0.00    Thank you for bringing this to our attention. Please
                            email support@planbook.example with your workspace name,
                            invoice number, charge date, and the last four digits of
                            your card, so we can investigate the duplicate charge
                            promptly.
  hint: The predict module made a mistake by redirecting the customer to email
        support again despite the customer having already contacted support via
        email. This mistake arises when the context leads it to rely on processes
        involving ...
  attempt 2  reward 0.50    Thank you for reporting the duplicate charge. We are
                            currently reviewing your account details and will
                            respond within two business days. Please rest assured
                            that we are working to resolve this as quickly as
                            possible.
  hint: Prior mistake scenario: None in this case since the reply did not redirect
        the customer to email support again, which is the key prior failure mode.
        Future advice: Continue avoiding any replies that ask the customer to reach
        ...
  attempt 3  judge yes/yes  Thank you for bringing this to our attention. We have
                            flagged your duplicate charge as high priority and will
                            review your account shortly. You can expect to hear back
                            within two business days with an update on your refund.
  sent  : [PRIORITY] Thank you for bringing this to our attention. We have flagged
          your duplicate charge as high priority and will review your account
          shortly. You can expect to hear back within two business days with an
          update on your refund.

--- model calls for this email ---
  openrouter/openai/gpt-4.1-nano   4
  openrouter/openai/gpt-4.1-mini   6
```

This is Session 9's output for the same email, with no recorder and
no search through the global history.

### The test result

Session 9 §6 measured what one email costs in calls. It used the
recorder and the history search. Here is the same measurement from
the callback's records: the `Refine` program with larger-model
hints, six test emails, three runs.

```
--- test split: three runs, counted by the callback ---
run  attempts  hints  judge calls
  1       2.5    1.5          3.7
  2       2.2    1.2          3.3
  3       2.8    1.8          4.0
mean      2.5    1.5          3.7
Session 9 §6, measured with the Recorder and the history search:
          2.5    1.5          3.7
```

The means are the same. The callback replaces both workarounds.

Here is run 1, with one row for each test email:

```
--- run 1, each email: what the callback saw of each attempt ---
    attempt 1     attempt 2     attempt 3 | email
  reward 0.00 judge yes/yes               | URGENT: the export button crashes the ap
  reward 0.00 judge yes/yes               | My card was declined but you still marke
  reward 0.00   reward 0.50 judge yes/yes | I was charged twice for my March invoice
  reward 0.50 judge yes/yes               | Minor thing: the settings page misspells
  reward 0.50   reward 0.00  judge yes/no | Could you add a CSV export option someda
  reward 0.00   reward 0.00   judge no/no | Just wanted to say the new dashboard lay
```

The last two emails did not reach a reward of 1.0 in three attempts.
`Refine` then keeps the reply with the highest reward.

### What the callback did not see

Look at the last attempt in each row. It has verdicts and no reward.

The reward function is plain Python. DSPy sends no event when it
runs, so the callback never receives the reward. The callback
receives two related values:

- **The judge's verdicts.** The judge is a predictor, so each of its
  calls is an event.
- **The reward of a failed attempt.** `Refine` gives the reward to
  the hint writer as an input, and the hint writer is a predictor.

The last attempt has no hint after it. So its reward reaches no
predictor, and the callback has only the verdicts.

The rule in the reward function is invisible in the same way. In
attempt 1 of the charged-twice email, the rule returned 0.0 and the
judge did not run. The record shows a draft and then a hint, with no
verdict between them. We know the reason only because we know the
code.

### What it shows

- **A callback gives each call a name and a place.** The record says
  which step ran, for which email, in which attempt.
- **The hidden predictor is not hidden from a callback.** The hint
  writer is a module. DSPy reports it like any other.
- **A callback records what you choose.** This one keeps ten steps
  and drops the rest. DSPy sends 90 events for the charged-twice
  email.
- **A handler must not change its inputs or outputs.** A handler
  receives the real inputs and outputs of the program. If it changes
  one, it changes the program's data. `InboxCallback` only reads
  them.

We delete the recorder and the history search. No workaround from
Session 9 remains.

### What it still does not show

- **Plain Python.** The reward function sends no event, and neither
  does `search`. The record of the charged-twice email goes from
  `triage` to `draft` with nothing between them.

## 5. Point 4: The Search

![The observation diagram with markers 1 to 3 plain and marker 4 ringed. Marker 4 points at the context arrow from search to draft.](assets/images/observation-points-4.svg)

### What we do

We make the search visible. First we confirm the gap. Then we repair
it in two ways.

Session 8 gave this rule: an optimizer changes only predictors. A
similar rule holds for observation: **DSPy reports only the steps that
it runs.** A callback receives events for modules, model calls, and
tools. `search` is none of these.

### The gap

`code/observe-search.py` runs the grounded inbox, with no loop, and
prints the steps that the callback saw:

```
--- the grounded inbox: the steps that the callback saw ---
triage, draft
type of search : dspy.retrievers.embeddings.Embeddings
is it a dspy.Module? False   a dspy.Tool? False
```

`search` ran between `triage` and `draft`. The callback did not see
it.

### Repair 1: read what the program returns

Session 8 wrote `forward` so that it returns the passages in a field
named `context`. So the passages are in the prediction:

```
--- repair 1: the program returns the passages ---
  1. Report a suspected duplicate charge to support@planbook.example and include
     both charge dates, amounts, and the last four digits of the card. Duplicate-
     charge reports are high urgency because money has already been taken, and
     billing support responds within two business days.
  2. Refunds are not issued automatically, including for unused seats. Email
     support@planbook.example with the workspace name, invoice number, charge date,
     and reason for the request; because payment has already been taken, support
     treats the request as high urgency and responds within two business days.
  3. Dispute an invoice by emailing support@planbook.example with the invoice
     number, disputed line item, and expected correction. Invoice disputes receive a
     response within two business days and are high urgency when payment has already
     been collected or is blocking service.
```

This repair is simple, and it has a limit. It needs the final
prediction. A run that fails after the search returns no prediction,
and the passages are lost.

### Repair 2: wrap the step in `dspy.Tool`

A `dspy.Tool` is a function that DSPy knows as a step. Session 8
gave tools to an agent. Here no agent is involved. We call the tool
from `forward` ourselves, and DSPy sends an event each time.

```python
class ObservedInbox(GroundedInbox):

    def __init__(self, k: int = 3):
        super().__init__(k)
        passages = self.search

        def search_help_center(query: str) -> list[str]:
            """Find the help center passages most like the query."""
            return passages(query).passages

        self.search = dspy.Tool(search_help_center)

    def forward(self, email):
        ...
        context = self.search(query=email)        # the only changed line
        ...
```

The callback already has the two handlers for a tool. They store the
name of the tool, its inputs, and its outputs:

```
--- repair 2: wrap the retriever in dspy.Tool ---
triage, search_help_center, draft
  query    : I was charged twice for my March invoice. Please refund the duplicate.
  passage 1: Report a suspected duplicate charge to support@planbook.example and  ...
  passage 2: Refunds are not issued automatically, including for unused seats. Em ...
  passage 3: Dispute an invoice by emailing support@planbook.example with the inv ...
```

The search is now a step in the record, with its query and its
passages.

### The wrapper does not change the program

```
--- the wrapper does not change the program ---
predictors before : ['triage', 'extract', 'draft.predict']
predictors after  : ['triage', 'extract', 'draft.predict']
same passages : True
same reply    : True
```

A tool is not a predictor. An optimizer sees the same three
predictors as before, and the program writes the same reply.

With the `Refine` loop around `draft`, the record of the
charged-twice email now has every step that DSPy can report:

```
--- the observed inbox with the Refine loop ---
triage, search_help_center, draft, hint, draft, judge, judge, hint, draft, judge,
judge
```

### What it shows

- **Read the passages before you read the reply.** Session 8 gave
  that rule. All three passages say to email support, and Session 9
  counted the redirects that such passages cause. With the tool, the
  passages are on record for every email.
- **A wrapper makes plain Python visible.** The same repair works
  for any step that you write yourself.
- **DSPy sends the tool event before the program returns.** The
  record has the search even when a later step fails.

### What it still does not show

- **One view.** We now have text from the global history, a token
  count, and a list of records. Each answers one question.
- **Time.** No tool so far says how long a step took.

## 6. Point 5: The Whole Run

![The observation diagram with markers 1 to 4 plain and marker 5 ringed. Marker 5 is on a dashed outline around the whole program.](assets/images/observation-points-5.svg)

### What we do

We look at one run as a whole.

A **trace** is a tree of timed steps for one run of a program. Each
step is a **span**. A span has a name, a start time, an end time, its
inputs, its outputs, and a parent. The tree shows which step called
which.

**MLflow** is an open-source tool that stores traces and shows them
in a web page. It runs on your own machine and needs no account.

The numbers in this section come from MLflow 3.18.0.

### The code

```python
import mlflow

mlflow.set_tracking_uri("sqlite:///mlflow.db")     # keep the traces in one local file
mlflow.set_experiment("session-10")

dspy.configure(lm=TASK_LM)
mlflow.dspy.autolog()                              # the line that matters

inbox = refine_inbox(inbox=ObservedInbox())
with dspy.context(lm=HINT_LM):
    pred = inbox(email=EMAIL)
```

`mlflow.dspy.autolog()` registers a callback of MLflow's own. It
receives the same events as our `InboxCallback`, and it writes a
span for each one. It also turns on `track_usage`.

To see the traces in a browser:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

The script reads the trace back with
`mlflow.get_trace(trace_id, flush=True)`. MLflow writes a trace in
the background. Without `flush=True`, the script asks for the trace
before the write has finished and receives nothing.

### The output

`code/trace.py` prints the trace as a tree: one line for each span,
with its time. A module's line shows its output fields. A model
call's line shows the model.

```
--- the trace of one email, as a tree ---
ObservedInbox.forward             12813 ms    4,554 tokens
  Predict.forward                  1325 ms  -> category, urgency
    LM.__call__                    1322 ms  gpt-4.1-nano
  Tool.search_help_center           825 ms
  Refine.forward                  10558 ms
    ChainOfThought.forward         1240 ms  -> reasoning, reply
      Predict.forward              1236 ms  -> reasoning, reply
        LM.__call__                1231 ms  gpt-4.1-nano
    Predict.forward                4154 ms  -> discussion, advice
      LM.__call__                  4141 ms  gpt-4.1-mini
    ChainOfThought.forward         2546 ms  -> reasoning, reply
      Predict.forward              2543 ms  -> reasoning, reply
        LM.__call__                2533 ms  gpt-4.1-nano
    Predict.forward                1618 ms  -> verdict
      LM.__call__                  1610 ms  gpt-4.1-mini
    Predict.forward                 979 ms  -> verdict
      LM.__call__                   971 ms  gpt-4.1-mini
```

This run is new, so its replies are new samples. The email took two
attempts here. The cached run of §4 took three.

### How to read the tree

- **The loop is a subtree.** Under `Refine.forward` there are two
  `ChainOfThought.forward` spans, one for each attempt. The hint
  writer is between them. It is the span that writes `discussion`
  and `advice`.
- **The judge is in the tree.** Its two spans write `verdict`. They
  sit under `Refine`, because the reward function runs inside the
  loop. The reward function itself has no span, as §4 predicted.
- **Attempt 1 has no judge span.** The rule returned 0.0 first. This
  is the pattern of §4.
- **The search is in the tree.** `Tool.search_help_center` took 825
  ms. The wrapper of §5 gives it a span. A plain retriever has none.
- **The loop takes most of the time.** The run took 12.8 seconds.
  The loop took 10.6 of them, and the hint writer alone took 4.2.
  That one call is a third of the customer's wait.

MLflow names every predictor `Predict.forward`. To tell `triage`
from the judge, read the output fields, or open the span in the web
page and read its inputs. Our callback of §4 gave each step its own
name.

### The gap: tokens with no cost

```
--- what the trace holds ---
spans                 : 29, of which 12 are adapter steps, not shown
spans with tokens     : 1
spans with a cost     : 0
tokens for the trace  : {'input_tokens': 3940, 'output_tokens': 614, 'total_tokens': 4554}
DSPy's own count      : {'gpt-4.1-nano': 1594, 'gpt-4.1-mini': 2960}
```

The trace has 29 spans. One of them has a token count: the root.
None has a cost.

The token count is correct. It is the total of DSPy's own count for
the two models: 1,594 and 2,960 make 4,554. MLflow reads it from
`get_lm_usage()`, the call of §3.

MLflow computes a cost from a span that has both a model name and a
token count. The root span has
the tokens and no model. Each `LM.__call__` span has the model and
no tokens. The MLflow issue tracker has an open report on this,
issue #27961.

So the trace shows where the time goes, and it does not show where
the money goes. For the money, use §3.

### Traces during optimization

`autolog` does not trace an optimizer by default, because one
`compile` makes hundreds of calls. To trace it, pass
`log_traces_from_compile=True`.

### What it shows

- **One view replaces three.** A trace holds the prompt of each
  call, the token total of the run, and the place of each call in
  the loop.
- **The tools share one mechanism.** MLflow's tracer is a callback.
  Any tracer that supports DSPy uses the events that §4 used.

### What it still does not show

- **Anything before the run ends.** A trace is a record of a
  finished run. The customer waits for the whole reply.

## 7. Point 6: The Reply As It Forms

![The observation diagram with markers 1 to 5 plain and marker 6 ringed. Marker 6 points at the reply to the customer.](assets/images/observation-points-6.svg)

### What we do

We show the reply while the model writes it. This is observation for
the customer, not for the developer.

`dspy.streamify` wraps a program. The wrapped program returns a
**stream** in place of a prediction. Three kinds of item come out of
the stream:

| Item | What it is |
|---|---|
| `StatusMessage` | a line of text that says what the program is doing |
| `StreamResponse` | a piece of one output field, as the model writes it |
| `Prediction` | the final result, which is the last item |

A `StreamListener` names the output field to follow. The field must
be a `str`.

### The code

```python
from dspy.streaming import StatusMessageProvider, StreamListener

class InboxStatus(StatusMessageProvider):
    def tool_start_status_message(self, instance, inputs):
        return "Searching the help center ..."

    def tool_end_status_message(self, outputs):
        return f"Found {len(outputs)} passages. Writing the reply ..."

stream = dspy.streamify(
    ObservedInbox(),
    stream_listeners=[StreamListener(signature_field_name="reply")],
    status_message_provider=InboxStatus(),
    async_streaming=False,
)

for item in stream(email=EMAIL):
    ...
```

The status messages come from the tool events of §5. We made the
search a `dspy.Tool` so that a callback could see it. A status line
for the customer is a second use of the same wrapper.

`async_streaming=False` gives a plain `for` loop. The default is an
async stream, which a web server uses.

### The output

`code/stream.py` runs the observed inbox with the cache off. It
prints each item with the time since the start:

```
--- the observed inbox, cache off ---
   4.76s  status  Searching the help center ...
   4.88s  status  Found 3 passages. Writing the reply ...
   5.82s  piece   'Thank you for bringing'
   5.93s  piece   ' this to our attention. Please'
   5.93s  piece   ' email support@'
   5.93s  piece   'planbook.example with the details'
   5.93s  piece   ' of the duplicate charge, including the'
   5.93s  piece   ' charge'
         ...     2 more pieces
   6.41s  final   Prediction
pieces of the reply : 8
first piece after   : 5.82s
the pieces, joined  : Thank you for bringing this to our attention. Please email
                      support@planbook.example with the details of the duplicate
                      charge, including the charge dates and amounts, so we can
                      investigate and respond promptly.
the final reply     : [PRIORITY] Thank you for bringing this to our attention.
                      Please email support@planbook.example with the details of the
                      duplicate charge, including the charge dates and amounts, so
                      we can investigate and respond promptly.
```

The first 4.76 seconds are the start of the process and the `triage`
call. Then the output shows four things:

- **The status lines come first.** The customer learns that the
  program is at work before the model writes a word.
- **A piece is several tokens.** The reply arrived in 8 pieces. The
  listener holds tokens back until it knows that they belong to the
  `reply` field.
- **The gain is small for a short reply.** The first piece arrived
  at 5.82 seconds and the whole reply at 6.41. The customer starts
  to read 0.6 seconds sooner. A long reply gains more.
- **The pieces do not have `[PRIORITY]`.** The listener follows the
  `reply` field of `draft`. Plain Python adds the prefix after
  `draft` ends. So the stream and the final reply differ.

This run has no loop, so no step checked the reply. The reply is a
redirect.

### A cache hit has no pieces

The script runs the same program again with the cache on:

```
--- the same program, cache on, second run ---
   0.01s  status  Searching the help center ...
   0.12s  status  Found 3 passages. Writing the reply ...
   0.13s  final   Prediction
pieces of the reply : 0
```

On a cache hit, DSPy returns the stored reply whole. No model
writes it piece by piece. The stream sends the status lines and
then the whole prediction. Code
that reads a stream must handle a stream with no pieces.

### A retry loop has no pieces

The script then runs the `Refine` program with the cache off:

```
--- the Refine program, cache off ---
   3.72s  status  Searching the help center ...
   3.83s  status  Found 3 passages. Writing the reply ...
  11.91s  final   Prediction
pieces of the reply : 0
the final reply     : [PRIORITY] Thank you for reaching out. Your duplicate charge
                      for March has been flagged, and our support team is working to
                      process your refund promptly. You should receive an update
                      within the next two business days. We appreciate your
                      patience.
```

The stream has two status lines, then eight seconds of nothing, then
the whole reply. No piece arrived. The cause is in DSPy's code:

- `streamify` ties a listener to one predictor object. Here that
  object is `draft`.
- `Refine` makes a copy of the wrapped module for each attempt.
- The copies write the replies. No listener follows a copy.

This is a limit of the tools. It is also the correct behavior.
Compare the two replies above. The stream with no loop showed the
customer a redirect. The loop sent a reply with no redirect, and it
took eight seconds to do so. With both a stream and a loop, the
customer reads the redirect before the loop can judge it. A program
cannot take back a piece that it has sent.

So choose one for each step:

| You want | Then |
|---|---|
| the customer to read at once | stream the step, and improve the prompt so that the first reply is good; Session 9 §8 did this when it moved the hint into the prompt |
| the program to check the reply first | use the loop, and show status lines while the customer waits |

### What it shows

- **A stream is for the customer.** It changes when the customer sees
  the reply. It does not change the reply.
- **Status lines cost little.** Any tool or module can report that
  it has started.
- **Streaming and checking conflict.** If the program streams a
  reply, the customer reads it before the program can score it.

## 8. What the Trackers Do Not Do

§2 to §7 added six ways to observe the program. This section lists
four limits.

### Limit 1: a tracker records a fault and does not stop it

The record of §4 shows that attempt 1 was a redirect. The record did
not stop that reply. Session 9's loop did. A tracker reports a fault
after it happens. To prevent one, you need a check inside the
program.

### Limit 2: a tracker sees only what DSPy runs

DSPy reports modules, model calls, and tools. The reward function,
the `[PRIORITY]` prefix, and the plain retriever are Python that
DSPy does not run as a step. §5 repaired the retriever. The reward
function is still invisible, and its repair is an action item.

### Limit 3: a record holds customer data

The global history, the callback's records, and an MLflow trace all hold
the full text of every email and every reply. Our emails are
fiction. Real ones contain names, invoices, and card details.

Decide these before you store a record: what to keep, where to keep
it, who can read it, and when to delete it.

### Limit 4: a tracker has a cost

- The global history grows with every call for the life of the
  process.
- A callback runs inside the program. A slow handler slows every
  step. When a handler fails, DSPy logs a warning and goes on, so a
  broken tracker can stay unnoticed.
- A trace store is one more service to run and to back up.

## 9. Best Practices

### Do

- **Start with `dspy.inspect_history`.** One line shows the exact
  prompt. Most faults are visible there.
- **Turn the cache off before you count tokens.** A cache hit
  reports no usage. Session 8 gave the same rule for time.
- **Name a step by its signature.** A signature is a class that you
  can import. A phrase in a prompt changes between versions.
- **Wrap the steps that you write.** A `dspy.Tool` around a
  retriever makes it a step in every record and every trace.
- **Keep one record for each request.** A count for each email
  answers more questions than a total for the process.
- **Check the tracker against a known number.** The callback gave
  the same 2.5 attempts for each email that Session 9 measured
  another way.

### Don't

- **Don't read a cost before you choose the question.** Use
  `get_lm_usage()` for what this run cost. Use the `cost` field of
  the global history for what a run costs with an empty cache.
- **Don't change an input or an output in a handler.** The program
  uses the same objects.
- **Don't stream a step that a loop will check.** The customer reads
  the reply before the check.
- **Don't turn on traces for an optimizer unless you need them.**
  One `compile` makes hundreds of calls.
- **Don't store customer text without rules for access and
  deletion.** A record holds the full email.

## 10. Session Wrap & Next Steps

### The diagram, with the tools

![The observation diagram with all six markers plain. The key names the tool for each point: 1 dspy.inspect_history, 2 track_usage, 3 a callback, 4 dspy.Tool and the callback, 5 MLflow tracing, 6 dspy.streamify.](assets/images/observation-points-tools.svg)

### Key Takeaways

1. **One line of code prints the prompt.** `dspy.inspect_history` prints
   the exact text of any call. Use the global history, because
   `Refine` copies the model.
2. **A cache hit has no usage.** `track_usage` counts the calls that
   DSPy made. The `cost` field of the global history counts what the
   calls cost the first time.
3. **A callback gives a call a name.** Ours matched Session 9's
   numbers, 2.5 attempts and 1.5 hints for each email, with no
   recorder and no search through the global history.
4. **DSPy reports only the steps that it runs.** Plain Python is
   invisible until you wrap it. A `dspy.Tool` made the search a
   step, and it did not change the program.
5. **A trace shows the time, and usage shows the money.** The hint
   writer took a third of a 12.8-second run. The larger model took
   89% of the cost. MLflow shows the first and not the second.
6. **A loop stops the stream.** `Refine` copies the step that it
   wraps, so no piece reaches the listener. A program cannot take
   back a piece that it has sent.

### Preview of Session 11: Retrospective

Session 11 is the last session. We go back over the map, from the
first model call of Session 1 to today's trackers, and we ask what
we would build differently now.

One topic is already set. DSPy 3.5.0 changed the default adapter, the
usage fields, and the agent modules. Sessions 8, 9, and 10 are
pinned to 3.3.0. We will port the grounded inbox and measure what
changes.

### Action Items

1. Run `code/inspect-history.py`. Find call 3 in the full text of
   `dspy.inspect_history(n=20)`. Say which input field holds the
   source code of the reward function.
2. Run `code/usage.py`. Report the dollars for one email with the
   cache off. Then report what `get_lm_usage()` returns for the same
   email with the cache on.
3. Make the reward visible. The callback sees the verdicts of the
   last attempt and not its reward. Find a way to put the reward of
   every attempt in the record. Say what you had to change, and
   check that the hints are the same as before.
4. Add a cap to `InboxCallback`. Count the model calls for each
   email, and print a warning when one email makes more than ten.
   Run the six test emails and report which emails exceed the cap.
5. Run `code/trace.py` and open the trace page with `mlflow ui`.
   Open the hint writer's span and read its inputs. Then change
   `ObservedInbox` to `GroundedInbox` in the script, run it again,
   and say which span is missing.
