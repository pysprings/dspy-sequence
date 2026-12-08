# Session 10: Trackers - Production Observability
*DSPy Mastery Series - Month 10*

<style>pre { font-size: 0.9em; }</style>

## 1. Opening: Ask the Program What It Did

### Where We Are

![The full DSPy map: a Foundation band (LM, Examples, Signatures), a Core band (Adapters, Modules, Metrics), an Advanced band (Optimizers, Advanced Modules, Assertions), and a Production band (Trackers), connected top to bottom.](assets/images/dspy-architecture.png)

We are at the last box of the map, the Production band.

Session 6 gave us a metric. It scores the output of a program after
the run. Session 9 gave us a reward function. It scores one reply
inside the run. Both judge the output.

Today we record the work. A **tracker** is a tool that tells us what
a program did: which steps ran, what each step received and
returned, and what each step cost.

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
| `draft` | a predictor that writes the reply from the email, the category, and the passages | Session 8 |
| reward function | plain Python that scores one reply from 0.0 to 1.0, with a rule and a judge | Session 9 |
| judge | a predictor inside the reward function that answers two yes/no questions | Session 6 |
| `Refine` | a loop that runs `draft` up to three times and keeps the best reply | Session 9 |
| hint writer | a hidden predictor in `Refine` that writes a hint after a low reward | Session 9 |

A **predictor** is a step that calls the language model with a
prompt. The **task model**, `gpt-4.1-nano`, runs `triage`, `extract`,
and `draft`. The **larger model**, `gpt-4.1-mini`, is the judge and
writes the hints.

### What Session 9 could not see

Session 9 needed three facts about a run. DSPy returned none of
them, so the code used a workaround for each:

| Fact | The workaround in Session 9 | Its fault |
|---|---|---|
| the text of a hint | search the global call history for a phrase from the hint writer's instructions | it breaks when DSPy changes that phrase |
| the attempts for each email | replace the reward function with a recorder object after `Refine` is built | the swap must come after the build, because `Refine` reads the reward's source code |
| the cost | add up the `cost` field of every entry in the call history | it counts a cached call at full price, and it cannot split the cost by email |

By the end of today, all three are gone.

### What we want to observe

This diagram is the plan for the session. It shows the program, and
six numbered markers. Each marker is a place where we want to
observe the program.

![The grounded inbox with its Refine loop. An email goes to triage, extract, and search. Draft writes a reply. The reward function scores it with a rule and then the judge. On a low reward, the hint writer sends a hint back to draft. Six numbered markers show where this session observes the program: 1 at the model call of draft, 2 on every predictor, 3 at the loop, 4 at the output of search, 5 around the whole run, and 6 at the reply to the customer.](assets/images/observation-points.svg)

We take the markers in order. Each section adds one tool, and one
more marker becomes visible:

| Point | Where | What we want to see | The tool | Section |
|---|---|---|---|---|
| 1 | the model call of `draft` | the prompt and the raw reply | `dspy.inspect_history` | §2 |
| 2 | every predictor | the tokens and the cost of each call | `track_usage` | §3 |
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
  `output_tokens`, and its totals already include cached tokens.
- **An unknown cost is `None`.** It is not zero.
- **Every prompt changes.** The default adapter is `XMLAdapter`, so
  the text that `inspect_history` prints has a different format.
- **Some routes do not stream pieces.** The guide says that calls
  through LiteLLM's text and Responses routes can finish inside
  `streamify` with no pieces.

### How today's numbers were made

Three of today's scripts replay Session 9's model calls from the
DSPy cache. They make no new call, and their output in this deck is
real: `inspect-history.py`, `callback.py`, and `observe-search.py`.

Three scripts need new calls: `usage.py`, `stream.py`, and
`trace.py`. This deck was written on a machine with no network, so
their real output is not in it yet. `code/run-live.sh` runs all
three and saves the output. Each place that waits for output is
marked **Output pending**.

The logic of `usage.py` and `stream.py` was tested against a
stand-in model on the same machine. The stand-in returned fixed text
and fixed token counts. `trace.py` was not tested at all, because
MLflow was not installed.

## 2. Point 1: One Model Call

![The observation diagram with marker 1 ringed: the model call of draft. The other five markers are faint.](assets/images/observation-points-1.svg)

### What we do

We run the charged-twice email through the `Refine` program. Then we
read what went to the model and what came back.

DSPy keeps every model call of the process in one list. We call it
the **history**. `dspy.inspect_history(n)` prints the last n calls of
the history.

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

The full text of 20 calls does not fit a slide. `code/inspect-history.py`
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
| 2, 4, 8 | `draft`, three attempts | `ChainOfThought` writes `reasoning` first |
| 3, 7 | hint writer | it writes `discussion` first |
| 5, 6, 9, 10 | judge | it writes `verdict` |

Attempt 1 has no judge call after it. The reply told the customer to
email support, so the rule in the reward function returned 0.0
before the judge ran.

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

This is the exact text. Session 4 showed how an adapter turns a
signature into this format. Session 9 said that a hint arrives as
one more input field named `hint_`, and here it is.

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
- **The history has no names.** We worked out the predictor from the
  first output field. The history does not say which step made a
  call.

### What it still does not show

- **The cost.** The text has no token count.
- **The steps that are not model calls.** `search` ran, and the
  history has no entry for it.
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
a function, `dollars(usage)`, that multiplies the two:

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
off, so every call is a real call. The second run has the cache on,
so every call is a cache hit.

> **Output pending.** Run `code/run-live.sh`. Then paste the first
> two tables of `code/state/usage-output.txt` here.

The script then runs the six test emails with the cache off and
prints the tokens and the dollars for each.

> **Output pending.** Paste the third table of
> `code/state/usage-output.txt` here: tokens for each email, the mean
> cost of one email, the cost of 1,000 emails, and the share of the
> larger model.

### A cache hit has no usage

This part is tested. On a cache hit, `get_lm_usage()` returns an
empty dictionary. DSPy adds no usage for a call that it did not
make. The same holds in the call history:

```
--- the last call of the cached run, in the history ---
  usage : {}
  cost  : 0.0001364
```

The `cost` field keeps the price of the first, real call. Session
9's `spent()` added up that field. So it reported the cost of a run
with an empty cache, even when the run made no call at all.

Both figures are useful, and they answer different questions:

| Question | Read |
|---|---|
| What did this run cost me? | `get_lm_usage()`, which leaves out the cache hits |
| What does this run cost with an empty cache? | the `cost` field of the history |

In production the first question matters. A program that answers
the same email twice pays once.

### What it shows

- **One setting counts every call.** That includes the judge inside
  the reward function and the hidden hint writer.
- **Usage is split by model.** The larger model does the judging and
  the hint writing. Session 9 said that it makes about five of the
  calls for each email, at four times the price for each token.
- **A count needs a price.** DSPy 3.3.0 gives tokens. You supply the
  price table.

We delete `spent()`. That is the first of the three workarounds.

### What it still does not show

- **Which attempt used the tokens.** Usage is one total for each
  model. A reply that took three attempts and a reply that took one
  have the same shape.
- **What happened in the loop.** The count does not hold a reply, a
  reward, or a hint.

## 4. Point 3: The Loop

![The observation diagram with markers 1 and 2 plain and marker 3 ringed. Marker 3 points at the path from the reward function to the hint writer and back to draft.](assets/images/observation-points-3.svg)

### What we do

We record every attempt of the loop: the reply, the judge's
verdicts, and the hint.

A **callback** is an object with methods that DSPy calls when a step
starts and when it ends. DSPy sends these events:

| Methods | DSPy calls them around |
|---|---|
| `on_module_start`, `on_module_end` | every module, and every predictor is a module |
| `on_lm_start`, `on_lm_end` | every model call |
| `on_tool_start`, `on_tool_end` | every `dspy.Tool` |
| `on_adapter_format_start`, `on_adapter_parse_start`, and their ends | the adapter's two steps |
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
no search through the history.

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

### What the callback did not see

Look at the last attempt in each row. It has verdicts and no reward.

The reward function is plain Python. DSPy sends no event when it
runs, so the callback never receives the number that it returns. The
callback sees two things near it:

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
  and drops the rest. The charged-twice email sends 90 events.
- **Copy, do not change.** A handler receives the real inputs and
  outputs of the program. If it changes one, it changes the
  program's data. `InboxCallback` only reads them.

We delete the recorder and the history search. Those are the second
and third workarounds.

### What it still does not show

- **Plain Python.** The reward function sends no event, and neither
  does `search`. The record of the charged-twice email goes from
  `triage` to `draft` with nothing between them.

## 5. Point 4: The Search

![The observation diagram with markers 1 to 3 plain and marker 4 ringed. Marker 4 points at the context arrow from search to draft.](assets/images/observation-points-4.svg)

### What we do

We make the search visible. First we confirm the gap. Then we repair
it in two ways.

Session 8 gave this rule: an optimizer changes only predictors. The
same rule holds for observation: **DSPy reports only the steps that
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

- **Read the passages before you read the reply.** All three
  passages tell the reader to email support. Session 8 gave this
  advice, and Session 9 counted the redirects that follow. With the
  tool, the passages are on record for every email.
- **A wrapper makes plain Python visible.** The same repair works
  for any step that you write yourself.
- **A tool event comes before the result.** The record has the
  search even when a later step fails.

### What it still does not show

- **One view.** We now have text from the history, a token count, and
  a list of records. Each answers one question.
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

**This section is not tested.** MLflow was not installed when this
deck was written. The code follows the MLflow and DSPy documents.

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

### The output

`code/trace.py` reads the trace back and prints it as a tree: one
line for each span, with its type, its time, and its tokens.

> **Output pending.** Run `code/run-live.sh`. Then paste
> `code/state/trace-output.txt` here, and add a screenshot of the
> trace page.

### What to look for

Check each of these in the tree. We expect them from §4 and §5, and
the output will confirm or correct them:

- **The loop is a subtree.** Under `Refine` there is one `draft`
  span for each attempt, with the hint writer between them.
- **The judge is in the tree.** Its spans sit under `Refine`, because
  the reward function runs inside the loop. The reward function
  itself has no span.
- **The search is in the tree.** The `dspy.Tool` wrapper of §5 gives
  it a span. With the plain `GroundedInbox`, the tree has no search.
- **Each span has a time.** A real run shows where the seconds go.

### The gap: tokens with no cost

The MLflow issue tracker has an open report on this, issue #27961.
For a DSPy program, MLflow puts the token count on the span of a
module and the model name on the span of a model call. It computes a
cost only from a span that has both. So a DSPy trace shows tokens
and no cost.

`trace.py` prints the number of spans that have a cost. If the
number is 0, use the price table of §3.

The report also says that a cache hit is hard to tell from a real
call inside a callback. §3 showed the same difficulty in the
history.

### Traces during optimization

`autolog` does not trace an optimizer by default, because one
`compile` makes hundreds of calls. To trace it, pass
`log_traces_from_compile=True`.

### What it shows

- **One view replaces three.** A span holds the prompt of §2, the
  tokens of §3, and the place in the loop of §4.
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
| `StatusMessage` | a line of text that says what the program does now |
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
prints each item with the time since the start.

> **Output pending.** Run `code/run-live.sh`. Then paste the first
> block of `code/state/stream-output.txt` here.

Two things to check in the output:

- **The time of the first piece.** The customer starts to read
  then, not when the reply is complete.
- **The pieces do not have `[PRIORITY]`.** The listener follows the
  `reply` field of `draft`. Plain Python adds the prefix after
  `draft` ends. So the stream and the final reply differ.

### A cache hit has no pieces

The script runs the same program again with the cache on. This part
is tested. Here is a sketch of the stream, without the times:

```text
status  Searching the help center ...
status  Found 3 passages. Writing the reply ...
final   Prediction
pieces of the reply : 0
```

A cached call has no model to write the reply piece by piece. The
stream sends the status lines and then the whole prediction. Code
that reads a stream must handle a stream with no pieces.

### A retry loop has no pieces

The script then runs the `Refine` program with the cache off.

> **Output pending.** Paste the third block of
> `code/state/stream-output.txt` here.

In the test against the stand-in model, the stream of the `Refine`
program had status lines, no pieces, and then the final prediction.
The cause is in DSPy's code, so we expect the same from a real
model:

- `streamify` ties a listener to one predictor object. Here that
  object is `draft`.
- `Refine` makes a copy of the wrapped module for each attempt.
- The copies write the replies. No listener follows a copy.

This is a limit of the tools. It is also the correct behaviour. Look
at the charged-twice email in §4. Attempt 1 told the customer to
email support. The loop scored it 0.0 and threw it away. With a
stream, the customer reads that reply before the loop can judge it.
A program cannot take back a piece that it has sent.

So choose one for each step:

| You want | Then |
|---|---|
| the customer to read at once | stream the step, and check the reply before you ship: Session 9 §8 moved the hint into the prompt |
| the program to check the reply first | use the loop, and show status lines while the customer waits |

### What it shows

- **A stream is for the reader.** It changes when the customer sees
  the reply. It does not change the reply.
- **Status lines cost little.** Any tool or module can report that
  it has started.
- **Streaming and checking conflict.** A reply that the customer has
  read cannot be scored first.

## 8. What the Trackers Do Not Do

§2 to §7 added six ways to observe the program. This section lists
four limits.

### Limit 1: a tracker records a fault and does not stop it

The record of §4 shows that attempt 1 sent the customer back to
support. The record did not stop that reply. Session 9's loop did. A
tracker tells you about a fault after the fact. To prevent one, you
need a check inside the program.

### Limit 2: a tracker sees only what DSPy runs

DSPy reports modules, model calls, and tools. The reward function,
the `[PRIORITY]` prefix, and the plain retriever are Python that
DSPy does not run as a step. §5 repaired the retriever. The reward
function is still invisible, and its repair is an action item.

### Limit 3: a record holds customer data

The history, the callback's records, and an MLflow trace all hold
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

- **Don't read the cost from a cached run.** Decide first which
  question you ask: what this run cost, or what a run costs with an
  empty cache.
- **Don't change an input or an output in a handler.** The program
  uses the same objects.
- **Don't stream a step that a loop will check.** The customer reads
  the reply before the check.
- **Don't trace an optimizer by default.** One `compile` makes
  hundreds of calls.
- **Don't store what you would not show.** A record of an email is a
  copy of the email.

## 10. Session Wrap & Next Steps

### The diagram, with the tools

![The observation diagram with all six markers plain. The key names the tool for each point: 1 dspy.inspect_history, 2 track_usage, 3 a callback, 4 dspy.Tool and the callback, 5 MLflow tracing, 6 dspy.streamify.](assets/images/observation-points-tools.svg)

### Key Takeaways

1. **The prompt is one line away.** `dspy.inspect_history` prints
   the exact text of any call. Use the global history, because
   `Refine` copies the model.
2. **A cache hit has no usage.** `track_usage` counts the calls that
   DSPy made. The history's `cost` field counts what the calls cost
   the first time.
3. **A callback gives a call a name.** Ours matched Session 9's
   numbers, 2.5 attempts and 1.5 hints for each email, with no
   recorder and no search through the history.
4. **DSPy reports only the steps that it runs.** Plain Python is
   invisible until you wrap it. A `dspy.Tool` made the search a
   step, and it did not change the program.
5. **A loop stops the stream.** `Refine` copies the step that it
   wraps, so no piece reaches the listener. A program cannot take
   back a piece that it has sent.

### Preview of Session 11: Retrospective

Session 11 is the last session. We go back over the map, from the
first model call of Session 1 to today's trackers, and we ask what
we would build differently now.

One topic is ready. DSPy 3.5.0 changed the default adapter, the
usage fields, and the agent modules. Sessions 8, 9, and 10 are
pinned to 3.3.0. We will port the grounded inbox and measure what
changes.

### Action Items

1. Run `code/inspect-history.py`. Find call 3 in the full text of
   `dspy.inspect_history(n=10)`. Say which input field holds the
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
   Run the six test emails and report which emails pass the cap.
5. Run `code/trace.py` and open the trace page. Find the slowest
   span of the charged-twice email. Say which model made the call.
