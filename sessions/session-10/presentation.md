# Session 10: Trackers - Production Observability
*DSPy Mastery Series - Month 10*

<style>pre { font-size: 0.9em; }</style>

## 1. Opening: Ask the Program What It Did

### Where We Are

![The full DSPy map: a Foundation band (LM, Examples, Signatures), a Core band (Adapters, Modules, Metrics), an Advanced band (Optimizers, Advanced Modules, Assertions), and a Production band (Trackers), connected top to bottom.](assets/images/dspy-architecture.png)

We are at the last box of the map: Trackers, in the Production band.

The earlier sessions built a program and made it better. Session 6
gave us a metric, which scores the output of a program after the
run. Session 7 gave the metric to an optimizer. Session 9 gave us a
reward function, which scores one reply inside the run. All of these
score the output.

Today we do something different. We record what the program did. A
**tracker** is a tool that reports which steps ran, what each step
received and returned, and what each step cost.

### The question for today

Start with the least that we can know about a run. An email goes in,
and a reply comes out:

```text
in  : I was charged twice for my March invoice. Please refund the duplicate.

out : [PRIORITY] Thank you for bringing this to our attention. We have flagged
      your duplicate charge as high priority and will review your account
      shortly. You can expect to hear back within two business days with an
      update on your refund.
```

From outside, this is all that we see. The reply is good. But these
two pieces of text do not answer the questions that an owner of the
program asks:

- How many times did the program call a model to write this reply?
- What did those calls cost?
- Was this the first reply that the program wrote, or the third?
- Which help center passages did the program read?
- How long did the customer wait?

Each answer is inside the run. Today we open the run, one layer at a
time. We start with a wide view of the program and move closer in
each section.

### The system so far

Planbook is a fictional project management product. Its customers
send email to a support address. Our program reads one such email
and writes the first reply. Session 8 named the program the
**grounded inbox**, because it reads a knowledge base before it
writes. Session 9 put a retry loop around the step that writes the
reply.

![Block diagram of the grounded inbox with its Refine loop. An email goes to three steps: triage, extract, and search. Search reads a knowledge base of 32 passages. Triage sends a category to draft and an urgency to the last step. Inside a dashed box named the Refine loop, draft writes a reply, the reward function scores it with a rule and then the judge, and on a low reward the hint writer sends a hint back to draft. After the loop, plain Python adds a PRIORITY prefix when the urgency is high. The result is the reply to the customer.](assets/images/grounded-inbox-refine.svg)

Read the diagram from left to right. The email goes to three
steps:

- `triage` labels the email with a category (billing, bug report, or
  feedback) and an urgency (low or high).
- `extract` runs for bug reports only. It writes a one-line ticket
  for the engineers.
- `search` finds the three knowledge base passages most like the
  email. The diagram calls them the `context`.

Then `draft` writes a reply of two or three sentences. It receives
the email, the category, and the three passages.

The dashed box is the loop from Session 9, `dspy.Refine`. The loop
does not send the first reply at once. It scores the reply first:

- The **reward function** gives the reply a score from 0.0 to 1.0.
  We call the score the **reward**. The function first applies a
  rule, and then it asks the **judge** two yes/no questions. Each
  answer of the judge is a **verdict**.
- When the reward is below 1.0, the **hint writer** reads the failed
  reply and writes a **hint**. `draft` then tries again with the
  hint. Each try is an **attempt**. The loop allows three.

After the loop, one line of plain Python adds `[PRIORITY]` when the
urgency is high.

The colors matter today. A green box is a **predictor**: a step that
calls the language model with a prompt. A gray box is plain Python.
The program has five predictors and three plain Python steps. We
will see that DSPy can report on the green boxes, and that the gray
boxes need help.

Two models do the work. The **task model**, `gpt-4.1-nano`, runs
`triage`, `extract`, and `draft`. The **larger model**,
`gpt-4.1-mini`, runs the judge and the hint writer.

### One email through the system

Now we move one step closer. Here is the email from the start of
this section, followed through the diagram. We call it the
**charged-twice email**, and we use it in every section today.

```text
email      I was charged twice for my March invoice. Please refund the duplicate.

triage     category: billing     urgency: high
extract    does not run, because the email is not a bug report
search     3 passages, and each one says to email support@planbook.example

attempt 1  draft   "... Please email support@planbook.example with ..."
           reward  0.0   the rule: the reply sends the customer back to support
           hint    "... should not redirect to contact support again ..."
attempt 2  draft   "... We are currently reviewing your account ..."
           reward  0.5   the judge: one yes and one no
           hint    "... include more specific details ..."
attempt 3  draft   "... We have flagged your duplicate charge ..."
           reward  1.0   the judge: two yeses

prefix     [PRIORITY], because the urgency is high
reply      the text at the start of this section
```

Attempt 1 shows the fault that Session 9 worked on. The customer has
already written to support, and the reply tells them to email
support. We call such a reply a **redirect**. The rule in the reward
function gives a redirect a reward of 0.0, and the judge does not
run.

Look at how much happened for one reply. The program made three
attempts and wrote two hints. Count the model calls: one for
`triage`, three for `draft`, two for the hint writer, and four for
the judge. That is ten calls for one email.

We wrote this sketch by hand for this slide. No single tool printed
it. That is the problem of today's session.

### What Session 9 could not see

Session 9 measured this loop. For that, it needed three facts about
each run. DSPy returns the final reply and none of these facts.

![The block diagram of the grounded inbox with three orange callouts below the Refine loop. The first points at the hint writer and asks: what did the hint say? The second points at the loop and asks: how many attempts did the loop make? The third points at the judge and asks: what did the model calls cost?](assets/images/grounded-inbox-unseen.svg)

Each callout is a question that Session 9 could not answer from the
result of a run. So Session 9 wrote a workaround for each one:

- **What did the hint say?** `Refine` does not return its hints. The
  code searched DSPy's list of past model calls for a phrase from
  the hint writer's instructions. This search breaks when DSPy
  changes that phrase.
- **How many attempts did the loop make?** `Refine` returns only the
  best reply. The code replaced the reward function with a recorder
  object that kept every reply it scored. The swap had to come after
  `Refine` was built, because `Refine` reads the source code of the
  reward function.
- **What did the model calls cost?** The code had a function,
  `spent()`, that added up the `cost` field of every entry in the
  same list of calls. It counts a cached call at full price, and it
  cannot split the cost by email.

All three workarounds read the inside of a run through a side door.
Today's tools replace all three.

### What we want to observe

Three questions are not enough. The list at the start of this
section had five, and a customer has one more: can I read the reply
while the program writes it?

This diagram is the plan for the session. It is the same program,
with six numbered markers. Each marker shows an **observation
point**, a place where we want to observe the program.

![The grounded inbox with its Refine loop. Six numbered markers show where this session observes the program: 1 at the model call of draft, 2 on every predictor, 3 at the loop, 4 at the output of search, 5 around the whole run, and 6 at the reply to the customer.](assets/images/observation-points.svg)

Session 9's three questions are here. The cost is point 2. The
attempts and the hints are point 3. The other points are new.

We take the points in order. Each section adds one tool, and one
more point becomes visible. The order goes from the simplest tool to
the most complete one. Point 1 needs one line of code and shows one
call. Point 5 needs a second package and shows the whole run.

### How each section works

Every section from §2 to §7 has the same six parts, and each part
moves closer than the last:

1. **The idea.** What we want to see, in plain words.
2. **What goes in.** The code that we run. The input is always the
   charged-twice email, unless the section says otherwise.
3. **What comes out.** The output of the script, as it is.
4. **A closer look.** One part of the output, explained line by
   line.
5. **What we now know.** What the tool added.
6. **What is still dark.** What the tool does not show. That gap is
   the reason for the next point.

**Session Goals:**

- Read the prompt and the raw reply of any model call
- Count the tokens of one email, and turn them into dollars
- Write a callback that records every attempt, verdict, and hint
- Make a plain Python step visible to DSPy
- Read one run as a trace
- Stream a reply, and say why a retry loop stops the stream
- Name four things a tracker does not do

All code and numbers use DSPy 3.3.0, as in Session 9.

## 2. Point 1: One Model Call

![The observation diagram with marker 1 ringed: the model call of draft. The other five markers are faint.](assets/images/observation-points-1.svg)

### The idea

We start with the smallest thing that a DSPy program does: one call
to a model. A predictor sends some text to the model, and the model
sends some text back.

In DSPy we do not write that text. We write a signature, and an
adapter turns the signature into a prompt. Session 4 covered this
step. So the first question about any run is: what text went to the
model, and what text came back?

DSPy keeps the answer. It stores every model call of the process in
one list, which we call the **global history**. One function,
`dspy.inspect_history(n)`, prints the last n calls of that list.

### What goes in

We run the charged-twice email through the program with the `Refine`
loop. Then we ask for the history.

```python
inbox = refine_inbox()                  # the grounded inbox with Refine around draft
with dspy.context(lm=HINT_LM):          # the larger model writes the hints
    pred = inbox(email=EMAIL)

dspy.inspect_history(n=20)
```

The first three lines are from Session 9. `refine_inbox()` is in
`code/common.py` and builds the program of the block diagram.
`EMAIL` is the charged-twice email. The `with` line makes the larger
model write the hints.

The last line is the only new one. It asks for the last 20 calls.
The global history holds ten, so it prints all ten.

One note on the run. This script makes no new model call. DSPy keeps
past calls in a cache, and the script reads back the ten calls that
Session 9 made for this email. So the run is the one in the sketch
of §1, with three attempts.

### What comes out

`inspect_history` prints the full text of each call. For ten calls,
that is about 40,000 characters, which does not fit on a slide. So
`code/inspect-history.py` first prints one line for each call: its
number, its length, and the first field that the model wrote.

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

This is the wide view. One email made ten model calls, as we counted
by hand in §1.

The history does not say which predictor made a call. We can work it
out from the first output field, because each predictor writes
different fields:

| Calls | Predictor | How we know |
|---|---|---|
| 1 | `triage` | it writes `category` |
| 2, 4, 8 | `draft`, three attempts | `draft` is a `ChainOfThought`, which writes `reasoning` first |
| 3, 7 | hint writer | it writes `discussion` first |
| 5, 6, 9, 10 | judge | it writes `verdict` |

Now the list matches the sketch of §1. Call 2 is attempt 1. No judge
call follows it, because the reply was a redirect and the rule
returned 0.0. Call 3 is the first hint. Call 4 is attempt 2, and
calls 5 and 6 are the judge's two verdicts on it. Call 7 is the
second hint. Call 8 is attempt 3, and calls 9 and 10 are its
verdicts.

### A closer look: the simplest call

Now we read one call in full. Call 1, the `triage` call, is the
shortest. First, here is what happens in any call:

![Block diagram of one model call. The signature and the inputs go to the adapter, which writes the prompt as a system message and a user message. The model reads both and writes a response as raw text. The adapter reads the fields from the response and returns the outputs. A bracket under the system message, the user message, and the response says that the global history keeps these three pieces of text for every call, and that dspy.inspect_history prints them.](assets/images/model-call.svg)

Read it from left to right. The adapter takes the signature and the
inputs, and it writes the prompt. The prompt has two parts, a system
message and a user message. The model reads both and writes a
response. The adapter then reads the output fields from the
response.

Our code sees only the two ends: the inputs and the outputs. The
three boxes over the bracket are the text in the middle. That text
is what the global history keeps, and what `inspect_history` prints.
The script cuts each line at 84 columns.

The first of the three is the **system message**. The
adapter writes it from the signature. It names the input fields and
the output fields, shows the format, and ends with the instructions:

```
System message:

Your input fields are:
1. `email` (str):
Your output fields are:
1. `category` (Literal['billing', 'bug_report', 'feedback']):
2. `urgency` (Literal['low', 'high']):
All interactions will be structured in the following way, with the appropriate v ...

[[ ## email ## ]]
{email}

[[ ## category ## ]]
{category}        # note: the value you produce must exactly match (no extra cha ...

[[ ## urgency ## ]]
{urgency}        # note: the value you produce must exactly match (no extra char ...

[[ ## completed ## ]]
In adhering to this structure, your objective is:
        Classify an incoming support email.
```

Compare this with the signature from Session 5. The two output
fields and their allowed values are the fields of `TriageEmail`. The
last line is its docstring.

The second part is the **user message**. It holds the input for this
call, which is our email:

```
User message:

[[ ## email ## ]]
I was charged twice for my March invoice. Please refund the duplicate.

Respond with the corresponding output fields, starting with the field `[[ ## cat ...
```

The third part is the **response**. This is the raw text that the
model wrote, before the adapter read the fields out of it:

```
Response:

[[ ## category ## ]]
'billing'

[[ ## urgency ## ]]
'high'

[[ ## completed ## ]]
```

So one call is three pieces of text: the instructions, the input,
and the output. The labels `billing` and `high` in the sketch of §1
came from this response.

### A closer look: a draft with a hint

Call 4 is more interesting. It is attempt 2 of `draft`, the first
attempt that received a hint. Here are its user message and its
response:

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

The user message has four input fields. Three of them are the
inputs of `draft` from the block diagram: the email, the category
from `triage`, and the context from `search`. The fourth, `hint_`,
is the hint. Session 9 said that `Refine` adds a hint to the next
attempt as one more input field. Here we see the field in the
prompt.

The response has two fields. `ChainOfThought` asks the model for its
`reasoning` first and the `reply` second. The reasoning starts with
the content of the hint: the customer has already contacted support.

This answers the first callout of §1. The text of the hint is in the
prompt of the next attempt, and one line of code prints it.

### Where the calls are kept

One detail can waste an hour. Each model object also has a history
of its own, and `lm.inspect_history()` prints that one. The script
counts the calls in each:

```
--- where the calls are kept ---
the global history         : 10 calls
the task model's history   :  1 calls
the larger model's history :  6 calls
```

The task model ran `triage` and three drafts, which is four calls.
Its own history holds one, the `triage` call. The three drafts are
missing. The reason is in `Refine`: it copies the model for each
attempt, and each copy keeps its own history.

So use `dspy.inspect_history`, with `dspy.` in front. It reads the
global history, which holds all ten calls.

### What we now know

- **The prompt is not hidden.** DSPy writes the prompt for us, and
  one line of code prints it. Any call of the process can be read in
  full.
- **A call is three pieces of text.** The system message comes from
  the signature. The user message holds the inputs. The response is
  the model's raw output.
- **The hint calls are long.** Calls 3 and 7 have more than 11,000
  characters each. They carry the source code of the module and of
  the reward function. A draft has about 3,000.

### What is still dark

We can now read any call. Three things are missing:

- **The cost.** The text has no token count. We know that call 3 is
  long, and we do not know its price.
- **The names.** We worked out the predictor from the first output
  field. The global history does not say which step made a call.
- **The steps that are not model calls.** `search` ran, and the
  global history has no entry for it.

The next point takes the first of these.

## 3. Point 2: Every Model Call

![The observation diagram with marker 1 plain and marker 2 ringed. Marker 2 sits on each of the five predictors: triage, extract, draft, the judge, and the hint writer.](assets/images/observation-points-2.svg)

### The idea

§2 showed the text of ten calls. Now we want their size and their
price.

A model provider does not bill for a call. It bills for **tokens**,
the pieces of text that a model reads and writes. A long prompt
costs more than a short one, and output tokens cost more than input
tokens. So the cost of one email depends on what each of its ten
calls sent and received.

**Usage** is the token count of a model call: the tokens that went
in and the tokens that came out. A provider returns the usage
with each response. DSPy can add up the usage of all the calls
inside a program. We only have to ask.

This is the third callout of §1: what did the model calls cost?

### What goes in

The program and the email are the same as in §2. One setting is new:

```python
dspy.configure(lm=TASK_LM, track_usage=True)       # the line that matters

inbox = refine_inbox()
with dspy.context(lm=HINT_LM):
    pred = inbox(email=EMAIL)

usage = pred.get_lm_usage()
```

`track_usage=True` tells DSPy to keep the usage of every call. The
total then travels with the result: `pred` is the prediction that
the program returns, and `pred.get_lm_usage()` reads the total from
it.

One more thing matters for this run: the cache. The **cache** is
DSPy's store of past model calls. When a program sends a prompt that
the cache holds, DSPy returns the stored output and calls no model.
A call that DSPy does not make has no usage. So the script turns the
cache off, and every call in this run is a real call. The replies
are new samples, and the numbers differ a little on every run.

### What comes out

`get_lm_usage()` returns a dictionary with one entry for each model.
For the charged-twice email it looks like this, with the smaller
fields left out:

```python
{"openrouter/openai/gpt-4.1-nano": {"prompt_tokens": 1335, "completion_tokens": 251, ...},
 "openrouter/openai/gpt-4.1-mini": {"prompt_tokens": 3155, "completion_tokens": 403, ...}}
```

`prompt_tokens` are the tokens that went in. `completion_tokens` are
the tokens that came out. The task model read 1,335 tokens and wrote
251, over all of its calls for this email. The larger model read
3,155 and wrote 403.

Notice what the dictionary does not have. It has two entries, not
ten. DSPy adds the calls of one model together.

### A closer look: from tokens to dollars

A token count is not a cost. To get dollars, we need a price for
each model. `code/common.py` has a price table:

```python
PRICES = {                           # dollars for one million tokens: (input, output)
    "gpt-4.1-nano": (0.10, 0.40),
    "gpt-4.1-mini": (0.40, 1.60),
}
```

These are the list prices of the two models. The larger model costs
four times as much as the task model, for input and for output.

The function `dollars(usage)` multiplies each token count by its
price. Here is the sum for the task model:

```text
input    1,335 tokens x $0.10 / 1,000,000 = $0.00013
output     251 tokens x $0.40 / 1,000,000 = $0.00010
                                    total = $0.00023
```

`code/usage.py` prints the same sum for both models:

```
--- one email, cache off: every call is a real call ---
  model                             tokens in  tokens out   dollars
  openrouter/openai/gpt-4.1-nano        1,335         251   0.00023
  openrouter/openai/gpt-4.1-mini        3,155         403   0.00191
  total                                                     0.00214
  Session 9's spent() for this run : 0.00214
```

One email cost $0.00214, about a fifth of a cent. The larger model
took $0.00191 of that.

The last line is a check. `spent()` is Session 9's workaround, the
function that adds up the `cost` field of the global history. It
gives the same $0.00214. Two methods agree, so the prices in our
table are right for this run.

### A closer look: a cache hit has no usage

If the two methods agree, why replace `spent()`? The script runs the
same email again, this time with the cache on. Every one of its
calls is now a **cache hit**: DSPy finds the stored output and calls
no model.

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

Now the two methods disagree. This diagram shows why:

![Two rows compare a real call and a cache hit. In a real call, the prompt goes to the model, the model returns a response with its token count, get_lm_usage adds the tokens of the call, and the global history gets an entry with the usage and the price of this call. In a cache hit, the prompt goes to the cache, no model is called, the cache returns the stored response from the first call, get_lm_usage adds nothing, and the global history gets an entry with empty usage and the price of the first call.](assets/images/cache-hit-usage.svg)

The top row is the first run of this section. The prompt went to the
model, and the response came back with its token count. The bottom
row is this run. The prompt went to the cache, and no model ran. The
two purple columns are what our two methods read.

`get_lm_usage()` returns an empty dictionary. DSPy adds no usage for
a call that it did not make. The run cost nothing, and the table
says so.

`spent()` reports $0.00360. The last two lines show why. The global
history still lists the call, with an empty `usage` and a `cost` of
$0.0001364. That cost is the price of the first, real call, which
DSPy stored with the output. `spent()` adds up these stored prices.
The cache holds the calls that Session 9 made for this email. That
run took three attempts and cost $0.00360.

Both figures are useful, and they answer different questions:

| Question | Read |
|---|---|
| What did this run cost me? | `get_lm_usage()`, which leaves out the cache hits |
| What does this run cost with an empty cache? | the `cost` field of the global history |

In production the first question matters. If the program answers
the same email twice, you pay for one run.

### A wider look: what the program costs for each email

So far we have the cost of one email in one run. That number does
not answer the questions that an owner of the program asks:

- **What will the bill be?** The bill is the cost of one email times
  the number of emails. For that, we need a typical cost, and one
  email is not typical of all emails.
- **Which part of the program takes the money?** Session 9 added the
  loop, with its judge and its hint writer. Session 9 said that the
  loop costs money on every email, and it did not say how much. If
  we want to make the program cheaper, we need to know where to
  look.

To answer both, the script runs more emails. It uses the six test
emails, the same six that Sessions 7 to 9 measured every program on.
The cache is off, so every call is real.

Each row is one email. The first four columns are tokens: in and out
for the task model (nano), then in and out for the larger model
(mini).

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

Read the third row first. It is the charged-twice email again, and
it cost $0.00173 here against $0.00214 above. The cache is off, so
this is a new run with new replies.

The cost of one email ranges from $0.0017 to $0.0039. The first two
emails used about twice the tokens of the others. The count does not
say how many attempts each email took.

Now the two questions have answers.

The bill: the mean is $0.00261 for one email, so 1,000 emails cost
about $2.61.

The part that takes the money: the larger model takes 89% of the
cost. The task model writes every label and every reply, and it
takes 11%. Session 9 said that a reward function costs money on
every email. This is the amount: the judge and the hint writer cost
eight times as much as the rest of the program.

### A closer look: the provider can report the cost

Our calls go through OpenRouter. OpenRouter returns one more field
with the usage, a `cost` in dollars. Here is the usage of the first
test email, the first row of the table above:

```python
{"openrouter/openai/gpt-4.1-nano": {"prompt_tokens": 2161, "completion_tokens": 479,
                                    "total_tokens": 2640, "cost": 0.0004077, ...},
 "openrouter/openai/gpt-4.1-mini": {"prompt_tokens": 5706, "completion_tokens": 763,
                                    "total_tokens": 6469, "cost": 0.0035032, ...}}
```

The two costs add up to $0.00391, the figure in the first row. So
the provider's own number confirms the price table. Read the `cost`
field when your provider sends it. Keep a price table for a provider
that sends only tokens.

### What we now know

- **One setting counts every call.** That includes the judge inside
  the reward function and the hidden hint writer. We did not have to
  find them.
- **Usage is split by model.** The larger model does the judging and
  the hint writing, and it takes 89% of the cost.
- **A cache hit has no usage.** `get_lm_usage()` reports what this
  run cost. The global history reports what the calls cost the first
  time.
- **A count needs a price.** DSPy adds up tokens. The dollars come
  from a price table or from the provider's own `cost` field.

We delete `spent()`, the cost workaround. One callout of §1 is
answered.

### What is still dark

Go back to the dictionary. It has one entry for each model, and
nothing below that:

- **Which attempt used the tokens.** Usage is one total for each
  model. It does not say if a reply took one attempt or three.
- **What happened in the loop.** The count does not hold a reply, a
  reward, or a hint.

The first two test emails cost twice as much as the others, and
usage cannot tell us why. For that we need to see inside the loop.

## 4. Point 3: The Loop

![The observation diagram with markers 1 and 2 plain and marker 3 ringed. Marker 3 points at the path from the reward function to the hint writer and back to draft.](assets/images/observation-points-3.svg)

### The idea

So far we have two views of a run, and each lacks something. The
global history of §2 has the full text of every call, with no names
and no order beyond a flat list. The usage of §3 has totals for each
model, with no detail below that.

We want something between the two: a short record of one email that
says what each step did. For the charged-twice email, the record
should say that there were three attempts, give the reply of each,
and give the hints between them. These are the two callouts of §1
that are still open.

DSPy has a general mechanism for this. Each time a step starts, and
each time it ends, DSPy can tell an object of ours. Such an object
is a **callback**. Each of its methods is a **handler**, and each
call of a handler is an **event**.

### What goes in

A callback is a class with handlers. DSPy has a handler for the
start and the end of each kind of step:

| Handlers | DSPy calls them around |
|---|---|
| `on_module_start`, `on_module_end` | every module, and every predictor is a module |
| `on_lm_start`, `on_lm_end` | every model call |
| `on_tool_start`, `on_tool_end` | every `dspy.Tool` |
| `on_adapter_format_start`, `on_adapter_parse_start`, and the matching `_end` handlers | the adapter's two steps |
| `on_evaluate_start`, `on_evaluate_end` | every `dspy.Evaluate` run |

Our callback is `InboxCallback`, in `code/common.py`. Two lines
register it for every program in the process:

```python
tracker = InboxCallback()
dspy.configure(lm=TASK_LM, callbacks=[tracker])
```

After these lines, we run the charged-twice email exactly as in §2.
The program does not change. DSPy calls the handlers of `tracker`
while the program runs.

### What comes out: the raw events

Before we look at `InboxCallback`, look at what DSPy sends. The
script registers a second callback that keeps one line for every
event, with no filter. Here are the first 12:

```
--- every event that DSPy sent for one email: the first 12 ---
on_module_start  GroundedInbox
  on_module_start  Predict (TriageEmail)
    on_adapter_format_start
    on_adapter_format_end
    on_lm_start  gpt-4.1-nano
    on_lm_end
    on_adapter_parse_start
    on_adapter_parse_end
  on_module_end    -> category, urgency
  on_module_start  Refine
    on_module_start  ChainOfThought
      on_module_start  Predict (StringSignature)
... 78 more events, 90 in all
```

Read it from the top. The indent shows which step is inside which.

- The first line is the whole program: `GroundedInbox` starts.
- Lines 2 to 9 are the `triage` step. The predictor starts. The
  adapter formats the prompt. The model is called, which is call 1
  of §2. The adapter parses the response. The predictor ends and
  returns `category` and `urgency`.
- Line 10 is the start of the loop, `Refine`.
- Lines 11 and 12 are the start of attempt 1. `draft` is a
  `ChainOfThought`, and inside it is a plain `Predict` that makes
  the call.

One email produces 90 events. That is too many to read, and most of
them are detail that we do not need. So a useful callback picks the
events that matter and keeps a few facts from each.

### A closer look: how the callback picks a step

`InboxCallback` keeps one record for each email. When a module
starts, DSPy passes the module to the handler in the argument
`instance`. The handler reads the signature of the module and looks
up a name for the step:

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

The four names in `STEP_NAMES` are signatures. `TriageEmail` and
`ExtractTicket` are from Session 5. `AssessReply` is the signature
of the judge. `OfferFeedback` is the signature of the hint writer,
and it is a class inside DSPy that we can import.

This is the repair of the first workaround. Session 9 found the hint
writer by a phrase in its prompt. A signature is a class, so this
check does not depend on the wording of a prompt.

A module with any other signature gets no name, and the handler
returns. That is the filter: of 90 events, the callback keeps the
ones for five kinds of step.

When the step ends, DSPy passes its output to the second handler.
The callback copies the one fact that it wants from each kind of
step:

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

Every event has a `call_id`. The start and the end of one step share
it. The callback uses it to match an end with its start, and to find
the email that a step belongs to.

### What comes out: the record

For the charged-twice email, 90 events become a record of ten steps:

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

Compare this with the table of ten calls in §2. It is the same ten
calls in the same order. In §2 we had to work out the predictor from
the first output field. Here each line has its name, and each line
has the one fact that we care about.

The script then groups the steps by attempt. An attempt is one
draft, the verdicts that follow it, and the hint that follows those:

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

This is the sketch that we wrote by hand in §1. Now a tool prints
it. Attempt 1 is the redirect, with a reward of 0.0. The hint tells
`draft` not to send the customer to support again. Attempt 2 has no
redirect and a reward of 0.5. Attempt 3 gets two yes verdicts, and
the program sends it.

The last block counts the model calls for each model: four for the
task model and six for the larger model. Together they are the ten
calls of §2.

### A wider look: is the callback correct?

One email shows that the callback works. Is it correct? We can check
it against a number that we already have.

Session 9 §6 measured the calls that one email needs: the attempts,
the hints, and the judge calls. It used the recorder and the history
search. `code/callback.py` makes the same measurement from the
callback's records. The program is `Refine` with larger-model hints.
Each run is the six test emails, and each number is a mean for one
email.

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

The last two lines are the same. The callback counts 2.5 attempts,
1.5 hints, and 3.7 judge calls for each email, and Session 9 counted
the same with its workarounds. So the callback replaces both.

Here is run 1 in more detail, with one row for each test email. A
cell shows what the callback knows about that attempt:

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

Read the first row. The first attempt at the export email had a
reward of 0.0. The second got two yes verdicts, and the loop
stopped. The third column is empty, because no third attempt ran.

The last two emails did not reach a reward of 1.0 in three attempts.
`Refine` then keeps the reply with the highest reward.

This is the kind of answer that §3 could not give. Usage could not
say why one email costs more than another. A record can: an email
that takes three attempts makes more calls than an email that takes
two. The runs of §3 were new samples, so their attempts can differ
from this table.

### A closer look: what the callback did not see

Look again at the table, at the last attempt in each row. A failed
attempt shows a reward. The last attempt shows verdicts and no
reward. Why?

Go back to the block diagram. The reward function is a gray box. It
is plain Python, so DSPy sends no event when it runs. The callback
never receives the reward itself. It receives two related values:

- **The judge's verdicts.** The judge is a green box, a predictor.
  Each of its calls is an event.
- **The reward of a failed attempt.** After a failed attempt,
  `Refine` gives the reward to the hint writer as an input. The hint
  writer is a predictor too, so the callback reads the reward from
  its inputs.

The last attempt has no hint after it. So its reward reaches no
predictor, and the callback has only the verdicts.

The rule in the reward function is invisible in the same way. In
attempt 1 of the charged-twice email, the rule returned 0.0 and the
judge did not run. The record shows a draft and then a hint, with no
verdict between them. We know the reason only because we know the
code.

### What we now know

- **A callback gives each call a name and a place.** The record says
  which step ran, for which email, in which attempt.
- **The hidden predictor is not hidden from a callback.** The hint
  writer is a module. DSPy reports it like any other.
- **A callback records what you choose.** DSPy sends 90 events for
  the charged-twice email. This callback keeps ten steps.
- **A handler must not change its inputs or outputs.** A handler
  receives the real inputs and outputs of the program. If it changes
  one, it changes the program's data. `InboxCallback` only reads
  them.

We delete the recorder and the history search. All three callouts of
§1 are answered, and no workaround from Session 9 remains.

### What is still dark

- **Plain Python.** The callback sees the green boxes of the block
  diagram. The reward function sends no event, and neither does
  `search`. The record of the charged-twice email goes from `triage`
  to `draft` with nothing between them.

The reward function stays as an action item. The next point takes
`search`.

## 5. Point 4: The Search

![The observation diagram with markers 1 to 3 plain and marker 4 ringed. Marker 4 points at the context arrow from search to draft.](assets/images/observation-points-4.svg)

### The idea

The first three points were all model calls. Point 4 is different.
`search` is a gray box: it calls no model. It turns the email into
numbers, compares them with the 32 passages of the knowledge base,
and returns the three closest passages.

The search matters as much as any model call. `draft` can only use
the passages that it receives. In the sketch of §1, all three
passages said to email support, and the first reply was a redirect.
To explain a reply, we must see what the program read.

Session 8 gave this rule: an optimizer changes only predictors. A
similar rule holds for observation: **DSPy reports only the steps
that it runs.** §4 listed the events: modules, model calls, and
tools. A plain Python object is none of these. So we expect that no
tool so far has seen the search, and we expect that we can repair
this by making the search a step that DSPy knows.

### What goes in: the gap

First we confirm the gap. `code/observe-search.py` runs the
charged-twice email through the plain grounded inbox, with the
callback of §4 and with no loop. It then prints the names of the
steps in the record:

```
--- the grounded inbox: the steps that the callback saw ---
triage, draft
type of search : dspy.retrievers.embeddings.Embeddings
is it a dspy.Module? False   a dspy.Tool? False
```

The record has two steps, `triage` and `draft`. The search ran
between them, because `draft` cannot run without the passages. The
callback did not see it.

The last two lines give the reason. `search` is an object of the
class `Embeddings`. It is not a module and not a tool, so DSPy has
no handler to call for it.

### What comes out: repair 1, read what the program returns

The simplest repair needs no new tool. Session 8 wrote `forward` so
that it returns the passages with the reply, in a field named
`context`. So the passages are in the prediction, and the script
prints `pred.context`:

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

These are the three passages that `draft` read for the charged-twice
email. Each one gives the address of support. The passages are
written for a customer who has not yet contacted support. Our
customer has. This is where the redirect of attempt 1 comes from.

This repair is simple, and it has a limit. It needs the final
prediction. A run that fails after the search returns no prediction,
and the passages are lost. It also keeps the search out of the
record of §4, so we have to look in two places.

### What comes out: repair 2, wrap the step in `dspy.Tool`

The second repair makes the search a step that DSPy knows. A
`dspy.Tool` is a function with a name and a description. Session 8
gave tools to an agent, and the agent chose when to call them. Here
no agent is involved. We call the tool from `forward` ourselves.
DSPy sends an event each time, because a tool is on the list of §4.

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

`ObservedInbox` is the grounded inbox with two changes. In
`__init__`, it puts the retriever inside a small function and wraps
the function in `dspy.Tool`. In `forward`, it calls the tool where
the old code called the retriever. The retriever itself is the same
object as before.

`InboxCallback` already has `on_tool_start` and `on_tool_end`. They
store the name of the tool, its inputs, and its outputs. So the
callback needs no change. We run the same email through the new
class:

```
--- repair 2: wrap the retriever in dspy.Tool ---
triage, search_help_center, draft
  query    : I was charged twice for my March invoice. Please refund the duplicate.
  passage 1: Report a suspected duplicate charge to support@planbook.example and  ...
  passage 2: Refunds are not issued automatically, including for unused seats. Em ...
  passage 3: Dispute an invoice by emailing support@planbook.example with the inv ...
```

The first line is the record again. It now has three steps, and the
search is between `triage` and `draft`, where it runs. The step
holds its input, the query, and its output, the same three passages
as in repair 1.

### A closer look: the wrapper does not change the program

A change for the sake of observation must not change what the
program does. The script checks this in two ways:

```
--- the wrapper does not change the program ---
predictors before : ['triage', 'extract', 'draft.predict']
predictors after  : ['triage', 'extract', 'draft.predict']
same passages : True
same reply    : True
```

The first two lines list the predictors, as an optimizer sees them.
The list is the same. A tool is not a predictor, so an optimizer of
Session 7 treats the new class like the old one.

The last two lines compare the two runs. The passages are the same,
and the reply is the same.

Now we put the loop back. With `Refine` around `draft`, the record
of the charged-twice email has every step that DSPy can report:

```
--- the observed inbox with the Refine loop ---
triage, search_help_center, draft, hint, draft, judge, judge, hint, draft, judge,
judge
```

This is the record of §4 with one more step. It has eleven steps:
the ten model calls and the search.

### What we now know

- **Read the passages before you read the reply.** Session 8 gave
  that rule. All three passages say to email support, and Session 9
  counted the redirects that such passages cause. With the tool, the
  passages are on record for every email.
- **A wrapper makes plain Python visible.** The same repair works
  for any step that you write yourself.
- **DSPy sends the tool event before the program returns.** The
  record has the search even when a later step fails.

### What is still dark

We now have three separate things: text from the global history, a
token count, and a list of records. Each answers one question. Two
things are missing:

- **One view.** To study one email, we look in three places.
- **Time.** No tool so far says how long a step took.

## 6. Point 5: The Whole Run

![The observation diagram with markers 1 to 4 plain and marker 5 ringed. Marker 5 is on a dashed outline around the whole program.](assets/images/observation-points-5.svg)

### The idea

Points 1 to 4 each looked at one place in the program. Point 5 is
the outline around the whole diagram. We want one view of one run,
with every step in its place and the time of each step.

The standard name for such a view is a **trace**. A trace is a tree
of timed steps for one run of a program. Each step is a **span**. A
span has a name, a start time, an end time, its inputs, its outputs,
and a parent. The parent is the step that called it. So the tree
shows which step called which, like the indented list of events in
§4.

We could build this with our callback. We do not have to, because
tools for traces exist. **MLflow** is one of them. It is an
open-source tool that stores traces and shows them in a web page. It
runs on your own machine and needs no account. The numbers in this
section come from MLflow 3.18.0.

### What goes in

MLflow is a second package, installed with `pip install mlflow`. The
code adds three lines to the program of §5:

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

The first two MLflow lines say where to keep the traces: in one
file, `mlflow.db`, under the name `session-10`.

The third line, `mlflow.dspy.autolog()`, does the work. It registers
a callback of MLflow's own. That callback receives the same events
as our `InboxCallback` of §4, and it writes a span for each one. It
also turns on `track_usage`, the setting of §3. So this one line
uses the mechanisms of both earlier sections.

The program is the observed inbox of §5 with the loop. The cache is
off, as in §3, so this is a new run with real calls and real times.

### What comes out

A trace is made to be read in a web page. This command starts the
page:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

The page lists the traces. A click on a trace opens its tree, and a
click on a span shows the inputs and outputs of that step.

For a slide, `code/trace.py` reads the trace back and prints the
tree as text. Each line is one span, with its time in milliseconds.
A module's line also shows its output fields, and a model call's
line shows the model:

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

This is the block diagram of §1, turned on its side. The top line is
the whole program. Under it are its three parts in the order they
ran: `triage`, the search, and the loop.

This run is new, so its replies are new samples. The email took two
attempts here. The cached run of §2 and §4 took three.

### A closer look: how to read the tree

Take the tree one level at a time.

**The top line** is the run: 12,813 milliseconds, or 12.8 seconds,
and 4,554 tokens. This is how long the customer waited.

**The second level** has three spans. `Predict.forward` with the
fields `category` and `urgency` is `triage`, at 1.3 seconds.
`Tool.search_help_center` is the search, at 0.8 seconds. It is in
the tree because of the wrapper of §5. A plain retriever has no
span. `Refine.forward` is the loop, at 10.6 seconds.

**Under the loop** are five spans, and they tell the story of the
run:

1. `ChainOfThought.forward` is attempt 1 of `draft`.
2. `Predict.forward` with `discussion` and `advice` is the hint
   writer. No judge span comes before it. So the rule returned 0.0
   for attempt 1, and the reply was a redirect. This is the pattern
   that we saw in §2 and §4.
3. The second `ChainOfThought.forward` is attempt 2.
4. Two spans with `verdict` are the judge. The loop ended after
   them, so both verdicts were yes.

The reward function has no span, as §4 predicted. Its judge calls
sit directly under `Refine`.

**The times** show where the 12.8 seconds went. The loop took 10.6
of them. The hint writer alone took 4.2 seconds, which is a third of
the customer's wait. It is one call to the larger model, and §2 showed
that a hint call has a long prompt. No tool before this one could
tell us that the hint is the slowest step.

One weakness is visible. MLflow names every predictor
`Predict.forward`. To tell `triage` from the judge, we read the
output fields, or we open the span in the web page and read its
inputs. Our callback of §4 gave each step its own name.

### A closer look: tokens with no cost

The script also counts what the spans hold:

```
--- what the trace holds ---
spans                 : 29, of which 12 are adapter steps, not shown
spans with tokens     : 1
spans with a cost     : 0
tokens for the trace  : {'input_tokens': 3940, 'output_tokens': 614, 'total_tokens': 4554}
DSPy's own count      : {'gpt-4.1-nano': 1594, 'gpt-4.1-mini': 2960}
```

The trace has 29 spans. The tree above shows 17 of them. The other
12 are the adapter's format and parse steps, two for each of the six
model calls.

One span has a token count: the root, with 4,554 tokens. That count
is correct. The last line is DSPy's own count from `get_lm_usage()`,
the call of §3: 1,594 tokens for the task model and 2,960 for the
larger model. The two add up to 4,554.

No span has a cost. MLflow computes a cost from a span that has both
a model name and a token count. The root span has the tokens and no
model. Each `LM.__call__` span has the model and no tokens. So no
span has both. The MLflow issue tracker has an open report on this,
issue #27961.

So the trace shows where the time goes, and it does not show where
the money goes. For the money, use the usage and the price table of
§3.

### Traces during optimization

One more setting is worth a note. `autolog` does not trace an
optimizer by default, because one `compile` makes hundreds of calls.
To trace it, pass `log_traces_from_compile=True`.

### What we now know

- **One view replaces three.** A trace holds the prompt of each
  call, the token total of the run, and the place of each call in
  the loop.
- **A trace adds time.** The loop took most of the run, and the hint
  writer took a third of it.
- **The tools share one mechanism.** MLflow's tracer is a callback.
  Any tracer that supports DSPy uses the events that §4 used, and it
  sees what our callback sees: the search because we wrapped it, and
  no reward function.

### What is still dark

- **Anything before the run ends.** A trace is a record of a
  finished run. During those 12.8 seconds, the customer saw nothing.

Every tool so far is for the developer, after the run. The last
point is for the customer, during the run.

## 7. Point 6: The Reply As It Forms

![The observation diagram with markers 1 to 5 plain and marker 6 ringed. Marker 6 points at the reply to the customer.](assets/images/observation-points-6.svg)

### The idea

A model does not write a reply all at once. It writes one token
after another. A program can wait for the last token and then show
the whole reply, or it can show each part as it arrives. The second
way is **streaming**. A customer who watches the reply appear can
start to read at once.

Point 6 is at the far right of the diagram, at the reply to the
customer. It is observation of a different kind. The first five
points tell the developer what happened. This one shows the customer
what happens now.

DSPy does this with `dspy.streamify`. It wraps a program. The
wrapped program returns a **stream** in place of a prediction. A
stream is a sequence of items that arrive over time. Three kinds of
item come out of it:

| Item | What it is |
|---|---|
| `StatusMessage` | a line of text that says what the program is doing |
| `StreamResponse` | a piece of one output field, as the model writes it |
| `Prediction` | the final result, which is the last item |

### What goes in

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

The code has three parts.

The class `InboxStatus` writes the status lines. Its two methods run
when a tool starts and when it ends. Our program has one tool, the
search of §5. We made the search a `dspy.Tool` so that a callback
could see it. A status line for the customer is a second use of the
same wrapper.

`dspy.streamify` wraps the program. A `StreamListener` names the
output field to follow. We follow `reply`, the field that `draft`
writes. The field must be a `str`.

The `for` loop reads the stream. `async_streaming=False` gives a
plain loop. The default is an async stream, which a web server uses.

The program here is the observed inbox with no loop. We add the loop
below.

### What comes out

`code/stream.py` runs the charged-twice email with the cache off. It
prints each item as it arrives, with the time since the start:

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

Read the left column as a clock. The first 4.76 seconds are the
start of the process and the `triage` call. Then the customer sees
this, in order:

1. Two status lines, at 4.76 and 4.88 seconds. They are the start
   and the end of the search.
2. Eight pieces of the reply, from 5.82 seconds.
3. The final prediction, at 6.41 seconds.

### A closer look: four things in the output

**The status lines come first.** The customer learns that the
program is at work before the model writes a word.

**A piece is several tokens.** The reply arrived in 8 pieces, such
as `'Thank you for bringing'`. The listener holds tokens back until
it knows that they belong to the `reply` field. Remember the format
of §2: the model writes `[[ ## reasoning ## ]]` first, and the
listener must wait for `[[ ## reply ## ]]`.

**The gain is small for a short reply.** The first piece arrived at
5.82 seconds and the whole reply at 6.41. The customer starts to
read 0.6 seconds sooner. A long reply gains more.

**The pieces do not have `[PRIORITY]`.** Compare the last two blocks
of the output. The listener follows the `reply` field of `draft`.
Plain Python adds the prefix after `draft` ends, as the block
diagram shows. So the stream and the final reply differ. This is the
rule of §5 again: DSPy reports what its own steps do.

This run has no loop, so no step checked the reply. The reply is a
redirect, and the customer read it.

### A closer look: a cache hit has no pieces

The script runs the same program again with the cache on:

```
--- the same program, cache on, second run ---
   0.01s  status  Searching the help center ...
   0.12s  status  Found 3 passages. Writing the reply ...
   0.13s  final   Prediction
pieces of the reply : 0
```

The two status lines arrive, and then the final prediction. No piece
arrives.

This is the cache hit of §3 once more. On a cache hit, DSPy returns
the stored reply whole. No model writes it piece by piece, so there
is nothing to stream. In §3 a cache hit had no usage. Here it has no
pieces. Code that reads a stream must handle a stream with no
pieces.

### A closer look: a retry loop has no pieces

Now we put the `Refine` loop back and turn the cache off:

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

The stream has two status lines at 3.8 seconds. Then nothing arrives
for eight seconds. Then the whole reply arrives at 11.9 seconds. No
piece arrived, although the cache is off and the model wrote every
reply token by token.

The cause is in how the two tools work:

- `streamify` ties a listener to one predictor object. Here that
  object is `draft`.
- `Refine` makes a copy of the wrapped module for each attempt. §2
  showed the same habit: it also copies the model.
- The copies write the replies. No listener follows a copy.

This is a limit of the tools. It is also the correct behavior.
Compare the two replies in this section. The stream with no loop
showed the customer a redirect. The loop sent a reply with no
redirect, and it took eight seconds to do so. With both a stream and
a loop, the customer reads the redirect before the loop can score
it. A program cannot take back a piece that it has sent.

So choose one for each step:

| You want | Then |
|---|---|
| the customer to read at once | stream the step, and improve the prompt so that the first reply is good; Session 9 §8 did this when it moved the hint into the prompt |
| the program to check the reply first | use the loop, and show status lines while the customer waits |

### What we now know

- **A stream is for the customer.** It changes when the customer
  sees the reply. It does not change the reply.
- **Status lines cost little.** Any tool or module can report that
  it has started.
- **Streaming and checking conflict.** If the program streams a
  reply, the customer reads it before the program can score it.

## 8. What the Trackers Do Not Do

We have now been to all six points. Here is the whole path in one
table, from the widest view of §1 to the tools:

| We wanted to know | The tool | What we found for the charged-twice email |
|---|---|---|
| what went to the model | `dspy.inspect_history` | ten calls, and the hint as an input field of attempt 2 |
| what the calls cost | `track_usage` | $0.00214, most of it for the larger model |
| what the loop did | a callback | three attempts, with rewards of 0.0 and 0.5 and then two yes verdicts |
| what the search returned | `dspy.Tool` | three passages that say to email support |
| the run as a whole | MLflow tracing | 12.8 seconds, a third of it in the hint writer |
| the reply as it forms | `dspy.streamify` | eight pieces with no loop, and no piece with the loop |

These tools have limits. This section lists four.

### Limit 1: a tracker records a fault and does not stop it

The record of §4 shows that attempt 1 was a redirect. The record did
not stop that reply. Session 9's loop did. A tracker reports a fault
after it happens. To prevent one, you need a check inside the
program.

### Limit 2: a tracker sees only what DSPy runs

DSPy reports modules, model calls, and tools: the green boxes of the
block diagram, and any step that we wrap. The reward function, the
`[PRIORITY]` prefix, and the plain retriever are Python that DSPy
does not run as a step. §5 repaired the retriever. The reward
function is still invisible, and its repair is an action item.

### Limit 3: a record holds customer data

The global history, the callback's records, and an MLflow trace all
hold the full text of every email and every reply. Our emails are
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

We began with a block diagram and three questions that Session 9
could not answer. Here is the same diagram at the end, with a tool
for each observation point:

![The observation diagram with all six markers plain. The key names the tool for each point: 1 dspy.inspect_history, 2 track_usage, 3 a callback, 4 dspy.Tool and the callback, 5 MLflow tracing, 6 dspy.streamify.](assets/images/observation-points-tools.svg)

### Key Takeaways

1. **One line of code prints the prompt.** `dspy.inspect_history`
   prints the exact text of any call. Use the global history,
   because `Refine` copies the model.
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

One topic is already set. DSPy 3.5.0 changed the default adapter,
the usage fields, and the agent modules. Sessions 8, 9, and 10 are
pinned to 3.3.0. We will port the grounded inbox and measure what
changes.

### Action Items

Three scripts replay Session 9's calls from the cache and cost
nothing: `inspect-history.py`, `callback.py`, and
`observe-search.py`. The other three make real calls.
`code/run-live.sh` runs those three, with about 100 model calls for
about 3 cents.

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
