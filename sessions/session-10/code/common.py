"""Shared pieces for Session 10: the grounded inbox, its reward function, the
Refine loop, and the tracker that this session builds.

The signatures, the GroundedInbox program, the judge, and `reply_reward` are
Session 9's `common.py`, unchanged. The loaders read Session 7's emails and
Session 8's knowledge base by path, so the data cannot drift.

Session 10 removes three workarounds that Session 9 used to see inside a run:

  spent()          added up one field of the global call history
  Recorder         wrapped the reward function to keep every attempt
  hints_written()  searched the call history for the hint writer's prompt

Session 10 adds:

  refine_inbox     the grounded inbox with Refine around the draft step
  InboxCallback    a callback that builds one record for each email (§4)
  ObservedInbox    the same program with `search` wrapped in dspy.Tool (§5)
  dollars          turns a token count into dollars with a price table (§3)

Model roles, all through OpenRouter:
  TASK_LM        gpt-4.1-nano   the program under test
  JUDGE_LM       gpt-4.1-mini   the judge inside the reward function
  HINT_LM        gpt-4.1-mini   writes Refine's hints (same model as the judge)
  EMBEDDER       text-embedding-3-small   embeds the knowledge base and queries
"""

import json
import logging
import pathlib
import textwrap
from typing import Literal

import dspy
from dspy.predict.refine import OfferFeedback
from dspy.utils.callback import BaseCallback
from dspy.utils.callback_context import ACTIVE_CALL_ID

# Refine logs three type warnings per hint because it passes numbers to its
# hint writer as text. They do not help here.
logging.getLogger("dspy").setLevel(logging.ERROR)

HERE = pathlib.Path(__file__).parent
STATE = HERE / "state"
SESSION7_DATA = HERE.parent.parent / "session-7" / "code" / "data"
SESSION8_DATA = HERE.parent.parent / "session-8" / "code" / "data"

TASK_LM = dspy.LM("openrouter/openai/gpt-4.1-nano", max_tokens=400)
JUDGE_LM = dspy.LM("openrouter/openai/gpt-4.1-mini", max_tokens=600)
HINT_LM = JUDGE_LM
EMBEDDER = dspy.Embedder("openrouter/openai/text-embedding-3-small")

# The email that Sessions 8 and 9 followed step by step.
EMAIL = "I was charged twice for my March invoice. Please refund the duplicate."


# --- the inbox program, Session 8 code unchanged ---------------------------

class TriageEmail(dspy.Signature):
    """Classify an incoming support email."""

    email: str = dspy.InputField()
    category: Literal["billing", "bug_report", "feedback"] = dspy.OutputField()
    urgency: Literal["low", "high"] = dspy.OutputField()


class ExtractTicket(dspy.Signature):
    """Pull the fields an engineering ticket needs from a bug report."""

    email: str = dspy.InputField()
    summary: str = dspy.OutputField(desc="one-line bug summary")
    affected_component: str = dspy.OutputField()


class GroundedDraftReply(dspy.Signature):
    """Write a short, courteous reply to a support email. Use the context
    passages for any policy, timeline, or known issue you mention, and do not
    promise anything the context does not support."""

    email: str = dspy.InputField()
    category: str = dspy.InputField()
    context: list[str] = dspy.InputField(desc="passages from the help center")
    reply: str = dspy.OutputField(desc="2-3 sentences")


def load_emails(split: str) -> list[dspy.Example]:
    rows = json.loads((SESSION7_DATA / "support-emails.json").read_text())["examples"]
    return [
        dspy.Example(email=r["email"], category=r["category"], urgency=r["urgency"])
        .with_inputs("email")
        for r in rows if r["split"] == split
    ]


def load_kb() -> list[str]:
    return [row["text"] for row in json.loads((SESSION8_DATA / "kb.json").read_text())["passages"]]


_retriever = None


def retriever(k: int = 3) -> dspy.retrievers.Embeddings:
    """One retriever per process. Embedding the corpus is one API call, cached by litellm."""
    global _retriever
    if _retriever is None:
        _retriever = dspy.retrievers.Embeddings(corpus=load_kb(), embedder=EMBEDDER, k=k)
    return _retriever


class GroundedInbox(dspy.Module):
    """Triage, extract, search the knowledge base, draft. Session 8, §3."""

    def __init__(self, k: int = 3):
        super().__init__()
        self.triage = dspy.Predict(TriageEmail)
        self.extract = dspy.Predict(ExtractTicket)
        self.draft = dspy.ChainOfThought(GroundedDraftReply)
        self.search = retriever(k)   # a plain attribute, not a predictor

    def forward(self, email):
        t = self.triage(email=email)
        ticket = None
        if t.category == "bug_report":
            ticket = self.extract(email=email)
        context = self.search(email).passages
        d = self.draft(email=email, category=t.category, context=context)
        reply = d.reply
        if t.urgency == "high":
            reply = "[PRIORITY] " + reply
        return dspy.Prediction(
            category=t.category, urgency=t.urgency, reply=reply, ticket=ticket,
            context=context,
        )


# --- the judge, Session 6 code unchanged -----------------------------------

class AssessReply(dspy.Signature):
    """Assess a support reply along one stated dimension."""

    email: str = dspy.InputField(desc="the customer's email")
    reply: str = dspy.InputField(desc="the support reply under assessment")
    question: str = dspy.InputField(desc="the yes/no dimension to assess")
    verdict: bool = dspy.OutputField()


assess = dspy.Predict(AssessReply)

GROUNDED_Q = ("Does the reply address this customer's specific situation rather "
              "than being a generic acknowledgement?")
ACTIONABLE_Q = ("Does the reply state a concrete next step or resolution the "
                "customer can expect?")


# --- the reward function, Session 9 code unchanged --------------------------

def redirects_customer(reply: str) -> bool:
    """True if the reply tells the customer to email support. They already did."""
    return "support@" in reply.lower()


def judge_reply(email: str, reply: str) -> dict[str, bool]:
    """The metric's two judged checks. Neither needs a gold label."""
    with dspy.context(lm=JUDGE_LM):
        grounded = assess(email=email, reply=reply, question=GROUNDED_Q).verdict
        actionable = assess(email=email, reply=reply, question=ACTIONABLE_Q).verdict
    return {"grounded": grounded, "actionable": actionable}


def reply_reward(args, pred) -> float:
    """Score one draft reply from 0.0 to 1.0.

    A hard rule comes first. If the reply tells the customer to email
    support@..., the reward is 0.0. The customer is already writing to
    support, so the reply must handle the request itself.

    Two judged checks follow, each worth half a point:
    grounded:   the reply addresses this customer's specific situation and
                is not a generic acknowledgement.
    actionable: the reply states a concrete next step or resolution that
                the customer can expect.
    """
    if redirects_customer(pred.reply):
        return 0.0
    checks = judge_reply(args["email"], pred.reply)
    return (checks["grounded"] + checks["actionable"]) / 2


# --- Session 10: the program under observation -------------------------------

def refine_inbox(task_lm: dspy.LM = TASK_LM, inbox: GroundedInbox | None = None) -> GroundedInbox:
    """A grounded inbox whose draft step is wrapped in Refine. Session 9, §5.

    Every predictor is pinned to `task_lm`. Refine's hint writer has no pin,
    so it uses the configured model. Run the program under
    `dspy.context(lm=HINT_LM)` and the larger model writes the hints.
    """
    inbox = inbox or GroundedInbox()
    inbox.draft = dspy.Refine(module=inbox.draft, N=3, reward_fn=reply_reward, threshold=1.0)
    inbox.set_lm(task_lm)
    return inbox


class ObservedInbox(GroundedInbox):
    """The grounded inbox with `search` wrapped in dspy.Tool (§5).

    The retriever is a plain Python object, so DSPy sends no event when it
    runs. A dspy.Tool is a step that DSPy knows. With the wrapper, a callback
    receives `on_tool_start` and `on_tool_end` for every search.
    """

    def __init__(self, k: int = 3):
        super().__init__(k)
        passages = self.search

        def search_help_center(query: str) -> list[str]:
            """Find the help center passages most like the query."""
            return passages(query).passages

        self.search = dspy.Tool(search_help_center)

    def forward(self, email):
        t = self.triage(email=email)
        ticket = None
        if t.category == "bug_report":
            ticket = self.extract(email=email)
        context = self.search(query=email)        # the only changed line
        d = self.draft(email=email, category=t.category, context=context)
        reply = d.reply
        if t.urgency == "high":
            reply = "[PRIORITY] " + reply
        return dspy.Prediction(
            category=t.category, urgency=t.urgency, reply=reply, ticket=ticket,
            context=context,
        )


# --- Session 10: usage in dollars (§3) ----------------------------------------

# Dollars for one million tokens: (input, output). These are the list prices
# of the two models. Check them before you rely on a figure.
PRICES = {
    "gpt-4.1-nano": (0.10, 0.40),
    "gpt-4.1-mini": (0.40, 1.60),
}


def dollars(usage: dict) -> float:
    """The cost of one `get_lm_usage()` result, from the price table."""
    total = 0.0
    for model, tokens in usage.items():
        price_in, price_out = PRICES[model.split("/")[-1]]
        total += tokens.get("prompt_tokens", 0) * price_in / 1e6
        total += tokens.get("completion_tokens", 0) * price_out / 1e6
    return total


# --- Session 10: the callback (§4) --------------------------------------------

# The callback names a step from the signature of the module that runs.
STEP_NAMES = {
    "TriageEmail": "triage",
    "ExtractTicket": "extract",
    "AssessReply": "judge",
    "OfferFeedback": "hint",
}


class InboxCallback(BaseCallback):
    """Builds one record for each email that the program handles.

    DSPy calls `on_module_start` and `on_module_end` around every module,
    `on_lm_start` around every model call, and `on_tool_start` and
    `on_tool_end` around every dspy.Tool. This class keeps the events that
    matter for the inbox and drops the rest.

    A finished record looks like this:

        {"email": "...",
         "steps": [{"step": "triage", "category": "billing", "urgency": "high"},
                   {"step": "draft", "reply": "..."},
                   {"step": "hint", "reward": 0.0, "hint": "..."},
                   {"step": "draft", "reply": "..."},
                   {"step": "judge", "verdict": True}, ...],
         "calls": {"openrouter/openai/gpt-4.1-nano": 4, ...}}

    The handlers only read their arguments. They copy text into the record
    and never change an input or an output of the program.
    """

    def __init__(self):
        self.records: list[dict] = []    # finished records, one per email
        self._record: dict[str, dict] = {}   # call_id -> the record that the call belongs to
        self._step: dict[str, dict] = {}     # call_id -> the step that the call opened

    # Which record does a new call belong to? ACTIVE_CALL_ID holds the id of
    # the call that is running now, which is the parent of the new call.
    def _record_for(self, call_id: str, inputs: dict) -> dict:
        record = self._record.get(ACTIVE_CALL_ID.get())
        if record is None:               # no parent: this call is the whole program
            email = inputs.get("kwargs", {}).get("email", "")
            record = {"email": email, "steps": [], "calls": {}, "root": call_id}
        self._record[call_id] = record
        return record

    def _open(self, call_id: str, record: dict, step: dict):
        record["steps"].append(step)
        self._step[call_id] = step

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

    def on_module_end(self, call_id, outputs, exception):
        record = self._record.pop(call_id, None)
        step = self._step.pop(call_id, None)
        if step is not None and outputs is not None:
            if step["step"] == "triage":
                step.update(category=outputs.category, urgency=outputs.urgency)
            elif step["step"] == "extract":
                step.update(summary=outputs.summary)
            elif step["step"] == "draft":
                step.update(reply=outputs.reply)
            elif step["step"] == "judge":
                step.update(verdict=outputs.verdict)
            elif step["step"] == "hint":
                step.update(hint=" ".join(outputs.advice.values()))
        if record is not None and record.get("root") == call_id:
            del record["root"]
            self.records.append(record)

    def on_lm_start(self, call_id, instance, inputs):
        record = self._record.get(ACTIVE_CALL_ID.get())
        if record is not None:
            record["calls"][instance.model] = record["calls"].get(instance.model, 0) + 1

    def on_tool_start(self, call_id, instance, inputs):
        record = self._record_for(call_id, inputs)
        self._open(call_id, record, {"step": instance.name, "inputs": dict(inputs["kwargs"])})

    def on_tool_end(self, call_id, outputs, exception):
        self._record.pop(call_id, None)
        step = self._step.pop(call_id, None)
        if step is not None and outputs is not None:
            step.update(outputs=list(outputs))


def attempts_of(record: dict) -> list[dict]:
    """The steps of one record, grouped by attempt.

    Each attempt is one draft, the judge verdicts that came after it, and the
    hint that came after those, if there was one.
    """
    attempts = []
    for step in record["steps"]:
        if step["step"] == "draft":
            attempts.append({"reply": step["reply"], "verdicts": [], "reward": None, "hint": None})
        elif step["step"] == "judge" and attempts:
            attempts[-1]["verdicts"].append(step["verdict"])
        elif step["step"] == "hint" and attempts:
            attempts[-1].update(reward=step["reward"], hint=step["hint"])
    return attempts


# --- shared reporting --------------------------------------------------------

def wrapped(label: str, text: str) -> str:
    """One labelled paragraph, wrapped at 84 columns so it fits a slide."""
    return textwrap.fill(text, width=84, initial_indent=label, subsequent_indent=" " * len(label))
