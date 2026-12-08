"""Point 6 (§7): watch the reply as it forms.

`dspy.streamify` wraps a program. The wrapped program returns a stream in
place of a prediction. Three kinds of item come out of the stream:

  StatusMessage    a line of text that says what the program does now
  StreamResponse   a piece of one output field, as the model writes it
  Prediction       the final result, which is the last item

A StreamListener names the output field to follow. Here it is `reply`, the
field that the draft step writes.

The script has three parts:
  1. the observed inbox, cache off: status messages, then pieces of the reply
  2. the same program, cache on: a cache hit has no pieces to send
  3. the Refine program, cache off: what the stream shows of the three attempts
"""

import time

import dspy
from dspy.streaming import StatusMessage, StatusMessageProvider, StreamListener, StreamResponse

from common import EMAIL, HINT_LM, TASK_LM, ObservedInbox, refine_inbox, wrapped


class InboxStatus(StatusMessageProvider):
    """Status lines for the search step. §5 made the search a dspy.Tool, and a
    status message is one more thing that DSPy can report about a tool."""

    def tool_start_status_message(self, instance, inputs):
        return "Searching the help center ..."

    def tool_end_status_message(self, outputs):
        return f"Found {len(outputs)} passages. Writing the reply ..."


def watch(program, reuse: bool = False, show: int = 6):
    """Run one email through a streamified program and print what comes out."""
    listener = StreamListener(signature_field_name="reply", allow_reuse=reuse)
    stream = dspy.streamify(program, stream_listeners=[listener],
                            status_message_provider=InboxStatus(), async_streaming=False)
    start = time.perf_counter()
    pieces, final = [], None
    for item in stream(email=EMAIL):
        clock = time.perf_counter() - start
        if isinstance(item, StatusMessage):
            print(f"  {clock:5.2f}s  status  {item.message}")
        elif isinstance(item, StreamResponse):
            pieces.append((clock, item.chunk))
            if len(pieces) <= show:
                print(f"  {clock:5.2f}s  piece   {item.chunk!r}")
        elif isinstance(item, dspy.Prediction):
            final = item
            if len(pieces) > show:
                print(f"         ...     {len(pieces) - show} more pieces")
            print(f"  {clock:5.2f}s  final   Prediction")
    return pieces, final


def report(pieces, final):
    print(f"pieces of the reply : {len(pieces)}")
    if pieces:
        print(f"first piece after   : {pieces[0][0]:.2f}s")
        print(wrapped("the pieces, joined  : ", "".join(text for _, text in pieces).strip()))
    print(wrapped("the final reply     : ", final.reply))


dspy.configure(lm=TASK_LM)

print("--- the observed inbox, cache off ---")
live = ObservedInbox()
live.set_lm(TASK_LM.copy(cache=False))
report(*watch(live))

print("\n--- the same program, cache on, second run ---")
cached = ObservedInbox()
cached(email=EMAIL)                 # this run fills the cache if it is empty
report(*watch(cached))

print("\n--- the Refine program, cache off ---")
looped = refine_inbox(TASK_LM.copy(cache=False), inbox=ObservedInbox())
with dspy.context(lm=HINT_LM):
    pieces, final = watch(looped, reuse=True)
report(pieces, final)
