"""Regression tests for include_reasoning=False in Harmony /v1/responses.

Fixes https://github.com/vllm-project/vllm/issues/75987

When serving Harmony / gpt-oss models through the Python /v1/responses
entrypoint, ResponsesRequest.include_reasoning=False was silently ignored in
both non-streaming and streaming modes: the analysis chain-of-thought was
still returned as a ResponseReasoningItem, reasoning SSE events were emitted,
and the visible assistant message was shifted from output_index=0 to
output_index=1.
"""

from openai_harmony import Author, Message, Role, TextContent

from vllm.entrypoints.openai.responses.harmony import harmony_to_response_output
from vllm.entrypoints.openai.responses.streaming_events import (
    StreamingState,
    emit_content_delta_events,
    emit_previous_item_done_events,
)
from vllm.parser.harmony import Segment


def _reasoning_message(text: str = "thinking about it") -> Message:
    msg = Message.from_role_and_content(Role.ASSISTANT, TextContent(text=text))
    return msg.with_channel("analysis")


def _reasoning_segment(delta: str = "thinking about it") -> Segment:
    return Segment(channel="analysis", recipient=None, delta=delta)


def test_harmony_to_response_output_respects_include_reasoning():
    msg = _reasoning_message()
    # Default / True: reasoning item is produced (historical behavior).
    items_on = harmony_to_response_output(msg, frozenset(), include_reasoning=True)
    assert len(items_on) == 1
    assert items_on[0].type == "reasoning"
    # False: reasoning item is suppressed.
    items_off = harmony_to_response_output(msg, frozenset(), include_reasoning=False)
    assert items_off == []


def test_harmony_to_response_output_default_preserves_reasoning():
    msg = _reasoning_message()
    items = harmony_to_response_output(msg, frozenset())
    assert len(items) == 1
    assert items[0].type == "reasoning"


def test_emit_content_delta_events_respects_include_reasoning():
    seg = _reasoning_segment()
    state_on = StreamingState()
    events_on = emit_content_delta_events(seg, state_on, frozenset(), include_reasoning=True)
    assert len(events_on) >= 1
    assert state_on.sent_output_item_added is True

    state_off = StreamingState()
    events_off = emit_content_delta_events(seg, state_off, frozenset(), include_reasoning=False)
    assert events_off == []
    # No item was added, so the output_index must not advance for the
    # suppressed reasoning item (prevents the assistant message shifting
    # from output_index=0 to output_index=1).
    assert state_off.sent_output_item_added is False
    assert state_off.current_output_index == 0


def test_emit_previous_item_done_events_respects_include_reasoning():
    msg = _reasoning_message()
    # Simulate that a delta for this item was already streamed so the
    # done-events dispatcher does not short-circuit on the no-delta guard.
    state_on = StreamingState()
    state_on.sent_output_item_added = True
    state_on.current_item_id = "rs_test"
    events_on = emit_previous_item_done_events(msg, state_on, frozenset(), include_reasoning=True)
    assert len(events_on) >= 1

    state_off = StreamingState()
    state_off.sent_output_item_added = True
    state_off.current_item_id = "rs_test"
    events_off = emit_previous_item_done_events(msg, state_off, frozenset(), include_reasoning=False)
    assert events_off == []
