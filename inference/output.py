"""Format final results and immutable streaming prefixes on the scheduler thread."""

import time

from .types import GenerateResult, RequestState, StreamingTextState


def result(tokenizer, request: RequestState) -> GenerateResult:
    first = request.first_scheduled_at_s or request.created_at_s
    finished = request.finished_at_s or time.perf_counter()
    text_ids = list(request.generated_ids)
    if (
        request.stop_reason == "eos"
        and text_ids
        and text_ids[-1] == request.eos_token_id
    ):
        text_ids.pop()
    model_s = request.prefill_time_s + request.decode_time_s
    return GenerateResult(
        request_id=request.request_id,
        text=tokenizer.decode(text_ids) if text_ids else "",
        token_ids=list(request.generated_ids),
        stop_reason=request.stop_reason or "error",
        error_message=request.error_message,
        queue_wait_s=max(0.0, first - request.created_at_s),
        prefill_s=request.prefill_time_s,
        decode_s=request.decode_time_s,
        total_latency_s=max(0.0, finished - request.created_at_s),
        model_tokens_per_s=0.0
        if model_s <= 0
        else len(request.generated_ids) / model_s,
        prefill_steps=request.prefill_steps,
        decode_steps=request.decode_steps,
        ttft_s=None
        if request.first_token_at_s is None
        else request.first_token_at_s - request.created_at_s,
        tpot_s=None
        if len(request.generated_ids) < 2
        else (request.last_token_at_s - request.first_token_at_s)
        / (len(request.generated_ids) - 1),
    )


def token_text(
    tokenizer,
    incremental: bool,
    request: RequestState,
    *,
    token_count: int | None = None,
    finished=None,
) -> str:
    if not request.generated_ids or token_count == 0:
        return ""
    count = len(request.generated_ids) if token_count is None else token_count
    if request.generated_ids[count - 1] == request.eos_token_id:
        count -= 1
    if finished is None:
        finished = request.status != "active"
    if incremental and request.streaming_text is None:
        factory = getattr(tokenizer, "create_stream_decoder", None)
        decoder = factory() if factory is not None else None
        if decoder is not None:
            request.streaming_text = StreamingTextState(decoder)
    state = request.streaming_text
    if state is not None and not finished:
        # Prefixes are immutable even if the worker appends a newer token.
        # Decode only the suffix; do not copy or decode the entire history.
        suffix = request.generated_ids[state.consumed_tokens : count]
        state.pending_text += state.decode(suffix) if suffix else ""
        state.consumed_tokens = count
        if state.pending_text.endswith("\ufffd"):
            return ""
        delta, state.pending_text = state.pending_text, ""
        state.emitted_chars += len(delta)
        return delta
    # Decode once at completion to flush an unfinished UTF-8 tail. Generic
    # tokenizers without incremental support retain their existing behavior.
    text = tokenizer.decode(request.generated_ids[:count])
    if text.endswith("\ufffd") and not finished:
        return ""
    emitted_chars = (
        state.emitted_chars if state is not None else len(request.emitted_text)
    )
    delta = text[emitted_chars:]
    if state is not None:
        state.emitted_chars = len(text)
    request.emitted_text = text
    return delta
