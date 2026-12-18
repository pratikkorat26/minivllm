"""Greedy prompt lookup. Only model-verified tokens leave this module."""

from collections.abc import Callable

import torch

from .kv.model_cache import ModelCache
from .types import RequestState


class NGramIndex:
    """Index only suffixes with a known successor, preferring longer matches."""

    def __init__(self, prompt: list[int]):
        self._tokens = list(prompt)
        self._next: dict[tuple[int, ...], int] = {}
        self._indexed = 2
        self._prompt_length = len(prompt)

    def propose(
        self, generated: list[int], limit: int, *, selective: bool = False
    ) -> list[int]:
        # Catch up from committed history, including ordinary and batched steps
        # between speculative rounds. Never index unverified draft tokens.
        tokens = self._tokens
        tokens.extend(generated[len(tokens) - self._prompt_length :])
        for pos in range(self._indexed, len(tokens)):
            self._next[tuple(tokens[pos - 2 : pos])] = pos
            if pos >= 3:
                self._next[tuple(tokens[pos - 3 : pos])] = pos
        self._indexed = max(2, len(tokens))
        for size in (3, 2):
            pos = self._next.get(tuple(tokens[-size:]))
            if pos is None:
                continue
            # A short phrase copied from the question is weak evidence that
            # the answer will continue like the prompt. Require four tokens
            # there, but keep bigrams within the answer and across its start.
            if (
                selective
                and pos <= self._prompt_length
                and len(generated) >= 2
                and (pos < 4 or tokens[pos - 4 : pos] != tokens[-4:])
            ):
                continue
            return tokens[pos : pos + limit]
        return []


def propose(request: RequestState, limit: int) -> list[int]:
    if request.draft_index is None:
        request.draft_index = NGramIndex(request.prompt_token_ids)
    return request.draft_index.propose(request.generated_ids, limit, selective=True)


def verify(
    request: RequestState,
    draft: list[int],
    cache: ModelCache,
    forward: Callable[..., torch.Tensor],
    read_ids: Callable[[torch.Tensor], list[int]],
) -> tuple[list[int], torch.Tensor]:
    """Verify in parallel, retaining the accepted state when history permits."""
    current = request.current_input
    inputs = torch.cat((current, current.new_tensor([draft])), dim=1)
    rewind = cache.checkpoint(request, inputs.shape[1])
    logits = forward([request], logits_last_only=False, input_batch=inputs)
    predictions = logits[0].argmax(dim=-1)
    ids = read_ids(predictions)
    accepted = 0
    for actual, proposed in zip(ids, draft):
        if actual != proposed:
            break
        accepted += 1

    # The mismatch (or bonus token) is the next input, not yet in KV.
    count = accepted + 1
    if accepted < len(draft) and not rewind(count):
        forward([request], compute_logits=False, input_batch=inputs[:, :count])
    return ids[:count], predictions[accepted:count].unsqueeze(0)
