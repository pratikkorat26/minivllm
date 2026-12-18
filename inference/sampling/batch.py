"""Sampling for an already compatible cohort, with private request RNGs."""

import torch

from ..types import RequestState
from .sampler import apply_repetition_penalty_, sample_next_token


def _history_mask(request: RequestState, row: torch.Tensor) -> torch.Tensor:
    if request.penalty_mask is None:
        # First sample runs while the uploaded prompt is still alive.
        mask = torch.zeros_like(row, dtype=torch.bool)
        mask[request.prompt_tensor] = True
        request.penalty_mask = mask
    return request.penalty_mask


def sample_batch(logits: torch.Tensor, requests: list[RequestState]) -> torch.Tensor:
    scores = logits[:, -1, :]
    sampling = requests[0].sampling
    if sampling.repetition_penalty > 1:
        masks = torch.stack(
            [_history_mask(r, scores[i]) for i, r in enumerate(requests)]
        )
        scores = apply_repetition_penalty_(
            scores.clone(), masks, sampling.repetition_penalty
        )

    if sampling.temperature == 0:
        return scores.argmax(dim=-1, keepdim=True)

    def draw(rows, generator=None):
        return sample_next_token(
            rows,
            temperature=sampling.temperature,
            top_p=sampling.top_p,
            top_k=sampling.top_k,
            generator=generator,
        )

    if all(r.sampling_generator is None for r in requests):
        return draw(scores)
    return torch.cat(
        [draw(scores[i : i + 1], r.sampling_generator) for i, r in enumerate(requests)]
    )
