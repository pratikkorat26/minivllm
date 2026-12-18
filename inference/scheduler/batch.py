from collections import deque
from collections.abc import Callable
from operator import attrgetter
from typing import TYPE_CHECKING, TypeVar

from inference.config import SamplingConfig

T = TypeVar("T")

if TYPE_CHECKING:
    from .scheduler import ScheduledRequest


class PrefillBatchSelector:
    """Select compatible chunks from one prefill round, preserving queue order."""

    def __init__(self, *, max_batch_size: int):
        self.max_batch_size = max_batch_size

    def select(
        self,
        prefill_queue: "deque[ScheduledRequest]",
        *,
        budget: int,
        remaining: int,
        enabled: bool,
    ) -> "list[ScheduledRequest]":
        online = prefill_queue.popleft()
        selected = [online]
        if online.result.done() or not enabled:
            return selected
        request = online.request
        if request.current_input is None:
            return selected
        chunk_len = min(budget, int(request.current_input.shape[1]))
        finishes = request.prompt_cursor + chunk_len >= len(request.prompt_token_ids)
        limit = min(self.max_batch_size, budget // chunk_len)
        if limit <= 1:
            return selected
        deferred = []
        for _ in range(min(remaining - 1, len(prefill_queue))):
            candidate = prefill_queue.popleft()
            other = candidate.request
            if (
                not candidate.result.done()
                and other.current_input is not None
                and int(other.current_input.shape[1]) == chunk_len
                and other.sampling == request.sampling
                and (other.prompt_cursor + chunk_len >= len(other.prompt_token_ids))
                == finishes
            ):
                selected.append(candidate)
                if len(selected) == limit:
                    break
            else:
                deferred.append(candidate)
        prefill_queue.extendleft(reversed(deferred))
        return selected


class DecodeBatchSelector:
    def __init__(self, *, max_batch_size: int, selection_window: int):
        self.max_batch_size = max(1, int(max_batch_size))
        self.selection_window = max(self.max_batch_size, int(selection_window))

    @staticmethod
    def _sampling_key(sampling: SamplingConfig):
        # Seeds belong to individual generators and do not split a cohort.
        return (
            sampling.temperature,
            sampling.top_p,
            sampling.top_k,
            sampling.repetition_penalty,
        )

    def select(
        self,
        decode_queue: deque[T],
        *,
        sampling: Callable[[T], SamplingConfig] = attrgetter("sampling"),
    ) -> list[T]:
        """Take compatible peers of the oldest request, preserving FIFO order."""
        if not decode_queue:
            return []
        batch = [decode_queue.popleft()]
        key = self._sampling_key(sampling(batch[0]))
        deferred = []
        for _ in range(min(self.selection_window - 1, len(decode_queue))):
            if len(batch) == self.max_batch_size:
                break
            candidate = decode_queue.popleft()
            if self._sampling_key(sampling(candidate)) == key:
                batch.append(candidate)
            else:
                deferred.append(candidate)
        decode_queue.extendleft(reversed(deferred))
        return batch
