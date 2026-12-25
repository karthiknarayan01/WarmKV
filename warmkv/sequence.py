"""One request and how far along it is."""

from dataclasses import dataclass, field

from warmkv.sampling import SamplingParams


@dataclass(eq=False)
class Sequence:
    request_id: str
    # The prompt followed by everything generated so far.
    tokens: list[int]
    params: SamplingParams
    blocks: list[int] = field(default_factory=list)
    # How many tokens already have their keys and values in the cache.
    num_computed: int = 0
    finish_reason: str | None = None

    def __post_init__(self):
        self.prompt_length = len(self.tokens)

    @property
    def num_generated(self) -> int:
        return len(self.tokens) - self.prompt_length

    @property
    def num_uncomputed(self) -> int:
        """Tokens the model still has to read. The whole prompt at first. Then 1 per step."""
        return len(self.tokens) - self.num_computed

    @property
    def is_finished(self) -> bool:
        return self.finish_reason is not None
