"""One request and how far along it is."""

from dataclasses import dataclass, field

from warmkv.kv.prefix_cache import hash_blocks
from warmkv.sampling import SamplingParams

# Stands in for a token the GPU is still working on.
PENDING = -1


@dataclass(eq=False)
class Sequence:
    request_id: str
    # The prompt followed by everything generated so far.
    tokens: list[int]
    params: SamplingParams
    # Requests of the same agent share a session id. The agent pauses after each request.
    session_id: str | None = None
    # The tool the agent waits for after this request. None if we don't know.
    tool_name: str | None = None
    blocks: list[int] = field(default_factory=list)
    # One hash for each full block. Used to find blocks with the same content.
    block_hashes: list[bytes] = field(default_factory=list)
    # How many tokens already have their keys and values in the cache.
    num_computed: int = 0
    # What we think comes next. We remember it even if there was no room to try it.
    guesses: list[int] = field(default_factory=list)
    # How often a guess for this reply is right. We learn the real number as we go.
    guess_hit_rate: float = 0.5
    finish_reason: str | None = None

    def __post_init__(self):
        self.prompt_length = len(self.tokens)

    def hash_full_blocks(self, block_size: int) -> int:
        """Update `block_hashes`. Returns how many full blocks are already computed."""
        num_known = len(self.tokens) - (self.tokens[-1] == PENDING)
        if num_known // block_size > len(self.block_hashes):
            tokens = self.tokens[:num_known]
            self.block_hashes = hash_blocks(tokens, block_size, self.block_hashes)
        return min(num_known, self.num_computed) // block_size

    @property
    def num_generated(self) -> int:
        return len(self.tokens) - self.prompt_length

    @property
    def has_all_tokens(self) -> bool:
        """True once every token it may generate exists or is on its way."""
        return self.num_generated >= self.params.max_tokens

    @property
    def num_uncomputed(self) -> int:
        """Tokens the model still has to read. The whole prompt at first. Then 1 per step."""
        return len(self.tokens) - self.num_computed

    def learn_from(self, tokens: list[int]) -> None:
        """Compare our guesses with the real tokens. New results count more than old ones.

        This also works for guesses we did not try. So we notice when a reply starts to repeat
        itself even if we stopped guessing for it.
        """
        for guess, token in zip(self.guesses, tokens, strict=False):
            is_right = guess == token
            self.guess_hit_rate += 0.1 * (is_right - self.guess_hit_rate)
            if not is_right:
                break  # The guesses after a wrong one make no sense anymore.

    @property
    def is_finished(self) -> bool:
        return self.finish_reason is not None
