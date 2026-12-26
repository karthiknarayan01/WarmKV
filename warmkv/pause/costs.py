"""Measures what it costs to bring a paused agent back on this machine.

Every Mac is different. So we never assume a speed. We start with a rough guess and correct
it each time we really read a prompt, use the disk or see a tool finish.
"""

from collections import defaultdict

from warmkv.pause.session import PausedSession

# A step with fewer tokens than this mostly writes replies. It says little about how fast
# prompts are read.
SMALLEST_PROMPT_STEP = 64


class RunningAverage:
    """An average where new measurements count more than old ones."""

    def __init__(self, first_guess: float, weight: float = 0.3):
        self.value = first_guess
        self._weight = weight
        self._is_guess = True

    def add(self, measurement: float) -> None:
        if self._is_guess:
            self.value = measurement
            self._is_guess = False
        else:
            self.value += self._weight * (measurement - self.value)


class PauseCosts:
    def __init__(self):
        self._prompt_tokens_per_second = RunningAverage(500)
        self._read_bytes_per_second = RunningAverage(3e9)
        self._write_bytes_per_second = RunningAverage(2e9)
        self._unpack_bytes_per_second = RunningAverage(10e9)
        self._any_tool_seconds = RunningAverage(5)
        self._tool_seconds = defaultdict(lambda: RunningAverage(self._any_tool_seconds.value))

    def seconds_to_read_again(self, num_tokens: int) -> float:
        return num_tokens / self._prompt_tokens_per_second.value

    def seconds_to_load(self, num_bytes: int) -> float:
        return num_bytes / self._read_bytes_per_second.value

    def seconds_to_save(self, num_bytes: int) -> float:
        return num_bytes / self._write_bytes_per_second.value

    def seconds_to_unpack(self, num_bytes: int) -> float:
        return num_bytes / self._unpack_bytes_per_second.value

    def seconds_until_return(self, session: PausedSession, now: float) -> float:
        """Guess how much longer the agent's tool will run."""
        if session.is_back:
            return 0.0
        waited = now - session.paused_at
        usual = self._usual_tool_seconds(session.tool_name)
        # If a tool already takes longer than usual then something is slow. The longer it has
        # taken so far the longer we expect it to go on.
        return usual - waited if waited < usual else waited

    def _usual_tool_seconds(self, tool_name: str | None) -> float:
        if tool_name in self._tool_seconds:
            return self._tool_seconds[tool_name].value
        return self._any_tool_seconds.value

    def record_model_step(self, num_tokens: int, seconds: float) -> None:
        if num_tokens >= SMALLEST_PROMPT_STEP:
            self._prompt_tokens_per_second.add(num_tokens / seconds)

    def record_load(self, num_bytes: int, seconds: float) -> None:
        self._read_bytes_per_second.add(num_bytes / seconds)

    def record_save(self, num_bytes: int, seconds: float) -> None:
        self._write_bytes_per_second.add(num_bytes / seconds)

    def record_unpack(self, num_bytes: int, seconds: float) -> None:
        self._unpack_bytes_per_second.add(num_bytes / seconds)

    def record_tool(self, tool_name: str | None, seconds: float) -> None:
        self._any_tool_seconds.add(seconds)
        if tool_name:
            self._tool_seconds[tool_name].add(seconds)
