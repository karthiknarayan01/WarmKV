"""Approach 1: leave the KV cache in memory."""

from warmkv.pause.approach import PauseApproach
from warmkv.pause.session import PausedSession


class KeepInMemory(PauseApproach):
    """The agent continues at once when its tool is done. Its memory helps nobody until then."""

    def move_out(self, session: PausedSession) -> None:
        """Never give the blocks away. New requests have to wait."""
