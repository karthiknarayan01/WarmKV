"""Approach 2: give the memory away and read the history again later."""

from warmkv.pause.approach import PauseApproach
from warmkv.pause.session import PausedSession


class Drop(PauseApproach):
    """The blocks go back as soon as the agent pauses.

    With prefix caching this is what vLLM does by default. The blocks stay readable until
    someone else needs them. If the agent is quick it may still find them. If not the model
    has to read the whole history again.
    """

    def on_pause(self, session: PausedSession) -> None:
        self.move_out(session)

    def move_out(self, session: PausedSession) -> None:
        self._allocator.release(session.blocks)
        session.blocks = []
        session.tokens = []
