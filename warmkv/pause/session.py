"""An agent that is waiting for a tool to finish."""

from dataclasses import dataclass


@dataclass(eq=False)
class PausedSession:
    """
    tokens: every token whose keys and values we have.
    blocks: the pool blocks that hold them.
    """

    session_id: str
    tokens: list[int]
    blocks: list[int]
    paused_at: float
    tool_name: str | None = None
