import pytest

from warmkv.pause.costs import PauseCosts
from warmkv.pause.session import PausedSession


def _paused(tool_name: str | None = None, **changes) -> PausedSession:
    return PausedSession("agent", [], [], paused_at=100.0, tool_name=tool_name, **changes)


def test_the_first_measurement_replaces_the_guess():
    costs = PauseCosts()
    costs.record_model_step(num_tokens=512, seconds=0.5)
    assert costs.seconds_to_read_again(2048) == pytest.approx(2.0)


def test_later_measurements_move_the_average_slowly():
    costs = PauseCosts()
    costs.record_load(num_bytes=1000, seconds=1)
    costs.record_load(num_bytes=2000, seconds=1)
    assert costs.seconds_to_load(1300) == pytest.approx(1.0)


def test_steps_that_only_write_replies_are_ignored():
    costs = PauseCosts()
    before = costs.seconds_to_read_again(1000)
    costs.record_model_step(num_tokens=8, seconds=1)
    assert costs.seconds_to_read_again(1000) == before


def test_each_tool_has_its_own_usual_time():
    costs = PauseCosts()
    costs.record_tool("search", 1)
    costs.record_tool("run_tests", 60)
    assert costs.seconds_until_return(_paused("search"), now=100.4) == pytest.approx(0.6)
    assert costs.seconds_until_return(_paused("run_tests"), now=110) == pytest.approx(
        costs._tool_seconds["run_tests"].value - 10
    )


def test_a_tool_that_is_late_is_expected_to_stay_late():
    costs = PauseCosts()
    costs.record_tool("search", 1)
    assert costs.seconds_until_return(_paused("search"), now=130) == 30


def test_an_agent_that_is_back_needs_no_more_time():
    assert PauseCosts().seconds_until_return(_paused(is_back=True), now=130) == 0
