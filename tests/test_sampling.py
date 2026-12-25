import mlx.core as mx
import pytest

from warmkv.sampling import SamplingParams, filtered_logits, sample

SCORES = mx.log(mx.array([0.5, 0.3, 0.15, 0.05]))


def test_temperature_zero_takes_the_best_token():
    assert sample(SCORES[None], [SamplingParams()]).tolist() == [0]


def test_rows_use_their_own_settings():
    mx.random.seed(0)
    params = [SamplingParams(temperature=0), SamplingParams(temperature=1)] * 500
    picks = sample(mx.broadcast_to(SCORES, (1000, 4)), params).tolist()

    assert set(picks[0::2]) == {0}
    assert set(picks[1::2]) == {0, 1, 2, 3}


def test_random_picks_follow_the_probabilities():
    mx.random.seed(0)
    rows = 20000
    picks = sample(mx.broadcast_to(SCORES, (rows, 4)), [SamplingParams(temperature=1)] * rows)
    share_of_first = (picks == 0).sum().item() / rows
    assert share_of_first == pytest.approx(0.5, abs=0.02)


@pytest.mark.parametrize("top_p, allowed", [(0.4, 1), (0.6, 2), (0.9, 3), (1.0, 4)])
def test_top_p_keeps_the_smallest_set_that_reaches_it(top_p, allowed):
    params = [SamplingParams(temperature=1, top_p=top_p)]
    kept = filtered_logits(SCORES[None], params) > -mx.inf
    assert kept.sum().item() == allowed


@pytest.mark.parametrize("bad", [{"max_tokens": 0}, {"temperature": -1}, {"top_p": 0}])
def test_bad_settings_are_rejected(bad):
    with pytest.raises(ValueError):
        SamplingParams(**bad)
