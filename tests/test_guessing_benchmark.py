from benchmarks.guessing import THINGS, WAYS_TO_GUESS, ask_for_an_edit, measure_guessing


def _encode_chat(messages: list[dict]) -> list[int]:
    return [byte % 97 for byte in messages[0]["content"].encode()]


def test_measures_every_way_to_guess(model):
    results = measure_guessing(model, _encode_chat, reply_counts=(1, 2), rounds=3)
    assert len(results) == 2 * len(WAYS_TO_GUESS)
    for row in results.values():
        assert 0 < row["lowest"] <= row["middle"] <= row["highest"]


def test_every_agent_edits_different_code():
    questions = {str(ask_for_an_edit(thing)) for thing in THINGS}
    assert len(questions) == len(THINGS) == 32
