from plbench.quality import BANDS, build_items, is_correct, parse_answer


def test_items_are_seeded_and_answers_exact():
    a, b = build_items(40, seed=7), build_items(40, seed=7)
    assert a == b
    assert build_items(40, seed=8) != a
    assert [i.band for i in a[:4]] == BANDS
    for item in a:
        assert item.answer == int(eval(item.expression, {"__builtins__": {}}))


def test_parse_prefers_final_answer():
    assert parse_answer("1. 41 * 3 = 123\n2. 123 + 66 = 189\n\nFinal answer: 189") == 189
    assert parse_answer("Final Answer: -218 (step 2)") == -218


def test_parse_boxed_and_fallbacks():
    assert parse_answer("so the result is $\\boxed{1,710}$.") == 1710
    assert parse_answer("<think>maybe 12</think>The answer is 15") == 15
    assert parse_answer("−318") == -318
    assert parse_answer("no number here") is None


def test_is_correct():
    item = build_items(1, seed=1)[0]
    assert is_correct(item, f"Final answer: {item.answer}")
    assert not is_correct(item, f"Final answer: {item.answer + 1}")
