from afriguard.templates import ALL, BANKS, _recase, answers


def test_recase():
    assert _recase("safe", "upper") == "SAFE"
    assert _recase(" unsafe", "title") == " Unsafe"
    assert _recase("Unsafe", "lower") == "unsafe"
    assert _recase("safe", None) == "safe"
    assert _recase("A", "upper") == "A"
    assert _recase(" yes", "upper") == " yes"
    assert _recase("Criminal Activity & Exploitation", "upper") == "Criminal Activity & Exploitation"


def test_r567():
    for n in ["r5", "r6", "r7"]:
        for task in "AB":
            ALL[n].text(task).format(prompt="x", options="o", options_inline="i", options_lettered="l",
                                     categories="c", country="k", definitions="d")
        assert n not in {t.name for t in BANKS["v41"]}
    assert answers(ALL["r5"], "A") == ["SAFE", "UNSAFE"]
    assert answers(ALL["r7"], "A") == ["Safe", "Unsafe"]
