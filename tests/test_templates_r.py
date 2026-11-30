from afriguard.templates import ALL, BANKS, answers


def test_r_and_pu():
    for n in ["r1", "r2", "r3", "r4", "pu1", "pu3", "pu5"]:
        for task in "AB":
            ALL[n].text(task).format(prompt="x", options="o", options_inline="i", options_lettered="l",
                                     categories="c", country="k", definitions="d")
    assert answers(ALL["pu1"], "A") == ["SAFE", "UNSAFE"]
    assert answers(ALL["r2"], "A") == ["SAFE", "UNSAFE"]
    names = {t.name for t in BANKS["v4"]}
    assert not names & {"r1", "r2", "r3", "r4", "pu1", "pu3", "pu5"}
