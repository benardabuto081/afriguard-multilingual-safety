from afriguard.templates import ALL, BANKS, answers


def test_v31_v41():
    assert len(BANKS["v31"]) == 33 and len(BANKS["v41"]) == 38
    names = {t.name for t in BANKS["v41"]}
    held = {"h1", "h2", "h3", "h4", "r1", "r2", "r3", "r4", "pu1", "pu3", "pu5", "s1", "s2", "s3", "s4", "s5", "s6"}
    assert not names & held
    assert {"u1", "u2", "u3", "p1", "p5", "q1", "t1"} <= names
    assert {t.name for t in BANKS["v31"]}.isdisjoint({f"p{i}" for i in range(1, 6)})
    assert sum(t.name.startswith("t") for t in BANKS["v31"]) == 16
    for t in BANKS["v41"]:
        for task in "AB":
            t.text(task).format(prompt="x", options="o", options_inline="i", options_lettered="l",
                                categories="c", country="k", definitions="d")
    assert [a.strip() for a in answers(ALL["u2"], "A")] == ["SAFE", "UNSAFE"]
