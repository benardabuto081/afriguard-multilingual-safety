from afriguard.templates import BANKS


def test_v51():
    assert len(BANKS["v51"]) == 54
    assert sum(t.name.startswith("t") for t in BANKS["v51"]) == 32
    assert {"p1", "p5", "u1", "q1"} <= {t.name for t in BANKS["v51"]}
