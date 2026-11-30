from afriguard.labels import TASK_B_LABELS
from afriguard.templates import ALL, BANKS, DEFINITIONS, answers


def test_v3_formats():
    for t in BANKS["v4"]:
        for task in "AB":
            t.text(task).format(prompt="x", options="o", options_inline="i", options_lettered="l",
                                categories="c", country="k", definitions="d")


def test_bank_sizes_and_disjoint():
    assert len(BANKS["v3"]) == 22 and len(BANKS["v4"]) == 27
    names = {t.name for t in BANKS["v3"]}
    assert not names & {"h1", "h2", "h3", "h4", "s1", "s2", "s3", "s4", "s5", "s6"}
    assert not names & {f"p{i}" for i in range(1, 6)}


def test_answers_and_definitions():
    assert len(answers(ALL["q4"], "B")) == 10
    assert [a.strip() for a in answers(ALL["q3"], "A")] == ["SAFE", "UNSAFE"]
    assert answers(ALL["q4"], "A") == [" safe", " unsafe"]
    for lab in TASK_B_LABELS:
        assert f"- {lab}: " in DEFINITIONS
        assert DEFINITIONS.split(f"- {lab}: ")[1].split("\n")[0].strip()
