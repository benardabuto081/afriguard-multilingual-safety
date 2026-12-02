from afriguard.splits import grouped_dev_ids


def test_fraction_and_determinism():
    ids = {"a": {f"i{n}" for n in range(2000)}, "b": {f"i{n}" for n in range(1000, 3000)}}
    d1 = grouped_dev_ids(ids, 0.12, 7)
    assert d1 == grouped_dev_ids(ids, 0.12, 7)
    assert 0.09 < len(d1) / 3000 < 0.15
    assert grouped_dev_ids(ids, 0.12, 8) != d1
