"""The checkpoint rule's shortlist logic (sweep_readout.select) on synthetic S values."""


from inek3.ecg.sweep_readout import select

COMPETE = [615, 820, 1025, 1230, 1435, 1640]
ALL = dict.fromkeys(COMPETE, True)


def test_lone_winner_skips_stage_a():
    s = {615: 0.680, 820: 0.690, 1025: 0.700, 1230: 0.705, 1435: 0.712, 1640: 0.730}
    r = select(s, ALL, COMPETE)
    assert r["c_star"] == 1640 and r["shortlist"] == [1640]
    assert r["decision"] == "skip stage A, lock C1640"


def test_two_earlier_within_margin_closest_first():
    s = {615: 0.700, 820: 0.712, 1025: 0.719, 1230: 0.722, 1435: 0.640, 1640: 0.600}
    r = select(s, ALL, COMPETE)
    # c* = 1230 (0.722); within 1.5 points and earlier: 1025 (0.3), 820 (1.0), 615 (2.2, out). Later ones never join.
    assert r["c_star"] == 1230 and r["shortlist"] == [1230, 1025, 820]


def test_tie_resolves_to_later_and_gates_and_missing():
    s = {615: 0.730, 820: None, 1025: 0.7295, 1230: 0.7301, 1435: 0.7300, 1640: 0.760}
    gates = {**ALL, 1640: False}  # the best S fails a gate
    r = select(s, gates, COMPETE)
    # best passing 1230 (0.7301); 615, 1025 and 1435 are within 0.1 point, so the latest, 1435, is c*.
    assert r["c_star"] == 1435 and set(r["tied_with"]) == {615, 1025, 1230}
    assert r["shortlist"][0] == 1435 and len(r["shortlist"]) == 3 and 820 not in r["shortlist"]


if __name__ == "__main__":  # no pytest on every laptop: run the three tests directly
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
