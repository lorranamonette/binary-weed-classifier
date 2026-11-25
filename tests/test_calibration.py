import numpy as np

from kudzu.classifier.calibration import reliability


def test_reliability():
    # 10 photos scored 0.2 of which 2 are kudzu, 10 scored 0.9 of which 9 are: perfectly calibrated
    scores = np.array([0.2] * 10 + [0.9] * 10)
    y = np.array([True] * 2 + [False] * 8 + [True] * 9 + [False])
    confidence, observed, count, ece = reliability(y, scores)
    assert np.allclose(confidence, [0.2, 0.9]) and np.allclose(observed, [0.2, 0.9])
    assert list(count) == [10, 10] and ece < 1e-9

    # every photo scored 0.9 but only half are kudzu: off by 0.4
    assert abs(reliability(np.array([True, False] * 5), np.full(10, 0.9))[3] - 0.4) < 1e-9
