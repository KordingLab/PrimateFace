"""Regression tests for MedianSavgolSmoother (2026-11): NaN crash on low-confidence keypoints, causal lag, int input."""

import numpy as np

from primateface._smooth import MedianSavgolSmoother


def _run(xs, scores, thr=0.3):
    s = MedianSavgolSmoother()
    return np.array([s.update(0, np.array([[x, 200.0]]), np.array([sc]), kpt_thr=thr)[0] for x, sc in zip(xs, scores)])


def test_low_confidence_keypoint_does_not_crash():
    xs = 100 + 10 * np.arange(25.0)
    sc = np.full(25, 0.9)
    sc[[12, 13, 20]] = 0.1                              # SciPy >= 1.11 used to raise ValueError (NaN in savgol interp)
    out = _run(xs, sc)
    assert np.isfinite(out).all()
    assert out[12, 0] == xs[12] and out[20, 0] == xs[20]   # low-confidence current point returned raw


def test_no_lag_on_linear_motion():
    xs = 100 + 10 * np.arange(20.0)                       # face moving 10 px/frame
    out = _run(xs, np.full(20, 0.9))
    np.testing.assert_allclose(out[7:, 0], xs[7:], atol=1e-6)   # old zero-padded medfilt lagged by ~20 px
    np.testing.assert_allclose(out[:, 1], 200.0)


def test_spike_does_not_persist():
    # A causal filter cannot tell a one-frame spike from a real jump on the frame it happens (it passes through, as
    # before); it must be gone on the next frame and must not drag later frames.
    rng = np.random.default_rng(0)
    xs = 300 + rng.normal(0, 2, 40)
    xs[25] += 60
    out = _run(xs, np.full(40, 0.9))
    assert np.all(np.abs(out[26:, 0] - 300) < 10)


def test_default_reduces_jitter_without_lag():
    from primateface._constants import DEFAULT_SAVGOL_ORDER
    assert DEFAULT_SAVGOL_ORDER == 1 and MedianSavgolSmoother().savgol_order == 1
    rng = np.random.default_rng(1)
    truth = 100 + 10 * np.arange(300.0)
    xs = truth + rng.normal(0, 2, 300)
    s = MedianSavgolSmoother()
    out = np.array([s.update(0, np.array([[x, 0.0]]), np.array([0.9]))[0, 0] for x in xs])
    e, e_raw = (out - truth)[20:], (xs - truth)[20:]
    assert np.sqrt((e ** 2).mean()) < 0.8 * np.sqrt((e_raw ** 2).mean()) and abs(e.mean()) < 0.5


def test_integer_keypoints_and_all_low_confidence():
    s = MedianSavgolSmoother()
    for _ in range(10):
        r = s.update(1, np.array([[100, 200], [150, 250]]), np.array([0.9, 0.1]))
    assert r.dtype.kind == 'f' and np.isfinite(r).all()
    assert tuple(r[1]) == (150.0, 250.0)
