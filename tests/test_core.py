import numpy as np
import pytest

from gestureos import dataset, model, settings
from gestureos.features import FEATURE_LEN, extract, palm_size, tip_distance
from gestureos.gestures import *  # noqa: F403
from gestureos.poses import POSES, rules_classify
from helpers import make_hand, noisy

S = settings.Settings()


def test_settings_roundtrip(tmp_path):
    p = tmp_path / "s.json"
    settings.save(settings.Settings(camera_index=2), p)
    assert settings.load(p) == settings.Settings(camera_index=2)
    assert settings.load(tmp_path / "none.json") == S


def test_features_invariant():
    lm = make_hand("pinch_index")
    f = extract(lm)
    assert f.shape == (FEATURE_LEN,)
    assert np.allclose(f, extract(lm + (0.3, 0.2, 0.05)))
    assert np.allclose(f, extract(lm * 2.5))
    assert palm_size(lm) == pytest.approx(1)
    assert tip_distance(lm * 3, 4, 8) == pytest.approx(tip_distance(lm, 4, 8))


@pytest.mark.parametrize("pose", POSES)
def test_rules(pose):
    lm = make_hand(pose) * 0.2 + (0.4, 0.6, 0)
    assert rules_classify(lm, S) == (pose, 0.0 if pose == "none" else 1.0)


def test_debouncer():
    d = Debouncer(3)
    d = Debouncer(3)
    assert [d.update(p) for p in ["a", "a", "a", "b", "b", "b", "a"]] == [None, None, "a", "a", "a", "b", "b"]


def pt(x=0.75, y=0.5):
    lm = make_hand("point")
    lm[5, :2] = (x, y)
    return lm


def test_click_and_right_click():
    f = MouseFSM(S)
    lm = make_hand("pinch_index")
    assert not [a for a in f.update("pinch_index", lm, 0.0) if not isinstance(a, Move)]
    assert not [a for a in f.update("pinch_index", lm, 0.2) if not isinstance(a, Move)]
    assert LeftClick() in f.update("point", lm, 0.25)
    r = make_hand("pinch_middle")
    nomove = lambda acts: [a for a in acts if not isinstance(a, Move)]
    assert nomove(f.update("pinch_middle", r, 1.0)) == [RightClick()]
    assert nomove(f.update("pinch_middle", r, 1.1)) == []


def test_drag_and_hand_lost():
    f = MouseFSM(S)
    lm = make_hand("pinch_index")
    f.update("pinch_index", lm, 0.0)
    assert DragStart() in f.update("pinch_index", lm, 0.5)
    assert DragStart() not in f.update("pinch_index", lm, 0.6)
    assert DragEnd() in f.update("point", lm, 0.7)
    assert LeftClick() not in f.update("point", lm, 0.8)
    f.update("pinch_index", lm, 1.0)
    f.update("pinch_index", lm, 1.5)
    assert f.update("pinch_index", None, 1.6) == [DragEnd()]
    assert f.update(None, None, 1.7) == []


def test_pause_resume():
    f = MouseFSM(S)
    assert [type(a) for a in f.update("point", pt(), 0)] == [Move]
    assert f.update("open_palm", make_hand("open_palm"), 1) == [Paused(True)]
    assert f.update("open_palm", make_hand("open_palm"), 1.1) == []
    acts = f.update("point", pt(), 1.4)
    assert acts[0] == Paused(False) and isinstance(acts[1], Move)


def test_move_maps_area():
    m = MouseFSM(S).update("point", pt(0.60, 0.50), 0)[0]
    assert (m.x, m.y) == pytest.approx((0.5, 0.5))
    m = MouseFSM(S).update("point", pt(5, -3), 0)[0]
    assert (m.x, m.y) == (1.0, 0.0)


def test_scroll_sign():
    f = MouseFSM(S)
    lm = make_hand("two_fingers")
    lm[5, :2] = (0.7, 0.5)
    f.update("two_fingers", lm, 0)
    lm[5, 1] = 0.4  # hand moves up
    assert Scroll(3) in f.update("two_fingers", lm, 0.1)
    lm[5, 1] = 0.52
    assert Scroll(-3) in f.update("two_fingers", lm, 0.2)


def vol(d):
    lm = make_hand("volume")
    lm[4] = lm[8] + (d, 0, 0)
    return lm


def test_volume_levels():
    assert VolumeFSM(S).update("volume", vol(0.625), 0) == [SetVolume(pytest.approx(0.5))]
    assert VolumeFSM(S).update("volume", vol(5), 0) == [SetVolume(1.0)]
    assert VolumeFSM(S).update("volume", vol(0.0), 0) == [SetVolume(0.0)]


def test_volume_lock_and_mute():
    f = VolumeFSM(S)
    f.update("volume", vol(0.6), 0)
    assert f.update("point", vol(1.0), 0.1) == []
    fist = make_hand("fist")
    assert f.update("fist", fist, 1.0) == []
    assert f.update("fist", fist, 2.0) == [ToggleMute()]
    assert f.update("fist", fist, 3.0) == []
    f.update("point", fist, 3.1)
    f.update("fist", fist, 4.0)
    assert f.update("fist", fist, 5.0) == [ToggleMute()]


def test_dataset(tmp_path):
    p = tmp_path / "d" / "l.csv"
    a, b = extract(make_hand("fist")), extract(make_hand("point"))
    dataset.append(p, "ann", "Right", "fist", [a, a])
    dataset.append(p, "bob", "Right", "fist", [a])
    dataset.append(p, "bob", "Left", "point", [b])
    X, y, g = dataset.load(p)
    assert X.shape == (4, FEATURE_LEN) and np.allclose(X[3], b)
    assert list(y) == ["fist"] * 3 + ["point"] and list(g) == ["ann", "ann", "bob", "bob"]
    assert dataset.counts(p) == {"fist": (3, 2), "point": (1, 1)}
    assert dataset.counts(tmp_path / "missing.csv") == {}


def test_model_compare_and_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    X, y, g = [], [], []
    for person in "abc":
        for pose in POSES:
            for _ in range(8):
                X.append(extract(noisy(pose, rng)))
                y.append(pose)
                g.append(person)
    X, y, g = np.array(X), np.array(y), np.array(g)
    res = model.compare(X, y, g)
    assert list(res) == ["SVM (RBF)", "Random forest", "k-NN, k = 5", "Rules only"]
    for r in res.values():
        assert r.confusion.shape == (8, 8) and 0.7 <= r.accuracy <= 1
        assert r.predict_ms >= 0 and np.allclose(r.confusion.sum(axis=1), 100)
    assert res["Rules only"].estimator is None
    p = tmp_path / "m" / "pose.joblib"
    model.save(res["SVM (RBF)"].estimator, p)
    pm = model.load(p)
    pose, prob = pm.predict(noisy("fist", rng))
    assert pose == "fist" and 0 < prob <= 1
    assert model.load(tmp_path / "none.joblib") is None
    assert len(model.compare(X[:, :], y, np.array(["a"] * len(y)))) == 4  # single person -> 5-fold


def test_cursor_follows_any_shape_and_resumes_from_any_pose():
    f = MouseFSM(S)
    assert [type(a) for a in f.update("none", make_hand("point"), 0)] == [Move]
    assert [type(a) for a in f.update("fist", make_hand("fist"), 0.1)] == [Move]
    f.update("open_palm", make_hand("open_palm"), 0.2)
    assert f.update("open_palm", make_hand("open_palm"), 0.3) == []
    assert Paused(False) in f.update("fist", make_hand("fist"), 0.4)
