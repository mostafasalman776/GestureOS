import math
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


def nomove(acts):
    return [a for a in acts if not isinstance(a, Move)]


def test_click_and_right_click():
    f = MouseFSM(S)
    lm, pt_ = make_hand("pinch_index"), make_hand("point")
    f.update("point", pt_, -0.1)  # armed: a pinch needs an index-up pose just before
    assert not nomove(f.update("pinch_index", lm, 0.0))
    assert not nomove(f.update("pinch_index", lm, 0.2))
    assert LeftClick() in f.update("point", pt_, 0.25)
    r = make_hand("pinch_middle")
    assert nomove(f.update("pinch_middle", r, 1.0)) == []  # held less than command_hold
    assert nomove(f.update("pinch_middle", r, 1.2)) == [RightClick()]
    assert nomove(f.update("pinch_middle", r, 1.3)) == []


def test_no_move_while_pinch_held_before_drag():
    f = MouseFSM(S)
    lm = make_hand("pinch_index")
    assert any(isinstance(a, Move) for a in f.update("point", pt(), 0.0))
    assert f.update("pinch_index", lm, 0.1) == []
    assert f.update("pinch_index", lm, 0.3) == []
    assert f.update("pinch_index", lm, 0.6) == []  # a 0.6 s pinch is still a click, not a drag
    acts = f.update("pinch_index", lm, 0.9)
    assert acts[0] == DragStart() and isinstance(acts[1], Move)


def test_pinch_hysteresis():
    f = MouseFSM(S)
    lm = make_hand("pinch_index")
    f.update("point", make_hand("point"), -0.1)
    f.update("pinch_index", lm, 0.0)
    assert nomove(f.update("none", lm, 0.1)) == []  # label lost, fingers still touching
    far = lm.copy()
    far[4] = far[8] + (S.pinch_release * 1.5 * palm_size(lm), 0, 0)
    assert nomove(f.update("none", far, 0.2)) == [LeftClick()]


def test_cooldown_after_left_click():
    f = MouseFSM(S)
    lm, r = make_hand("pinch_index"), make_hand("pinch_middle")
    f.update("point", make_hand("point"), -0.1)
    f.update("pinch_index", lm, 0.0)
    assert LeftClick() in f.update("point", make_hand("point"), 0.1)
    assert nomove(f.update("pinch_middle", r, 0.2)) == []
    assert nomove(f.update("pinch_middle", r, 0.4)) == []  # held long enough but inside cooldown
    assert nomove(f.update("pinch_middle", r, 0.5)) == [RightClick()]


def test_one_euro():
    f = OneEuro()
    for i in range(100):
        v = f(0.7, i / 30, 1.0, 0.02)
    assert v == pytest.approx(0.7)
    f = OneEuro()
    for i in range(30):
        f(0.0, i / 30, 2.1, 0.5)
    for i in range(30, 36):
        v = f(1.0, i / 30, 2.1, 0.5)
    assert v > 0.8


def test_drag_and_hand_lost():
    f = MouseFSM(S)
    lm, pt_ = make_hand("pinch_index"), make_hand("point")
    f.update("point", pt_, -0.1)
    f.update("pinch_index", lm, 0.0)
    assert DragStart() in f.update("pinch_index", lm, 0.9)
    assert DragStart() not in f.update("pinch_index", lm, 1.0)
    assert DragEnd() in f.update("point", pt_, 1.1)
    assert LeftClick() not in f.update("point", pt_, 1.2)
    f.update("pinch_index", lm, 1.6)
    f.update("pinch_index", lm, 2.5)
    assert f.update("pinch_index", None, 2.6) == [DragEnd()]
    assert f.update(None, None, 2.7) == []


def test_pause_resume():
    f = MouseFSM(S)
    assert [type(a) for a in f.update("point", pt(), 0)] == [Move]
    assert f.update("open_palm", make_hand("open_palm"), 1) == [Paused(True)]
    assert f.update("open_palm", make_hand("open_palm"), 1.1) == []
    assert f.update("point", pt(), 1.4) == []  # a flicker of another pose keeps the pause
    half = make_hand("open_palm")
    half[17:21] = make_hand("fist")[17:21]  # pinky folded: not a clean palm, still holds the pause
    assert f.update("open_palm", half, 1.5) == []
    f.update("point", pt(), 1.6)
    acts = f.update("point", pt(), 1.95)
    assert acts[0] == Paused(False) and isinstance(acts[1], Move)


def test_open_palm_label_on_folded_fingers_does_not_pause():
    f = MouseFSM(S)
    f.update("point", pt(), 0)
    assert Paused(True) not in f.update("open_palm", make_hand("fist"), 0.1) and not f.paused


def test_move_maps_area():
    m = MouseFSM(S).update("point", pt(0.65, 0.45), 0)[0]
    assert (m.x, m.y) == pytest.approx((0.5, 0.5))
    m = MouseFSM(S).update("point", pt(5, -3), 0)[0]
    assert (m.x, m.y) == (1.0, 0.0)


def test_scroll_keeps_going_and_cursor_holds():
    f = MouseFSM(S)
    lm = make_hand("two_fingers")
    lm[5, :2] = (0.7, 0.5)
    sc = lambda acts: sum(a.clicks for a in acts if isinstance(a, Scroll))
    f.update("two_fingers", lm, 0)
    f.update("two_fingers", lm, 0.2)  # held command_hold: start point set here
    assert not [a for a in f.update("two_fingers", lm, 0.3) if isinstance(a, Move)]
    assert sc(f.update("two_fingers", lm, 0.4)) == 0  # inside the dead zone
    lm[[5, 8, 12], 1] += -0.1  # hand up and held still: scrolls up on every frame
    ups = [sc(f.update("two_fingers", lm, 0.4 + k * 0.1)) for k in range(1, 4)]
    assert all(u > 0 for u in ups)
    lm[[5, 8, 12], 1] += 0.2
    assert sc(f.update("two_fingers", lm, 0.8)) < 0
    assert sc(f.update("point", lm, 0.9)) == 0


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
    assert list(res) == ["SVM (RBF)", "Random forest", "k-NN, k = 5", "Small neural net", "Rules only"]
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
    assert len(model.compare(X[:, :], y, np.array(["a"] * len(y)))) == 5  # single person -> 5-fold


def test_cursor_follows_any_shape_and_resumes_from_any_pose():
    f = MouseFSM(S)
    assert [type(a) for a in f.update("none", make_hand("point"), 0)] == [Move]
    assert [type(a) for a in f.update("fist", make_hand("fist"), 0.1)] == [Move]
    f.update("open_palm", make_hand("open_palm"), 0.2)
    assert f.update("open_palm", make_hand("open_palm"), 0.3) == []
    f.update("fist", make_hand("fist"), 0.4)
    assert Paused(False) in f.update("fist", make_hand("fist"), 0.75)


def test_debouncer_command_poses_need_more_frames():
    d = Debouncer(2, 4)
    assert [d.update("point") for _ in range(2)] == [None, "point"]
    assert [d.update("pinch_index") for _ in range(4)] == ["point", "point", "point", "pinch_index"]
    assert [d.update("fist") for _ in range(2)] == ["pinch_index", "fist"]


def click_fsm(armed):
    f = MouseFSM(S)
    if armed:
        f.update("point", make_hand("point"), 0.0)
    f.update("pinch_index", make_hand("pinch_index"), 0.1)
    return f, f.update("point" if armed else "fist", make_hand("point"), 0.2)


def test_pinch_needs_ready_pose():
    assert LeftClick() not in click_fsm(False)[1]  # fist drifting into pinch
    assert LeftClick() in click_fsm(True)[1]
    f = MouseFSM(S)
    f.update("point", pt(), 0.0)
    f.update("fist", make_hand("fist"), 0.1)
    f.update("fist", make_hand("fist"), 0.9)  # armed too long ago
    f.update("pinch_index", make_hand("pinch_index"), 1.0)
    assert LeftClick() not in f.update("point", pt(), 1.1)


def test_pinch_after_right_click_is_swallowed():
    f = MouseFSM(S)
    r, lm = make_hand("pinch_middle"), make_hand("pinch_index")
    f.update("pinch_middle", r, 0.0)
    assert RightClick() in f.update("pinch_middle", r, 0.2)
    f.update("point", pt(), 0.7)
    f.update("pinch_index", lm, 0.8)
    assert nomove(f.update("point", pt(), 0.9)) == []  # no click
    f.update("pinch_index", lm, 1.0)
    assert nomove(f.update("pinch_index", lm, 1.6)) == []  # no drag
    f.update("point", pt(), 1.7)
    f.update("pinch_index", lm, 1.8)
    assert LeftClick() in f.update("point", pt(), 1.9)  # swallow window over


def run_path(xs, dt):
    f, out = MouseFSM(S), []
    for i, x in enumerate(xs):
        out.append([a for a in f.update("point", pt(x, 0.45), i * dt) if isinstance(a, Move)][0])
    return out


def test_dead_zone_ignores_tremor():
    m = run_path([0.65 + 0.0003 * (-1) ** i for i in range(10)], 1 / 30)
    assert {(a.x, a.y) for a in m} == {(m[0].x, m[0].y)}


def test_fast_motion_travels_further_than_slow():
    # same hand travel (0.08 of frame = 0.2 of the area), 0.1 s vs 1.0 s
    fast = run_path([0.60 + 0.08 * i / 3 for i in range(4)], 0.033)
    slow = run_path([0.60 + 0.08 * i / 30 for i in range(31)], 0.033)
    assert fast[-1].x - fast[0].x > 2 * (slow[-1].x - slow[0].x) > 0


def test_cursor_clamps_after_overshoot():
    m = run_path([0.65 + 0.03 * i for i in range(20)] + [0.65] * 3, 0.033)
    assert max(a.x for a in m) == 1.0 and all(0 <= a.x <= 1 for a in m)
    m = run_path([0.65 - 0.03 * i for i in range(20)], 0.033)
    assert min(a.x for a in m) == 0.0


def test_label_filter():
    from gestureos.tracker import Hand, LabelFilter
    h = lambda label, x=0.5: Hand(label, make_hand("point") + (x, 0, 0), 1.0)
    f = LabelFilter()
    raw = ["Right"] * 10
    raw[3] = raw[7] = "Left"
    assert [f([h(l)], True, i * 0.03)[0].label for i, l in enumerate(raw)] == ["Right"] * 10
    f([], True, 5.0)
    assert f([h("Left")], True, 6.0)[0].label == "Left"  # gap > 0.5 s cleared the votes
    two = f([h("Left", 0.7), h("Left", 0.2)], True, 6.1)  # both raw Left: position decides
    assert [(x.label, x.lm[0, 0]) for x in two] == [("Left", 0.2), ("Right", 0.7)]
    two = f([h("Left", 0.7), h("Left", 0.2)], False, 6.2)  # unmirrored: the right hand is on the left
    assert [x.label for x in two] == ["Right", "Left"]


def test_slow_steady_move_adds_up():
    f = MouseFSM(S)
    x0 = f.update("point", pt(0.65, 0.45), 0)[-1].x
    for k in range(1, 31):  # 0.001 area per frame: under the dead zone each frame
        m = f.update("point", pt(0.65 + 0.0004 * k, 0.45), k / 30)[-1]
    assert m.x > x0


def test_drop_hand_on_face():
    from gestureos.tracker import Hand, drop_faces
    hand = make_hand("point")
    hand[:, :2] = hand[:, :2] * 0.05 + (0.5, 0.4)  # small hand placed around (0.5, 0.4)
    h = Hand("Right", hand, 0.9)
    face = [(0.4, 0.2, 0.6, 0.6)]
    assert drop_faces([h], face)[0] == []
    assert drop_faces([h], [(0.0, 0.0, 0.2, 0.3)])[0] == [h]
    assert drop_faces([h], face, [(0.52, 0.41, 9.8)], 10.0)[0] == [h]  # seen off the face 0.2 s ago: passing
    assert drop_faces([h], face, [(0.52, 0.41, 9.0)], 10.0)[0] == []  # on the face too long: it is the face
    # a face read as a hand is never off the face, so carrying `before` along never lets it through
    _, before = drop_faces([h], face, [(0.52, 0.41, 9.8)], 10.0)
    assert drop_faces([h], face, before, 10.7)[0] == []


def test_frame_edge_names_the_side_the_hand_touches():
    from gestureos.gestures import frame_edge
    lm = make_hand("point")
    lm[:, :2] = lm[:, :2] * 0.1 + 0.5
    assert frame_edge(lm) is None
    for shift, side in (((-0.49, 0), "left"), ((0.42, 0), "right"), ((0, -0.3), "top"), ((0, 0.49), "bottom")):
        m = lm.copy(); m[:, :2] += shift
        assert frame_edge(m) == side, side


def test_no_scroll_while_fingers_fold():
    f = MouseFSM(S)
    lm = make_hand("two_fingers")
    sc = lambda acts: sum(a.clicks for a in acts if isinstance(a, Scroll))
    for k in range(4):
        f.update("two_fingers", lm, k * 0.1)
    fist = make_hand("fist")
    fist[[8, 12], 1] = lm[[8, 12], 1] + 0.2  # tips far below the start point, as when closing the hand
    assert sc(f.update("two_fingers", fist, 0.5)) == 0
    assert sc(f.update("two_fingers", fist, 0.6)) == 0


def test_two_pinch_clicks_make_a_double_click():
    f = MouseFSM(S)
    p, open_ = make_hand("pinch_index"), make_hand("point")
    t = 0.0
    out = []
    for _ in range(2):
        f.update("point", open_, t); t += 0.1
        f.update("pinch_index", p, t); t += 0.1
        out += f.update("point", open_, t); t += 0.3
    kinds = [type(a) for a in out if not isinstance(a, Move)]
    assert kinds == [LeftClick, DoubleClick]


def test_volume_holds_steady_and_rolls_back_on_exit():
    f = VolumeFSM(S)
    sets = lambda acts: [a.level for a in acts if isinstance(a, SetVolume)]
    t = 0.0
    for k in range(20):  # settle at about half
        f.update("volume", vol(0.6), t); t += 1 / 30
    held = [x for k in range(30) for x in sets(f.update("volume", vol(0.6 + (0.02 if k % 2 else -0.02)), t + k / 30))]
    assert held == []  # small shake: no change
    t += 1.0
    level = f.sent
    for k in range(6):  # fingers closing while the pose still reads volume
        f.update("volume", vol(0.6 - 0.08 * k), t + k / 30)
    assert f.sent < level
    assert sets(f.update("fist", make_hand("fist"), t + 0.5)) == [level]


def test_two_fingers_with_thumb_out_moves_instead_of_scrolling():
    from gestureos.poses import thumb_out
    lm = make_hand("two_fingers")
    lm[4] = lm[2] + (lm[2] - lm[1]) * 5  # thumb straight out, away from the palm
    lm[3] = (lm[2] + lm[4]) / 2
    assert thumb_out(lm)
    lm[:, :2] = lm[:, :2] * 0.1 + (0.65, 0.5)  # place it inside the mouse area
    f = MouseFSM(S)
    acts = []
    for k in range(10):
        lm2 = lm.copy(); lm2[:, 1] -= 0.01 * k
        acts += f.update("two_fingers", lm2, k * 0.1)
    assert not [a for a in acts if isinstance(a, Scroll)]
    assert len({(a.x, a.y) for a in acts if isinstance(a, Move)}) > 1


def test_setup_steps_cover_every_pose_with_a_drawing():
    from gestureos.poses import POSES
    from gestureos.ui.pose_art import ART
    from gestureos.ui.setup import STEPS
    assert {p for p, *_ in STEPS} == set(POSES) == set(ART)


def test_cursor_carries_on_when_the_hand_comes_back():
    def at(x, y):
        lm = make_hand("point")
        lm[:, :2] = lm[:, :2] * 0.1 + (x, y) - lm[5, :2] * 0.1
        return lm
    moves = lambda acts: [(a.x, a.y) for a in acts if isinstance(a, Move)]
    f = MouseFSM(S)
    t = 0.0
    for k in range(10):  # move right
        f.update("point", at(0.5 + 0.01 * k, 0.45), t); t += 1 / 30
    last = f.cur
    f.update(None, None, t); t += 0.5  # hand leaves the frame
    back = moves(f.update("point", at(0.80, 0.30), t))  # comes back somewhere else, even at the area edge
    assert back == [last]
    f.where = lambda: (0.2, 0.7)  # the touchpad moved the real cursor meanwhile
    f.update(None, None, t + 0.1)
    assert moves(f.update("point", at(0.6, 0.5), t + 0.5)) == [(0.2, 0.7)]


def test_pinch_arms_from_open_fingers_even_when_labelled_pinch():
    # trace 2026-12-11: the model read the open hand between pinches as pinch_index, so no click ever armed
    f = MouseFSM(S)
    open_ = make_hand("point")
    assert tip_distance(open_, 4, 8) > S.pinch_release
    f.update("pinch_index", open_, 0.0)
    f.update("pinch_index", make_hand("pinch_index"), 0.1)
    assert LeftClick() in f.update("pinch_index", open_, 0.2)


def test_two_clicks_far_apart_are_not_a_double_click():
    f = MouseFSM(S)
    pin = make_hand("pinch_index")
    f.update("point", pt(0.5, 0.45), 0.0)
    f.update("pinch_index", pin, 0.05)
    assert LeftClick() in f.update("point", pt(0.5, 0.45), 0.1)
    for k in range(10):  # move far away
        f.update("point", pt(0.5 + 0.03 * k, 0.45), 0.2 + k / 30)
    f.update("pinch_index", pin, 0.6)
    acts = f.update("point", pt(0.77, 0.45), 0.65)
    assert LeftClick() in acts and DoubleClick() not in acts


def test_thumbs_up_plays_or_pauses_media_instead_of_muting():
    from gestureos.gestures import PlayPause
    from gestureos.poses import thumbs_up
    like = make_hand("fist")
    like[1:5] = [(-0.2, -0.3, 0), (-0.3, -0.8, 0), (-0.35, -1.3, 0), (-0.4, -1.8, 0)]  # thumb straight up
    assert thumbs_up(like) and not thumbs_up(make_hand("fist")) and not thumbs_up(make_hand("volume"))
    f = VolumeFSM(S)
    acts = [a for k in range(40) for a in f.update("fist", like, k / 30)]  # the model calls it a fist
    assert acts == [PlayPause()]  # once per hold, and no mute


def test_closed_hand_moves_the_cursor_faster_than_index_up():
    def travel(pose, shape):
        f = MouseFSM(S)
        for k in range(10):
            lm = pt(0.5 + 0.01 * k, 0.45)
            if shape is not None:
                lm = shape - shape[5] + lm[5]
            acts = f.update(pose, lm, k / 30)
        return [a for a in acts if isinstance(a, Move)][-1].x
    fist = make_hand("fist") * 0.1
    assert travel("fist", fist) - 0.5 > 1.5 * (travel("point", fist) - 0.5)  # index up is the slow aim


def test_cursor_goes_back_when_the_thumb_drags_it_into_a_pinch():
    f = MouseFSM(S)
    def hand(x, gap):
        lm = make_hand("pinch_index")
        lm[4] = lm[8] + (gap, 0, 0)
        return lm - lm[5] + pt(x, 0.45)[5]
    for k in range(15):  # resting on a target
        f.update("point", hand(0.6, 0.6), k / 30)
    rest = f.cur
    for k in range(1, 7):  # thumb closing in pulls the knuckle along
        f.update("point", hand(0.6 + 0.01 * k, 0.6 - 0.05 * k), 0.5 + k / 30)
    assert f.cur != rest
    acts = f.update("pinch_index", hand(0.67, 0.05), 0.5 + 7 / 30)
    assert f.cur == rest and Move(*rest) in acts


def test_cursor_keeps_moving_below_the_mouse_area():
    f = MouseFSM(S)
    y1 = S.mouse_area[3]
    for k in range(10):
        f.update("point", pt(0.6, y1 - 0.02 + 0.004 * k), k / 30)  # crosses the bottom of the area
    below = f.cur[1]
    for k in range(10, 15):
        f.update("point", pt(0.6, y1 - 0.02 + 0.004 * k), k / 30)
    assert f.cur[1] > below


def test_letters_are_read_from_noisy_strokes_of_any_size():
    import random
    from gestureos.letters import ACTIONS, _SHAPES, _resample, recognize
    rng = random.Random(0)
    for k in ACTIONS:
        for _ in range(20):
            sx, sy, ox, oy = rng.uniform(.1, .3), rng.uniform(.1, .3), rng.uniform(.2, .6), rng.uniform(.2, .6)
            stroke = [(ox + sx * x + rng.gauss(0, .006), oy + sy * y + rng.gauss(0, .006)) for x, y in _resample(_SHAPES[k], 30)]
            assert recognize(stroke)[0] == k
    assert recognize(_resample([(0.2, 0.5), (0.5, 0.5)], 30))[0] is None  # a plain line acts on nothing
    assert recognize([(0.5, 0.5)] * 3)[0] is None
    assert recognize(_resample([(0.2, 0.2), (0.5, 0.6)], 30))[0] is None  # diagonal line too
    wobbly_o = [(0.5 + 0.2 * math.cos(a / 10), 0.5 + 0.1 * math.sin(a / 10)) for a in range(50)]
    assert recognize(wobbly_o)[0] is not None  # a crooked drawing still reads as its closest letter


def test_b_is_read_in_the_other_drawing_orders():
    import random
    from gestureos.letters import _SHAPES, _resample, recognize
    rng = random.Random(1)
    for k in ("B ", "B  "):  # bumps first then up the stem, and that path backwards
        for _ in range(20):
            sx = rng.uniform(.15, .3)
            sy, ox, oy = sx * rng.uniform(.8, 1.4), rng.uniform(.2, .6), rng.uniform(.2, .6)
            stroke = [(ox + sx * x + rng.gauss(0, .004), oy + sy * y + rng.gauss(0, .004)) for x, y in _resample(_SHAPES[k], 30)]
            assert recognize(stroke)[0] == "B"


def test_pinky_draws_a_letter_and_holds_the_cursor():
    import numpy as np
    from gestureos.gestures import Letter
    from gestureos.letters import _SHAPES, _resample
    f = MouseFSM(S)
    f.update("point", pt(0.6, 0.45), 0.0)
    cur = f.cur
    pinky = make_hand("fist")
    pinky[17:21] = [(0.45, -0.1, 0), (0.55, -0.4, 0), (0.6, -0.6, 0), (0.65, -0.8, 0)]  # pinky straight
    pinky = pinky * 0.1 + (0.5, 0.5, 0)
    t, acts = 0.1, []
    for i, (x, y) in enumerate(_resample(_SHAPES["N"], 30)):
        lm = pinky.copy()
        lm[:, :2] += np.array([0.2 * x, 0.2 * y]) - pinky[20, :2] + (0.4, 0.3)
        a = f.update("none", lm, t)
        if i >= 2:  # from the third pinky frame the letter is being drawn
            acts += a
        else:
            cur = f.cur
        t += 1 / 30
    assert f.stroke is not None and not [a for a in acts if isinstance(a, Move)] and f.cur == cur
    ring = lm.copy()
    ring[13:17] = ring[17:21] - ring[17] + ring[13]  # ring finger lifts with the pinky for a moment mid-letter
    for _ in range(4):
        assert f.update("none", ring, t) == [] and f.stroke is not None
        t += 1 / 30
    for _ in range(12):  # pinky folds; 0.3 s later the letter is read
        acts = f.update("fist", make_hand("fist") * 0.1 + (0.5, 0.5, 0), t)
        t += 1 / 30
        if acts:
            break
    assert Letter("N") in acts and f.stroke is None


def test_click_keeps_the_aim_of_a_hand_still_moving_to_the_button():
    # trace 2026-12-12: the fixed 0.3 s undo pulled clicks back along the path, short of the button
    f = MouseFSM(S)

    def hand(x, gap):
        lm = make_hand("pinch_index")
        lm[4] = lm[8] + (gap, 0, 0)
        return lm - lm[5] + pt(x, 0.45)[5]
    for k in range(12):  # travelling right with the thumb well away
        f.update("point", hand(0.5 + 0.004 * k, 0.6), k / 30)
    aim = f.cur
    assert tip_distance(hand(0.5, 0.6), 4, 8) > tip_distance(hand(0.5, 0.05), 4, 8) + 0.15
    f.update("point", hand(0.548, 0.3), 12 / 30)  # thumb closing, hand still going right
    f.update("pinch_index", hand(0.552, 0.05), 13 / 30)
    assert f.pinching and f.cur[0] >= aim[0]  # never pulled back behind the aim, short of the button


def test_flow_follows_a_hand_mediapipe_lost():
    import cv2
    from gestureos.tracker import flow_shift
    rng = np.random.default_rng(0)
    img = np.zeros((240, 320), np.uint8)
    img[80:160, 100:180] = rng.integers(0, 255, (80, 80))
    img = cv2.GaussianBlur(img, (9, 9), 3)  # blurred, like a moving hand in a dark room
    moved = np.roll(img, (6, 10), (0, 1))  # 10 px right, 6 px down
    hand = make_hand("fist")
    hand[:, 0] = 0.32 + (hand[:, 0] - hand[:, 0].min()) / np.ptp(hand[:, 0]) * 0.2
    hand[:, 1] = 0.35 + (hand[:, 1] - hand[:, 1].min()) / np.ptp(hand[:, 1]) * 0.28
    dx, dy = flow_shift(img, moved, hand)
    assert abs(dx * 320 - 10) < 1.5 and abs(dy * 240 - 6) < 1.5


def test_a_hand_that_left_the_frame_is_not_followed():
    import cv2
    from gestureos.tracker import Hand, HandTracker
    t = HandTracker.__new__(HandTracker)
    t._gray, t._last = None, {}
    rng = np.random.default_rng(0)
    img = cv2.cvtColor(cv2.GaussianBlur(rng.integers(0, 255, (480, 640)).astype(np.uint8), (9, 9), 3), cv2.COLOR_GRAY2BGR)
    hand = make_hand("fist") * 0.2 + (0.4, 0.4, 0)
    t._coast([Hand("Right", hand, 0.9)], img)
    assert t._coast([], np.roll(img, 8, 1))[0].lm[0, 0] > hand[0, 0]  # blurred mid-frame and moving: followed
    assert t._coast([], np.roll(img, 8, 1)) == []  # nothing moves there any more: gone
    edge = make_hand("fist") * 0.2 + (0.86, 0.4, 0)  # touching the right border
    t._coast([Hand("Right", edge, 0.9)], img)
    assert t._coast([], np.roll(img, 8, 1)) == []  # left the frame, not blurred


def test_volume_only_with_index_up_and_the_rest_folded():
    f = VolumeFSM(S)
    for k in range(5):  # the model says volume, but the hand is open
        assert f.update("volume", make_hand("open_palm"), k / 30) == []
    for k in range(5):  # or closed
        assert not any(isinstance(a, SetVolume) for a in f.update("volume", make_hand("fist"), 1 + k / 30))


def test_unlabelled_pinch_still_clicks_but_a_closing_fist_does_not():
    f = MouseFSM(S)
    f.update("point", pt(), 0)
    f.update("none", make_hand("pinch_index"), 0.1)  # the model missed the pinch label
    assert f.pinching
    g = MouseFSM(S)
    g.update("point", pt(), 0)
    fist = make_hand("fist")
    fist[4] = fist[8]  # thumb resting on the curled index
    g.update("none", fist, 0.1)
    assert not g.pinching


def test_left_thumb_sideways_skips_the_video_and_repeats_while_held():
    from gestureos.poses import thumb_side, thumbs_up
    right = make_hand("fist")
    right[1:5] = [(0.3, -0.2, 0), (0.8, -0.3, 0), (1.3, -0.35, 0), (1.8, -0.4, 0)]  # thumb pointing right
    left = right.copy()
    left[:, 0] *= -1
    assert thumb_side(right) == 1 and thumb_side(left) == -1 and not thumbs_up(right)
    assert thumb_side(make_hand("fist")) == 0 and thumb_side(make_hand("open_palm")) == 0
    f = VolumeFSM(S)  # mirrored frame by default: image right is the user's right
    acts = [a for k in range(31) for a in f.update("fist", right, k / 30)]  # held 1 s; the model says fist
    assert acts == [SeekForward(), SeekForward()]  # after 0.3 s, then every 0.5 s, and no mute
    acts = [a for k in range(12) for a in f.update("fist", left, 2 + k / 30)]
    assert acts == [SeekBack()]


def test_back_skip_seen_from_the_back_of_the_fist():
    # real frame (trace 2026-12-13): left fist turned thumb-outward; the curled fingers look straight in 2D
    from gestureos.poses import thumb_side
    xy = [[0.308, 0.67], [0.243, 0.637], [0.192, 0.584], [0.148, 0.54], [0.107, 0.519], [0.238, 0.486], [0.238, 0.501],
          [0.244, 0.535], [0.247, 0.56], [0.281, 0.478], [0.28, 0.508], [0.28, 0.538], [0.28, 0.561], [0.321, 0.487],
          [0.314, 0.522], [0.313, 0.549], [0.311, 0.571], [0.355, 0.506], [0.349, 0.533], [0.344, 0.558], [0.341, 0.576]]
    lm = np.array([p + [0.0] for p in xy])
    assert thumb_side(lm) == -1
