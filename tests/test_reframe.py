import numpy as np

from clipforge.config import OUT_H, OUT_W
from clipforge.reframe import ANALYSIS_FPS, Track, _compose_fit, _compose_track, build_plan

CROP = (1080 * 9 / 16) / 1920  # 1920x1080 source


def tr(id, cx, activity=0.0, size=0.3):
    return Track(id=id, cx=cx, cy=0.4, size=size, last_seen=0, activity=activity)


def samples(seq):
    return [(i / ANALYSIS_FPS, vis) for i, vis in enumerate(seq)]


def test_single_face_is_tracked_and_clamped():
    plan = build_plan(samples([[tr(0, 0.05)]] * 10), CROP)
    assert set(plan.modes) == {"track"}
    assert abs(plan.centers[0] - CROP / 2) < 1e-6  # clamped inside the frame
    assert plan.cuts == []


def test_no_face_falls_back_to_fit():
    plan = build_plan(samples([[]] * 10), CROP)
    assert set(plan.modes) == {"fit"}


def test_active_speaker_switch_needs_hysteresis():
    left_talks = [[tr(0, 0.3, 0.05), tr(1, 0.7, 0.0)]] * 10
    blip = [[tr(0, 0.3, 0.0), tr(1, 0.7, 0.05)]] * 2  # too short to switch
    right_talks = [[tr(0, 0.3, 0.0), tr(1, 0.7, 0.05)]] * 15
    plan = build_plan(samples(left_talks + blip + left_talks + right_talks), CROP)
    assert len(plan.cuts) == 1
    assert plan.centers[5] < 0.5 < plan.centers[-1]


def test_short_face_dropout_is_held():
    seq = [[tr(0, 0.5)]] * 5 + [[]] * 3 + [[tr(0, 0.5)]] * 5
    plan = build_plan(samples(seq), CROP)
    assert set(plan.modes) == {"track"}


def test_vertical_source_always_fits():
    plan = build_plan(samples([[tr(0, 0.5)]] * 4), 1.0)
    assert set(plan.modes) == {"fit"}


def test_compose_shapes_and_no_mirroring():
    frame = np.zeros((1080, 1920, 3), np.uint8)
    frame[:, :960] = 255  # left half white
    out = _compose_track(frame, 0.5)
    assert out.shape == (OUT_H, OUT_W, 3)
    # left side of output must come from left side of input (no horizontal flip)
    assert out[:, 10].mean() > 200 and out[:, -10].mean() < 50
    assert _compose_fit(frame).shape == (OUT_H, OUT_W, 3)


def test_flickering_false_positive_loses_to_stable_face():
    stable = lambda: Track(id=0, cx=0.75, cy=0.4, size=0.16, last_seen=0, hits=10, first_seen=0)
    flicker = Track(id=1, cx=0.35, cy=0.5, size=0.33, last_seen=9, hits=4, first_seen=0)
    stable_t = stable(); stable_t.last_seen = 9
    plan = build_plan(samples([[stable_t, flicker]] * 10), CROP)
    assert all(c > 0.6 for c in plan.centers)


def test_scene_cut_to_faceless_slide_fits_immediately():
    seq = [[tr(0, 0.7)]] * 10 + [[]] * 5 + [[tr(0, 0.7)]] * 10
    plan = build_plan(samples(seq), CROP, scene_cuts={10, 15})
    assert plan.modes[10:15] == ["fit"] * 5
    assert plan.modes[9] == "track" and plan.modes[15] == "track"
