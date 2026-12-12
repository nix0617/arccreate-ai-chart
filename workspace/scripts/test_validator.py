"""Unit tests for aff_validator.py covering hard constraints and soft aesthetic rules."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2] / "Mapperatorinator-main"
sys.path.insert(0, str(REPO_ROOT))

from osuT5.osuT5.dataset.aff_parser import (  # noqa: E402
    AffChart,
    AffHeader,
    ArcNote,
    ArcTap,
    HoldNote,
    TapNote,
    TimingEvent,
    estimate_arcaea_combo,
)
from osuT5.osuT5.inference.aff_validator import ArcaeaRewardFn, validate_aff  # noqa: E402


def _base_chart(events) -> AffChart:
    return AffChart(
        header=AffHeader(audio_offset=0),
        events=[TimingEvent(time=0, bpm=150.0, beats=4.0)] + events,
    )


def test_rotation_under_270_passes():
    # Blue at left (0, 0.5) -> right (1, 0.5), Red at right (1, 0.5) -> left (0, 0.5) via top/bottom (~180 deg)
    chart = _base_chart([
        ArcNote(0, 500, 0.0, 0.5, "s", 0.5, 1.0, 0, "none", "false"),
        ArcNote(500, 1000, 0.5, 1.0, "s", 1.0, 0.5, 0, "none", "false"),
        ArcNote(0, 500, 1.0, 0.5, "s", 0.5, 0.0, 1, "none", "false"),
        ArcNote(500, 1000, 0.5, 0.0, "s", 0.0, 0.5, 1, "none", "false"),
    ])
    res = validate_aff(chart)
    assert res.is_playable, f"Unexpected violations: {res.hard_violations}"
    assert res.metrics.max_rotation_deg <= 270.0


def test_rotation_over_270_fails():
    # Continuous 360-degree clockwise wrap without overlap unlock
    chart = _base_chart([
        # Segment 1: 0 -> 90 deg (blue left->top, red right->bottom)
        ArcNote(0, 400, 0.0, 0.5, "s", 0.5, 1.0, 0, "none", "false"),
        ArcNote(0, 400, 1.0, 0.5, "s", 0.5, 0.0, 1, "none", "false"),
        # Segment 2: 90 -> 180 deg
        ArcNote(400, 800, 0.5, 1.0, "s", 1.0, 0.5, 0, "none", "false"),
        ArcNote(400, 800, 0.5, 0.0, "s", 0.0, 0.5, 1, "none", "false"),
        # Segment 3: 180 -> 270 deg
        ArcNote(800, 1200, 1.0, 0.5, "s", 0.5, 0.0, 0, "none", "false"),
        ArcNote(800, 1200, 0.0, 0.5, "s", 0.5, 1.0, 1, "none", "false"),
        # Segment 4: 270 -> 360 deg
        ArcNote(1200, 1600, 0.5, 0.0, "s", 0.0, 0.5, 0, "none", "false"),
        ArcNote(1200, 1600, 0.5, 1.0, "s", 1.0, 0.5, 1, "none", "false"),
    ])
    res = validate_aff(chart)
    assert not res.is_playable
    assert any(v.code == "ROTATION_EXCEEDS_270" for v in res.hard_violations)


def test_overlap_unlock_symmetric_zigzag_passes():
    # Red and blue arcs cross at (0.5, 0.5) multiple times -> overlap unlock must prevent false positives
    chart = _base_chart([
        ArcNote(0, 300, 0.0, 0.5, "s", 1.0, 0.5, 0, "none", "false"),
        ArcNote(0, 300, 1.0, 0.5, "s", 0.0, 0.5, 1, "none", "false"),
        ArcNote(300, 600, 0.5, 1.0, "s", 0.5, 0.0, 0, "none", "false"),
        ArcNote(300, 600, 0.5, 0.0, "s", 0.5, 1.0, 1, "none", "false"),
        ArcNote(600, 900, 1.0, 0.5, "s", 0.0, 0.5, 0, "none", "false"),
        ArcNote(600, 900, 0.0, 0.5, "s", 1.0, 0.5, 1, "none", "false"),
        ArcNote(900, 1200, 0.5, 0.0, "s", 0.5, 1.0, 0, "none", "false"),
        ArcNote(900, 1200, 0.5, 1.0, "s", 0.5, 0.0, 1, "none", "false"),
    ])
    res = validate_aff(chart)
    assert res.is_playable, f"Symmetric overlap zigzag falsely flagged: {res.hard_violations}"


def test_decorative_horizontal_and_instant_slams_excluded_from_combo():
    chart = _base_chart([
        TapNote(100, 1),
        # Instantaneous slam (0 combo)
        ArcNote(200, 200, 0.0, 1.0, "s", 1.0, 1.0, 0, "none", "false"),
        # Ultra-short near-horizontal slam (beat=400ms -> dur=40ms < 100ms, angle=0 < 5 deg -> 0 combo)
        ArcNote(400, 440, 1.0, 0.0, "s", 1.0, 1.0, 1, "none", "false"),
    ])
    combo = estimate_arcaea_combo(chart)
    assert combo == 1, f"Expected combo=1 (only TapNote), got {combo}"
    res = validate_aff(chart)
    assert res.metrics.decorative_slam_count == 2
    assert res.metrics.solid_arc_count == 0


def test_soft_penalties_separate_bad_charts_from_good_charts():
    # Good diverse high-tension chart segment
    good_events = []
    t = 500
    for i in range(8):
        # Diagonal chord + large arc + slam
        good_events.append(TapNote(t, 1 if i % 2 == 0 else 4))
        good_events.append(ArcNote(t, t + 1, 0.8 if i % 2 == 0 else 0.2, 0.8 if i % 2 == 0 else 0.2, "s", 1.0, 1.0, 0, "none", "true", arctaps=[ArcTap(t)]))
        good_events.append(ArcNote(t + 200, t + 600, 0.1 if i % 2 == 0 else 0.9, 0.9 if i % 2 == 0 else 0.1, "si", 0.5, 1.0, i % 2, "none", "false"))
        good_events.append(ArcNote(t + 600, t + 600, 0.9 if i % 2 == 0 else 0.1, 0.1 if i % 2 == 0 else 0.9, "s", 1.0, 1.0, i % 2, "none", "false"))
        t += 800
    good_res = validate_aff(_base_chart(good_events), target_diff_class=2, target_combo_range=(10, 500))

    # Bad chart: huge blank gap + all fragmented tiny wiggly arcs + low sky-ground alternation
    bad_events = [TapNote(500, 1), TapNote(5500, 2)]  # 5s blank gap
    t = 5600
    for i in range(12):
        # Tiny fragmented alternating noodle
        x1 = 0.48 if i % 2 == 0 else 0.52
        x2 = 0.52 if i % 2 == 0 else 0.48
        bad_events.append(ArcNote(t, t + 90, x1, x2, "s", 0.5, 0.55, 0, "none", "false"))
        t += 90
    for i in range(8):
        bad_events.append(TapNote(t, 2))
        bad_events.append(ArcNote(t + 80, t + 81, 0.5, 0.5, "s", 0.15, 0.15, 0, "none", "true", arctaps=[ArcTap(t + 80)]))
        t += 160
    bad_res = validate_aff(_base_chart(bad_events), target_diff_class=2, target_combo_range=(10, 500))

    assert bad_res.soft_scores["blank_penalty"] < 0
    assert bad_res.soft_scores["fragmented_arc_penalty"] < 0
    assert bad_res.soft_scores["low_sky_ground_alt_penalty"] < 0
    assert bad_res.soft_scores["wiggly_noodle_penalty"] < 0
    assert good_res.total_reward > bad_res.total_reward

    reward_fn = ArcaeaRewardFn(target_diff_class=2, target_combo_range=(10, 500))
    assert reward_fn(_base_chart(good_events)) > reward_fn(_base_chart(bad_events))


def test_strict_two_finger_and_hold_rules():
    # 1. Overlong zombie hold (> 6000ms)
    zombie_chart = _base_chart([HoldNote(1000, 15000, 3)])
    z_res = validate_aff(zombie_chart, max_hold_ms=6000, strict_two_finger=True)
    assert not z_res.is_playable
    assert any(v.code == "EXCESSIVE_HOLD_DURATION" for v in z_res.hard_violations)
    assert z_res.metrics.overlong_hold_count == 1
    assert z_res.metrics.max_hold_s == 14.0

    # 2. Same-lane ground tap inside active hold
    same_lane_chart = _base_chart([HoldNote(1000, 2000, 2), TapNote(1500, 2)])
    sl_res = validate_aff(same_lane_chart, strict_two_finger=True)
    assert not sl_res.is_playable
    assert any(v.code == "HOLD_SAME_LANE_TAP" for v in sl_res.hard_violations)
    assert sl_res.metrics.same_lane_hold_tap_count == 1

    # 3. Extra notes during (a) 2 arcs, (b) 2 holds, (c) 1 arc + 1 hold
    for label, evs in [
        (
            "2_arcs_plus_tap",
            [
                ArcNote(0, 1000, 0.0, 0.0, "s", 1.0, 1.0, 0, "none", "false"),
                ArcNote(0, 1000, 1.0, 1.0, "s", 1.0, 1.0, 1, "none", "false"),
                TapNote(500, 2),
            ],
        ),
        (
            "2_holds_plus_arctap",
            [
                HoldNote(0, 1000, 1),
                HoldNote(0, 1000, 4),
                ArcNote(500, 501, 0.5, 0.5, "s", 1.0, 1.0, 0, "none", "true", arctaps=[ArcTap(500)]),
            ],
        ),
        (
            "1_arc_1_hold_plus_tap",
            [
                ArcNote(0, 1000, 0.0, 0.5, "s", 1.0, 1.0, 0, "none", "false"),
                HoldNote(0, 1000, 4),
                TapNote(500, 2),
            ],
        ),
        (
            "1_arc_1_hold_plus_3rd_hold",
            [
                ArcNote(0, 1000, 0.0, 0.5, "s", 1.0, 1.0, 0, "none", "false"),
                HoldNote(0, 1000, 4),
                HoldNote(400, 800, 2),
            ],
        ),
    ]:
        r = validate_aff(_base_chart(evs), strict_two_finger=True)
        assert not r.is_playable, f"Expected {label} to fail strict two-finger check"
        assert any(v.code == "OVERLOADED_TWO_FINGER" for v in r.hard_violations), label
        assert r.metrics.extra_note_over_two_finger_count >= 1, label

    # 4. Valid continuous blue arc turn + opposite-hand tap at turn boundary passes cleanly
    valid_turn = _base_chart([
        ArcNote(0, 500, 0.0, 0.25, "s", 1.0, 1.0, 0, "none", "false"),
        ArcNote(500, 1000, 0.25, 0.0, "s", 1.0, 1.0, 0, "none", "false"),
        TapNote(500, 4),
    ])
    vt_res = validate_aff(valid_turn, strict_two_finger=True)
    assert vt_res.is_playable, f"Valid arc turn + tap falsely flagged: {vt_res.hard_violations}"
    assert vt_res.metrics.extra_note_over_two_finger_count == 0


def test_arc_continuity_and_4k_ergonomics_metrics():
    # Micro-gap (16ms, dist=0), single-arc red->blue switch (dt=0, dist=0), fast 1234 stair + fast jack
    messy = _base_chart([
        ArcNote(1000, 1200, 0.0, 0.5, "s", 1.0, 1.0, 0, "none", "false"),
        ArcNote(1216, 1400, 0.5, 1.0, "s", 1.0, 1.0, 0, "none", "false"),  # 16ms gap
        ArcNote(2000, 2200, 0.5, 0.0, "s", 1.0, 1.0, 1, "none", "false"),
        ArcNote(2200, 2400, 0.0, 0.5, "s", 1.0, 1.0, 0, "none", "false"),  # red->blue on single arc
        TapNote(3000, 1),
        TapNote(3066, 2),
        TapNote(3132, 3),
        TapNote(3198, 4),  # fast 1234 stair
        TapNote(3264, 4),  # fast same-lane jack
    ])
    res = validate_aff(messy)
    assert res.metrics.arc_micro_gap_count == 1
    assert res.metrics.single_arc_color_switch_count == 1
    assert res.metrics.fast_4k_stair_count == 1
    assert res.metrics.fast_4k_jack_count == 1
    assert res.soft_scores["arc_continuity_and_ergonomics"] < 0


def test_arc_tap_collision_and_style_balance_metrics():
    # Blue arc right->bottom-left sweep + lane 1 tap (cross-hand trap) + direct low-arc tap collision
    trap = _base_chart([
        ArcNote(1000, 1300, 1.0, 0.0, "s", 0.0, 0.0, 0, "none", "false"),
        TapNote(1000, 1),  # corner trap under sweeping blue arc
        ArcNote(2000, 2500, 0.0, 0.0, "s", 0.0, 0.0, 1, "none", "false"),
        TapNote(2200, 1),  # direct collision under stationary low red arc
        ArcNote(3000, 3600, 1.0, 0.0, "s", 1.0, 1.0, 1, "none", "false"),
        TapNote(3200, 1),  # HIGH arc (y=1.0) -> NOT a collision!
    ])
    tr_res = validate_aff(trap)
    assert tr_res.metrics.arc_tap_collision_count == 2

    # Style balance distinguishes arc-spam chart (near 100% arc cov, tiny attack_nps) from balanced chart
    arc_spam_evs = [
        ArcNote(i * 1000, (i + 1) * 1000, 0.0 if i % 2 == 0 else 1.0, 1.0 if i % 2 == 0 else 0.0, "s", 1.0, 1.0, 0, "none", "false")
        for i in range(25)
    ] + [TapNote(i * 5000, 4) for i in range(5)]
    balanced_evs = []
    for i in range(25):
        t0 = i * 1000
        if i % 2 == 0:
            balanced_evs.append(ArcNote(t0, t0 + 800, 0.0, 0.5, "si", 1.0, 1.0, 0, "none", "false"))
            balanced_evs.extend([TapNote(t0 + 200, 4), TapNote(t0 + 600, 3)])
        else:
            balanced_evs.extend([
                TapNote(t0, 1),
                ArcNote(t0 + 150, t0 + 151, 0.75, 0.75, "s", 1.0, 1.0, 0, "none", "true", arctaps=[ArcTap(t0 + 150)]),
                TapNote(t0 + 300, 2),
                ArcNote(t0 + 450, t0 + 451, 0.25, 0.25, "s", 1.0, 1.0, 0, "none", "true", arctaps=[ArcTap(t0 + 450)]),
                TapNote(t0 + 600, 3),
                TapNote(t0 + 800, 4),
            ])
    r_spam = validate_aff(_base_chart(arc_spam_evs), style="balanced", target_rating=10.5)
    r_bal = validate_aff(_base_chart(balanced_evs), style="balanced", target_rating=10.5)
    assert r_spam.metrics.arc_time_coverage > 0.90
    assert r_bal.soft_scores["style_balance_score"] > r_spam.soft_scores["style_balance_score"]


def test_arctap_overlap_3lane_roll_and_hand_cross_metrics():
    chart_214 = AffChart(
        header=AffHeader(audio_offset=0),
        events=[
            TimingEvent(time=0, bpm=214.0, beats=4.0),
            # Solid red arc with tail overlap (t=1500, dist=0.00), body overlap (t=1250, dist=0.00),
            # and legitimate adjacent chord at head (t=1000, dist=0.25 -> must NOT be flagged).
            ArcNote(1000, 1500, 1.0, 0.0, "s", 1.0, 1.0, 1, "none", "false"),
            ArcNote(1000, 1001, 0.75, 0.75, "s", 1.0, 1.0, 0, "none", "true", arctaps=[ArcTap(1000)]),
            ArcNote(1250, 1251, 0.50, 0.50, "s", 1.0, 1.0, 0, "none", "true", arctaps=[ArcTap(1250)]),
            ArcNote(1500, 1501, 0.00, 0.00, "s", 1.0, 1.0, 0, "none", "true", arctaps=[ArcTap(1500)]),
            # Fast 3-lane monotone keyboard roll (1-2-3 at 70ms 16ths)
            TapNote(3000, 1),
            TapNote(3070, 2),
            TapNote(3140, 3),
            # Anchored BLUE(L) -> 4(R)-3(L)-4(R) -> mismatched outgoing RED(R) arc (~737 combo case)
            ArcNote(5000, 5140, 0.0, 1.0, "s", 1.0, 1.0, 0, "none", "false"),
            TapNote(5210, 4),
            TapNote(5280, 3),
            TapNote(5350, 4),
            ArcNote(5420, 5560, 1.0, 0.25, "s", 1.0, 1.0, 1, "none", "false"),
            # Anchored RED(R) -> inverted L=AT(1.0) -> R=AT(0.0) crossing
            ArcNote(7000, 7140, 1.0, 1.0, "s", 1.0, 1.0, 1, "none", "false"),
            ArcNote(7210, 7211, 1.0, 1.0, "s", 1.0, 1.0, 0, "none", "true", arctaps=[ArcTap(7210)]),
            ArcNote(7280, 7281, 0.0, 0.0, "s", 1.0, 1.0, 0, "none", "true", arctaps=[ArcTap(7280)]),
        ],
    )
    res = validate_aff(chart_214)
    assert res.metrics.arctap_arc_overlap_count == 2
    assert res.metrics.fast_3lane_roll_count == 1
    assert res.metrics.fast_stream_hand_cross_count >= 2
    assert res.soft_scores["arc_continuity_and_ergonomics"] < 0

    # Clean tight trills (1-2-1-2 and 3-4-3-4) must have zero rolls and zero crossings
    clean_trills = AffChart(
        header=AffHeader(audio_offset=0),
        events=[
            TimingEvent(time=0, bpm=214.0, beats=4.0),
            TapNote(1000, 1), TapNote(1070, 2), TapNote(1140, 1), TapNote(1210, 2),
            TapNote(2000, 3), TapNote(2070, 4), TapNote(2140, 3), TapNote(2210, 4),
        ],
    )
    ct_res = validate_aff(clean_trills)
    assert ct_res.metrics.fast_3lane_roll_count == 0
    assert ct_res.metrics.fast_stream_hand_cross_count == 0


def test_sightread_arc_mismatch_and_pacing_metrics():
    # 1. 751-combo sightread mismatch: BLUE(0) starting on right (x=1.0) with LEFT taps (L1, L2) -> flagged (1)
    #    Valid cross-hand BLUE starting left (0.0->0.8) with single mid tap is NOT a strong right-start mismatch -> 0
    sr_chart = AffChart(
        header=AffHeader(audio_offset=0),
        events=[
            TimingEvent(time=0, bpm=222.0, beats=4.0),
            ArcNote(1000, 3000, 1.00, 0.75, "si", 1.0, 1.0, 0, "none", "false"),
            TapNote(1200, 1),
            TapNote(1500, 1),
            TapNote(2000, 2),
            ArcNote(5000, 6000, 0.00, 0.80, "s", 1.0, 1.0, 0, "none", "false"),
            TapNote(5500, 3),
        ],
    )
    sr_res = validate_aff(sr_chart)
    assert sr_res.metrics.single_arc_sightread_mismatch_count == 1
    assert sr_res.soft_scores["arc_continuity_and_ergonomics"] < 0

    # 2. Pacing & evenness separates dull solo-arc + extreme spike chart from even chart
    dull_spike_evs = []
    # 0..16s: 16s solo red-arc chain with only 1 attack (dull chorus!)
    for k in range(16):
        dull_spike_evs.append(
            ArcNote(1000 + k * 1000, 1000 + (k + 1) * 1000, 0.5 if k % 2 == 0 else 1.0, 1.0 if k % 2 == 0 else 0.5, "s", 0.5, 1.0, 1, "none", "false")
        )
    # 16..32s: hyper-dense stream (12 Atk/s)
    for k in range(192):
        dull_spike_evs.append(TapNote(17000 + k * 80, (k % 2) + 1))

    even_evs = []
    for k in range(128):
        t = 1000 + k * 250  # steady 4 Atk/s across 32s
        if k % 4 == 0:
            even_evs.append(ArcNote(t, t + 450, 0.0, 0.5, "si", 1.0, 1.0, 0, "none", "false"))
        even_evs.append(TapNote(t, (k % 2) + 3))

    r_bad = validate_aff(_base_chart(dull_spike_evs), target_diff_class=2, target_combo_range=(50, 2000))
    r_even = validate_aff(_base_chart(even_evs), target_diff_class=2, target_combo_range=(50, 2000))
    assert r_bad.metrics.solo_arc_dull_window_count >= 1
    assert r_bad.metrics.density_cv > 0.60
    assert r_even.metrics.solo_arc_dull_window_count == 0
    assert r_even.soft_scores["pacing_and_evenness"] > r_bad.soft_scores["pacing_and_evenness"]


def test_arc_teleport_metric():
    # Unbridged 0-ms Y-jump (1000..1200 -> 1200..1400) counts as 1 teleport;
    # slam-bridged jump (2000..2200 -> slam(2200) -> 2200..2400) counts as 0 teleports.
    tp_chart = _base_chart([
        ArcNote(1000, 1200, 0.50, 0.50, "s", 0.50, 0.00, 1, "none", "false"),
        ArcNote(1200, 1400, 0.50, 1.00, "s", 1.00, 0.50, 1, "none", "false"),
        ArcNote(2000, 2200, 0.00, 0.50, "s", 1.00, 1.00, 0, "none", "false"),
        ArcNote(2200, 2200, 0.50, 1.00, "s", 1.00, 0.00, 0, "none", "false"),
        ArcNote(2200, 2400, 1.00, 0.50, "s", 0.00, 0.50, 0, "none", "false"),
    ])
    res = validate_aff(tp_chart)
    assert res.metrics.arc_teleport_count == 1
    assert res.soft_scores["arc_continuity_and_ergonomics"] < 0


def test_arc_tail_release_low_tail_solo_color_and_stream_to_hold_metrics():
    # 1a. Arc-tail 2-AT chord (59674 pattern): 2 instant at exact RED arc end_time -> > 2 fingers
    c_tail_2at = _base_chart([
        ArcNote(500, 1000, 0.50, 0.50, "si", 0.0, 0.0, 1, "none", "false"),
        ArcNote(1000, 1001, 0.00, 0.00, "s", 1.0, 1.0, 0, "none", "true", arctaps=[ArcTap(1000)]),
        ArcNote(1000, 1001, 0.50, 0.50, "s", 1.0, 1.0, 0, "none", "true", arctaps=[ArcTap(1000)]),
    ])
    r_2at = validate_aff(c_tail_2at, strict_two_finger=True)
    assert not r_2at.is_playable
    assert any(v.code == "OVERLOADED_TWO_FINGER" for v in r_2at.hard_violations)
    assert r_2at.metrics.extra_note_over_two_finger_count >= 1

    # 1b. Arc-tail + new opposite arc + ground tap (129946 pattern) -> > 2 fingers
    c_tail_hand = _base_chart([
        ArcNote(500, 1000, 1.0, 0.25, "sisi", 1.0, 0.0, 1, "none", "false"),
        ArcNote(1000, 1500, 1.0, 0.25, "sisi", 1.0, 0.0, 0, "none", "false"),
        TapNote(1000, 4),
    ])
    r_hand = validate_aff(c_tail_hand, strict_two_finger=True)
    assert not r_hand.is_playable
    assert any(v.code == "OVERLOADED_TWO_FINGER" for v in r_hand.hard_violations)
    assert r_hand.metrics.extra_note_over_two_finger_count >= 1

    # 1c. Valid single tap at a single arc's tail passes cleanly
    r_ok_tail = validate_aff(
        _base_chart([ArcNote(500, 1000, 0.0, 0.0, "s", 1.0, 1.0, 0, "none", "false"), TapNote(1000, 4)]),
        strict_two_finger=True,
    )
    assert r_ok_tail.is_playable
    assert r_ok_tail.metrics.extra_note_over_two_finger_count == 0

    # 2. Low-arc tail collisions using true lane world X (L1=-0.25, L2=0.25, L3=0.75, L4=1.25)
    c_low_tail = _base_chart([
        ArcNote(1000, 1500, 1.0, 0.00, "sisi", 1.0, 0.0, 1, "none", "false"),
        TapNote(1500, 2),  # L2 world_x=0.25 -> |0.00 - 0.25| = 0.25 <= 0.26 -> collision!
        ArcNote(3000, 3500, 0.0, 0.75, "sisi", 1.0, 0.0, 0, "none", "false"),
        TapNote(3500, 3),  # L3 world_x=0.75 -> |0.75 - 0.75| = 0.00 -> collision!
        ArcNote(5000, 5500, 0.0, 0.75, "sisi", 1.0, 0.0, 0, "none", "false"),
        TapNote(5500, 4),  # L4 world_x=1.25 -> |0.75 - 1.25| = 0.50 -> safe!
    ])
    r_lt = validate_aff(c_low_tail)
    assert r_lt.metrics.arc_tap_collision_count == 2

    # 3. Solo unaccompanied right BLUE arc after 8th chord -> mismatch=1, vs exiting fast 16th stream -> mismatch=0
    c_solo_nonstream = AffChart(
        header=AffHeader(audio_offset=0),
        events=[
            TimingEvent(0, 184.0, 4.0),
            TapNote(1000, 2),
            TapNote(1000, 4),
            ArcNote(1163, 1489, 1.00, 0.50, "soso", 1.0, 0.0, 0, "none", "false"),
        ],
    )
    assert validate_aff(c_solo_nonstream).metrics.single_arc_sightread_mismatch_count == 1

    c_solo_poststream = AffChart(
        header=AffHeader(audio_offset=0),
        events=[
            TimingEvent(0, 184.0, 4.0),
            TapNote(1000, 1),
            TapNote(1082, 2),
            ArcNote(1163, 1489, 1.00, 0.50, "soso", 1.0, 0.0, 0, "none", "false"),
        ],
    )
    assert validate_aff(c_solo_poststream).metrics.single_arc_sightread_mismatch_count == 0

    # 4. Fast triplet L3-L4-L3 into L1 Hold triggers stream->hold hand cross
    c_sh = AffChart(
        header=AffHeader(audio_offset=0),
        events=[
            TimingEvent(0, 184.0, 4.0),
            TapNote(1000, 3),
            TapNote(1054, 4),
            TapNote(1108, 3),
            HoldNote(1163, 1489, 1),
        ],
    )
    assert validate_aff(c_sh).metrics.fast_stream_hand_cross_count >= 1


def test_rating_fast_ratio_one_hand_jump_and_inverted_dual_metrics():
    """Verify rating-calibrated fast_attack_ratio scoring, one-hand Hold/Arc burst jump detection, and inverted dual-arc detection."""
    from osuT5.osuT5.inference.aff_validator import (
        expected_attack_nps_for_rating,
        expected_fast_ratio_for_rating,
    )

    assert expected_fast_ratio_for_rating(10.0) < expected_fast_ratio_for_rating(10.7) < expected_fast_ratio_for_rating(11.0) < expected_fast_ratio_for_rating(11.5)
    assert expected_attack_nps_for_rating(10.0) < expected_attack_nps_for_rating(10.7) < expected_attack_nps_for_rating(11.0) < expected_attack_nps_for_rating(11.5)

    # 1. Overcharted 222-BPM 16th-note deathstream (dt=68ms, >=16s) penalized heavily at target_rating=10.7 vs balanced 8th-note chart
    over_evs = [TimingEvent(0, 222.0, 4.0)] + [
        TapNote(1000 + i * 68, 1 if i % 2 == 0 else 4) for i in range(240)
    ]
    bal_evs = [TimingEvent(0, 222.0, 4.0)] + [
        TapNote(1000 + i * 190, 1 if i % 2 == 0 else 4) for i in range(86)
    ]
    r_over = validate_aff(AffChart(header=AffHeader(audio_offset=0), events=over_evs), target_rating=10.7)
    r_bal = validate_aff(AffChart(header=AffHeader(audio_offset=0), events=bal_evs), target_rating=10.7)
    assert r_over.metrics.fast_attack_ratio > 0.90
    assert r_bal.metrics.fast_attack_ratio < 0.05
    assert r_over.soft_scores["style_balance_score"] < r_bal.soft_scores["style_balance_score"] - 2.0

    # 2. One-hand rapid (68ms) & full-width jumping ArcTaps during locked HOLD L4 (Spot 3 pattern)
    c_1h = AffChart(
        header=AffHeader(audio_offset=0),
        events=[
            TimingEvent(0, 222.0, 4.0),
            HoldNote(1000, 1743, 4),
            ArcNote(1135, 1136, 1.00, 1.00, "s", 1.0, 1.0, 0, "none", "true", arctaps=[ArcTap(1135)]),
            ArcNote(1270, 1271, 1.00, 1.00, "s", 1.0, 1.0, 0, "none", "true", arctaps=[ArcTap(1270)]),
            ArcNote(1405, 1406, 0.00, 0.00, "s", 1.0, 1.0, 0, "none", "true", arctaps=[ArcTap(1405)]),
            ArcNote(1473, 1474, 1.00, 1.00, "s", 1.0, 1.0, 0, "none", "true", arctaps=[ArcTap(1473)]),
            ArcNote(1608, 1609, 0.00, 0.00, "s", 1.0, 1.0, 0, "none", "true", arctaps=[ArcTap(1608)]),
        ],
    )
    r_1h = validate_aff(c_1h)
    assert r_1h.metrics.one_hand_fast_jump_count >= 3

    # 3. Fresh inverted dual-arc start (BLUE on right 1.00 + RED on left 0.00, Spot 1 pattern) vs normal dual start
    c_inv = AffChart(
        header=AffHeader(audio_offset=0),
        events=[
            TimingEvent(0, 222.0, 4.0),
            ArcNote(1000, 2200, 1.00, 1.00, "s", 0.0, 1.0, 0, "none", "false"),
            ArcNote(1000, 2200, 0.00, 0.00, "s", 0.0, 1.0, 1, "none", "false"),
        ],
    )
    c_norm = AffChart(
        header=AffHeader(audio_offset=0),
        events=[
            TimingEvent(0, 222.0, 4.0),
            ArcNote(1000, 2200, 0.00, 0.00, "s", 0.0, 1.0, 0, "none", "false"),
            ArcNote(1000, 2200, 1.00, 1.00, "s", 0.0, 1.0, 1, "none", "false"),
        ],
    )
    assert validate_aff(c_inv).metrics.inverted_dual_arc_count == 1
    assert validate_aff(c_norm).metrics.inverted_dual_arc_count == 0


def test_mystery_arcs_pattern_tags_and_reference_style_scoring():
    """Verify detached mystery-arc detection, smooth Lv 11.1 rating targets, pattern_tags, and reference .aff style similarity."""
    from osuT5.osuT5.inference.aff_validator import (
        expected_attack_nps_for_rating,
        expected_fast_ratio_for_rating,
    )
    from osuT5.osuT5.inference.arcaea_style import (
        compute_style_similarity,
        extract_aff_style_profile,
        parse_pattern_tags,
    )

    # 1. Smooth Lv 11.0-11.2 curve clearly exceeds 10.7 while keeping 9.8 & 10.7 untouched
    assert expected_attack_nps_for_rating(11.0) >= 6.5
    assert expected_attack_nps_for_rating(11.1) > expected_attack_nps_for_rating(10.7) + 1.5
    assert abs(expected_attack_nps_for_rating(10.7) - 5.20) < 1e-6
    assert abs(expected_fast_ratio_for_rating(10.7) - 0.22) < 1e-6
    assert expected_fast_ratio_for_rating(11.1) >= 0.45
    assert 0.20 <= expected_fast_ratio_for_rating(10.7) <= 0.24

    # 1b. BPM-relative fast_16th_threshold_ms scales cleanly across 183-222 BPM
    from osuT5.osuT5.inference.aff_validator import fast_16th_threshold_ms

    assert fast_16th_threshold_ms(183.0) == 92
    assert fast_16th_threshold_ms(191.0) == 88
    assert fast_16th_threshold_ms(195.0) == 86
    assert fast_16th_threshold_ms(222.0) == 80

    # 1c. Instant hold-to-sky-arc teleport detection (dual hold -> dual sky arcs & same-hand hold -> sky arc)
    c_ht = AffChart(
        header=AffHeader(audio_offset=0),
        events=[
            TimingEvent(0, 164.0, 4.0),
            # Dual holds ending at 2000 followed at 2000 by dual sky arcs (y=1.0) -> 2 teleports
            HoldNote(1634, 2000, 1),
            HoldNote(1634, 2000, 4),
            ArcNote(2000, 2366, 0.0, 0.5, "si", 1.0, 1.0, 0, "none", "false"),
            ArcNote(2000, 2366, 1.0, 0.5, "si", 1.0, 1.0, 1, "none", "false"),
            # Left hold releasing directly into a solo BLUE sky arc -> 1 teleport
            HoldNote(3000, 3400, 2),
            ArcNote(3400, 3800, 0.0, 0.5, "si", 1.0, 1.0, 0, "none", "false"),
            # Opposite-hand left hold releasing into solo RED sky arc on right -> OK (0 teleports)
            HoldNote(4200, 4600, 1),
            ArcNote(4600, 5000, 1.0, 0.5, "si", 1.0, 1.0, 1, "none", "false"),
        ],
    )
    r_ht = validate_aff(c_ht)
    assert r_ht.metrics.hold_to_sky_arc_teleport_count == 3, r_ht.metrics

    # 2. Detached/opposite-color 0-ms slams + stacked 0-ms slam spam + empty void trace + invalid solid color=2 flagged,
    #    while connected same-color 0-ms slam is clean
    c_mystery = AffChart(
        header=AffHeader(audio_offset=0),
        events=[
            TimingEvent(0, 195.0, 4.0),
            # Connected same-color 0-ms slam (valid right-angle slam -> NOT counted)
            ArcNote(1000, 1308, 0.00, 0.50, "s", 1.0, 1.0, 0, "none", "false"),
            ArcNote(1308, 1308, 0.50, 1.00, "s", 1.0, 0.0, 0, "none", "false"),
            ArcNote(1308, 1615, 1.00, 0.50, "s", 0.0, 0.5, 0, "none", "false"),
            # Opposite-color RED 0-ms slam attached to BLUE arc (Spot 1 ~90 combo bug -> mystery #1)
            ArcNote(2000, 2000, 1.00, 0.00, "s", 1.0, 1.0, 1, "none", "false"),
            ArcNote(2000, 2308, 0.00, 1.00, "si", 1.0, 1.0, 0, "none", "false"),
            # Floating detached 0-ms slam -> mystery #2
            ArcNote(3000, 3000, 0.25, 0.75, "s", 0.0, 1.0, 0, "none", "false"),
            # Empty void skyline trace with zero arctaps -> mystery #3
            ArcNote(4000, 4500, 0.00, 1.00, "s", 1.0, 1.0, 0, "none", "true", arctaps=[]),
            # Invalid solid arc color=2 -> mystery #4
            ArcNote(5000, 5400, 0.50, 0.50, "s", 1.0, 1.0, 2, "none", "false"),
            # Stacked same-timestamp / 7ms-apart 0-ms BLUE slam spam (Spot 3 & 4 bug -> detached + stacked spam)
            ArcNote(6000, 6000, 0.00, 0.50, "s", 0.0, 0.0, 0, "none", "false"),
            ArcNote(6000, 6000, 0.50, 0.25, "s", 0.0, 0.0, 0, "none", "false"),
            ArcNote(6007, 6007, 0.25, 0.75, "s", 0.0, 0.0, 0, "none", "false"),
        ],
    )
    r_mys = validate_aff(c_mystery)
    assert r_mys.metrics.detached_mystery_arc_count >= 9, r_mys.metrics

    # 3. Pattern tags & reference .aff style similarity scoring
    assert parse_pattern_tags("反手蛇, 16分疊鍵, sky_ground") == ["cross_hand", "jack_16th", "sky_ground"]
    jack_chart = AffChart(
        header=AffHeader(audio_offset=0),
        events=[TimingEvent(0, 195.0, 4.0)]
        + [TapNote(1000 + b * 615 + k * 77, 1 if b % 2 == 0 else 4) for b in range(12) for k in range(3)],
    )
    arc_chart = AffChart(
        header=AffHeader(audio_offset=0),
        events=[TimingEvent(0, 195.0, 4.0)]
        + [ArcNote(1000 + b * 615, 1500 + b * 615, 0.0, 1.0, "si", 1.0, 0.0, 0, "none", "false") for b in range(12)]
        + [ArcNote(1000 + b * 615, 1500 + b * 615, 1.0, 0.0, "so", 0.0, 1.0, 1, "none", "false") for b in range(12)],
    )
    ref_jack = extract_aff_style_profile(jack_chart)
    ref_arc = extract_aff_style_profile(arc_chart)
    assert compute_style_similarity(ref_jack, ref_jack) > 0.99
    assert compute_style_similarity(ref_jack, ref_arc) < 0.70

    r_j_match = validate_aff(jack_chart, allow_fast_jacks=True, pattern_tags=["jack_16th"], reference_profile=ref_jack)
    r_a_mismatch = validate_aff(arc_chart, allow_fast_jacks=True, pattern_tags=["jack_16th"], reference_profile=ref_jack)
    assert r_j_match.soft_scores["reference_style_score"] > r_a_mismatch.soft_scores["reference_style_score"] + 1.0
    assert r_j_match.soft_scores["pattern_match_score"] > r_a_mismatch.soft_scores["pattern_match_score"]


