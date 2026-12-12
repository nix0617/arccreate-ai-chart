"""Playability and aesthetics validator for Arcaea / ArcCreate (.aff) charts.

Provides:
- Exact Judgment Plane geometry tracking (all 8 Arcaea easings, overlap-unlock
  detection, <=270 deg dual-finger wrap rotation constraint).
- Decorative horizontal/instant slam arc identification (0 combo, tension only).
- Soft quality & style scoring (combo guidance, blank-space, fragmented arcs,
  repetition, low sky/ground alternation, pure-ground/sky stretches, OOB control,
  diagonal chords, cross-hand tension, wiggly noodle arcs, SV moderation, audio
  onset alignment).
- `ArcaeaRewardFn` callable interface for Best-of-N reranking and RL post-training.
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path
from typing import Optional, Sequence, Union

import numpy as np

from ..dataset.aff_parser import (
    AffChart,
    ArcNote,
    HoldNote,
    TapNote,
    TimingEvent,
    TimingGroup,
    compute_bpm_at,
    estimate_arcaea_combo,
    evaluate_arc_position,
    is_decorative_arc,
    iter_playable_items,
    parse_aff_file,
    parse_aff_text,
)


@dataclasses.dataclass
class Violation:
    code: str
    time_ms: int
    severity: str  # "hard" or "soft"
    detail: str


@dataclasses.dataclass
class ChartMetrics:
    total_combo: int = 0
    duration_s: float = 0.0
    nps: float = 0.0
    tap_count: int = 0
    hold_count: int = 0
    solid_arc_count: int = 0
    decorative_slam_count: int = 0
    arctap_count: int = 0
    ground_ratio: float = 0.0
    sky_ratio: float = 0.0
    max_gap_s: float = 0.0
    avg_arc_disp: float = 0.0
    max_rotation_deg: float = 0.0
    oob_arc_ratio: float = 0.0
    max_oob_streak_s: float = 0.0
    fragmented_arc_ratio: float = 0.0
    wiggly_arc_count: int = 0
    low_sky_ground_alt_runs: int = 0
    max_pure_ground_s: float = 0.0
    max_pure_sky_s: float = 0.0
    repetition_score: float = 0.0
    diagonal_chord_count: int = 0
    cross_hand_ratio: float = 0.0
    playable_tg_count: int = 0
    audio_alignment: float = 0.0
    max_hold_s: float = 0.0
    overlong_hold_count: int = 0
    same_lane_hold_tap_count: int = 0
    extra_note_over_two_finger_count: int = 0
    arc_micro_gap_count: int = 0
    single_arc_color_switch_count: int = 0
    fast_4k_jack_count: int = 0
    fast_4k_stair_count: int = 0
    max_fast_ground_run: int = 0
    attack_count: int = 0
    attack_nps: float = 0.0
    attack_combo_share: float = 0.0
    arc_time_coverage: float = 0.0
    max_arc_span_s: float = 0.0
    arc_tap_collision_count: int = 0
    arctap_arc_overlap_count: int = 0
    fast_3lane_roll_count: int = 0
    fast_stream_hand_cross_count: int = 0
    single_arc_sightread_mismatch_count: int = 0
    solo_arc_dull_window_count: int = 0
    density_cv: float = 0.0
    energy_density_corr: float = 0.0
    chorus_underchart_count: int = 0
    arc_teleport_count: int = 0
    fast_attack_ratio: float = 0.0
    one_hand_fast_jump_count: int = 0
    inverted_dual_arc_count: int = 0
    detached_mystery_arc_count: int = 0
    hold_to_sky_arc_teleport_count: int = 0


# Ideal balance targets per user-selectable charting style (target difficulty-tier medians:
# Lv 10: arc_cov=47.3%, atk_share=58.8%; Lv 11: arc_cov=45.9%, atk_share=53.3%, tap/(tap+at)=50.7%).
STYLE_BALANCE_TARGETS: dict[str, dict[str, float]] = {
    "balanced": {
        "arc_cov_lo": 0.28,
        "arc_cov_hi": 0.58,
        "atk_share_lo": 0.44,
        "atk_share_hi": 0.72,
        "max_arc_span_s": 18.0,
        "tap_in_atk_lo": 0.35,
        "tap_in_atk_hi": 0.72,
    },
    "stream": {
        "arc_cov_lo": 0.10,
        "arc_cov_hi": 0.40,
        "atk_share_lo": 0.58,
        "atk_share_hi": 0.88,
        "max_arc_span_s": 12.0,
        "tap_in_atk_lo": 0.45,
        "tap_in_atk_hi": 0.85,
    },
    "sky_ground": {
        "arc_cov_lo": 0.15,
        "arc_cov_hi": 0.45,
        "atk_share_lo": 0.55,
        "atk_share_hi": 0.85,
        "max_arc_span_s": 14.0,
        "tap_in_atk_lo": 0.35,
        "tap_in_atk_hi": 0.65,
    },
    "arc_heavy": {
        "arc_cov_lo": 0.42,
        "arc_cov_hi": 0.76,
        "atk_share_lo": 0.26,
        "atk_share_hi": 0.58,
        "max_arc_span_s": 28.0,
        "tap_in_atk_lo": 0.20,
        "tap_in_atk_hi": 0.70,
    },
}


def expected_attack_nps_for_rating(rating: float) -> float:
    """Expected discrete attack density ((Tap + ArcTap) / s) smoothly scaled by difficulty rating."""
    r = float(rating)
    xs = [5.0, 8.0, 9.5, 10.0, 10.5, 10.7, 10.85, 11.0, 11.1, 11.3, 11.5, 12.0]
    ys = [1.80, 2.90, 3.80, 4.65, 5.05, 5.20, 5.65, 6.65, 6.95, 7.45, 7.85, 8.50]
    return float(np.interp(r, xs, ys))


def expected_fast_ratio_for_rating(rating: float) -> float:
    """Maximum healthy fraction of BPM-relative 16th intervals smoothly calibrated across Arcaea tiers."""
    r = float(rating)
    xs = [8.0, 9.5, 10.0, 10.5, 10.7, 11.0, 11.1, 11.3, 11.5, 12.0]
    ys = [0.04, 0.08, 0.14, 0.20, 0.22, 0.44, 0.47, 0.51, 0.54, 0.62]
    return float(np.interp(r, xs, ys))


def fast_16th_threshold_ms(bpm: float) -> int:
    """BPM-relative upper bound (ms) identifying a 16th-note attack interval."""
    eff_bpm = max(60.0, min(300.0, abs(float(bpm)))) if bpm and bpm > 0 else 180.0
    dt16 = 60000.0 / eff_bpm / 4.0
    return max(80, min(94, int(round(1.12 * dt16))))


@dataclasses.dataclass
class ValidationResult:
    is_playable: bool
    hard_violations: list[Violation]
    soft_scores: dict[str, float]
    total_reward: float
    metrics: ChartMetrics


def _lane_to_x(lane: int) -> float:
    # Standard 4K lanes 1..4 sit across [0.125, 0.375, 0.625, 0.875]
    return (lane - 0.5) * 0.25


def _lane_world_x(lane: int) -> float:
    # True Arcaea 3D judgment-plane lane centers: L1=-0.25, L2=0.25, L3=0.75, L4=1.25
    return (lane - 1.5) * 0.50


def _arc_displacement(arc: ArcNote) -> float:
    return math.hypot(arc.x_end - arc.x_start, arc.y_end - arc.y_start)


def _is_oob_point(x: float, y: float) -> bool:
    return x < -0.001 or x > 1.001 or y < -0.001 or y > 1.001


def _is_extreme_oob_point(x: float, y: float) -> bool:
    return x < -0.55 or x > 1.55 or y < -0.25 or y > 1.65


def _analyze_audio_pacing(
    event_times_ms: list[int],
    audio_path: Union[str, Path],
) -> tuple[float, np.ndarray]:
    """Compute onset alignment and 5-second normalized intensity profile in a single audio pass."""
    try:
        import librosa
        import soundfile as sf

        data, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
        y = data.mean(axis=1)
        if len(y) == 0 or sr <= 0:
            return 0.0, np.zeros(0, dtype=np.float32)

        hop_length = 512
        onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_length)
        frame_rate = sr / float(hop_length)
        audio_align = 0.0
        onset_norm = np.zeros(0, dtype=np.float32)
        if len(onset_env) > 0 and np.max(onset_env) > 1e-8:
            onset_norm = (onset_env / (np.percentile(onset_env, 95) + 1e-8)).astype(np.float32)
            if event_times_ms:
                scores = []
                for t_ms in event_times_ms:
                    idx = int(round((t_ms / 1000.0) * frame_rate))
                    lo = max(0, idx - 2)
                    hi = min(len(onset_norm), idx + 3)
                    if lo < hi:
                        scores.append(float(np.max(onset_norm[lo:hi])))
                if scores:
                    audio_align = float(np.clip(np.mean(scores), 0.0, 1.5))

        samples_per_5s = max(1, int(round(5.0 * sr)))
        n_5s = max(1, int(math.ceil(len(y) / float(samples_per_5s))))
        rms_5s = np.zeros(n_5s, dtype=np.float32)
        on_5s = np.zeros(n_5s, dtype=np.float32)
        for b in range(n_5s):
            seg = y[b * samples_per_5s : (b + 1) * samples_per_5s]
            if seg.size > 0:
                rms_5s[b] = float(np.sqrt(np.mean(seg * seg) + 1e-12))
            if len(onset_norm) > 0:
                f0 = int(b * 5.0 * frame_rate)
                f1 = min(len(onset_norm), int((b + 1) * 5.0 * frame_rate))
                if f1 > f0:
                    on_5s[b] = float(np.mean(np.clip(onset_norm[f0:f1], 0.0, 1.5)))
        rms_p95 = float(np.percentile(rms_5s, 95))
        rms_norm = np.clip(rms_5s / rms_p95, 0.0, 1.5) if rms_p95 > 1e-6 else np.zeros(n_5s, dtype=np.float32)
        intensity_5s = np.clip(0.60 * rms_norm + 0.40 * on_5s, 0.0, 1.25).astype(np.float32)
        return audio_align, intensity_5s
    except Exception:
        return 0.0, np.zeros(0, dtype=np.float32)


def _compute_audio_onset_alignment(
    event_times_ms: list[int],
    audio_path: Union[str, Path],
) -> float:
    """Measure normalized correlation between high-tension chart events and audio onsets."""
    if not event_times_ms:
        return 0.0
    align, _ = _analyze_audio_pacing(event_times_ms, audio_path)
    return align


def validate_aff(
    chart_or_text: Union[AffChart, str, Path],
    *,
    target_diff_class: int = 2,
    target_combo_range: Optional[tuple[int, int]] = (1000, 2000),
    audio_path: Optional[Union[str, Path]] = None,
    unlock_grace_ms: int = 400,
    max_rotation_deg: float = 270.0,
    frame_step_ms: int = 10,
    max_hold_ms: int = 6000,
    strict_two_finger: bool = False,
    style: str = "balanced",
    target_rating: Optional[float] = None,
    allow_fast_jacks: bool = False,
    preserve_cross_hand: bool = False,
    pattern_tags: Optional[Sequence[str]] = None,
    reference_profile: Optional[object] = None,
) -> ValidationResult:
    """Validate physical playability (hard constraints) and aesthetic quality (soft rewards)."""
    if isinstance(chart_or_text, AffChart):
        chart = chart_or_text
    elif isinstance(chart_or_text, Path) or (
        isinstance(chart_or_text, str) and "\n" not in chart_or_text and Path(chart_or_text).exists()
    ):
        chart = parse_aff_file(chart_or_text)
    else:
        chart = parse_aff_text(str(chart_or_text))

    hard_violations: list[Violation] = []
    root_timings = chart.root_timings() or [TimingEvent(0, 120.0, 4.0)]

    taps: list[TapNote] = []
    holds: list[HoldNote] = []
    solid_arcs: list[tuple[ArcNote, bool]] = []  # (arc, is_deco_slam)
    non_hide_solid_arcs: list[ArcNote] = []
    empty_void_trace_count = 0
    invalid_solid_color_count = 0
    arctaps: list[tuple[int, float, float]] = []  # (time, x, y)
    playable_tg_count = 0

    hidegroup_ids: set[int] = set()
    for ev in chart.events:
        if isinstance(ev, TimingGroup) and not ev.is_noinput:
            playable_tg_count += 1
            if any(
                getattr(sub, "sc_type", None) == "hidegroup"
                for sub in ev.events
            ):
                for sub in ev.events:
                    if isinstance(sub, ArcNote):
                        hidegroup_ids.add(id(sub))

    for item, timings, _ in iter_playable_items(chart, include_noinput=False):
        if isinstance(item, TapNote):
            taps.append(item)
        elif isinstance(item, HoldNote):
            if item.end_time < item.start_time:
                hard_violations.append(
                    Violation("NEGATIVE_DURATION", item.start_time, "hard", f"Hold {item.start_time}>{item.end_time}")
                )
            else:
                holds.append(item)
        elif isinstance(item, ArcNote):
            if item.is_solid and item.end_time < item.start_time:
                hard_violations.append(
                    Violation("NEGATIVE_DURATION", item.start_time, "hard", f"Arc {item.start_time}>{item.end_time}")
                )
                continue
            if item.is_solid and item.end_time >= item.start_time:
                deco = is_decorative_arc(item, timings)
                solid_arcs.append((item, deco))
                if id(item) not in hidegroup_ids:
                    non_hide_solid_arcs.append(item)
                    if item.color not in (0, 1):
                        invalid_solid_color_count += 1
            elif not item.is_solid and not item.arctaps and id(item) not in hidegroup_ids:
                empty_void_trace_count += 1
            if item.arctaps:
                for at in item.arctaps:
                    ax, ay = evaluate_arc_position(item, float(at.time))
                    arctaps.append((at.time, ax, ay))

    # Check overlapping holds on the same lane
    holds_by_lane: dict[int, list[HoldNote]] = {}
    for h in holds:
        holds_by_lane.setdefault(h.lane, []).append(h)
    for lane, lh in holds_by_lane.items():
        lh.sort(key=lambda x: x.start_time)
        for i in range(len(lh) - 1):
            if lh[i + 1].start_time < lh[i].end_time - 10:
                hard_violations.append(
                    Violation(
                        "OVERLAPPING_HOLD_SAME_LANE",
                        lh[i + 1].start_time,
                        "hard",
                        f"Lane {lane} hold overlap ({lh[i].end_time} > {lh[i+1].start_time})",
                    )
                )

    # Active solid arcs (only non-instant, non-hidegroup arcs lock a finger on the judgment plane)
    held_blue: list[ArcNote] = []
    held_red: list[ArcNote] = []
    for arc in non_hide_solid_arcs:
        if arc.end_time <= arc.start_time:
            continue
        if arc.color == 0:
            held_blue.append(arc)
        elif arc.color == 1:
            held_red.append(arc)

    # Check same-color split arcs (2+ simultaneous non-overlapping same-color arcs far apart)
    def check_same_color_split(arcs: list[ArcNote], color_name: str) -> None:
        if len(arcs) < 2:
            return
        arcs_sorted = sorted(arcs, key=lambda a: a.start_time)
        for i in range(len(arcs_sorted)):
            a = arcs_sorted[i]
            for j in range(i + 1, len(arcs_sorted)):
                b = arcs_sorted[j]
                if b.start_time >= a.end_time - 20:
                    break
                ov_start = max(a.start_time, b.start_time)
                ov_end = min(a.end_time, b.end_time)
                if ov_end - ov_start > 40:
                    mid = 0.5 * (ov_start + ov_end)
                    pa = evaluate_arc_position(a, mid)
                    pb = evaluate_arc_position(b, mid)
                    if math.hypot(pa[0] - pb[0], pa[1] - pb[1]) > 0.45:
                        hard_violations.append(
                            Violation(
                                "SAME_COLOR_ARC_SPLIT",
                                int(mid),
                                "hard",
                                f"Simultaneous {color_name} arcs split at t={int(mid)}ms",
                            )
                        )
                        return

    check_same_color_split(held_blue, "blue")
    check_same_color_split(held_red, "red")

    # Sample Judgment Plane frames whenever both red and blue arcs are active
    # Build critical timestamps + uniform 10ms grid across dual-arc intervals
    dual_intervals: list[tuple[int, int]] = []
    for ba in held_blue:
        for ra in held_red:
            s = max(ba.start_time, ra.start_time)
            e = min(ba.end_time, ra.end_time)
            if e > s:
                dual_intervals.append((s, e))

    # Merge overlapping dual intervals
    dual_intervals.sort()
    merged_dual: list[tuple[int, int]] = []
    for s, e in dual_intervals:
        if not merged_dual or s > merged_dual[-1][1]:
            merged_dual.append((s, e))
        else:
            merged_dual[-1] = (merged_dual[-1][0], max(merged_dual[-1][1], e))

    # Index note timestamps for hand-budget checks
    extra_events_at_t: list[tuple[int, float, str]] = []  # (time, x, kind)
    for tap in taps:
        extra_events_at_t.append((tap.time, _lane_to_x(tap.lane), "tap"))
    for h in holds:
        extra_events_at_t.append((h.start_time, _lane_to_x(h.lane), "hold"))
    for t_at, ax, _ in arctaps:
        extra_events_at_t.append((t_at, ax, "arctap"))
    extra_events_at_t.sort(key=lambda x: x[0])

    max_obs_rot_deg = 0.0
    rot_violated = False
    overload_violated = False

    def active_arc_at(arcs: list[ArcNote], t: int) -> Optional[ArcNote]:
        for a in arcs:
            if a.start_time <= t <= a.end_time:
                return a
        return None

    for seg_start, seg_end in merged_dual:
        ts = list(range(seg_start, seg_end + 1, frame_step_ms))
        if ts[-1] != seg_end:
            ts.append(seg_end)

        unlock_until = -1
        prev_dx: Optional[float] = None
        prev_dy: Optional[float] = None
        angles: list[float] = []
        rot_seg_start = seg_start

        for t in ts:
            ba = active_arc_at(held_blue, t)
            ra = active_arc_at(held_red, t)
            if ba is None or ra is None:
                # Segment reset
                angles.clear()
                prev_dx = prev_dy = None
                continue

            bx, by = evaluate_arc_position(ba, float(t))
            rx, ry = evaluate_arc_position(ra, float(t))
            dx = rx - bx
            dy = ry - by

            # Overlap / crossing unlock detection
            is_close = abs(dx) <= 0.14 and abs(dy) <= 0.14
            crossed = (
                prev_dx is not None
                and (prev_dx * dx <= 0.0)
                and (abs(dy) <= 0.24 or (prev_dy is not None and abs(prev_dy) <= 0.24))
            )
            if is_close or crossed:
                unlock_until = max(unlock_until, t + unlock_grace_ms)
                # Reset rotation accumulation across an overlap unlock
                angles.clear()

            is_unlocked = t <= unlock_until
            prev_dx, prev_dy = dx, dy

            # Isotropic relative vector for angle tracking
            vx = dx
            vy = dy
            if math.hypot(vx, vy) >= 0.10 and not is_unlocked:
                ang = math.atan2(vy, vx)
                if not angles:
                    angles.append(ang)
                    rot_seg_start = t
                else:
                    # Unwrap relative to previous angle
                    prev_ang = angles[-1]
                    diff = (ang - prev_ang + math.pi) % (2.0 * math.pi) - math.pi
                    unwrapped = prev_ang + diff
                    angles.append(unwrapped)
                    span_deg = math.degrees(abs(unwrapped - angles[0]))
                    if span_deg > max_obs_rot_deg:
                        max_obs_rot_deg = span_deg
                    if span_deg > (max_rotation_deg + 5.0) and not rot_violated:
                        rot_violated = True
                        hard_violations.append(
                            Violation(
                                "ROTATION_EXCEEDS_270",
                                t,
                                "hard",
                                f"Dual-finger rotation {span_deg:.1f} deg > {max_rotation_deg:.0f} deg (from t={rot_seg_start}ms)",
                            )
                        )

        # Hand-budget reachability check when BOTH arcs are locked and non-unlocked
        # Check extra taps/holds/arctaps strictly inside [seg_start + 15, seg_end - 15]
        # when arcs are far apart and not unlocked.
        # Note: skip if extra object is within reach (0.42) of either active finger or during unlock.
        if not overload_violated:
            for t_ev, ex_x, kind in extra_events_at_t:
                if t_ev < seg_start + 15:
                    continue
                if t_ev > seg_end - 15:
                    break
                ba = active_arc_at(held_blue, t_ev)
                ra = active_arc_at(held_red, t_ev)
                if ba is None or ra is None:
                    continue
                bx, by = evaluate_arc_position(ba, float(t_ev))
                rx, ry = evaluate_arc_position(ra, float(t_ev))
                if abs(rx - bx) <= 0.18 and abs(ry - by) <= 0.18:
                    continue  # Overlapping arcs -> 1 hand can hold both, other hand hits extra note
                # Also check if unlocked near an overlap within +-unlock_grace_ms
                near_overlap = False
                for tt in range(max(seg_start, t_ev - unlock_grace_ms), min(seg_end, t_ev + 30) + 1, 20):
                    b2 = active_arc_at(held_blue, tt)
                    r2 = active_arc_at(held_red, tt)
                    if b2 and r2:
                        p_b = evaluate_arc_position(b2, float(tt))
                        p_r = evaluate_arc_position(r2, float(tt))
                        if abs(p_r[0] - p_b[0]) <= 0.14 and abs(p_r[1] - p_b[1]) <= 0.14:
                            near_overlap = True
                            break
                if near_overlap:
                    continue
                if min(abs(ex_x - bx), abs(ex_x - rx)) > 0.55:
                    overload_violated = True
                    hard_violations.append(
                        Violation(
                            "OVERLOADED_HANDS",
                            t_ev,
                            "hard",
                            f"Locked dual arcs (bx={bx:.2f}, rx={rx:.2f}) + distant {kind} at x={ex_x:.2f}",
                        )
                    )
                    break

    # Check overlong / zombie holds, same-lane tap inside hold, and strict two-finger hand budget
    def _eff_end(s: int, e: int, margin: int = 15) -> int:
        return (e - margin) if (e - s) > margin else e

    max_hold_ms_obs = max(((h.end_time - h.start_time) for h in holds), default=0)
    max_hold_s = max_hold_ms_obs / 1000.0
    overlong_holds = [h for h in holds if (h.end_time - h.start_time) > max_hold_ms]
    overlong_hold_count = len(overlong_holds)
    extreme_hold_limit = max(12000, max_hold_ms * 2)
    if strict_two_finger and overlong_holds:
        h0 = max(overlong_holds, key=lambda h: h.end_time - h.start_time)
        hard_violations.append(
            Violation(
                "EXCESSIVE_HOLD_DURATION",
                h0.start_time,
                "hard",
                f"Hold duration {h0.end_time - h0.start_time}ms > {max_hold_ms}ms (lane {h0.lane}, total={overlong_hold_count})",
            )
        )
    elif max_hold_ms_obs > extreme_hold_limit:
        h0 = max(holds, key=lambda h: h.end_time - h.start_time)
        if (h0.end_time - h0.start_time) > 20000:
            hard_violations.append(
                Violation(
                    "EXCESSIVE_HOLD_DURATION",
                    h0.start_time,
                    "hard",
                    f"Zombie hold duration {h0.end_time - h0.start_time}ms (lane {h0.lane})",
                )
            )

    same_lane_hold_tap_count = 0
    first_hold_tap_t: Optional[int] = None
    for tap in taps:
        for h in holds_by_lane.get(tap.lane, ()):
            if (h.start_time + 15) < tap.time < (h.end_time - 15):
                same_lane_hold_tap_count += 1
                if first_hold_tap_t is None:
                    first_hold_tap_t = tap.time
                break
    if strict_two_finger and same_lane_hold_tap_count > 0 and first_hold_tap_t is not None:
        hard_violations.append(
            Violation(
                "HOLD_SAME_LANE_TAP",
                first_hold_tap_t,
                "hard",
                f"{same_lane_hold_tap_count} ground tap(s) inside active same-lane hold",
            )
        )

    sust_arcs = [a for a in non_hide_solid_arcs if a.end_time > a.start_time]
    sust_holds = [h for h in holds if h.end_time > h.start_time]

    def _active_sust_count(
        t_ms: int,
        *,
        win: int = 0,
        exc_arc: Optional[ArcNote] = None,
        exc_hold: Optional[HoldNote] = None,
        include_arc_end: bool = False,
    ) -> int:
        if include_arc_end:
            colors_on = {
                a.color
                for a in sust_arcs
                if a is not exc_arc and (a.start_time - win) <= t_ms <= (a.end_time + win)
            }
        else:
            colors_on = {
                a.color
                for a in sust_arcs
                if a is not exc_arc and (a.start_time - win) <= t_ms < _eff_end(a.start_time, a.end_time, 15)
            }
        holds_on = sum(
            1
            for h in sust_holds
            if h is not exc_hold and (h.start_time - win) <= t_ms < _eff_end(h.start_time, h.end_time, 15)
        )
        return len(colors_on) + holds_on

    extra_note_over_two_finger_count = 0
    first_overload_2f_detail: Optional[tuple[int, str]] = None

    for a in sust_arcs:
        other_cnt = _active_sust_count(a.start_time, win=0, exc_arc=a)
        # Don't double-count same-color chained segment
        same_col_active = any(
            oa is not a and oa.color == a.color and oa.start_time <= a.start_time < _eff_end(oa.start_time, oa.end_time, 15)
            for oa in sust_arcs
        )
        if same_col_active:
            other_cnt = max(0, other_cnt - 1)
        if other_cnt >= 2:
            extra_note_over_two_finger_count += 1
            if first_overload_2f_detail is None:
                first_overload_2f_detail = (a.start_time, f"3rd sustained arc (color={a.color}) while {other_cnt} active")

    for h in sust_holds:
        other_cnt = _active_sust_count(h.start_time, win=0, exc_hold=h)
        if other_cnt >= 2:
            extra_note_over_two_finger_count += 1
            if first_overload_2f_detail is None:
                first_overload_2f_detail = (h.start_time, f"3rd sustained hold (lane={h.lane}) while {other_cnt} active")

    instant_ts = sorted(
        [(tap.time, "tap") for tap in taps]
        + [(t_at, "arctap") for t_at, _, _ in arctaps],
        key=lambda x: x[0],
    )
    ci = 0
    while ci < len(instant_ts):
        cj = ci + 1
        while cj < len(instant_ts) and (instant_ts[cj][0] - instant_ts[ci][0]) <= 10:
            cj += 1
        t_lo = instant_ts[ci][0]
        t_hi = instant_ts[cj - 1][0]
        sust_cnt = max(
            _active_sust_count(t_lo, win=10, include_arc_end=True),
            _active_sust_count(t_hi, win=10, include_arc_end=True),
        )
        excess = max(0, (cj - ci) + sust_cnt - 2)
        if excess > 0:
            extra_note_over_two_finger_count += excess
            if first_overload_2f_detail is None:
                kinds = "+".join(k for _, k in instant_ts[ci:cj])
                first_overload_2f_detail = (t_lo, f"{cj - ci} instant ({kinds}) + {sust_cnt} sustained > 2 fingers")
        ci = cj

    if strict_two_finger and extra_note_over_two_finger_count > 0 and first_overload_2f_detail is not None:
        hard_violations.append(
            Violation(
                "OVERLOADED_TWO_FINGER",
                first_overload_2f_detail[0],
                "hard",
                f"{first_overload_2f_detail[1]} (total excess={extra_note_over_two_finger_count})",
            )
        )

    # ===== Collect Metrics & Soft Scores =====
    total_combo = estimate_arcaea_combo(chart)
    all_times: list[int] = []
    ground_times: list[int] = []
    sky_times: list[int] = []
    tension_event_times: list[int] = []

    for tap in taps:
        all_times.append(tap.time)
        ground_times.append(tap.time)
    for h in holds:
        all_times.extend([h.start_time, h.end_time])
        ground_times.extend([h.start_time, h.end_time])
    for arc, deco in solid_arcs:
        all_times.extend([arc.start_time, arc.end_time])
        sky_times.extend([arc.start_time, arc.end_time])
        if deco or _arc_displacement(arc) >= 0.40:
            tension_event_times.append(arc.start_time)
    for t_at, _, _ in arctaps:
        all_times.append(t_at)
        sky_times.append(t_at)

    all_times.sort()
    first_t = all_times[0] if all_times else 0
    last_t = all_times[-1] if all_times else 0
    duration_s = max(0.0, (last_t - first_t) / 1000.0)
    nps = total_combo / max(duration_s, 1.0)

    # Max blank gap inside active chart span
    max_gap_s = 0.0
    if len(all_times) >= 2:
        gaps = np.diff(all_times) / 1000.0
        max_gap_s = float(np.max(gaps))

    # Solid arc stats
    non_deco_arcs = [a for a, d in solid_arcs if not d]
    deco_slams = [a for a, d in solid_arcs if d]
    all_solid = [a for a, _ in solid_arcs]

    disps = [_arc_displacement(a) for a in all_solid]
    avg_arc_disp = float(np.mean(disps)) if disps else 0.0

    # Fragmented arcs: short duration < 180ms AND small displacement < 0.20 AND not decorative slam
    frag_count = sum(
        1 for a in non_deco_arcs if (a.end_time - a.start_time) < 180 and _arc_displacement(a) < 0.20
    )
    fragmented_arc_ratio = frag_count / max(len(non_deco_arcs), 1)

    # Wiggly noodle arcs: chains of >= 3 short connected same-color arcs reversing X/Y with low net displacement
    wiggly_count = 0
    for color in (0, 1):
        c_arcs = sorted([a for a in non_deco_arcs if a.color == color], key=lambda x: x.start_time)
        i = 0
        while i < len(c_arcs):
            chain = [c_arcs[i]]
            j = i + 1
            while j < len(c_arcs):
                prev_a = chain[-1]
                cur_a = c_arcs[j]
                if (
                    abs(cur_a.start_time - prev_a.end_time) <= 25
                    and math.hypot(cur_a.x_start - prev_a.x_end, cur_a.y_start - prev_a.y_end) <= 0.10
                    and (cur_a.end_time - cur_a.start_time) <= 260
                ):
                    chain.append(cur_a)
                    j += 1
                else:
                    break
            if len(chain) >= 3:
                reversals = 0
                for k in range(1, len(chain)):
                    dx1 = chain[k - 1].x_end - chain[k - 1].x_start
                    dx2 = chain[k].x_end - chain[k].x_start
                    if dx1 * dx2 < -1e-4:
                        reversals += 1
                net_disp = math.hypot(chain[-1].x_end - chain[0].x_start, chain[-1].y_end - chain[0].y_start)
                if reversals >= 2 and net_disp < 0.25:
                    wiggly_count += 1
            i = max(j, i + 1)

    # OOB stats & extreme OOB check
    oob_arcs = 0
    extreme_oob_count = 0
    oob_intervals: list[tuple[int, int]] = []
    for a in all_solid:
        has_oob = _is_oob_point(a.x_start, a.y_start) or _is_oob_point(a.x_end, a.y_end)
        if has_oob:
            oob_arcs += 1
            oob_intervals.append((a.start_time, max(a.start_time + 1, a.end_time)))
        if _is_extreme_oob_point(a.x_start, a.y_start) or _is_extreme_oob_point(a.x_end, a.y_end):
            extreme_oob_count += 1
    oob_arc_ratio = oob_arcs / max(len(all_solid), 1)
    oob_intervals.sort()
    max_oob_streak_s = 0.0
    if oob_intervals:
        cs, ce = oob_intervals[0]
        for s, e in oob_intervals[1:]:
            if s <= ce + 100:
                ce = max(ce, e)
            else:
                max_oob_streak_s = max(max_oob_streak_s, (ce - cs) / 1000.0)
                cs, ce = s, e
        max_oob_streak_s = max(max_oob_streak_s, (ce - cs) / 1000.0)

    # Cross-hand /出張 ratio (blue arc on right x > 0.65 or red arc on left x < 0.35)
    cross_hand_arcs = sum(
        1
        for a in non_deco_arcs
        if (a.color == 0 and (a.x_start > 0.65 or a.x_end > 0.65))
        or (a.color == 1 and (a.x_start < 0.35 or a.x_end < 0.35))
    )
    cross_hand_ratio = cross_hand_arcs / max(len(non_deco_arcs), 1)

    # Diagonal chords / double presses (ground tap + sky arctap/arc within 20ms on opposite halves)
    diagonal_chord_count = 0
    for tap in taps:
        tx = _lane_to_x(tap.lane)
        for t_at, ax, _ in arctaps:
            if abs(t_at - tap.time) <= 20:
                if (tx <= 0.40 and ax >= 0.60) or (tx >= 0.60 and ax <= 0.40):
                    diagonal_chord_count += 1
                    tension_event_times.append(tap.time)
                    break

    # Consecutive low sky/ground alternation (arctap y <= 0.25 alternating rapidly with ground taps)
    low_sky_ground_events = sorted(
        [(tap.time, "G") for tap in taps]
        + [(t_at, "LS") for t_at, _, ay in arctaps if ay <= 0.25],
        key=lambda x: x[0],
    )
    alt_runs = 0
    cur_run = 1
    for i in range(1, len(low_sky_ground_events)):
        t_prev, k_prev = low_sky_ground_events[i - 1]
        t_cur, k_cur = low_sky_ground_events[i]
        if k_cur != k_prev and 10 <= (t_cur - t_prev) <= 190:
            cur_run += 1
        else:
            if cur_run >= 4:
                alt_runs += 1
            cur_run = 1
    if cur_run >= 4:
        alt_runs += 1

    # Pure-ground / pure-sky stretch lengths (only across active spans)
    def max_mono_stretch_s(primary: list[int], secondary: list[int]) -> float:
        if not primary:
            return 0.0
        p_sorted = sorted(primary)
        s_sorted = sorted(secondary)
        best = 0.0
        s_idx = 0
        run_start = p_sorted[0]
        prev_p = p_sorted[0]
        for p in p_sorted:
            while s_idx < len(s_sorted) and s_sorted[s_idx] < run_start:
                s_idx += 1
            if s_idx < len(s_sorted) and s_sorted[s_idx] <= p:
                best = max(best, (prev_p - run_start) / 1000.0)
                while s_idx < len(s_sorted) and s_sorted[s_idx] <= p:
                    s_idx += 1
                run_start = p
            elif p - prev_p > 3000:
                best = max(best, (prev_p - run_start) / 1000.0)
                run_start = p
            prev_p = p
        best = max(best, (prev_p - run_start) / 1000.0)
        return best

    max_pure_ground_s = max_mono_stretch_s(ground_times, sky_times)
    max_pure_sky_s = max_mono_stretch_s(sky_times, ground_times)

    # Windowed repetition score (2.0s bins)
    repetition_score = 0.0
    if duration_s >= 8.0:
        n_bins = max(1, int(math.ceil((last_t - first_t + 1) / 2000.0)))
        feats = np.zeros((n_bins, 8), dtype=np.float32)
        for tap in taps:
            b = min(n_bins - 1, max(0, (tap.time - first_t) // 2000))
            feats[b, min(3, max(0, tap.lane - 1))] += 1.0
        for h in holds:
            b = min(n_bins - 1, max(0, (h.start_time - first_t) // 2000))
            feats[b, 4] += 1.0
        for a, _ in solid_arcs:
            b = min(n_bins - 1, max(0, (a.start_time - first_t) // 2000))
            feats[b, 5 + (a.color % 2)] += 1.0
        for t_at, _, _ in arctaps:
            b = min(n_bins - 1, max(0, (t_at - first_t) // 2000))
            feats[b, 7] += 1.0

        sims = []
        for b in range(n_bins - 1):
            n1 = np.linalg.norm(feats[b])
            n2 = np.linalg.norm(feats[b + 1])
            if n1 > 1.0 and n2 > 1.0:
                sims.append(float(np.dot(feats[b], feats[b + 1]) / (n1 * n2)))
        if sims:
            repetition_score = float(np.mean(sims))

    total_events = max(1, len(taps) + len(holds) + len(non_deco_arcs) + len(arctaps))
    ground_ratio = (len(taps) + len(holds)) / total_events
    sky_ratio = (len(non_deco_arcs) + len(arctaps)) / total_events

    # Arc micro-gaps (2..65ms at same position), accidental 0-25ms arc teleports (unbridged by 0-ms slams), single-arc color switches, and 4K keyboard artifacts
    arc_micro_gap_count = 0
    arc_teleport_count = 0
    slams_0ms = [a for a in all_solid if a.end_time <= a.start_time]
    for c in (0, 1):
        c_list = sorted([a for a in sust_arcs if a.color == c], key=lambda x: (x.start_time, x.end_time))
        for k in range(len(c_list) - 1):
            a_p, a_n = c_list[k], c_list[k + 1]
            dt = a_n.start_time - a_p.end_time
            dist = math.hypot(a_n.x_start - a_p.x_end, a_n.y_start - a_p.y_end)
            if 2 <= dt <= 65 and dist <= 0.12:
                arc_micro_gap_count += 1
            elif -5 <= dt <= 25 and dist > 0.15:
                bridged = any(
                    s.color == c
                    and abs(s.start_time - a_p.end_time) <= 25
                    and math.hypot(s.x_start - a_p.x_end, s.y_start - a_p.y_end) <= 0.15
                    and math.hypot(s.x_end - a_n.x_start, s.y_end - a_n.y_start) <= 0.15
                    for s in slams_0ms
                )
                if not bridged:
                    arc_teleport_count += 1

    single_arc_color_switch_count = 0
    sust_sorted = sorted(sust_arcs, key=lambda x: (x.start_time, x.end_time, x.color))
    sust_by_end = sorted(sust_arcs, key=lambda x: x.end_time)
    end_times_list = [x.end_time for x in sust_by_end]
    start_times_list = [x.start_time for x in sust_sorted]
    from bisect import bisect_left, bisect_right

    for i, a in enumerate(sust_sorted):
        if a.color not in (0, 1):
            continue
        e_lo = bisect_left(end_times_list, a.end_time - 35)
        e_hi = bisect_right(end_times_list, a.end_time + 35)
        co_in = any(
            sust_by_end[k] is not a
            and sust_by_end[k].color in (0, 1)
            and sust_by_end[k].color != a.color
            and math.hypot(sust_by_end[k].x_end - a.x_end, sust_by_end[k].y_end - a.y_end) <= 0.18
            for k in range(e_lo, e_hi)
        )
        if co_in:
            continue
        s_lo = max(i + 1, bisect_left(start_times_list, a.end_time - 5))
        s_hi = bisect_right(start_times_list, a.end_time + 65)
        out_same = [
            sust_sorted[j]
            for j in range(s_lo, s_hi)
            if sust_sorted[j].color in (0, 1)
            and math.hypot(sust_sorted[j].x_start - a.x_end, sust_sorted[j].y_start - a.y_end) <= 0.12
        ]
        if out_same and all(b.color != a.color for b in out_same):
            single_arc_color_switch_count += 1

    taps_sorted = sorted(taps, key=lambda x: (x.time, x.lane))
    sky_sorted = sorted(sky_times)
    fast_4k_jack_count = 0
    for k in range(1, len(taps_sorted)):
        dt = taps_sorted[k].time - taps_sorted[k - 1].time
        if taps_sorted[k].lane == taps_sorted[k - 1].lane and 15 < dt <= 105:
            fast_4k_jack_count += 1
    fast_4k_stair_count = 0
    for k in range(len(taps_sorted) - 3):
        ls4 = [taps_sorted[k + m].lane for m in range(4)]
        if ls4 in ([1, 2, 3, 4], [4, 3, 2, 1]):
            if all(15 < (taps_sorted[k + m + 1].time - taps_sorted[k + m].time) <= 105 for m in range(3)):
                fast_4k_stair_count += 1
    fast_3lane_roll_count = 0
    for k in range(len(taps_sorted) - 2):
        ls3 = [taps_sorted[k].lane, taps_sorted[k + 1].lane, taps_sorted[k + 2].lane]
        if ls3 in ([1, 2, 3], [2, 3, 4], [3, 2, 1], [4, 3, 2]):
            d1 = taps_sorted[k + 1].time - taps_sorted[k].time
            d2 = taps_sorted[k + 2].time - taps_sorted[k + 1].time
            if 15 < d1 <= 115 and 15 < d2 <= 115:
                fast_3lane_roll_count += 1
    max_fast_ground_run = 1 if taps_sorted else 0
    cur_g_run = 1
    si = 0
    for k in range(1, len(taps_sorted)):
        t_prev = taps_sorted[k - 1].time
        t_cur = taps_sorted[k].time
        while si < len(sky_sorted) and sky_sorted[si] < t_prev:
            si += 1
        has_sky = si < len(sky_sorted) and sky_sorted[si] <= t_cur
        if not has_sky and (t_cur - t_prev) <= 135:
            cur_g_run += 1
            if cur_g_run > max_fast_ground_run:
                max_fast_ground_run = cur_g_run
        else:
            cur_g_run = 1

    # Real discrete attack density (not inflated by arc/hold ticks), solid-arc time coverage, and low-arc tap collisions
    attack_count = len(taps) + len(arctaps)
    attack_nps = attack_count / max(duration_s, 1.0)
    attack_combo_share = attack_count / max(1, total_combo)

    # Distinct non-chord BPM-relative 16th-note attack intervals ratio (stamina/speed load)
    distinct_att_ts: list[int] = []
    for t_ev in sorted([tp.time for tp in taps_sorted] + [t_at for t_at, _, _ in arctaps]):
        if not distinct_att_ts or (t_ev - distinct_att_ts[-1]) > 15:
            distinct_att_ts.append(t_ev)
    fast_dt_thresh = fast_16th_threshold_ms(root_timings[0].bpm if root_timings else 180.0)
    if len(distinct_att_ts) >= 2:
        n_fast_iv = sum(1 for k in range(1, len(distinct_att_ts)) if (distinct_att_ts[k] - distinct_att_ts[k - 1]) <= fast_dt_thresh)
        fast_attack_ratio = n_fast_iv / float(len(distinct_att_ts) - 1)
    else:
        fast_attack_ratio = 0.0

    # Single-hand rapid jacks (dt <= 95ms) or huge ArcTap horizontal teleports while 1 hand is locked on a Hold or Arc
    one_hand_fast_jump_count = 0
    if arctaps and (sust_holds or sust_arcs):
        ats_ord_1h = sorted(arctaps, key=lambda x: x[0])
        for k_at in range(1, len(ats_ord_1h)):
            t0_at, x0_at, _ = ats_ord_1h[k_at - 1]
            t1_at, x1_at, _ = ats_ord_1h[k_at]
            dt_at = t1_at - t0_at
            if dt_at <= 15 or dt_at > 185:
                continue
            locked = any(h.start_time <= t0_at and h.end_time >= t1_at for h in sust_holds) or any(
                a.start_time <= t0_at and a.end_time >= t1_at for a in sust_arcs
            )
            if not locked:
                continue
            dx_at = abs(x1_at - x0_at)
            if dt_at <= 95 or (dt_at <= 115 and dx_at > 0.45) or (dt_at <= 185 and dx_at > 0.65):
                one_hand_fast_jump_count += 1

    # Fresh inverted dual-arc starts (BLUE spawning on right x>=0.70 & RED spawning on left x<=0.30 without upstream chain)
    inverted_dual_arc_count = 0
    if len(sust_sorted) >= 2:
        for ia_d, a_d in enumerate(sust_sorted):
            if a_d.color != 0 or a_d.x_start < 0.70:
                continue
            a_chained = any(
                k != ia_d
                and sust_sorted[k].color == 0
                and -5 <= (a_d.start_time - sust_sorted[k].end_time) <= 75
                and math.hypot(a_d.x_start - sust_sorted[k].x_end, a_d.y_start - sust_sorted[k].y_end) <= 0.14
                for k in range(len(sust_sorted))
            )
            if a_chained:
                continue
            s_lo_d = bisect_left(start_times_list, a_d.start_time - 25)
            s_hi_d = bisect_right(start_times_list, a_d.start_time + 25)
            for jb_d in range(s_lo_d, s_hi_d):
                b_d = sust_sorted[jb_d]
                if b_d.color != 1 or b_d.x_start > 0.30:
                    continue
                b_chained = any(
                    k != jb_d
                    and sust_sorted[k].color == 1
                    and -5 <= (b_d.start_time - sust_sorted[k].end_time) <= 75
                    and math.hypot(b_d.x_start - sust_sorted[k].x_end, b_d.y_start - sust_sorted[k].y_end) <= 0.14
                    for k in range(len(sust_sorted))
                )
                if not b_chained:
                    inverted_dual_arc_count += 1
                    break

    arc_ivs = sorted((a.start_time, a.end_time) for a in sust_arcs if a.end_time > a.start_time)
    merged_arc_ivs: list[tuple[int, int]] = []
    for s, e in arc_ivs:
        if not merged_arc_ivs or s > merged_arc_ivs[-1][1]:
            merged_arc_ivs.append((s, e))
        else:
            merged_arc_ivs[-1] = (merged_arc_ivs[-1][0], max(merged_arc_ivs[-1][1], e))
    arc_cov_ms = sum(e - s for s, e in merged_arc_ivs)
    arc_time_coverage = min(1.0, (arc_cov_ms / 1000.0) / max(duration_s, 1.0)) if duration_s > 0 else 0.0

    max_arc_span_s = 0.0
    if merged_arc_ivs:
        sp_s, sp_e = merged_arc_ivs[0]
        for s, e in merged_arc_ivs[1:]:
            if (s - sp_e) <= 1500:
                sp_e = max(sp_e, e)
            else:
                max_arc_span_s = max(max_arc_span_s, (sp_e - sp_s) / 1000.0)
                sp_s, sp_e = s, e
        max_arc_span_s = max(max_arc_span_s, (sp_e - sp_s) / 1000.0)

    arc_tap_collision_count = 0
    for tp in taps_sorted:
        if tp.lane not in (1, 2, 3, 4):
            continue
        act_a = [a for a in sust_arcs if (a.start_time - 10) <= tp.time <= (a.end_time + 15)]
        if not act_a:
            continue
        tx = _lane_world_x(tp.lane)
        for a in act_a:
            t_eval = float(min(a.end_time, max(a.start_time, tp.time)))
            ax, ay = evaluate_arc_position(a, t_eval)
            blue_trap = a.color == 0 and a.x_start >= 0.70 and a.x_end <= 0.30 and min(a.y_start, a.y_end, ay) <= 0.40 and tp.lane == 1
            red_trap = a.color == 1 and a.x_start <= 0.30 and a.x_end >= 0.70 and min(a.y_start, a.y_end, ay) <= 0.40 and tp.lane == 4
            if blue_trap or red_trap or (ay <= 0.45 and abs(ax - tx) <= 0.26):
                arc_tap_collision_count += 1
                break

    # ArcTap overlaps with solid arc head/tail/body (bounded bisect window -> O(N log N))
    max_sust_arc_dur = max(((a.end_time - a.start_time) for a in sust_sorted), default=0)
    arctap_arc_overlap_count = 0
    if arctaps and sust_sorted:
        for t_at, ax, ay in arctaps:
            lo_a = bisect_left(start_times_list, t_at - max_sust_arc_dur - 35)
            hi_a = bisect_right(start_times_list, t_at + 35)
            for idx_a in range(lo_a, hi_a):
                sa = sust_sorted[idx_a]
                if abs(t_at - sa.end_time) <= 35 and math.hypot(ax - sa.x_end, ay - sa.y_end) <= 0.22:
                    arctap_arc_overlap_count += 1
                    break
                if abs(t_at - sa.start_time) <= 35 and math.hypot(ax - sa.x_start, ay - sa.y_start) <= 0.20:
                    arctap_arc_overlap_count += 1
                    break
                if sa.start_time < t_at < sa.end_time:
                    sx, sy = evaluate_arc_position(sa, float(t_at))
                    if math.hypot(ax - sx, ay - sy) <= 0.20:
                        arctap_arc_overlap_count += 1
                        break

    # Fast alternating stream hand-order crossings (x_L > x_R + 0.04) & outgoing single-arc color mismatches
    fast_stream_hand_cross_count = 0
    inst_nodes = sorted(
        [(tp.time, _lane_to_x(tp.lane), 0) for tp in taps]
        + [(t_at, float(ax), 1) for t_at, ax, _ in arctaps],
        key=lambda x: (x[0], x[2]),
    )
    if len(inst_nodes) >= 2:
        holds_sorted = sorted(sust_holds, key=lambda h: (h.start_time, h.end_time))
        hold_starts = [h.start_time for h in holds_sorted]
        holds_by_end = sorted(sust_holds, key=lambda h: h.end_time)
        hold_ends = [h.end_time for h in holds_by_end]
        max_sust_hold_dur = max(((h.end_time - h.start_time) for h in holds_sorted), default=0)

        def _fast_dt_val(t_ms: int) -> int:
            bpm = abs(compute_bpm_at(root_timings, t_ms))
            if bpm < 30.0:
                bpm = 150.0
            return int(max(80, min(118, round((60000.0 / bpm) * 0.38))))

        def _has_sust_near(t_ms: int) -> bool:
            if sust_sorted:
                la = bisect_left(start_times_list, t_ms - max_sust_arc_dur)
                ha = bisect_right(start_times_list, t_ms + 10)
                for ia in range(la, ha):
                    a = sust_sorted[ia]
                    if (a.start_time - 10) <= t_ms < _eff_end(a.start_time, a.end_time, 15):
                        return True
            if holds_sorted:
                lh = bisect_left(hold_starts, t_ms - max_sust_hold_dur)
                hh = bisect_right(hold_starts, t_ms + 10)
                for ih in range(lh, hh):
                    h = holds_sorted[ih]
                    if (h.start_time - 10) <= t_ms < _eff_end(h.start_time, h.end_time, 15):
                        return True
            return False

        fast_streams: list[list[tuple[int, float, int]]] = []
        cur_fs: list[tuple[int, float, int]] = []
        n_in = len(inst_nodes)
        for idx_i, nd in enumerate(inst_nodes):
            t_nd = nd[0]
            is_ch = (idx_i > 0 and (t_nd - inst_nodes[idx_i - 1][0]) <= 10) or (
                idx_i + 1 < n_in and (inst_nodes[idx_i + 1][0] - t_nd) <= 10
            )
            if is_ch or _has_sust_near(t_nd):
                if len(cur_fs) >= 2:
                    fast_streams.append(cur_fs)
                cur_fs = []
                continue
            if cur_fs:
                dt = t_nd - cur_fs[-1][0]
                if 15 < dt <= _fast_dt_val(t_nd):
                    cur_fs.append(nd)
                else:
                    if len(cur_fs) >= 2:
                        fast_streams.append(cur_fs)
                    cur_fs = [nd]
            else:
                cur_fs = [nd]
        if len(cur_fs) >= 2:
            fast_streams.append(cur_fs)

        for fs in fast_streams:
            m_fs = len(fs)
            t_first = fs[0][0]
            fdt_in = _fast_dt_val(t_first)
            anchored_h: Optional[int] = None
            ea_lo = bisect_left(end_times_list, t_first - fdt_in)
            ea_hi = bisect_right(end_times_list, t_first)
            end_colors = [sust_by_end[k].color for k in range(ea_lo, ea_hi) if sust_by_end[k].color in (0, 1)]
            if end_colors and len(set(end_colors)) == 1:
                anchored_h = 1 - end_colors[-1]
            else:
                eh_lo = bisect_left(hold_ends, t_first - fdt_in)
                eh_hi = bisect_right(hold_ends, t_first)
                if eh_hi - eh_lo == 1:
                    anchored_h = 0 if holds_by_end[eh_lo].lane >= 3 else 1

            if anchored_h is not None:
                h0 = anchored_h
            else:
                xs_fs = [nd[1] for nd in fs]

                def _fs_parity_cost(start_h: int) -> float:
                    c_val = 0.0
                    for k_f in range(m_fs):
                        hk = (start_h + k_f) % 2
                        if hk == 0 and xs_fs[k_f] > 0.50:
                            c_val += xs_fs[k_f] - 0.50
                        elif hk == 1 and xs_fs[k_f] < 0.50:
                            c_val += 0.50 - xs_fs[k_f]
                        if k_f > 0:
                            xl = xs_fs[k_f - 1] if (start_h + k_f - 1) % 2 == 0 else xs_fs[k_f]
                            xr = xs_fs[k_f] if hk == 1 else xs_fs[k_f - 1]
                            if xl > xr + 0.04:
                                c_val += 2.0 * (xl - xr)
                    return c_val

                h0 = 0 if _fs_parity_cost(0) <= _fs_parity_cost(1) else 1

            for k_f in range(1, m_fs):
                hp = (h0 + k_f - 1) % 2
                xp, xc = fs[k_f - 1][1], fs[k_f][1]
                xl, xr = (xp, xc) if hp == 0 else (xc, xp)
                if xl > xr + 0.04:
                    fast_stream_hand_cross_count += 1

            t_last = fs[-1][0]
            h_last = (h0 + m_fs - 1) % 2
            fdt_out = _fast_dt_val(t_last)
            oa_lo = bisect_right(start_times_list, t_last + 15)
            oa_hi = bisect_right(start_times_list, t_last + fdt_out)
            out_arcs = [sust_sorted[k] for k in range(oa_lo, oa_hi) if sust_sorted[k].color in (0, 1)]
            if out_arcs:
                min_st = out_arcs[0].start_time
                heads = [a for a in out_arcs if (a.start_time - min_st) <= 25]
                if len(heads) == 1 and heads[0].color == h_last:
                    h_arc = heads[0]
                    # Skip if the arc starts as a 2-hand chord or carries opposite-side notes (sightread-locked color)
                    in_lo = bisect_left(inst_nodes, (h_arc.start_time - 25, -9.0, 0))
                    in_hi = bisect_right(inst_nodes, (h_arc.start_time + 25, 9.0, 9))
                    chord_at_head = (in_hi > in_lo) or any(
                        abs(h.start_time - h_arc.start_time) <= 25 for h in holds_sorted
                    )
                    eff_ha = _eff_end(h_arc.start_time, h_arc.end_time, 15)
                    ov_lo = bisect_left(inst_nodes, (h_arc.start_time - 10, -9.0, 0))
                    ov_hi = bisect_left(inst_nodes, (eff_ha, -9.0, 0))
                    if not chord_at_head and ov_hi == ov_lo:
                        fast_stream_hand_cross_count += 1

            # Check outgoing single non-chorded Hold crossing against last note hand
            oh_lo = bisect_right(hold_starts, t_last + 15)
            oh_hi = bisect_right(hold_starts, t_last + fdt_out)
            out_h = [holds_sorted[k] for k in range(oh_lo, oh_hi) if holds_sorted[k].lane in (1, 2, 3, 4)]
            if len(out_h) == 1:
                h_out = out_h[0]
                in_h_lo = bisect_left(inst_nodes, (h_out.start_time - 25, -9.0, 0))
                in_h_hi = bisect_right(inst_nodes, (h_out.start_time + 25, 9.0, 9))
                sa_h_lo = bisect_left(start_times_list, h_out.start_time - 25)
                sa_h_hi = bisect_right(start_times_list, h_out.start_time + 25)
                if in_h_hi == in_h_lo and sa_h_hi == sa_h_lo:
                    xp_l = fs[-1][1]
                    xh_l = _lane_to_x(h_out.lane)
                    xl_h, xr_h = (xp_l, xh_l) if h_last == 0 else (xh_l, xp_l)
                    if xl_h > xr_h + 0.04:
                        fast_stream_hand_cross_count += 1

    if audio_path is not None:
        audio_align, intensity_5s = _analyze_audio_pacing(sorted(set(tension_event_times)), audio_path)
    else:
        audio_align, intensity_5s = 0.0, np.zeros(0, dtype=np.float32)

    # Single-arc sightread color mismatches (strong right BLUE+left notes / left RED+right notes,
    # or unaccompanied solo right BLUE / left RED arcs not exiting a fast stream)
    single_arc_sightread_mismatch_count = 0
    if sust_sorted and (taps_sorted or sust_holds or arctaps):
        tap_times_list = [tp.time for tp in taps_sorted]
        arctaps_sorted = sorted(arctaps, key=lambda x: x[0])
        at_times_list = [x[0] for x in arctaps_sorted]
        holds_list = sorted(sust_holds, key=lambda h: h.start_time)
        inst_times_sa = sorted([tp.time for tp in taps_sorted] + [t_at for t_at, _, _ in arctaps_sorted])
        max_sust_dur_s = max(((a.end_time - a.start_time) for a in sust_sorted), default=0)
        n_sa = len(sust_sorted)
        vis_sa = [False] * n_sa
        for i_sa in range(n_sa):
            if vis_sa[i_sa] or sust_sorted[i_sa].color not in (0, 1):
                continue
            comp_sa = [i_sa]
            vis_sa[i_sa] = True
            stk_sa = [i_sa]
            while stk_sa:
                u = stk_sa.pop()
                au = sust_sorted[u]
                w_lo = bisect_left(start_times_list, au.start_time - max_sust_dur_s - 75)
                w_hi = bisect_right(start_times_list, au.end_time + 75)
                for v in range(w_lo, w_hi):
                    if vis_sa[v] or sust_sorted[v].color != au.color:
                        continue
                    av = sust_sorted[v]
                    if (
                        (-5 <= (av.start_time - au.end_time) <= 75 and math.hypot(av.x_start - au.x_end, av.y_start - au.y_end) <= 0.14)
                        or (-5 <= (au.start_time - av.end_time) <= 75 and math.hypot(au.x_start - av.x_end, au.y_start - av.y_end) <= 0.14)
                    ):
                        vis_sa[v] = True
                        comp_sa.append(v)
                        stk_sa.append(v)
            comp_arcs_sa = sorted([sust_sorted[idx] for idx in comp_sa], key=lambda a: (a.start_time, a.end_time))
            col_sa = comp_arcs_sa[0].color
            has_dual_sa = False
            for a in comp_arcs_sa:
                d_lo = bisect_left(start_times_list, a.start_time - max_sust_dur_s)
                d_hi = bisect_right(start_times_list, a.end_time)
                if any(
                    sust_sorted[j].color in (0, 1)
                    and sust_sorted[j].color != col_sa
                    and min(a.end_time, sust_sorted[j].end_time) - max(a.start_time, sust_sorted[j].start_time) > 30
                    for j in range(d_lo, d_hi)
                ):
                    has_dual_sa = True
                    break
            if has_dual_sa:
                continue
            diffs_sa: list[float] = []
            nxs_sa: list[float] = []
            for a in comp_arcs_sa:
                eff_e = _eff_end(a.start_time, a.end_time, 15)
                tp_lo = bisect_left(tap_times_list, a.start_time - 10)
                tp_hi = bisect_left(tap_times_list, eff_e)
                for k_tp in range(tp_lo, tp_hi):
                    tp = taps_sorted[k_tp]
                    ax, _ = evaluate_arc_position(a, float(tp.time))
                    nx = _lane_to_x(tp.lane)
                    diffs_sa.append(ax - nx)
                    nxs_sa.append(nx)
                for h in holds_list:
                    if h.start_time >= a.end_time:
                        break
                    if min(a.end_time, h.end_time) - max(a.start_time, h.start_time) > 30:
                        tm = 0.5 * (max(a.start_time, h.start_time) + min(a.end_time, h.end_time))
                        ax, _ = evaluate_arc_position(a, tm)
                        nx = _lane_to_x(h.lane)
                        diffs_sa.append(ax - nx)
                        nxs_sa.append(nx)
                at_lo = bisect_left(at_times_list, a.start_time - 10)
                at_hi = bisect_left(at_times_list, eff_e)
                for k_at in range(at_lo, at_hi):
                    t_at, atx, _ = arctaps_sorted[k_at]
                    ax, _ = evaluate_arc_position(a, float(t_at))
                    diffs_sa.append(ax - atx)
                    nxs_sa.append(atx)
            if diffs_sa:
                x0_sa = float(comp_arcs_sa[0].x_start)
                mn_sa = sum(nxs_sa) / len(nxs_sa)
                md_sa = sum(diffs_sa) / len(diffs_sa)
                if (col_sa == 0 and x0_sa >= 0.50 and mn_sa <= 0.45 and md_sa >= 0.25) or (
                    col_sa == 1 and x0_sa <= 0.50 and mn_sa >= 0.55 and md_sa <= -0.25
                ):
                    single_arc_sightread_mismatch_count += 1
            else:
                a0_sa = comp_arcs_sa[0]
                bpm_sa = abs(compute_bpm_at(root_timings, a0_sa.start_time))
                if bpm_sa < 30.0:
                    bpm_sa = 150.0
                fdt_sa = int(max(80, min(118, round((60000.0 / bpm_sa) * 0.38))))
                idx_pi = bisect_left(inst_times_sa, a0_sa.start_time - 15)
                from_fast_stream = (
                    idx_pi >= 2
                    and (a0_sa.start_time - inst_times_sa[idx_pi - 1]) <= fdt_sa
                    and (inst_times_sa[idx_pi - 1] - inst_times_sa[idx_pi - 2]) <= fdt_sa
                )
                comp_sa_set = set(comp_sa)
                comp_sa_objs = {id(sust_sorted[idx]) for idx in comp_sa_set}
                ea_sa_lo = bisect_left(end_times_list, a0_sa.start_time - fdt_sa)
                ea_sa_hi = bisect_right(end_times_list, a0_sa.start_time)
                after_same_side_arc = any(
                    id(sust_by_end[k]) not in comp_sa_objs
                    and (
                        (a0_sa.x_start >= 0.75 and sust_by_end[k].x_end >= 0.50)
                        or (a0_sa.x_start <= 0.25 and sust_by_end[k].x_end <= 0.50)
                        or (
                            sust_by_end[k].color in (0, 1)
                            and sust_by_end[k].color != col_sa
                            and (a0_sa.start_time - sust_by_end[k].end_time) <= 25
                            and math.hypot(
                                a0_sa.x_start - sust_by_end[k].x_end,
                                a0_sa.y_start - sust_by_end[k].y_end,
                            )
                            > 0.15
                        )
                    )
                    for k in range(ea_sa_lo, ea_sa_hi)
                )
                if not from_fast_stream and not after_same_side_arc:
                    x0_sa = float(a0_sa.x_start)
                    tot_w_sa = sum(max(1, a.end_time - a.start_time) for a in comp_arcs_sa)
                    mean_x_sa = sum(0.5 * (a.x_start + a.x_end) * max(1, a.end_time - a.start_time) for a in comp_arcs_sa) / tot_w_sa
                    if (col_sa == 0 and x0_sa >= 0.75 and mean_x_sa >= 0.60) or (
                        col_sa == 1 and x0_sa <= 0.25 and mean_x_sa <= 0.40
                    ):
                        single_arc_sightread_mismatch_count += 1

    # Pacing & evenness across active chart body (8s Atk/s CV, solo-arc dull windows, audio energy correlation & chorus underchart)
    attack_all_sorted = sorted([tp.time for tp in taps_sorted] + [t_at for t_at, _, _ in arctaps])
    solo_arc_dull_window_count = 0
    density_cv = 0.0
    if duration_s >= 24.0 and all_times:
        span_ms = last_t - first_t
        w_atks: list[float] = []
        max_arc_dur_8s = max(((a.end_time - a.start_time) for a in sust_sorted), default=0)
        b_lo = int(round(first_t + 0.08 * span_ms))
        b_hi = int(round(last_t - 0.08 * span_ms))
        for ws in range(b_lo, max(b_lo + 1, b_hi - 4000), 8000):
            we = ws + 8000
            a_i0 = bisect_left(attack_all_sorted, ws)
            a_i1 = bisect_left(attack_all_sorted, we)
            w_atk_nps = (a_i1 - a_i0) / 8.0
            w_atks.append(w_atk_nps)
            if w_atk_nps <= 1.5 and sust_sorted:
                arc_i0 = bisect_left(start_times_list, ws - max_arc_dur_8s)
                arc_i1 = bisect_left(start_times_list, we)
                n_arcs_w = sum(1 for k in range(arc_i0, arc_i1) if sust_sorted[k].end_time > ws)
                if n_arcs_w >= 4:
                    dual_ms_w = sum(max(0, min(e, we) - max(s, ws)) for s, e in merged_dual if e > ws and s < we)
                    if (dual_ms_w / 8000.0) < 0.25:
                        solo_arc_dull_window_count += 1
        if len(w_atks) >= 2 and float(np.mean(w_atks)) > 1e-6:
            density_cv = float(np.std(w_atks) / float(np.mean(w_atks)))

    st_key = style if style in STYLE_BALANCE_TARGETS else "balanced"
    exp_atk_ref = expected_attack_nps_for_rating(
        target_rating if target_rating is not None else (10.5 if target_diff_class >= 2 else 7.0)
    )
    if st_key in ("stream", "sky_ground"):
        exp_atk_ref *= 1.10
    elif st_key == "arc_heavy":
        exp_atk_ref *= 0.80

    energy_density_corr = 0.0
    chorus_underchart_count = 0
    if audio_path is not None and len(intensity_5s) > 0 and duration_s >= 20.0:
        act_int_vals: list[float] = []
        act_atk_vals: list[float] = []
        for b_idx, inten in enumerate(intensity_5s):
            bs, be = b_idx * 5000, (b_idx + 1) * 5000
            k0 = bisect_left(attack_all_sorted, bs)
            k1 = bisect_left(attack_all_sorted, be)
            b_atk_nps = (k1 - k0) / 5.0
            if float(inten) >= 0.10:
                act_int_vals.append(float(inten))
                act_atk_vals.append(b_atk_nps)
            if float(inten) >= 0.65 and b_atk_nps < 0.45 * exp_atk_ref:
                dual_ms_5 = sum(max(0, min(e, be) - max(s, bs)) for s, e in merged_dual if e > bs and s < be)
                if (dual_ms_5 / 5000.0) < 0.35:
                    chorus_underchart_count += 1
        if len(act_int_vals) >= 4 and float(np.std(act_int_vals)) > 1e-6 and float(np.std(act_atk_vals)) > 1e-6:
            corr_val = float(np.corrcoef(act_int_vals, act_atk_vals)[0, 1])
            if np.isfinite(corr_val):
                energy_density_corr = corr_val

    # Detached/opposite-color 0-ms slams + stacked 0-ms slam spam + empty void traces + invalid solid colors
    detached_slam_count = sum(
        1
        for s in slams_0ms
        if math.hypot(s.x_end - s.x_start, s.y_end - s.y_start) <= 0.05
        or not any(
            a.color == s.color
            and (
                (abs(s.start_time - a.end_time) <= 25 and math.hypot(s.x_start - a.x_end, s.y_start - a.y_end) <= 0.18)
                or (abs(s.start_time - a.start_time) <= 25 and math.hypot(s.x_end - a.x_start, s.y_end - a.y_start) <= 0.18)
            )
            for a in sust_arcs
        )
    )
    stacked_slam_spam_count = 0
    for c_sl in (0, 1):
        sl_ts = sorted(s.start_time for s in slams_0ms if s.color == c_sl)
        for k_sl in range(1, len(sl_ts)):
            if (sl_ts[k_sl] - sl_ts[k_sl - 1]) <= 40:
                stacked_slam_spam_count += 1
    detached_mystery_arc_count = (
        detached_slam_count + stacked_slam_spam_count + empty_void_trace_count + invalid_solid_color_count
    )

    # Instant hold-to-sky-arc hand teleports (same-hand hold release directly into high sky arc, or dual holds -> dual sky arcs)
    hold_to_sky_arc_teleport_count = 0
    for h in sust_holds:
        if h.lane not in (1, 2, 3, 4):
            continue
        for a in sust_arcs:
            if a.y_start < 0.55 or not (-15 <= (a.start_time - h.end_time) <= 75):
                continue
            same_hand = (h.lane in (1, 2) and a.color == 0) or (h.lane in (3, 4) and a.color == 1)
            dual_arrival = any(
                o is not a and o.color in (0, 1) and o.color != a.color and abs(o.start_time - a.start_time) <= 25
                for o in sust_arcs
            )
            if same_hand or dual_arrival:
                hold_to_sky_arc_teleport_count += 1
                break

    metrics = ChartMetrics(
        total_combo=total_combo,
        duration_s=round(duration_s, 2),
        nps=round(nps, 2),
        tap_count=len(taps),
        hold_count=len(holds),
        solid_arc_count=len(non_deco_arcs),
        decorative_slam_count=len(deco_slams),
        arctap_count=len(arctaps),
        ground_ratio=round(ground_ratio, 3),
        sky_ratio=round(sky_ratio, 3),
        max_gap_s=round(max_gap_s, 2),
        avg_arc_disp=round(avg_arc_disp, 3),
        max_rotation_deg=round(max_obs_rot_deg, 1),
        oob_arc_ratio=round(oob_arc_ratio, 3),
        max_oob_streak_s=round(max_oob_streak_s, 2),
        fragmented_arc_ratio=round(fragmented_arc_ratio, 3),
        wiggly_arc_count=wiggly_count,
        low_sky_ground_alt_runs=alt_runs,
        max_pure_ground_s=round(max_pure_ground_s, 2),
        max_pure_sky_s=round(max_pure_sky_s, 2),
        repetition_score=round(repetition_score, 3),
        diagonal_chord_count=diagonal_chord_count,
        cross_hand_ratio=round(cross_hand_ratio, 3),
        playable_tg_count=playable_tg_count,
        audio_alignment=round(audio_align, 3),
        max_hold_s=round(max_hold_s, 2),
        overlong_hold_count=overlong_hold_count,
        same_lane_hold_tap_count=same_lane_hold_tap_count,
        extra_note_over_two_finger_count=extra_note_over_two_finger_count,
        arc_micro_gap_count=arc_micro_gap_count,
        single_arc_color_switch_count=single_arc_color_switch_count,
        fast_4k_jack_count=fast_4k_jack_count,
        fast_4k_stair_count=fast_4k_stair_count,
        max_fast_ground_run=max_fast_ground_run,
        attack_count=attack_count,
        attack_nps=round(attack_nps, 2),
        attack_combo_share=round(attack_combo_share, 3),
        arc_time_coverage=round(arc_time_coverage, 3),
        max_arc_span_s=round(max_arc_span_s, 2),
        arc_tap_collision_count=arc_tap_collision_count,
        arctap_arc_overlap_count=arctap_arc_overlap_count,
        fast_3lane_roll_count=fast_3lane_roll_count,
        fast_stream_hand_cross_count=fast_stream_hand_cross_count,
        single_arc_sightread_mismatch_count=single_arc_sightread_mismatch_count,
        solo_arc_dull_window_count=solo_arc_dull_window_count,
        density_cv=round(density_cv, 3),
        energy_density_corr=round(energy_density_corr, 3),
        chorus_underchart_count=chorus_underchart_count,
        arc_teleport_count=arc_teleport_count,
        fast_attack_ratio=round(fast_attack_ratio, 3),
        one_hand_fast_jump_count=one_hand_fast_jump_count,
        inverted_dual_arc_count=inverted_dual_arc_count,
        detached_mystery_arc_count=detached_mystery_arc_count,
        hold_to_sky_arc_teleport_count=hold_to_sky_arc_teleport_count,
    )

    # ===== Compute Soft Reward Components =====
    soft_scores: dict[str, float] = {}

    # 1. Combo target guidance (1000-2000 for high difficulties)
    if target_combo_range is not None and target_diff_class >= 2:
        c_lo, c_hi = target_combo_range
        if c_lo <= total_combo <= c_hi:
            soft_scores["combo_score"] = 2.0
        elif total_combo < c_lo:
            soft_scores["combo_score"] = max(-4.0, 2.0 - 4.0 * ((c_lo - total_combo) / max(c_lo, 1)))
        else:
            soft_scores["combo_score"] = max(-2.0, 2.0 - 2.0 * ((total_combo - c_hi) / max(c_hi, 1)))
    else:
        soft_scores["combo_score"] = 1.0 if total_combo >= 200 else -1.0

    # 2. Blank space penalty (> 3.5s active gap)
    soft_scores["blank_penalty"] = -1.5 * max(0.0, max_gap_s - 3.5)

    # 3. Pattern diversity & anti-degenerate penalties
    soft_scores["fragmented_arc_penalty"] = -3.0 * max(0.0, fragmented_arc_ratio - 0.25)
    soft_scores["repetition_penalty"] = -2.5 * max(0.0, repetition_score - 0.86)
    soft_scores["low_sky_ground_alt_penalty"] = -0.8 * alt_runs
    soft_scores["mono_dimension_penalty"] = -0.5 * (
        max(0.0, max_pure_ground_s - 12.0) + max(0.0, max_pure_sky_s - 12.0)
    )
    soft_scores["wiggly_noodle_penalty"] = -0.7 * wiggly_count

    # 4. Out-of-bounds control
    oob_bonus = 0.6 * min(oob_arc_ratio, 0.20) / 0.20 if oob_arc_ratio > 0 else 0.0
    oob_streak_pen = -1.2 * max(0.0, max_oob_streak_s - 3.0)
    extreme_pen = -0.5 * extreme_oob_count
    soft_scores["oob_score"] = oob_bonus + oob_streak_pen + extreme_pen

    # 5. Tension, chords, cross-hand & musicality
    disp_reward = 1.5 * min(1.0, avg_arc_disp / 0.55)
    slam_reward = 0.8 * min(1.0, len(deco_slams) / 20.0)
    chord_reward = 1.0 * min(1.0, diagonal_chord_count / 12.0)
    cross_reward = 0.6 * min(1.0, cross_hand_ratio / 0.20)
    audio_reward = 1.5 * audio_align if audio_path is not None else 0.0
    soft_scores["tension_musicality"] = disp_reward + slam_reward + chord_reward + cross_reward + audio_reward

    # 6. Timinggroup moderation (> 4 playable timinggroups/min penalized)
    tg_per_min = playable_tg_count / max(duration_s / 60.0, 1.0)
    soft_scores["timinggroup_penalty"] = -0.5 * max(0.0, tg_per_min - 4.0)

    # 7. Arc fluidity (curved easings, diagonal 2D motion, and simultaneous red+blue arcs)
    if len(non_deco_arcs) >= 4:
        curved_arc_ratio = sum(1 for a in non_deco_arcs if a.easing != "s") / len(non_deco_arcs)
        diag_arc_ratio = (
            sum(
                1
                for a in non_deco_arcs
                if abs(a.x_end - a.x_start) > 0.05 and abs(a.y_end - a.y_start) > 0.05
            )
            / len(non_deco_arcs)
        )
        tot_arc_ms = max(1, sum(max(0, a.end_time - a.start_time) for a in non_deco_arcs))
        dual_arc_ms = sum(max(0, e - s) for s, e in merged_dual)
        dual_arc_ratio = dual_arc_ms / tot_arc_ms
        soft_scores["arc_fluidity"] = (
            0.8 * min(1.0, curved_arc_ratio / 0.20)
            + 0.6 * min(1.0, diag_arc_ratio / 0.30)
            + 0.8 * min(1.0, dual_arc_ratio / 0.25)
        )
    else:
        soft_scores["arc_fluidity"] = 0.0

    # 8. Sky/ground balance (reward tap<->sky alternations, curb arctap overspam & ground-level arctaps)
    alt_pool = sorted(
        [(tap.time, "G") for tap in taps]
        + [(t_at, "S") for t_at, _, ay in arctaps if ay >= 0.50],
        key=lambda x: x[0],
    )
    sky_ground_alt_count = 0
    for i in range(1, len(alt_pool)):
        if alt_pool[i][1] != alt_pool[i - 1][1] and 40 <= (alt_pool[i][0] - alt_pool[i - 1][0]) <= 190:
            sky_ground_alt_count += 1
    alt_bonus = 0.6 * min(1.0, sky_ground_alt_count / 20.0)
    arctap_vs_tap_ratio = len(arctaps) / max(1, len(taps) + len(arctaps))
    arctap_overuse_pen = (
        -2.0 * max(0.0, arctap_vs_tap_ratio - 0.72)
        if (len(taps) + len(arctaps)) >= 20
        else 0.0
    )
    ground_arctap_ratio = sum(1 for _, _, ay in arctaps if ay <= 0.15) / max(1, len(arctaps))
    ground_arctap_pen = -1.5 * ground_arctap_ratio if len(arctaps) >= 5 else 0.0
    soft_scores["sky_ground_balance"] = alt_bonus + arctap_overuse_pen + ground_arctap_pen

    # 9. Two-finger playability & hold sanity penalties
    soft_scores["two_finger_hold_penalty"] = (
        -1.5 * overlong_hold_count
        - 1.0 * same_lane_hold_tap_count
        - 0.5 * extra_note_over_two_finger_count
    )

    # 10. Arc continuity (no quantization breaks or single-arc color flips) & 2-finger ergonomics (anti-4K mania)
    jack_pen_w = 0.0 if allow_fast_jacks else 0.25
    sr_pen_w = 0.35 if preserve_cross_hand else 0.7
    inv_dual_pen_w = 0.40 if preserve_cross_hand else 0.8
    soft_scores["arc_continuity_and_ergonomics"] = (
        -0.15 * arc_micro_gap_count
        - 0.8 * single_arc_color_switch_count
        - jack_pen_w * fast_4k_jack_count
        - 0.8 * fast_4k_stair_count
        - 0.15 * max(0, max_fast_ground_run - 14)
        - 0.6 * arc_tap_collision_count
        - 0.8 * arctap_arc_overlap_count
        - 0.35 * fast_3lane_roll_count
        - 0.25 * fast_stream_hand_cross_count
        - sr_pen_w * single_arc_sightread_mismatch_count
        - 0.6 * arc_teleport_count
        - 0.7 * one_hand_fast_jump_count
        - inv_dual_pen_w * inverted_dual_arc_count
        - 0.9 * detached_mystery_arc_count
        - 0.8 * hold_to_sky_arc_teleport_count
    )

    # 11. Pacing & difficulty evenness (penalize chorus solo-arc dull loops & extreme density variance)
    pacing_score = (
        -1.2 * solo_arc_dull_window_count
        - 1.0 * chorus_underchart_count
        - 3.0 * max(0.0, density_cv - 0.48)
    )
    if audio_path is not None and duration_s >= 20.0:
        pacing_score += 1.5 * float(np.clip(energy_density_corr, -0.5, 1.0))
    soft_scores["pacing_and_evenness"] = pacing_score

    # 12. Style-aware arc/attack balance & real discrete attack NPS (prevents inflated arc-only "fake high combo" charts)
    st_tgt = STYLE_BALANCE_TARGETS[st_key]
    style_score = 0.0
    if duration_s >= 15.0 and total_combo >= 40:
        if st_tgt["arc_cov_lo"] <= arc_time_coverage <= st_tgt["arc_cov_hi"]:
            style_score += 1.2
        elif arc_time_coverage > st_tgt["arc_cov_hi"]:
            style_score -= 10.0 * (arc_time_coverage - st_tgt["arc_cov_hi"])
        else:
            style_score -= 5.0 * (st_tgt["arc_cov_lo"] - arc_time_coverage)

        if st_tgt["atk_share_lo"] <= attack_combo_share <= st_tgt["atk_share_hi"]:
            style_score += 1.2
        elif attack_combo_share < st_tgt["atk_share_lo"]:
            style_score -= 10.0 * (st_tgt["atk_share_lo"] - attack_combo_share)
        else:
            style_score -= 4.0 * (attack_combo_share - st_tgt["atk_share_hi"])

        style_score -= 0.15 * max(0.0, max_arc_span_s - st_tgt["max_arc_span_s"])

        if attack_count >= 30:
            tap_in_atk = len(taps) / attack_count
            if tap_in_atk < st_tgt["tap_in_atk_lo"]:
                style_score -= 4.0 * (st_tgt["tap_in_atk_lo"] - tap_in_atk)
            elif tap_in_atk > st_tgt["tap_in_atk_hi"]:
                style_score -= 3.0 * (tap_in_atk - st_tgt["tap_in_atk_hi"])

        if target_rating is not None:
            exp_atk = expected_attack_nps_for_rating(target_rating)
            max_fast_r = expected_fast_ratio_for_rating(target_rating)
            if st_key in ("stream", "sky_ground"):
                exp_atk *= 1.10
                max_fast_r = min(0.55, max_fast_r + 0.06)
            elif st_key == "arc_heavy":
                exp_atk *= 0.80
            rel_err = abs(attack_nps - exp_atk) / max(exp_atk, 0.5)
            err_weight = 5.0 if attack_nps > exp_atk * 1.12 else 3.5
            style_score += max(-3.5, 1.5 - err_weight * max(0.0, rel_err - 0.12))
            if fast_attack_ratio > max_fast_r:
                style_score -= min(3.5, 6.0 * (fast_attack_ratio - max_fast_r))
            elif target_rating >= 11.0 and duration_s >= 25.0 and fast_attack_ratio < 0.60 * max_fast_r:
                style_score -= min(2.0, 5.0 * (0.60 * max_fast_r - fast_attack_ratio))
    soft_scores["style_balance_score"] = style_score

    # 13. Optional user pattern-tag matching & uploaded reference .aff style similarity
    if pattern_tags or reference_profile is not None:
        from .arcaea_style import (
            AffStyleProfile,
            compute_style_similarity,
            extract_aff_style_profile,
            parse_pattern_tags,
        )

        cand_prof = extract_aff_style_profile(chart)
        if reference_profile is not None and isinstance(reference_profile, AffStyleProfile):
            sim = compute_style_similarity(cand_prof, reference_profile)
            soft_scores["reference_style_score"] = 4.0 * sim
        tags = parse_pattern_tags(pattern_tags)
        if tags:
            pat_sc = 0.0
            for tg in tags:
                if tg == "cross_hand":
                    pat_sc += 1.5 * min(1.0, cand_prof.cross_hand_ratio / 0.26)
                elif tg == "jack_16th":
                    pat_sc += 1.5 * min(1.0, cand_prof.jack_16th_rate / 8.0)
                elif tg == "sky_ground":
                    pat_sc += 1.5 * min(1.0, cand_prof.sky_ground_alt_rate / 1.5)
                elif tg == "trill":
                    pat_sc += 1.4 * min(1.0, cand_prof.beat_16th_ratio / 0.38)
                elif tg == "chords":
                    pat_sc += 1.4 * min(1.0, cand_prof.chord_rate / 1.2)
                elif tg == "dual_arc":
                    pat_sc += 1.4 * min(1.0, cand_prof.dual_arc_ratio / 0.30)
                elif tg == "slam_arc":
                    pat_sc += 1.4 * min(1.0, cand_prof.slam_rate / 6.0)
                elif tg == "oob_arc":
                    pat_sc += 1.2 * min(1.0, cand_prof.oob_arc_ratio / 0.14)
                elif tg == "hold_tech":
                    pat_sc += 1.2 * min(1.0, cand_prof.hold_rate / 12.0)
            soft_scores["pattern_match_score"] = pat_sc

    is_playable = len(hard_violations) == 0
    total_soft = float(sum(soft_scores.values()))
    total_reward = total_soft if is_playable else (-10.0 * len(hard_violations) + 0.2 * total_soft)

    return ValidationResult(
        is_playable=is_playable,
        hard_violations=hard_violations,
        soft_scores={k: round(v, 4) for k, v in soft_scores.items()},
        total_reward=round(total_reward, 4),
        metrics=metrics,
    )


class ArcaeaRewardFn:
    """Callable reward wrapper for Best-of-N reranking and RL post-training (GRPO/PPO)."""

    def __init__(
        self,
        *,
        target_diff_class: int = 2,
        target_combo_range: Optional[tuple[int, int]] = (1000, 2000),
        hard_violation_penalty: float = -10.0,
        max_hold_ms: int = 6000,
        strict_two_finger: bool = True,
        style: str = "balanced",
        target_rating: Optional[float] = None,
        allow_fast_jacks: bool = False,
        preserve_cross_hand: bool = False,
        pattern_tags: Optional[Sequence[str]] = None,
        reference_profile: Optional[object] = None,
    ) -> None:
        self.target_diff_class = target_diff_class
        self.target_combo_range = target_combo_range
        self.hard_violation_penalty = hard_violation_penalty
        self.max_hold_ms = max_hold_ms
        self.strict_two_finger = strict_two_finger
        self.style = style
        self.target_rating = target_rating
        self.allow_fast_jacks = allow_fast_jacks
        self.preserve_cross_hand = preserve_cross_hand
        self.pattern_tags = list(pattern_tags) if pattern_tags else []
        self.reference_profile = reference_profile

    def evaluate(
        self,
        chart_or_text: Union[AffChart, str, Path],
        audio_path: Optional[Union[str, Path]] = None,
    ) -> ValidationResult:
        return validate_aff(
            chart_or_text,
            target_diff_class=self.target_diff_class,
            target_combo_range=self.target_combo_range,
            audio_path=audio_path,
            max_hold_ms=self.max_hold_ms,
            strict_two_finger=self.strict_two_finger,
            style=self.style,
            target_rating=self.target_rating,
            allow_fast_jacks=self.allow_fast_jacks,
            preserve_cross_hand=self.preserve_cross_hand,
            pattern_tags=self.pattern_tags,
            reference_profile=self.reference_profile,
        )

    def __call__(
        self,
        chart_or_text: Union[AffChart, str, Path],
        audio_path: Optional[Union[str, Path]] = None,
    ) -> float:
        res = self.evaluate(chart_or_text, audio_path=audio_path)
        if not res.is_playable:
            return self.hard_violation_penalty * len(res.hard_violations)
        return res.total_reward
