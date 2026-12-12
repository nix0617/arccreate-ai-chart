"""Arcaea chart pattern controls and reference .aff style-profile extraction."""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from ..dataset.aff_parser import (
    AffChart,
    ArcNote,
    HoldNote,
    TapNote,
    TimingEvent,
    compute_bpm_at,
    evaluate_arc_position,
    iter_playable_items,
    parse_aff_file,
)


# Canonical Arcaea chart configuration tags (matching community .aff charting terminology)
ARCAEA_PATTERN_TAGS: dict[str, dict[str, str]] = {
    "cross_hand": {
        "zh": "反手蛇 / 交叉手",
        "desc": "Encourage cross-hand arcs (blue crossing right, red crossing left) and hand-cross dual arcs.",
    },
    "jack_16th": {
        "zh": "16分疊鍵 / 縱連",
        "desc": "Allow and encourage controlled 2-3 hit 16th-note same-lane stacks/jacks.",
    },
    "sky_ground": {
        "zh": "天地交互",
        "desc": "Encourage rapid alternating ground Tap <-> sky ArcTap phrases.",
    },
    "trill": {
        "zh": "16分交互 / 爆發連打",
        "desc": "Encourage longer crisp 16th-note alternating tap streams and bursts.",
    },
    "chords": {
        "zh": "雙押 / 天地雙押 / 散押",
        "desc": "Encourage 2-finger simultaneous chords (ground+ground and diagonal ground+sky).",
    },
    "dual_arc": {
        "zh": "雙蛇 / 交互蛇",
        "desc": "Encourage simultaneous red+blue dual arcs with expressive curved motion.",
    },
    "slam_arc": {
        "zh": "直角蛇",
        "desc": "Encourage crisp connected right-angle / high-displacement slam arcs.",
    },
    "oob_arc": {
        "zh": "大跨幅 / 出界蛇",
        "desc": "Encourage wider arc horizontal sweeps including mild out-of-bounds (-0.25..1.25).",
    },
    "hold_tech": {
        "zh": "鎖手長條 / Hold複合",
        "desc": "Encourage sustained ground Holds paired with free-hand taps or sky ArcTaps.",
    },
}

_PATTERN_ALIASES: dict[str, str] = {
    # English & shorthand aliases
    "cross_hand": "cross_hand",
    "crosshand": "cross_hand",
    "cross": "cross_hand",
    "reverse": "cross_hand",
    "reverse_arc": "cross_hand",
    "jack_16th": "jack_16th",
    "jack": "jack_16th",
    "jacks": "jack_16th",
    "stack": "jack_16th",
    "stacks": "jack_16th",
    "sky_ground": "sky_ground",
    "skyground": "sky_ground",
    "sg": "sky_ground",
    "trill": "trill",
    "trills": "trill",
    "burst": "trill",
    "stream": "trill",
    "chords": "chords",
    "chord": "chords",
    "double": "chords",
    "doubles": "chords",
    "dual_arc": "dual_arc",
    "dual": "dual_arc",
    "dualarcs": "dual_arc",
    "slam_arc": "slam_arc",
    "slam": "slam_arc",
    "slams": "slam_arc",
    "right_angle": "slam_arc",
    "oob_arc": "oob_arc",
    "oob": "oob_arc",
    "wide_arc": "oob_arc",
    "hold_tech": "hold_tech",
    "hold": "hold_tech",
    "holds": "hold_tech",
    # Traditional & Simplified Chinese aliases
    "反手": "cross_hand",
    "反手蛇": "cross_hand",
    "反手arc": "cross_hand",
    "交叉": "cross_hand",
    "交叉蛇": "cross_hand",
    "交叉手": "cross_hand",
    "出張": "cross_hand",
    "出张": "cross_hand",
    "疊鍵": "jack_16th",
    "叠键": "jack_16th",
    "16分疊鍵": "jack_16th",
    "16分叠键": "jack_16th",
    "縱連": "jack_16th",
    "纵连": "jack_16th",
    "連點": "jack_16th",
    "天地": "sky_ground",
    "天地交互": "sky_ground",
    "交互": "trill",
    "16分交互": "trill",
    "連打": "trill",
    "连打": "trill",
    "爆發": "trill",
    "爆发": "trill",
    "雙押": "chords",
    "双押": "chords",
    "雙壓": "chords",
    "双压": "chords",
    "天地雙押": "chords",
    "天地双押": "chords",
    "散押": "chords",
    "雙蛇": "dual_arc",
    "双蛇": "dual_arc",
    "交互蛇": "dual_arc",
    "直角蛇": "slam_arc",
    "直角": "slam_arc",
    "出界蛇": "oob_arc",
    "大蛇": "oob_arc",
    "大跨幅": "oob_arc",
    "鎖手": "hold_tech",
    "锁手": "hold_tech",
    "長條": "hold_tech",
    "长条": "hold_tech",
}


def parse_pattern_tags(spec: Optional[str | Sequence[str]]) -> list[str]:
    """Parse comma/space/Chinese-comma separated pattern tags into deduplicated canonical tag names."""
    if not spec:
        return []
    raw_items: list[str] = []
    if isinstance(spec, str):
        cleaned = spec.replace("，", ",").replace("、", ",").replace(";", ",").replace("+", ",")
        for part in cleaned.split(","):
            tok = part.strip()
            if tok:
                raw_items.append(tok)
    else:
        for item in spec:
            tok = str(item).strip()
            if tok:
                raw_items.append(tok)

    out: list[str] = []
    for item in raw_items:
        key = item.lower().replace("-", "_").replace(" ", "")
        canon = _PATTERN_ALIASES.get(key) or _PATTERN_ALIASES.get(item.lower()) or _PATTERN_ALIASES.get(item)
        if canon and canon not in out:
            out.append(canon)
    return out


@dataclasses.dataclass
class AffStyleProfile:
    """14-feature musical & charting style fingerprint extracted from any Arcaea .aff chart."""

    source_name: str = ""
    bpm_base: float = 150.0
    duration_s: float = 0.0
    attack_nps: float = 5.0
    fast_attack_ratio: float = 0.20
    beat_16th_ratio: float = 0.22
    arc_time_coverage: float = 0.45
    dual_arc_ratio: float = 0.20
    curved_arc_ratio: float = 0.35
    cross_hand_ratio: float = 0.15
    tap_in_attack_ratio: float = 0.55
    sky_ground_alt_rate: float = 1.0  # alternations per second
    chord_rate: float = 0.8           # 2-finger chords per second
    jack_16th_rate: float = 0.5       # fast <=105ms same-lane jacks per minute
    slam_rate: float = 2.0            # connected 0ms slams per minute
    hold_rate: float = 6.0            # sustained holds per minute
    avg_arc_disp: float = 0.55
    oob_arc_ratio: float = 0.05

    def to_normalized_vector(self) -> np.ndarray:
        """Return a balanced normalized feature vector for similarity comparison."""
        return np.array(
            [
                min(1.5, self.attack_nps / 6.5),
                min(1.5, self.fast_attack_ratio / 0.45),
                min(1.5, self.beat_16th_ratio / 0.50),
                min(1.2, self.arc_time_coverage / 0.70),
                min(1.4, self.dual_arc_ratio / 0.45),
                min(1.2, self.curved_arc_ratio / 0.75),
                min(1.4, self.cross_hand_ratio / 0.35),
                self.tap_in_attack_ratio,
                min(1.5, self.sky_ground_alt_rate / 2.2),
                min(1.5, self.chord_rate / 1.8),
                min(1.5, self.jack_16th_rate / 12.0),
                min(1.5, self.slam_rate / 12.0),
                min(1.5, self.hold_rate / 18.0),
                min(1.4, self.avg_arc_disp / 0.85),
                min(1.4, self.oob_arc_ratio / 0.22),
            ],
            dtype=np.float32,
        )

    def to_summary_dict(self) -> dict[str, float | str]:
        return {
            "source_name": self.source_name,
            "bpm_base": round(self.bpm_base, 1),
            "attack_nps": round(self.attack_nps, 2),
            "beat_16th_ratio": round(self.beat_16th_ratio, 3),
            "arc_time_coverage": round(self.arc_time_coverage, 3),
            "dual_arc_ratio": round(self.dual_arc_ratio, 3),
            "curved_arc_ratio": round(self.curved_arc_ratio, 3),
            "cross_hand_ratio": round(self.cross_hand_ratio, 3),
            "tap_in_attack_ratio": round(self.tap_in_attack_ratio, 3),
            "sky_ground_alt_rate": round(self.sky_ground_alt_rate, 2),
            "chord_rate": round(self.chord_rate, 2),
            "jack_16th_rate": round(self.jack_16th_rate, 1),
            "slam_rate": round(self.slam_rate, 1),
            "hold_rate": round(self.hold_rate, 1),
            "avg_arc_disp": round(self.avg_arc_disp, 3),
            "oob_arc_ratio": round(self.oob_arc_ratio, 3),
        }


def extract_aff_style_profile(chart_or_path: AffChart | str | Path) -> AffStyleProfile:
    """Extract a normalized Arcaea charting-style fingerprint from an AffChart or .aff file."""
    if isinstance(chart_or_path, AffChart):
        chart = chart_or_path
        src_name = ""
    else:
        p = Path(chart_or_path)
        chart = parse_aff_file(p)
        src_name = p.name

    timings = chart.root_timings() or [TimingEvent(0, 150.0, 4.0)]
    bpm_base = abs(timings[0].bpm) if abs(timings[0].bpm) > 1e-3 else 150.0

    taps: list[TapNote] = []
    holds: list[HoldNote] = []
    solid_arcs: list[ArcNote] = []
    slams: list[ArcNote] = []
    arctaps: list[tuple[int, float, float]] = []

    for item, _, _ in iter_playable_items(chart, include_noinput=False):
        if isinstance(item, TapNote):
            taps.append(item)
        elif isinstance(item, HoldNote) and item.end_time > item.start_time:
            holds.append(item)
        elif isinstance(item, ArcNote):
            if item.is_solid:
                if item.end_time > item.start_time:
                    solid_arcs.append(item)
                elif math.hypot(item.x_end - item.x_start, item.y_end - item.y_start) >= 0.15:
                    slams.append(item)
            for at in item.arctaps:
                ax, ay = evaluate_arc_position(item, float(at.time))
                arctaps.append((at.time, float(ax), float(ay)))

    all_times: list[int] = (
        [tp.time for tp in taps]
        + [h.start_time for h in holds]
        + [h.end_time for h in holds]
        + [a.start_time for a in solid_arcs]
        + [a.end_time for a in solid_arcs]
        + [t_at for t_at, _, _ in arctaps]
    )
    if not all_times:
        return AffStyleProfile(source_name=src_name, bpm_base=bpm_base)

    first_t = min(all_times)
    last_t = max(all_times)
    duration_s = max(1.0, (last_t - first_t) / 1000.0)
    duration_min = max(0.1, duration_s / 60.0)

    n_taps = len(taps)
    n_at = len(arctaps)
    attack_count = n_taps + n_at
    attack_nps = attack_count / duration_s
    tap_in_attack = n_taps / max(1, attack_count)

    # Distinct attack timestamps for fast ratio, beat-relative 16th ratio, and chord rate
    inst_ts = sorted([tp.time for tp in taps] + [t_at for t_at, _, _ in arctaps])
    distinct_ts: list[int] = []
    chord_count = 0
    ci = 0
    while ci < len(inst_ts):
        t0 = inst_ts[ci]
        cj = ci + 1
        while cj < len(inst_ts) and (inst_ts[cj] - t0) <= 15:
            cj += 1
        distinct_ts.append(t0)
        if (cj - ci) >= 2:
            chord_count += 1
        ci = cj

    n_iv = max(1, len(distinct_ts) - 1)
    fast_80 = sum(1 for k in range(1, len(distinct_ts)) if (distinct_ts[k] - distinct_ts[k - 1]) <= 80)
    fast_attack_ratio = fast_80 / float(n_iv) if len(distinct_ts) >= 2 else 0.0

    beat_16th = 0
    for k in range(1, len(distinct_ts)):
        dt = distinct_ts[k] - distinct_ts[k - 1]
        bpm_k = abs(compute_bpm_at(timings, distinct_ts[k]))
        if bpm_k < 30.0:
            bpm_k = bpm_base
        if 15 < dt <= (60000.0 / bpm_k) * 0.34:
            beat_16th += 1
    beat_16th_ratio = beat_16th / float(n_iv) if len(distinct_ts) >= 2 else 0.0
    chord_rate = chord_count / duration_s

    # Sky-ground alternation rate
    sg_pool = sorted([(tp.time, "G") for tp in taps] + [(t_at, "S") for t_at, _, ay in arctaps if ay >= 0.45])
    sg_alts = sum(
        1
        for k in range(1, len(sg_pool))
        if sg_pool[k][1] != sg_pool[k - 1][1] and 25 <= (sg_pool[k][0] - sg_pool[k - 1][0]) <= 210
    )
    sky_ground_alt_rate = sg_alts / duration_s

    # 16th-note same-lane jack rate (non-chord consecutive taps on same lane within <= 105ms or 0.36 beat)
    taps_sorted = sorted(taps, key=lambda tp: (tp.time, tp.lane))
    jack_cnt = 0
    for k in range(1, len(taps_sorted)):
        dt = taps_sorted[k].time - taps_sorted[k - 1].time
        if dt <= 15:
            continue
        bpm_k = abs(compute_bpm_at(timings, taps_sorted[k].time))
        if bpm_k < 30.0:
            bpm_k = bpm_base
        jack_lim = max(95.0, min(125.0, (60000.0 / bpm_k) * 0.36))
        if taps_sorted[k].lane == taps_sorted[k - 1].lane and 15 < dt <= jack_lim:
            jack_cnt += 1
    jack_16th_rate = jack_cnt / duration_min

    # Arc coverage, dual arcs, curvature, cross-hand ratio, displacement, OOB, connected slams
    def _merge_intervals(ivs: list[tuple[int, int]]) -> list[tuple[int, int]]:
        if not ivs:
            return []
        ivs = sorted(ivs)
        merged = [ivs[0]]
        for s, e in ivs[1:]:
            if s <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], e))
            else:
                merged.append((s, e))
        return merged

    any_arc_iv = _merge_intervals([(a.start_time, a.end_time) for a in solid_arcs])
    arc_ms = sum(e - s for s, e in any_arc_iv)
    arc_time_coverage = min(1.0, arc_ms / (duration_s * 1000.0))

    blue_iv = _merge_intervals([(a.start_time, a.end_time) for a in solid_arcs if a.color == 0])
    red_iv = _merge_intervals([(a.start_time, a.end_time) for a in solid_arcs if a.color == 1])
    dual_ms = 0
    bi = ri = 0
    while bi < len(blue_iv) and ri < len(red_iv):
        s = max(blue_iv[bi][0], red_iv[ri][0])
        e = min(blue_iv[bi][1], red_iv[ri][1])
        if e > s:
            dual_ms += e - s
        if blue_iv[bi][1] < red_iv[ri][1]:
            bi += 1
        else:
            ri += 1
    dual_arc_ratio = (dual_ms / float(max(1, arc_ms))) if arc_ms > 0 else 0.0

    curved_arc_ratio = (
        sum(1 for a in solid_arcs if a.easing != "s") / float(len(solid_arcs))
        if solid_arcs
        else 0.0
    )
    cross_cnt = sum(
        1
        for a in solid_arcs
        if (a.color == 0 and max(a.x_start, a.x_end) >= 0.70)
        or (a.color == 1 and min(a.x_start, a.x_end) <= 0.30)
    )
    cross_hand_ratio = cross_cnt / float(len(solid_arcs)) if solid_arcs else 0.0

    avg_arc_disp = (
        sum(math.hypot(a.x_end - a.x_start, a.y_end - a.y_start) for a in solid_arcs) / float(len(solid_arcs))
        if solid_arcs
        else 0.0
    )
    oob_cnt = sum(
        1
        for a in solid_arcs
        if a.x_start < -0.02 or a.x_start > 1.02 or a.x_end < -0.02 or a.x_end > 1.02
    )
    oob_arc_ratio = oob_cnt / float(len(solid_arcs)) if solid_arcs else 0.0

    conn_slams = sum(
        1
        for s in slams
        if any(
            (abs(s.start_time - a.end_time) <= 25 and math.hypot(s.x_start - a.x_end, s.y_start - a.y_end) <= 0.18)
            or (abs(s.start_time - a.start_time) <= 25 and math.hypot(s.x_end - a.x_start, s.y_end - a.y_start) <= 0.18)
            for a in solid_arcs
        )
    )
    slam_rate = conn_slams / duration_min
    hold_rate = len(holds) / duration_min

    return AffStyleProfile(
        source_name=src_name,
        bpm_base=bpm_base,
        duration_s=duration_s,
        attack_nps=attack_nps,
        fast_attack_ratio=fast_attack_ratio,
        beat_16th_ratio=beat_16th_ratio,
        arc_time_coverage=arc_time_coverage,
        dual_arc_ratio=dual_arc_ratio,
        curved_arc_ratio=curved_arc_ratio,
        cross_hand_ratio=cross_hand_ratio,
        tap_in_attack_ratio=tap_in_attack,
        sky_ground_alt_rate=sky_ground_alt_rate,
        chord_rate=chord_rate,
        jack_16th_rate=jack_16th_rate,
        slam_rate=slam_rate,
        hold_rate=hold_rate,
        avg_arc_disp=avg_arc_disp,
        oob_arc_ratio=oob_arc_ratio,
    )


def compute_style_similarity(cand: AffStyleProfile, ref: AffStyleProfile) -> float:
    """Compute bounded [0, 1] similarity between two AffStyleProfiles (combining cosine & L1 closeness)."""
    vc = cand.to_normalized_vector()
    vr = ref.to_normalized_vector()
    # Feature weights emphasizing structural chart identity
    w = np.array(
        [1.1, 0.9, 1.0, 1.4, 1.2, 0.9, 1.3, 1.1, 1.2, 1.1, 1.2, 0.9, 0.8, 0.9, 0.8],
        dtype=np.float32,
    )
    diff = float(np.sum(w * np.abs(vc - vr)) / np.sum(w))
    l1_sim = math.exp(-2.2 * diff)
    nc = float(np.linalg.norm(w * vc))
    nr = float(np.linalg.norm(w * vr))
    cos_sim = float(np.dot(w * vc, w * vr) / (nc * nr)) if (nc > 1e-6 and nr > 1e-6) else 0.0
    return float(max(0.0, min(1.0, 0.65 * l1_sim + 0.35 * max(0.0, cos_sim))))


@dataclasses.dataclass
class PatternControls:
    """Resolved decoding biases, window/rerank weights, and postprocessor switches for patterns & reference cloning."""

    pattern_tags: list[str] = dataclasses.field(default_factory=list)
    reference_profile: Optional[AffStyleProfile] = None
    tap_bias: float = 0.25
    arc_bias: float = -0.15
    arctap_bias: float = 0.0
    dual_arc_bias: float = 0.15
    curve_arc_bias: float = 0.25
    max_arc_streak_ms: int = 8000
    # Fine-grained pattern logit controls (all 0.0 by default = neutral)
    cross_hand_bias: float = 0.0
    jack_16th_bias: float = 0.0
    sky_ground_alt_bias: float = 0.0
    chord_bias: float = 0.0
    hold_bias: float = 0.0
    slam_bias: float = 0.0
    oob_arc_bias: float = 0.0
    trill_bias: float = 0.0
    # Ergonomic switches driven by selected patterns or reference chart
    forbid_fast_jack_ms: int = 95
    allow_fast_jacks: bool = False
    preserve_cross_hand: bool = False
    burst_cap_bonus: int = 0


def resolve_pattern_controls(
    base_biases: dict[str, float | int],
    *,
    pattern_tags: Optional[str | Sequence[str]] = None,
    pattern_strength: float = 1.0,
    reference_profile: Optional[AffStyleProfile] = None,
) -> PatternControls:
    """Merge style preset biases with explicit Arcaea pattern tags and/or an uploaded reference .aff profile."""
    tags = parse_pattern_tags(pattern_tags)
    strength = float(max(0.2, min(2.0, pattern_strength)))

    ctrl = PatternControls(
        pattern_tags=tags,
        reference_profile=reference_profile,
        tap_bias=float(base_biases.get("tap_bias", 0.25)),
        arc_bias=float(base_biases.get("arc_bias", -0.15)),
        arctap_bias=float(base_biases.get("arctap_bias", 0.0)),
        dual_arc_bias=float(base_biases.get("dual_arc_bias", 0.15)),
        curve_arc_bias=float(base_biases.get("curve_arc_bias", 0.25)),
        max_arc_streak_ms=int(base_biases.get("max_arc_streak_ms", 8000)),
    )

    # 1. Translate reference .aff profile into calibrated logit nudges & switches
    if reference_profile is not None:
        rp = reference_profile
        # Balance arcs vs discrete attacks relative to balanced target median (arc_cov ~0.46, tap_in_atk ~0.55)
        ctrl.arc_bias += float(np.clip((rp.arc_time_coverage - 0.46) * 1.4, -0.45, 0.45)) * strength
        ctrl.tap_bias += float(np.clip((rp.tap_in_attack_ratio - 0.55) * 0.9 + (0.46 - rp.arc_time_coverage) * 0.7, -0.35, 0.45)) * strength
        ctrl.arctap_bias += float(np.clip((0.55 - rp.tap_in_attack_ratio) * 0.9, -0.25, 0.45)) * strength
        ctrl.dual_arc_bias += float(np.clip((rp.dual_arc_ratio - 0.18) * 1.1, -0.15, 0.45)) * strength
        ctrl.curve_arc_bias += float(np.clip((rp.curved_arc_ratio - 0.30) * 0.7, -0.15, 0.35)) * strength

        if rp.cross_hand_ratio >= 0.22:
            ctrl.cross_hand_bias += float(min(0.85, (rp.cross_hand_ratio - 0.16) * 2.4)) * strength
            ctrl.preserve_cross_hand = True
        if rp.jack_16th_rate >= 4.0:
            ctrl.jack_16th_bias += float(min(0.95, 0.35 + (rp.jack_16th_rate - 4.0) * 0.05)) * strength
            ctrl.allow_fast_jacks = True
            ctrl.forbid_fast_jack_ms = 0
        if rp.sky_ground_alt_rate >= 1.1:
            ctrl.sky_ground_alt_bias += float(min(0.65, (rp.sky_ground_alt_rate - 0.9) * 0.45)) * strength
        if rp.chord_rate >= 0.9:
            ctrl.chord_bias += float(min(0.75, (rp.chord_rate - 0.7) * 0.50)) * strength
        if rp.slam_rate >= 4.0:
            ctrl.slam_bias += float(min(0.75, 0.30 + (rp.slam_rate - 4.0) * 0.04)) * strength
        if rp.oob_arc_ratio >= 0.08:
            ctrl.oob_arc_bias += float(min(0.65, (rp.oob_arc_ratio - 0.05) * 3.0)) * strength
        if rp.hold_rate >= 10.0:
            ctrl.hold_bias += float(min(0.55, 0.20 + (rp.hold_rate - 10.0) * 0.025)) * strength
        if rp.beat_16th_ratio >= 0.35:
            ctrl.trill_bias += float(min(0.50, (rp.beat_16th_ratio - 0.30) * 1.6)) * strength
            ctrl.burst_cap_bonus = max(ctrl.burst_cap_bonus, 4)

    # 2. Apply explicit user-selected pattern tags (additive & intuitive)
    for tag in tags:
        if tag == "cross_hand":
            ctrl.cross_hand_bias += 0.70 * strength
            ctrl.dual_arc_bias += 0.15 * strength
            ctrl.preserve_cross_hand = True
        elif tag == "jack_16th":
            ctrl.jack_16th_bias += 0.85 * strength
            ctrl.tap_bias += 0.20 * strength
            ctrl.allow_fast_jacks = True
            ctrl.forbid_fast_jack_ms = 0
            ctrl.burst_cap_bonus = max(ctrl.burst_cap_bonus, 2)
        elif tag == "sky_ground":
            ctrl.sky_ground_alt_bias += 0.55 * strength
            ctrl.arctap_bias += 0.25 * strength
            ctrl.tap_bias += 0.15 * strength
            ctrl.arc_bias -= 0.15 * strength
        elif tag == "trill":
            ctrl.trill_bias += 0.45 * strength
            ctrl.tap_bias += 0.30 * strength
            ctrl.arc_bias -= 0.20 * strength
            ctrl.burst_cap_bonus = max(ctrl.burst_cap_bonus, 6)
        elif tag == "chords":
            ctrl.chord_bias += 0.65 * strength
            ctrl.tap_bias += 0.15 * strength
            ctrl.arctap_bias += 0.10 * strength
        elif tag == "dual_arc":
            ctrl.dual_arc_bias += 0.45 * strength
            ctrl.curve_arc_bias += 0.20 * strength
            ctrl.arc_bias += 0.15 * strength
            ctrl.max_arc_streak_ms = max(ctrl.max_arc_streak_ms, 12000)
        elif tag == "slam_arc":
            ctrl.slam_bias += 0.65 * strength
            ctrl.arc_bias += 0.10 * strength
        elif tag == "oob_arc":
            ctrl.oob_arc_bias += 0.55 * strength
            ctrl.curve_arc_bias += 0.15 * strength
        elif tag == "hold_tech":
            ctrl.hold_bias += 0.50 * strength

    # Safety clamp biases so sampling never degenerates
    ctrl.tap_bias = float(np.clip(ctrl.tap_bias, -0.6, 1.0))
    ctrl.arc_bias = float(np.clip(ctrl.arc_bias, -0.8, 0.8))
    ctrl.arctap_bias = float(np.clip(ctrl.arctap_bias, -0.5, 0.9))
    ctrl.dual_arc_bias = float(np.clip(ctrl.dual_arc_bias, -0.2, 0.95))
    ctrl.curve_arc_bias = float(np.clip(ctrl.curve_arc_bias, -0.2, 0.8))
    ctrl.cross_hand_bias = float(np.clip(ctrl.cross_hand_bias, 0.0, 1.2))
    ctrl.jack_16th_bias = float(np.clip(ctrl.jack_16th_bias, 0.0, 1.3))
    ctrl.sky_ground_alt_bias = float(np.clip(ctrl.sky_ground_alt_bias, 0.0, 0.9))
    ctrl.chord_bias = float(np.clip(ctrl.chord_bias, 0.0, 1.0))
    ctrl.hold_bias = float(np.clip(ctrl.hold_bias, 0.0, 0.85))
    ctrl.slam_bias = float(np.clip(ctrl.slam_bias, 0.0, 1.0))
    ctrl.oob_arc_bias = float(np.clip(ctrl.oob_arc_bias, 0.0, 0.9))
    ctrl.trill_bias = float(np.clip(ctrl.trill_bias, 0.0, 0.8))
    return ctrl
