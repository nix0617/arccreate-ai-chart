"""Natural-language chart director (Qwen / OpenAI-compatible API / deterministic rule parser) + timeline compiler."""

from __future__ import annotations

import dataclasses
import gc
import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from ..dataset.aff_parser import (
    AffChart,
    ArcNote,
    HoldNote,
    TapNote,
    iter_playable_items,
)
from .arcaea_generator import ARCAEA_STYLE_PRESETS, resolve_style_biases
from .arcaea_style import (
    ARCAEA_PATTERN_TAGS,
    AffStyleProfile,
    parse_pattern_tags,
    resolve_pattern_controls,
)
from .audio_structure import SongSection, format_sections_for_prompt

DEFAULT_QWEN_MODEL = "Qwen/Qwen2.5-3B-Instruct"
VALID_STYLES = tuple(list(ARCAEA_STYLE_PRESETS.keys()) + ["custom"])

_SECTION_KEYWORDS: dict[str, tuple[str, ...]] = {
    "intro": ("前奏", "開頭", "开头", "序奏", "intro", "opening"),
    "verse": ("主歌", "平段", "a段", "verse"),
    "buildup": ("過渡", "过渡", "副歌前", "前副歌", "升溫", "升温", "pre-chorus", "prechorus", "buildup", "build-up", "build up"),
    "chorus": ("副歌", "高潮", "主副歌", "chorus", "drop", "climax", "hook"),
    "bridge": ("間奏", "间奏", "橋段", "桥段", "中段", "休息段", "bridge", "break", "interlude"),
    "outro": ("尾奏", "結尾", "结尾", "收尾", "尾聲", "尾声", "outro", "ending"),
}

_LOW_DENSITY_WORDS = ("輕鬆", "轻松", "簡單", "简单", "稀疏", "舒緩", "舒缓", "柔和", "收斂", "收敛", "平靜", "平静", "慢一點", "慢一点", "chill", "calm", "easy", "relax", "sparse", "gentle", "light")
_HIGH_DENSITY_WORDS = ("大量", "超多", "滿滿", "满满", "瘋狂", "疯狂", "爆發", "爆发", "密集", "高難", "高难", "狂暴", "炸裂", "很炸", "最難", "最难", "衝刺", "冲刺", "連發", "连发", "intense", "dense", "hard", "heavy", "burst", "explosive", "crazy", "lots of", "tons of", "massive")

_RE_THINK_BLOCK = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_RE_CODE_FENCE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", flags=re.DOTALL | re.IGNORECASE)

# Semantic cue keywords per pattern tag used to verify LLM-emitted tags against the user's prompt
_PATTERN_PROMPT_CUES: dict[str, tuple[str, ...]] = {
    "cross_hand": ("cross_hand", "crosshand", "cross-hand", "cross hand", "reverse arc", "反手", "交叉", "交錯", "交错", "出張", "出张", "錯手", "错手"),
    "jack_16th": ("jack_16th", "jack", "stack", "疊鍵", "叠键", "縱連", "纵连", "連點", "连点", "單點", "单点"),
    "sky_ground": ("sky_ground", "sky-ground", "sky ground", "天地", "天鍵", "天键", "空鍵", "空键", "arctap"),
    "trill": ("trill", "stream", "burst", "tap heavy", "tap-heavy", "連打", "连打", "交互", "爆發", "爆发", "手速", "鍵盤", "键盘", "地鍵", "地键", "打擊", "打击"),
    "chords": ("chords", "chord", "double", "雙押", "双押", "雙壓", "双压", "散押", "多押", "齊押", "齐押"),
    "dual_arc": ("dual_arc", "dual arc", "dual-arc", "雙蛇", "双蛇", "交互蛇", "雙手蛇", "双手蛇", "對稱蛇", "对称蛇"),
    "slam_arc": ("slam_arc", "slam", "right_angle", "right angle", "直角", "折蛇", "瞬間折", "瞬折"),
    "oob_arc": ("oob_arc", "oob", "wide_arc", "wide arc", "out of bounds", "出界", "大蛇", "大跨幅", "橫掃", "横扫"),
    "hold_tech": ("hold_tech", "hold", "鎖手", "锁手", "長條", "长条", "長押", "长押", "面條", "面条"),
}

# Single timestamp parser regexes (for CLI / Colab inpaint bounds & hints)
_RE_SINGLE_MMSS = re.compile(r"^\s*(?P<m>\d{1,2})\s*[:：]\s*(?P<s>\d{1,2}(?:\.\d+)?)\s*$")
_RE_SINGLE_ZH_MIN_SEC = re.compile(r"^\s*(?P<m>\d{1,2})\s*分\s*(?:(?P<s>\d{1,2}(?:\.\d+)?)\s*秒?)?\s*$")
_RE_SINGLE_SEC = re.compile(r"^\s*(?P<s>\d{1,4}(?:\.\d+)?)\s*(?:s|sec|secs|seconds|秒)?\s*$", flags=re.IGNORECASE)


def parse_time_to_seconds(value: str | float | int) -> float:
    """Parse flexible time strings ('93', '93.5s', '1:33', '1分33秒', '1分') into seconds."""
    if isinstance(value, (int, float)):
        v = float(value)
        if v < 0.0:
            raise ValueError(f"Time must be >= 0, got {value!r}")
        return v
    text = str(value).strip()
    if not text:
        raise ValueError("Empty time value")
    m = _RE_SINGLE_MMSS.match(text)
    if m:
        return int(m.group("m")) * 60.0 + float(m.group("s"))
    m = _RE_SINGLE_ZH_MIN_SEC.match(text)
    if m:
        return int(m.group("m")) * 60.0 + float(m.group("s") or 0.0)
    m = _RE_SINGLE_SEC.match(text)
    if m:
        return float(m.group("s"))
    raise ValueError(f"Unsupported time format: {value!r} (use seconds like '93', '1:33', or '1分33秒')")

# Explicit time range regexes
_RE_MMSS_RANGE = re.compile(
    r"(?P<m1>\d{1,2})\s*[:：]\s*(?P<s1>\d{1,2}(?:\.\d+)?)\s*(?:[-~～到至]|to)\s*(?P<m2>\d{1,2})\s*[:：]\s*(?P<s2>\d{1,2}(?:\.\d+)?)",
    flags=re.IGNORECASE,
)
_RE_ZH_MIN_SEC_RANGE = re.compile(
    r"(?P<m1>\d{1,2})\s*分\s*(?P<s1>\d{1,2}(?:\.\d+)?)?\s*秒?\s*(?:[-~～到至]|to)\s*(?P<m2>\d{1,2})\s*分\s*(?P<s2>\d{1,2}(?:\.\d+)?)?\s*秒?",
    flags=re.IGNORECASE,
)
_RE_SEC_RANGE = re.compile(
    r"(?:第|從|从|at|from)?\s*(?P<s1>\d{1,3}(?:\.\d+)?)\s*(?:s|sec|secs|seconds|秒)?\s*(?:[-~～到至]|to)\s*(?P<s2>\d{1,3}(?:\.\d+)?)\s*(?:s|sec|secs|seconds|秒)\b",
    flags=re.IGNORECASE,
)
_RE_SEC_RANGE_ZH = re.compile(
    r"(?:第|從|从)?\s*(?P<s1>\d{1,3}(?:\.\d+)?)\s*(?:秒)?\s*(?:[-~～到至])\s*(?P<s2>\d{1,3}(?:\.\d+)?)\s*秒",
    flags=re.IGNORECASE,
)


@dataclasses.dataclass
class ChartSegmentSpec:
    """High-level planned segment directive (in seconds) before timeline normalization."""

    start_s: float
    end_s: float
    label: str = "segment"
    style: Optional[str] = None
    patterns: list[str] = dataclasses.field(default_factory=list)
    pattern_strength: float = 1.0
    density_scale: float = 1.0
    priority: int = 1  # 1 = section-level, 2 = explicit user timestamp override

    def to_dict(self) -> dict:
        return {
            "start_s": round(float(self.start_s), 2),
            "end_s": round(float(self.end_s), 2),
            "label": str(self.label),
            "style": self.style,
            "patterns": list(self.patterns),
            "pattern_strength": round(float(self.pattern_strength), 2),
            "density_scale": round(float(self.density_scale), 2),
            "priority": int(self.priority),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ChartSegmentSpec":
        raw_style = data.get("style")
        style_s = str(raw_style).strip().lower() if raw_style else None
        if style_s not in VALID_STYLES:
            style_s = None
        raw_pats = data.get("patterns") or []
        if isinstance(raw_pats, str):
            pats = parse_pattern_tags(raw_pats)
        else:
            pats = parse_pattern_tags([str(p) for p in raw_pats])
        try:
            ps = float(data.get("pattern_strength", 1.0))
        except (TypeError, ValueError):
            ps = 1.0
        try:
            ds = float(data.get("density_scale", 1.0))
        except (TypeError, ValueError):
            ds = 1.0
        try:
            prio = int(data.get("priority", 1))
        except (TypeError, ValueError):
            prio = 1
        return cls(
            start_s=max(0.0, float(data.get("start_s", 0.0))),
            end_s=max(0.0, float(data.get("end_s", 0.0))),
            label=str(data.get("label") or "segment"),
            style=style_s,
            patterns=pats,
            pattern_strength=float(np.clip(ps, 0.2, 2.0)),
            density_scale=float(np.clip(ds, 0.55, 1.50)),
            priority=max(1, min(5, prio)),
        )


@dataclasses.dataclass
class ChartPlan:
    """Complete structured chart generation plan produced by Qwen, API, rule parser, or user JSON."""

    target_combo: Optional[int] = None
    rating: Optional[float] = None
    diff_class: Optional[int] = None
    bpm: Optional[float] = None
    global_style: str = "balanced"
    global_patterns: list[str] = dataclasses.field(default_factory=list)
    pattern_strength: float = 1.0
    segments: list[ChartSegmentSpec] = dataclasses.field(default_factory=list)
    sections: list[SongSection] = dataclasses.field(default_factory=list)
    reasoning: str = ""
    backend_used: str = "rule"
    model_used: str = ""

    def to_dict(self) -> dict:
        return {
            "target_combo": self.target_combo,
            "rating": self.rating,
            "diff_class": self.diff_class,
            "bpm": self.bpm,
            "global_style": self.global_style,
            "global_patterns": list(self.global_patterns),
            "pattern_strength": round(float(self.pattern_strength), 2),
            "reasoning": self.reasoning,
            "backend_used": self.backend_used,
            "model_used": self.model_used,
            "sections": [s.to_dict() for s in self.sections],
            "segments": [seg.to_dict() for seg in self.segments],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ChartPlan":
        tc_raw = data.get("target_combo")
        target_combo: Optional[int] = None
        if tc_raw is not None and str(tc_raw).strip() != "":
            try:
                tc_v = int(round(float(tc_raw)))
                if 50 <= tc_v <= 6000:
                    target_combo = tc_v
            except (TypeError, ValueError):
                pass

        rt_raw = data.get("rating")
        rating: Optional[float] = None
        if rt_raw is not None and str(rt_raw).strip() != "":
            try:
                rt_v = float(rt_raw)
                if 1.0 <= rt_v <= 13.0:
                    rating = round(rt_v, 2)
            except (TypeError, ValueError):
                pass

        dc_raw = data.get("diff_class")
        diff_class: Optional[int] = None
        if dc_raw is not None and str(dc_raw).strip() != "":
            try:
                dc_v = int(dc_raw)
                if 0 <= dc_v <= 4:
                    diff_class = dc_v
            except (TypeError, ValueError):
                pass

        bpm_raw = data.get("bpm")
        bpm: Optional[float] = None
        if bpm_raw is not None and str(bpm_raw).strip() != "":
            try:
                bv = float(bpm_raw)
                if 40.0 <= bv <= 400.0:
                    bpm = round(bv, 2)
            except (TypeError, ValueError):
                pass

        gs = str(data.get("global_style") or data.get("default_style") or "balanced").strip().lower()
        if gs not in VALID_STYLES:
            gs = "balanced"

        gp_raw = data.get("global_patterns") or []
        gp = parse_pattern_tags(gp_raw if isinstance(gp_raw, str) else [str(x) for x in gp_raw])

        try:
            ps = float(np.clip(float(data.get("pattern_strength", 1.0)), 0.2, 2.0))
        except (TypeError, ValueError):
            ps = 1.0

        segs = []
        for raw_seg in data.get("segments") or []:
            if isinstance(raw_seg, dict):
                s_obj = ChartSegmentSpec.from_dict(raw_seg)
                if s_obj.end_s > s_obj.start_s + 0.25:
                    segs.append(s_obj)

        secs = []
        for raw_sec in data.get("sections") or []:
            if isinstance(raw_sec, dict):
                secs.append(SongSection.from_dict(raw_sec))

        return cls(
            target_combo=target_combo,
            rating=rating,
            diff_class=diff_class,
            bpm=bpm,
            global_style=gs,
            global_patterns=gp,
            pattern_strength=ps,
            segments=segs,
            sections=secs,
            reasoning=str(data.get("reasoning") or ""),
            backend_used=str(data.get("backend_used") or "json"),
            model_used=str(data.get("model_used") or ""),
        )


@dataclasses.dataclass(frozen=True)
class ResolvedTimelineSegment:
    """Non-overlapping, millisecond-resolved segment ready for token-precision generator execution."""

    start_ms: int
    end_ms: int
    label: str
    style: str
    pattern_tags: tuple[str, ...]
    density_scale: float
    tap_bias: float
    arc_bias: float
    arctap_bias: float
    dual_arc_bias: float
    curve_arc_bias: float
    max_arc_streak_ms: Optional[int]
    cross_hand_bias: float
    jack_16th_bias: float
    sky_ground_alt_bias: float
    chord_bias: float
    hold_bias: float
    slam_bias: float
    oob_arc_bias: float
    trill_bias: float
    forbid_fast_jack_ms: int
    allow_fast_jacks: bool
    preserve_cross_hand: bool
    burst_cap_bonus: int

    def to_summary_dict(self) -> dict:
        return {
            "start_s": round(self.start_ms / 1000.0, 2),
            "end_s": round(self.end_ms / 1000.0, 2),
            "label": self.label,
            "style": self.style,
            "patterns": list(self.pattern_tags),
            "density_scale": round(self.density_scale, 2),
            "allow_fast_jacks": self.allow_fast_jacks,
            "preserve_cross_hand": self.preserve_cross_hand,
        }


def compile_timeline_segments(
    plan: ChartPlan,
    *,
    base_style: str,
    base_biases: dict[str, float | int],
    base_patterns: Sequence[str] = (),
    base_pattern_strength: float = 1.0,
    reference_profile: Optional[AffStyleProfile] = None,
    song_duration_ms: float = 180000.0,
) -> tuple[ResolvedTimelineSegment, ...]:
    """Normalize overlapping ChartPlan segments into non-overlapping ResolvedTimelineSegments.

    Conflict resolution: higher priority wins (explicit timestamps priority=2 override section-level
    priority=1); ties favor shorter (more specific) spans, then later declarations.
    """
    max_ms = max(1000, int(round(song_duration_ms)))
    valid_specs: list[tuple[int, int, int, ChartSegmentSpec]] = []
    for idx, spec in enumerate(plan.segments):
        s_ms = max(0, min(max_ms, int(round(spec.start_s * 1000.0))))
        e_ms = max(0, min(max_ms, int(round(spec.end_s * 1000.0))))
        if e_ms - s_ms < 250:
            continue
        valid_specs.append((s_ms, e_ms, idx, spec))

    if not valid_specs:
        return ()

    points = sorted({p for s, e, _, _ in valid_specs for p in (s, e)})
    resolved: list[ResolvedTimelineSegment] = []

    for i in range(len(points) - 1):
        a, b = points[i], points[i + 1]
        if b - a < 100:
            continue
        mid = 0.5 * (a + b)
        covering = [
            (s_ms, e_ms, idx, spec)
            for s_ms, e_ms, idx, spec in valid_specs
            if s_ms <= mid < e_ms
        ]
        if not covering:
            continue
        # Higher priority -> shorter duration (more specific) -> later declaration
        _, _, _, win_spec = max(
            covering,
            key=lambda x: (int(x[3].priority), -(x[1] - x[0]), x[2]),
        )

        eff_style = win_spec.style if win_spec.style in VALID_STYLES else base_style
        seg_base_biases = (
            dict(base_biases)
            if eff_style == base_style
            else resolve_style_biases(eff_style)
        )
        merged_tags = list(dict.fromkeys(list(base_patterns) + list(win_spec.patterns)))
        eff_strength = float(np.clip(win_spec.pattern_strength * (base_pattern_strength if base_pattern_strength != 1.0 else 1.0), 0.2, 2.0))
        pc = resolve_pattern_controls(
            seg_base_biases,
            pattern_tags=merged_tags,
            pattern_strength=eff_strength,
            reference_profile=reference_profile,
        )
        streak_val = int(pc.max_arc_streak_ms)
        seg = ResolvedTimelineSegment(
            start_ms=a,
            end_ms=b,
            label=win_spec.label,
            style=eff_style,
            pattern_tags=tuple(pc.pattern_tags),
            density_scale=float(np.clip(win_spec.density_scale, 0.55, 1.50)),
            tap_bias=float(pc.tap_bias),
            arc_bias=float(pc.arc_bias),
            arctap_bias=float(pc.arctap_bias),
            dual_arc_bias=float(pc.dual_arc_bias),
            curve_arc_bias=float(pc.curve_arc_bias),
            max_arc_streak_ms=streak_val if streak_val > 0 else None,
            cross_hand_bias=float(pc.cross_hand_bias),
            jack_16th_bias=float(pc.jack_16th_bias),
            sky_ground_alt_bias=float(pc.sky_ground_alt_bias),
            chord_bias=float(pc.chord_bias),
            hold_bias=float(pc.hold_bias),
            slam_bias=float(pc.slam_bias),
            oob_arc_bias=float(pc.oob_arc_bias),
            trill_bias=float(pc.trill_bias),
            forbid_fast_jack_ms=int(pc.forbid_fast_jack_ms),
            allow_fast_jacks=bool(pc.allow_fast_jacks),
            preserve_cross_hand=bool(pc.preserve_cross_hand),
            burst_cap_bonus=int(pc.burst_cap_bonus),
        )
        # Merge adjacent intervals with identical active controls
        if resolved and resolved[-1].end_ms == seg.start_ms and _same_segment_controls(resolved[-1], seg):
            prev = resolved[-1]
            resolved[-1] = dataclasses.replace(prev, end_ms=seg.end_ms)
        else:
            resolved.append(seg)

    return tuple(resolved)


def _same_segment_controls(a: ResolvedTimelineSegment, b: ResolvedTimelineSegment) -> bool:
    return (
        a.style == b.style
        and a.pattern_tags == b.pattern_tags
        and abs(a.density_scale - b.density_scale) < 1e-4
        and abs(a.tap_bias - b.tap_bias) < 1e-4
        and abs(a.arc_bias - b.arc_bias) < 1e-4
        and abs(a.cross_hand_bias - b.cross_hand_bias) < 1e-4
        and abs(a.jack_16th_bias - b.jack_16th_bias) < 1e-4
        and a.allow_fast_jacks == b.allow_fast_jacks
        and a.preserve_cross_hand == b.preserve_cross_hand
    )


def _extract_patterns_from_clause(clause: str) -> list[str]:
    low = clause.lower()
    found: list[str] = []
    # Check longer phrases before shorter aliases so e.g. "反手蛇" and "天地交互" match cleanly
    from .arcaea_style import _PATTERN_ALIASES

    for alias in sorted(_PATTERN_ALIASES.keys(), key=len, reverse=True):
        if len(alias) <= 2 and alias.isascii():
            # Require word boundaries for short ASCII tags like "sg"
            if not re.search(rf"\b{re.escape(alias)}\b", low):
                continue
        else:
            if alias not in low:
                continue
        canon = _PATTERN_ALIASES[alias]
        # Avoid matching plain "stream" unless paired with burst/trill wording if style handles it
        if alias == "stream" and "trill" not in low:
            continue
        if canon not in found:
            found.append(canon)
    return found


def _infer_clause_style(clause: str, patterns: list[str]) -> Optional[str]:
    low = clause.lower()
    if any(w in low for w in ("單蛇", "单蛇", "蛇為主", "蛇为主", "多蛇", "純蛇", "纯蛇", "arc_heavy", "arc heavy", "arc-heavy")):
        return "arc_heavy"
    if any(w in low for w in ("天地交互", "sky_ground", "sky-ground", "sky ground")):
        return "sky_ground"
    if any(w in low for w in ("地鍵為主", "地键为主", "純打擊", "纯打击", "連打為主", "连打为主", "打擊音符", "打击音符", "stream", "tap heavy", "tap-heavy")):
        return "stream"
    if any(w in low for w in ("均衡", "平衡", "標準", "标准", "balanced")):
        return "balanced"
    if "dual_arc" in patterns or "cross_hand" in patterns or "oob_arc" in patterns:
        if not any(p in patterns for p in ("jack_16th", "trill", "sky_ground")):
            return "arc_heavy"
    if "jack_16th" in patterns or "trill" in patterns:
        return "stream"
    return None


def _infer_clause_density(clause: str) -> float:
    low = clause.lower()
    m_scale = re.search(r"density\s*[=:]?\s*(\d+(?:\.\d+)?)", low)
    if m_scale:
        return float(np.clip(float(m_scale.group(1)), 0.55, 1.50))
    has_low = any(w in low for w in _LOW_DENSITY_WORDS)
    has_high = any(w in low for w in _HIGH_DENSITY_WORDS)
    if has_high and not has_low:
        return 1.25
    if has_low and not has_high:
        return 0.72
    return 1.0


def _extract_time_ranges_with_meta(clause: str, max_s: float) -> list[dict]:
    """Extract explicit time ranges along with raw minute/second forms to catch M*100+S LLM arithmetic bugs."""
    results: list[dict] = []
    consumed = clause
    for m in _RE_MMSS_RANGE.finditer(consumed):
        m1, s1_raw = int(m.group("m1")), float(m.group("s1"))
        m2, s2_raw = int(m.group("m2")), float(m.group("s2"))
        s1 = m1 * 60.0 + s1_raw
        s2 = m2 * 60.0 + s2_raw
        if s2 > s1:
            results.append({
                "raw": m.group(0),
                "start_s": max(0.0, s1),
                "end_s": min(max_s, s2),
                "buggy_concat_s1": float(m1 * 100 + s1_raw) if m1 >= 1 else None,
                "buggy_concat_s2": float(m2 * 100 + s2_raw) if m2 >= 1 else None,
            })
    consumed = _RE_MMSS_RANGE.sub(" ", consumed)

    for m in _RE_ZH_MIN_SEC_RANGE.finditer(consumed):
        m1, s1_raw = int(m.group("m1")), float(m.group("s1") or 0.0)
        m2, s2_raw = int(m.group("m2")), float(m.group("s2") or 0.0)
        s1 = m1 * 60.0 + s1_raw
        s2 = m2 * 60.0 + s2_raw
        if s2 > s1:
            results.append({
                "raw": m.group(0),
                "start_s": max(0.0, s1),
                "end_s": min(max_s, s2),
                "buggy_concat_s1": float(m1 * 100 + s1_raw) if m1 >= 1 else None,
                "buggy_concat_s2": float(m2 * 100 + s2_raw) if m2 >= 1 else None,
            })
    consumed = _RE_ZH_MIN_SEC_RANGE.sub(" ", consumed)

    for rx in (_RE_SEC_RANGE, _RE_SEC_RANGE_ZH):
        for m in rx.finditer(consumed):
            s1 = float(m.group("s1"))
            s2 = float(m.group("s2"))
            if s2 > s1:
                results.append({
                    "raw": m.group(0),
                    "start_s": max(0.0, s1),
                    "end_s": min(max_s, s2),
                    "buggy_concat_s1": None,
                    "buggy_concat_s2": None,
                })
        consumed = rx.sub(" ", consumed)

    return [r for r in results if r["end_s"] - r["start_s"] >= 0.5]


def _extract_time_ranges(clause: str, max_s: float) -> list[tuple[float, float]]:
    return [(r["start_s"], r["end_s"]) for r in _extract_time_ranges_with_meta(clause, max_s)]


def _prompt_supports_pattern(text: str, tag: str) -> bool:
    """Return True if the user's prompt text contains a direct or semantic cue for the given canonical pattern tag."""
    low = (text or "").lower()
    if not low:
        return False
    cues = _PATTERN_PROMPT_CUES.get(tag, (tag,))
    for cue in cues:
        if len(cue) <= 3 and cue.isascii():
            if re.search(rf"\b{re.escape(cue)}\b", low):
                return True
        elif cue in low:
            return True
    return False


def plan_chart_rule(
    prompt: str,
    sections: list[SongSection],
    *,
    song_duration_s: float,
    default_rating: float = 10.0,
    default_diff_class: int = 2,
    default_style: str = "balanced",
    default_target_combo: Optional[int] = None,
    default_pattern_strength: float = 1.0,
) -> ChartPlan:
    """Deterministic bilingual (Chinese + English) natural-language chart planner (0 VRAM, offline)."""
    text = (prompt or "").strip()
    target_combo = default_target_combo
    rating: Optional[float] = None
    diff_class: Optional[int] = None
    bpm: Optional[float] = None
    global_style = default_style
    global_patterns: list[str] = []

    # 1. Global numeric directives (combo, rating, diff_class, bpm)
    m_combo = re.search(
        r"(?:(?:target\s*)?combo\s*[:=約约大概]?\s*(\d{3,4})|(\d{3,4})\s*(?:combo|連擊|连击|物量)|(?:物量|總數|总数|連擊|连击)\s*[:=約约大概]?\s*(\d{3,4}))",
        text,
        flags=re.IGNORECASE,
    )
    if m_combo:
        val = int(next(g for g in m_combo.groups() if g is not None))
        if 50 <= val <= 6000:
            target_combo = val

    m_rating = re.search(
        r"(?:(?:rating|定數|定数|難度|难度|lv\.?|level)\s*[:=約约]?\s*(\d{1,2}(?:\.\d)?\+?)|(\d{1,2}(?:\.\d)?\+?)\s*(?:級|级))",
        text,
        flags=re.IGNORECASE,
    )
    if m_rating:
        raw_r = next(g for g in m_rating.groups() if g is not None)
        plus = raw_r.endswith("+")
        rv = float(raw_r.rstrip("+")) + (0.7 if plus and "." not in raw_r else 0.0)
        if 1.0 <= rv <= 13.0:
            rating = round(rv, 2)

    m_bpm = re.search(r"(?:bpm\s*[:=]?\s*(\d{2,3}(?:\.\d+)?)|(\d{2,3}(?:\.\d+)?)\s*bpm)", text, flags=re.IGNORECASE)
    if m_bpm:
        bv = float(next(g for g in m_bpm.groups() if g is not None))
        if 40.0 <= bv <= 400.0:
            bpm = round(bv, 2)

    low_all = text.lower()
    for dc, toks in ((0, ("pst", "past")), (1, ("prs", "present")), (3, ("byd", "beyond")), (4, ("etr", "eternal")), (2, ("ftr", "future"))):
        if any(re.search(rf"\b{t}\b", low_all) for t in toks):
            diff_class = dc
            break

    # 2. Split into clauses and map explicit time spans + musical section keywords
    clauses = [c.strip() for c in re.split(r"[。；;!\n，,]+", text) if c.strip()]
    segments: list[ChartSegmentSpec] = []

    for clause in clauses:
        low_c = clause.lower()
        pats = _extract_patterns_from_clause(clause)
        st = _infer_clause_style(clause, pats)
        dens = _infer_clause_density(clause)
        explicit_ranges = _extract_time_ranges(clause, song_duration_s)

        matched_sec_labels: list[str] = []
        for sec_lbl, kws in _SECTION_KEYWORDS.items():
            if any(kw in low_c for kw in kws):
                matched_sec_labels.append(sec_lbl)

        if explicit_ranges:
            for s1, s2 in explicit_ranges:
                segments.append(
                    ChartSegmentSpec(
                        start_s=s1,
                        end_s=s2,
                        label=f"custom_{int(round(s1))}_{int(round(s2))}s",
                        style=st,
                        patterns=pats,
                        pattern_strength=default_pattern_strength * (1.2 if pats else 1.0),
                        density_scale=dens,
                        priority=2,
                    )
                )
        elif matched_sec_labels:
            for sec_lbl in matched_sec_labels:
                targets = [sec for sec in sections if sec.label == sec_lbl]
                if not targets and sec_lbl == "chorus" and sections:
                    targets = [max(sections, key=lambda x: x.energy)]
                for sec in targets:
                    segments.append(
                        ChartSegmentSpec(
                            start_s=sec.start_s,
                            end_s=sec.end_s,
                            label=sec.label,
                            style=st,
                            patterns=pats,
                            pattern_strength=default_pattern_strength * (1.15 if pats else 1.0),
                            density_scale=dens,
                            priority=1,
                        )
                    )
        else:
            if st is not None:
                global_style = st
            for p in pats:
                if p not in global_patterns:
                    global_patterns.append(p)

    return ChartPlan(
        target_combo=target_combo,
        rating=rating,
        diff_class=diff_class,
        bpm=bpm,
        global_style=global_style,
        global_patterns=global_patterns,
        pattern_strength=default_pattern_strength,
        segments=segments,
        sections=list(sections),
        reasoning=f"Rule-parsed {len(segments)} timeline segment(s) from prompt.",
        backend_used="rule",
        model_used="deterministic_rule_parser",
    )


def _build_llm_messages(
    prompt: str,
    sections: list[SongSection],
    *,
    song_duration_s: float,
    bpm: float,
    default_rating: float,
    default_diff_class: int,
    default_style: str,
    default_target_combo: Optional[int],
    rule_hints: Optional[ChartPlan] = None,
) -> list[dict[str, str]]:
    pattern_doc = "\n".join(
        f'  - "{k}": {v["zh"]} ({v["desc"]})' for k, v in ARCAEA_PATTERN_TAGS.items()
    )
    sections_table = format_sections_for_prompt(sections)
    time_meta = _extract_time_ranges_with_meta(prompt, song_duration_s)
    hint_lines: list[str] = []
    if time_meta:
        conv_str = "; ".join(
            f'"{tm["raw"]}" = {tm["start_s"]:.1f}s to {tm["end_s"]:.1f}s' for tm in time_meta
        )
        hint_lines.append(f"- Pre-converted explicit timestamps (USE THESE EXACT SECONDS): {conv_str}")
    if rule_hints is not None:
        if rule_hints.global_patterns:
            hint_lines.append(f"- Detected global pattern keywords in request: {rule_hints.global_patterns}")
        if rule_hints.global_style != default_style:
            hint_lines.append(f"- Detected global style preference in request: {rule_hints.global_style}")
    hints_block = ("\nDeterministic Pre-Parse Hints (do NOT contradict these):\n" + "\n".join(hint_lines) + "\n") if hint_lines else ""

    system_prompt = (
        "You are an expert ArcCreate (.aff) rhythm-game chart director.\n"
        "Translate the user's natural-language chart request and the song's detected musical sections "
        "into a STRICT JSON object matching this exact schema (output ONLY valid JSON, no extra prose):\n"
        "{\n"
        '  "target_combo": integer or null,\n'
        '  "rating": float (1.0-13.0) or null,\n'
        '  "diff_class": integer (0=PST,1=PRS,2=FTR,3=BYD,4=ETR) or null,\n'
        '  "global_style": one of ["balanced","stream","sky_ground","arc_heavy"],\n'
        '  "global_patterns": list of valid pattern keys (ONLY tags explicitly requested by the user; leave [] if none),\n'
        '  "pattern_strength": float (0.2-2.0),\n'
        '  "reasoning": short 1-sentence summary,\n'
        '  "segments": [\n'
        "    {\n"
        '      "start_s": float,\n'
        '      "end_s": float,\n'
        '      "label": string,\n'
        '      "style": one of ["balanced","stream","sky_ground","arc_heavy"] or null,\n'
        '      "patterns": list of valid pattern keys (ONLY tags requested for this segment),\n'
        '      "pattern_strength": float (0.5-1.8),\n'
        '      "density_scale": float (0.60-1.45, 1.0=normal, <0.85=chill/sparse, >1.15=intense/burst),\n'
        '      "priority": integer (1 for section-level directives like chorus/verse, 2 for explicit user timestamps like 30-35s)\n'
        "    }\n"
        "  ]\n"
        "}\n"
        "Valid pattern keys:\n"
        f"{pattern_doc}\n"
        "CRITICAL Rules:\n"
        "- STRICT TIME CONVERSION: Always convert M分S秒 or M:SS as M*60 + S seconds (e.g. 1分33秒 = 93.0, NEVER 133.0!).\n"
        "- DO NOT HALLUCINATE PATTERNS: NEVER add pattern keys (such as cross_hand, dual_arc, oob_arc, slam_arc, chords) unless the user actually asked for them! "
        'For "連打/連打為主/streams", use global_style="stream" and pattern "trill" (NOT cross_hand or dual_arc).\n'
        "- Map section words (intro/前奏, verse/主歌, buildup/過渡, chorus/副歌/高潮, bridge/間奏, outro/尾奏) to ALL matching detected sections' exact [start_s, end_s].\n"
        "- Give explicit timestamp requests (e.g. 30-35s or 1分33秒-1分37秒) priority=2 so they override broader section segments.\n"
        "- Keep all start_s/end_s within [0, song_duration_s].\n"
        "- If the user did not specify target_combo or rating, leave them null."
    )
    user_msg = (
        f"Song duration: {song_duration_s:.1f}s | Detected BPM: {bpm:.2f}\n"
        f"Current defaults: rating={default_rating}, diff_class={default_diff_class}, "
        f"style={default_style}, target_combo={default_target_combo}\n\n"
        f"Detected Song Sections:\n{sections_table}\n"
        f"{hints_block}\n"
        f"User Chart Request:\n{prompt}\n\n"
        "Return ONLY the JSON object."
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_msg},
    ]


def _extract_json_object(raw_text: str) -> dict:
    cleaned = _RE_THINK_BLOCK.sub("", raw_text or "").strip()
    m_fence = _RE_CODE_FENCE.search(cleaned)
    if m_fence:
        cleaned = m_fence.group(1).strip()
    else:
        first_brace = cleaned.find("{")
        last_brace = cleaned.rfind("}")
        if first_brace != -1 and last_brace > first_brace:
            cleaned = cleaned[first_brace : last_brace + 1]
    obj = json.loads(cleaned)
    if not isinstance(obj, dict):
        raise ValueError("Planner LLM output JSON must be an object.")
    return obj


def _merge_llm_plan_with_defaults(
    parsed_json: dict,
    sections: list[SongSection],
    *,
    song_duration_s: float,
    default_style: str,
    default_target_combo: Optional[int],
    default_pattern_strength: float,
    backend_used: str,
    model_used: str,
) -> ChartPlan:
    plan = ChartPlan.from_dict(parsed_json)
    if plan.target_combo is None:
        plan.target_combo = default_target_combo
    if not parsed_json.get("global_style") and not parsed_json.get("default_style"):
        plan.global_style = default_style
    if "pattern_strength" not in parsed_json:
        plan.pattern_strength = default_pattern_strength
    clamped_segs = []
    for seg in plan.segments:
        s1 = max(0.0, min(song_duration_s, seg.start_s))
        s2 = max(0.0, min(song_duration_s, seg.end_s))
        if s2 - s1 >= 0.5:
            clamped_segs.append(dataclasses.replace(seg, start_s=s1, end_s=s2))
    plan.segments = clamped_segs
    plan.sections = list(sections)
    plan.backend_used = backend_used
    plan.model_used = model_used
    return plan


def _apply_planner_guardrails(
    plan: ChartPlan,
    rule_plan: ChartPlan,
    prompt: str,
    *,
    song_duration_s: float,
    default_style: str = "balanced",
) -> tuple[ChartPlan, list[str]]:
    """Deterministically verify and repair small-LLM hallucinations (M*100+S time bugs, invented pattern tags, dropped styles)."""
    fixes: list[str] = []
    supported_tags = {tag for tag in ARCAEA_PATTERN_TAGS if _prompt_supports_pattern(prompt, tag)}
    rule_seg_only_tags = {
        p for seg in rule_plan.segments for p in seg.patterns
    } - set(rule_plan.global_patterns)

    # 1. Numeric overrides explicitly present in prompt
    if rule_plan.target_combo is not None and plan.target_combo is None:
        plan.target_combo = rule_plan.target_combo
        fixes.append(f"restored target_combo={rule_plan.target_combo}")
    if rule_plan.rating is not None and plan.rating is None:
        plan.rating = rule_plan.rating
        fixes.append(f"restored rating={rule_plan.rating}")
    if rule_plan.bpm is not None and plan.bpm is None:
        plan.bpm = rule_plan.bpm
        fixes.append(f"restored bpm={rule_plan.bpm}")
    if rule_plan.diff_class is not None and plan.diff_class is None:
        plan.diff_class = rule_plan.diff_class
        fixes.append(f"restored diff_class={rule_plan.diff_class}")

    # 2. Enforce explicit global style (e.g. "以連打為主" -> "stream") when LLM ignored or contradicted it
    if rule_plan.global_style != default_style and plan.global_style != rule_plan.global_style:
        fixes.append(f"global_style '{plan.global_style}'->'{rule_plan.global_style}'")
        plan.global_style = rule_plan.global_style

    # 3. Strip hallucinated global_patterns not supported by prompt, prevent segment-only leak, and restore explicit global patterns
    dropped_global = [
        p for p in plan.global_patterns
        if (p not in supported_tags) or (p in rule_seg_only_tags and p not in rule_plan.global_patterns)
    ]
    kept_global = [p for p in plan.global_patterns if p not in dropped_global]
    for rp in rule_plan.global_patterns:
        if rp not in kept_global:
            kept_global.append(rp)
    if dropped_global or kept_global != plan.global_patterns:
        if dropped_global:
            fixes.append(f"stripped hallucinated global_patterns={dropped_global}")
        if any(rp not in plan.global_patterns for rp in rule_plan.global_patterns):
            fixes.append(f"restored global_patterns={rule_plan.global_patterns}")
        plan.global_patterns = kept_global

    # 4. Detect & repair M*100+S timestamp concatenation bugs (e.g. "1分33秒-1分37秒" -> 133s-137s instead of 93s-97s)
    time_meta = _extract_time_ranges_with_meta(prompt, song_duration_s)
    explicit_rule_segs = [s for s in rule_plan.segments if s.priority >= 2]

    sanitized_segs: list[ChartSegmentSpec] = []
    for seg in plan.segments:
        s1, s2 = seg.start_s, seg.end_s
        for tm in time_meta:
            bc1, bc2 = tm.get("buggy_concat_s1"), tm.get("buggy_concat_s2")
            if bc1 is not None and bc2 is not None:
                if abs(s1 - bc1) <= 1.5 and abs(s2 - bc2) <= 1.5:
                    fixes.append(
                        f"timestamp {s1:.1f}-{s2:.1f}s -> {tm['start_s']:.1f}-{tm['end_s']:.1f}s (M:SS fix)"
                    )
                    s1, s2 = tm["start_s"], tm["end_s"]
                    break
            elif bc1 is not None and abs(s1 - bc1) <= 1.5 and abs((s2 - s1) - (tm["end_s"] - tm["start_s"])) <= 1.5:
                fixes.append(
                    f"timestamp {s1:.1f}-{s2:.1f}s -> {tm['start_s']:.1f}-{tm['end_s']:.1f}s (M:SS fix)"
                )
                s1, s2 = tm["start_s"], tm["end_s"]
                break

        # Strip hallucinated segment patterns unsupported by prompt text
        bad_seg_pats = [p for p in seg.patterns if p not in supported_tags]
        good_seg_pats = [p for p in seg.patterns if p in supported_tags]
        if bad_seg_pats:
            fixes.append(f"stripped segment[{s1:.0f}-{s2:.0f}s] hallucinated patterns={bad_seg_pats}")

        sanitized_segs.append(
            dataclasses.replace(
                seg,
                start_s=max(0.0, min(song_duration_s, s1)),
                end_s=max(0.0, min(song_duration_s, s2)),
                patterns=good_seg_pats,
            )
        )

    # 5. Reconcile every explicit user timestamp segment (priority=2) so none are lost or stripped of requested patterns
    for r_seg in explicit_rule_segs:
        matched_idx: Optional[int] = None
        for idx, l_seg in enumerate(sanitized_segs):
            ov = min(l_seg.end_s, r_seg.end_s) - max(l_seg.start_s, r_seg.start_s)
            union = max(l_seg.end_s, r_seg.end_s) - min(l_seg.start_s, r_seg.start_s)
            if union > 0 and (ov / union >= 0.50 or (abs(l_seg.start_s - r_seg.start_s) <= 1.5 and abs(l_seg.end_s - r_seg.end_s) <= 1.5)):
                matched_idx = idx
                break

        if matched_idx is None:
            sanitized_segs.append(r_seg)
            fixes.append(f"injected missed explicit segment {r_seg.start_s:.1f}-{r_seg.end_s:.1f}s")
        else:
            cur = sanitized_segs[matched_idx]
            merged_pats = list(dict.fromkeys(list(cur.patterns) + list(r_seg.patterns)))
            eff_st = r_seg.style if (r_seg.style is not None and (cur.style is None or cur.style == "balanced")) else cur.style
            eff_ds = cur.density_scale
            if r_seg.density_scale > 1.05:
                eff_ds = max(eff_ds, r_seg.density_scale)
            elif r_seg.density_scale < 0.90:
                eff_ds = min(eff_ds, r_seg.density_scale)
            sanitized_segs[matched_idx] = dataclasses.replace(
                cur,
                start_s=r_seg.start_s,
                end_s=r_seg.end_s,
                style=eff_st,
                patterns=merged_pats,
                density_scale=eff_ds,
                priority=max(cur.priority, 2),
            )

    plan.segments = [s for s in sanitized_segs if s.end_s - s.start_s >= 0.5]
    if fixes:
        note = "; ".join(fixes)
        plan.reasoning = f"{plan.reasoning} [Guardrail: {note}]".strip()
        print(f"[ChartPlanner][Guardrail] {note}")
    return plan, fixes


def plan_chart_with_qwen(
    prompt: str,
    sections: list[SongSection],
    *,
    song_duration_s: float,
    bpm: float = 150.0,
    model_name: str = DEFAULT_QWEN_MODEL,
    use_4bit: bool = False,
    device: str = "auto",
    default_rating: float = 10.0,
    default_diff_class: int = 2,
    default_style: str = "balanced",
    default_target_combo: Optional[int] = None,
    default_pattern_strength: float = 1.0,
    max_new_tokens: int = 768,
) -> ChartPlan:
    """Run local open-source Qwen via transformers to generate ChartPlan JSON, then immediately release VRAM."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rule_baseline = plan_chart_rule(
        prompt,
        sections,
        song_duration_s=song_duration_s,
        default_rating=default_rating,
        default_diff_class=default_diff_class,
        default_style=default_style,
        default_target_combo=default_target_combo,
        default_pattern_strength=default_pattern_strength,
    )
    messages = _build_llm_messages(
        prompt,
        sections,
        song_duration_s=song_duration_s,
        bpm=bpm,
        default_rating=default_rating,
        default_diff_class=default_diff_class,
        default_style=default_style,
        default_target_combo=default_target_combo,
        rule_hints=rule_baseline,
    )

    tokenizer = None
    model = None
    raw_reply = ""
    used_cuda = False
    used_mps = False
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        load_kwargs: dict = {}
        has_cuda = torch.cuda.is_available() and device != "cpu"
        has_mps = hasattr(torch.backends, "mps") and torch.backends.mps.is_available() and device not in ("cpu", "cuda")
        used_cuda = bool(has_cuda)
        used_mps = bool((not has_cuda) and has_mps)

        chosen_dtype = None
        if use_4bit and has_cuda:
            try:
                from transformers import BitsAndBytesConfig

                compute_dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                load_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=compute_dt,
                )
                load_kwargs["device_map"] = "auto"
            except Exception as exc:
                print(f"[ChartPlanner] 4-bit quantization unavailable ({exc}); falling back to fp16/bf16.")
                chosen_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        elif has_cuda:
            chosen_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        elif has_mps:
            chosen_dtype = torch.float16
        else:
            chosen_dtype = torch.float32

        if chosen_dtype is not None:
            try:
                model = AutoModelForCausalLM.from_pretrained(model_name, dtype=chosen_dtype, **load_kwargs)
            except TypeError:
                model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=chosen_dtype, **load_kwargs)
        else:
            model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)
        if "device_map" not in load_kwargs:
            target_dev = (
                torch.device("cuda")
                if has_cuda
                else (torch.device("mps") if has_mps else torch.device("cpu"))
            )
            model = model.to(target_dev)
        model.eval()
        if getattr(model, "generation_config", None) is not None:
            model.generation_config.temperature = None
            model.generation_config.top_p = None
            model.generation_config.top_k = None

        if hasattr(tokenizer, "apply_chat_template"):
            try:
                chat_text = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                chat_text = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
        else:
            chat_text = f"{messages[0]['content']}\n\n{messages[1]['content']}\n"

        inputs = tokenizer(chat_text, return_tensors="pt")
        in_dev = getattr(model, "device", torch.device("cpu"))
        inputs = {k: v.to(in_dev) for k, v in inputs.items()}
        in_len = inputs["input_ids"].shape[1]

        with torch.no_grad():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=int(max_new_tokens),
                do_sample=False,
                pad_token_id=getattr(tokenizer, "eos_token_id", None),
            )
        gen_ids = out_ids[0, in_len:] if out_ids.shape[1] > in_len else out_ids[0]
        raw_reply = tokenizer.decode(gen_ids, skip_special_tokens=True)
    finally:
        # Immediately unload Qwen so Mapperatorinator LoRA gets full GPU VRAM
        if model is not None:
            del model
        if tokenizer is not None:
            del tokenizer
        gc.collect()
        if used_cuda and torch.cuda.is_available():
            torch.cuda.empty_cache()
        if used_mps and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
            try:
                torch.mps.empty_cache()
            except Exception:
                pass

    parsed = _extract_json_object(raw_reply)
    plan = _merge_llm_plan_with_defaults(
        parsed,
        sections,
        song_duration_s=song_duration_s,
        default_style=default_style,
        default_target_combo=default_target_combo,
        default_pattern_strength=default_pattern_strength,
        backend_used="qwen",
        model_used=model_name,
    )
    plan, _ = _apply_planner_guardrails(
        plan,
        rule_baseline,
        prompt,
        song_duration_s=song_duration_s,
        default_style=default_style,
    )
    return plan


def plan_chart_with_openai_compat(
    prompt: str,
    sections: list[SongSection],
    *,
    song_duration_s: float,
    bpm: float = 150.0,
    model_name: str = "qwen2.5:7b",
    api_base: str = "http://localhost:11434/v1",
    api_key: str = "",
    default_rating: float = 10.0,
    default_diff_class: int = 2,
    default_style: str = "balanced",
    default_target_combo: Optional[int] = None,
    default_pattern_strength: float = 1.0,
    timeout_s: float = 60.0,
) -> ChartPlan:
    """Query any OpenAI-compatible chat endpoint (Ollama, vLLM, LM Studio, DashScope) using stdlib urllib."""
    base = (api_base or "http://localhost:11434/v1").rstrip("/")
    url = f"{base}/chat/completions"
    key = api_key or os.environ.get("OPENAI_API_KEY", "") or "ollama"
    rule_baseline = plan_chart_rule(
        prompt,
        sections,
        song_duration_s=song_duration_s,
        default_rating=default_rating,
        default_diff_class=default_diff_class,
        default_style=default_style,
        default_target_combo=default_target_combo,
        default_pattern_strength=default_pattern_strength,
    )
    messages = _build_llm_messages(
        prompt,
        sections,
        song_duration_s=song_duration_s,
        bpm=bpm,
        default_rating=default_rating,
        default_diff_class=default_diff_class,
        default_style=default_style,
        default_target_combo=default_target_combo,
        rule_hints=rule_baseline,
    )
    payload = json.dumps({
        "model": model_name,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": 768,
    }).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    raw_reply = body["choices"][0]["message"]["content"]
    parsed = _extract_json_object(raw_reply)
    plan = _merge_llm_plan_with_defaults(
        parsed,
        sections,
        song_duration_s=song_duration_s,
        default_style=default_style,
        default_target_combo=default_target_combo,
        default_pattern_strength=default_pattern_strength,
        backend_used="openai_compat",
        model_used=model_name,
    )
    plan, _ = _apply_planner_guardrails(
        plan,
        rule_baseline,
        prompt,
        song_duration_s=song_duration_s,
        default_style=default_style,
    )
    return plan


def plan_chart_from_prompt(
    prompt: str,
    sections: list[SongSection],
    *,
    song_duration_s: float,
    bpm: float = 150.0,
    backend: str = "qwen",  # "qwen" | "openai_compat" | "rule"
    model_name: str = DEFAULT_QWEN_MODEL,
    api_base: str = "",
    api_key: str = "",
    use_4bit: bool = False,
    device: str = "auto",
    default_rating: float = 10.0,
    default_diff_class: int = 2,
    default_style: str = "balanced",
    default_target_combo: Optional[int] = None,
    default_pattern_strength: float = 1.0,
    fallback_to_rule: bool = True,
) -> ChartPlan:
    """Unified planner entrypoint: Qwen local LLM, OpenAI-compatible API, or deterministic rule parser."""
    b = (backend or "qwen").strip().lower()
    if b == "rule":
        return plan_chart_rule(
            prompt,
            sections,
            song_duration_s=song_duration_s,
            default_rating=default_rating,
            default_diff_class=default_diff_class,
            default_style=default_style,
            default_target_combo=default_target_combo,
            default_pattern_strength=default_pattern_strength,
        )

    try:
        if b == "openai_compat":
            return plan_chart_with_openai_compat(
                prompt,
                sections,
                song_duration_s=song_duration_s,
                bpm=bpm,
                model_name=model_name or "qwen2.5:7b",
                api_base=api_base or "http://localhost:11434/v1",
                api_key=api_key,
                default_rating=default_rating,
                default_diff_class=default_diff_class,
                default_style=default_style,
                default_target_combo=default_target_combo,
                default_pattern_strength=default_pattern_strength,
            )
        if b == "qwen":
            return plan_chart_with_qwen(
                prompt,
                sections,
                song_duration_s=song_duration_s,
                bpm=bpm,
                model_name=model_name or DEFAULT_QWEN_MODEL,
                use_4bit=use_4bit,
                device=device,
                default_rating=default_rating,
                default_diff_class=default_diff_class,
                default_style=default_style,
                default_target_combo=default_target_combo,
                default_pattern_strength=default_pattern_strength,
            )
        raise ValueError(f"Unsupported planner backend: {backend!r}")
    except Exception as exc:
        if not fallback_to_rule:
            raise
        print(f"[ChartPlanner] Backend '{b}' failed ({exc}); falling back to deterministic rule parser.")
        plan = plan_chart_rule(
            prompt,
            sections,
            song_duration_s=song_duration_s,
            default_rating=default_rating,
            default_diff_class=default_diff_class,
            default_style=default_style,
            default_target_combo=default_target_combo,
            default_pattern_strength=default_pattern_strength,
        )
        plan.reasoning = f"Fallback from {b} ({type(exc).__name__}): {plan.reasoning}"
        return plan


def evaluate_timeline_adherence(
    chart: AffChart,
    timeline: Sequence[ResolvedTimelineSegment],
    *,
    base_target_atk_nps: float = 5.0,
) -> tuple[float, list[dict]]:
    """Measure how closely a decoded AffChart adheres to planned per-segment patterns & density."""
    if not timeline:
        return 0.0, []

    taps: list[tuple[int, int]] = []
    arctaps: list[int] = []
    holds: list[tuple[int, int]] = []
    solid_arcs: list[ArcNote] = []

    for it, _, _ in iter_playable_items(chart, include_noinput=False):
        if isinstance(it, TapNote):
            taps.append((it.time, it.lane))
        elif isinstance(it, HoldNote):
            holds.append((it.start_time, it.end_time))
        elif isinstance(it, ArcNote):
            if it.is_solid:
                solid_arcs.append(it)
            for at in it.arctaps:
                arctaps.append(at.time)

    taps.sort(key=lambda x: x[0])
    arctaps.sort()

    total_score = 0.0
    total_weight = 0.0
    reports: list[dict] = []

    for seg in timeline:
        s_ms, e_ms = seg.start_ms, seg.end_ms
        dur_s = max(0.5, (e_ms - s_ms) / 1000.0)
        seg_taps = [x for x in taps if s_ms <= x[0] < e_ms]
        seg_ats = [t for t in arctaps if s_ms <= t < e_ms]
        seg_holds = [h for h in holds if h[0] < e_ms and h[1] > s_ms]
        seg_arcs = [a for a in solid_arcs if a.start_time < e_ms and a.end_time > s_ms]

        atk_all = sorted([t for t, _ in seg_taps] + seg_ats)
        seg_nps = len(atk_all) / dur_s
        exp_nps = max(0.5, base_target_atk_nps * seg.density_scale)
        dens_err = abs(seg_nps - exp_nps) / exp_nps
        seg_score = max(-1.2, 0.6 - 1.2 * max(0.0, dens_err - 0.20))

        # Pattern-specific adherence checks inside [s_ms, e_ms]
        sg_seq = sorted([(t, "G") for t, _ in seg_taps] + [(t, "S") for t in seg_ats], key=lambda x: x[0])
        sg_alt = sum(
            1
            for i in range(1, len(sg_seq))
            if sg_seq[i][1] != sg_seq[i - 1][1] and 30 <= (sg_seq[i][0] - sg_seq[i - 1][0]) <= 220
        )
        jacks = sum(
            1
            for i in range(1, len(seg_taps))
            if seg_taps[i][1] == seg_taps[i - 1][1] and 15 < (seg_taps[i][0] - seg_taps[i - 1][0]) <= 115
        )
        chords = 0
        ci = 0
        while ci < len(atk_all):
            cj = ci + 1
            while cj < len(atk_all) and (atk_all[cj] - atk_all[ci]) <= 15:
                cj += 1
            if (cj - ci) >= 2:
                chords += 1
            ci = cj

        cross_cnt = sum(
            1
            for a in seg_arcs
            if (a.color == 0 and max(a.x_start, a.x_end) >= 0.70)
            or (a.color == 1 and min(a.x_start, a.x_end) <= 0.30)
        )
        oob_cnt = sum(
            1 for a in seg_arcs if a.x_start < -0.02 or a.x_start > 1.02 or a.x_end < -0.02 or a.x_end > 1.02
        )
        slam_cnt = sum(
            1
            for a in seg_arcs
            if (a.end_time - a.start_time) <= 180 and float(np.hypot(a.x_end - a.x_start, a.y_end - a.y_start)) >= 0.45
        )
        dual_ms = 0
        for tg in range(s_ms, e_ms, 100):
            cols = {a.color for a in seg_arcs if a.start_time <= tg < a.end_time}
            if len(cols) >= 2:
                dual_ms += 100
        dual_ratio = dual_ms / (dur_s * 1000.0)

        tag_set = set(seg.pattern_tags)
        if "sky_ground" in tag_set:
            seg_score += 0.9 * min(1.0, sg_alt / max(2.0, 0.8 * dur_s))
        if "jack_16th" in tag_set:
            seg_score += 0.9 * min(1.0, jacks / max(1.0, 0.35 * dur_s))
        if "cross_hand" in tag_set:
            seg_score += 0.9 * min(1.0, cross_cnt / max(1.0, 0.25 * dur_s))
        if "dual_arc" in tag_set:
            seg_score += 0.9 * min(1.0, dual_ratio / 0.25)
        if "chords" in tag_set:
            seg_score += 0.8 * min(1.0, chords / max(1.0, 0.4 * dur_s))
        if "slam_arc" in tag_set:
            seg_score += 0.8 * min(1.0, slam_cnt / max(1.0, 0.2 * dur_s))
        if "oob_arc" in tag_set:
            seg_score += 0.7 * min(1.0, oob_cnt / max(1.0, 0.2 * dur_s))
        if "hold_tech" in tag_set:
            seg_score += 0.7 * min(1.0, len(seg_holds) / max(1.0, 0.25 * dur_s))
        if "trill" in tag_set and len(seg_taps) >= 4:
            fast_t = sum(1 for i in range(1, len(seg_taps)) if 15 < (seg_taps[i][0] - seg_taps[i - 1][0]) <= 125)
            seg_score += 0.8 * min(1.0, fast_t / max(2.0, 0.8 * dur_s))

        w = min(2.0, max(0.5, dur_s / 10.0))
        total_score += w * seg_score
        total_weight += w
        reports.append({
            "label": seg.label,
            "start_s": round(s_ms / 1000.0, 2),
            "end_s": round(e_ms / 1000.0, 2),
            "patterns": list(seg.pattern_tags),
            "target_nps": round(exp_nps, 2),
            "actual_nps": round(seg_nps, 2),
            "sg_alt": sg_alt,
            "jacks": jacks,
            "cross_arcs": cross_cnt,
            "dual_arc_ratio": round(dual_ratio, 3),
            "chords": chords,
            "segment_score": round(seg_score, 3),
        })

    agg = float(np.clip(total_score / max(1e-6, total_weight), -2.5, 3.0))
    return agg, reports
