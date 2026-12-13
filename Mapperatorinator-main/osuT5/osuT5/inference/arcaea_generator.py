"""Real-audio sliding-window inference generator for Arcaea (.aff) LoRA checkpoints."""

from __future__ import annotations

import copy
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from peft import PeftModel
from tqdm import tqdm
from transformers import LogitsProcessor, LogitsProcessorList, TemperatureLogitsWarper, TopPLogitsWarper
from transformers.modeling_outputs import BaseModelOutput

from ..config import TrainConfig
from ..dataset.aff_parser import (
    ARCAEA_GAMEMODE_ID,
    AffChart,
    AffHeader,
    AffParser,
    TimingEvent,
    _arc_tick_count,
)
from ..dataset.data_utils import get_song_length, load_audio_file, update_event_times
from ..event import ContextType, Event, EventType
from ..model.modeling_mapperatorinator import Mapperatorinator
from ..tokenizer import Tokenizer
from ..utils.model_utils import resize_embeddings_for_arcaea
from .aff_validator import (
    expected_attack_nps_for_rating,
    expected_fast_ratio_for_rating,
    fast_16th_threshold_ms,
)
from .logit_processors import LookbackBiasLogitsWarper, MonotonicTimeShiftLogitsProcessor
from .server import get_eos_token_id, precompute_encoder_outputs

MILISECONDS_PER_SECOND = 1000
MILISECONDS_PER_STEP = 10

_DEFAULT_COMBO_BY_DIFF_CLASS = {
    0: 400,
    1: 750,
    2: 1200,
    3: 1500,
    4: 1350,
}


def _default_combo_for_rating(rating: float, diff_class: int, song_length_ms: float) -> int:
    """Select an Arcaea density-tier combo count smoothly calibrated to target difficulty-tier density curves."""
    r = float(rating)
    xs = [4.0, 7.0, 9.5, 10.0, 10.5, 10.7, 11.0, 11.1, 11.3, 11.5, 11.6, 12.0]
    ys = [420, 720, 950, 1120, 1240, 1300, 1620, 1680, 1820, 1980, 2050, 2200]
    base = float(np.interp(r, xs, ys))
    _ = diff_class
    scale = float(np.clip(song_length_ms / 135000.0, 0.75, 1.35))
    return int(round(base * scale))


ARCAEA_STYLE_PRESETS: dict[str, dict[str, float | int]] = {
    "balanced": {
        "tap_bias": 0.25,
        "arc_bias": -0.15,
        "arctap_bias": 0.0,
        "dual_arc_bias": 0.15,
        "curve_arc_bias": 0.25,
        "max_arc_streak_ms": 8000,
    },
    "stream": {
        "tap_bias": 0.55,
        "arc_bias": -0.50,
        "arctap_bias": 0.15,
        "dual_arc_bias": 0.0,
        "curve_arc_bias": 0.20,
        "max_arc_streak_ms": 5000,
    },
    "sky_ground": {
        "tap_bias": 0.40,
        "arc_bias": -0.40,
        "arctap_bias": 0.35,
        "dual_arc_bias": 0.05,
        "curve_arc_bias": 0.20,
        "max_arc_streak_ms": 5500,
    },
    "arc_heavy": {
        "tap_bias": 0.0,
        "arc_bias": 0.15,
        "arctap_bias": 0.0,
        "dual_arc_bias": 0.40,
        "curve_arc_bias": 0.35,
        "max_arc_streak_ms": 14000,
    },
}


def resolve_style_biases(
    style: str,
    *,
    tap_bias: Optional[float] = None,
    arc_bias: Optional[float] = None,
    arctap_bias: Optional[float] = None,
    dual_arc_bias: Optional[float] = None,
    curve_arc_bias: Optional[float] = None,
    max_arc_streak_ms: Optional[int] = None,
) -> dict[str, float | int]:
    """Merge user overrides onto a named charting style preset ('balanced'|'stream'|'sky_ground'|'arc_heavy'|'custom')."""
    base = dict(ARCAEA_STYLE_PRESETS.get(style, ARCAEA_STYLE_PRESETS["balanced"]))
    if style == "custom":
        base = {
            "tap_bias": 0.0,
            "arc_bias": 0.0,
            "arctap_bias": 0.0,
            "dual_arc_bias": 0.35,
            "curve_arc_bias": 0.30,
            "max_arc_streak_ms": 10000,
        }
    if tap_bias is not None:
        base["tap_bias"] = float(tap_bias)
    if arc_bias is not None:
        base["arc_bias"] = float(arc_bias)
    if arctap_bias is not None:
        base["arctap_bias"] = float(arctap_bias)
    if dual_arc_bias is not None:
        base["dual_arc_bias"] = float(dual_arc_bias)
    if curve_arc_bias is not None:
        base["curve_arc_bias"] = float(curve_arc_bias)
    if max_arc_streak_ms is not None:
        base["max_arc_streak_ms"] = int(max_arc_streak_ms)
    return base


@dataclass
class ArcaeaGenerationConfig:
    diff_class: int = 2
    rating: float = 10.0
    style: str = "balanced"  # "balanced" | "stream" | "sky_ground" | "arc_heavy" | "custom"
    target_combo: Optional[int] = None
    bpm: Optional[float] = None
    offset_ms: int = 0
    timing_mode: str = "auto"  # "auto" (bpm or librosa estimate) | "model" (generate TIMING context)
    time_then_type: bool = True
    tap_bias: float = 0.25
    arctap_bias: float = 0.0
    arc_bias: float = -0.15
    dual_arc_bias: float = 0.15
    curve_arc_bias: float = 0.25
    max_arc_streak_ms: Optional[int] = 8000
    same_color_cont_bias: float = 0.65
    forbid_fast_jack_ms: int = 95
    forbid_ground_arctap: bool = True
    max_hold_ms: int = 6000
    enforce_two_finger: bool = True
    temperature: float = 0.9
    top_p: float = 0.95
    lookback: float = 0.2
    lookahead: float = 0.0
    max_new_tokens_per_window: int = 1600
    max_windows: Optional[int] = None
    window_samples: int = 1
    adaptive_window_samples: bool = True
    adaptive_score_threshold: float = 0.75
    closed_loop_combo: bool = True
    energy_guidance: bool = True
    auto_beat_phase: bool = True
    pattern_tags: tuple[str, ...] = ()
    cross_hand_bias: float = 0.0
    jack_16th_bias: float = 0.0
    sky_ground_alt_bias: float = 0.0
    chord_bias: float = 0.0
    hold_bias: float = 0.0
    slam_bias: float = 0.0
    oob_arc_bias: float = 0.0
    trill_bias: float = 0.0
    burst_cap_bonus: int = 0
    reference_profile: Optional[object] = None
    timeline: tuple = ()
    seed: Optional[int] = 42


def compute_audio_energy_profile(
    audio_samples: np.ndarray,
    sample_rate: int,
    step_ms: int = 250,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute per-step normalized intensity, RMS-gated spectral flux onset envelope, and active end timestamp (ms)."""
    samples = np.asarray(audio_samples, dtype=np.float32).reshape(-1)
    if samples.size == 0 or sample_rate <= 0:
        z = np.zeros(1, dtype=np.float32)
        return z, z, 0.0

    song_ms = (samples.size / float(sample_rate)) * MILISECONDS_PER_SECOND
    samples_per_bin = max(1, int(round((step_ms / float(MILISECONDS_PER_SECOND)) * sample_rate)))
    n_bins = max(1, int(np.ceil(samples.size / float(samples_per_bin))))
    pad_len = n_bins * samples_per_bin - samples.size
    samples_padded = np.pad(samples, (0, pad_len)) if pad_len > 0 else samples
    bins = samples_padded.reshape(n_bins, samples_per_bin)
    rms = np.sqrt(np.mean(bins * bins, axis=1) + 1e-12)
    rms_p95 = float(np.percentile(rms, 95))
    if rms_p95 > 1e-6:
        rms_norm = np.clip(rms / rms_p95, 0.0, 1.5).astype(np.float32)
    else:
        z = np.zeros(n_bins, dtype=np.float32)
        return z, z, 0.0

    fmax_raw = np.zeros(n_bins, dtype=np.float32)
    try:
        import librosa

        hop_length = 512
        stft_mag = np.abs(librosa.stft(samples, n_fft=1024, hop_length=hop_length))
        flux = np.maximum(0.0, np.diff(stft_mag, axis=1, prepend=stft_mag[:, :1])).mean(axis=0)
        if len(flux) > 0:
            p95_fl = float(np.percentile(flux, 95))
            if p95_fl > 1e-6:
                raw_fl = np.clip(flux / p95_fl, 0.0, 1.5)
                frame_times_ms = (np.arange(len(raw_fl)) * hop_length / float(sample_rate)) * MILISECONDS_PER_SECOND
                bin_idx = np.clip((frame_times_ms / float(step_ms)).astype(np.int64), 0, n_bins - 1)
                np.maximum.at(fmax_raw, bin_idx, raw_fl.astype(np.float32))
    except Exception:
        if n_bins >= 2:
            diffs = np.maximum(0.0, np.diff(rms_norm, prepend=rms_norm[0]))
            fmax_raw = np.clip(diffs * 2.5, 0.0, 1.5).astype(np.float32)

    # Gate onset flux by RMS so low-level (-30dB) silence/noise tails cannot trigger false attacks
    rms_gate = np.clip((rms_norm - 0.03) / 0.05, 0.0, 1.0)
    onset_norm = (fmax_raw * rms_gate).astype(np.float32)
    intensity = np.clip(0.55 * rms_norm + 0.45 * onset_norm, 0.0, 1.25).astype(np.float32)

    aud_mask = rms_norm >= 0.05
    rel_flux = onset_norm / np.maximum(rms_norm, 0.05)
    atk_mask = (rms_norm >= 0.06) & ((onset_norm >= 0.26) | (rel_flux >= 0.72))
    aud_end_ms = ((int(np.flatnonzero(aud_mask)[-1]) + 1) * step_ms) if aud_mask.any() else 0.0
    atk_end_ms = ((int(np.flatnonzero(atk_mask)[-1]) + 1) * step_ms) if atk_mask.any() else 0.0
    if atk_end_ms > 0.0:
        active_end_ms = float(min(song_ms, min(aud_end_ms + 300.0, atk_end_ms + 350.0)))
    else:
        active_end_ms = float(min(song_ms, aud_end_ms))
    return intensity, onset_norm, active_end_ms


def compute_fine_onset_envelope(
    audio_samples: np.ndarray,
    sample_rate: int,
    step_ms: int = 20,
) -> np.ndarray:
    """Compute a high-resolution (10-20ms) RMS-gated spectral-flux onset envelope for tight audio-sync scoring."""
    samples = np.asarray(audio_samples, dtype=np.float32).reshape(-1)
    if samples.size == 0 or sample_rate <= 0:
        return np.zeros(1, dtype=np.float32)

    step = max(5, int(step_ms))
    spb = max(1, int(round((step / float(MILISECONDS_PER_SECOND)) * sample_rate)))
    n_bins = max(1, int(np.ceil(samples.size / float(spb))))
    pad_len = n_bins * spb - samples.size
    padded = np.pad(samples, (0, pad_len)) if pad_len > 0 else samples
    rms = np.sqrt(np.mean(padded.reshape(n_bins, spb) ** 2, axis=1) + 1e-12)
    rms_p95 = float(np.percentile(rms, 95))
    if rms_p95 <= 1e-6:
        return np.zeros(n_bins, dtype=np.float32)
    rms_norm = np.clip(rms / rms_p95, 0.0, 1.5).astype(np.float32)

    out = np.zeros(n_bins, dtype=np.float32)
    try:
        import librosa

        hop = max(64, int(round((step / 2.0 / float(MILISECONDS_PER_SECOND)) * sample_rate)))
        mag = np.abs(librosa.stft(samples, n_fft=512, hop_length=hop))
        log_mag = np.log1p(10.0 * mag)
        raw_fl = np.maximum(0.0, np.diff(log_mag, axis=1, prepend=log_mag[:, :1])).mean(axis=0)
        # Adaptive local-mean subtraction (superflux-style) sharpens true beat transients over continuous synth floors
        w_base = max(5, int(round(0.16 * sample_rate / float(hop))) | 1)
        baseline = np.convolve(raw_fl, np.ones(w_base, dtype=np.float32) / float(w_base), mode="same")
        flux = np.maximum(0.0, raw_fl - 0.85 * baseline)
        pos_fl = flux[flux > 0.0]
        p95 = float(np.percentile(pos_fl, 95)) if len(pos_fl) > 0 else 0.0
        if p95 > 1e-6:
            norm_fl = np.clip(flux / p95, 0.0, 1.5).astype(np.float32)
            t_ms = (np.arange(len(norm_fl)) * hop / float(sample_rate)) * MILISECONDS_PER_SECOND
            b_idx = np.clip((t_ms / float(step)).astype(np.int64), 0, n_bins - 1)
            np.maximum.at(out, b_idx, norm_fl)
    except Exception:
        if n_bins >= 2:
            out = np.clip(np.maximum(0.0, np.diff(rms_norm, prepend=rms_norm[0])) * 2.5, 0.0, 1.5).astype(np.float32)

    gate = np.clip((rms_norm - 0.03) / 0.05, 0.0, 1.0)
    return (out * gate).astype(np.float32)


def estimate_beat_phase_ms(
    audio_samples: np.ndarray,
    sample_rate: int,
    bpm: float,
    *,
    step_ms: int = 10,
) -> int:
    """Estimate first-beat phase offset in [0, beat_ms) so fixed-BPM timing locks onto true musical downbeats."""
    if bpm < 40.0 or bpm > 320.0:
        return 0
    env = compute_fine_onset_envelope(audio_samples, sample_rate, step_ms=step_ms)
    if len(env) < 40:
        return 0

    beat_ms = 60000.0 / float(bpm)
    total_ms = len(env) * float(step_ms)
    if total_ms < 4.0 * beat_ms:
        return 0

    # Smooth slightly with 3-bin triangular kernel (tolerates +-10ms attack jitter)
    ker = np.array([0.25, 0.50, 0.25], dtype=np.float32)
    env_s = np.convolve(env, ker, mode="same")

    # Evaluate across active song body (skip extreme intro/outro silence)
    n_beats = int((total_ms - beat_ms) // beat_ms)
    if n_beats < 4:
        return 0
    ks = np.arange(0, n_beats, dtype=np.float64)

    def _phase_score(phi: float) -> float:
        t_b = phi + ks * beat_ms
        t_h = t_b + 0.5 * beat_ms
        ib = np.clip(np.round(t_b / step_ms).astype(np.int64), 0, len(env_s) - 1)
        ih = np.clip(np.round(t_h / step_ms).astype(np.int64), 0, len(env_s) - 1)
        return float(np.mean(env_s[ib]) + 0.30 * np.mean(env_s[ih]))

    s0 = _phase_score(0.0)
    best_phi = 0.0
    best_sc = s0
    cand_phis = np.arange(0.0, beat_ms, 2.0)
    for phi in cand_phis:
        sc = _phase_score(float(phi))
        if sc > best_sc:
            best_sc = sc
            best_phi = float(phi)

    # Keep phase=0 unless a non-trivial offset clearly beats 0ms by >= 15%
    if best_sc < s0 * 1.15:
        return 0
    phase_int = int(round(best_phi))
    if phase_int < 8 or (beat_ms - phase_int) < 8:
        return 0
    return phase_int


def _safe_mask_tokens(
    row: torch.FloatTensor,
    token_ids: list[Optional[int]],
    *,
    check_ids: Optional[list[int]] = None,
) -> None:
    """Mask candidate token IDs to -inf without leaving an all--inf row or causing a GPU->CPU sync."""
    valid_ids = [tid for tid in token_ids if tid is not None and 0 <= tid < row.shape[0]]
    if not valid_ids:
        return
    idx_t = torch.tensor(valid_ids, device=row.device, dtype=torch.long)
    saved = row[idx_t].clone()
    row[idx_t] = -torch.inf
    if check_ids:
        chk_t = torch.tensor(check_ids, device=row.device, dtype=torch.long)
        has_finite = torch.isfinite(row[chk_t]).any()
    else:
        has_finite = torch.isfinite(row).any()
    row[idx_t] = torch.where(has_finite, row[idx_t], saved)


@dataclass
class _RowDecodeState:
    open_colors: set[int] = field(default_factory=set)
    open_holds: dict[int, int] = field(default_factory=dict)
    open_arc_pos: dict[int, tuple[float, float]] = field(default_factory=dict)
    group_op: Optional[str] = None
    pending_color: Optional[int] = None
    pending_x: Optional[float] = None
    cur_time_ms: int = 0
    last_attack_ms: Optional[int] = None
    same_time_instant: int = 0
    last_closed_arc: Optional[tuple[int, int]] = None
    last_tap: Optional[tuple[int, int]] = None
    arc_streak_start_ms: Optional[int] = None
    last_arc_end_ms: Optional[int] = None
    solo_arc_start_ms: Optional[int] = None
    last_solo_action_ms: Optional[int] = None
    recent_attack_times: list[int] = field(default_factory=list)
    recent_tap_times: list[int] = field(default_factory=list)
    last_distinct_attack_ms: Optional[int] = None
    consecutive_fast_steps: int = 0
    last_free_at: Optional[tuple[int, float]] = None
    last_closed_arc_pos: dict[int, tuple[int, int, int]] = field(default_factory=dict)
    pending_end_x_tid: Optional[int] = None
    last_instant_kind: Optional[str] = None
    last_instant_ms: Optional[int] = None
    same_lane_streak: int = 0
    open_arc_start_ms: dict[int, int] = field(default_factory=dict)
    open_arc_start_x: dict[int, float] = field(default_factory=dict)
    last_slam_ms: dict[int, int] = field(default_factory=dict)
    last_sustained_end_ms: dict[int, int] = field(default_factory=dict)
    last_hold_end_ms: Optional[int] = None
    prev_tid: int = -1
    prev2_tid: int = -1


class ArcaeaStateLogitsProcessor(LogitsProcessor):
    """Enforce per-color solid-arc & per-lane hold validity, 2-finger budget, and audio-energy pacing in O(1)/token."""

    def __init__(
        self,
        tokenizer: Tokenizer,
        *,
        tap_bias: float = 0.0,
        arctap_bias: float = 0.0,
        arc_bias: float = 0.0,
        dual_arc_bias: float = 0.35,
        curve_arc_bias: float = 0.30,
        max_arc_streak_ms: Optional[int] = None,
        same_color_cont_bias: float = 0.65,
        forbid_fast_jack_ms: int = 95,
        forbid_ground_arctap: bool = True,
        max_hold_ms: Optional[int] = 6000,
        enforce_two_finger: bool = True,
        initial_open_colors: Optional[set[int]] = None,
        initial_open_holds: Optional[dict[int, int]] = None,
        initial_arc_streak_ms: int = 0,
        window_energy_profile: Optional[np.ndarray] = None,
        energy_step_ms: int = 250,
        target_attack_nps: Optional[float] = None,
        target_rating: Optional[float] = None,
        beat_ms: Optional[float] = None,
        active_end_rel_ms: Optional[int] = None,
        forbid_void_arc_type: bool = True,
        cross_hand_bias: float = 0.0,
        jack_16th_bias: float = 0.0,
        sky_ground_alt_bias: float = 0.0,
        chord_bias: float = 0.0,
        hold_bias: float = 0.0,
        slam_bias: float = 0.0,
        oob_arc_bias: float = 0.0,
        trill_bias: float = 0.0,
        burst_cap_bonus: int = 0,
        frame_time_ms: float = 0.0,
        timeline: tuple = (),
        combo_pressure: float = 0.0,
    ) -> None:
        self.tokenizer = tokenizer
        self.tap_bias = float(tap_bias)
        self.arctap_bias = float(arctap_bias)
        self.arc_bias = float(arc_bias)
        self.dual_arc_bias = float(dual_arc_bias)
        self.curve_arc_bias = float(curve_arc_bias)
        self.max_arc_streak_ms = int(max_arc_streak_ms) if max_arc_streak_ms is not None and max_arc_streak_ms > 0 else None
        self.same_color_cont_bias = float(same_color_cont_bias)
        self.forbid_fast_jack_ms = max(0, int(forbid_fast_jack_ms))
        self.forbid_ground_arctap = bool(forbid_ground_arctap)
        self.max_hold_ms = int(max_hold_ms) if max_hold_ms is not None and max_hold_ms > 0 else None
        self.enforce_two_finger = bool(enforce_two_finger)
        self.initial_open_colors: set[int] = set(initial_open_colors) if initial_open_colors else set()
        self.initial_open_holds: dict[int, int] = dict(initial_open_holds) if initial_open_holds else {}
        self.initial_arc_streak_ms = max(0, int(initial_arc_streak_ms))
        self.window_energy_profile = window_energy_profile
        self.energy_step_ms = max(50, int(energy_step_ms))
        self.target_attack_nps = float(target_attack_nps) if target_attack_nps is not None and target_attack_nps > 0 else None
        self.target_rating = float(target_rating) if target_rating is not None else None
        self.beat_ms = float(beat_ms) if beat_ms is not None and beat_ms > 0 else None
        self.fast_16th_ms = fast_16th_threshold_ms(60000.0 / self.beat_ms) if self.beat_ms is not None else 85
        self.active_end_rel_ms = int(active_end_rel_ms) if active_end_rel_ms is not None else None
        self.forbid_void_arc_type = bool(forbid_void_arc_type)
        self.cross_hand_bias = float(cross_hand_bias)
        self.jack_16th_bias = float(jack_16th_bias)
        self.sky_ground_alt_bias = float(sky_ground_alt_bias)
        self.chord_bias = float(chord_bias)
        self.hold_bias = float(hold_bias)
        self.slam_bias = float(slam_bias)
        self.oob_arc_bias = float(oob_arc_bias)
        self.trill_bias = float(trill_bias)
        self.burst_cap_bonus = int(burst_cap_bonus)
        self.frame_time_ms = float(frame_time_ms)
        self.timeline = tuple(timeline) if timeline else ()
        self.combo_pressure = float(np.clip(combo_pressure, -0.75, 0.85))

        self.map_sos_id = tokenizer.context_sos.get(ContextType.MAP, tokenizer.sos_id)
        self.map_eos_id = tokenizer.context_eos.get(ContextType.MAP, tokenizer.eos_id)
        self.circle_id = tokenizer.event_start.get(EventType.CIRCLE)
        self.hold_start_id = tokenizer.event_start.get(EventType.HOLD_NOTE)
        self.hold_end_id = tokenizer.event_start.get(EventType.HOLD_NOTE_END)
        self.hold_sustain_id = tokenizer.event_start.get(EventType.HOLD_NOTE_SUSTAIN)
        self.arc_start_id = tokenizer.event_start.get(EventType.ARC_START)
        self.arc_end_id = tokenizer.event_start.get(EventType.ARC_END)
        self.arc_sustain_id = tokenizer.event_start.get(EventType.ARC_SUSTAIN)
        self.arctap_id = tokenizer.event_start.get(EventType.ARCTAP)

        self.col_start = tokenizer.event_start.get(EventType.MANIA_COLUMN)
        self.col_end = tokenizer.event_end.get(EventType.MANIA_COLUMN)
        self.col_min_val = (
            tokenizer.event_range[EventType.MANIA_COLUMN].min_value
            if EventType.MANIA_COLUMN in tokenizer.event_range
            else 0
        )

        self.color_start = tokenizer.event_start.get(EventType.ARC_COLOR)
        self.color_end = tokenizer.event_end.get(EventType.ARC_COLOR)
        self.type_start = tokenizer.event_start.get(EventType.ARC_TYPE)
        self.type_end = tokenizer.event_end.get(EventType.ARC_TYPE)
        self.x_start = tokenizer.event_start.get(EventType.ARC_X)
        self.x_end = tokenizer.event_end.get(EventType.ARC_X)
        self.y_start = tokenizer.event_start.get(EventType.ARC_Y)
        self.y_end = tokenizer.event_end.get(EventType.ARC_Y)
        self.easing_start = tokenizer.event_start.get(EventType.ARC_EASING)
        self.easing_end = tokenizer.event_end.get(EventType.ARC_EASING)

        arc_x_er = tokenizer.event_range.get(EventType.ARC_X)
        self.coord_scale = 20 if (arc_x_er is None or arc_x_er.max_value <= 60) else 100
        self.x_min_val = arc_x_er.min_value if arc_x_er is not None else -20
        self.y_min_val = (
            tokenizer.event_range[EventType.ARC_Y].min_value
            if EventType.ARC_Y in tokenizer.event_range
            else -4
        )
        self.y_sky_min_q = int(round(0.50 * self.coord_scale))

        self.ts_start = tokenizer.event_start[EventType.TIME_SHIFT]
        self.ts_end = tokenizer.event_end[EventType.TIME_SHIFT]
        self.ts_min_val = tokenizer.event_range[EventType.TIME_SHIFT].min_value
        self.snap_start = tokenizer.event_start.get(EventType.SNAPPING)
        self.snap_end = tokenizer.event_end.get(EventType.SNAPPING)

        self.reset_type_ids: set[int] = set()
        for et in (
            EventType.TIMINGGROUP_START,
            EventType.TIMINGGROUP_END,
        ):
            if et in tokenizer.event_start:
                self.reset_type_ids.update(range(tokenizer.event_start[et], tokenizer.event_end[et]))

        self._cached_states: Optional[list[_RowDecodeState]] = None
        self._cached_len: int = -1

    def _init_row_state(self) -> _RowDecodeState:
        has_open = bool(self.initial_open_colors)
        solo_start = 0 if (len(self.initial_open_colors) == 1 and not self.initial_open_holds) else None
        streak_start = (
            -self.initial_arc_streak_ms if has_open
            else (-self.initial_arc_streak_ms if self.initial_arc_streak_ms > 0 else None)
        )
        last_arc_end = 0 if (not has_open and self.initial_arc_streak_ms > 0) else None
        return _RowDecodeState(
            open_colors=set(self.initial_open_colors),
            open_holds=dict(self.initial_open_holds),
            arc_streak_start_ms=streak_start,
            last_arc_end_ms=last_arc_end,
            solo_arc_start_ms=solo_start,
        )

    def _advance_state(self, st: _RowDecodeState, tid: int) -> None:
        st.prev2_tid = st.prev_tid
        st.prev_tid = tid

        def _record_instant(is_tap: bool = False) -> None:
            if st.last_attack_ms is None or abs(st.cur_time_ms - st.last_attack_ms) > 10:
                st.last_attack_ms = st.cur_time_ms
                st.same_time_instant = 1
            else:
                st.same_time_instant += 1
            if st.last_distinct_attack_ms is None:
                st.last_distinct_attack_ms = st.cur_time_ms
                st.consecutive_fast_steps = 0
            else:
                dt_att = st.cur_time_ms - st.last_distinct_attack_ms
                if dt_att > 15:
                    if dt_att <= self.fast_16th_ms:
                        st.consecutive_fast_steps += 1
                    else:
                        st.consecutive_fast_steps = 0
                    st.last_distinct_attack_ms = st.cur_time_ms
            if len(st.open_colors) == 1 and not st.open_holds:
                st.last_solo_action_ms = st.cur_time_ms
            st.recent_attack_times.append(st.cur_time_ms)
            cutoff = st.cur_time_ms - 2500
            if st.recent_attack_times and st.recent_attack_times[0] < cutoff:
                st.recent_attack_times = [t for t in st.recent_attack_times if t >= cutoff]
            if is_tap:
                st.last_instant_kind = "G"
                st.last_instant_ms = st.cur_time_ms
                if not st.recent_tap_times or st.cur_time_ms > st.recent_tap_times[-1]:
                    st.recent_tap_times.append(st.cur_time_ms)
                    if len(st.recent_tap_times) > 6:
                        st.recent_tap_times = st.recent_tap_times[-6:]
            else:
                st.last_instant_kind = "S"
                st.last_instant_ms = st.cur_time_ms

        def _sync_solo_tracker() -> None:
            if len(st.open_colors) == 1 and not st.open_holds:
                if st.solo_arc_start_ms is None:
                    st.solo_arc_start_ms = st.cur_time_ms
            else:
                st.solo_arc_start_ms = None
                st.last_solo_action_ms = None
            if (len(st.open_colors) + len(st.open_holds)) != 1:
                st.last_free_at = None

        if self.ts_start <= tid < self.ts_end:
            st.cur_time_ms = (self.ts_min_val + tid - self.ts_start) * MILISECONDS_PER_STEP
            if st.last_attack_ms is not None and abs(st.cur_time_ms - st.last_attack_ms) > 10:
                st.last_attack_ms = None
                st.same_time_instant = 0
            if st.last_distinct_attack_ms is not None and (st.cur_time_ms - st.last_distinct_attack_ms) > (self.fast_16th_ms + 18):
                st.consecutive_fast_steps = 0
            if st.last_free_at is not None and (st.cur_time_ms - st.last_free_at[0]) > 220:
                st.last_free_at = None
            if not st.open_colors and st.last_arc_end_ms is not None and (st.cur_time_ms - st.last_arc_end_ms) > 450:
                st.arc_streak_start_ms = None
                st.last_arc_end_ms = None
            cutoff = st.cur_time_ms - 2500
            if st.recent_attack_times and st.recent_attack_times[0] < cutoff:
                st.recent_attack_times = [t for t in st.recent_attack_times if t >= cutoff]
            st.group_op = None
            st.pending_color = None
            st.pending_x = None
            st.pending_end_x_tid = None
        elif self.arc_start_id is not None and tid == self.arc_start_id:
            st.group_op = "arc_start"
            st.pending_color = None
            st.pending_x = None
            st.pending_end_x_tid = None
        elif self.arc_end_id is not None and tid == self.arc_end_id:
            st.group_op = "arc_end"
            st.pending_color = None
            st.pending_x = None
            st.pending_end_x_tid = None
        elif self.arc_sustain_id is not None and tid == self.arc_sustain_id:
            st.group_op = "arc_sustain"
            st.pending_color = None
            st.pending_x = None
        elif self.arctap_id is not None and tid == self.arctap_id:
            st.group_op = "arctap"
            st.pending_color = None
            st.pending_x = None
            _record_instant(is_tap=False)
        elif self.circle_id is not None and tid == self.circle_id:
            st.group_op = "circle"
            st.pending_color = None
            st.pending_x = None
            _record_instant(is_tap=True)
        elif self.hold_start_id is not None and tid == self.hold_start_id:
            st.group_op = "hold_start"
            st.pending_color = None
            st.pending_x = None
        elif self.hold_end_id is not None and tid == self.hold_end_id:
            st.group_op = "hold_end"
            st.pending_color = None
            st.pending_x = None
        elif self.hold_sustain_id is not None and tid == self.hold_sustain_id:
            st.group_op = "hold_sustain"
            st.pending_color = None
            st.pending_x = None
        elif tid in self.reset_type_ids:
            st.group_op = None
            st.pending_color = None
            st.pending_x = None
        elif self.col_start is not None and self.col_start <= tid < self.col_end:
            lane = self.col_min_val + (tid - self.col_start)
            if st.group_op == "hold_start":
                st.open_holds[lane] = st.cur_time_ms
                _sync_solo_tracker()
            elif st.group_op == "hold_end":
                st.open_holds.pop(lane, None)
                st.last_hold_end_ms = st.cur_time_ms
                _sync_solo_tracker()
            elif st.group_op == "circle":
                if st.last_tap is not None and st.last_tap[0] == lane and 15 < (st.cur_time_ms - st.last_tap[1]) <= 115:
                    st.same_lane_streak += 1
                elif st.last_tap is None or (st.cur_time_ms - st.last_tap[1]) > 15:
                    st.same_lane_streak = 1
                st.last_tap = (lane, st.cur_time_ms)
            st.group_op = None
            st.pending_color = None
            st.pending_x = None
        elif self.color_start is not None and self.color_start <= tid < self.color_end:
            c = tid - self.color_start
            if st.group_op == "arc_start":
                if not st.open_colors:
                    if st.last_arc_end_ms is None or (st.cur_time_ms - st.last_arc_end_ms) > 450:
                        st.arc_streak_start_ms = st.cur_time_ms
                st.open_colors.add(c)
                st.open_arc_start_ms[c] = st.cur_time_ms
                st.pending_color = c
                st.pending_x = None
                _sync_solo_tracker()
            elif st.group_op == "arc_sustain":
                st.pending_color = c
                st.pending_x = None
            elif st.group_op == "arc_end":
                had_single = len(st.open_colors) == 1 and c in st.open_colors
                st.open_colors.discard(c)
                st.open_arc_pos.pop(c, None)
                st.pending_color = c
                st.pending_x = None
                if not st.open_colors:
                    st.last_arc_end_ms = st.cur_time_ms
                if had_single and c in (0, 1):
                    if st.last_closed_arc is not None and abs(st.cur_time_ms - st.last_closed_arc[1]) <= 15 and st.last_closed_arc[0] != c:
                        st.last_closed_arc = None
                    else:
                        st.last_closed_arc = (c, st.cur_time_ms)
                else:
                    st.last_closed_arc = None
                _sync_solo_tracker()
        elif self.x_start is not None and self.x_start <= tid < self.x_end:
            if st.group_op in ("arc_start", "arc_sustain") and st.pending_color is not None:
                xv = (self.x_min_val + tid - self.x_start) / float(self.coord_scale)
                st.pending_x = xv
                if st.group_op == "arc_start":
                    st.open_arc_start_x[st.pending_color] = xv
            elif st.group_op == "arc_end":
                st.pending_end_x_tid = tid
            elif st.group_op == "arctap" and (len(st.open_colors) + len(st.open_holds)) == 1:
                st.last_free_at = (st.cur_time_ms, (self.x_min_val + tid - self.x_start) / float(self.coord_scale))
        elif self.y_start is not None and self.y_start <= tid < self.y_end:
            if st.group_op in ("arc_start", "arc_sustain") and st.pending_color is not None and st.pending_x is not None:
                yv = (self.y_min_val + tid - self.y_start) / float(self.coord_scale)
                st.open_arc_pos[st.pending_color] = (st.pending_x, yv)
            elif st.group_op == "arc_end" and st.pending_color is not None and st.pending_end_x_tid is not None:
                st.last_closed_arc_pos[st.pending_color] = (st.cur_time_ms, st.pending_end_x_tid, tid)
                st_ms_closed = st.open_arc_start_ms.pop(st.pending_color, None)
                st.open_arc_start_x.pop(st.pending_color, None)
                if st_ms_closed is not None and st.cur_time_ms <= st_ms_closed:
                    st.last_slam_ms[st.pending_color] = st.cur_time_ms
                else:
                    st.last_sustained_end_ms[st.pending_color] = st.cur_time_ms
            if st.group_op in ("arctap", "arc_end", "arc_sustain"):
                st.group_op = None
                st.pending_color = None
                st.pending_x = None
                st.pending_end_x_tid = None
        elif self.type_start is not None and self.type_start <= tid < self.type_end:
            t_val = tid - self.type_start
            if st.group_op == "arc_start" and st.pending_color is not None and t_val != 0:
                st.open_colors.discard(st.pending_color)
                st.open_arc_pos.pop(st.pending_color, None)
                st.open_arc_start_ms.pop(st.pending_color, None)
                st.open_arc_start_x.pop(st.pending_color, None)
                _sync_solo_tracker()
            st.group_op = None
            st.pending_color = None
            st.pending_x = None

    def _scan_state_obj(self, seq_ids: list[int]) -> _RowDecodeState:
        start_idx = 0
        for idx in range(len(seq_ids) - 1, -1, -1):
            if seq_ids[idx] == self.map_sos_id:
                start_idx = idx + 1
                break

        st = self._init_row_state()
        for idx in range(start_idx, len(seq_ids)):
            self._advance_state(st, seq_ids[idx])
        if start_idx > 0 and len(seq_ids) == start_idx:
            st.prev_tid = seq_ids[-1]
            st.prev2_tid = seq_ids[-2] if len(seq_ids) >= 2 else -1
        elif len(seq_ids) == 1:
            st.prev_tid = seq_ids[0]
            st.prev2_tid = -1
        return st

    def _scan_state(
        self, seq_ids: list[int]
    ) -> tuple[
        set[int],
        dict[int, int],
        Optional[str],
        int,
        Optional[int],
        int,
        Optional[tuple[int, int]],
        Optional[tuple[int, int]],
        dict[int, tuple[float, float]],
        int,
    ]:
        st = self._scan_state_obj(seq_ids)
        arc_streak_ms = 0
        if st.arc_streak_start_ms is not None:
            if st.open_colors or (st.last_arc_end_ms is not None and (st.cur_time_ms - st.last_arc_end_ms) <= 450):
                arc_streak_ms = max(0, st.cur_time_ms - st.arc_streak_start_ms)
        return (
            st.open_colors,
            st.open_holds,
            st.group_op,
            st.cur_time_ms,
            st.last_attack_ms,
            st.same_time_instant,
            st.last_closed_arc,
            st.last_tap,
            st.open_arc_pos,
            arc_streak_ms,
        )

    def _energy_at(self, t_ms: int) -> float:
        if self.window_energy_profile is None or len(self.window_energy_profile) == 0:
            return 0.5
        idx = min(len(self.window_energy_profile) - 1, max(0, int(t_ms // self.energy_step_ms)))
        return float(self.window_energy_profile[idx])

    def _segment_at(self, rel_time_ms: int):
        if not self.timeline:
            return None
        abs_ms = self.frame_time_ms + float(rel_time_ms)
        for seg in self.timeline:
            if seg.start_ms <= abs_ms < seg.end_ms:
                return seg
        return None

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if self.arc_start_id is None or self.arc_end_id is None or self.color_start is None:
            return scores

        processed = scores.clone()
        batch_size, seq_len = input_ids.shape
        if seq_len == 0:
            return processed

        new_note_ids = [self.circle_id, self.arctap_id, self.hold_start_id, self.arc_start_id]

        # O(1) incremental state transition during autoregressive decode (zero prefix rescan)
        use_inc = False
        tail_vals: Optional[list[list[int]]] = None
        if (
            self._cached_states is not None
            and len(self._cached_states) == batch_size
            and seq_len == self._cached_len + 1
            and seq_len >= 2
        ):
            tail_w = min(3, seq_len)
            tail_vals = input_ids[:, -tail_w:].cpu().tolist()
            if tail_w == 3:
                use_inc = all(
                    tail_vals[b][0] == self._cached_states[b].prev2_tid
                    and tail_vals[b][1] == self._cached_states[b].prev_tid
                    for b in range(batch_size)
                )
            else:
                use_inc = all(tail_vals[b][0] == self._cached_states[b].prev_tid for b in range(batch_size))

        if use_inc and tail_vals is not None:
            states = self._cached_states
            assert states is not None
            for b in range(batch_size):
                new_tid = int(tail_vals[b][-1])
                if new_tid == self.map_sos_id:
                    states[b] = self._init_row_state()
                    states[b].prev_tid = new_tid
                    states[b].prev2_tid = int(tail_vals[b][-2])
                else:
                    self._advance_state(states[b], new_tid)
        else:
            if batch_size > 1 and bool(torch.equal(input_ids, input_ids[:1].expand_as(input_ids))):
                row0 = input_ids[0].cpu().tolist()
                st0 = self._scan_state_obj(row0)
                states = [st0] + [copy.deepcopy(st0) for _ in range(batch_size - 1)]
            else:
                all_rows = input_ids.cpu().tolist()
                states = [self._scan_state_obj(r) for r in all_rows]
            self._cached_states = states
        self._cached_len = seq_len

        for b in range(batch_size):
            st = states[b]
            last_tid = st.prev_tid
            open_colors = st.open_colors
            open_holds = st.open_holds
            group_op = st.group_op
            cur_time_ms = st.cur_time_ms
            last_attack_ms = st.last_attack_ms
            same_time_instant = st.same_time_instant
            last_closed_arc = st.last_closed_arc
            last_tap = st.last_tap
            open_arc_pos = st.open_arc_pos

            arc_streak_ms = 0
            if st.arc_streak_start_ms is not None:
                if open_colors or (st.last_arc_end_ms is not None and (cur_time_ms - st.last_arc_end_ms) <= 450):
                    arc_streak_ms = max(0, cur_time_ms - st.arc_streak_start_ms)

            solo_arc_idle_ms = 0
            if len(open_colors) == 1 and not open_holds and st.solo_arc_start_ms is not None:
                idle_ref = st.solo_arc_start_ms if st.last_solo_action_ms is None else max(st.solo_arc_start_ms, st.last_solo_action_ms)
                solo_arc_idle_ms = max(0, cur_time_ms - idle_ref)

            cur_energy = self._energy_at(cur_time_ms)
            seg = self._segment_at(cur_time_ms)
            if seg is not None:
                eff_tap_bias = float(seg.tap_bias)
                eff_arctap_bias = float(seg.arctap_bias)
                eff_arc_bias = float(seg.arc_bias)
                eff_dual_arc_bias = float(seg.dual_arc_bias)
                eff_curve_arc_bias = float(seg.curve_arc_bias)
                eff_max_arc_streak_ms = seg.max_arc_streak_ms
                eff_forbid_fast_jack_ms = int(seg.forbid_fast_jack_ms)
                eff_cross_hand_bias = float(seg.cross_hand_bias)
                eff_jack_16th_bias = float(seg.jack_16th_bias)
                eff_sky_ground_alt_bias = float(seg.sky_ground_alt_bias)
                eff_chord_bias = float(seg.chord_bias)
                eff_hold_bias = float(seg.hold_bias)
                eff_slam_bias = float(seg.slam_bias)
                eff_oob_arc_bias = float(seg.oob_arc_bias)
                eff_trill_bias = float(seg.trill_bias)
                eff_burst_cap_bonus = int(seg.burst_cap_bonus)
                eff_target_atk_nps = (
                    self.target_attack_nps * float(seg.density_scale)
                    if self.target_attack_nps is not None
                    else None
                )
            else:
                eff_tap_bias = self.tap_bias
                eff_arctap_bias = self.arctap_bias
                eff_arc_bias = self.arc_bias
                eff_dual_arc_bias = self.dual_arc_bias
                eff_curve_arc_bias = self.curve_arc_bias
                eff_max_arc_streak_ms = self.max_arc_streak_ms
                eff_forbid_fast_jack_ms = self.forbid_fast_jack_ms
                eff_cross_hand_bias = self.cross_hand_bias
                eff_jack_16th_bias = self.jack_16th_bias
                eff_sky_ground_alt_bias = self.sky_ground_alt_bias
                eff_chord_bias = self.chord_bias
                eff_hold_bias = self.hold_bias
                eff_slam_bias = self.slam_bias
                eff_oob_arc_bias = self.oob_arc_bias
                eff_trill_bias = self.trill_bias
                eff_burst_cap_bonus = self.burst_cap_bonus
                eff_target_atk_nps = self.target_attack_nps

            # Closed-loop combo pressure gently nudges attack rate & burst ceiling across windows to hit target_combo
            if self.combo_pressure != 0.0:
                if self.combo_pressure > 0.08:
                    eff_tap_bias += 0.45 * self.combo_pressure
                    eff_arctap_bias += 0.30 * self.combo_pressure
                    eff_burst_cap_bonus += int(round(6.0 * self.combo_pressure))
                elif self.combo_pressure < -0.08:
                    eff_tap_bias += 0.40 * self.combo_pressure
                    eff_arctap_bias += 0.25 * self.combo_pressure

            if last_tid == self.arc_start_id:
                allowed = [self.color_start + c for c in (0, 1) if c not in open_colors and self.color_start + c < self.color_end]
                if allowed:
                    disallowed = [tid for tid in range(self.color_start, self.color_end) if tid not in allowed]
                    _safe_mask_tokens(processed[b], disallowed, check_ids=allowed)

                # Same-color continuation bias (relaxed during high-energy fatigue or right after a 0-ms slam)
                allow_cont = not (cur_energy >= 0.60 and arc_streak_ms >= 3500)
                if (
                    allow_cont
                    and not open_colors
                    and self.same_color_cont_bias != 0.0
                    and last_closed_arc is not None
                    and 0 <= (cur_time_ms - last_closed_arc[1]) <= 65
                ):
                    last_sl = st.last_slam_ms.get(last_closed_arc[0])
                    just_slammed = last_sl is not None and 0 <= (cur_time_ms - last_sl) <= 40
                    if not just_slammed:
                        cont_tid = self.color_start + last_closed_arc[0]
                        if self.color_start <= cont_tid < self.color_end:
                            processed[b, cont_tid] += self.same_color_cont_bias

                # Sightread color hint: when starting a single arc chorded with a tap, place BLUE left & RED right
                if not open_colors and last_tap is not None and abs(cur_time_ms - last_tap[1]) <= 15:
                    hint_col = 1 if last_tap[0] in (1, 2) else 0
                    hint_tid = self.color_start + hint_col
                    if self.color_start <= hint_tid < self.color_end:
                        processed[b, hint_tid] += 0.45
            elif last_tid == self.arc_end_id or (self.arc_sustain_id is not None and last_tid == self.arc_sustain_id):
                if open_colors:
                    cand_colors = list(open_colors)
                    if last_tid == self.arc_end_id:
                        non_spam_colors = [
                            c
                            for c in cand_colors
                            if not (
                                cur_time_ms <= st.open_arc_start_ms.get(c, -1)
                                and c in st.last_slam_ms
                                and 0 <= (cur_time_ms - st.last_slam_ms[c]) <= 40
                            )
                        ]
                        if non_spam_colors:
                            cand_colors = non_spam_colors
                    open_ids = [self.color_start + c for c in cand_colors if self.color_start + c < self.color_end]
                    if open_ids:
                        disallowed = [tid for tid in range(self.color_start, self.color_end) if tid not in open_ids]
                        _safe_mask_tokens(processed[b], disallowed, check_ids=open_ids)
            elif (
                self.col_start is not None
                and self.hold_start_id is not None
                and last_tid == self.hold_start_id
            ):
                if open_holds:
                    busy_ids = [
                        self.col_start + (ln - self.col_min_val)
                        for ln in open_holds
                        if self.col_start <= self.col_start + (ln - self.col_min_val) < self.col_end
                    ]
                    free_ids = [tid for tid in range(self.col_start, self.col_end) if tid not in busy_ids]
                    if free_ids and busy_ids:
                        _safe_mask_tokens(processed[b], busy_ids, check_ids=free_ids)
            elif (
                self.col_start is not None
                and (
                    (self.hold_end_id is not None and last_tid == self.hold_end_id)
                    or (self.hold_sustain_id is not None and last_tid == self.hold_sustain_id)
                )
            ):
                if open_holds:
                    open_col_ids = [
                        self.col_start + (ln - self.col_min_val)
                        for ln in open_holds
                        if self.col_start <= self.col_start + (ln - self.col_min_val) < self.col_end
                    ]
                    if open_col_ids:
                        disallowed = [tid for tid in range(self.col_start, self.col_end) if tid not in open_col_ids]
                        _safe_mask_tokens(processed[b], disallowed, check_ids=open_col_ids)
                        if self.hold_end_id is not None and last_tid == self.hold_end_id and self.max_hold_ms is not None:
                            warn_ms = max(500, self.max_hold_ms - 1500)
                            for ln, start_t in open_holds.items():
                                if (cur_time_ms - start_t) >= warn_ms:
                                    cid = self.col_start + (ln - self.col_min_val)
                                    if cid in open_col_ids:
                                        processed[b, cid] += 4.0
            elif (
                self.col_start is not None
                and self.circle_id is not None
                and last_tid == self.circle_id
            ):
                blocked_lanes = set(open_holds.keys())
                if (
                    eff_forbid_fast_jack_ms > 0
                    and last_tap is not None
                    and 15 < (cur_time_ms - last_tap[1]) <= eff_forbid_fast_jack_ms
                ):
                    blocked_lanes.add(last_tap[0])
                elif (
                    eff_jack_16th_bias > 0.0
                    and last_tap is not None
                    and 15 < (cur_time_ms - last_tap[1]) <= 115
                    and st.same_lane_streak >= 3
                ):
                    # Cap 16th-note stacks at 3 consecutive hits so they remain playable Arcaea bursts
                    blocked_lanes.add(last_tap[0])
                if len(open_colors) == 1:
                    only_c = next(iter(open_colors))
                    if only_c in open_arc_pos:
                        ax, ay = open_arc_pos[only_c]
                        if ay <= 0.45:
                            for ln in (1, 2, 3, 4):
                                if abs(((ln - 1.5) * 0.50) - ax) <= 0.26:
                                    blocked_lanes.add(ln)
                if blocked_lanes:
                    busy_ids = [
                        self.col_start + (ln - self.col_min_val)
                        for ln in blocked_lanes
                        if self.col_start <= self.col_start + (ln - self.col_min_val) < self.col_end
                    ]
                    free_ids = [tid for tid in range(self.col_start, self.col_end) if tid not in busy_ids]
                    if free_ids and busy_ids:
                        _safe_mask_tokens(processed[b], busy_ids, check_ids=free_ids)
                # Pattern biases on tap lane selection (16th stacks or alternating trills)
                if last_tap is not None and 15 < (cur_time_ms - last_tap[1]) <= 115:
                    if eff_jack_16th_bias > 0.0 and st.same_lane_streak < 3 and last_tap[0] not in blocked_lanes:
                        j_tid = self.col_start + (last_tap[0] - self.col_min_val)
                        if self.col_start <= j_tid < self.col_end:
                            processed[b, j_tid] += eff_jack_16th_bias
                    if eff_trill_bias > 0.0:
                        opp_lanes = (3, 4) if last_tap[0] in (1, 2) else (1, 2)
                        for ln in opp_lanes:
                            if ln not in blocked_lanes:
                                o_tid = self.col_start + (ln - self.col_min_val)
                                if self.col_start <= o_tid < self.col_end:
                                    processed[b, o_tid] += eff_trill_bias
            elif (
                self.arctap_id is not None
                and last_tid == self.arctap_id
                and self.x_start is not None
                and (len(open_colors) + len(open_holds)) == 1
                and st.last_free_at is not None
                and 15 < (cur_time_ms - st.last_free_at[0]) <= 185
            ):
                prev_at_x = st.last_free_at[1]
                for x_tid in range(self.x_start, self.x_end):
                    xv = (self.x_min_val + x_tid - self.x_start) / float(self.coord_scale)
                    if abs(xv - prev_at_x) > 0.50:
                        processed[b, x_tid] -= 3.0
            elif (
                self.forbid_ground_arctap
                and group_op == "arctap"
                and self.x_start is not None
                and self.y_start is not None
                and self.x_start <= last_tid < self.x_end
            ):
                sky_ids = [
                    tid
                    for tid in range(self.y_start, self.y_end)
                    if (self.y_min_val + tid - self.y_start) >= self.y_sky_min_q
                ]
                if sky_ids:
                    ground_ids = [
                        tid
                        for tid in range(self.y_start, self.y_end)
                        if (self.y_min_val + tid - self.y_start) < self.y_sky_min_q
                    ]
                    _safe_mask_tokens(processed[b], ground_ids, check_ids=sky_ids)
            elif (
                group_op == "arc_start"
                and st.pending_color is not None
                and self.x_start is not None
                and self.y_start is not None
                and self.color_start <= last_tid < self.color_end
            ):
                cont_applied = False
                if st.pending_color in st.last_closed_arc_pos:
                    end_t, end_x_tid, _ = st.last_closed_arc_pos[st.pending_color]
                    if 0 <= (cur_time_ms - end_t) <= 25:
                        if self.x_start <= end_x_tid < self.x_end:
                            processed[b, end_x_tid] += 5.5
                        for adj in (end_x_tid - 1, end_x_tid + 1):
                            if self.x_start <= adj < self.x_end:
                                processed[b, adj] += 1.5
                        cont_applied = True
                if not cont_applied and st.pending_color in (0, 1):
                    other_c = 1 - st.pending_color
                    if eff_cross_hand_bias > 0.0:
                        # Cross-hand pattern mode: encourage BLUE starting right / RED starting left
                        if len(open_colors) >= 2 and other_c in open_arc_pos:
                            ox = open_arc_pos[other_c][0]
                            for x_tid in range(self.x_start, self.x_end):
                                xv = (self.x_min_val + x_tid - self.x_start) / float(self.coord_scale)
                                if (st.pending_color == 0 and xv >= ox + 0.10) or (st.pending_color == 1 and xv <= ox - 0.10):
                                    processed[b, x_tid] += eff_cross_hand_bias
                        elif len(open_colors) == 1:
                            for x_tid in range(self.x_start, self.x_end):
                                xv = (self.x_min_val + x_tid - self.x_start) / float(self.coord_scale)
                                if (st.pending_color == 0 and xv >= 0.65) or (st.pending_color == 1 and xv <= 0.35):
                                    processed[b, x_tid] += eff_cross_hand_bias
                    elif len(open_colors) >= 2 and other_c in open_arc_pos:
                        ox = open_arc_pos[other_c][0]
                        for x_tid in range(self.x_start, self.x_end):
                            xv = (self.x_min_val + x_tid - self.x_start) / float(self.coord_scale)
                            if (st.pending_color == 0 and xv <= ox) or (st.pending_color == 1 and xv >= ox):
                                processed[b, x_tid] += 0.55
                    elif len(open_colors) == 1:
                        for x_tid in range(self.x_start, self.x_end):
                            xv = (self.x_min_val + x_tid - self.x_start) / float(self.coord_scale)
                            if (st.pending_color == 0 and xv <= 0.50) or (st.pending_color == 1 and xv >= 0.50):
                                processed[b, x_tid] += 0.35
                if not cont_applied and eff_oob_arc_bias > 0.0:
                    for x_tid in range(self.x_start, self.x_end):
                        xv = (self.x_min_val + x_tid - self.x_start) / float(self.coord_scale)
                        if (-0.26 <= xv < 0.0) or (1.0 < xv <= 1.26):
                            processed[b, x_tid] += eff_oob_arc_bias
            elif (
                group_op == "arc_end"
                and st.pending_color is not None
                and self.x_start is not None
                and self.color_start <= last_tid < self.color_end
                and (eff_slam_bias > 0.0 or eff_cross_hand_bias > 0.0 or eff_oob_arc_bias > 0.0)
            ):
                sx = st.open_arc_start_x.get(st.pending_color)
                st_ms = st.open_arc_start_ms.get(st.pending_color)
                is_fast_end = st_ms is not None and (cur_time_ms - st_ms) <= 180
                for x_tid in range(self.x_start, self.x_end):
                    xv = (self.x_min_val + x_tid - self.x_start) / float(self.coord_scale)
                    if eff_slam_bias > 0.0 and is_fast_end and sx is not None and abs(xv - sx) >= 0.50:
                        processed[b, x_tid] += eff_slam_bias
                    if eff_cross_hand_bias > 0.0 and st.pending_color in (0, 1):
                        if (st.pending_color == 0 and xv >= 0.65) or (st.pending_color == 1 and xv <= 0.35):
                            processed[b, x_tid] += 0.70 * eff_cross_hand_bias
                    if eff_oob_arc_bias > 0.0 and ((-0.26 <= xv < 0.0) or (1.0 < xv <= 1.26)):
                        processed[b, x_tid] += eff_oob_arc_bias
            elif (
                group_op == "arc_start"
                and st.pending_color is not None
                and self.x_start is not None
                and self.y_start is not None
                and self.x_start <= last_tid < self.x_end
            ):
                cont_y_applied = False
                if st.pending_color in st.last_closed_arc_pos:
                    end_t, _, end_y_tid = st.last_closed_arc_pos[st.pending_color]
                    if 0 <= (cur_time_ms - end_t) <= 25 and self.y_start <= end_y_tid < self.y_end:
                        processed[b, end_y_tid] += 5.5
                        cont_y_applied = True
                if not cont_y_applied and st.last_hold_end_ms is not None and 0 <= (cur_time_ms - st.last_hold_end_ms) <= 75:
                    for y_tid in range(self.y_start, self.y_end):
                        yv = (self.y_min_val + y_tid - self.y_start) / float(self.coord_scale)
                        if yv >= 0.55:
                            processed[b, y_tid] -= 2.0
            elif (
                eff_curve_arc_bias != 0.0
                and group_op == "arc_start"
                and self.y_start is not None
                and self.easing_start is not None
                and self.y_start <= last_tid < self.y_end
            ):
                processed[b, self.easing_start + 1 : self.easing_end] += eff_curve_arc_bias
            elif (
                self.forbid_void_arc_type
                and group_op == "arc_start"
                and self.easing_start is not None
                and self.type_start is not None
                and self.easing_start <= last_tid < self.easing_end
            ):
                # Prevent stray empty void/designant traces (ARC_TYPE != 0); ArcTaps emit via ARCTAP tokens
                solid_type_id = self.type_start
                bad_type_ids = [tid for tid in range(self.type_start, self.type_end) if tid != solid_type_id]
                if bad_type_ids:
                    _safe_mask_tokens(processed[b], bad_type_ids, check_ids=[solid_type_id])
            else:
                if not open_colors:
                    _safe_mask_tokens(processed[b], [self.arc_end_id, self.arc_sustain_id])
                else:
                    # Prevent runaway 0-ms slam loops (e.g. 2+ chained 0-ms slams within <=40ms at same/near timestamp)
                    closable_now = [
                        c
                        for c in open_colors
                        if not (
                            cur_time_ms <= st.open_arc_start_ms.get(c, -1)
                            and c in st.last_slam_ms
                            and 0 <= (cur_time_ms - st.last_slam_ms[c]) <= 40
                        )
                    ]
                    if not closable_now:
                        _safe_mask_tokens(processed[b], [self.arc_end_id])
                    elif all(
                        cur_time_ms <= st.open_arc_start_ms.get(c, -1)
                        and (c not in st.last_sustained_end_ms or (cur_time_ms - st.last_sustained_end_ms[c]) > 25)
                        for c in closable_now
                    ):
                        # Discourage floating 0-ms slams not attached to a preceding same-color sustained arc
                        processed[b, self.arc_end_id] -= 2.5
                if not open_holds:
                    _safe_mask_tokens(processed[b], [self.hold_end_id, self.hold_sustain_id])

                both_open = {0, 1}.issubset(open_colors)
                if both_open:
                    _safe_mask_tokens(processed[b], [self.arc_start_id])

                sustained_count = len(open_colors) + len(open_holds)
                instant_active = (
                    same_time_instant
                    if (last_attack_ms is not None and abs(cur_time_ms - last_attack_ms) <= 10)
                    else 0
                )
                used_fingers = sustained_count + instant_active

                overdue_hard = False
                overdue_soft = False
                if self.max_hold_ms is not None and open_holds:
                    max_age = max(cur_time_ms - start_t for start_t in open_holds.values())
                    overdue_hard = max_age >= self.max_hold_ms
                    overdue_soft = max_age >= max(500, self.max_hold_ms - 1500)

                if (self.enforce_two_finger and used_fingers >= 2) or overdue_hard:
                    _safe_mask_tokens(processed[b], new_note_ids)

                is_type_slot = (self.ts_start <= last_tid < self.ts_end) or (
                    self.snap_start is not None and self.snap_start <= last_tid < self.snap_end
                )
                local_atk_nps = (len(st.recent_attack_times) / 2.5) if cur_time_ms >= 2000 else None

                # Silence-tail gate: cleanly close open holds/arcs and end generation past active audio end
                if self.active_end_rel_ms is not None and cur_time_ms >= self.active_end_rel_ms:
                    if open_colors or open_holds:
                        if open_colors and self.arc_end_id is not None:
                            processed[b, self.arc_end_id] += 4.0
                        if open_holds and self.hold_end_id is not None:
                            processed[b, self.hold_end_id] += 4.0
                        for nid in new_note_ids:
                            if nid is not None:
                                processed[b, nid] -= 3.0
                    elif is_type_slot or group_op is None:
                        processed[b, self.map_eos_id] += 5.0
                        if self.tokenizer.eos_id != self.map_eos_id:
                            processed[b, self.tokenizer.eos_id] += 5.0
                        for nid in new_note_ids:
                            if nid is not None:
                                processed[b, nid] -= 4.0

                if is_type_slot:
                    if overdue_hard and self.hold_end_id is not None:
                        processed[b, self.hold_end_id] += 6.0
                    elif overdue_soft and self.hold_end_id is not None:
                        processed[b, self.hold_end_id] += 2.0

                    if eff_tap_bias != 0.0 and self.circle_id is not None:
                        processed[b, self.circle_id] += eff_tap_bias
                    if eff_arctap_bias != 0.0 and self.arctap_id is not None:
                        processed[b, self.arctap_id] += eff_arctap_bias
                    if eff_arc_bias != 0.0 and not both_open:
                        processed[b, self.arc_start_id] += eff_arc_bias
                    if st.last_hold_end_ms is not None and 0 <= (cur_time_ms - st.last_hold_end_ms) <= 75 and not both_open:
                        processed[b, self.arc_start_id] -= 1.8
                    if eff_hold_bias != 0.0 and self.hold_start_id is not None and sustained_count < 2:
                        processed[b, self.hold_start_id] += eff_hold_bias

                    # Pattern biases at type slot: sky-ground alternation & 2-finger chords
                    if (
                        eff_sky_ground_alt_bias > 0.0
                        and st.last_instant_ms is not None
                        and 15 < (cur_time_ms - st.last_instant_ms) <= 210
                    ):
                        if st.last_instant_kind == "G" and self.arctap_id is not None:
                            processed[b, self.arctap_id] += eff_sky_ground_alt_bias
                        elif st.last_instant_kind == "S" and self.circle_id is not None:
                            processed[b, self.circle_id] += eff_sky_ground_alt_bias
                    if eff_chord_bias > 0.0 and used_fingers == 1 and instant_active == 1:
                        if self.circle_id is not None:
                            processed[b, self.circle_id] += eff_chord_bias
                        if self.arctap_id is not None:
                            processed[b, self.arctap_id] += eff_chord_bias

                    can_dual_arc = (
                        eff_dual_arc_bias != 0.0
                        and len(open_colors) == 1
                        and (not self.enforce_two_finger or (len(open_holds) == 0 and instant_active == 0))
                    )
                    if can_dual_arc:
                        processed[b, self.arc_start_id] += eff_dual_arc_bias

                    # Energy-adaptive arc-fatigue: break solo-arc dullness sooner during energetic sections
                    eff_max_streak = eff_max_arc_streak_ms
                    if eff_max_streak is not None and cur_energy >= 0.60:
                        eff_max_streak = max(3500, int(round(0.55 * eff_max_streak)))
                    if eff_max_streak is not None and not open_colors and arc_streak_ms >= eff_max_streak:
                        processed[b, self.arc_start_id] -= 0.70
                        if self.circle_id is not None:
                            processed[b, self.circle_id] += 0.50
                        if self.arctap_id is not None:
                            processed[b, self.arctap_id] += 0.30

                    # Solo-arc free-hand wake-up: if holding 1 arc alone with nothing for the other hand, wake it up
                    idle_thresh = 900 if cur_energy >= 0.60 else 1500
                    if len(open_colors) == 1 and not open_holds and solo_arc_idle_ms >= idle_thresh:
                        if self.circle_id is not None:
                            processed[b, self.circle_id] += 0.35
                        if self.arctap_id is not None:
                            processed[b, self.arctap_id] += 0.30
                        if not self.enforce_two_finger or instant_active == 0:
                            processed[b, self.arc_start_id] += 0.30

                    # Audio-energy chorus density floor & quarter-note monotony breaker
                    if self.window_energy_profile is not None and eff_target_atk_nps is not None:
                        if (
                            local_atk_nps is not None
                            and cur_energy >= 0.60
                            and local_atk_nps < 0.50 * eff_target_atk_nps
                            and len(open_colors) < 2
                        ):
                            if self.circle_id is not None:
                                processed[b, self.circle_id] += 0.40
                            if self.arctap_id is not None:
                                processed[b, self.arctap_id] += 0.30
                            if not open_colors:
                                processed[b, self.arc_start_id] -= 0.35

                        if (
                            self.beat_ms is not None
                            and cur_energy >= 0.60
                            and not open_colors
                            and len(st.recent_tap_times) >= 4
                            and all(
                                (st.recent_tap_times[-m] - st.recent_tap_times[-m - 1]) >= 0.88 * self.beat_ms
                                for m in (1, 2, 3)
                            )
                        ):
                            if self.arctap_id is not None:
                                processed[b, self.arctap_id] += 0.35
                            processed[b, self.arc_start_id] += 0.25

                        is_hi11_t = self.target_rating is not None and self.target_rating >= 11.0
                        cp_boost = max(0.0, self.combo_pressure)
                        cp_trim = max(0.0, -self.combo_pressure)
                        ceil_type_mult = (
                            (1.70 if cur_energy >= 0.65 else 1.45)
                            if is_hi11_t
                            else (1.35 if cur_energy >= 0.65 else 1.15)
                        )
                        ceil_type_mult = max(0.85, ceil_type_mult + 0.35 * cp_boost - 0.25 * cp_trim)
                        if (
                            (is_hi11_t or cp_boost >= 0.15)
                            and local_atk_nps is not None
                            and cur_energy >= 0.35
                            and local_atk_nps < (0.78 + 0.12 * cp_boost) * eff_target_atk_nps
                            and len(open_colors) < 2
                        ):
                            if self.circle_id is not None:
                                processed[b, self.circle_id] += 0.40 + 0.35 * cp_boost
                            if self.arctap_id is not None:
                                processed[b, self.arctap_id] += 0.40 + 0.25 * cp_boost
                        elif local_atk_nps is not None and local_atk_nps > ceil_type_mult * eff_target_atk_nps:
                            if self.circle_id is not None:
                                processed[b, self.circle_id] -= 0.45 + 0.35 * cp_trim
                            if not open_colors and not both_open:
                                processed[b, self.arc_start_id] += 0.25

                elif group_op is None:
                    cur_step = cur_time_ms // MILISECONDS_PER_STEP
                    cur_ts_tid = self.ts_start + (cur_step - self.ts_min_val)

                    # Chord pattern boost: encourage adding a 2nd simultaneous note at cur_time_ms
                    if eff_chord_bias > 0.0 and used_fingers == 1 and instant_active == 1:
                        if self.ts_start <= cur_ts_tid < self.ts_end:
                            processed[b, cur_ts_tid] += 0.55 * eff_chord_bias
                        if self.circle_id is not None:
                            processed[b, self.circle_id] += 0.65 * eff_chord_bias
                        if self.arctap_id is not None:
                            processed[b, self.arctap_id] += 0.65 * eff_chord_bias

                    # One-hand rapid-jack guard while 1 hand is locked on an open Hold or Arc
                    if (
                        sustained_count == 1
                        and st.last_distinct_attack_ms is not None
                        and 0 <= (cur_time_ms - st.last_distinct_attack_ms) <= 95
                    ):
                        rem_steps = max(1, (95 - (cur_time_ms - st.last_distinct_attack_ms)) // MILISECONDS_PER_STEP)
                        lo_1h = max(self.ts_start, cur_ts_tid + 1)
                        hi_1h = min(self.ts_end, cur_ts_tid + rem_steps + 1)
                        if lo_1h < hi_1h:
                            processed[b, lo_1h:hi_1h] -= 3.0

                    # Rating-calibrated TIME_SHIFT pacing: chorus floor, energy-aware density ceiling, and fast-burst cap
                    if eff_target_atk_nps is not None or self.target_rating is not None:
                        is_hi11 = self.target_rating is not None and self.target_rating >= 11.0
                        if self.target_rating is not None:
                            base_cap = 5 if self.target_rating < 10.9 else (14 if self.target_rating < 11.3 else 18)
                        else:
                            base_cap = 5 if (eff_target_atk_nps or 0.0) <= 5.25 else (12 if (eff_target_atk_nps or 0.0) <= 6.2 else 16)
                        burst_cap = max(3, base_cap + eff_burst_cap_bonus)
                        cp_boost_ts = max(0.0, self.combo_pressure)
                        cp_trim_ts = max(0.0, -self.combo_pressure)
                        if is_hi11:
                            ceil_mult = 1.75 if cur_energy >= 0.65 else (1.55 if cur_energy >= 0.45 else 1.35)
                        else:
                            ceil_mult = 1.40 if cur_energy >= 0.70 else (1.25 if cur_energy >= 0.50 else 1.12)
                        ceil_mult = max(0.85, ceil_mult + 0.40 * cp_boost_ts - 0.25 * cp_trim_ts)
                        floor_ratio = (0.78 if is_hi11 else 0.50) + 0.15 * cp_boost_ts
                        floor_e = 0.35 if (is_hi11 or cp_boost_ts >= 0.15) else 0.60
                        if (
                            self.window_energy_profile is not None
                            and eff_target_atk_nps is not None
                            and self.beat_ms is not None
                            and local_atk_nps is not None
                            and cur_energy >= floor_e
                            and local_atk_nps < floor_ratio * eff_target_atk_nps
                            and len(open_colors) < 2
                        ):
                            big_jump_steps = int(round(max(240.0, (1.20 - 0.25 * cp_boost_ts) * self.beat_ms) / MILISECONDS_PER_STEP))
                            hi_tid = min(self.ts_end, max(self.ts_start, cur_ts_tid + big_jump_steps))
                            if hi_tid < self.ts_end:
                                processed[b, hi_tid:self.ts_end] -= (0.80 if is_hi11 else 0.55) + 0.50 * cp_boost_ts
                        elif (
                            eff_target_atk_nps is not None
                            and local_atk_nps is not None
                            and local_atk_nps > ceil_mult * eff_target_atk_nps
                        ):
                            over_frac = (local_atk_nps - ceil_mult * eff_target_atk_nps) / max(eff_target_atk_nps, 1.0)
                            pen = min(2.8, 1.4 + 2.5 * over_frac)
                            eff_beat = self.beat_ms if self.beat_ms is not None else 300.0
                            fast_steps = max(9, int(round((0.32 * eff_beat) / MILISECONDS_PER_STEP)))
                            lo_tid = max(self.ts_start, cur_ts_tid + 1)
                            hi_tid = min(self.ts_end, cur_ts_tid + fast_steps)
                            if lo_tid < hi_tid:
                                processed[b, lo_tid:hi_tid] -= pen
                        elif st.consecutive_fast_steps >= burst_cap:
                            lo_tid = max(self.ts_start, cur_ts_tid + 1)
                            hi_tid = min(self.ts_end, cur_ts_tid + max(9, int(round((self.fast_16th_ms + 5) / MILISECONDS_PER_STEP))))
                            if lo_tid < hi_tid:
                                processed[b, lo_tid:hi_tid] -= 2.5

        return processed


def resolve_device_and_dtype(
    device: str = "auto",
    precision: str = "auto",
) -> tuple[torch.device, torch.dtype]:
    """Resolve target torch.device and torch.dtype across CUDA, MPS, and CPU."""
    if device == "auto":
        if torch.cuda.is_available():
            resolved_device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            resolved_device = torch.device("mps")
        else:
            resolved_device = torch.device("cpu")
    else:
        resolved_device = torch.device(device)

    if precision == "auto":
        if resolved_device.type == "cuda":
            resolved_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            resolved_dtype = torch.float32
    elif precision == "fp32":
        resolved_dtype = torch.float32
    elif precision == "fp16":
        resolved_dtype = torch.float16
    elif precision == "bf16":
        resolved_dtype = torch.bfloat16
    else:
        raise ValueError(f"Unsupported precision: {precision}")

    return resolved_device, resolved_dtype


def estimate_bpm_from_audio(audio_samples: np.ndarray, sample_rate: int) -> float:
    """Estimate global song BPM via superflux circular-phase comb scanning (accurate on 75-260 BPM rhythm-game tracks)."""
    try:
        samples = np.asarray(audio_samples, dtype=np.float32).reshape(-1)
        if samples.size == 0 or sample_rate <= 0:
            return 120.0

        env = compute_fine_onset_envelope(samples, sample_rate, step_ms=10)
        if len(env) >= 200 and float(np.max(env)) > 1e-5:
            ker = np.array([0.25, 0.50, 0.25], dtype=np.float32)
            env_s = np.convolve(env, ker, mode="same")
            t_axis = np.arange(len(env_s), dtype=np.float64) * 10.0

            def _comb_contrast(bpm_val: float) -> float:
                beat_ms = 60000.0 / float(bpm_val)
                n_phi = max(4, int(round(beat_ms / 10.0)))
                phi_idx = np.clip(
                    np.floor(np.mod(t_axis, beat_ms) / beat_ms * n_phi).astype(np.int64),
                    0,
                    n_phi - 1,
                )
                sums = np.bincount(phi_idx, weights=env_s, minlength=n_phi)
                cnts = np.bincount(phi_idx, minlength=n_phi)
                prof = sums / np.maximum(cnts, 1)
                comb = prof + 0.35 * np.roll(prof, -(n_phi // 2))
                return float(np.max(comb) - np.median(comb))

            c_map = {bpm_i: _comb_contrast(float(bpm_i)) for bpm_i in range(75, 261)}
            best_bpm = max(c_map, key=lambda b: c_map[b])
            best_c = c_map[best_bpm]

            # Octave disambiguation: high-BPM rhythm-game tracks (180-240 BPM) often peak slightly higher at half-tempo;
            # double only when half-tempo <= 116 BPM and 2x tempo retains >= 85% of the comb contrast.
            if best_bpm <= 116 and (2 * best_bpm) <= 245:
                dbl_cands = [2 * best_bpm + d for d in (-1, 0, 1) if (2 * best_bpm + d) in c_map]
                if dbl_cands:
                    best_dbl = max(dbl_cands, key=lambda b: c_map[b])
                    if c_map[best_dbl] >= 0.85 * best_c:
                        best_bpm = best_dbl
                        best_c = c_map[best_dbl]

            if best_c > 0.03:
                int_c = _comb_contrast(float(best_bpm))
                finest_bpm = float(best_bpm)
                finest_c = int_c
                for delta in np.linspace(-0.8, 0.8, 17):
                    cand = round(best_bpm + float(delta), 1)
                    if 60.0 <= cand <= 280.0:
                        sc = _comb_contrast(cand)
                        if sc > finest_c:
                            finest_c = sc
                            finest_bpm = cand
                if finest_c < int_c * 1.04:
                    return float(best_bpm)
                return round(finest_bpm, 2)

        import librosa

        tempo, _ = librosa.beat.beat_track(y=samples, sr=sample_rate)
        if hasattr(tempo, "__len__"):
            tempo_val = float(np.asarray(tempo).reshape(-1)[0])
        else:
            tempo_val = float(tempo)
        if not np.isfinite(tempo_val) or tempo_val <= 0.0:
            return 120.0
        while tempo_val < 75.0:
            tempo_val *= 2.0
        while tempo_val > 240.0:
            tempo_val *= 0.5
        return round(float(np.clip(tempo_val, 60.0, 300.0)), 2)
    except Exception:
        return 120.0


def estimate_timings_from_events(
    timing_events: list[Event],
    default_bpm: float = 120.0,
) -> list[TimingEvent]:
    """Derive a clean root TimingEvent list from model-generated BEAT/MEASURE/TIMING_POINT events."""
    beat_times: list[int] = []
    cur_t = 0
    for ev in timing_events:
        if ev.type == EventType.TIME_SHIFT:
            cur_t = int(ev.value)
        elif ev.type in (EventType.BEAT, EventType.MEASURE, EventType.TIMING_POINT):
            if not beat_times or cur_t > beat_times[-1]:
                beat_times.append(cur_t)

    if len(beat_times) < 2:
        return [TimingEvent(time=0, bpm=round(float(default_bpm), 2), beats=4.0)]

    intervals = [
        beat_times[i + 1] - beat_times[i]
        for i in range(len(beat_times) - 1)
        if 150 <= (beat_times[i + 1] - beat_times[i]) <= 1500
    ]
    if not intervals:
        return [TimingEvent(time=0, bpm=round(float(default_bpm), 2), beats=4.0)]

    median_interval = float(np.median(intervals))
    bpm = round(float(np.clip(60000.0 / median_interval, 60.0, 300.0)), 2)
    return [TimingEvent(time=0, bpm=bpm, beats=4.0)]


def _locate_checkpoint_artifacts(checkpoint_dir: Path) -> tuple[Path, Optional[Path]]:
    """Locate LoRA adapter directory and optional tokenizer state pickle inside a checkpoint."""
    if (checkpoint_dir / "lora" / "adapter_config.json").exists():
        lora_dir = checkpoint_dir / "lora"
    elif (checkpoint_dir / "adapter_config.json").exists():
        lora_dir = checkpoint_dir
    else:
        raise FileNotFoundError(
            f"Could not find adapter_config.json in '{checkpoint_dir}' or '{checkpoint_dir / 'lora'}'."
        )

    tok_pkl: Optional[Path] = None
    for candidate in (
        checkpoint_dir / "custom_checkpoint_0.pkl",
        checkpoint_dir.parent / "custom_checkpoint_0.pkl",
    ):
        if candidate.is_file():
            tok_pkl = candidate
            break

    return lora_dir, tok_pkl


def _build_input_id_remap(old_tok: Tokenizer, new_tok: Tokenizer) -> dict[int, int]:
    """Compute mapping from base input token IDs to extended Arcaea tokenizer input token IDs."""
    remap: dict[int, int] = {}
    for old_id in range(old_tok.vocab_size_out, old_tok.vocab_size_in):
        try:
            ev = old_tok.decode(old_id)
            remap[old_id] = new_tok.encode(ev)
        except ValueError:
            continue
    return remap


def load_arcaea_checkpoint(
    checkpoint_dir: str | Path,
    *,
    pretrained_path: str | Path = "OliBomby/Mapperatorinator-v32",
    device: str = "auto",
    precision: str = "auto",
    attn_implementation: str = "sdpa",
) -> tuple[Mapperatorinator, Tokenizer]:
    """Load base Mapperatorinator, extend vocabulary for Arcaea, and merge trained LoRA weights."""
    ckpt_path = Path(checkpoint_dir)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint directory not found: {ckpt_path}")

    lora_dir, tok_pkl = _locate_checkpoint_artifacts(ckpt_path)
    resolved_device, resolved_dtype = resolve_device_and_dtype(device=device, precision=precision)

    pretrained_str = str(pretrained_path)
    old_tok = Tokenizer.from_pretrained(pretrained_str)

    if tok_pkl is not None:
        tok_state = torch.load(tok_pkl, weights_only=False)
        new_tok = Tokenizer()
        new_tok.load_state_dict(tok_state)
        input_id_remap = _build_input_id_remap(old_tok, new_tok)
    else:
        new_tok, input_id_remap = old_tok.extend_for_arcaea()

    model = Mapperatorinator.from_pretrained(
        pretrained_str,
        dtype=resolved_dtype,
        attn_implementation=attn_implementation,
        device_map=None,
    )
    model = resize_embeddings_for_arcaea(model, old_tok, new_tok, input_id_remap)
    model = PeftModel.from_pretrained(model, str(lora_dir))
    model = model.merge_and_unload()

    model.to(device=resolved_device, dtype=resolved_dtype)
    model.eval()

    # Re-enable KV cache (training disables it when gradient_checkpointing is active)
    model.config.use_cache = True
    if hasattr(model, "transformer") and hasattr(model.transformer, "config"):
        model.transformer.config.use_cache = True
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.disable_compile = True
        model.generation_config.use_cache = True

    return model, new_tok


class ArcaeaChartGenerator:
    """Sliding-window autoregressive chart generator matching ArcaeaDataset training format."""

    def __init__(
        self,
        model: Mapperatorinator,
        tokenizer: Tokenizer,
        *,
        src_seq_len: Optional[int] = None,
        tgt_seq_len: Optional[int] = None,
        sample_rate: Optional[int] = None,
        hop_length: Optional[int] = None,
        encoder_batch_size: int = 8,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        cfg = model.config

        default_src = getattr(cfg, "max_source_positions", 1024) * 2
        self.src_seq_len = int(src_seq_len or default_src)
        self.tgt_seq_len = int(tgt_seq_len or getattr(cfg, "max_target_positions", 1536))
        self.sample_rate = int(sample_rate or getattr(cfg, "sample_rate", 16000))
        self.hop_length = int(hop_length or getattr(cfg, "hop_length", 128))
        self.encoder_batch_size = int(encoder_batch_size)
        self.last_active_end_ms: Optional[float] = None

        self.frame_seq_len = self.src_seq_len - 1
        self.samples_per_sequence = self.frame_seq_len * self.hop_length
        self.ms_per_sequence = self.samples_per_sequence * MILISECONDS_PER_SECOND / self.sample_rate

        parser_cfg = TrainConfig()
        parser_cfg.data.dataset_type = "arcaea"
        parser_cfg.data.gamemodes = [3, 4]
        parser_cfg.data.add_arcaea_tokens = True
        parser_cfg.data.types_first = False
        parser_cfg.data.arcaea_time_then_type = True
        parser_cfg.data.add_snapping = True
        parser_cfg.data.add_timing_points = True
        parser_cfg.data.add_timing = False
        parser_cfg.data.sustain_interval = 8000
        self.aff_parser = AffParser(parser_cfg, tokenizer)
        arc_x_er = tokenizer.event_range.get(EventType.ARC_X)
        self.coord_scale = 20 if (arc_x_er is None or arc_x_er.max_value <= 60) else 100

    def prepare_audio_windows(
        self,
        audio_path: str | Path,
        *,
        lookback: float = 0.2,
        lookahead: float = 0.0,
        max_windows: Optional[int] = None,
    ) -> tuple[np.ndarray, torch.Tensor, torch.Tensor, float]:
        """Load audio and slice into fixed-length sliding windows matching training."""
        audio_samples = load_audio_file(
            str(audio_path),
            self.sample_rate,
            speed=1.0,
            normalize=True,
        )
        song_length_ms = float(get_song_length(audio_samples, self.sample_rate))

        rem = len(audio_samples) % self.hop_length
        if rem != 0 or len(audio_samples) == 0:
            pad_len = self.hop_length - rem if len(audio_samples) > 0 else self.hop_length
            padded = np.pad(audio_samples, [0, pad_len])
        else:
            padded = audio_samples

        frames_2d = np.reshape(padded, (-1, self.hop_length))
        num_frames = frames_2d.shape[0]
        frames_per_ms = self.sample_rate / self.hop_length / MILISECONDS_PER_SECOND

        effective_span = max(0.05, 1.0 - max(0.0, lookback) - max(0.0, lookahead))
        stride_frames = max(1, int(round(effective_span * self.frame_seq_len)))

        window_list: list[np.ndarray] = []
        frame_times: list[float] = []
        start_frame = 0
        while start_frame < num_frames or len(window_list) == 0:
            end_frame = min(start_frame + self.frame_seq_len, num_frames)
            chunk = frames_2d[start_frame:end_frame]
            if chunk.shape[0] < self.frame_seq_len:
                buf = np.zeros((self.frame_seq_len, self.hop_length), dtype=np.float32)
                buf[: chunk.shape[0]] = chunk
                chunk = buf
            window_list.append(chunk.reshape(-1).astype(np.float32))
            frame_times.append(float(start_frame / frames_per_ms))
            if max_windows is not None and len(window_list) >= max_windows:
                break
            start_frame += stride_frames
            if start_frame >= num_frames:
                break

        frames_tensor = torch.from_numpy(np.stack(window_list, axis=0)).to(torch.float32)
        frame_times_tensor = torch.tensor(frame_times, dtype=torch.float32)
        return audio_samples, frames_tensor, frame_times_tensor, song_length_ms

    def precompute_encoder(
        self,
        frames: torch.Tensor,
        frame_times_ms: torch.Tensor,
        song_length_ms: float,
        rating: float,
    ) -> torch.Tensor:
        """Compute encoder hidden states for all audio windows in batches (returned on CPU)."""
        cond_kwargs: dict[str, torch.Tensor] = {}
        if getattr(self.model, "do_style_embed", False):
            cond_kwargs["beatmap_idx"] = torch.tensor([self.model.num_classes], dtype=torch.long)
        if getattr(self.model, "do_difficulty_embed", False):
            cond_kwargs["difficulty"] = torch.tensor([float(rating)], dtype=torch.float32)
        if getattr(self.model, "do_mapper_embed", False):
            cond_kwargs["mapper_idx"] = torch.tensor([-1], dtype=torch.long)

        song_positions: Optional[torch.Tensor] = None
        if getattr(self.model, "do_song_position_embed", False):
            denom = max(float(song_length_ms), 1.0)
            starts = (frame_times_ms / denom).to(torch.float32)
            ends = ((frame_times_ms + self.ms_per_sequence) / denom).to(torch.float32)
            song_positions = torch.stack([starts, ends], dim=1)

        with torch.no_grad():
            return precompute_encoder_outputs(
                self.model,
                frames,
                cond_kwargs,
                song_positions,
                batch_size=self.encoder_batch_size,
            )

    def _build_special_prefix_tokens(
        self,
        gen_cfg: ArcaeaGenerationConfig,
        frame_time_ms: float,
        song_length_ms: float,
    ) -> list[int]:
        """Build decoder special prefix tokens in exact SequenceDatasetMixin._get_special_tokens order."""
        tokens: list[int] = []
        er = self.tokenizer.event_range

        if EventType.GAMEMODE in er:
            tokens.append(self.tokenizer.encode_gamemode(ARCAEA_GAMEMODE_ID))
        if EventType.ARCAEA_DIFF_CLASS in er:
            tokens.append(self.tokenizer.encode_arcaea_diff_class(gen_cfg.diff_class))
        if EventType.ARCAEA_DENSITY_TIER in er:
            combo = gen_cfg.target_combo
            if combo is None:
                combo = _default_combo_for_rating(gen_cfg.rating, int(gen_cfg.diff_class), song_length_ms)
            tokens.append(self.tokenizer.encode_arcaea_density_tier(combo))
        if EventType.DIFFICULTY in er:
            tokens.append(self.tokenizer.encode_diff(float(gen_cfg.rating)))
        if EventType.SONG_LENGTH in er:
            tokens.append(self.tokenizer.encode_song_length(float(song_length_ms)))
        if EventType.SONG_POSITION in er:
            tokens.append(self.tokenizer.encode_song_position(float(frame_time_ms), float(song_length_ms)))

        tokens.append(self.tokenizer.sos_id)
        return tokens

    def _encode_events_relative(self, events: list[Event], frame_time_ms: float) -> list[int]:
        ts_range = self.tokenizer.event_range[EventType.TIME_SHIFT]
        encoded: list[int] = []
        for ev in events:
            if ev.type == EventType.TIME_SHIFT:
                step = int((ev.value - frame_time_ms) / MILISECONDS_PER_STEP)
                step = int(np.clip(step, ts_range.min_value, ts_range.max_value))
                encoded.append(self.tokenizer.encode(Event(EventType.TIME_SHIFT, step)))
            else:
                encoded.append(self.tokenizer.encode(ev))
        return encoded

    def _decode_tokens_absolute(
        self,
        token_ids: list[int],
        frame_time_ms: float,
        stop_ids: set[int],
    ) -> list[Event]:
        events: list[Event] = []
        for tid in token_ids:
            if tid in stop_ids:
                break
            try:
                ev = self.tokenizer.decode(int(tid))
            except ValueError:
                continue
            if ev.type == EventType.TIME_SHIFT:
                half_step = MILISECONDS_PER_STEP // 2 if ev.value >= 0 else 0
                ev = Event(
                    EventType.TIME_SHIFT,
                    int(round(frame_time_ms + ev.value * MILISECONDS_PER_STEP + half_step)),
                )
            events.append(ev)
        return events

    def _clamp_lookback_lookahead_ms(
        self,
        lookback_time_ms: float,
        lookahead_time_ms: float,
    ) -> tuple[float, float]:
        ts_range = self.tokenizer.event_range[EventType.TIME_SHIFT]
        max_steps = ts_range.max_value - ts_range.min_value
        max_ms = max(0.0, (max_steps - 1) * MILISECONDS_PER_STEP)
        lb = min(max(0.0, lookback_time_ms), max_ms) if lookback_time_ms > 0 else 0.0
        la = min(max(0.0, lookahead_time_ms), max_ms) if lookahead_time_ms > 0 else 0.0
        return lb, la

    def _generate_window_context_batch(
        self,
        enc_hidden_i: torch.Tensor,
        prompt_ids: list[int],
        *,
        batch_size: int = 1,
        context_type: ContextType,
        lookback_time_ms: float,
        lookahead_time_ms: float,
        gen_cfg: ArcaeaGenerationConfig,
        initial_open_colors: Optional[set[int]] = None,
        initial_open_holds: Optional[dict[int, int]] = None,
        initial_arc_streak_ms: int = 0,
        window_energy_profile: Optional[np.ndarray] = None,
        energy_step_ms: int = 250,
        target_attack_nps: Optional[float] = None,
        beat_ms: Optional[float] = None,
        active_end_rel_ms: Optional[int] = None,
        frame_time_ms: float = 0.0,
        combo_pressure: float = 0.0,
    ) -> list[list[int]]:
        bsz = max(1, int(batch_size))
        max_prompt_len = max(16, self.tgt_seq_len - 16)
        if len(prompt_ids) > max_prompt_len:
            prompt_ids = prompt_ids[-max_prompt_len:]

        device = self.model.device
        dtype = self.model.dtype
        decoder_input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device).expand(bsz, -1).contiguous()
        decoder_attention_mask = torch.ones_like(decoder_input_ids, dtype=torch.long)
        encoder_outputs = BaseModelOutput(
            last_hidden_state=enc_hidden_i.unsqueeze(0).expand(bsz, -1, -1).contiguous().to(device=device, dtype=dtype)
        )

        lb_ms, la_ms = self._clamp_lookback_lookahead_ms(lookback_time_ms, lookahead_time_ms)

        logits_processors = LogitsProcessorList()
        logits_processors.append(MonotonicTimeShiftLogitsProcessor(self.tokenizer))
        if lb_ms > 0:
            logits_processors.append(
                LookbackBiasLogitsWarper(lb_ms, self.tokenizer, types_first=False, device=device)
            )
        if context_type == ContextType.MAP and gen_cfg.time_then_type:
            logits_processors.append(
                ArcaeaStateLogitsProcessor(
                    self.tokenizer,
                    tap_bias=gen_cfg.tap_bias,
                    arctap_bias=gen_cfg.arctap_bias,
                    arc_bias=gen_cfg.arc_bias,
                    dual_arc_bias=gen_cfg.dual_arc_bias,
                    curve_arc_bias=gen_cfg.curve_arc_bias,
                    max_arc_streak_ms=gen_cfg.max_arc_streak_ms,
                    same_color_cont_bias=gen_cfg.same_color_cont_bias,
                    forbid_fast_jack_ms=gen_cfg.forbid_fast_jack_ms,
                    forbid_ground_arctap=gen_cfg.forbid_ground_arctap,
                    max_hold_ms=gen_cfg.max_hold_ms,
                    enforce_two_finger=gen_cfg.enforce_two_finger,
                    initial_open_colors=initial_open_colors,
                    initial_open_holds=initial_open_holds,
                    initial_arc_streak_ms=initial_arc_streak_ms,
                    window_energy_profile=window_energy_profile,
                    energy_step_ms=energy_step_ms,
                    target_attack_nps=target_attack_nps,
                    target_rating=gen_cfg.rating,
                    beat_ms=beat_ms,
                    active_end_rel_ms=active_end_rel_ms,
                    cross_hand_bias=gen_cfg.cross_hand_bias,
                    jack_16th_bias=gen_cfg.jack_16th_bias,
                    sky_ground_alt_bias=gen_cfg.sky_ground_alt_bias,
                    chord_bias=gen_cfg.chord_bias,
                    hold_bias=gen_cfg.hold_bias,
                    slam_bias=gen_cfg.slam_bias,
                    oob_arc_bias=gen_cfg.oob_arc_bias,
                    trill_bias=gen_cfg.trill_bias,
                    burst_cap_bonus=gen_cfg.burst_cap_bonus,
                    frame_time_ms=frame_time_ms,
                    timeline=gen_cfg.timeline,
                    combo_pressure=combo_pressure,
                )
            )

        eos_ids = get_eos_token_id(
            self.tokenizer,
            lookback_time=lb_ms,
            lookahead_time=la_ms,
            context_type=context_type,
        )

        do_sample = gen_cfg.temperature is not None and gen_cfg.temperature > 0
        if do_sample:
            logits_processors.append(TemperatureLogitsWarper(float(gen_cfg.temperature)))
            if gen_cfg.top_p is not None and 0.0 < gen_cfg.top_p < 1.0:
                logits_processors.append(TopPLogitsWarper(float(gen_cfg.top_p)))

        max_new_tokens = min(
            int(gen_cfg.max_new_tokens_per_window),
            max(16, self.tgt_seq_len - len(prompt_ids)),
        )

        gen_kwargs = dict(
            encoder_outputs=encoder_outputs,
            decoder_input_ids=decoder_input_ids,
            decoder_attention_mask=decoder_attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=bool(do_sample),
            use_cache=True,
            logits_processor=logits_processors,
            eos_token_id=eos_ids,
            pad_token_id=self.tokenizer.pad_id,
        )
        if not do_sample:
            gen_kwargs["temperature"] = 1.0
            gen_kwargs["top_p"] = 1.0
            gen_kwargs["top_k"] = 0

        with torch.no_grad():
            result = self.model.generate(**gen_kwargs)

        stop_all = set(eos_ids) | {self.tokenizer.pad_id}
        p_len = len(prompt_ids)
        rows: list[list[int]] = []
        for b in range(result.shape[0]):
            seq = result[b, p_len:].cpu().tolist()
            cut = len(seq)
            for idx_t, tid in enumerate(seq):
                if tid in stop_all:
                    cut = idx_t
                    break
            rows.append(seq[:cut])
        return rows

    def _generate_window_context(
        self,
        enc_hidden_i: torch.Tensor,
        prompt_ids: list[int],
        *,
        context_type: ContextType,
        lookback_time_ms: float,
        lookahead_time_ms: float,
        gen_cfg: ArcaeaGenerationConfig,
        initial_open_colors: Optional[set[int]] = None,
        initial_open_holds: Optional[dict[int, int]] = None,
    ) -> list[int]:
        return self._generate_window_context_batch(
            enc_hidden_i,
            prompt_ids,
            batch_size=1,
            context_type=context_type,
            lookback_time_ms=lookback_time_ms,
            lookahead_time_ms=lookahead_time_ms,
            gen_cfg=gen_cfg,
            initial_open_colors=initial_open_colors,
            initial_open_holds=initial_open_holds,
        )[0]

    def _strip_trailing_boundary_tokens(
        self,
        tokens: list[int],
        context_type: ContextType,
        lookback_time_ms: float,
        lookahead_time_ms: float,
    ) -> list[int]:
        eos_set = {self.tokenizer.eos_id}
        if context_type in self.tokenizer.context_eos:
            eos_set.add(self.tokenizer.context_eos[context_type])

        while tokens and tokens[-1] in eos_set:
            tokens.pop()

        if tokens:
            lb_ms, la_ms = self._clamp_lookback_lookahead_ms(lookback_time_ms, lookahead_time_ms)
            ts_start = self.tokenizer.event_start[EventType.TIME_SHIFT]
            ts_end = self.tokenizer.event_end[EventType.TIME_SHIFT]
            last_tok = tokens[-1]
            in_lb = lb_ms > 0 and (ts_start <= last_tok < ts_start + int(lb_ms / MILISECONDS_PER_STEP))
            in_la = la_ms > 0 and (ts_end - int(la_ms / MILISECONDS_PER_STEP) <= last_tok < ts_end)
            if in_lb or in_la:
                tokens.pop()
        return tokens

    @staticmethod
    def _compute_carry_state(
        events: list[Event],
        frame_time_ms: float,
        *,
        max_hold_ms: Optional[int] = 6000,
        max_solid_arc_ms: int = 12000,
    ) -> tuple[set[int], dict[int, int], int]:
        """Compute active solid-arc colors, hold lanes, and ongoing arc-streak duration entering a sliding window."""
        open_colors: dict[int, int] = {}
        open_holds: dict[int, int] = {}
        cur_t = 0
        group_op: Optional[str] = None
        pending_color: Optional[int] = None
        arc_streak_start_ms: Optional[int] = None
        last_arc_end_ms: Optional[int] = None

        for ev in events:
            et = ev.type
            if et == EventType.TIME_SHIFT:
                cur_t = int(ev.value)
                if not open_colors and last_arc_end_ms is not None and (cur_t - last_arc_end_ms) > 450:
                    arc_streak_start_ms = None
                    last_arc_end_ms = None
                group_op = None
                pending_color = None
            elif et == EventType.ARC_START:
                group_op = "arc_start"
                pending_color = None
            elif et == EventType.ARC_END:
                group_op = "arc_end"
                pending_color = None
            elif et == EventType.ARC_SUSTAIN:
                group_op = "arc_sustain"
                pending_color = None
            elif et == EventType.HOLD_NOTE:
                group_op = "hold_start"
                pending_color = None
            elif et == EventType.HOLD_NOTE_END:
                group_op = "hold_end"
                pending_color = None
            elif et == EventType.HOLD_NOTE_SUSTAIN:
                group_op = "hold_sustain"
                pending_color = None
            elif et in (EventType.CIRCLE, EventType.ARCTAP, EventType.TIMINGGROUP_START, EventType.TIMINGGROUP_END):
                group_op = None
                pending_color = None
            elif et == EventType.MANIA_COLUMN:
                lane = int(ev.value)
                if group_op == "hold_start":
                    open_holds[lane] = cur_t
                elif group_op == "hold_end":
                    open_holds.pop(lane, None)
                group_op = None
            elif et == EventType.ARC_COLOR:
                c = int(ev.value)
                if group_op == "arc_start":
                    if not open_colors and (last_arc_end_ms is None or (cur_t - last_arc_end_ms) > 450):
                        arc_streak_start_ms = cur_t
                    open_colors[c] = cur_t
                    pending_color = c
                elif group_op == "arc_end":
                    open_colors.pop(c, None)
                    pending_color = c
                    if not open_colors:
                        last_arc_end_ms = cur_t
            elif et == EventType.ARC_TYPE:
                if group_op == "arc_start" and pending_color is not None and int(ev.value) != 0:
                    open_colors.pop(pending_color, None)
                group_op = None
                pending_color = None

        cutoff = float(frame_time_ms)
        live_colors = {c for c, st in open_colors.items() if (cutoff - st) <= max_solid_arc_ms}
        live_holds = {
            ln: int(round(st - cutoff))
            for ln, st in open_holds.items()
            if max_hold_ms is None or max_hold_ms <= 0 or (cutoff - st) <= max_hold_ms
        }
        carried_streak = 0
        if arc_streak_start_ms is not None:
            if live_colors or (last_arc_end_ms is not None and (cutoff - last_arc_end_ms) <= 450):
                carried_streak = max(0, int(round(cutoff - arc_streak_start_ms)))
        return live_colors, live_holds, carried_streak

    @staticmethod
    def _slice_events_by_time(
        events: list[Event],
        event_times: list[int],
        start_ms: float,
        end_ms: float,
    ) -> list[Event]:
        return [
            ev
            for ev, t in zip(events, event_times)
            if start_ms <= t < end_ms
        ]

    @staticmethod
    def _trim_events_after(events: list[Event], event_times: list[int], max_ms: float) -> None:
        while event_times and event_times[-1] > max_ms:
            events.pop()
            event_times.pop()

    @staticmethod
    def _clip_song_bounds(
        events: list[Event],
        event_times: list[int],
        song_length_ms: float,
    ) -> list[Event]:
        max_ms = song_length_ms + 500.0
        return [
            ev
            for ev, t in zip(events, event_times)
            if 0 <= t <= max_ms
        ]

    def _generate_timing_context(
        self,
        enc_hidden: torch.Tensor,
        frame_times_ms: torch.Tensor,
        song_length_ms: float,
        gen_cfg: ArcaeaGenerationConfig,
        *,
        verbose: bool = True,
    ) -> tuple[list[Event], list[int]]:
        """Autoregressively generate ContextType.TIMING across all windows."""
        n_windows = enc_hidden.shape[0]
        timing_events: list[Event] = []
        timing_event_times: list[int] = []
        stop_ids = {self.tokenizer.eos_id, self.tokenizer.context_eos[ContextType.TIMING]}

        iterator = (
            tqdm(range(n_windows), desc="Generating TIMING", dynamic_ncols=True)
            if verbose
            else range(n_windows)
        )
        for wi in iterator:
            frame_time_ms = float(frame_times_ms[wi].item())
            trim_lookback = wi > 0 and gen_cfg.lookback > 0
            trim_lookahead = wi < n_windows - 1 and gen_cfg.lookahead > 0
            last_gen_ms = float(timing_event_times[-1]) if timing_event_times else frame_time_ms
            lb_ms = (
                min(gen_cfg.lookback * self.ms_per_sequence, max(0.0, last_gen_ms - frame_time_ms + 20.0))
                if trim_lookback
                else 0.0
            )
            la_ms = gen_cfg.lookahead * self.ms_per_sequence if trim_lookahead else 0.0

            prefix = self._build_special_prefix_tokens(gen_cfg, frame_time_ms, song_length_ms)
            lookback_evs = (
                self._slice_events_by_time(timing_events, timing_event_times, frame_time_ms, frame_time_ms + lb_ms)
                if lb_ms > 0
                else []
            )
            lb_tokens = self._encode_events_relative(lookback_evs, frame_time_ms)
            max_lb = max(16, self.tgt_seq_len // 3)
            if len(lb_tokens) > max_lb:
                lb_tokens = lb_tokens[-max_lb:]

            prompt = prefix + [self.tokenizer.context_sos[ContextType.TIMING]] + lb_tokens
            generated = self._generate_window_context(
                enc_hidden[wi],
                prompt,
                context_type=ContextType.TIMING,
                lookback_time_ms=lb_ms,
                lookahead_time_ms=la_ms,
                gen_cfg=gen_cfg,
            )
            generated = self._strip_trailing_boundary_tokens(generated, ContextType.TIMING, lb_ms, la_ms)
            decoded = self._decode_tokens_absolute(generated, frame_time_ms, stop_ids)
            timing_events.extend(decoded)
            update_event_times(
                timing_events,
                timing_event_times,
                end_time=frame_time_ms + self.ms_per_sequence,
                types_first=False,
            )
            if trim_lookahead:
                cutoff = frame_time_ms + (1.0 - gen_cfg.lookahead) * self.ms_per_sequence
                self._trim_events_after(timing_events, timing_event_times, cutoff)

        return timing_events, timing_event_times

    @staticmethod
    def _estimate_events_combo(
        events: list[Event],
        timings: list[TimingEvent],
        start_ms: float,
        end_ms: float,
        *,
        initial_open_colors: Optional[set[int]] = None,
        initial_open_holds: Optional[dict[int, int]] = None,
        frame_time_ms: float = 0.0,
    ) -> tuple[int, int]:
        """Estimate exact Arcaea combo and discrete attack count inside [start_ms, end_ms) from MAP Event stream."""
        eff_timings = timings if timings else [TimingEvent(0, 150.0, 4.0)]
        open_arcs: dict[int, int] = {
            c: int(round(frame_time_ms)) for c in (initial_open_colors or set())
        }
        open_holds: dict[int, int] = {
            ln: int(round(frame_time_ms + rel_t)) for ln, rel_t in (initial_open_holds or {}).items()
        }
        combo = 0
        attacks = 0
        cur_t = int(round(frame_time_ms))
        group_op: Optional[str] = None
        pending_color: Optional[int] = None

        def _add_sustained(s_t: int, e_t: int) -> None:
            nonlocal combo
            if e_t <= s_t:
                return
            cs = max(s_t, int(round(start_ms)))
            ce = min(e_t, int(round(end_ms)))
            if ce > cs:
                combo += _arc_tick_count(cs, ce, eff_timings, 1.0)

        for ev in events:
            et = ev.type
            if et == EventType.TIME_SHIFT:
                cur_t = int(ev.value)
                group_op = None
                pending_color = None
            elif et == EventType.CIRCLE:
                group_op = "circle"
                if start_ms - 5 <= cur_t < end_ms:
                    combo += 1
                    attacks += 1
            elif et == EventType.ARCTAP:
                group_op = "arctap"
                if start_ms - 5 <= cur_t < end_ms:
                    combo += 1
                    attacks += 1
            elif et == EventType.HOLD_NOTE:
                group_op = "hold_start"
            elif et == EventType.HOLD_NOTE_END:
                group_op = "hold_end"
            elif et == EventType.ARC_START:
                group_op = "arc_start"
                pending_color = None
            elif et == EventType.ARC_END:
                group_op = "arc_end"
                pending_color = None
            elif et == EventType.MANIA_COLUMN:
                ln = int(ev.value)
                if group_op == "hold_start":
                    open_holds[ln] = cur_t
                elif group_op == "hold_end":
                    st_t = open_holds.pop(ln, None)
                    if st_t is not None:
                        _add_sustained(st_t, cur_t)
                group_op = None
            elif et == EventType.ARC_COLOR:
                c = int(ev.value)
                if group_op == "arc_start":
                    open_arcs[c] = cur_t
                    pending_color = c
                elif group_op == "arc_end":
                    st_t = open_arcs.pop(c, None)
                    if st_t is not None:
                        _add_sustained(st_t, cur_t)
                    pending_color = c
            elif et == EventType.ARC_TYPE:
                if group_op == "arc_start" and pending_color is not None and int(ev.value) != 0:
                    open_arcs.pop(pending_color, None)
                group_op = None
                pending_color = None

        for st_t in open_arcs.values():
            _add_sustained(st_t, int(round(end_ms)))
        for st_t in open_holds.values():
            _add_sustained(st_t, int(round(end_ms)))
        return combo, attacks

    @staticmethod
    def _score_window_draft_detailed(
        decoded_events: list[Event],
        *,
        frame_time_ms: float,
        lb_ms: float,
        win_end_ms: float,
        win_energy: float,
        win_onset_slice: Optional[np.ndarray],
        energy_step_ms: int,
        target_attack_nps: float,
        beat_ms: float,
        max_hold_ms: Optional[int],
        initial_open_colors: set[int],
        initial_open_holds: dict[int, int],
        coord_scale: float = 20.0,
        max_fast_ratio: float = 0.28,
        win_fine_onset_slice: Optional[np.ndarray] = None,
        fine_step_ms: int = 20,
        pattern_tags: tuple[str, ...] = (),
        reference_profile: Optional[object] = None,
        target_rating: Optional[float] = None,
        timeline: tuple = (),
        win_target_combo: Optional[float] = None,
        timings: Optional[list[TimingEvent]] = None,
    ) -> tuple[float, bool]:
        """Score one window draft and return (score, is_clean) for adaptive resampling & best-draft selection."""
        start_eval = frame_time_ms + lb_ms
        eval_span_s = max(0.5, (win_end_ms - start_eval) / float(MILISECONDS_PER_SECOND))

        open_arcs: dict[int, int] = {c: int(round(frame_time_ms)) for c in initial_open_colors}
        open_holds: dict[int, int] = {ln: int(round(frame_time_ms + rel_t)) for ln, rel_t in initial_open_holds.items()}
        solid_spans: list[tuple[int, int, int]] = []
        hold_issues = 0
        same_color_overlaps = 0
        short_hold_count = 0

        tap_times: list[int] = []
        tap_lanes: list[tuple[int, int]] = []
        arctap_times: list[int] = []
        sky_ground_seq: list[tuple[int, str]] = []
        curved_arcs = 0
        solid_arc_starts = 0
        hold_starts = 0
        cross_hand_segs = 0
        oob_segs = 0
        slam_segs = 0

        # Track per-color solid arc geometry for teleport, wiggly micro-reversal, and stacked 0-ms slam spam penalties
        arc_segs: dict[int, list[tuple[int, int, float, float, float, float]]] = {0: [], 1: []}
        slam_times_by_color: dict[int, list[int]] = {0: [], 1: []}
        open_arc_geom: dict[int, tuple[int, Optional[float], Optional[float]]] = {}
        end_arc_geom: dict[int, tuple[int, Optional[float], Optional[float]]] = {}

        cur_t = int(round(frame_time_ms))
        group_op: Optional[str] = None
        pending_color: Optional[int] = None
        pending_x_val: Optional[float] = None

        for ev in decoded_events:
            et = ev.type
            if et == EventType.TIME_SHIFT:
                cur_t = int(ev.value)
                group_op = None
                pending_color = None
                pending_x_val = None
            elif et == EventType.CIRCLE:
                group_op = "circle"
                if start_eval - 5 <= cur_t < win_end_ms:
                    tap_times.append(cur_t)
                    sky_ground_seq.append((cur_t, "G"))
            elif et == EventType.ARCTAP:
                group_op = "arctap"
                if start_eval - 5 <= cur_t < win_end_ms:
                    arctap_times.append(cur_t)
                    sky_ground_seq.append((cur_t, "S"))
            elif et == EventType.HOLD_NOTE:
                group_op = "hold_start"
            elif et == EventType.HOLD_NOTE_END:
                group_op = "hold_end"
            elif et == EventType.ARC_START:
                group_op = "arc_start"
                pending_color = None
                pending_x_val = None
            elif et == EventType.ARC_END:
                group_op = "arc_end"
                pending_color = None
                pending_x_val = None
            elif et == EventType.ARC_SUSTAIN:
                group_op = "arc_sustain"
                pending_color = None
                pending_x_val = None
            elif et == EventType.MANIA_COLUMN:
                ln = int(ev.value)
                if group_op == "hold_start":
                    open_holds[ln] = cur_t
                    if start_eval - 5 <= cur_t < win_end_ms:
                        hold_starts += 1
                elif group_op == "hold_end":
                    st_t = open_holds.pop(ln, None)
                    if st_t is not None:
                        dur_h = cur_t - st_t
                        if max_hold_ms is not None and dur_h > max_hold_ms:
                            hold_issues += 1
                        if start_eval - 5 <= st_t < win_end_ms and 0 < dur_h <= 120:
                            short_hold_count += 1
                elif group_op == "circle":
                    if start_eval - 5 <= cur_t < win_end_ms:
                        tap_lanes.append((cur_t, ln))
                group_op = None
            elif et == EventType.ARC_COLOR:
                c = int(ev.value)
                if group_op == "arc_start":
                    if c in open_arcs:
                        same_color_overlaps += 1
                    open_arcs[c] = cur_t
                    open_arc_geom[c] = (cur_t, None, None)
                    pending_color = c
                    pending_x_val = None
                    if start_eval - 5 <= cur_t < win_end_ms:
                        solid_arc_starts += 1
                elif group_op == "arc_end":
                    st_t = open_arcs.pop(c, None)
                    if st_t is not None:
                        solid_spans.append((st_t, cur_t, c))
                    end_arc_geom[c] = (cur_t, None, None)
                    pending_color = c
                    pending_x_val = None
            elif et == EventType.ARC_X:
                xv = float(ev.value) / max(1.0, float(coord_scale))
                if group_op in ("arc_start", "arc_end") and pending_color is not None:
                    pending_x_val = xv
            elif et == EventType.ARC_Y:
                yv = float(ev.value) / max(1.0, float(coord_scale))
                if group_op == "arc_start" and pending_color is not None and pending_x_val is not None:
                    open_arc_geom[pending_color] = (cur_t, pending_x_val, yv)
                elif group_op == "arc_end" and pending_color is not None and pending_x_val is not None:
                    st_info = open_arc_geom.pop(pending_color, None)
                    if st_info is not None and st_info[1] is not None and st_info[2] is not None and pending_color in arc_segs:
                        if cur_t > st_info[0]:
                            arc_segs[pending_color].append((st_info[0], cur_t, st_info[1], st_info[2], pending_x_val, yv))
                            if start_eval - 5 <= st_info[0] < win_end_ms:
                                if (pending_color == 0 and max(st_info[1], pending_x_val) >= 0.70) or (
                                    pending_color == 1 and min(st_info[1], pending_x_val) <= 0.30
                                ):
                                    cross_hand_segs += 1
                                if st_info[1] < -0.02 or st_info[1] > 1.02 or pending_x_val < -0.02 or pending_x_val > 1.02:
                                    oob_segs += 1
                                if (cur_t - st_info[0]) <= 180 and abs(pending_x_val - st_info[1]) >= 0.50:
                                    slam_segs += 1
                        elif cur_t <= st_info[0]:
                            slam_times_by_color[pending_color].append(cur_t)
                            if float(np.hypot(pending_x_val - st_info[1], yv - st_info[2])) >= 0.25:
                                if start_eval - 5 <= st_info[0] < win_end_ms:
                                    slam_segs += 1
                    end_arc_geom.pop(pending_color, None)
                    group_op = None
                    pending_color = None
                    pending_x_val = None
                elif group_op in ("arctap", "arc_sustain"):
                    group_op = None
                    pending_color = None
                    pending_x_val = None
            elif et == EventType.ARC_TYPE:
                if group_op == "arc_start" and pending_color is not None and int(ev.value) != 0:
                    open_arcs.pop(pending_color, None)
                    open_arc_geom.pop(pending_color, None)
                group_op = None
                pending_color = None
                pending_x_val = None
            elif et == EventType.ARC_EASING and group_op == "arc_start":
                if int(ev.value) != 0 and start_eval - 5 <= cur_t < win_end_ms:
                    curved_arcs += 1

        for c, st_t in open_arcs.items():
            solid_spans.append((st_t, int(round(win_end_ms)), c))
        if max_hold_ms is not None:
            for st_t in open_holds.values():
                if (win_end_ms - st_t) > max_hold_ms:
                    hold_issues += 1

        n_taps = len(tap_times)
        n_arctaps = len(arctap_times)
        n_attacks = n_taps + n_arctaps

        # Dead silence window: strongly reward clean empty endings
        if win_energy < 0.06:
            sc_sil = -2.0 * (n_taps + n_arctaps + solid_arc_starts)
            return float(sc_sil), (n_taps + n_arctaps + solid_arc_starts) == 0

        win_atk_nps = n_attacks / eval_span_s
        win_density_scale = 1.0
        if timeline:
            ov_num = 0.0
            ov_den = 0.0
            for tseg in timeline:
                os_ms = max(start_eval, float(tseg.start_ms))
                oe_ms = min(win_end_ms, float(tseg.end_ms))
                if oe_ms > os_ms:
                    dur_ov = oe_ms - os_ms
                    ov_num += dur_ov * float(tseg.density_scale)
                    ov_den += dur_ov
            rem_ms = max(0.0, (win_end_ms - start_eval) - ov_den)
            win_density_scale = float(np.clip((ov_num + rem_ms * 1.0) / max(1.0, ov_den + rem_ms), 0.55, 1.50))
        desired_atk = target_attack_nps * win_density_scale * float(np.clip(0.45 + 0.85 * win_energy, 0.35, 1.35))

        # Dual-arc coverage inside eval span (computed over 100ms grid for speed & exactness)
        dual_arc_ms = 0
        solo_dull_ms = 0
        best_solo_dull_ms = 0
        attack_all = sorted(tap_times + arctap_times)
        grid_step = 100
        g_lo = int(round(start_eval))
        g_hi = int(round(win_end_ms))
        for t_g in range(g_lo, g_hi, grid_step):
            cols_on = {c for s, e, c in solid_spans if s <= t_g < e}
            if len(cols_on) >= 2:
                dual_arc_ms += grid_step
                solo_dull_ms = 0
            elif len(cols_on) == 1:
                nearby_atk = any(abs(ta - t_g) <= 350 for ta in attack_all)
                if not nearby_atk:
                    solo_dull_ms += grid_step
                    if solo_dull_ms > best_solo_dull_ms:
                        best_solo_dull_ms = solo_dull_ms
                else:
                    solo_dull_ms = 0
            else:
                solo_dull_ms = 0

        dual_arc_ratio = dual_arc_ms / (eval_span_s * MILISECONDS_PER_SECOND)
        solo_arc_dull_s = best_solo_dull_ms / float(MILISECONDS_PER_SECOND)

        is_hi11_w = target_rating is not None and float(target_rating) >= 11.0
        under_mult = 0.78 if is_hi11_w else 0.65
        over_mult = 1.38 if is_hi11_w else 1.25
        score = 0.0
        under_err = max(0.0, (under_mult * desired_atk - win_atk_nps) / max(desired_atk, 1.0))
        if dual_arc_ratio >= 0.35:
            under_err *= 0.5
        score -= 4.5 * under_err

        over_err = max(0.0, (win_atk_nps - over_mult * desired_atk) / max(desired_atk, 1.0))
        score -= 5.0 * over_err

        # Penalize over-dense BPM-relative 16th streams relative to target rating tier (or reward energetic Lv11 16ths)
        fast_dt_w = fast_16th_threshold_ms(60000.0 / max(30.0, beat_ms))
        distinct_att_w: list[int] = []
        for ta in attack_all:
            if not distinct_att_w or (ta - distinct_att_w[-1]) > 15:
                distinct_att_w.append(ta)
        if len(distinct_att_w) >= 6:
            fast_w = sum(1 for k in range(1, len(distinct_att_w)) if (distinct_att_w[k] - distinct_att_w[k - 1]) <= fast_dt_w)
            fast_share_w = fast_w / float(len(distinct_att_w) - 1)
            if fast_share_w > max_fast_ratio:
                score -= 4.5 * (fast_share_w - max_fast_ratio)
            elif is_hi11_w and win_energy >= 0.55 and fast_share_w <= max_fast_ratio + 0.08:
                score += 1.2 * min(1.0, fast_share_w / max(0.25, 0.75 * max_fast_ratio))

        score -= 1.5 * max(0.0, solo_arc_dull_s - 2.5) * (1.3 if win_energy >= 0.55 else 0.7)

        tap_dts = [tap_times[i] - tap_times[i - 1] for i in range(1, len(tap_times)) if (tap_times[i] - tap_times[i - 1]) > 15]
        if win_energy >= 0.55:
            if n_arctaps == 0 and solid_arc_starts == 0 and n_taps >= 12:
                score -= 2.0
            elif len(tap_dts) >= 8:
                slow_frac = sum(1 for d in tap_dts if d >= 0.85 * beat_ms) / len(tap_dts)
                if slow_frac >= 0.75 and (n_arctaps + solid_arc_starts) <= 1:
                    score -= 2.0

        if win_energy >= 0.25 and (n_attacks + solid_arc_starts) < 4:
            score -= 8.0

        if win_fine_onset_slice is not None and len(win_fine_onset_slice) > 0 and attack_all:
            # High-resolution +-20ms superflux onset sync (2x weight on chords) & 8th/quarter lag penalty
            on_zero_w: list[tuple[float, float]] = []
            on_shift8_w: list[tuple[float, float]] = []
            on_shift4_w: list[tuple[float, float]] = []
            half_b_bins = max(2, int(round((0.5 * beat_ms) / float(max(5, fine_step_ms)))))
            full_b_bins = max(4, int(round(beat_ms / float(max(5, fine_step_ms)))))
            n_f = len(win_fine_onset_slice)

            def _peak_near(bin_i: int) -> Optional[float]:
                lo = max(0, bin_i - 1)
                hi = min(n_f, bin_i + 2)
                return float(np.max(win_fine_onset_slice[lo:hi])) if lo < hi else None

            ci_o = 0
            while ci_o < len(attack_all):
                cj_o = ci_o + 1
                while cj_o < len(attack_all) and (attack_all[cj_o] - attack_all[ci_o]) <= 15:
                    cj_o += 1
                ta = attack_all[ci_o]
                wt = 2.0 if (cj_o - ci_o) >= 2 else 1.0
                rb = int(round((ta - frame_time_ms) / float(max(5, fine_step_ms))))
                v0 = _peak_near(rb)
                if v0 is not None:
                    on_zero_w.append((v0, wt))
                v8 = _peak_near(rb - half_b_bins)
                if v8 is not None:
                    on_shift8_w.append((v8, wt))
                v4 = _peak_near(rb - full_b_bins)
                if v4 is not None:
                    on_shift4_w.append((v4, wt))
                ci_o = cj_o

            if on_zero_w:
                mz = sum(v * w for v, w in on_zero_w) / max(1e-6, sum(w for _, w in on_zero_w))
                score += 2.4 * mz
                shift_pen = 0.0
                for sw_list in (on_shift8_w, on_shift4_w):
                    if sw_list:
                        ms = sum(v * w for v, w in sw_list) / max(1e-6, sum(w for _, w in sw_list))
                        if ms > mz + 0.06:
                            shift_pen = max(shift_pen, 3.0 * (ms - mz))
                score -= shift_pen
        elif win_onset_slice is not None and len(win_onset_slice) > 0 and attack_all:
            on_vals = []
            for ta in attack_all:
                rel_b = int((ta - frame_time_ms) // energy_step_ms)
                lo_b = max(0, rel_b - 1)
                hi_b = min(len(win_onset_slice), rel_b + 2)
                if lo_b < hi_b:
                    on_vals.append(float(np.max(win_onset_slice[lo_b:hi_b])))
            if on_vals:
                score += 1.5 * float(np.mean(on_vals))

        curved_ratio = curved_arcs / max(1, solid_arc_starts)
        sky_ground_seq.sort(key=lambda x: x[0])
        sg_alt = sum(
            1
            for i in range(1, len(sky_ground_seq))
            if sky_ground_seq[i][1] != sky_ground_seq[i - 1][1]
            and 30 <= (sky_ground_seq[i][0] - sky_ground_seq[i - 1][0]) <= 220
        )
        score += (
            0.5 * min(1.0, curved_ratio / 0.25)
            + 0.5 * min(1.0, dual_arc_ratio / 0.20)
            + 0.5 * min(1.0, sg_alt / 6.0)
        )

        # Pattern-tag & reference-style window bonuses so parallel window_samples pick matching configurations
        if pattern_tags or reference_profile is not None:
            w_chords = 0
            ci = 0
            while ci < len(attack_all):
                cj = ci + 1
                while cj < len(attack_all) and (attack_all[cj] - attack_all[ci]) <= 15:
                    cj += 1
                if (cj - ci) >= 2:
                    w_chords += 1
                ci = cj
            tap_lanes.sort(key=lambda x: x[0])
            w_jacks = sum(
                1
                for k in range(1, len(tap_lanes))
                if tap_lanes[k][1] == tap_lanes[k - 1][1] and 15 < (tap_lanes[k][0] - tap_lanes[k - 1][0]) <= 115
            )
            tag_set = set(pattern_tags)
            if "cross_hand" in tag_set:
                score += 1.1 * min(1.0, cross_hand_segs / 3.0)
            if "jack_16th" in tag_set:
                score += 1.1 * min(1.0, w_jacks / 3.0)
            if "sky_ground" in tag_set:
                score += 1.0 * min(1.0, sg_alt / 6.0)
            if "chords" in tag_set:
                score += 1.0 * min(1.0, w_chords / 4.0)
            if "dual_arc" in tag_set:
                score += 1.1 * min(1.0, dual_arc_ratio / 0.30)
            if "slam_arc" in tag_set:
                score += 1.0 * min(1.0, slam_segs / 2.0)
            if "oob_arc" in tag_set:
                score += 0.9 * min(1.0, oob_segs / 2.0)
            if "hold_tech" in tag_set:
                score += 0.9 * min(1.0, hold_starts / 2.0)
            if "trill" in tag_set and len(distinct_att_w) >= 6:
                f_w = sum(1 for k in range(1, len(distinct_att_w)) if (distinct_att_w[k] - distinct_att_w[k - 1]) <= 0.34 * beat_ms)
                score += 1.0 * min(1.0, (f_w / float(len(distinct_att_w) - 1)) / 0.40)
            if reference_profile is not None:
                rp = reference_profile
                if getattr(rp, "cross_hand_ratio", 0.0) >= 0.22:
                    score += 0.7 * min(1.0, cross_hand_segs / 2.0)
                if getattr(rp, "jack_16th_rate", 0.0) >= 4.0:
                    score += 0.7 * min(1.0, w_jacks / 2.0)
                if getattr(rp, "chord_rate", 0.0) >= 0.9:
                    score += 0.6 * min(1.0, w_chords / 3.0)
                if getattr(rp, "dual_arc_ratio", 0.0) >= 0.25:
                    score += 0.6 * min(1.0, dual_arc_ratio / 0.28)

        # Segment-level timeline adherence bonuses (supports short e.g. 30-35s directives inside a 16s window)
        if timeline:
            for tseg in timeline:
                os_ms = max(start_eval, float(tseg.start_ms))
                oe_ms = min(win_end_ms, float(tseg.end_ms))
                if oe_ms - os_ms < 500.0:
                    continue
                seg_dur_s = (oe_ms - os_ms) / float(MILISECONDS_PER_SECOND)
                seg_taps = [tp for tp in tap_lanes if os_ms <= tp[0] < oe_ms]
                seg_ats = [t for t in arctap_times if os_ms <= t < oe_ms]
                seg_atk = sorted([t for t, _ in seg_taps] + seg_ats)
                seg_exp_nps = max(0.5, target_attack_nps * float(tseg.density_scale) * float(np.clip(0.45 + 0.85 * win_energy, 0.35, 1.35)))
                seg_nps = len(seg_atk) / seg_dur_s
                seg_d_err = abs(seg_nps - seg_exp_nps) / seg_exp_nps
                score -= 1.2 * max(0.0, seg_d_err - 0.25)

                t_tags = set(getattr(tseg, "pattern_tags", ()))
                if not t_tags:
                    continue
                seg_sg = sorted([(t, "G") for t, _ in seg_taps] + [(t, "S") for t in seg_ats], key=lambda x: x[0])
                seg_sg_alt = sum(
                    1
                    for k in range(1, len(seg_sg))
                    if seg_sg[k][1] != seg_sg[k - 1][1] and 30 <= (seg_sg[k][0] - seg_sg[k - 1][0]) <= 220
                )
                seg_taps.sort(key=lambda x: x[0])
                seg_jacks = sum(
                    1
                    for k in range(1, len(seg_taps))
                    if seg_taps[k][1] == seg_taps[k - 1][1] and 15 < (seg_taps[k][0] - seg_taps[k - 1][0]) <= 115
                )
                seg_chords = 0
                sci = 0
                while sci < len(seg_atk):
                    scj = sci + 1
                    while scj < len(seg_atk) and (seg_atk[scj] - seg_atk[sci]) <= 15:
                        scj += 1
                    if (scj - sci) >= 2:
                        seg_chords += 1
                    sci = scj
                seg_cross = 0
                seg_oob = 0
                seg_slam = 0
                for c_k in (0, 1):
                    for s0, e0, xs0, ys0, xe0, ye0 in arc_segs[c_k]:
                        if s0 < oe_ms and e0 > os_ms:
                            if (c_k == 0 and max(xs0, xe0) >= 0.70) or (c_k == 1 and min(xs0, xe0) <= 0.30):
                                seg_cross += 1
                            if xs0 < -0.02 or xs0 > 1.02 or xe0 < -0.02 or xe0 > 1.02:
                                seg_oob += 1
                            if (e0 - s0) <= 180 and abs(xe0 - xs0) >= 0.50:
                                seg_slam += 1
                seg_dual_ms = 0
                for tg in range(int(round(os_ms)), int(round(oe_ms)), 100):
                    if len({c for s, e, c in solid_spans if s <= tg < e}) >= 2:
                        seg_dual_ms += 100
                seg_dual_ratio = seg_dual_ms / (seg_dur_s * float(MILISECONDS_PER_SECOND))

                if "sky_ground" in t_tags:
                    score += 1.4 * min(1.0, seg_sg_alt / max(2.0, 0.8 * seg_dur_s))
                if "jack_16th" in t_tags:
                    score += 1.4 * min(1.0, seg_jacks / max(1.0, 0.4 * seg_dur_s))
                if "cross_hand" in t_tags:
                    score += 1.4 * min(1.0, seg_cross / max(1.0, 0.3 * seg_dur_s))
                if "dual_arc" in t_tags:
                    score += 1.4 * min(1.0, seg_dual_ratio / 0.28)
                if "chords" in t_tags:
                    score += 1.2 * min(1.0, seg_chords / max(1.0, 0.4 * seg_dur_s))
                if "slam_arc" in t_tags:
                    score += 1.2 * min(1.0, seg_slam / max(1.0, 0.25 * seg_dur_s))
                if "oob_arc" in t_tags:
                    score += 1.1 * min(1.0, seg_oob / max(1.0, 0.25 * seg_dur_s))
                if "trill" in t_tags and len(seg_taps) >= 4:
                    sf_t = sum(1 for k in range(1, len(seg_taps)) if 15 < (seg_taps[k][0] - seg_taps[k - 1][0]) <= 0.34 * beat_ms)
                    score += 1.2 * min(1.0, sf_t / max(2.0, 0.8 * seg_dur_s))

        # Penalize choppy 0-ms arc teleports, wiggly micro-reversal chains, and degenerate micro-hold spam
        arc_teleports = 0
        micro_arc_reversals = 0
        for c in (0, 1):
            segs = sorted(arc_segs[c], key=lambda s: (s[0], s[1]))
            for i in range(1, len(segs)):
                p_st, p_en, p_xs, p_ys, p_xe, p_ye = segs[i - 1]
                c_st, c_en, c_xs, c_ys, c_xe, c_ye = segs[i]
                if 0 <= (c_st - p_en) <= 25 and float(np.hypot(c_xs - p_xe, c_ys - p_ye)) > 0.15:
                    arc_teleports += 1
                if (
                    0 <= (c_st - p_en) <= 25
                    and (p_en - p_st) <= 220
                    and (c_en - c_st) <= 220
                    and (p_xe - p_xs) * (c_xe - c_xs) < -1e-4
                    and float(np.hypot(c_xe - p_xs, c_ye - p_ys)) < 0.30
                ):
                    micro_arc_reversals += 1

        stacked_slam_spam = 0
        for c in (0, 1):
            st_list = sorted(slam_times_by_color[c])
            for i in range(1, len(st_list)):
                if (st_list[i] - st_list[i - 1]) <= 40:
                    stacked_slam_spam += 1

        score -= 1.2 * arc_teleports + 0.8 * micro_arc_reversals + 1.5 * max(0, short_hold_count - 3)
        score -= 3.5 * stacked_slam_spam
        score -= 3.0 * hold_issues + 2.0 * same_color_overlaps

        # Closed-loop per-window combo tracking term
        combo_ok = True
        if win_target_combo is not None and win_target_combo >= 12.0:
            eff_t = timings if timings else [TimingEvent(0, round(60000.0 / max(30.0, beat_ms), 2), 4.0)]
            draft_combo, _ = ArcaeaChartGenerator._estimate_events_combo(
                decoded_events,
                eff_t,
                start_eval,
                win_end_ms,
                initial_open_colors=initial_open_colors,
                initial_open_holds=initial_open_holds,
                frame_time_ms=frame_time_ms,
            )
            rel_c_err = abs(float(draft_combo) - float(win_target_combo)) / max(float(win_target_combo), 20.0)
            score -= 3.6 * max(0.0, rel_c_err - 0.08)
            if rel_c_err <= 0.12:
                score += 0.6
            if rel_c_err > 0.25:
                combo_ok = False

        is_clean = (
            hold_issues == 0
            and same_color_overlaps == 0
            and arc_teleports == 0
            and stacked_slam_spam == 0
            and short_hold_count <= 2
            and not (win_energy >= 0.25 and (n_attacks + solid_arc_starts) < 4)
            and combo_ok
        )
        return float(score), bool(is_clean)

    @staticmethod
    def _score_window_draft(
        decoded_events: list[Event],
        *,
        frame_time_ms: float,
        lb_ms: float,
        win_end_ms: float,
        win_energy: float,
        win_onset_slice: Optional[np.ndarray],
        energy_step_ms: int,
        target_attack_nps: float,
        beat_ms: float,
        max_hold_ms: Optional[int],
        initial_open_colors: set[int],
        initial_open_holds: dict[int, int],
        coord_scale: float = 20.0,
        max_fast_ratio: float = 0.28,
        win_fine_onset_slice: Optional[np.ndarray] = None,
        fine_step_ms: int = 20,
        pattern_tags: tuple[str, ...] = (),
        reference_profile: Optional[object] = None,
        target_rating: Optional[float] = None,
        timeline: tuple = (),
        win_target_combo: Optional[float] = None,
        timings: Optional[list[TimingEvent]] = None,
    ) -> float:
        """Score one window draft for audio-energy pacing, onset sync, arc continuity, combo target, and pattern fit."""
        sc, _ = ArcaeaChartGenerator._score_window_draft_detailed(
            decoded_events,
            frame_time_ms=frame_time_ms,
            lb_ms=lb_ms,
            win_end_ms=win_end_ms,
            win_energy=win_energy,
            win_onset_slice=win_onset_slice,
            energy_step_ms=energy_step_ms,
            target_attack_nps=target_attack_nps,
            beat_ms=beat_ms,
            max_hold_ms=max_hold_ms,
            initial_open_colors=initial_open_colors,
            initial_open_holds=initial_open_holds,
            coord_scale=coord_scale,
            max_fast_ratio=max_fast_ratio,
            win_fine_onset_slice=win_fine_onset_slice,
            fine_step_ms=fine_step_ms,
            pattern_tags=pattern_tags,
            reference_profile=reference_profile,
            target_rating=target_rating,
            timeline=timeline,
            win_target_combo=win_target_combo,
            timings=timings,
        )
        return sc

    def generate_candidates(
        self,
        audio_path: str | Path,
        gen_cfg: ArcaeaGenerationConfig,
        *,
        num_candidates: int = 1,
        verbose: bool = True,
    ) -> tuple[list[list[Event]], list[TimingEvent]]:
        """Generate N candidate MAP Event streams and root TimingEvents from an audio file."""
        audio_samples, frames, frame_times_ms, song_length_ms = self.prepare_audio_windows(
            audio_path,
            lookback=gen_cfg.lookback,
            lookahead=gen_cfg.lookahead,
            max_windows=gen_cfg.max_windows,
        )
        n_windows = frames.shape[0]
        energy_step_ms = 250
        energy_profile, onset_profile, active_end_ms = compute_audio_energy_profile(
            audio_samples,
            self.sample_rate,
            step_ms=energy_step_ms,
        )
        fine_step_ms = 20
        fine_onset_profile = compute_fine_onset_envelope(
            audio_samples,
            self.sample_rate,
            step_ms=fine_step_ms,
        )
        if not gen_cfg.energy_guidance:
            active_end_ms = song_length_ms
        self.last_active_end_ms = float(active_end_ms) if gen_cfg.energy_guidance else None

        if verbose:
            print(
                f"Prepared {n_windows} windows ({song_length_ms / 1000.0:.1f}s @ "
                f"{self.ms_per_sequence / 1000.0:.2f}s/window, lookback={gen_cfg.lookback:.2f}, "
                f"active_end={active_end_ms / 1000.0:.1f}s, window_samples={gen_cfg.window_samples})"
            )

        enc_hidden = self.precompute_encoder(frames, frame_times_ms, song_length_ms, gen_cfg.rating)

        if gen_cfg.seed is not None:
            random.seed(gen_cfg.seed)
            torch.manual_seed(gen_cfg.seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(gen_cfg.seed)

        if gen_cfg.timing_mode == "model":
            timing_events, timing_event_times = self._generate_timing_context(
                enc_hidden,
                frame_times_ms,
                song_length_ms,
                gen_cfg,
                verbose=verbose,
            )
            fallback_bpm = (
                float(gen_cfg.bpm)
                if (gen_cfg.bpm is not None and float(gen_cfg.bpm) > 0.0)
                else estimate_bpm_from_audio(audio_samples, self.sample_rate)
            )
            fixed_timings = estimate_timings_from_events(timing_events, default_bpm=fallback_bpm)
        else:
            auto_bpm_used = gen_cfg.bpm is None or float(gen_cfg.bpm) <= 0.0
            bpm = float(gen_cfg.bpm) if not auto_bpm_used else estimate_bpm_from_audio(audio_samples, self.sample_rate)
            bpm_r = round(float(bpm), 2)
            phase_ms = (
                estimate_beat_phase_ms(audio_samples, self.sample_rate, bpm_r)
                if (gen_cfg.auto_beat_phase and gen_cfg.offset_ms == 0)
                else 0
            )
            fixed_timings = [TimingEvent(time=0, bpm=bpm_r, beats=4.0)]
            if phase_ms > 0:
                fixed_timings.append(TimingEvent(time=phase_ms, bpm=bpm_r, beats=4.0))
            timing_chart = AffChart(header=AffHeader(audio_offset=gen_cfg.offset_ms), events=list(fixed_timings))
            timing_events, timing_event_times = self.aff_parser.parse_timing(
                timing_chart,
                song_length=song_length_ms,
            )
            if song_length_ms > 5000.0 and (not timing_event_times or timing_event_times[-1] < 0.5 * song_length_ms):
                raise RuntimeError(
                    f"Generated TIMING context unexpectedly truncated at "
                    f"{timing_event_times[-1] if timing_event_times else 0}ms for {song_length_ms:.0f}ms song."
                )

        target_atk_nps = expected_attack_nps_for_rating(gen_cfg.rating)
        target_max_fast_ratio = expected_fast_ratio_for_rating(gen_cfg.rating)
        if gen_cfg.style in ("stream", "sky_ground"):
            target_atk_nps *= 1.10
            target_max_fast_ratio = min(0.55, target_max_fast_ratio + 0.06)
        elif gen_cfg.style == "arc_heavy":
            target_atk_nps *= 0.80
        if gen_cfg.target_combo is not None and gen_cfg.target_combo > 0 and not gen_cfg.closed_loop_combo:
            default_c = _default_combo_for_rating(gen_cfg.rating, gen_cfg.diff_class, song_length_ms)
            combo_scale = float(np.clip(float(gen_cfg.target_combo) / float(max(1, default_c)), 0.70, 1.35))
            target_atk_nps *= combo_scale
        base_bpm_val = float(fixed_timings[0].bpm) if fixed_timings else 150.0
        beat_ms = 60000.0 / max(30.0, base_bpm_val)

        # Precompute energy- and timeline-weighted per-window combo budgets for closed-loop target_combo control
        use_closed_loop = bool(gen_cfg.closed_loop_combo and gen_cfg.target_combo is not None and gen_cfg.target_combo > 0)
        high_bpm_tick_scale = 0.78 if base_bpm_val >= 255.0 else 1.0
        prior_cpa_map = {
            "stream": 1.42 * high_bpm_tick_scale,
            "sky_ground": 1.52 * high_bpm_tick_scale,
            "balanced": 1.78 * high_bpm_tick_scale,
            "custom": 1.75 * high_bpm_tick_scale,
            "arc_heavy": 2.30 * high_bpm_tick_scale,
        }
        prior_cpa = max(1.12, float(prior_cpa_map.get(gen_cfg.style, 1.75 * high_bpm_tick_scale)))
        win_plan_weights: list[float] = []
        win_plan_dscale: list[float] = []
        win_plan_energy: list[float] = []
        win_plan_dur_s: list[float] = []
        for wi_p in range(n_windows):
            ft_p = float(frame_times_ms[wi_p].item())
            lb_p = gen_cfg.lookback * self.ms_per_sequence if (wi_p > 0 and gen_cfg.lookback > 0) else 0.0
            la_p = gen_cfg.lookahead * self.ms_per_sequence if (wi_p < n_windows - 1 and gen_cfg.lookahead > 0) else 0.0
            ws_p = ft_p + lb_p
            we_p = ft_p + self.ms_per_sequence - la_p
            if gen_cfg.energy_guidance:
                we_p = min(we_p, active_end_ms)
            dur_p = max(0.0, (we_p - ws_p) / float(MILISECONDS_PER_SECOND))
            if dur_p < 0.25:
                win_plan_weights.append(0.0)
                win_plan_dscale.append(1.0)
                win_plan_energy.append(0.0)
                win_plan_dur_s.append(0.0)
                continue
            eb0 = max(0, int(ws_p // energy_step_ms))
            eb1 = min(len(energy_profile), max(eb0 + 1, int(np.ceil(we_p / energy_step_ms))))
            en_p = float(np.mean(energy_profile[eb0:eb1])) if eb1 > eb0 else 0.0
            ds_p = 1.0
            if gen_cfg.timeline:
                ov_n = 0.0
                ov_d = 0.0
                for tseg in gen_cfg.timeline:
                    os_m = max(ws_p, float(tseg.start_ms))
                    oe_m = min(we_p, float(tseg.end_ms))
                    if oe_m > os_m:
                        ov_n += (oe_m - os_m) * float(tseg.density_scale)
                        ov_d += oe_m - os_m
                rem_m = max(0.0, (we_p - ws_p) - ov_d)
                ds_p = float(np.clip((ov_n + rem_m) / max(1.0, ov_d + rem_m), 0.55, 1.50))
            w_p = 0.0 if en_p < 0.06 else dur_p * float(np.clip(0.45 + 0.85 * en_p, 0.35, 1.35)) * ds_p
            win_plan_weights.append(w_p)
            win_plan_dscale.append(ds_p)
            win_plan_energy.append(en_p)
            win_plan_dur_s.append(dur_p)
        total_plan_weight = float(sum(win_plan_weights))

        if verbose:
            bpm_src = "auto_bpm, " if (gen_cfg.timing_mode != "model" and (gen_cfg.bpm is None or float(gen_cfg.bpm) <= 0.0)) else ""
            phase_str = f", auto_phase={fixed_timings[1].time}ms" if len(fixed_timings) > 1 else ""
            pat_str = f", patterns={list(gen_cfg.pattern_tags)}" if gen_cfg.pattern_tags else ""
            tl_str = f", timeline_segs={len(gen_cfg.timeline)}" if gen_cfg.timeline else ""
            cl_str = f", closed_loop_combo={gen_cfg.target_combo}" if use_closed_loop else ""
            ad_str = f", adaptive_samples={gen_cfg.adaptive_window_samples}" if gen_cfg.window_samples > 1 else ""
            print(
                f"Using timing BPM={fixed_timings[0].bpm} "
                f"({bpm_src}mode={gen_cfg.timing_mode}, offset={gen_cfg.offset_ms}ms{phase_str}{pat_str}{tl_str}{cl_str}{ad_str}, "
                f"beats={len(timing_event_times)})"
            )

        stop_ids = {self.tokenizer.eos_id, self.tokenizer.context_eos[ContextType.MAP]}
        candidates: list[list[Event]] = []
        win_bsz = max(1, int(gen_cfg.window_samples))

        for cand_idx in range(num_candidates):
            if gen_cfg.seed is not None:
                cand_seed = gen_cfg.seed + cand_idx
                random.seed(cand_seed)
                torch.manual_seed(cand_seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(cand_seed)

            map_events: list[Event] = []
            map_event_times: list[int] = []
            first_pass_accepts = 0
            total_drafts_run = 0
            windows_executed = 0

            iterator = (
                tqdm(range(n_windows), desc=f"Candidate {cand_idx + 1}/{num_candidates}", dynamic_ncols=True)
                if verbose
                else range(n_windows)
            )
            for wi in iterator:
                frame_time_ms = float(frame_times_ms[wi].item())
                trim_lookback = wi > 0 and gen_cfg.lookback > 0
                trim_lookahead = wi < n_windows - 1 and gen_cfg.lookahead > 0
                last_gen_ms = float(map_event_times[-1]) if map_event_times else frame_time_ms
                lb_ms = (
                    min(gen_cfg.lookback * self.ms_per_sequence, max(0.0, last_gen_ms - frame_time_ms + 20.0))
                    if trim_lookback
                    else 0.0
                )
                la_ms = gen_cfg.lookahead * self.ms_per_sequence if trim_lookahead else 0.0

                prefix = self._build_special_prefix_tokens(gen_cfg, frame_time_ms, song_length_ms)

                win_timings = self._slice_events_by_time(
                    timing_events,
                    timing_event_times,
                    frame_time_ms,
                    frame_time_ms + self.ms_per_sequence,
                )
                timing_tokens = self._encode_events_relative(win_timings, frame_time_ms)
                max_timing_tok = max(16, self.tgt_seq_len // 4)
                if len(timing_tokens) > max_timing_tok:
                    timing_tokens = timing_tokens[:max_timing_tok]
                timing_block = (
                    [self.tokenizer.context_sos[ContextType.TIMING]]
                    + timing_tokens
                    + [self.tokenizer.context_eos[ContextType.TIMING]]
                )

                lb_indices = (
                    [
                        idx
                        for idx, t in enumerate(map_event_times)
                        if frame_time_ms <= t < frame_time_ms + lb_ms
                    ]
                    if lb_ms > 0
                    else []
                )
                max_lb = max(16, self.tgt_seq_len // 3)
                if len(lb_indices) > max_lb:
                    lb_indices = lb_indices[-max_lb:]
                lookback_evs = [map_events[idx] for idx in lb_indices]
                lb_tokens = self._encode_events_relative(lookback_evs, frame_time_ms)
                pre_end_idx = lb_indices[0] if lb_indices else len(map_events)
                carry_colors, carry_holds, carry_streak_ms = self._compute_carry_state(
                    map_events[:pre_end_idx],
                    frame_time_ms,
                    max_hold_ms=gen_cfg.max_hold_ms,
                )

                if (
                    gen_cfg.energy_guidance
                    and (frame_time_ms + lb_ms) > (active_end_ms + 300.0)
                    and not carry_colors
                    and not carry_holds
                ):
                    break

                b_start = max(0, int(frame_time_ms // energy_step_ms))
                b_end = min(len(energy_profile), max(b_start + 1, int(np.ceil((frame_time_ms + self.ms_per_sequence) / energy_step_ms))))
                win_energy_slice = energy_profile[b_start:b_end]
                win_onset_slice = onset_profile[b_start:b_end]
                fb_start = max(0, int(frame_time_ms // fine_step_ms))
                fb_end = min(len(fine_onset_profile), max(fb_start + 1, int(np.ceil((frame_time_ms + self.ms_per_sequence) / fine_step_ms))))
                win_fine_onset_slice = fine_onset_profile[fb_start:fb_end]
                eval_b0 = max(b_start, int((frame_time_ms + lb_ms) // energy_step_ms))
                eval_end_ms = min(frame_time_ms + self.ms_per_sequence, active_end_ms) if gen_cfg.energy_guidance else (frame_time_ms + self.ms_per_sequence)
                eval_b1 = min(len(energy_profile), max(eval_b0 + 1, int(np.ceil(eval_end_ms / energy_step_ms))))
                win_energy = float(np.mean(energy_profile[eval_b0:eval_b1])) if eval_b1 > eval_b0 else 0.0

                active_end_rel_ms: Optional[int] = None
                if gen_cfg.energy_guidance and active_end_ms < (frame_time_ms + self.ms_per_sequence):
                    active_end_rel_ms = int(round(active_end_ms - frame_time_ms))

                cutoff_win = (
                    frame_time_ms + (1.0 - gen_cfg.lookahead) * self.ms_per_sequence
                    if trim_lookahead
                    else frame_time_ms + self.ms_per_sequence
                )
                eff_win_end_ms = min(cutoff_win, active_end_ms if gen_cfg.energy_guidance else cutoff_win)

                # Closed-loop combo control: track cumulative combo vs remaining energy-weighted song budget
                win_target_atk_nps = target_atk_nps
                win_target_combo: Optional[float] = None
                combo_pressure = 0.0
                if use_closed_loop and total_plan_weight > 0.0 and win_plan_weights[wi] > 0.0:
                    cum_combo, cum_attacks = self._estimate_events_combo(
                        map_events,
                        fixed_timings,
                        0.0,
                        frame_time_ms + lb_ms,
                    )
                    rem_combo = max(0.0, float(gen_cfg.target_combo) - float(cum_combo))
                    rem_weight = float(sum(win_plan_weights[wi:]))
                    win_w = win_plan_weights[wi]
                    win_target_combo = rem_combo * (win_w / max(rem_weight, 1e-6))
                    obs_cpa = (float(cum_combo) + 45.0 * prior_cpa) / max(1.0, float(cum_attacks) + 45.0)
                    expected_natural_rem = target_atk_nps * obs_cpa * rem_weight
                    pressure_ratio = rem_combo / max(20.0, expected_natural_rem)
                    combo_pressure = float(np.clip(math.log(max(0.25, pressure_ratio)), -0.70, 0.85))
                    win_dur_eff = max(0.5, (eff_win_end_ms - (frame_time_ms + lb_ms)) / float(MILISECONDS_PER_SECOND))
                    energy_fac_w = float(np.clip(0.45 + 0.85 * win_energy, 0.35, 1.35))
                    raw_atk_nps = (win_target_combo / win_dur_eff) / max(1.08, obs_cpa)
                    win_target_atk_nps = float(
                        np.clip(
                            raw_atk_nps / max(0.35, energy_fac_w * win_plan_dscale[wi]),
                            max(1.2, 0.45 * target_atk_nps),
                            min(15.0, 2.25 * target_atk_nps),
                        )
                    )

                prompt = prefix + timing_block + [self.tokenizer.context_sos[ContextType.MAP]] + lb_tokens

                def _score_draft(d_evs: list[Event]) -> tuple[float, bool]:
                    return self._score_window_draft_detailed(
                        d_evs,
                        frame_time_ms=frame_time_ms,
                        lb_ms=lb_ms,
                        win_end_ms=eff_win_end_ms,
                        win_energy=win_energy,
                        win_onset_slice=win_onset_slice,
                        energy_step_ms=energy_step_ms,
                        target_attack_nps=win_target_atk_nps,
                        beat_ms=beat_ms,
                        max_hold_ms=gen_cfg.max_hold_ms,
                        initial_open_colors=carry_colors,
                        initial_open_holds=carry_holds,
                        coord_scale=float(self.coord_scale),
                        max_fast_ratio=target_max_fast_ratio,
                        win_fine_onset_slice=win_fine_onset_slice,
                        fine_step_ms=fine_step_ms,
                        pattern_tags=gen_cfg.pattern_tags,
                        reference_profile=gen_cfg.reference_profile,
                        target_rating=gen_cfg.rating,
                        timeline=gen_cfg.timeline,
                        win_target_combo=win_target_combo,
                        timings=fixed_timings,
                    )

                def _run_batch(bsz_req: int) -> list[list[Event]]:
                    tok_lists = self._generate_window_context_batch(
                        enc_hidden[wi],
                        prompt,
                        batch_size=bsz_req,
                        context_type=ContextType.MAP,
                        lookback_time_ms=lb_ms,
                        lookahead_time_ms=la_ms,
                        gen_cfg=gen_cfg,
                        initial_open_colors=carry_colors,
                        initial_open_holds=carry_holds,
                        initial_arc_streak_ms=carry_streak_ms,
                        window_energy_profile=win_energy_slice if gen_cfg.energy_guidance else None,
                        energy_step_ms=energy_step_ms,
                        target_attack_nps=win_target_atk_nps if gen_cfg.energy_guidance else None,
                        beat_ms=beat_ms if gen_cfg.energy_guidance else None,
                        active_end_rel_ms=active_end_rel_ms,
                        frame_time_ms=frame_time_ms,
                        combo_pressure=combo_pressure,
                    )
                    return [
                        self._decode_tokens_absolute(
                            self._strip_trailing_boundary_tokens(toks, ContextType.MAP, lb_ms, la_ms),
                            frame_time_ms,
                            stop_ids,
                        )
                        for toks in tok_lists
                    ]

                windows_executed += 1
                has_explicit_tl_pat = any(
                    seg.pattern_tags and seg.start_ms < eff_win_end_ms and seg.end_ms > (frame_time_ms + lb_ms)
                    for seg in gen_cfg.timeline
                )

                if win_bsz == 1 or (gen_cfg.energy_guidance and gen_cfg.adaptive_window_samples and win_energy < 0.16):
                    decoded = _run_batch(1)[0]
                    total_drafts_run += 1
                    first_pass_accepts += 1
                elif gen_cfg.adaptive_window_samples:
                    # Two-stage adaptive resampling: fast single-draft probe first; batch-resample only if needed
                    probe_draft = _run_batch(1)[0]
                    total_drafts_run += 1
                    probe_sc, probe_clean = _score_draft(probe_draft)
                    eff_thresh = float(gen_cfg.adaptive_score_threshold) + (0.25 if has_explicit_tl_pat else 0.0)
                    if probe_clean and probe_sc >= eff_thresh:
                        decoded = probe_draft
                        first_pass_accepts += 1
                    else:
                        extra_drafts = _run_batch(win_bsz - 1)
                        total_drafts_run += len(extra_drafts)
                        all_scored = [(probe_sc, probe_draft)] + [(_score_draft(d)[0], d) for d in extra_drafts]
                        decoded = max(all_scored, key=lambda x: x[0])[1]
                else:
                    decoded_drafts = _run_batch(win_bsz)
                    total_drafts_run += len(decoded_drafts)
                    decoded = max(decoded_drafts, key=lambda d: _score_draft(d)[0])

                map_events.extend(decoded)
                update_event_times(
                    map_events,
                    map_event_times,
                    end_time=frame_time_ms + self.ms_per_sequence,
                    types_first=False,
                )
                if trim_lookahead:
                    cutoff = frame_time_ms + (1.0 - gen_cfg.lookahead) * self.ms_per_sequence
                    self._trim_events_after(map_events, map_event_times, cutoff)

            if verbose and windows_executed > 0:
                if win_bsz > 1 and gen_cfg.adaptive_window_samples:
                    full_drafts = windows_executed * win_bsz
                    print(
                        f"[AdaptiveResample] Candidate {cand_idx + 1}/{num_candidates}: "
                        f"{first_pass_accepts}/{windows_executed} windows accepted on 1st pass "
                        f"({total_drafts_run}/{full_drafts} drafts run, {full_drafts / max(1, total_drafts_run):.2f}x draft reduction)"
                    )
                if use_closed_loop:
                    est_c, est_a = self._estimate_events_combo(
                        map_events,
                        fixed_timings,
                        0.0,
                        active_end_ms if gen_cfg.energy_guidance else song_length_ms,
                    )
                    diff_c = est_c - int(gen_cfg.target_combo)
                    pct_c = 100.0 * diff_c / max(1, int(gen_cfg.target_combo))
                    print(
                        f"[ClosedLoopCombo] Candidate {cand_idx + 1}/{num_candidates}: "
                        f"raw est_combo={est_c} (attacks={est_a}) vs target={gen_cfg.target_combo} ({diff_c:+d}, {pct_c:+.1f}%)"
                    )

            if gen_cfg.energy_guidance:
                max_t_keep = min(song_length_ms + 500.0, active_end_ms + 50.0)
                candidates.append([ev for ev, t in zip(map_events, map_event_times) if 0 <= t <= max_t_keep])
            else:
                candidates.append(self._clip_song_bounds(map_events, map_event_times, song_length_ms))

        return candidates, fixed_timings

    def prepare_targeted_audio_windows(
        self,
        audio_path: str | Path,
        *,
        span_start_ms: float,
        span_end_ms: float,
        context_ms: float = 3500.0,
        lookback: float = 0.2,
    ) -> tuple[np.ndarray, torch.Tensor, torch.Tensor, float]:
        """Load audio and slice ONLY the minimal windows covering [span_start_ms - context_ms, span_end_ms]."""
        audio_samples = load_audio_file(
            str(audio_path),
            self.sample_rate,
            speed=1.0,
            normalize=True,
        )
        song_length_ms = float(get_song_length(audio_samples, self.sample_rate))

        rem = len(audio_samples) % self.hop_length
        if rem != 0 or len(audio_samples) == 0:
            pad_len = self.hop_length - rem if len(audio_samples) > 0 else self.hop_length
            padded = np.pad(audio_samples, [0, pad_len])
        else:
            padded = audio_samples

        frames_2d = np.reshape(padded, (-1, self.hop_length))
        num_frames = frames_2d.shape[0]
        frames_per_ms = self.sample_rate / self.hop_length / MILISECONDS_PER_SECOND

        max_ctx_ms = 0.35 * self.ms_per_sequence
        eff_ctx_ms = min(max(0.0, float(context_ms)), max_ctx_ms)
        first_start_ms = max(0.0, float(span_start_ms) - eff_ctx_ms)
        target_end_ms = min(song_length_ms, float(span_end_ms))

        effective_span = max(0.05, 1.0 - max(0.0, lookback))
        stride_frames = max(1, int(round(effective_span * self.frame_seq_len)))

        window_list: list[np.ndarray] = []
        frame_times: list[float] = []
        start_frame = max(0, min(max(0, num_frames - 1), int(round(first_start_ms * frames_per_ms))))
        while True:
            end_frame = min(start_frame + self.frame_seq_len, num_frames)
            chunk = frames_2d[start_frame:end_frame]
            if chunk.shape[0] < self.frame_seq_len:
                buf = np.zeros((self.frame_seq_len, self.hop_length), dtype=np.float32)
                buf[: chunk.shape[0]] = chunk
                chunk = buf
            ft_ms = float(start_frame / frames_per_ms)
            window_list.append(chunk.reshape(-1).astype(np.float32))
            frame_times.append(ft_ms)
            if (ft_ms + self.ms_per_sequence) >= (target_end_ms - 10.0):
                break
            start_frame += stride_frames
            if start_frame >= num_frames:
                break

        frames_tensor = torch.from_numpy(np.stack(window_list, axis=0)).to(torch.float32)
        frame_times_tensor = torch.tensor(frame_times, dtype=torch.float32)
        return audio_samples, frames_tensor, frame_times_tensor, song_length_ms

    def generate_inpaint_candidates(
        self,
        audio_path: str | Path,
        base_chart: AffChart,
        *,
        inpaint_start_ms: int,
        inpaint_end_ms: int,
        gen_cfg: ArcaeaGenerationConfig,
        num_candidates: int = 1,
        context_ms: int = 3500,
        section_target_combo: Optional[int] = None,
        verbose: bool = True,
    ) -> tuple[list[list[Event]], list[TimingEvent]]:
        """Regenerate ONLY [inpaint_start_ms, inpaint_end_ms) conditioned on existing chart prefix & exact original timings."""
        from .aff_postprocessor import extract_prefix_subchart

        s_ms = max(0, int(inpaint_start_ms))
        e_ms = int(inpaint_end_ms)
        if e_ms <= s_ms + 200:
            raise ValueError(f"Inpaint span must be > 200ms, got [{s_ms}ms, {e_ms}ms]")

        audio_samples, frames, frame_times_ms, song_length_ms = self.prepare_targeted_audio_windows(
            audio_path,
            span_start_ms=float(s_ms),
            span_end_ms=float(e_ms),
            context_ms=float(context_ms),
            lookback=gen_cfg.lookback,
        )
        e_ms = min(e_ms, int(round(song_length_ms)))
        n_windows = frames.shape[0]
        energy_step_ms = 250
        energy_profile, onset_profile, _ = compute_audio_energy_profile(
            audio_samples,
            self.sample_rate,
            step_ms=energy_step_ms,
        )
        fine_step_ms = 20
        fine_onset_profile = compute_fine_onset_envelope(
            audio_samples,
            self.sample_rate,
            step_ms=fine_step_ms,
        )

        base_timings = base_chart.root_timings()
        if not base_timings:
            est_bpm = (
                float(gen_cfg.bpm)
                if (gen_cfg.bpm is not None and float(gen_cfg.bpm) > 0.0)
                else estimate_bpm_from_audio(audio_samples, self.sample_rate)
            )
            base_timings = [TimingEvent(time=0, bpm=round(est_bpm, 2), beats=4.0)]

        timing_chart = AffChart(header=copy.deepcopy(base_chart.header), events=list(base_timings))
        timing_events, timing_event_times = self.aff_parser.parse_timing(
            timing_chart,
            song_length=song_length_ms,
        )

        # Extract prefix lookback notes from [first_window_start, s_ms) so generation continues seamlessly
        first_ft_ms = float(frame_times_ms[0].item())
        prefix_events: list[Event] = []
        prefix_times: list[int] = []
        if s_ms > first_ft_ms + 50.0:
            sub_prefix = extract_prefix_subchart(base_chart, int(round(first_ft_ms)), s_ms)
            prefix_events, prefix_times = self.aff_parser.parse(
                sub_prefix,
                emit_traces=False,
                include_noinput=False,
            )

        if verbose:
            print(
                f"[Inpaint] Span={s_ms / 1000.0:.2f}s..{e_ms / 1000.0:.2f}s ({(e_ms - s_ms) / 1000.0:.2f}s) | "
                f"Targeted windows={n_windows} (vs full song {song_length_ms / 1000.0:.1f}s) | "
                f"Prefix events={len(prefix_events)} | BPM={base_timings[0].bpm}"
            )

        enc_hidden = self.precompute_encoder(frames, frame_times_ms, song_length_ms, gen_cfg.rating)

        target_atk_nps = expected_attack_nps_for_rating(gen_cfg.rating)
        target_max_fast_ratio = expected_fast_ratio_for_rating(gen_cfg.rating)
        if gen_cfg.style in ("stream", "sky_ground"):
            target_atk_nps *= 1.10
            target_max_fast_ratio = min(0.55, target_max_fast_ratio + 0.06)
        elif gen_cfg.style == "arc_heavy":
            target_atk_nps *= 0.80

        base_bpm_val = float(base_timings[0].bpm) if base_timings else 150.0
        beat_ms = 60000.0 / max(30.0, base_bpm_val)
        stop_ids = {self.tokenizer.eos_id, self.tokenizer.context_eos[ContextType.MAP]}
        win_bsz = max(1, int(gen_cfg.window_samples))
        candidates: list[list[Event]] = []

        # Per-window weights for optional section_target_combo
        span_weights: list[float] = []
        for wi_p in range(n_windows):
            ft_p = float(frame_times_ms[wi_p].item())
            ws_p = float(s_ms) if wi_p == 0 else max(float(s_ms), ft_p + gen_cfg.lookback * self.ms_per_sequence)
            we_p = min(float(e_ms), ft_p + self.ms_per_sequence)
            dur_p = max(0.0, (we_p - ws_p) / float(MILISECONDS_PER_SECOND))
            eb0 = max(0, int(ws_p // energy_step_ms))
            eb1 = min(len(energy_profile), max(eb0 + 1, int(np.ceil(we_p / energy_step_ms))))
            en_p = float(np.mean(energy_profile[eb0:eb1])) if eb1 > eb0 else 0.5
            span_weights.append(dur_p * float(np.clip(0.45 + 0.85 * en_p, 0.35, 1.35)))
        total_span_w = float(sum(span_weights))

        for cand_idx in range(num_candidates):
            if gen_cfg.seed is not None:
                cand_seed = gen_cfg.seed + cand_idx
                random.seed(cand_seed)
                torch.manual_seed(cand_seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(cand_seed)

            map_events: list[Event] = list(prefix_events)
            map_event_times: list[int] = list(prefix_times)

            iterator = (
                tqdm(range(n_windows), desc=f"Inpaint {cand_idx + 1}/{num_candidates}", dynamic_ncols=True)
                if verbose
                else range(n_windows)
            )
            for wi in iterator:
                frame_time_ms = float(frame_times_ms[wi].item())
                if wi == 0:
                    lb_ms = max(0.0, float(s_ms) - frame_time_ms)
                else:
                    last_gen_ms = float(map_event_times[-1]) if map_event_times else frame_time_ms
                    lb_ms = min(gen_cfg.lookback * self.ms_per_sequence, max(0.0, last_gen_ms - frame_time_ms + 20.0))

                prefix = self._build_special_prefix_tokens(gen_cfg, frame_time_ms, song_length_ms)
                win_timings = self._slice_events_by_time(
                    timing_events,
                    timing_event_times,
                    frame_time_ms,
                    frame_time_ms + self.ms_per_sequence,
                )
                timing_tokens = self._encode_events_relative(win_timings, frame_time_ms)
                max_timing_tok = max(16, self.tgt_seq_len // 4)
                if len(timing_tokens) > max_timing_tok:
                    timing_tokens = timing_tokens[:max_timing_tok]
                timing_block = (
                    [self.tokenizer.context_sos[ContextType.TIMING]]
                    + timing_tokens
                    + [self.tokenizer.context_eos[ContextType.TIMING]]
                )

                lb_indices = (
                    [
                        idx
                        for idx, t in enumerate(map_event_times)
                        if frame_time_ms <= t < frame_time_ms + lb_ms
                    ]
                    if lb_ms > 0
                    else []
                )
                max_lb = max(16, self.tgt_seq_len // 3)
                if len(lb_indices) > max_lb:
                    lb_indices = lb_indices[-max_lb:]
                lookback_evs = [map_events[idx] for idx in lb_indices]
                lb_tokens = self._encode_events_relative(lookback_evs, frame_time_ms)

                # Start window 0 with clean free hands (prefix holds/arcs were clipped at s_ms)
                if wi == 0:
                    carry_colors, carry_holds, carry_streak_ms = set(), {}, 0
                else:
                    pre_end_idx = lb_indices[0] if lb_indices else len(map_events)
                    carry_colors, carry_holds, carry_streak_ms = self._compute_carry_state(
                        map_events[:pre_end_idx],
                        frame_time_ms,
                        max_hold_ms=gen_cfg.max_hold_ms,
                    )

                b_start = max(0, int(frame_time_ms // energy_step_ms))
                b_end = min(len(energy_profile), max(b_start + 1, int(np.ceil((frame_time_ms + self.ms_per_sequence) / energy_step_ms))))
                win_energy_slice = energy_profile[b_start:b_end]
                win_onset_slice = onset_profile[b_start:b_end]
                fb_start = max(0, int(frame_time_ms // fine_step_ms))
                fb_end = min(len(fine_onset_profile), max(fb_start + 1, int(np.ceil((frame_time_ms + self.ms_per_sequence) / fine_step_ms))))
                win_fine_onset_slice = fine_onset_profile[fb_start:fb_end]

                eff_win_end_ms = min(float(e_ms), frame_time_ms + self.ms_per_sequence)
                eval_b0 = max(b_start, int((frame_time_ms + lb_ms) // energy_step_ms))
                eval_b1 = min(len(energy_profile), max(eval_b0 + 1, int(np.ceil(eff_win_end_ms / energy_step_ms))))
                win_energy = float(np.mean(energy_profile[eval_b0:eval_b1])) if eval_b1 > eval_b0 else 0.5

                # Cleanly close open holds/arcs and emit EOS at inpaint_end_ms on final window
                active_end_rel_ms: Optional[int] = None
                if float(e_ms) < (frame_time_ms + self.ms_per_sequence):
                    active_end_rel_ms = max(int(round(lb_ms)) + 100, int(round(float(e_ms) - frame_time_ms - 25.0)))

                win_target_atk_nps = target_atk_nps
                win_target_combo: Optional[float] = None
                combo_pressure = 0.0
                if section_target_combo is not None and section_target_combo > 0 and total_span_w > 0.0 and span_weights[wi] > 0.0:
                    cur_infill_c, _ = self._estimate_events_combo(
                        map_events,
                        base_timings,
                        float(s_ms),
                        frame_time_ms + lb_ms,
                    )
                    rem_c = max(0.0, float(section_target_combo) - float(cur_infill_c))
                    rem_w = float(sum(span_weights[wi:]))
                    win_target_combo = rem_c * (span_weights[wi] / max(rem_w, 1e-6))
                    win_dur_s = max(0.5, (eff_win_end_ms - (frame_time_ms + lb_ms)) / float(MILISECONDS_PER_SECOND))
                    prior_cpa = 1.45 if gen_cfg.style == "stream" else 1.75
                    raw_nps = (win_target_combo / win_dur_s) / prior_cpa
                    win_target_atk_nps = float(np.clip(raw_nps, max(1.2, 0.45 * target_atk_nps), min(15.0, 2.25 * target_atk_nps)))
                    combo_pressure = float(np.clip(math.log(max(0.25, raw_nps / max(1.0, target_atk_nps))), -0.70, 0.85))

                prompt = prefix + timing_block + [self.tokenizer.context_sos[ContextType.MAP]] + lb_tokens

                def _score_infill_draft(d_evs: list[Event]) -> tuple[float, bool]:
                    return self._score_window_draft_detailed(
                        d_evs,
                        frame_time_ms=frame_time_ms,
                        lb_ms=lb_ms,
                        win_end_ms=eff_win_end_ms,
                        win_energy=win_energy,
                        win_onset_slice=win_onset_slice,
                        energy_step_ms=energy_step_ms,
                        target_attack_nps=win_target_atk_nps,
                        beat_ms=beat_ms,
                        max_hold_ms=gen_cfg.max_hold_ms,
                        initial_open_colors=carry_colors,
                        initial_open_holds=carry_holds,
                        coord_scale=float(self.coord_scale),
                        max_fast_ratio=target_max_fast_ratio,
                        win_fine_onset_slice=win_fine_onset_slice,
                        fine_step_ms=fine_step_ms,
                        pattern_tags=gen_cfg.pattern_tags,
                        reference_profile=gen_cfg.reference_profile,
                        target_rating=gen_cfg.rating,
                        timeline=gen_cfg.timeline,
                        win_target_combo=win_target_combo,
                        timings=base_timings,
                    )

                def _run_infill_batch(bsz_req: int) -> list[list[Event]]:
                    tok_lists = self._generate_window_context_batch(
                        enc_hidden[wi],
                        prompt,
                        batch_size=bsz_req,
                        context_type=ContextType.MAP,
                        lookback_time_ms=lb_ms,
                        lookahead_time_ms=0.0,
                        gen_cfg=gen_cfg,
                        initial_open_colors=carry_colors,
                        initial_open_holds=carry_holds,
                        initial_arc_streak_ms=carry_streak_ms,
                        window_energy_profile=win_energy_slice if gen_cfg.energy_guidance else None,
                        energy_step_ms=energy_step_ms,
                        target_attack_nps=win_target_atk_nps if gen_cfg.energy_guidance else None,
                        beat_ms=beat_ms if gen_cfg.energy_guidance else None,
                        active_end_rel_ms=active_end_rel_ms,
                        frame_time_ms=frame_time_ms,
                        combo_pressure=combo_pressure,
                    )
                    return [
                        self._decode_tokens_absolute(
                            self._strip_trailing_boundary_tokens(toks, ContextType.MAP, lb_ms, 0.0),
                            frame_time_ms,
                            stop_ids,
                        )
                        for toks in tok_lists
                    ]

                # Inpaint covers only 1-3 windows (already super fast), so use full win_bsz unless adaptive passes very cleanly
                if win_bsz == 1:
                    decoded = _run_infill_batch(1)[0]
                elif gen_cfg.adaptive_window_samples:
                    probe = _run_infill_batch(1)[0]
                    p_sc, p_clean = _score_infill_draft(probe)
                    if p_clean and p_sc >= (float(gen_cfg.adaptive_score_threshold) + 0.35):
                        decoded = probe
                    else:
                        extras = _run_infill_batch(win_bsz - 1)
                        all_sc = [(p_sc, probe)] + [(_score_infill_draft(d)[0], d) for d in extras]
                        decoded = max(all_sc, key=lambda x: x[0])[1]
                else:
                    drafts = _run_infill_batch(win_bsz)
                    decoded = max(drafts, key=lambda d: _score_infill_draft(d)[0])

                map_events.extend(decoded)
                update_event_times(
                    map_events,
                    map_event_times,
                    end_time=frame_time_ms + self.ms_per_sequence,
                    types_first=False,
                )

            # Keep ONLY newly generated events inside [s_ms, e_ms]
            infill_only = [
                ev for ev, t in zip(map_events, map_event_times)
                if s_ms <= t <= e_ms
            ]
            candidates.append(infill_only)

        return candidates, base_timings
