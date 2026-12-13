"""Automatic song structure analysis (intro / verse / buildup / chorus / bridge / outro) for timeline-guided charting."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Optional

import numpy as np

from .arcaea_generator import (
    compute_audio_energy_profile,
    estimate_beat_phase_ms,
    estimate_bpm_from_audio,
)

CANONICAL_SECTIONS = ("intro", "verse", "buildup", "chorus", "bridge", "outro")

_ALLIN1_LABEL_MAP: dict[str, str] = {
    "start": "intro",
    "intro": "intro",
    "verse": "verse",
    "pre-chorus": "buildup",
    "prechorus": "buildup",
    "buildup": "buildup",
    "build": "buildup",
    "chorus": "chorus",
    "drop": "chorus",
    "bridge": "bridge",
    "break": "bridge",
    "interlude": "bridge",
    "inst": "verse",
    "instrumental": "verse",
    "solo": "chorus",
    "outro": "outro",
    "end": "outro",
}


@dataclasses.dataclass
class SongSection:
    """Detected structural section of a song with timing, energy, and musical role."""

    start_s: float
    end_s: float
    label: str  # intro | verse | buildup | chorus | bridge | outro
    energy: float  # 0.0 .. ~1.25 normalized RMS+onset intensity
    onset_density: float  # 0.0 .. ~1.25 mean onset flux
    repetition: float = 0.0  # 0.0 .. 1.0 harmonic self-similarity to other sections
    is_climax: bool = False

    def to_dict(self) -> dict:
        return {
            "start_s": round(float(self.start_s), 2),
            "end_s": round(float(self.end_s), 2),
            "label": str(self.label),
            "energy": round(float(self.energy), 3),
            "onset_density": round(float(self.onset_density), 3),
            "repetition": round(float(self.repetition), 3),
            "is_climax": bool(self.is_climax),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "SongSection":
        lbl = str(data.get("label", "verse")).strip().lower()
        if lbl not in CANONICAL_SECTIONS:
            lbl = _ALLIN1_LABEL_MAP.get(lbl, "verse")
        return cls(
            start_s=float(data.get("start_s", 0.0)),
            end_s=float(data.get("end_s", 0.0)),
            label=lbl,
            energy=float(data.get("energy", 0.5)),
            onset_density=float(data.get("onset_density", 0.5)),
            repetition=float(data.get("repetition", 0.0)),
            is_climax=bool(data.get("is_climax", False)),
        )


def _load_mono_audio(audio_source: str | Path | np.ndarray, sample_rate: int = 16000) -> tuple[np.ndarray, int]:
    if isinstance(audio_source, np.ndarray):
        return np.asarray(audio_source, dtype=np.float32).reshape(-1), int(sample_rate)
    p = Path(audio_source)
    if not p.is_file():
        raise FileNotFoundError(f"Audio file not found: {p}")
    try:
        import librosa

        y, sr = librosa.load(str(p), sr=sample_rate, mono=True)
        return np.asarray(y, dtype=np.float32).reshape(-1), int(sr)
    except Exception:
        import soundfile as sf

        y, sr = sf.read(str(p), dtype="float32", always_2d=False)
        if y.ndim > 1:
            y = np.mean(y, axis=1, dtype=np.float32)
        return np.asarray(y, dtype=np.float32).reshape(-1), int(sr)


def _slice_profile_stats(
    profile: np.ndarray,
    start_s: float,
    end_s: float,
    step_ms: int = 250,
) -> float:
    if len(profile) == 0:
        return 0.5
    i0 = max(0, int(np.floor((start_s * 1000.0) / float(step_ms))))
    i1 = min(len(profile), max(i0 + 1, int(np.ceil((end_s * 1000.0) / float(step_ms)))))
    return float(np.mean(profile[i0:i1])) if i1 > i0 else 0.0


def _try_allin1_sections(
    audio_path: Path,
    energy_profile: np.ndarray,
    onset_profile: np.ndarray,
    active_end_s: float,
    energy_step_ms: int,
) -> Optional[list[SongSection]]:
    import allin1  # type: ignore[import-not-found]

    result = allin1.analyze(str(audio_path))
    raw_segs = getattr(result, "segments", None)
    if not raw_segs:
        return None
    sections: list[SongSection] = []
    for seg in raw_segs:
        s = max(0.0, float(getattr(seg, "start", 0.0)))
        e = min(active_end_s, float(getattr(seg, "end", active_end_s)))
        if e - s < 0.8:
            continue
        raw_lbl = str(getattr(seg, "label", "verse")).strip().lower()
        lbl = _ALLIN1_LABEL_MAP.get(raw_lbl, "verse")
        en = _slice_profile_stats(energy_profile, s, e, energy_step_ms)
        od = _slice_profile_stats(onset_profile, s, e, energy_step_ms)
        sections.append(SongSection(start_s=s, end_s=e, label=lbl, energy=en, onset_density=od))
    if not sections:
        return None
    choruses = [sec for sec in sections if sec.label == "chorus"]
    if choruses:
        max(choruses, key=lambda x: x.energy).is_climax = True
    else:
        max(sections, key=lambda x: x.energy).is_climax = True
    return sections


def _analyze_dsp_structure(
    samples: np.ndarray,
    sr: int,
    *,
    bpm: float,
    phase_ms: int,
    energy_profile: np.ndarray,
    onset_profile: np.ndarray,
    active_end_s: float,
    energy_step_ms: int = 250,
) -> list[SongSection]:
    """Bar-aligned chroma + MFCC + energy recurrence segmentation without external model weights."""
    if active_end_s <= 0.5:
        return [SongSection(start_s=0.0, end_s=max(0.5, len(samples) / float(max(1, sr))), label="verse", energy=0.5, onset_density=0.5)]

    bar_s = 4.0 * 60.0 / max(40.0, float(bpm))
    phase_s = max(0.0, min(bar_s * 0.5, float(phase_ms) / 1000.0))

    # Build bar grid spanning [0, active_end_s]
    bar_edges: list[float] = [0.0]
    t = phase_s + bar_s if phase_s > 0.05 else bar_s
    while t < active_end_s - 0.35 * bar_s:
        bar_edges.append(float(t))
        t += bar_s
    bar_edges.append(float(active_end_s))
    n_bars = len(bar_edges) - 1

    # Very short clip fallback (< 6 bars or < 14s)
    if n_bars < 6 or active_end_s < 14.0:
        mid = active_end_s * 0.5
        if active_end_s < 8.0:
            en = _slice_profile_stats(energy_profile, 0.0, active_end_s, energy_step_ms)
            od = _slice_profile_stats(onset_profile, 0.0, active_end_s, energy_step_ms)
            return [SongSection(0.0, active_end_s, "chorus", en, od, repetition=0.0, is_climax=True)]
        e1 = _slice_profile_stats(energy_profile, 0.0, mid, energy_step_ms)
        o1 = _slice_profile_stats(onset_profile, 0.0, mid, energy_step_ms)
        e2 = _slice_profile_stats(energy_profile, mid, active_end_s, energy_step_ms)
        o2 = _slice_profile_stats(onset_profile, mid, active_end_s, energy_step_ms)
        l1, l2 = ("intro", "chorus") if e2 >= e1 + 0.08 else ("chorus", "outro") if e1 >= e2 + 0.08 else ("verse", "chorus")
        return [
            SongSection(0.0, mid, l1, e1, o1, is_climax=(l1 == "chorus" and e1 >= e2)),
            SongSection(mid, active_end_s, l2, e2, o2, is_climax=(l2 == "chorus" and e2 >= e1)),
        ]

    # Extract bar-synchronized chroma, MFCC, energy, and onset features
    bar_energy = np.zeros(n_bars, dtype=np.float32)
    bar_onset = np.zeros(n_bars, dtype=np.float32)
    for bi in range(n_bars):
        bar_energy[bi] = _slice_profile_stats(energy_profile, bar_edges[bi], bar_edges[bi + 1], energy_step_ms)
        bar_onset[bi] = _slice_profile_stats(onset_profile, bar_edges[bi], bar_edges[bi + 1], energy_step_ms)

    bar_chroma = np.zeros((12, n_bars), dtype=np.float32)
    bar_mfcc = np.zeros((13, n_bars), dtype=np.float32)
    used_librosa = False
    try:
        import librosa

        hop = 512
        active_samples = samples[: min(len(samples), int(np.ceil(active_end_s * sr)))]
        if len(active_samples) >= 2048:
            S = np.abs(librosa.stft(active_samples, n_fft=2048, hop_length=hop))
            chroma = librosa.feature.chroma_stft(S=S**2, sr=sr)
            mfcc = librosa.feature.mfcc(S=librosa.power_to_db(librosa.feature.melspectrogram(S=S**2, sr=sr) + 1e-8), n_mfcc=13)
            frame_t = np.arange(S.shape[1], dtype=np.float32) * (hop / float(sr))
            for bi in range(n_bars):
                m = (frame_t >= bar_edges[bi]) & (frame_t < bar_edges[bi + 1])
                if np.any(m):
                    c_vec = np.mean(chroma[:, m], axis=1)
                    cn = float(np.linalg.norm(c_vec))
                    bar_chroma[:, bi] = (c_vec / cn) if cn > 1e-6 else 0.0
                    bar_mfcc[:, bi] = np.mean(mfcc[:, m], axis=1)
            used_librosa = True
    except Exception:
        used_librosa = False

    # Normalize MFCC across song so energy + timbre + harmony contribute in balance
    if used_librosa:
        mfcc_std = np.std(bar_mfcc, axis=1, keepdims=True) + 1e-5
        mfcc_norm = (bar_mfcc - np.mean(bar_mfcc, axis=1, keepdims=True)) / mfcc_std
        feat_mat = np.vstack([
            bar_chroma * 1.15,
            mfcc_norm * 0.45,
            (bar_energy[None, :] - np.mean(bar_energy)) / (np.std(bar_energy) + 1e-5) * 2.2,
            (bar_onset[None, :] - np.mean(bar_onset)) / (np.std(bar_onset) + 1e-5) * 1.6,
        ])
    else:
        feat_mat = np.vstack([
            (bar_energy[None, :] - np.mean(bar_energy)) / (np.std(bar_energy) + 1e-5) * 2.0,
            (bar_onset[None, :] - np.mean(bar_onset)) / (np.std(bar_onset) + 1e-5) * 1.5,
        ])

    # Target ~1 section per 14-18s (clamped 3..9, and <= n_bars // 2)
    target_k = int(np.clip(round(active_end_s / 15.0), 3, min(9, max(3, n_bars // 2))))
    bound_bars: list[int] = [0]
    try:
        import librosa

        bounds = librosa.segment.agglomerative(feat_mat, k=target_k)
        b_sorted = sorted(set(int(b) for b in bounds if 0 < int(b) < n_bars))
        bound_bars.extend(b_sorted)
    except Exception:
        # Uniform fallback if librosa agglomerative unavailable
        step_b = max(2, n_bars // target_k)
        for b in range(step_b, n_bars, step_b):
            bound_bars.append(b)
    bound_bars.append(n_bars)

    # Merge tiny segments (< min(6.5s, 3 bars)) into their closest energy neighbor
    min_seg_s = min(6.5, max(3.5, 2.5 * bar_s))
    raw_spans: list[tuple[int, int]] = [(bound_bars[i], bound_bars[i + 1]) for i in range(len(bound_bars) - 1)]
    while len(raw_spans) > 2:
        durs = [bar_edges[e] - bar_edges[s] for s, e in raw_spans]
        short_i = int(np.argmin(durs))
        if durs[short_i] >= min_seg_s:
            break
        s0, e0 = raw_spans[short_i]
        en0 = float(np.mean(bar_energy[s0:e0]))
        if short_i == 0:
            raw_spans[1] = (s0, raw_spans[1][1])
            raw_spans.pop(0)
        elif short_i == len(raw_spans) - 1:
            raw_spans[-2] = (raw_spans[-2][0], e0)
            raw_spans.pop()
        else:
            en_l = float(np.mean(bar_energy[raw_spans[short_i - 1][0] : raw_spans[short_i - 1][1]]))
            en_r = float(np.mean(bar_energy[raw_spans[short_i + 1][0] : raw_spans[short_i + 1][1]]))
            if abs(en0 - en_l) <= abs(en0 - en_r):
                raw_spans[short_i - 1] = (raw_spans[short_i - 1][0], e0)
            else:
                raw_spans[short_i + 1] = (s0, raw_spans[short_i + 1][1])
            raw_spans.pop(short_i)

    # Compute per-segment descriptors & harmonic repetition across non-adjacent segments
    seg_info: list[dict] = []
    for s_b, e_b in raw_spans:
        en_slice = bar_energy[s_b:e_b]
        od_slice = bar_onset[s_b:e_b]
        en_mean = float(np.mean(en_slice))
        od_mean = float(np.mean(od_slice))
        half = max(1, len(en_slice) // 2)
        en_slope = float(np.mean(en_slice[half:]) - np.mean(en_slice[:half])) if len(en_slice) >= 2 else 0.0
        ch_mean = np.mean(bar_chroma[:, s_b:e_b], axis=1)
        ch_n = float(np.linalg.norm(ch_mean))
        ch_unit = (ch_mean / ch_n) if ch_n > 1e-6 else np.zeros(12, dtype=np.float32)
        seg_info.append({
            "start_s": float(bar_edges[s_b]),
            "end_s": float(bar_edges[e_b]),
            "energy": en_mean,
            "onset_density": od_mean,
            "slope": en_slope,
            "chroma": ch_unit,
            "repetition": 0.0,
        })

    n_seg = len(seg_info)
    for i in range(n_seg):
        best_sim = 0.0
        for j in range(n_seg):
            if abs(i - j) <= 1:
                continue
            sim = float(np.dot(seg_info[i]["chroma"], seg_info[j]["chroma"]))
            if sim > best_sim:
                best_sim = sim
        seg_info[i]["repetition"] = max(0.0, min(1.0, best_sim))

    # Classify canonical labels using relative energy + slope + repetition + song position.
    # Exclude near-silent intro/outro edges when computing the dynamic range so a 0.00 intro
    # does not compress all interior sections (0.58 vs 0.96) into "chorus".
    energies = np.array([x["energy"] for x in seg_info], dtype=np.float32)
    onsets = np.array([x["onset_density"] for x in seg_info], dtype=np.float32)
    active_mask = energies >= 0.15
    if int(np.sum(active_mask)) >= 3:
        e_ref_min = float(np.min(energies[active_mask]))
        e_ref_max = float(np.max(energies[active_mask]))
        o_ref_min = float(np.min(onsets[active_mask]))
        o_ref_max = float(np.max(onsets[active_mask]))
    else:
        e_ref_min, e_ref_max = float(np.min(energies)), float(np.max(energies))
        o_ref_min, o_ref_max = float(np.min(onsets)), float(np.max(onsets))

    e_span = max(0.10, e_ref_max - e_ref_min)
    o_span = max(0.10, o_ref_max - o_ref_min)
    e_rel = np.clip((energies - e_ref_min) / e_span, 0.0, 1.0)
    o_rel = np.clip((onsets - o_ref_min) / o_span, 0.0, 1.0)
    # Near-silent segments stay near 0.0 relative intensity
    e_rel = np.where(energies < 0.15, np.clip(energies / max(0.15, e_ref_max), 0.0, 0.15), e_rel)
    o_rel = np.where(energies < 0.15, np.clip(onsets / max(0.15, o_ref_max), 0.0, 0.15), o_rel)
    intensity_rel = 0.62 * e_rel + 0.38 * o_rel

    labels = ["verse"] * n_seg
    # 1. Identify choruses (top high-intensity peaks, capped so sustained loud tracks still show verse/bridge contrast)
    chorus_thresh = max(0.72, float(np.percentile(intensity_rel, 68)))
    chorus_cands: list[tuple[float, int]] = []
    for i in range(n_seg):
        is_edge_quiet = (i == 0 and n_seg >= 3 and intensity_rel[i] < 0.82) or (
            i == n_seg - 1 and n_seg >= 3 and intensity_rel[i] < 0.78
        )
        if not is_edge_quiet and (
            intensity_rel[i] >= chorus_thresh
            or (seg_info[i]["repetition"] >= 0.88 and intensity_rel[i] >= 0.70)
        ):
            score_c = float(intensity_rel[i]) + 0.08 * float(seg_info[i]["repetition"])
            chorus_cands.append((score_c, i))

    max_choruses = max(1, min(3, int(round(n_seg * 0.40))))
    if len(chorus_cands) > max_choruses:
        chorus_cands.sort(key=lambda x: x[0], reverse=True)
        chorus_cands = chorus_cands[:max_choruses]
    for _, idx in chorus_cands:
        labels[idx] = "chorus"

    if "chorus" not in labels:
        # Ensure at least one climax chorus exists (prefer interior segments if tied)
        interior = list(range(1, n_seg - 1)) if n_seg >= 3 else list(range(n_seg))
        best_c = max(interior, key=lambda idx: float(intensity_rel[idx]))
        labels[best_c] = "chorus"

    chorus_idxs = [i for i, lbl in enumerate(labels) if lbl == "chorus"]
    first_c, last_c = chorus_idxs[0], chorus_idxs[-1]

    # 2. Intro & Outro
    if first_c > 0 and (energies[0] < 0.15 or intensity_rel[0] < 0.65):
        labels[0] = "intro"
    if last_c < n_seg - 1 and (energies[n_seg - 1] < 0.15 or intensity_rel[n_seg - 1] < 0.65):
        labels[n_seg - 1] = "outro"

    # 3. Buildups (rising-energy transition immediately preceding a chorus)
    for ci in chorus_idxs:
        prev = ci - 1
        if prev > 0 and labels[prev] == "verse":
            if seg_info[prev]["slope"] >= 0.04 or (
                intensity_rel[prev] < intensity_rel[ci] - 0.15
                and energies[prev] >= 0.15
                and (prev == 1 or intensity_rel[prev] >= 0.25)
            ):
                labels[prev] = "buildup"

    # 4. Bridge (noticeably lower-energy contrast section between two choruses)
    for i in range(first_c + 1, last_c):
        if labels[i] == "verse" and intensity_rel[i] <= 0.62:
            labels[i] = "bridge"

    climax_idx = max(chorus_idxs, key=lambda idx: float(intensity_rel[idx]))
    sections: list[SongSection] = []
    for i, info in enumerate(seg_info):
        sections.append(
            SongSection(
                start_s=info["start_s"],
                end_s=info["end_s"],
                label=labels[i],
                energy=info["energy"],
                onset_density=info["onset_density"],
                repetition=info["repetition"],
                is_climax=(i == climax_idx),
            )
        )
    return sections


def analyze_song_structure(
    audio_source: str | Path | np.ndarray,
    *,
    sample_rate: int = 16000,
    bpm: Optional[float] = None,
    phase_ms: Optional[int] = None,
    active_end_s: Optional[float] = None,
    backend: str = "auto",  # "auto" | "dsp" | "allin1"
) -> tuple[list[SongSection], dict]:
    """Analyze audio into labeled musical sections plus resolved BPM/duration metadata."""
    samples, sr = _load_mono_audio(audio_source, sample_rate=sample_rate)
    song_duration_s = float(len(samples) / float(max(1, sr)))
    energy_step_ms = 250
    energy_profile, onset_profile, active_end_ms = compute_audio_energy_profile(
        samples,
        sr,
        step_ms=energy_step_ms,
    )
    eff_active_end_s = float(active_end_s) if active_end_s is not None else float(active_end_ms / 1000.0)
    if eff_active_end_s <= 0.5:
        eff_active_end_s = song_duration_s

    resolved_bpm = (
        float(bpm)
        if (bpm is not None and float(bpm) > 0.0)
        else float(estimate_bpm_from_audio(samples, sr))
    )
    resolved_phase_ms = (
        int(phase_ms)
        if phase_ms is not None
        else int(estimate_beat_phase_ms(samples, sr, resolved_bpm))
    )

    used_backend = "dsp"
    sections: Optional[list[SongSection]] = None
    if backend in ("auto", "allin1") and not isinstance(audio_source, np.ndarray):
        try:
            sections = _try_allin1_sections(
                Path(audio_source),
                energy_profile,
                onset_profile,
                eff_active_end_s,
                energy_step_ms,
            )
            if sections is not None:
                used_backend = "allin1"
        except ImportError:
            if backend == "allin1":
                raise ImportError(
                    "structure backend 'allin1' requested but package 'allin1' is not installed. "
                    "Install allin1 or use --structure-backend dsp/auto."
                )
        except Exception:
            if backend == "allin1":
                raise

    if sections is None:
        sections = _analyze_dsp_structure(
            samples,
            sr,
            bpm=resolved_bpm,
            phase_ms=resolved_phase_ms,
            energy_profile=energy_profile,
            onset_profile=onset_profile,
            active_end_s=eff_active_end_s,
            energy_step_ms=energy_step_ms,
        )

    meta = {
        "song_duration_s": round(song_duration_s, 2),
        "active_end_s": round(eff_active_end_s, 2),
        "bpm": round(resolved_bpm, 2),
        "phase_ms": resolved_phase_ms,
        "structure_backend": used_backend,
    }
    return sections, meta


def format_sections_for_prompt(sections: list[SongSection]) -> str:
    """Render detected song sections as a concise human- and LLM-readable table."""
    lines = []
    for idx, sec in enumerate(sections, 1):
        climax_tag = " [CLIMAX]" if sec.is_climax else ""
        lines.append(
            f"{idx}. {sec.start_s:6.1f}s - {sec.end_s:6.1f}s | {sec.label:<7s} | "
            f"energy={sec.energy:.2f}, onset={sec.onset_density:.2f}{climax_tag}"
        )
    return "\n".join(lines)
