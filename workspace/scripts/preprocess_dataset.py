"""Preprocess user-supplied ArcCreate (.aff + audio / .arcproj) charts into chart_metadata.parquet."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Optional

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = PROJECT_ROOT / "Mapperatorinator-main"
sys.path.insert(0, str(REPO_ROOT))

from osuT5.osuT5.dataset.aff_parser import (  # noqa: E402
    AffChart,
    ArcNote,
    TapNote,
    TimingEvent,
    TimingGroup,
    estimate_arcaea_combo,
    iter_playable_items,
    parse_aff_file,
)
from osuT5.osuT5.inference.aff_validator import validate_aff  # noqa: E402

DIFF_NAMES = {0: "PST", 1: "PRS", 2: "FTR", 3: "BYD", 4: "ETR"}

BAND_DEFAULT_RATING = {
    "7": 7.0,
    "7+": 7.5,
    "8": 8.0,
    "8+": 8.5,
    "9": 9.0,
    "9+": 9.7,
    "10": 10.2,
    "10+": 10.8,
    "11": 11.2,
    "11+": 11.6,
    "12": 12.0,
    "12+": 12.5,
}

_RE_YAML_ALIAS_LINE = re.compile(r"^\s*[A-Za-z0-9_]+\s*:\s*\*[A-Za-z0-9_]+\s*$")
_RE_YAML_ANCHOR = re.compile(r"&[A-Za-z0-9_]+\b")


def _merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not intervals:
        return []
    intervals = sorted(intervals)
    merged = [intervals[0]]
    for s, e in intervals[1:]:
        if s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


def _compute_pattern_features(
    chart: AffChart,
    rating: float,
    *,
    attack_nps: float = 0.0,
    attack_combo_share: float = 0.5,
    arc_time_coverage: float = 0.45,
    weight_multiplier: float = 1.0,
) -> dict[str, float | int]:
    taps: list[int] = []
    sky_arctaps: list[int] = []
    all_arctap_ys: list[float] = []
    blue_ivs: list[tuple[int, int]] = []
    red_ivs: list[tuple[int, int]] = []
    solid_total = 0
    curved_diag_count = 0

    for it, _, _ in iter_playable_items(chart, include_noinput=False):
        if isinstance(it, TapNote):
            taps.append(it.time)
        elif isinstance(it, ArcNote):
            if it.is_solid:
                solid_total += 1
                is_curved = it.easing != "s"
                is_diag = abs(it.x_end - it.x_start) > 0.05 and abs(it.y_end - it.y_start) > 0.05
                if is_curved or is_diag:
                    curved_diag_count += 1
                if it.end_time > it.start_time:
                    if it.color == 0:
                        blue_ivs.append((it.start_time, it.end_time))
                    elif it.color == 1:
                        red_ivs.append((it.start_time, it.end_time))
            for at in it.arctaps:
                all_arctap_ys.append(float(it.y_start))
                if it.y_start >= 0.50:
                    sky_arctaps.append(at.time)

    mb = _merge_intervals(blue_ivs)
    mr = _merge_intervals(red_ivs)
    dual_ms = 0
    i = j = 0
    while i < len(mb) and j < len(mr):
        s = max(mb[i][0], mr[j][0])
        e = min(mb[i][1], mr[j][1])
        if e > s:
            dual_ms += e - s
        if mb[i][1] < mr[j][1]:
            i += 1
        else:
            j += 1

    dual_arc_s = dual_ms / 1000.0
    curved_diag_arc_ratio = curved_diag_count / max(1, solid_total)

    ev = sorted([(t, "G") for t in taps] + [(t, "S") for t in sky_arctaps], key=lambda x: x[0])
    fast_sky_ground_alt = sum(
        1
        for k in range(1, len(ev))
        if ev[k][1] != ev[k - 1][1] and 35 <= (ev[k][0] - ev[k - 1][0]) <= 120
    )
    ground_arctap_ratio = (
        sum(1 for y in all_arctap_ys if y <= 0.15) / len(all_arctap_ys)
        if all_arctap_ys
        else 0.0
    )

    w = 1.0
    if rating >= 11.0:
        w += 2.2
    elif rating >= 10.7:
        w += 1.5
    elif rating >= 10.0:
        w += 0.9
    elif rating >= 9.7:
        w += 0.5
    w += 1.4 * min(1.0, max(0.0, attack_nps - 2.5) / 3.5)
    if 0.25 <= arc_time_coverage <= 0.62 and attack_combo_share >= 0.44:
        w += 0.8
    w += 1.0 * min(1.0, dual_arc_s / 20.0)
    w += 1.4 * min(1.0, fast_sky_ground_alt / 40.0)
    w += 0.6 * min(1.0, curved_diag_arc_ratio / 0.40)
    if arc_time_coverage > 0.72:
        w *= 0.65
    if ground_arctap_ratio > 0.30:
        w *= 0.5
    w *= float(weight_multiplier)
    pattern_weight = round(max(0.25, w), 4)

    return {
        "dual_arc_s": round(dual_arc_s, 3),
        "curved_diag_arc_ratio": round(curved_diag_arc_ratio, 4),
        "fast_sky_ground_alt": int(fast_sky_ground_alt),
        "ground_arctap_ratio": round(ground_arctap_ratio, 4),
        "pattern_weight": float(pattern_weight),
    }


def _parse_rating(diff_meta: dict, diff_class: int) -> float:
    r = float(diff_meta.get("rating", 0) or 0)
    if diff_meta.get("ratingPlus"):
        r += 0.5
    if r <= 0:
        r = {0: 3.0, 1: 6.0, 2: 9.0, 3: 10.5, 4: 10.0}.get(diff_class, 8.0)
    return r


def _resolve_audio(folder: Path, aff_stem: str) -> Path:
    for ext in (".ogg", ".wav", ".flac", ".mp3"):
        cand = folder / f"{aff_stem}{ext}"
        if cand.exists():
            return cand
    for ext in (".ogg", ".wav", ".flac", ".mp3"):
        cand = folder / f"base{ext}"
        if cand.exists():
            return cand
    for p in sorted(folder.iterdir()):
        if p.suffix.lower() in {".ogg", ".wav", ".flac", ".mp3"} and p.stem != "preview":
            return p
    raise FileNotFoundError(f"No audio found in {folder}")


def _load_arcproj_yaml(path: Path) -> dict:
    raw = path.read_text(encoding="utf-8-sig", errors="replace")
    try:
        data = yaml.safe_load(raw)
        if isinstance(data, dict):
            return data
    except Exception:
        pass
    cleaned_lines = []
    for line in raw.splitlines():
        if _RE_YAML_ALIAS_LINE.match(line):
            continue
        cleaned_lines.append(_RE_YAML_ANCHOR.sub("", line))
    try:
        data = yaml.safe_load("\n".join(cleaned_lines))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _infer_diff_class(diff_label: str, aff_stem: str) -> int:
    low = (diff_label or "").lower()
    if "past" in low or "pst" in low:
        return 0
    if "present" in low or "prs" in low:
        return 1
    if "beyond" in low or "byd" in low:
        return 3
    if "eternal" in low or "etr" in low:
        return 4
    if "future" in low or "ftr" in low:
        return 2
    if aff_stem.isdigit() and int(aff_stem) in DIFF_NAMES:
        return int(aff_stem)
    return 2


def _load_optional_song_index(root: Path) -> dict[str, dict]:
    """Load optional root-level songlist / songlist.json if provided by user."""
    for name in ("songlist.json", "songlist"):
        sl_path = root / name
        if sl_path.is_file():
            try:
                data = json.loads(sl_path.read_text(encoding="utf-8-sig"))
                songs = data.get("songs", []) if isinstance(data, dict) else []
                return {str(s["id"]): s for s in songs if isinstance(s, dict) and "id" in s}
            except Exception:
                return {}
    return {}


def _collect_dataset_rows(
    root: Path,
    *,
    source_label: str,
    val_fraction: float,
    skip_validator: bool,
    min_duration_s: float,
    min_combo: int,
    weight_multiplier: float = 1.0,
    seen_val_titles: Optional[set[str]] = None,
) -> tuple[list[dict], dict[str, int]]:
    rows: list[dict] = []
    stats = {
        "arcproj_seen": 0,
        "loose_aff_seen": 0,
        "charts_considered": 0,
        "kept": 0,
        "skip_missing_file": 0,
        "skip_parse_error": 0,
        "skip_val_title_overlap": 0,
        "skip_short_or_tiny": 0,
        "skip_unplayable": 0,
        "skip_extreme_gimmick": 0,
        "skip_extreme_hold": 0,
        "skip_extreme_arc_or_ground_at": 0,
    }
    root_res = root.resolve()
    dataset_root_name = root.name
    seen_affs: set[Path] = set()
    val_titles = seen_val_titles if seen_val_titles is not None else set()

    def _process_chart_entry(
        *,
        aff_p: Path,
        aud_p: Path,
        song_dir: Path,
        title: str,
        diff_class: int,
        rating: float,
        bpm_base: float,
        force_train: bool = False,
    ) -> None:
        if val_titles and title.lower() in val_titles:
            stats["skip_val_title_overlap"] += 1
            return

        try:
            chart = parse_aff_file(aff_p)
            raw_playable_tgs = sum(
                1 for ev in chart.events if isinstance(ev, TimingGroup) and not ev.is_noinput
            )
            if raw_playable_tgs > 30:
                stats["skip_extreme_gimmick"] += 1
                return
            combo = estimate_arcaea_combo(chart)
        except Exception:
            stats["skip_parse_error"] += 1
            return

        if bpm_base <= 10:
            root_timings = chart.root_timings()
            if root_timings and root_timings[0].bpm > 10:
                bpm_base = float(root_timings[0].bpm)
            else:
                bpm_base = 150.0

        if skip_validator:
            is_playable = True
            reward = 0.0
            n_hard = 0
            tap_cnt = hold_cnt = arc_cnt = arctap_cnt = tg_cnt = 0
            dur_s = chart.max_time_ms() / 1000.0
            attack_nps = 0.0
            attack_share = 0.5
            arc_cov = 0.45
            max_hold_s = 0.0
        else:
            res = validate_aff(chart, target_diff_class=diff_class, target_combo_range=(1000, 2000))
            is_playable = res.is_playable
            reward = res.total_reward
            n_hard = len(res.hard_violations)
            tap_cnt = res.metrics.tap_count
            hold_cnt = res.metrics.hold_count
            arc_cnt = res.metrics.solid_arc_count
            arctap_cnt = res.metrics.arctap_count
            tg_cnt = res.metrics.playable_tg_count
            dur_s = res.metrics.duration_s
            attack_nps = res.metrics.attack_nps
            attack_share = res.metrics.attack_combo_share
            arc_cov = res.metrics.arc_time_coverage
            max_hold_s = res.metrics.max_hold_s

        if dur_s < min_duration_s or combo < min_combo:
            stats["skip_short_or_tiny"] += 1
            return
        if not is_playable:
            stats["skip_unplayable"] += 1
            return
        if tg_cnt > 30:
            stats["skip_extreme_gimmick"] += 1
            return
        if max_hold_s > 18.0:
            stats["skip_extreme_hold"] += 1
            return

        pat_feats = _compute_pattern_features(
            chart,
            float(rating),
            attack_nps=attack_nps,
            attack_combo_share=attack_share,
            arc_time_coverage=arc_cov,
            weight_multiplier=weight_multiplier,
        )
        if arc_cov > 0.85 or float(pat_feats["ground_arctap_ratio"]) > 0.45:
            stats["skip_extreme_arc_or_ground_at"] += 1
            return

        rel_folder = song_dir.resolve().relative_to(root_res).as_posix()
        if force_train or val_fraction <= 0:
            split = "train"
        else:
            h = int(hashlib.md5(rel_folder.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
            split = "val" if h < val_fraction else "train"

        rows.append({
            "song_id": f"{source_label}/{rel_folder}",
            "source": source_label,
            "dataset_root": dataset_root_name,
            "title": title,
            "aff_path": str(aff_p),
            "audio_path": str(aud_p),
            "aff_rel_path": aff_p.relative_to(root_res).as_posix(),
            "audio_rel_path": aud_p.relative_to(root_res).as_posix(),
            "diff_class": diff_class,
            "diff_name": DIFF_NAMES.get(diff_class, "FTR"),
            "rating": float(rating),
            "bpm_base": float(bpm_base),
            "est_combo": int(combo),
            "duration_s": float(dur_s),
            "tap_count": int(tap_cnt),
            "hold_count": int(hold_cnt),
            "solid_arc_count": int(arc_cnt),
            "arctap_count": int(arctap_cnt),
            "playable_tg_count": int(tg_cnt),
            "is_april_fools": False,
            "is_tutorial": False,
            "is_playable": bool(is_playable),
            "hard_violations": int(n_hard),
            "validator_reward": float(reward),
            "attack_nps": float(attack_nps),
            "attack_combo_share": float(attack_share),
            "arc_time_coverage": float(arc_cov),
            "dual_arc_s": pat_feats["dual_arc_s"],
            "curved_diag_arc_ratio": pat_feats["curved_diag_arc_ratio"],
            "fast_sky_ground_alt": pat_feats["fast_sky_ground_alt"],
            "ground_arctap_ratio": pat_feats["ground_arctap_ratio"],
            "pattern_weight": pat_feats["pattern_weight"],
            "split": split,
        })
        stats["kept"] += 1

    # Format A: ArcCreate project bundles (*.arcproj)
    for ap in sorted(root.rglob("*.arcproj")):
        stats["arcproj_seen"] += 1
        song_dir = ap.parent
        meta = _load_arcproj_yaml(ap)
        charts = meta.get("charts") or []
        if not isinstance(charts, list):
            continue
        rel_parts = ap.relative_to(root).parts
        folder_band = rel_parts[0] if rel_parts else "10"
        band_rating = BAND_DEFAULT_RATING.get(folder_band, 10.0)

        for ch_meta in charts:
            if not isinstance(ch_meta, dict):
                continue
            cp = ch_meta.get("chartPath")
            if not cp:
                continue
            aff_p = (song_dir / str(cp)).resolve()
            if aff_p in seen_affs:
                continue
            stats["charts_considered"] += 1
            if not aff_p.is_file() or not aff_p.is_relative_to(root_res):
                stats["skip_missing_file"] += 1
                continue

            aud_field = ch_meta.get("audioPath")
            aud_p: Optional[Path] = (song_dir / str(aud_field)) if aud_field else None
            if aud_p is None or not aud_p.is_file():
                try:
                    aud_p = _resolve_audio(song_dir, aff_p.stem)
                except FileNotFoundError:
                    stats["skip_missing_file"] += 1
                    continue
            aud_p = aud_p.resolve()
            if not aud_p.is_relative_to(root_res):
                stats["skip_missing_file"] += 1
                continue
            seen_affs.add(aff_p)

            title = str(ch_meta.get("title") or song_dir.name).strip()
            diff_class = _infer_diff_class(str(ch_meta.get("difficulty") or ""), aff_p.stem)
            cc_raw = ch_meta.get("chartConstant")
            rating = band_rating
            if cc_raw is not None:
                try:
                    cc_val = float(cc_raw)
                    if 1.0 <= cc_val <= 13.5:
                        rating = round(cc_val, 2)
                except (TypeError, ValueError):
                    pass

            bpm_raw = ch_meta.get("baseBpm")
            try:
                bpm_base = float(bpm_raw) if bpm_raw is not None and float(bpm_raw) > 10 else 0.0
            except (TypeError, ValueError):
                bpm_base = 0.0

            _process_chart_entry(
                aff_p=aff_p,
                aud_p=aud_p,
                song_dir=song_dir,
                title=title,
                diff_class=diff_class,
                rating=rating,
                bpm_base=bpm_base,
                force_train=(source_label == "extra"),
            )

    # Format B: Standalone song folders with *.aff + audio (+ optional metadata.json / songlist.json)
    song_index = _load_optional_song_index(root)
    for af in sorted(root.rglob("*.aff")):
        aff_p = af.resolve()
        if aff_p in seen_affs:
            continue
        seen_affs.add(aff_p)
        stats["loose_aff_seen"] += 1
        stats["charts_considered"] += 1

        song_dir = af.parent
        try:
            aud_p = _resolve_audio(song_dir, af.stem).resolve()
        except FileNotFoundError:
            stats["skip_missing_file"] += 1
            continue
        if not aud_p.is_relative_to(root_res):
            stats["skip_missing_file"] += 1
            continue

        rel_folder = song_dir.relative_to(root).as_posix()
        diff_class = _infer_diff_class("", af.stem)
        rating = {0: 3.0, 1: 6.0, 2: 9.0, 3: 10.5, 4: 10.0}.get(diff_class, 9.0)
        bpm_base = 0.0
        title = song_dir.name

        meta_json = song_dir / "metadata.json"
        if meta_json.is_file():
            try:
                mj = json.loads(meta_json.read_text(encoding="utf-8-sig"))
                if isinstance(mj, dict):
                    title = str(mj.get("title") or title)
                    bpm_base = float(mj.get("bpm") or mj.get("bpm_base") or 0.0)
                    r_override = mj.get("rating") or mj.get("chartConstant")
                    if isinstance(mj.get("ratings"), dict) and af.stem in mj["ratings"]:
                        r_override = mj["ratings"][af.stem]
                    if r_override is not None:
                        rating = float(r_override)
            except Exception:
                pass
        elif rel_folder in song_index:
            sm = song_index[rel_folder]
            bpm_base = float(sm.get("bpm_base") or 0.0)
            title = sm.get("title_localized", {}).get("en", title) if isinstance(sm.get("title_localized"), dict) else str(sm.get("title") or title)
            for d in sm.get("difficulties", []):
                if isinstance(d, dict) and d.get("ratingClass") == diff_class:
                    rating = _parse_rating(d, diff_class)
                    break

        _process_chart_entry(
            aff_p=aff_p,
            aud_p=aud_p,
            song_dir=song_dir,
            title=title,
            diff_class=diff_class,
            rating=rating,
            bpm_base=bpm_base,
            force_train=(source_label == "extra"),
        )

    return rows, stats


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Preprocess user-supplied ArcCreate (.aff + audio / .arcproj) datasets into chart_metadata.parquet."
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=PROJECT_ROOT / "dataset",
        help="Primary folder containing user .arcproj or .aff + audio chart folders.",
    )
    parser.add_argument(
        "--extra-root",
        type=Path,
        default=None,
        help="Optional secondary dataset folder (e.g. supplementary community charts).",
    )
    parser.add_argument(
        "--extra-weight",
        type=float,
        default=1.0,
        help="Pattern-sampling weight multiplier for --extra-root charts (default 1.0).",
    )
    parser.add_argument(
        "--out-parquet",
        type=Path,
        default=PROJECT_ROOT / "workspace" / "data" / "chart_metadata.parquet",
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=PROJECT_ROOT / "workspace" / "logs" / "preprocess_summary.json",
    )
    parser.add_argument("--val-fraction", type=float, default=0.05)
    parser.add_argument("--min-duration-s", type=float, default=30.0)
    parser.add_argument("--min-combo", type=int, default=200)
    parser.add_argument("--skip-validator", action="store_true")
    args = parser.parse_args()

    if not args.dataset_root.is_dir():
        raise FileNotFoundError(
            f"Dataset folder not found: {args.dataset_root}\n"
            "Place your own original or authorized .aff/.arcproj + audio folders inside dataset/ "
            "or pass --dataset-root /path/to/your_charts."
        )

    rows, primary_stats = _collect_dataset_rows(
        args.dataset_root,
        source_label="primary",
        val_fraction=args.val_fraction,
        skip_validator=args.skip_validator,
        min_duration_s=args.min_duration_s,
        min_combo=args.min_combo,
        weight_multiplier=1.0,
    )

    extra_stats: dict[str, int] = {}
    if args.extra_root is not None and args.extra_root.is_dir():
        val_titles = {str(r["title"]).lower().strip() for r in rows if r["split"] == "val"}
        ex_rows, extra_stats = _collect_dataset_rows(
            args.extra_root,
            source_label="extra",
            val_fraction=0.0,
            skip_validator=args.skip_validator,
            min_duration_s=args.min_duration_s,
            min_combo=args.min_combo,
            weight_multiplier=args.extra_weight,
            seen_val_titles=val_titles,
        )
        rows.extend(ex_rows)

    if not rows:
        raise RuntimeError(
            f"No valid playable .aff charts found under {args.dataset_root}. "
            "Check that each chart folder contains a valid .aff file and audio (.ogg/.wav/.flac/.mp3)."
        )

    df = pd.DataFrame(rows)
    # Guarantee at least 1 validation song when >= 2 songs exist and val_fraction > 0
    if args.val_fraction > 0 and (df["split"] == "val").sum() == 0 and df["song_id"].nunique() >= 2:
        last_song = sorted(df["song_id"].unique())[-1]
        df.loc[df["song_id"] == last_song, "split"] = "val"

    args.out_parquet.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out_parquet, index=False)

    summary = {
        "total_charts": len(df),
        "primary_charts": int((df["source"] == "primary").sum()),
        "extra_charts": int((df["source"] == "extra").sum()),
        "train_charts": int((df["split"] == "train").sum()),
        "val_charts": int((df["split"] == "val").sum()),
        "train_songs": int(df[df["split"] == "train"]["song_id"].nunique()),
        "val_songs": int(df[df["split"] == "val"]["song_id"].nunique()),
        "song_overlap": len(
            set(df[df["split"] == "train"]["song_id"]) & set(df[df["split"] == "val"]["song_id"])
        ),
        "playable_charts": int(df["is_playable"].sum()),
        "diff_class_counts": df["diff_name"].value_counts().to_dict(),
        "high_diff_counts": {
            "9.0_9.6": int(((df["rating"] >= 9.0) & (df["rating"] < 9.7) & df["is_playable"]).sum()),
            "9.7_9.9": int(((df["rating"] >= 9.7) & (df["rating"] < 10.0) & df["is_playable"]).sum()),
            "10.0_10.6": int(((df["rating"] >= 10.0) & (df["rating"] < 10.7) & df["is_playable"]).sum()),
            "10.7_10.9": int(((df["rating"] >= 10.7) & (df["rating"] < 11.0) & df["is_playable"]).sum()),
            "11.0_11.4": int(((df["rating"] >= 11.0) & (df["rating"] < 11.5) & df["is_playable"]).sum()),
            "11.5_plus": int(((df["rating"] >= 11.5) & df["is_playable"]).sum()),
        },
        "primary_filter_stats": primary_stats,
        "extra_filter_stats": extra_stats,
    }
    args.summary_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
