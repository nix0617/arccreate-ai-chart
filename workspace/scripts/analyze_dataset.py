"""Compute validator playability and distribution statistics across a user-supplied .aff dataset."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = PROJECT_ROOT / "Mapperatorinator-main"
sys.path.insert(0, str(REPO_ROOT))

from osuT5.osuT5.dataset.aff_parser import parse_aff_file  # noqa: E402
from osuT5.osuT5.inference.aff_validator import validate_aff  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect validator statistics for a folder of .aff charts.")
    parser.add_argument("--dataset-root", type=Path, default=PROJECT_ROOT / "dataset")
    parser.add_argument("--out-json", type=Path, default=PROJECT_ROOT / "workspace" / "logs" / "dataset_stats.json")
    args = parser.parse_args()

    if not args.dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {args.dataset_root}")

    target_files = sorted(args.dataset_root.rglob("*.aff"))
    if not target_files:
        raise RuntimeError(f"No .aff files found under {args.dataset_root}")

    playable_count = 0
    violation_codes = Counter()
    violation_examples = []
    rewards = []
    combos = []
    ground_ratios = []
    sky_ratios = []
    avg_disps = []
    max_rots = []
    oob_ratios = []
    cross_hand_ratios = []

    for af in target_files:
        diff_class = int(af.stem) if af.stem.isdigit() and int(af.stem) in (0, 1, 2, 3, 4) else 2
        chart = parse_aff_file(af)
        res = validate_aff(chart, target_diff_class=diff_class, target_combo_range=(1000, 2000))
        if res.is_playable:
            playable_count += 1
        else:
            for v in res.hard_violations:
                violation_codes[v.code] += 1
            if len(violation_examples) < 15:
                violation_examples.append({
                    "file": str(af.relative_to(args.dataset_root)),
                    "violations": [{"code": v.code, "t": v.time_ms, "detail": v.detail} for v in res.hard_violations],
                })
        rewards.append(res.total_reward)
        combos.append(res.metrics.total_combo)
        ground_ratios.append(res.metrics.ground_ratio)
        sky_ratios.append(res.metrics.sky_ratio)
        avg_disps.append(res.metrics.avg_arc_disp)
        max_rots.append(res.metrics.max_rotation_deg)
        oob_ratios.append(res.metrics.oob_arc_ratio)
        cross_hand_ratios.append(res.metrics.cross_hand_ratio)

    summary = {
        "total_charts": len(target_files),
        "playable_count": playable_count,
        "playable_rate": round(playable_count / max(len(target_files), 1), 4),
        "hard_violation_counts": dict(violation_codes),
        "violation_examples": violation_examples,
        "metrics_median": {
            "reward": round(float(np.median(rewards)), 3),
            "combo": round(float(np.median(combos)), 1),
            "ground_ratio": round(float(np.median(ground_ratios)), 3),
            "sky_ratio": round(float(np.median(sky_ratios)), 3),
            "avg_arc_disp": round(float(np.median(avg_disps)), 3),
            "max_rotation_deg": round(float(np.median(max_rots)), 1),
            "oob_arc_ratio": round(float(np.median(oob_ratios)), 3),
            "cross_hand_ratio": round(float(np.median(cross_hand_ratios)), 3),
        },
        "metrics_p90": {
            "reward": round(float(np.percentile(rewards, 90)), 3),
            "combo": round(float(np.percentile(combos, 90)), 1),
            "max_rotation_deg": round(float(np.percentile(max_rots, 90)), 1),
            "oob_arc_ratio": round(float(np.percentile(oob_ratios, 90)), 3),
        },
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
