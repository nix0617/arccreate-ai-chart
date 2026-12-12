"""Best-of-N sampling and validator-based reranking for ArcCreate (.aff) charts."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
REPO_ROOT = PROJECT_ROOT / "Mapperatorinator-main"
sys.path.insert(0, str(REPO_ROOT))

from osuT5.osuT5.config import TrainConfig  # noqa: E402
from osuT5.osuT5.dataset.aff_parser import (  # noqa: E402
    ARC_COORD_SCALE,
    AffParser,
    ArcNote,
    TapNote,
    TimingEvent,
    parse_aff_file,
)
from osuT5.osuT5.event import Event, EventType  # noqa: E402
from osuT5.osuT5.inference.aff_postprocessor import (  # noqa: E402
    AffPostprocessor,
    export_clean_arccreate_chart,
)
from osuT5.osuT5.inference.aff_validator import ArcaeaRewardFn, ValidationResult  # noqa: E402
from osuT5.osuT5.inference.arcaea_generator import (  # noqa: E402
    ARCAEA_STYLE_PRESETS,
    ArcaeaChartGenerator,
    ArcaeaGenerationConfig,
    load_arcaea_checkpoint,
    resolve_style_biases,
)
from osuT5.osuT5.inference.arcaea_style import (  # noqa: E402
    AffStyleProfile,
    extract_aff_style_profile,
    parse_pattern_tags,
    resolve_pattern_controls,
)
from osuT5.osuT5.tokenizer import Tokenizer  # noqa: E402


def rerank_candidates(
    candidate_event_lists: list[list[Event]],
    timings: list[TimingEvent],
    *,
    audio_path: Optional[Path] = None,
    target_diff_class: int = 2,
    target_combo_range: Optional[tuple[int, int]] = (1000, 2000),
    audio_offset: int = 0,
    types_first: bool = False,
    time_then_type: bool = True,
    coord_scale: int = ARC_COORD_SCALE,
    max_hold_ms: Optional[int] = 6000,
    enforce_two_finger: bool = True,
    audio_active_end_ms: Optional[int] = None,
    style: str = "balanced",
    target_rating: Optional[float] = None,
    allow_fast_jacks: bool = False,
    preserve_cross_hand: bool = False,
    pattern_tags: Optional[list[str]] = None,
    reference_profile: Optional[AffStyleProfile] = None,
) -> tuple[int, str, ValidationResult, list[dict]]:
    """Decode N candidate Event sequences and pick the highest-scoring playable .aff chart."""
    postprocessor = AffPostprocessor(
        types_first=types_first,
        time_then_type=time_then_type,
        coord_scale=coord_scale,
        snap_to_grid=True,
        max_hold_ms=max_hold_ms,
        enforce_two_finger=enforce_two_finger,
        audio_active_end_ms=audio_active_end_ms,
        target_rating=target_rating,
        allow_fast_jacks=allow_fast_jacks,
        preserve_cross_hand=preserve_cross_hand,
    )
    reward_fn = ArcaeaRewardFn(
        target_diff_class=target_diff_class,
        target_combo_range=target_combo_range,
        max_hold_ms=max_hold_ms if max_hold_ms is not None else 12000,
        strict_two_finger=enforce_two_finger,
        style=style,
        target_rating=target_rating,
        allow_fast_jacks=allow_fast_jacks,
        preserve_cross_hand=preserve_cross_hand,
        pattern_tags=pattern_tags,
        reference_profile=reference_profile,
    )

    decoded = []
    logs = []
    for idx, evs in enumerate(candidate_event_lists):
        chart, aff_text = postprocessor.decode(evs, timings=timings, audio_offset=audio_offset)
        res = reward_fn.evaluate(chart, audio_path=audio_path)
        score = res.total_reward if res.is_playable else -10.0 * len(res.hard_violations) + 0.1 * res.total_reward
        decoded.append((idx, aff_text, res, score))
        logs.append({
            "candidate_idx": idx,
            "is_playable": res.is_playable,
            "hard_violations": [v.code for v in res.hard_violations],
            "score": round(score, 4),
            "combo": res.metrics.total_combo,
            "attack_count": res.metrics.attack_count,
            "attack_nps": res.metrics.attack_nps,
            "attack_combo_share": res.metrics.attack_combo_share,
            "arc_time_coverage": res.metrics.arc_time_coverage,
            "max_arc_span_s": res.metrics.max_arc_span_s,
            "arc_tap_collisions": res.metrics.arc_tap_collision_count,
            "arctap_arc_overlaps": res.metrics.arctap_arc_overlap_count,
            "fast_3lane_rolls": res.metrics.fast_3lane_roll_count,
            "fast_stream_hand_crosses": res.metrics.fast_stream_hand_cross_count,
            "sightread_arc_mismatches": res.metrics.single_arc_sightread_mismatch_count,
            "solo_arc_dull_windows": res.metrics.solo_arc_dull_window_count,
            "density_cv": res.metrics.density_cv,
            "energy_density_corr": res.metrics.energy_density_corr,
            "chorus_undercharts": res.metrics.chorus_underchart_count,
            "arc_teleports": res.metrics.arc_teleport_count,
            "fast_attack_ratio": res.metrics.fast_attack_ratio,
            "one_hand_fast_jumps": res.metrics.one_hand_fast_jump_count,
            "inverted_dual_arcs": res.metrics.inverted_dual_arc_count,
            "detached_mystery_arcs": res.metrics.detached_mystery_arc_count,
            "hold_to_sky_arc_teleports": res.metrics.hold_to_sky_arc_teleport_count,
            "max_hold_s": res.metrics.max_hold_s,
            "overlong_holds": res.metrics.overlong_hold_count,
            "same_lane_hold_taps": res.metrics.same_lane_hold_tap_count,
            "over_two_finger": res.metrics.extra_note_over_two_finger_count,
            "arc_micro_gaps": res.metrics.arc_micro_gap_count,
            "arc_color_switches": res.metrics.single_arc_color_switch_count,
            "fast_4k_jacks": res.metrics.fast_4k_jack_count,
            "fast_4k_stairs": res.metrics.fast_4k_stair_count,
            "max_fast_ground_run": res.metrics.max_fast_ground_run,
            "soft_scores": res.soft_scores,
        })

    # Prefer playable candidates; fallback to highest score if none are playable
    playable = [d for d in decoded if d[2].is_playable]
    pool = playable if playable else decoded
    best_idx, best_aff, best_res, _ = max(pool, key=lambda d: d[3])
    return best_idx, best_aff, best_res, logs


def _build_dry_run_candidates(
    seed_aff: Path,
    num_candidates: int,
) -> tuple[list[list[Event]], list[TimingEvent], int]:
    """Create N candidate event streams from a seed .aff (including clean + intentionally degraded variants)."""
    cfg = TrainConfig()
    cfg.data.dataset_type = "arcaea"
    cfg.data.gamemodes = [3, 4]
    cfg.data.add_arcaea_tokens = True
    cfg.data.add_style_token = False
    cfg.data.add_mapper_token = False
    cfg.data.add_descriptors = False
    cfg.data.types_first = False
    cfg.data.add_timing = False
    cfg.data.add_snapping = True
    cfg.data.sustain_interval = None

    tok = Tokenizer(cfg)
    parser = AffParser(cfg, tok)
    chart = parse_aff_file(seed_aff)
    base_events, _ = parser.parse(chart, emit_traces=False, include_noinput=False)
    flipped_events, _ = parser.parse(chart, flip=(True, False), emit_traces=False, include_noinput=False)

    candidates: list[list[Event]] = []
    rng = random.Random(42)
    for i in range(num_candidates):
        if i == 0:
            candidates.append(base_events)
        elif i == 1:
            candidates.append(flipped_events)
        elif i == 2:
            # Candidate with an artificial 360-deg rotation hard violation (should be rejected!)
            bad = list(base_events)
            t0 = 1000
            for k, ((x1, y1), (x2, y2)) in enumerate([
                ((0.0, 0.5), (0.5, 1.0)),
                ((0.5, 1.0), (1.0, 0.5)),
                ((1.0, 0.5), (0.5, 0.0)),
                ((0.5, 0.0), (0.0, 0.5)),
            ]):
                s = t0 + k * 400
                e = s + 400
                # Blue
                bad.extend([
                    Event(EventType.TIME_SHIFT, s),
                    Event(EventType.ARC_START),
                    Event(EventType.ARC_COLOR, 0),
                    Event(EventType.ARC_X, int(round(x1 * ARC_COORD_SCALE))),
                    Event(EventType.ARC_Y, int(round(y1 * ARC_COORD_SCALE))),
                    Event(EventType.ARC_EASING, 0),
                    Event(EventType.ARC_TYPE, 0),
                    Event(EventType.TIME_SHIFT, e),
                    Event(EventType.ARC_END),
                    Event(EventType.ARC_COLOR, 0),
                    Event(EventType.ARC_X, int(round(x2 * ARC_COORD_SCALE))),
                    Event(EventType.ARC_Y, int(round(y2 * ARC_COORD_SCALE))),
                ])
                # Red opposite
                bad.extend([
                    Event(EventType.TIME_SHIFT, s),
                    Event(EventType.ARC_START),
                    Event(EventType.ARC_COLOR, 1),
                    Event(EventType.ARC_X, int(round((1.0 - x1) * ARC_COORD_SCALE))),
                    Event(EventType.ARC_Y, int(round((1.0 - y1) * ARC_COORD_SCALE))),
                    Event(EventType.ARC_EASING, 0),
                    Event(EventType.ARC_TYPE, 0),
                    Event(EventType.TIME_SHIFT, e),
                    Event(EventType.ARC_END),
                    Event(EventType.ARC_COLOR, 1),
                    Event(EventType.ARC_X, int(round((1.0 - x2) * ARC_COORD_SCALE))),
                    Event(EventType.ARC_Y, int(round((1.0 - y2) * ARC_COORD_SCALE))),
                ])
            candidates.append(bad)
        else:
            # Randomly drop ~20% of events to create lower-density/gapped variant
            trimmed = []
            skip = False
            for ev in base_events:
                if ev.type == EventType.TIME_SHIFT:
                    skip = rng.random() < 0.25
                if not skip:
                    trimmed.append(ev)
            candidates.append(trimmed)

    return candidates, chart.root_timings(), chart.header.audio_offset


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate and rerank ArcCreate (.aff) charts from audio.")
    ap.add_argument("--audio", type=Path, required=True)
    ap.add_argument("--checkpoint-dir", type=Path, default=None, help="Path to trained LoRA checkpoint dir (e.g. checkpoint_4 or lora/).")
    ap.add_argument("--pretrained-path", type=str, default="OliBomby/Mapperatorinator-v32")
    ap.add_argument("--seed-aff", type=Path, default=None)
    ap.add_argument("--diff-class", type=int, default=2, choices=[0, 1, 2, 3, 4])
    ap.add_argument("--rating", type=float, default=10.0)
    ap.add_argument("--bpm", type=float, default=None, help="Known song BPM; auto-estimated if omitted.")
    ap.add_argument("--offset", type=int, default=0, help="AudioOffset in milliseconds.")
    ap.add_argument("--timing-mode", type=str, choices=["auto", "model"], default="auto")
    ap.add_argument("--target-combo", type=int, default=None)
    ap.add_argument("--num-candidates", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--lookback", type=float, default=0.2)
    ap.add_argument("--lookahead", type=float, default=0.0)
    ap.add_argument("--max-new-tokens", type=int, default=1800)
    ap.add_argument("--max-windows", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--style",
        type=str,
        choices=list(ARCAEA_STYLE_PRESETS.keys()) + ["custom"],
        default="balanced",
        help="Chart style preset: balanced (standard mixed arc/tap), stream (tap/burst heavy), sky_ground (alternations), arc_heavy (dual arcs), or custom.",
    )
    ap.add_argument("--tap-bias", type=float, default=None, help="Optional logit bias override for ground Tap (CIRCLE) tokens.")
    ap.add_argument("--arctap-bias", type=float, default=None, help="Optional logit bias override for ARCTAP type tokens.")
    ap.add_argument("--arc-bias", type=float, default=None, help="Optional logit bias override for ARC_START type tokens.")
    ap.add_argument("--dual-arc-bias", type=float, default=None, help="Optional bonus bias override on ARC_START when one color is open.")
    ap.add_argument("--curve-arc-bias", type=float, default=None, help="Optional bonus bias override on non-linear arc easings.")
    ap.add_argument("--max-arc-streak-ms", type=int, default=None, help="Soft arc-fatigue threshold in ms before nudging toward tap/arctap phrases (0 disables).")
    ap.add_argument("--allow-ground-arctap", action="store_true", help="Allow ArcTaps below y=0.50 during generation.")
    ap.add_argument("--max-hold-ms", type=int, default=6000, help="Maximum allowed HoldNote duration in ms (0 disables cap).")
    ap.add_argument("--allow-multifinger", action="store_true", help="Disable strict 2-finger note filtering (allows 3+ finger overlaps).")
    ap.add_argument("--window-samples", type=int, default=4, help="Parallel batched window drafts per sliding window.")
    ap.add_argument("--no-energy-guidance", action="store_true", help="Disable audio-energy pacing guidance and silence-tail gating.")
    ap.add_argument("--no-auto-beat-phase", action="store_true", help="Disable automatic first-beat phase alignment when --offset 0.")
    ap.add_argument(
        "--patterns",
        type=str,
        default="",
        help="Comma-separated Arcaea pattern tags (English or Chinese): cross_hand(反手蛇), jack_16th(16分疊鍵/縱連), sky_ground(天地交互), trill(16分交互), chords(雙押), dual_arc(雙蛇), slam_arc(直角蛇), oob_arc(出界蛇), hold_tech(鎖手長條).",
    )
    ap.add_argument("--pattern-strength", type=float, default=1.0, help="Intensity multiplier (0.2-2.0) for pattern tags and reference .aff style cloning.")
    ap.add_argument("--reference-aff", type=Path, default=None, help="Optional reference .aff chart path to clone its charting style & pattern balance.")
    ap.add_argument("--legacy-v1-format", action="store_true", help="Decode v1 checkpoints (time_then_type=False).")
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--precision", type=str, choices=["auto", "fp32", "fp16", "bf16"], default="auto")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--log-path", type=Path, default=PROJECT_ROOT / "workspace" / "logs" / "rerank_log.json")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if not args.audio.is_file():
        raise FileNotFoundError(f"Audio file not found: {args.audio}")

    time_then_type = not args.legacy_v1_format
    coord_scale = ARC_COORD_SCALE
    max_hold_ms = args.max_hold_ms if args.max_hold_ms and args.max_hold_ms > 0 else None
    enforce_two_finger = not args.allow_multifinger
    style_biases = resolve_style_biases(
        args.style,
        tap_bias=args.tap_bias,
        arc_bias=args.arc_bias,
        arctap_bias=args.arctap_bias,
        dual_arc_bias=args.dual_arc_bias,
        curve_arc_bias=args.curve_arc_bias,
        max_arc_streak_ms=args.max_arc_streak_ms,
    )
    ref_profile: Optional[AffStyleProfile] = None
    if args.reference_aff is not None:
        if not args.reference_aff.is_file():
            raise FileNotFoundError(f"Reference .aff file not found: {args.reference_aff}")
        if args.reference_aff.suffix.lower() != ".aff":
            raise ValueError(
                f"--reference-aff expects an ArcCreate .aff chart file (not audio/other file): {args.reference_aff}"
            )
        ref_profile = extract_aff_style_profile(args.reference_aff)
        print(f"Loaded reference .aff style profile: {ref_profile.to_summary_dict()}")

    pat_controls = resolve_pattern_controls(
        style_biases,
        pattern_tags=args.patterns,
        pattern_strength=args.pattern_strength,
        reference_profile=ref_profile,
    )
    resolved_streak = int(pat_controls.max_arc_streak_ms)
    max_arc_streak_ms = resolved_streak if resolved_streak > 0 else None

    audio_active_end_ms: Optional[int] = None
    if args.dry_run:
        if args.seed_aff is None:
            raise ValueError("--seed-aff is required in --dry-run mode")
        candidates, timings, audio_offset = _build_dry_run_candidates(args.seed_aff, args.num_candidates)
    else:
        if args.checkpoint_dir is None:
            raise ValueError("--checkpoint-dir is required for live inference (or pass --dry-run)")
        model, tokenizer = load_arcaea_checkpoint(
            args.checkpoint_dir,
            pretrained_path=args.pretrained_path,
            device=args.device,
            precision=args.precision,
        )
        generator = ArcaeaChartGenerator(model, tokenizer)
        coord_scale = generator.coord_scale
        gen_cfg = ArcaeaGenerationConfig(
            diff_class=args.diff_class,
            rating=args.rating,
            style=args.style,
            target_combo=args.target_combo,
            bpm=args.bpm,
            offset_ms=args.offset,
            timing_mode=args.timing_mode,
            time_then_type=time_then_type,
            tap_bias=pat_controls.tap_bias,
            arctap_bias=pat_controls.arctap_bias,
            arc_bias=pat_controls.arc_bias,
            dual_arc_bias=pat_controls.dual_arc_bias,
            curve_arc_bias=pat_controls.curve_arc_bias,
            max_arc_streak_ms=max_arc_streak_ms,
            forbid_fast_jack_ms=pat_controls.forbid_fast_jack_ms,
            forbid_ground_arctap=not args.allow_ground_arctap,
            max_hold_ms=args.max_hold_ms,
            enforce_two_finger=enforce_two_finger,
            temperature=args.temperature,
            top_p=args.top_p,
            lookback=args.lookback,
            lookahead=args.lookahead,
            max_new_tokens_per_window=args.max_new_tokens,
            max_windows=args.max_windows,
            window_samples=max(1, int(args.window_samples)),
            energy_guidance=not args.no_energy_guidance,
            auto_beat_phase=not args.no_auto_beat_phase,
            pattern_tags=tuple(pat_controls.pattern_tags),
            cross_hand_bias=pat_controls.cross_hand_bias,
            jack_16th_bias=pat_controls.jack_16th_bias,
            sky_ground_alt_bias=pat_controls.sky_ground_alt_bias,
            chord_bias=pat_controls.chord_bias,
            hold_bias=pat_controls.hold_bias,
            slam_bias=pat_controls.slam_bias,
            oob_arc_bias=pat_controls.oob_arc_bias,
            trill_bias=pat_controls.trill_bias,
            burst_cap_bonus=pat_controls.burst_cap_bonus,
            reference_profile=ref_profile,
            seed=args.seed,
        )
        print(
            f"Style='{args.style}', patterns={pat_controls.pattern_tags}, ref_aff={args.reference_aff} -> "
            f"tap={pat_controls.tap_bias:.2f}, arc={pat_controls.arc_bias:.2f}, at={pat_controls.arctap_bias:.2f}, "
            f"dual={pat_controls.dual_arc_bias:.2f}, cross={pat_controls.cross_hand_bias:.2f}, jack={pat_controls.jack_16th_bias:.2f}"
        )
        candidates, timings = generator.generate_candidates(
            args.audio,
            gen_cfg,
            num_candidates=args.num_candidates,
            verbose=True,
        )
        audio_offset = args.offset
        if not args.no_energy_guidance and generator.last_active_end_ms is not None:
            audio_active_end_ms = int(round(generator.last_active_end_ms))

    combo_range = None
    if args.diff_class >= 2:
        if args.rating >= 11.5:
            combo_range = (1650, 2300)
        elif args.rating >= 11.0:
            combo_range = (1380, 1900)
        elif args.rating >= 10.4:
            combo_range = (1050, 1550)
        else:
            combo_range = (900, 1450)

    best_idx, best_aff, best_res, logs = rerank_candidates(
        candidates,
        timings,
        audio_path=args.audio,
        target_diff_class=args.diff_class,
        target_combo_range=combo_range,
        audio_offset=audio_offset,
        time_then_type=time_then_type,
        coord_scale=coord_scale,
        max_hold_ms=max_hold_ms,
        enforce_two_finger=enforce_two_finger,
        audio_active_end_ms=audio_active_end_ms,
        style=args.style,
        target_rating=args.rating,
        allow_fast_jacks=pat_controls.allow_fast_jacks,
        preserve_cross_hand=pat_controls.preserve_cross_hand,
        pattern_tags=pat_controls.pattern_tags,
        reference_profile=ref_profile,
    )

    diff_file = f"{args.diff_class}.aff"
    out_dir = export_clean_arccreate_chart(
        args.output_dir,
        best_aff,
        args.audio,
        diff_filename=diff_file,
    )

    args.log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(args.log_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "selected_candidate": best_idx,
                "output_dir": str(out_dir),
                "output_files": sorted(p.name for p in out_dir.iterdir()),
                "checkpoint_dir": str(args.checkpoint_dir) if args.checkpoint_dir else None,
                "bpm_used": timings[0].bpm if timings else args.bpm,
                "timing_mode": args.timing_mode,
                "diff_class": args.diff_class,
                "rating": args.rating,
                "style": args.style,
                "patterns": pat_controls.pattern_tags,
                "pattern_strength": args.pattern_strength,
                "reference_aff": str(args.reference_aff) if args.reference_aff else None,
                "reference_profile": ref_profile.to_summary_dict() if ref_profile else None,
                "style_biases": style_biases,
                "candidates": logs,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"Selected candidate #{best_idx} (playable={best_res.is_playable}, reward={best_res.total_reward})")
    print(f"Exported clean chart files: {[p.name for p in out_dir.iterdir()]}")


if __name__ == "__main__":
    main()
