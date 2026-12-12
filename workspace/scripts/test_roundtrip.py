"""Round-trip verification for ArcCreate .aff parser and Mapperatorinator tokenizer."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = PROJECT_ROOT / "Mapperatorinator-main"
sys.path.insert(0, str(REPO_ROOT / "osuT5"))

from osuT5.config import TrainConfig  # noqa: E402
from osuT5.dataset.aff_parser import (  # noqa: E402
    AffChart,
    AffEventDecoder,
    AffParser,
    ArcNote,
    HoldNote,
    TapNote,
    TimingEvent,
    TimingGroup,
    estimate_arcaea_combo,
    parse_aff_file,
    parse_aff_text,
    serialize_aff,
)
from osuT5.tokenizer import Tokenizer  # noqa: E402


def _normalize_chart_signature(chart: AffChart) -> tuple:
    """Create canonical structural signature of an AffChart for exact AST equality."""
    def item_sig(it):
        if isinstance(it, TimingEvent):
            return ("timing", it.time, round(it.bpm, 2), round(it.beats, 2))
        if isinstance(it, TapNote):
            return ("tap", it.time, it.lane)
        if isinstance(it, HoldNote):
            return ("hold", it.start_time, it.end_time, it.lane)
        if isinstance(it, ArcNote):
            return (
                "arc",
                it.start_time,
                it.end_time,
                round(it.x_start, 2),
                round(it.x_end, 2),
                it.easing,
                round(it.y_start, 2),
                round(it.y_end, 2),
                it.color,
                it.sfx,
                it.arc_type,
                round(it.smoothness, 2) if it.smoothness is not None else None,
                tuple(at.time for at in it.arctaps),
            )
        if isinstance(it, TimingGroup):
            return ("tg", it.attributes, tuple(item_sig(s) for s in it.events))
        return (type(it).__name__, str(it))

    return (
        chart.header.audio_offset,
        round(chart.header.timing_point_density_factor, 6)
        if chart.header.timing_point_density_factor is not None
        else None,
        tuple(chart.header.extra_headers),
        tuple(item_sig(ev) for ev in chart.events),
    )


def _count_playable(chart: AffChart) -> dict[str, int]:
    taps = holds = solid_arcs = arctaps = 0
    for ev in chart.events:
        items = ev.events if isinstance(ev, TimingGroup) else [ev]
        if isinstance(ev, TimingGroup) and ev.is_noinput:
            continue
        for it in items:
            if isinstance(it, TapNote):
                taps += 1
            elif isinstance(it, HoldNote):
                holds += 1
            elif isinstance(it, ArcNote):
                if it.is_solid:
                    solid_arcs += 1
                arctaps += len(it.arctaps)
    return {"taps": taps, "holds": holds, "solid_arcs": solid_arcs, "arctaps": arctaps}


def _synthetic_roundtrip_aff() -> str:
    return (
        "AudioOffset:0\n"
        "TimingPointDensityFactor:1.5\n"
        "-\n"
        "timing(0,180.00,4.00);\n"
        "(0,1);\n"
        "(333,4);\n"
        "hold(666,1333,2);\n"
        "arc(1333,2000,0.00,1.00,si,0.00,1.00,0,none,false);\n"
        "arc(2000,2666,1.00,0.25,so,1.00,0.50,0,none,false);\n"
        "arc(2666,2833,0.25,0.75,s,0.50,0.50,1,none,false);\n"
        "arc(1000,1001,0.50,0.50,s,1.00,1.00,0,none,true)[arctap(1000)];\n"
        "timinggroup(){\n"
        "  timing(0,180.00,4.00);\n"
        "  (3000,2);\n"
        "  (3000,3);\n"
        "};\n"
    )


def main() -> None:
    parser_cli = argparse.ArgumentParser(description="Verify .aff AST & tokenizer round-trip integrity.")
    parser_cli.add_argument(
        "--dataset-root",
        type=Path,
        default=None,
        help="Optional directory of user .aff files to run full-corpus roundtrip over.",
    )
    args = parser_cli.parse_args()

    aff_files: list[Path] = []
    if args.dataset_root is not None:
        if not args.dataset_root.is_dir():
            raise FileNotFoundError(f"Dataset directory not found: {args.dataset_root}")
        aff_files = sorted(args.dataset_root.rglob("*.aff"))
        assert len(aff_files) > 0, f"No .aff files found under {args.dataset_root}"

    # Configure TrainConfig for Arcaea round-trip
    cfg = TrainConfig()
    cfg.data.dataset_type = "arcaea"
    cfg.data.gamemodes = [3, 4]
    cfg.data.add_arcaea_tokens = True
    cfg.data.add_arcaea_diff_class_token = True
    cfg.data.add_arcaea_density_token = True
    cfg.data.add_style_token = False
    cfg.data.add_mapper_token = False
    cfg.data.add_descriptors = False
    cfg.data.arcaea_emit_traces = True
    cfg.data.arcaea_include_timinggroups = True
    cfg.data.types_first = False
    cfg.data.arcaea_time_then_type = True
    cfg.data.add_timing = False
    cfg.data.add_snapping = True
    cfg.data.sustain_interval = None
    cfg.data.src_seq_len = 2048
    cfg.model.spectrogram.hop_length = 128
    cfg.model.spectrogram.sample_rate = 16000

    # Also test extend_for_arcaea starting from a base osu!-only tokenizer
    base_cfg = TrainConfig()
    base_cfg.data.dataset_type = "ors"
    base_cfg.data.train_dataset_path = ""
    base_cfg.data.gamemodes = [0, 1, 2, 3]
    base_cfg.data.add_gamemode_token = True
    base_cfg.data.add_style_token = False
    base_cfg.data.add_mapper_token = False
    base_cfg.data.add_descriptors = False
    base_cfg.data.add_diff_token = True
    base_cfg.data.add_positions = True
    base_cfg.data.position_precision = 32
    base_cfg.data.position_split_axes = False
    base_cfg.data.position_refinement = 2
    base_cfg.data.add_distances = False
    base_cfg.data.add_sv = True
    base_cfg.data.types_first = False
    base_cfg.data.src_seq_len = 2048
    base_cfg.model.spectrogram.hop_length = 128
    base_cfg.model.spectrogram.sample_rate = 16000
    base_tok = Tokenizer(base_cfg)
    extended_tok, input_remap = base_tok.extend_for_arcaea(cfg)
    for old_in_id, new_in_id in input_remap.items():
        assert base_tok.decode(old_in_id) == extended_tok.decode(new_in_id)

    tokenizer = Tokenizer(cfg)
    parser = AffParser(cfg, tokenizer)
    decoder = AffEventDecoder(types_first=False, time_then_type=True, coord_scale=20, max_solid_arc_ms=12000)

    # Verify all aff_example files and continuous-arc ordering (ARC_END before ARC_START at turn boundary)
    from osuT5.event import EventType as ET
    example_dir = PROJECT_ROOT / "aff_example"
    if example_dir.exists():
        for ex in sorted(example_dir.glob("*.aff")):
            ex_chart = parse_aff_file(ex)
            ex_evs, _ = parser.parse(ex_chart, emit_traces=True, include_noinput=False)
            ex_rec = decoder.decode(ex_evs, timings=ex_chart.root_timings(), snap_to_grid=False)
            if ex.name == "arc_turn_example.aff":
                t3000_types = []
                cur_t = 0
                for ev in ex_evs:
                    if ev.type == ET.TIME_SHIFT:
                        cur_t = ev.value
                    elif cur_t == 3000 and ev.type in (ET.ARC_END, ET.ARC_START):
                        t3000_types.append(ev.type)
                assert t3000_types == [ET.ARC_END, ET.ARC_START], f"Expected [ARC_END, ARC_START] at t=3000, got {t3000_types}"
                rec_arcs = [e for e in ex_rec.events if isinstance(e, ArcNote)]
                assert len(rec_arcs) == 2 and rec_arcs[0].end_time == 3000 and rec_arcs[1].start_time == 3000
        print(f"Verified all aff_example/*.aff files in {example_dir}")

    # Always verify comprehensive synthetic chart round-trip even without external dataset
    syn_chart1 = parse_aff_text(_synthetic_roundtrip_aff())
    syn_chart2 = parse_aff_text(serialize_aff(syn_chart1))
    assert _normalize_chart_signature(syn_chart1) == _normalize_chart_signature(syn_chart2)
    syn_evs, _ = parser.parse(syn_chart1, emit_traces=True, include_noinput=False)
    syn_rec = decoder.decode(
        [tokenizer.decode(tokenizer.encode(ev)) if ev.type.value != "t" else ev for ev in syn_evs],
        timings=syn_chart1.root_timings(),
        audio_offset=syn_chart1.header.audio_offset,
        timing_point_density_factor=syn_chart1.header.timing_point_density_factor,
        snap_to_grid=True,
    )
    assert _count_playable(parse_aff_text(serialize_aff(syn_rec))) == _count_playable(syn_chart1)
    print("Verified comprehensive synthetic .aff AST & tokenizer round-trip")

    ast_passed = 0
    ast_failures = []
    token_passed = 0
    token_failures = []

    tap_retention = []
    hold_retention = []
    arc_retention = []
    arctap_retention = []
    quant_time_diffs = []

    for idx, af in enumerate(aff_files, 1):
        if idx % 250 == 0:
            print(f"Progress: {idx}/{len(aff_files)} (ast_passed={ast_passed}, token_passed={token_passed})", flush=True)
        rel = str(af.relative_to(args.dataset_root))
        # 1. AST Lossless Round-trip
        try:
            chart1 = parse_aff_file(af)
            text_out = serialize_aff(chart1)
            chart2 = parse_aff_text(text_out)
            sig1 = _normalize_chart_signature(chart1)
            sig2 = _normalize_chart_signature(chart2)
            if sig1 != sig2:
                raise AssertionError("AST signature mismatch after serialize -> reparse")
            ast_passed += 1
        except Exception as e:
            ast_failures.append({"file": rel, "error": str(e)})
            continue

        # 2. Token Encode -> Decode Round-trip (simulate 10ms TIME_SHIFT quantization as in SequenceDatasetMixin)
        try:
            events, event_times = parser.parse(chart1, emit_traces=True, include_noinput=False)
            quantized_events = []
            for ev in events:
                if ev.type.value == "t":
                    # Simulate 10ms quantization step relative to 0 (with clip check)
                    q_ms = int(ev.value // 10) * 10
                    quant_time_diffs.append(abs(ev.value - q_ms))
                    # Verify step token encodes/decodes cleanly within sequence window
                    step_val = int(np.clip(ev.value // 10, -100, 100))
                    tid_step = tokenizer.encode(type(ev)(ev.type, step_val))
                    _ = tokenizer.decode(tid_step)
                    quantized_events.append(type(ev)(ev.type, q_ms))
                else:
                    tid = tokenizer.encode(ev)
                    decoded_ev = tokenizer.decode(tid)
                    quantized_events.append(decoded_ev)

            reconstructed = decoder.decode(
                quantized_events,
                timings=chart1.root_timings(),
                audio_offset=chart1.header.audio_offset,
                timing_point_density_factor=chart1.header.timing_point_density_factor,
                snap_to_grid=True,
            )
            aff_out = serialize_aff(reconstructed)
            reparsed = parse_aff_text(aff_out)

            c_orig = _count_playable(chart1)
            c_rec = _count_playable(reparsed)
            if c_orig["taps"] > 0:
                tap_retention.append(c_rec["taps"] / c_orig["taps"])
            if c_orig["holds"] > 0:
                hold_retention.append(c_rec["holds"] / c_orig["holds"])
            if c_orig["solid_arcs"] > 0:
                arc_retention.append(c_rec["solid_arcs"] / c_orig["solid_arcs"])
            if c_orig["arctaps"] > 0:
                arctap_retention.append(c_rec["arctaps"] / c_orig["arctaps"])
            _ = estimate_arcaea_combo(reparsed)
            token_passed += 1
        except Exception as e:
            token_failures.append({"file": rel, "error": str(e)})

    report = {
        "total_files": len(aff_files),
        "ast_passed": ast_passed,
        "ast_failed": len(ast_failures),
        "ast_failures": ast_failures[:10],
        "token_passed": token_passed,
        "token_failed": len(token_failures),
        "token_failures": token_failures[:10],
        "mean_tap_retention": float(np.mean(tap_retention)) if tap_retention else 1.0,
        "mean_hold_retention": float(np.mean(hold_retention)) if hold_retention else 1.0,
        "mean_solid_arc_retention": float(np.mean(arc_retention)) if arc_retention else 1.0,
        "mean_arctap_retention": float(np.mean(arctap_retention)) if arctap_retention else 1.0,
        "tokenizer_vocab_out": tokenizer.vocab_size_out,
        "tokenizer_vocab_in": tokenizer.vocab_size_in,
        "extended_from_base_vocab_out": extended_tok.vocab_size_out,
        "extended_from_base_vocab_in": extended_tok.vocab_size_in,
    }

    if aff_files:
        report_path = PROJECT_ROOT / "workspace" / "logs" / "roundtrip_report.json"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

    print(json.dumps(report, indent=2, ensure_ascii=False))
    assert ast_passed == len(aff_files), f"AST failures: {ast_failures[:5]}"
    assert token_passed == len(aff_files), f"Token failures: {token_failures[:5]}"


if __name__ == "__main__":
    main()
