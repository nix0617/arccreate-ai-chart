"""End-to-end smoke test for ArcaeaDataset, vocab expansion, VarWhisper LoRA training, and Best-of-N reranking."""

from __future__ import annotations

import shutil
import subprocess
import sys
from multiprocessing.managers import Namespace
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = PROJECT_ROOT / "Mapperatorinator-main"
sys.path.insert(0, str(REPO_ROOT))

from osuT5.osuT5.config import TrainConfig  # noqa: E402
from osuT5.osuT5.dataset.aff_parser import AffParser  # noqa: E402
from osuT5.osuT5.dataset.arcaea_dataset import ArcaeaDataset, ArcaeaDatasetIterable  # noqa: E402
from osuT5.osuT5.model.custom_transformers.configuration_varwhisper import VarWhisperConfig  # noqa: E402
from osuT5.osuT5.tokenizer import EventType, Tokenizer  # noqa: E402
from osuT5.osuT5.utils.model_utils import (  # noqa: E402
    _get_model,
    resize_embeddings_for_arcaea,
    save_lora_checkpoint_metadata,
)


def _write_click_track_ogg(path: Path, bpm: float = 196.0, duration_s: float = 12.0, sr: int = 16000) -> Path:
    import numpy as np
    import soundfile as sf

    n_samples = int(duration_s * sr)
    wave = np.zeros(n_samples, dtype=np.float32)
    step = 60.0 / bpm
    click_len = int(0.03 * sr)
    click_t = np.arange(click_len, dtype=np.float32) / sr
    kick = np.sin(2.0 * np.pi * 800.0 * click_t) * np.exp(-click_t * 90.0)
    hat = np.sin(2.0 * np.pi * 2400.0 * click_t) * np.exp(-click_t * 140.0)
    t = 0.0
    while t < duration_s - 0.05:
        pos = int(round(t * sr))
        end = min(n_samples, pos + click_len)
        wave[pos:end] += (0.85 * kick[: end - pos]).astype(np.float32)
        off_pos = int(round((t + step * 0.5) * sr))
        if off_pos + 10 < n_samples:
            off_end = min(n_samples, off_pos + click_len)
            wave[off_pos:off_end] += (0.40 * hat[: off_end - off_pos]).astype(np.float32)
        t += step
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.clip(wave, -0.95, 0.95), sr, format="OGG", subtype="VORBIS")
    return path


def _build_rich_synthetic_aff(bpm: float = 196.0, duration_ms: int = 11000) -> str:
    step = 60000.0 / bpm
    lines = [
        "AudioOffset:0",
        "TimingPointDensityFactor:1",
        "-",
        f"timing(0,{bpm:.2f},4.00);",
    ]
    t = 0.0
    idx = 0
    while t < duration_ms - 800:
        ms = int(round(t))
        if idx % 6 == 0:
            lines.append(f"({ms},{1 + (idx % 4)});")
        elif idx % 6 == 1:
            e = int(round(t + step))
            lines.append(f"arc({ms},{e},0.00,1.00,si,0.50,1.00,0,none,false);")
            lines.append(f"({ms},4);")
        elif idx % 6 == 2:
            lines.append(f"arc({ms},{ms + 1},0.50,0.50,s,1.00,1.00,0,none,true)[arctap({ms})];")
        elif idx % 6 == 3:
            e = int(round(t + step))
            lines.append(f"arc({ms},{e},0.00,0.50,so,1.00,0.50,0,none,false);")
            lines.append(f"arc({ms},{e},1.00,0.50,so,1.00,0.50,1,none,false);")
        elif idx % 6 == 4:
            e = int(round(t + step * 0.75))
            lines.append(f"hold({ms},{e},2);")
        else:
            lines.append(f"({ms},{(idx % 2) + 1});")
            lines.append(f"({ms + int(round(step * 0.5))},{3 + (idx % 2)});")
        t += step
        idx += 1
    return "\n".join(lines) + "\n"


def _create_synthetic_byod_dataset(base_dir: Path) -> tuple[Path, Path, Path, Path]:
    """Create a minimal 4-song synthetic BYOD dataset and preprocess it into chart_metadata.parquet."""
    ds_root = base_dir / "dataset"
    specs = [
        ("song_hi_a", 11.2, 196.0, "Future"),
        ("song_hi_b", 10.8, 180.0, "Beyond"),
        ("song_lo_a", 4.0, 130.0, "Present"),
        ("song_val", 10.6, 175.0, "Future"),
    ]
    sample_audio = None
    sample_aff = None
    for name, cc, bpm, diff_label in specs:
        sdir = ds_root / name
        sdir.mkdir(parents=True, exist_ok=True)
        aud_p = _write_click_track_ogg(sdir / "base.ogg", bpm=bpm, duration_s=12.0)
        aff_p = sdir / "2.aff"
        aff_p.write_text(_build_rich_synthetic_aff(bpm=bpm, duration_ms=11000), encoding="utf-8")
        arcproj_p = sdir / f"{name}.arcproj"
        arcproj_p.write_text(
            f"title: {name}\ncharts:\n- chartPath: 2.aff\n  audioPath: base.ogg\n  difficulty: {diff_label}\n  chartConstant: {cc}\n  baseBpm: {bpm}\n",
            encoding="utf-8",
        )
        if name == "song_hi_a":
            sample_audio = aud_p
            sample_aff = aff_p

    out_pq = base_dir / "workspace" / "data" / "chart_metadata.parquet"
    summary_p = base_dir / "workspace" / "logs" / "preprocess_summary.json"
    subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "workspace" / "scripts" / "preprocess_dataset.py"),
            "--dataset-root", str(ds_root),
            "--out-parquet", str(out_pq),
            "--summary-json", str(summary_p),
            "--val-fraction", "0.25",
            "--min-duration-s", "4.0",
            "--min-combo", "5",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert out_pq.is_file() and sample_audio is not None and sample_aff is not None
    return ds_root, out_pq, sample_audio, sample_aff


def _make_arcaea_cfg(metadata_path: str = "", audio_root: str = "") -> TrainConfig:
    cfg = TrainConfig()
    cfg.device = "cpu"
    cfg.data.dataset_type = "arcaea"
    cfg.data.train_dataset_path = metadata_path
    cfg.data.test_dataset_path = metadata_path
    cfg.data.arcaea_audio_root = audio_root
    cfg.data.train_dataset_start = 0
    cfg.data.train_dataset_end = 4
    cfg.data.test_dataset_start = 0
    cfg.data.test_dataset_end = 2
    cfg.data.gamemodes = [3, 4]
    cfg.data.add_arcaea_tokens = True
    cfg.data.add_arcaea_diff_class_token = True
    cfg.data.add_arcaea_density_token = True
    cfg.data.add_style_token = False
    cfg.data.add_mapper_token = False
    cfg.data.add_descriptors = False
    cfg.data.add_year_token = False
    cfg.data.add_hitsounded_token = False
    cfg.data.add_cs_token = False
    cfg.data.add_global_sv_token = False
    cfg.data.add_keycount_token = False
    cfg.data.add_hold_note_ratio_token = False
    cfg.data.add_scroll_speed_ratio_token = False
    cfg.data.add_sv_special_token = False
    cfg.data.add_kiai_special_token = False
    cfg.data.add_positions = False
    cfg.data.add_distances = False
    cfg.data.add_hitsounds = False
    cfg.data.add_sv = False
    cfg.data.add_timing = False
    cfg.data.add_timing_points = True
    cfg.data.add_snapping = True
    cfg.data.types_first = False
    cfg.data.arcaea_time_then_type = True
    cfg.data.arcaea_token_weight = 1.5
    cfg.data.src_seq_len = 512
    cfg.data.tgt_seq_len = 512
    cfg.data.sustain_interval = 8000
    cfg.model.name = "OliBomby/varwhisper-small"
    cfg.model.input_features = True
    cfg.model.project_encoder_input = False
    cfg.model.spectrogram.implementation = "torchaudio"
    cfg.model.spectrogram.log_scale = True
    cfg.model.spectrogram.n_mels = 64
    cfg.model.spectrogram.hop_length = 128
    cfg.model.spectrogram.sample_rate = 16000
    cfg.lora_metadata.ckpt_subfolders = None
    return cfg


def test_vocab_resize_lora_training_and_rerank(tmp_path: Path, monkeypatch):
    # Monkeypatch VarWhisperConfig.from_pretrained to run offline with a tiny VarWhisper architecture
    tiny_vw = VarWhisperConfig(
        d_model=64,
        encoder_layers=1,
        decoder_layers=1,
        encoder_attention_heads=4,
        decoder_attention_heads=4,
        encoder_ffn_dim=128,
        decoder_ffn_dim=128,
        num_mel_bins=64,
        tie_word_embeddings=False,
    )
    monkeypatch.setattr(VarWhisperConfig, "from_pretrained", classmethod(lambda cls, *a, **kw: tiny_vw))

    # 1. Base osu! tokenizer -> extend_for_arcaea
    base_cfg = _make_arcaea_cfg()
    base_cfg.data.dataset_type = "ors"
    base_cfg.data.train_dataset_path = ""
    base_cfg.data.gamemodes = [0, 1, 2, 3]
    base_cfg.data.add_arcaea_tokens = False
    base_cfg.data.add_arcaea_diff_class_token = False
    base_cfg.data.add_arcaea_density_token = False

    old_tok = Tokenizer(base_cfg)
    assert not old_tok.has_arcaea_tokens

    ds_root, meta_pq, sample_audio, sample_aff = _create_synthetic_byod_dataset(tmp_path)
    arcaea_cfg = _make_arcaea_cfg(metadata_path=str(meta_pq), audio_root=str(ds_root))
    new_tok, input_remap = old_tok.extend_for_arcaea(arcaea_cfg)
    assert new_tok.has_arcaea_tokens
    assert new_tok.vocab_size_out > old_tok.vocab_size_out
    assert new_tok.vocab_size_in > old_tok.vocab_size_in
    assert new_tok.event_range[EventType.ARC_X].min_value == -20
    assert new_tok.event_range[EventType.ARC_X].max_value == 40
    assert new_tok.event_range[EventType.ARC_Y].min_value == -4
    assert new_tok.event_range[EventType.ARC_Y].max_value == 40

    # 2. Build tiny Mapperatorinator on old_tok, snapshot weights, resize for Arcaea
    model = _get_model(base_cfg, old_tok, dtype=torch.float32, attn_implementation="sdpa")
    old_dec_w = model.decoder_embedder.weight.detach().clone()
    old_proj_w = model.get_output_embeddings().weight.detach().clone()

    model = resize_embeddings_for_arcaea(model, old_tok, new_tok, input_remap)
    assert model.decoder_embedder.weight.shape == (new_tok.vocab_size_in, 64)
    assert model.get_output_embeddings().weight.shape == (new_tok.vocab_size_out, 64)
    assert torch.allclose(model.decoder_embedder.weight[: old_tok.vocab_size_out], old_dec_w[: old_tok.vocab_size_out])
    assert torch.allclose(model.get_output_embeddings().weight[: old_tok.vocab_size_out], old_proj_w[: old_tok.vocab_size_out])
    for old_in_id, new_in_id in input_remap.items():
        assert torch.allclose(model.decoder_embedder.weight[new_in_id], old_dec_w[old_in_id])

    # 3. Enable gradient checkpointing (same hook as train.py) + wrap with PEFT LoRA
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    enc = model.transformer.model.encoder
    enc.conv2.register_forward_hook(
        lambda _mod, _inp, out: out.detach().requires_grad_(True)
        if _mod.training and torch.is_tensor(out) and not out.requires_grad
        else out
    )
    assert enc.layers[0].gradient_checkpointing is True
    assert model.transformer.model.decoder.layers[0].gradient_checkpointing is True

    from peft import LoraConfig, PeftModel, get_peft_model

    lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["Wq", "Wkv", "Wqkv", "Wo"],
        modules_to_save=["decoder_embedder", "proj_out"],
        lora_dropout=0.0,
        bias="none",
    )
    peft_model = get_peft_model(model, lora_cfg)
    trainable = [n for n, p in peft_model.named_parameters() if p.requires_grad]
    assert any("decoder_embedder" in n for n in trainable)
    assert any("proj_out" in n for n in trainable)
    assert any("lora_" in n for n in trainable)

    # 4. Stream real batches from ArcaeaDataset -> DataLoader (also test cross-platform rel path fallback)
    ds = ArcaeaDataset(arcaea_cfg.data, AffParser(arcaea_cfg, new_tok), new_tok, test=False, shared=None)
    stale_row = ds.metadata.iloc[0].copy()
    stale_row["aff_path"] = "/nonexistent/mac/path/0.aff"
    stale_row["audio_path"] = "/nonexistent/mac/path/base.ogg"
    it_helper = ArcaeaDatasetIterable(
        ds.metadata, arcaea_cfg.data, ds.parser, new_tok, test=False, shared=None, metadata_path=ds.metadata_path
    )
    resolved_aff, resolved_aud = it_helper._resolve_paths(stale_row)
    assert resolved_aff.exists() and resolved_aud.exists(), f"Relative fallback failed: {resolved_aff}, {resolved_aud}"

    loader = torch.utils.data.DataLoader(ds, batch_size=2)
    optimizer = torch.optim.AdamW([p for p in peft_model.parameters() if p.requires_grad], lr=1e-3)

    peft_model.train()
    steps_run = 0
    for batch in loader:
        assert batch["decoder_input_ids"].max().item() < new_tok.vocab_size_in
        valid_labels = batch["labels"][batch["labels"] != -100]
        if len(valid_labels) > 0:
            assert valid_labels.max().item() < new_tok.vocab_size_out
        out = peft_model(**batch)
        assert torch.isfinite(out.loss)
        optimizer.zero_grad()
        out.loss.backward()
        if steps_run == 0:
            enc_grads = [
                p.grad for n, p in peft_model.named_parameters()
                if "encoder.layers" in n and "lora_B" in n and p.requires_grad
            ]
            dec_grads = [
                p.grad for n, p in peft_model.named_parameters()
                if "decoder.layers" in n and "lora_B" in n and p.requires_grad
            ]
            emb_grads = [
                p.grad for n, p in peft_model.named_parameters()
                if ("decoder_embedder.modules_to_save" in n or "proj_out.modules_to_save" in n) and p.requires_grad
            ]
            assert enc_grads and all(g is not None and torch.isfinite(g).all() and g.abs().sum() > 0 for g in enc_grads)
            assert dec_grads and all(g is not None and torch.isfinite(g).all() and g.abs().sum() > 0 for g in dec_grads)
            assert emb_grads and all(g is not None and torch.isfinite(g).all() and g.abs().sum() > 0 for g in emb_grads)
        optimizer.step()
        steps_run += 1
        if steps_run >= 2:
            break
    assert steps_run == 2

    # 5. Save and reload LoRA checkpoint
    ckpt_dir = tmp_path / "lora_ckpt"
    peft_model.save_pretrained(ckpt_dir)
    save_lora_checkpoint_metadata(ckpt_dir, arcaea_cfg)
    assert (ckpt_dir / "adapter_config.json").exists()

    # Verify Stage-2 trainable warm-start (PeftModel.from_pretrained(..., is_trainable=True))
    base_for_stage2 = _get_model(arcaea_cfg, new_tok, dtype=torch.float32, attn_implementation="sdpa")
    base_for_stage2.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(base_for_stage2, "enable_input_require_grads"):
        base_for_stage2.enable_input_require_grads()
    enc2 = base_for_stage2.transformer.model.encoder
    enc2.conv2.register_forward_hook(
        lambda _mod, _inp, out: out.detach().requires_grad_(True)
        if _mod.training and torch.is_tensor(out) and not out.requires_grad
        else out
    )
    stage2_model = PeftModel.from_pretrained(base_for_stage2, ckpt_dir, is_trainable=True)
    stage2_model.train()
    stage2_out = stage2_model(**batch)
    assert torch.isfinite(stage2_out.loss)
    stage2_out.loss.backward()
    stage2_grads = [p.grad for n, p in stage2_model.named_parameters() if p.requires_grad and "lora_B" in n]
    assert stage2_grads and all(g is not None and torch.isfinite(g).all() for g in stage2_grads)

    base_for_reload = _get_model(arcaea_cfg, new_tok, dtype=torch.float32, attn_implementation="sdpa")
    reloaded = PeftModel.from_pretrained(base_for_reload, ckpt_dir).merge_and_unload()
    reloaded.eval()
    with torch.no_grad():
        eval_out = reloaded(**batch)
        assert torch.isfinite(eval_out.loss)

    # 6. Verify sample_and_rerank.py --dry-run produces a clean ArcCreate output folder
    out_chart_dir = tmp_path / "smoke_chart_out"
    if out_chart_dir.exists():
        shutil.rmtree(out_chart_dir)
    cmd = [
        sys.executable,
        str(PROJECT_ROOT / "workspace" / "scripts" / "sample_and_rerank.py"),
        "--audio",
        str(sample_audio),
        "--seed-aff",
        str(sample_aff),
        "--diff-class",
        "2",
        "--num-candidates",
        "4",
        "--output-dir",
        str(out_chart_dir),
        "--log-path",
        str(tmp_path / "rerank_smoke.json"),
        "--dry-run",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    assert "Selected candidate #" in res.stdout
    files_in_out = sorted(p.name for p in out_chart_dir.iterdir())
    assert files_in_out == ["2.aff", "base.ogg"], f"Unexpected files in output chart dir: {files_in_out}"


def test_live_inference_generator_and_rerank(tmp_path: Path, monkeypatch):
    from peft import LoraConfig, get_peft_model

    from osuT5.osuT5.dataset.aff_parser import (
        AffEventDecoder,
        ArcNote,
        HoldNote,
        TapNote,
        TimingEvent,
        parse_aff_file,
        parse_aff_text,
    )
    from osuT5.osuT5.event import Event
    from osuT5.osuT5.inference.aff_postprocessor import (
        AffPostprocessor,
        clean_aff_chart,
        export_clean_arccreate_chart,
    )
    from osuT5.osuT5.inference.aff_validator import validate_aff
    from osuT5.osuT5.inference.arcaea_generator import (
        ArcaeaChartGenerator,
        ArcaeaGenerationConfig,
        ArcaeaStateLogitsProcessor,
        _default_combo_for_rating,
        load_arcaea_checkpoint,
        resolve_style_biases,
    )
    from osuT5.osuT5.model.modeling_mapperatorinator import Mapperatorinator

    sys.path.insert(0, str(PROJECT_ROOT / "workspace" / "scripts"))
    from sample_and_rerank import rerank_candidates

    tiny_vw = VarWhisperConfig(
        d_model=64,
        encoder_layers=1,
        decoder_layers=1,
        encoder_attention_heads=4,
        decoder_attention_heads=4,
        encoder_ffn_dim=128,
        decoder_ffn_dim=128,
        num_mel_bins=64,
        tie_word_embeddings=False,
    )
    monkeypatch.setattr(VarWhisperConfig, "from_pretrained", classmethod(lambda cls, *a, **kw: tiny_vw))

    base_cfg = _make_arcaea_cfg()
    base_cfg.data.dataset_type = "ors"
    base_cfg.data.train_dataset_path = ""
    base_cfg.data.gamemodes = [0, 1, 2, 3]
    base_cfg.data.add_arcaea_tokens = False
    base_cfg.data.add_arcaea_diff_class_token = False
    base_cfg.data.add_arcaea_density_token = False

    old_tok = Tokenizer(base_cfg)
    ds_root, meta_pq, sample_audio, sample_aff = _create_synthetic_byod_dataset(tmp_path)
    arcaea_cfg = _make_arcaea_cfg(metadata_path=str(meta_pq), audio_root=str(ds_root))
    new_tok, input_remap = old_tok.extend_for_arcaea(arcaea_cfg)

    # 0. Verify v2 continuous-turn ordering, anti-zombie decoder, and ArcaeaStateLogitsProcessor
    v2_parser = AffParser(arcaea_cfg, new_tok)
    turn_chart = parse_aff_file(PROJECT_ROOT / "aff_example" / "arc_turn_example.aff")
    turn_evs, _ = v2_parser.parse(turn_chart, emit_traces=False)
    t3000_ops = []
    cur_t = 0
    for ev in turn_evs:
        if ev.type == EventType.TIME_SHIFT:
            cur_t = ev.value
        elif cur_t == 3000 and ev.type in (EventType.ARC_END, EventType.ARC_START):
            t3000_ops.append(ev.type)
    assert t3000_ops == [EventType.ARC_END, EventType.ARC_START]

    v2_decoder = AffEventDecoder(types_first=False, time_then_type=True, coord_scale=20, max_solid_arc_ms=12000)
    malformed_evs = [
        Event(EventType.TIME_SHIFT, 1000),
        Event(EventType.ARC_START),
        Event(EventType.ARC_COLOR, 0),
        Event(EventType.ARC_X, 0),
        Event(EventType.ARC_Y, 20),
        Event(EventType.ARC_EASING, 0),
        Event(EventType.ARC_TYPE, 0),
        # Second blue ARC_START 25s later (exceeds max_solid_arc_ms -> zombie dropped) + dangling red ARC_START at EOF
        Event(EventType.TIME_SHIFT, 26000),
        Event(EventType.ARC_START),
        Event(EventType.ARC_COLOR, 0),
        Event(EventType.ARC_X, 10),
        Event(EventType.ARC_Y, 20),
        Event(EventType.ARC_EASING, 0),
        Event(EventType.ARC_TYPE, 0),
        Event(EventType.TIME_SHIFT, 27000),
        Event(EventType.ARC_START),
        Event(EventType.ARC_COLOR, 1),
        Event(EventType.ARC_X, 20),
        Event(EventType.ARC_Y, 20),
        Event(EventType.ARC_EASING, 0),
        Event(EventType.ARC_TYPE, 0),
    ]
    cleaned_chart = v2_decoder.decode(malformed_evs, timings=[TimingEvent(0, 150.0, 4.0)])
    cleaned_arcs = [e for e in cleaned_chart.events if isinstance(e, ArcNote)]
    assert cleaned_arcs == [], f"Expected zombie and unclosed EOF arcs to be dropped, got {cleaned_arcs}"

    # Unclosed HOLD_NOTE followed by later HOLD_NOTE on same lane must degrade to TapNote (never 60s zombie hold);
    # sustained hold with missing HOLD_NOTE_END closes cleanly at last HOLD_NOTE_SUSTAIN.
    zombie_hold_evs = [
        Event(EventType.TIME_SHIFT, 1000), Event(EventType.HOLD_NOTE), Event(EventType.MANIA_COLUMN, 3),
        Event(EventType.TIME_SHIFT, 63000), Event(EventType.HOLD_NOTE), Event(EventType.MANIA_COLUMN, 3),
        Event(EventType.TIME_SHIFT, 63500), Event(EventType.HOLD_NOTE_END), Event(EventType.MANIA_COLUMN, 3),
        Event(EventType.TIME_SHIFT, 2000), Event(EventType.HOLD_NOTE), Event(EventType.MANIA_COLUMN, 1),
        Event(EventType.TIME_SHIFT, 3500), Event(EventType.HOLD_NOTE_SUSTAIN), Event(EventType.MANIA_COLUMN, 1),
        Event(EventType.TIME_SHIFT, 12000), Event(EventType.HOLD_NOTE_END), Event(EventType.MANIA_COLUMN, 1),
    ]
    zh_chart = v2_decoder.decode(zombie_hold_evs, timings=[TimingEvent(0, 150.0, 4.0)])
    zh_holds = [e for e in zh_chart.events if isinstance(e, HoldNote)]
    zh_taps = [e for e in zh_chart.events if isinstance(e, TapNote)]
    assert (1000, 3) in [(tp.time, tp.lane) for tp in zh_taps], f"Expected unclosed hold degraded to tap, got {zh_taps}"
    assert (63000, 63500, 3) in [(h.start_time, h.end_time, h.lane) for h in zh_holds], zh_holds
    assert (2000, 3500, 1) in [(h.start_time, h.end_time, h.lane) for h in zh_holds], zh_holds
    assert all((h.end_time - h.start_time) <= 6000 for h in zh_holds), zh_holds

    state_proc = ArcaeaStateLogitsProcessor(
        new_tok,
        arctap_bias=0.5,
        dual_arc_bias=0.35,
        curve_arc_bias=0.30,
        forbid_ground_arctap=True,
    )
    map_sos = new_tok.context_sos[next(c for c in new_tok.context_sos if c.value == "map")]
    scores_base = torch.zeros((1, new_tok.vocab_size_out), dtype=torch.float32)

    # No open arc -> ARC_END must be masked; ARCTAP gets +0.5 after TIME_SHIFT
    in_empty = torch.tensor([[map_sos, new_tok.encode(Event(EventType.TIME_SHIFT, 0))]], dtype=torch.long)
    out_empty = state_proc(in_empty, scores_base)
    assert out_empty[0, new_tok.event_start[EventType.ARC_END]] == -torch.inf
    assert out_empty[0, new_tok.event_start[EventType.ARCTAP]] == 0.5

    # After ARCTAP -> ARC_X, ground ARC_Y < 0.50 (q < 10) must be masked while sky ARC_Y >= 0.50 remains finite
    in_arctap_y = torch.tensor([[
        map_sos,
        new_tok.encode(Event(EventType.TIME_SHIFT, 0)),
        new_tok.encode(Event(EventType.ARCTAP)),
        new_tok.encode(Event(EventType.ARC_X, 10)),
    ]], dtype=torch.long)
    out_arctap_y = state_proc(in_arctap_y, scores_base)
    assert out_arctap_y[0, new_tok.encode(Event(EventType.ARC_Y, 0))] == -torch.inf
    assert torch.isfinite(out_arctap_y[0, new_tok.encode(Event(EventType.ARC_Y, 20))])

    # Open blue (0) -> at next TIME_SHIFT, ARC_START receives dual_arc_bias (+0.35)
    in_one_open_type = torch.tensor([[
        map_sos,
        new_tok.encode(Event(EventType.TIME_SHIFT, 0)),
        new_tok.encode(Event(EventType.ARC_START)),
        new_tok.encode(Event(EventType.ARC_COLOR, 0)),
        new_tok.encode(Event(EventType.TIME_SHIFT, 10)),
    ]], dtype=torch.long)
    out_one_open_type = state_proc(in_one_open_type, scores_base)
    assert abs(out_one_open_type[0, new_tok.event_start[EventType.ARC_START]].item() - 0.35) < 1e-5

    # After ARC_START -> COLOR -> X -> Y, curved ARC_EASING (1..7) receive curve_arc_bias (+0.30)
    in_arc_easing = torch.tensor([[
        map_sos,
        new_tok.encode(Event(EventType.TIME_SHIFT, 0)),
        new_tok.encode(Event(EventType.ARC_START)),
        new_tok.encode(Event(EventType.ARC_COLOR, 0)),
        new_tok.encode(Event(EventType.ARC_X, 0)),
        new_tok.encode(Event(EventType.ARC_Y, 20)),
    ]], dtype=torch.long)
    out_arc_easing = state_proc(in_arc_easing, scores_base)
    assert abs(out_arc_easing[0, new_tok.encode(Event(EventType.ARC_EASING, 0))].item() - 0.0) < 1e-5
    assert abs(out_arc_easing[0, new_tok.encode(Event(EventType.ARC_EASING, 1))].item() - 0.30) < 1e-5

    # Open blue (0) -> ARC_START followed by color logits must mask color 0
    in_after_start = torch.tensor([[
        map_sos,
        new_tok.encode(Event(EventType.TIME_SHIFT, 0)),
        new_tok.encode(Event(EventType.ARC_START)),
        new_tok.encode(Event(EventType.ARC_COLOR, 0)),
        new_tok.encode(Event(EventType.TIME_SHIFT, 10)),
        new_tok.encode(Event(EventType.ARC_START)),
    ]], dtype=torch.long)
    out_after_start = state_proc(in_after_start, scores_base)
    assert out_after_start[0, new_tok.encode(Event(EventType.ARC_COLOR, 0))] == -torch.inf
    assert torch.isfinite(out_after_start[0, new_tok.encode(Event(EventType.ARC_COLOR, 1))])

    # Open blue (0) -> ARC_END followed by color logits must keep ONLY color 0
    in_after_end = torch.tensor([[
        map_sos,
        new_tok.encode(Event(EventType.TIME_SHIFT, 0)),
        new_tok.encode(Event(EventType.ARC_START)),
        new_tok.encode(Event(EventType.ARC_COLOR, 0)),
        new_tok.encode(Event(EventType.TIME_SHIFT, 10)),
        new_tok.encode(Event(EventType.ARC_END)),
    ]], dtype=torch.long)
    out_after_end = state_proc(in_after_end, scores_base)
    assert torch.isfinite(out_after_end[0, new_tok.encode(Event(EventType.ARC_COLOR, 0))])
    assert out_after_end[0, new_tok.encode(Event(EventType.ARC_COLOR, 1))] == -torch.inf

    # Both blue (0) and red (1) open -> ARC_START, HOLD_NOTE, CIRCLE, ARCTAP all masked (2-finger rule)
    in_both_open = torch.tensor([[
        map_sos,
        new_tok.encode(Event(EventType.TIME_SHIFT, 0)),
        new_tok.encode(Event(EventType.ARC_START)),
        new_tok.encode(Event(EventType.ARC_COLOR, 0)),
        new_tok.encode(Event(EventType.ARC_START)),
        new_tok.encode(Event(EventType.ARC_COLOR, 1)),
        new_tok.encode(Event(EventType.TIME_SHIFT, 10)),
    ]], dtype=torch.long)
    out_both_open = state_proc(in_both_open, scores_base)
    assert out_both_open[0, new_tok.event_start[EventType.ARC_START]] == -torch.inf
    assert out_both_open[0, new_tok.event_start[EventType.HOLD_NOTE]] == -torch.inf
    assert out_both_open[0, new_tok.event_start[EventType.CIRCLE]] == -torch.inf
    assert out_both_open[0, new_tok.event_start[EventType.ARCTAP]] == -torch.inf
    assert torch.isfinite(out_both_open[0, new_tok.event_start[EventType.ARC_END]])

    # 1 arc + 1 hold open -> all new notes masked (no dual_arc_bias leak); both ARC_END & HOLD_NOTE_END remain finite
    in_arc_hold = torch.tensor([[
        map_sos,
        new_tok.encode(Event(EventType.TIME_SHIFT, 0)),
        new_tok.encode(Event(EventType.ARC_START)),
        new_tok.encode(Event(EventType.ARC_COLOR, 0)),
        new_tok.encode(Event(EventType.HOLD_NOTE)),
        new_tok.encode(Event(EventType.MANIA_COLUMN, 2)),
        new_tok.encode(Event(EventType.TIME_SHIFT, 20)),
    ]], dtype=torch.long)
    out_arc_hold = state_proc(in_arc_hold, scores_base)
    for blocked_et in (EventType.ARC_START, EventType.HOLD_NOTE, EventType.CIRCLE, EventType.ARCTAP):
        assert out_arc_hold[0, new_tok.event_start[blocked_et]] == -torch.inf, blocked_et
    assert torch.isfinite(out_arc_hold[0, new_tok.event_start[EventType.ARC_END]])
    assert torch.isfinite(out_arc_hold[0, new_tok.event_start[EventType.HOLD_NOTE_END]])

    # 1 hold open on lane 2 -> CIRCLE masks lane 2; HOLD_NOTE_END keeps ONLY lane 2
    in_hold_circle = torch.tensor([[
        map_sos,
        new_tok.encode(Event(EventType.TIME_SHIFT, 0)),
        new_tok.encode(Event(EventType.HOLD_NOTE)),
        new_tok.encode(Event(EventType.MANIA_COLUMN, 2)),
        new_tok.encode(Event(EventType.TIME_SHIFT, 10)),
        new_tok.encode(Event(EventType.CIRCLE)),
    ]], dtype=torch.long)
    out_hold_circle = state_proc(in_hold_circle, scores_base)
    assert out_hold_circle[0, new_tok.encode(Event(EventType.MANIA_COLUMN, 2))] == -torch.inf
    assert torch.isfinite(out_hold_circle[0, new_tok.encode(Event(EventType.MANIA_COLUMN, 4))])

    in_hold_end = torch.tensor([[
        map_sos,
        new_tok.encode(Event(EventType.TIME_SHIFT, 0)),
        new_tok.encode(Event(EventType.HOLD_NOTE)),
        new_tok.encode(Event(EventType.MANIA_COLUMN, 2)),
        new_tok.encode(Event(EventType.TIME_SHIFT, 10)),
        new_tok.encode(Event(EventType.HOLD_NOTE_END)),
    ]], dtype=torch.long)
    out_hold_end = state_proc(in_hold_end, scores_base)
    assert torch.isfinite(out_hold_end[0, new_tok.encode(Event(EventType.MANIA_COLUMN, 2))])
    assert out_hold_end[0, new_tok.encode(Event(EventType.MANIA_COLUMN, 4))] == -torch.inf

    # Cross-window carried hold exceeding max_hold_ms boosts HOLD_NOTE_END and blocks new notes
    carry_proc = ArcaeaStateLogitsProcessor(
        new_tok,
        max_hold_ms=6000,
        enforce_two_finger=True,
        initial_open_holds={3: -5900},
    )
    in_overdue = torch.tensor([[map_sos, new_tok.encode(Event(EventType.TIME_SHIFT, 20))]], dtype=torch.long)
    out_overdue = carry_proc(in_overdue, scores_base)
    assert out_overdue[0, new_tok.event_start[EventType.HOLD_NOTE_END]].item() >= 5.0
    assert out_overdue[0, new_tok.event_start[EventType.CIRCLE]] == -torch.inf

    # Verify calibrated _default_combo_for_rating: Lv 11.0 ~ 1620, Lv 11.6 >= 1800
    c_lv11 = _default_combo_for_rating(11.0, 2, 137000)
    assert 1400 <= c_lv11 <= 1650, f"Unexpected Lv 11.0 target combo: {c_lv11}"
    assert _default_combo_for_rating(11.6, 2, 137000) >= 1800

    # Verify same-color arc continuation bias after single arc closes & fast same-lane jack masking
    in_same_col = torch.tensor([[
        map_sos,
        new_tok.encode(Event(EventType.TIME_SHIFT, 0)),
        new_tok.encode(Event(EventType.ARC_START)),
        new_tok.encode(Event(EventType.ARC_COLOR, 1)),
        new_tok.encode(Event(EventType.TIME_SHIFT, 20)),
        new_tok.encode(Event(EventType.ARC_END)),
        new_tok.encode(Event(EventType.ARC_COLOR, 1)),
        new_tok.encode(Event(EventType.TIME_SHIFT, 22)),
        new_tok.encode(Event(EventType.ARC_START)),
    ]], dtype=torch.long)
    out_same_col = state_proc(in_same_col, scores_base)
    assert out_same_col[0, new_tok.encode(Event(EventType.ARC_COLOR, 1))].item() > out_same_col[0, new_tok.encode(Event(EventType.ARC_COLOR, 0))].item()

    in_fast_jack = torch.tensor([[
        map_sos,
        new_tok.encode(Event(EventType.TIME_SHIFT, 10)),
        new_tok.encode(Event(EventType.CIRCLE)),
        new_tok.encode(Event(EventType.MANIA_COLUMN, 3)),
        new_tok.encode(Event(EventType.TIME_SHIFT, 16)),  # 60ms later <= 95ms
        new_tok.encode(Event(EventType.CIRCLE)),
    ]], dtype=torch.long)
    out_fast_jack = state_proc(in_fast_jack, scores_base)
    assert out_fast_jack[0, new_tok.encode(Event(EventType.MANIA_COLUMN, 3))] == -torch.inf
    assert torch.isfinite(out_fast_jack[0, new_tok.encode(Event(EventType.MANIA_COLUMN, 2))])

    # Verify fanmade ArcCreate AFF syntax: empty sfx (`,,`) and scaled-width `arctap(t,width)`
    fm_sample = parse_aff_text(
        "AudioOffset:0\n-\n"
        "timing(0,180.00,4.00);\n"
        "arc(1000,1500,0.00,0.50,sisi,1.00,1.00,0,,false);\n"
        "arc(2000,2001,0.50,0.50,s,1.00,1.00,0,none,true)[arctap(2000,4.00)];\n"
    )
    fm_arcs = [e for e in fm_sample.events if isinstance(e, ArcNote)]
    assert len(fm_arcs) == 2 and fm_arcs[0].sfx == "none" and fm_arcs[1].arctaps[0].time == 2000

    # Verify style presets & soft arc-fatigue bias after long arc streak + low-arc ground tap masking
    assert resolve_style_biases("stream")["tap_bias"] > resolve_style_biases("arc_heavy")["tap_bias"]
    assert resolve_style_biases("stream")["arc_bias"] < resolve_style_biases("arc_heavy")["arc_bias"]
    fatigue_proc = ArcaeaStateLogitsProcessor(
        new_tok,
        tap_bias=0.25,
        arc_bias=-0.15,
        max_arc_streak_ms=2000,
    )
    in_streak = torch.tensor([[
        map_sos,
        new_tok.encode(Event(EventType.TIME_SHIFT, 0)),
        new_tok.encode(Event(EventType.ARC_START)),
        new_tok.encode(Event(EventType.ARC_COLOR, 0)),
        new_tok.encode(Event(EventType.ARC_X, 0)),
        new_tok.encode(Event(EventType.ARC_Y, 0)),
        new_tok.encode(Event(EventType.ARC_EASING, 0)),
        new_tok.encode(Event(EventType.ARC_TYPE, 0)),
        new_tok.encode(Event(EventType.TIME_SHIFT, 250)),  # 2500ms >= 2000ms
        new_tok.encode(Event(EventType.ARC_END)),
        new_tok.encode(Event(EventType.ARC_COLOR, 0)),
        new_tok.encode(Event(EventType.ARC_X, 0)),
        new_tok.encode(Event(EventType.ARC_Y, 0)),
        new_tok.encode(Event(EventType.TIME_SHIFT, 255)),  # 50ms later, still within streak window
    ]], dtype=torch.long)
    out_streak = fatigue_proc(in_streak, scores_base)
    assert out_streak[0, new_tok.event_start[EventType.CIRCLE]].item() > 0.7
    assert out_streak[0, new_tok.event_start[EventType.ARC_START]].item() < -0.8

    in_low_arc_tap = torch.tensor([[
        map_sos,
        new_tok.encode(Event(EventType.TIME_SHIFT, 0)),
        new_tok.encode(Event(EventType.ARC_START)),
        new_tok.encode(Event(EventType.ARC_COLOR, 1)),
        new_tok.encode(Event(EventType.ARC_X, 0)),  # x=0.00 (over lane 1)
        new_tok.encode(Event(EventType.ARC_Y, 0)),  # y=0.00 (low)
        new_tok.encode(Event(EventType.ARC_EASING, 0)),
        new_tok.encode(Event(EventType.ARC_TYPE, 0)),
        new_tok.encode(Event(EventType.TIME_SHIFT, 10)),
        new_tok.encode(Event(EventType.CIRCLE)),
    ]], dtype=torch.long)
    out_low_tap = fatigue_proc(in_low_arc_tap, scores_base)
    assert out_low_tap[0, new_tok.encode(Event(EventType.MANIA_COLUMN, 1))] == -torch.inf
    assert torch.isfinite(out_low_tap[0, new_tok.encode(Event(EventType.MANIA_COLUMN, 4))])

    # Verify AffPostprocessor dedupes duplicate ArcTaps & converts/lifts ground-level ArcTaps
    pp = AffPostprocessor(types_first=False, time_then_type=True, coord_scale=20, snap_to_grid=False)
    pp_evs = [
        # Duplicate sky ArcTaps at t=1000, x=0.50, y=1.00
        Event(EventType.TIME_SHIFT, 1000), Event(EventType.ARCTAP), Event(EventType.ARC_X, 10), Event(EventType.ARC_Y, 20),
        Event(EventType.TIME_SHIFT, 1005), Event(EventType.ARCTAP), Event(EventType.ARC_X, 10), Event(EventType.ARC_Y, 20),
        # Ground-level ArcTap at t=2000, x=0.00, y=0.00 (free lane 1 -> converted to TapNote(2000, 1))
        Event(EventType.TIME_SHIFT, 2000), Event(EventType.ARCTAP), Event(EventType.ARC_X, 0), Event(EventType.ARC_Y, 0),
        # Ground-level ArcTap at t=3000, x=1.00, y=0.00 when lane 4 is already occupied -> lifted to y=1.00
        Event(EventType.TIME_SHIFT, 3000), Event(EventType.CIRCLE), Event(EventType.MANIA_COLUMN, 4),
        Event(EventType.TIME_SHIFT, 3000), Event(EventType.ARCTAP), Event(EventType.ARC_X, 20), Event(EventType.ARC_Y, 0),
    ]
    pp_chart, _ = pp.decode(pp_evs, timings=[TimingEvent(0, 150.0, 4.0)])
    pp_taps = [e for e in pp_chart.events if isinstance(e, TapNote)]
    pp_arcs = [e for e in pp_chart.events if isinstance(e, ArcNote)]
    assert (2000, 1) in [(tp.time, tp.lane) for tp in pp_taps], f"Expected ground ArcTap converted to TapNote, got {pp_taps}"
    assert len(pp_arcs) == 2  # t=1000 (deduped) and t=3000 (lifted to sky)
    assert all(a.y_start >= 0.99 for a in pp_arcs), f"Expected all remaining ArcTaps lifted to sky, got {pp_arcs}"

    # Verify clean_aff_chart eliminates zombie holds, trims break holds for incoming dual arcs, and enforces <=2 fingers
    from osuT5.osuT5.dataset.aff_parser import AffChart, AffHeader, ArcTap

    dirty_chart = AffChart(
        header=AffHeader(audio_offset=0),
        events=[
            TimingEvent(0, 150.0, 4.0),
            # Long break hold running into dual arcs at t=4000 -> hold trimmed to 4000, dual arcs preserved
            HoldNote(1000, 5000, 1),
            ArcNote(4000, 4800, 0.0, 0.5, "s", 1.0, 1.0, 0, "none", "false"),
            ArcNote(4000, 4800, 1.0, 0.5, "s", 1.0, 1.0, 1, "none", "false"),
            # Extra tap & arctap inside dual arcs -> dropped
            TapNote(4400, 3),
            ArcNote(4500, 4501, 0.5, 0.5, "s", 1.0, 1.0, 0, "none", "true", arctaps=[ArcTap(4500)]),
            # 60s zombie hold with same-lane taps inside -> hold degraded to TapNote(10000, 3), taps kept
            HoldNote(10000, 70000, 3),
            TapNote(11000, 3),
            TapNote(12000, 3),
            # 2 simultaneous holds + extra 3rd hold & tap -> extras dropped
            HoldNote(20000, 21000, 1),
            HoldNote(20000, 21000, 4),
            HoldNote(20200, 20800, 2),
            TapNote(20500, 3),
        ],
    )
    cleaned_2f = clean_aff_chart(dirty_chart, max_hold_ms=6000, enforce_two_finger=True)
    res_2f = validate_aff(cleaned_2f, max_hold_ms=6000, strict_two_finger=True)
    assert res_2f.is_playable, f"Cleaned chart failed strict 2-finger check: {res_2f.hard_violations}"
    c_holds = [e for e in cleaned_2f.events if isinstance(e, HoldNote)]
    c_solid = [e for e in cleaned_2f.events if isinstance(e, ArcNote) and e.is_solid]
    c_taps = [e for e in cleaned_2f.events if isinstance(e, TapNote)]
    assert (1000, 3800, 1) in [(h.start_time, h.end_time, h.lane) for h in c_holds], c_holds
    assert len(c_solid) == 2, c_solid
    assert 4400 not in [tp.time for tp in c_taps]
    assert 20500 not in [tp.time for tp in c_taps]
    assert {10000, 11000, 12000}.issubset({tp.time for tp in c_taps if tp.lane == 3})

    # Verify clean_aff_chart stitches micro-gaps, fixes single-arc & branch color switches, and breaks 4K stairs/jacks/streams
    polish_chart = AffChart(
        header=AffHeader(audio_offset=0),
        events=[
            TimingEvent(0, 227.0, 4.0),
            # Broken same-color arc chain (16ms gap, dist=0)
            ArcNote(1000, 1200, 0.0, 0.5, "si", 1.0, 1.0, 0, "none", "false"),
            ArcNote(1216, 1400, 0.5, 1.0, "so", 1.0, 1.0, 0, "none", "false"),
            # Orphan 33ms micro-dot + single-to-dual branch color switch (like ~460 combo)
            ArcNote(5000, 5033, 0.0, 0.0, "si", 1.0, 1.0, 0, "none", "false"),
            ArcNote(5050, 5200, 0.5, 0.0, "si", 1.0, 1.0, 1, "none", "false"),
            ArcNote(5200, 5800, 0.0, 0.5, "sisi", 1.0, 1.0, 0, "none", "false"),
            ArcNote(5200, 5900, 1.0, 0.5, "so", 1.0, 1.0, 1, "none", "false"),
            # Pure single-arc red->blue switch (dt=16ms, dist=0)
            ArcNote(8000, 8200, 0.5, 0.0, "s", 1.0, 1.0, 1, "none", "false"),
            ArcNote(8216, 8400, 0.0, 0.5, "s", 1.0, 1.0, 0, "none", "false"),
            # 16-tap pure ground 4K stream containing 1234 stair and triple jack at 66ms
            *[
                TapNote(10000 + i * 66, ln)
                for i, ln in enumerate([1, 2, 3, 4, 2, 2, 2, 3, 2, 3, 2, 3, 1, 4, 2, 3])
            ],
        ],
    )
    polished = clean_aff_chart(polish_chart, max_hold_ms=6000, enforce_two_finger=True)
    p_res = validate_aff(polished, max_hold_ms=6000, strict_two_finger=True)
    assert p_res.is_playable, p_res.hard_violations
    assert p_res.metrics.arc_micro_gap_count == 0, p_res.metrics
    assert p_res.metrics.single_arc_color_switch_count == 0, p_res.metrics
    assert p_res.metrics.fast_4k_stair_count == 0, p_res.metrics
    assert p_res.metrics.fast_4k_jack_count == 0, p_res.metrics
    assert p_res.metrics.arctap_count >= 2, "Expected 4K stair/stream taps lifted to sky ArcTaps"
    p_solid = [e for e in polished.events if isinstance(e, ArcNote) and e.is_solid]
    # Orphan 33ms dot at t=5000 removed
    assert not any(a.start_time == 5000 and a.end_time == 5033 for a in p_solid), p_solid
    # Stitched micro-gap 1000..1216 -> 1216..1400
    assert any(a.start_time == 1000 and a.end_time == 1216 for a in p_solid), p_solid

    # Verify cross-hand low sweep trap (~483 combo) removed & direct low-arc tap collision relocated away
    col_chart = AffChart(
        header=AffHeader(audio_offset=0),
        events=[
            TimingEvent(0, 200.0, 4.0),
            ArcNote(1000, 1300, 1.0, 0.0, "s", 0.0, 0.0, 0, "none", "false"),
            TapNote(1000, 1),  # trapped corner tap -> dropped
            ArcNote(2000, 2500, 0.0, 0.0, "s", 0.0, 0.0, 1, "none", "false"),
            TapNote(2200, 1),  # direct collision under red low arc -> relocated to lane 3/4
            ArcNote(3000, 3600, 1.0, 0.0, "s", 1.0, 1.0, 1, "none", "false"),
            TapNote(3200, 1),  # high sky arc -> kept on lane 1
        ],
    )
    col_cleaned = clean_aff_chart(col_chart, max_hold_ms=6000, enforce_two_finger=True)
    col_res = validate_aff(col_cleaned, max_hold_ms=6000, strict_two_finger=True)
    assert col_res.is_playable and col_res.metrics.arc_tap_collision_count == 0
    col_taps = [(e.time, e.lane) for e in col_cleaned.events if isinstance(e, TapNote)]
    assert not any(t == 1000 for t, _ in col_taps), col_taps
    assert any(t == 2200 and ln in (3, 4) for t, ln in col_taps), col_taps
    assert (3200, 1) in col_taps, col_taps

    # Verify arcaea_convert_ground_arctaps=True in AffParser + pattern_weight metadata columns
    import pandas as pd

    ds_root, meta_pq, audio_path, _ = _create_synthetic_byod_dataset(tmp_path)
    meta_df = pd.read_parquet(meta_pq)
    for col in ["dual_arc_s", "curved_diag_arc_ratio", "fast_sky_ground_alt", "ground_arctap_ratio", "pattern_weight"]:
        assert col in meta_df.columns, f"Missing column {col} in chart_metadata.parquet"
    hi_w = meta_df[meta_df["rating"] >= 10.5]["pattern_weight"].mean()
    lo_w = meta_df[meta_df["rating"] <= 5.0]["pattern_weight"].mean()
    assert hi_w > lo_w * 1.5, f"Expected high-rating pattern_weight ({hi_w}) >> low ({lo_w})"

    stage2_cfg = _make_arcaea_cfg()
    stage2_cfg.data.arcaea_convert_ground_arctaps = True
    stage2_parser = AffParser(stage2_cfg, new_tok)
    gnd_at_chart = AffChart(
        header=AffHeader(audio_offset=0),
        events=[
            TimingEvent(0, 150.0, 4.0),
            ArcNote(500, 501, 0.0, 0.0, "s", 0.0, 0.0, 0, "none", "true", arctaps=[ArcTap(500)]),
            ArcNote(600, 601, 0.5, 0.5, "s", 1.0, 1.0, 0, "none", "true", arctaps=[ArcTap(600)]),
        ],
    )
    gnd_evs, _ = stage2_parser.parse(gnd_at_chart, emit_traces=False)
    ev_types = [e.type for e in gnd_evs]
    assert EventType.CIRCLE in ev_types and EventType.ARCTAP in ev_types

    # Create base model -> resize -> wrap in LoRA -> save checkpoint_test/{lora,custom_checkpoint_0.pkl}
    model = _get_model(base_cfg, old_tok, dtype=torch.float32, attn_implementation="sdpa")
    model = resize_embeddings_for_arcaea(model, old_tok, new_tok, input_remap)
    lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["Wq", "Wkv", "Wqkv", "Wo"],
        modules_to_save=["decoder_embedder", "proj_out"],
        lora_dropout=0.0,
        bias="none",
    )
    peft_model = get_peft_model(model, lora_cfg)

    ckpt_dir = tmp_path / "checkpoint_test"
    peft_model.save_pretrained(ckpt_dir / "lora")
    torch.save(new_tok.state_dict(), ckpt_dir / "custom_checkpoint_0.pkl")

    monkeypatch.setattr(Tokenizer, "from_pretrained", classmethod(lambda cls, *a, **kw: old_tok))
    monkeypatch.setattr(
        Mapperatorinator,
        "from_pretrained",
        classmethod(lambda cls, *a, **kw: _get_model(base_cfg, old_tok, dtype=torch.float32, attn_implementation="sdpa")),
    )

    loaded_model, loaded_tok = load_arcaea_checkpoint(
        ckpt_dir,
        pretrained_path="offline/tiny-v32",
        device="cpu",
        precision="fp32",
    )
    assert loaded_model.config.vocab_size == new_tok.vocab_size_out
    assert loaded_model.config.vocab_size_in == new_tok.vocab_size_in
    assert loaded_model.config.use_cache is True
    assert loaded_model.transformer.config.use_cache is True

    generator = ArcaeaChartGenerator(loaded_model, loaded_tok, src_seq_len=512, tgt_seq_len=256)

    # Case A: explicit BPM + multi-candidate generation with 2 windows (tests lookback stitching)
    cfg_a = ArcaeaGenerationConfig(
        diff_class=2,
        rating=9.5,
        bpm=148.0,
        offset_ms=25,
        timing_mode="auto",
        temperature=0.8,
        top_p=0.95,
        lookback=0.2,
        max_new_tokens_per_window=48,
        max_windows=2,
        seed=123,
    )
    candidates_a, timings_a = generator.generate_candidates(audio_path, cfg_a, num_candidates=2, verbose=False)
    assert len(candidates_a) == 2
    assert len(timings_a) == 1 and isinstance(timings_a[0], TimingEvent) and timings_a[0].bpm == 148.0

    # Case B: model-generated TIMING context + 2 windows
    cfg_b = ArcaeaGenerationConfig(
        diff_class=2,
        rating=9.5,
        bpm=None,
        offset_ms=0,
        timing_mode="model",
        temperature=0.8,
        top_p=0.95,
        lookback=0.2,
        max_new_tokens_per_window=32,
        max_windows=2,
        seed=456,
    )
    candidates_b, timings_b = generator.generate_candidates(audio_path, cfg_b, num_candidates=1, verbose=False)
    assert len(candidates_b) == 1
    assert len(timings_b) >= 1 and timings_b[0].bpm > 0

    # Case C: batched parallel window sampling (window_samples=2) + audio energy guidance + auto-BPM (bpm=None) + auto_beat_phase
    cfg_c = ArcaeaGenerationConfig(
        diff_class=2,
        rating=10.8,
        bpm=None,
        offset_ms=0,
        timing_mode="auto",
        temperature=0.8,
        top_p=0.95,
        lookback=0.2,
        max_new_tokens_per_window=32,
        max_windows=2,
        window_samples=2,
        energy_guidance=True,
        auto_beat_phase=True,
        seed=789,
    )
    candidates_c, timings_c = generator.generate_candidates(audio_path, cfg_c, num_candidates=1, verbose=False)
    assert len(candidates_c) == 1 and len(candidates_c[0]) > 0
    assert abs(timings_c[0].bpm - 196.0) <= 0.5, f"Expected auto-BPM ~196.0 for synthetic 196 BPM audio, got {timings_c}"
    assert generator.last_active_end_ms is not None and generator.last_active_end_ms > 0

    # Rerank Case A and export clean ArcCreate folder
    best_idx, best_aff, best_res, logs = rerank_candidates(
        candidates_a,
        timings_a,
        audio_path=audio_path,
        target_diff_class=2,
        target_combo_range=(1000, 2000),
        audio_offset=25,
    )
    assert 0 <= best_idx < 2
    assert len(logs) == 2

    clean_out = tmp_path / "clean_export"
    export_clean_arccreate_chart(clean_out, best_aff, audio_path, diff_filename="2.aff")
    files_in_clean = sorted(p.name for p in clean_out.iterdir())
    assert files_in_clean == ["2.aff", "base.ogg"], f"Unexpected exported files: {files_in_clean}"
    parsed = parse_aff_file(clean_out / "2.aff")
    assert parsed.header.audio_offset == 25

    # Verify CLI help loads cleanly
    cli_res = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "workspace" / "scripts" / "sample_and_rerank.py"),
            "--help",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--checkpoint-dir" in cli_res.stdout
    assert "--bpm" in cli_res.stdout
    assert "--max-hold-ms" in cli_res.stdout
    assert "--allow-multifinger" in cli_res.stdout
    assert "--style" in cli_res.stdout
    assert "--tap-bias" in cli_res.stdout
    assert "--window-samples" in cli_res.stdout
    assert "--no-energy-guidance" in cli_res.stdout


def test_arctap_overlap_and_hand_order_postprocessor():
    """Verify ArcTap-arc overlap removal, 3-lane roll elimination, hand-order optimization, tight trill preservation, and outgoing arc flip."""
    from osuT5.osuT5.dataset.aff_parser import (
        AffChart,
        AffHeader,
        ArcNote,
        ArcTap,
        TapNote,
        TimingEvent,
        TimingGroup,
    )
    from osuT5.osuT5.inference.aff_postprocessor import clean_aff_chart
    from osuT5.osuT5.inference.aff_validator import validate_aff

    chart = AffChart(
        header=AffHeader(audio_offset=0),
        events=[
            TimingEvent(0, 214.0, 4.0),
            # 1. Legit adjacent chord at head (dist=0.25 -> preserved) + tail overlap (dist=0.00 -> removed, ~427 combo)
            ArcNote(1000, 1560, 1.0, 0.0, "si", 1.0, 1.0, 1, "none", "false"),
            ArcNote(1000, 1001, 0.75, 0.75, "s", 1.0, 1.0, 0, "none", "true", arctaps=[ArcTap(1000)]),
            TapNote(1560, 1),
            ArcNote(1560, 1561, 0.00, 0.00, "s", 1.0, 1.0, 0, "none", "true", arctaps=[ArcTap(1560)]),
            # 2. Fast 3-lane monotone rolls (1-2-3 and 4-3-2)
            TapNote(3000, 1), TapNote(3070, 2), TapNote(3140, 3),
            TapNote(4000, 4), TapNote(4070, 3), TapNote(4140, 2),
            # 3. Chord-boundary fast 3-lane roll ([1+AT] -> 2 -> 3 -> 2)
            TapNote(5000, 1),
            ArcNote(5000, 5001, 1.0, 1.0, "s", 1.0, 1.0, 0, "none", "true", arctaps=[ArcTap(5000)]),
            TapNote(5070, 2), TapNote(5140, 3), TapNote(5210, 2),
            # 4. Boundary jack guard: L=2 -> R=3 -> L=2 entering chord [2+AT(0.5)]
            TapNote(6000, 2), TapNote(6070, 3), TapNote(6140, 2),
            TapNote(6210, 2),
            ArcNote(6210, 6211, 0.5, 0.5, "s", 1.0, 1.0, 0, "none", "true", arctaps=[ArcTap(6210)]),
            # 5. Anchored RED(R) -> inverted AT(1.0)->AT(0.0) & TAP 4->3 pairs (~984 combo)
            ArcNote(8000, 8140, 1.0, 1.0, "s", 1.0, 1.0, 1, "none", "false"),
            ArcNote(8210, 8211, 1.0, 1.0, "s", 1.0, 1.0, 0, "none", "true", arctaps=[ArcTap(8210)]),
            ArcNote(8280, 8281, 0.0, 0.0, "s", 1.0, 1.0, 0, "none", "true", arctaps=[ArcTap(8280)]),
            TapNote(8350, 4), TapNote(8420, 3),
            # 6. Valid uncrossed tight trills (must remain 1-2-1-2 and 3-4-3-4)
            TapNote(10000, 1), TapNote(10070, 2), TapNote(10140, 1), TapNote(10210, 2),
            TapNote(11000, 3), TapNote(11070, 4), TapNote(11140, 3), TapNote(11210, 4),
            # 7. Outgoing single RED arc flipped to BLUE after BLUE(L) -> 4(R)-3(L)-4(R) (~737 combo)
            ArcNote(13000, 13140, 0.0, 1.0, "sisi", 1.0, 1.0, 0, "none", "false"),
            TapNote(13210, 4), TapNote(13280, 3), TapNote(13350, 4),
            ArcNote(13420, 13560, 1.0, 0.25, "sisi", 1.0, 1.0, 1, "none", "false"),
            # 8. TimingGroup-nested tail overlap (ensures recursion even when inside TG)
            TimingGroup(
                attributes="",
                events=[
                    TimingEvent(0, 214.0, 4.0),
                    ArcNote(15000, 15280, 0.0, 0.5, "s", 1.0, 1.0, 0, "none", "false"),
                    ArcNote(15280, 15281, 0.5, 0.5, "s", 1.0, 1.0, 0, "none", "true", arctaps=[ArcTap(15280)]),
                ],
            ),
        ],
    )
    cleaned = clean_aff_chart(chart, max_hold_ms=6000, enforce_two_finger=True)
    res = validate_aff(cleaned, max_hold_ms=6000, strict_two_finger=True)
    assert res.is_playable, res.hard_violations
    assert res.metrics.arctap_arc_overlap_count == 0, res.metrics
    assert res.metrics.fast_3lane_roll_count == 0, res.metrics
    assert res.metrics.fast_stream_hand_cross_count == 0, res.metrics
    assert res.metrics.fast_4k_jack_count == 0, res.metrics
    assert res.metrics.arc_tap_collision_count == 0, res.metrics

    root_ats = {
        at.time: round(ev.x_start, 2)
        for ev in cleaned.events
        if isinstance(ev, ArcNote) and not ev.is_solid
        for at in ev.arctaps
    }
    root_taps = {ev.time: ev.lane for ev in cleaned.events if isinstance(ev, TapNote)}
    root_solid = [ev for ev in cleaned.events if isinstance(ev, ArcNote) and ev.is_solid]

    # Case 1: legit chord at t=1000 kept, overlapping tail AT at t=1560 dropped, ground tap kept
    assert 1000 in root_ats and 1560 not in root_ats and root_taps[1560] == 1
    # Case 5: inverted AT(1.0)->AT(0.0) swapped to 0.0->1.0, TAP 4->3 swapped to 3->4
    assert root_ats[8210] == 0.0 and root_ats[8280] == 1.0
    assert (root_taps[8350], root_taps[8420]) == (3, 4)
    # Case 6: valid tight trills preserved identically
    assert [root_taps[10000 + i * 70] for i in range(4)] == [1, 2, 1, 2]
    assert [root_taps[11000 + i * 70] for i in range(4)] == [3, 4, 3, 4]
    # Case 7: outgoing single arc at t=13420 flipped RED(1) -> BLUE(0)
    out_arc = [a for a in root_solid if a.start_time == 13420]
    assert len(out_arc) == 1 and out_arc[0].color == 0, out_arc
    # Case 8: nested TimingGroup overlap AT removed
    tg = [ev for ev in cleaned.events if isinstance(ev, TimingGroup)][0]
    assert not any(isinstance(sub, ArcNote) and sub.arctaps for sub in tg.events)


def test_sightread_arc_color_and_energy_processor_o1():
    """Verify sightread single-arc recoloring, silence-tail trimming, O(1) processor equivalence, and energy logits shaping."""
    import numpy as np
    import torch
    from osuT5.osuT5.dataset.aff_parser import (
        AffChart,
        AffHeader,
        ArcNote,
        ArcTap,
        TapNote,
        TimingEvent,
    )
    from osuT5.osuT5.event import ContextType, Event, EventType
    from osuT5.osuT5.inference.aff_postprocessor import clean_aff_chart
    from osuT5.osuT5.inference.aff_validator import validate_aff
    from osuT5.osuT5.inference.arcaea_generator import ArcaeaStateLogitsProcessor
    from osuT5.osuT5.tokenizer import Tokenizer

    # 1. clean_aff_chart flips 751-combo sightread BLUE -> RED while preserving 737-combo empty RED -> BLUE, and trims silence tail
    chart = AffChart(
        header=AffHeader(audio_offset=0),
        events=[
            TimingEvent(0, 222.0, 4.0),
            # 751-combo pattern: BLUE starting at x=1.00 with left taps L1, L1, L2 -> flipped to RED
            ArcNote(2000, 4500, 1.00, 0.00, "si", 1.0, 1.0, 0, "none", "false"),
            TapNote(2200, 1),
            TapNote(2500, 1),
            TapNote(3000, 2),
            # 737-combo pattern: BLUE -> 4-3-4 -> RED(1.0->0.25) with NO notes during arc -> STILL flipped to BLUE
            ArcNote(6000, 6140, 0.00, 1.00, "s", 1.0, 1.0, 0, "none", "false"),
            TapNote(6210, 4),
            TapNote(6280, 3),
            TapNote(6350, 4),
            ArcNote(6420, 6600, 1.00, 0.25, "s", 1.0, 1.0, 1, "none", "false"),
            # Silence tail beyond audio_active_end_ms=8000 -> clipped/dropped
            ArcNote(7500, 9000, 0.00, 1.00, "s", 1.0, 1.0, 0, "none", "false"),
            TapNote(9500, 2),
        ],
    )
    cleaned = clean_aff_chart(chart, audio_active_end_ms=8000)
    res = validate_aff(cleaned, strict_two_finger=True)
    assert res.is_playable, res.hard_violations
    assert res.metrics.single_arc_sightread_mismatch_count == 0
    assert res.metrics.fast_stream_hand_cross_count == 0
    solid = [e for e in cleaned.events if isinstance(e, ArcNote) and e.is_solid]
    taps = [e for e in cleaned.events if isinstance(e, TapNote)]
    assert [a for a in solid if a.start_time == 2000][0].color == 1  # BLUE -> RED
    assert [a for a in solid if a.start_time == 6420][0].color == 0  # RED -> BLUE
    assert [a for a in solid if a.start_time == 7500][0].end_time == 8000
    assert all(tp.time <= 8000 for tp in taps)

    # 2. ArcaeaStateLogitsProcessor O(1) incremental cache vs full scan + energy/chorus/silence/sightread shaping
    cfg = _make_arcaea_cfg()
    tok = Tokenizer(cfg)
    map_sos = tok.context_sos[ContextType.MAP]
    map_eos = tok.context_eos[ContextType.MAP]
    seq = [
        map_sos,
        tok.encode(Event(EventType.TIME_SHIFT, 0)),
        tok.encode(Event(EventType.ARC_START)),
        tok.encode(Event(EventType.ARC_COLOR, 1)),
        tok.encode(Event(EventType.ARC_X, 20)),
        tok.encode(Event(EventType.ARC_Y, 20)),
        tok.encode(Event(EventType.ARC_EASING, 0)),
        tok.encode(Event(EventType.ARC_TYPE, 0)),
        tok.encode(Event(EventType.TIME_SHIFT, 200)),  # t=2000ms solo arc idle >= 900ms!
    ]
    high_energy = np.full(64, 0.90, dtype=np.float32)
    proc_inc = ArcaeaStateLogitsProcessor(
        tok,
        window_energy_profile=high_energy,
        energy_step_ms=250,
        target_attack_nps=5.2,
        beat_ms=270.0,
        active_end_rel_ms=3000,
    )
    proc_fresh = ArcaeaStateLogitsProcessor(
        tok,
        window_energy_profile=high_energy,
        energy_step_ms=250,
        target_attack_nps=5.2,
        beat_ms=270.0,
        active_end_rel_ms=3000,
    )
    scores_base = torch.zeros((1, tok.vocab_size_out), dtype=torch.float32)
    out_inc = None
    for step_end in range(1, len(seq) + 1):
        out_inc = proc_inc(torch.tensor([seq[:step_end]], dtype=torch.long), scores_base)
    out_fresh = proc_fresh(torch.tensor([seq], dtype=torch.long), scores_base)
    assert torch.allclose(out_inc, out_fresh), "O(1) incremental stepping diverged from full scan!"

    # At t=2000ms during idle high-energy solo arc + low local attack density: CIRCLE & ARCTAP boosted, single-color mask kept
    circle_id = tok.event_start[EventType.CIRCLE]
    arctap_id = tok.event_start[EventType.ARCTAP]
    assert out_inc[0, circle_id].item() > 0.5
    assert out_inc[0, arctap_id].item() > 0.4

    # Silence-tail gate at t=3200ms (>= active_end_rel_ms=3000) with closed arc boosts MAP_EOS
    seq_tail = [
        map_sos,
        tok.encode(Event(EventType.TIME_SHIFT, 320)),
    ]
    out_tail = proc_fresh(torch.tensor([seq_tail], dtype=torch.long), scores_base)
    assert out_tail[0, map_eos].item() >= 5.0
    assert out_tail[0, circle_id].item() < -2.0

    # Sightread arc-color hint: TAP lane=1 chorded with ARC_START boosts RED(1) > BLUE(0)
    seq_hint = [
        map_sos,
        tok.encode(Event(EventType.TIME_SHIFT, 50)),
        tok.encode(Event(EventType.CIRCLE)),
        tok.encode(Event(EventType.MANIA_COLUMN, 1)),
        tok.encode(Event(EventType.ARC_START)),
    ]
    out_hint = proc_fresh(torch.tensor([seq_hint], dtype=torch.long), scores_base)
    red_id = tok.encode(Event(EventType.ARC_COLOR, 1))
    blue_id = tok.encode(Event(EventType.ARC_COLOR, 0))
    assert out_hint[0, red_id].item() > out_hint[0, blue_id].item()


def test_arc_teleport_repair_continuity_and_ending_detector():
    """Verify 0-ms arc teleport repair, slam-bridge preservation, generator arc-turn coordinate anchoring, and RMS-gated ending detection."""
    import numpy as np
    import torch
    from osuT5.osuT5.dataset.aff_parser import AffChart, AffHeader, ArcNote, TimingEvent
    from osuT5.osuT5.event import ContextType, Event, EventType
    from osuT5.osuT5.inference.aff_postprocessor import clean_aff_chart
    from osuT5.osuT5.inference.aff_validator import validate_aff
    from osuT5.osuT5.inference.arcaea_generator import (
        ArcaeaStateLogitsProcessor,
        compute_audio_energy_profile,
    )
    from osuT5.osuT5.tokenizer import Tokenizer

    # 1. Postprocessor repairs unbridged 0-ms Y-jump while leaving slam-bridged arc intact
    chart = AffChart(
        header=AffHeader(audio_offset=0),
        events=[
            TimingEvent(0, 184.0, 4.0),
            ArcNote(1000, 1163, 0.50, 0.50, "siso", 0.50, 0.00, 1, "none", "false"),
            ArcNote(1163, 1326, 0.50, 1.00, "siso", 1.00, 0.50, 1, "none", "false"),
            ArcNote(2000, 2163, 0.00, 0.50, "s", 1.00, 1.00, 0, "none", "false"),
            ArcNote(2163, 2163, 0.50, 1.00, "s", 1.00, 0.00, 0, "none", "false"),
            ArcNote(2163, 2326, 1.00, 0.50, "s", 0.00, 0.50, 0, "none", "false"),
        ],
    )
    cleaned = clean_aff_chart(chart)
    res = validate_aff(cleaned, strict_two_finger=True)
    assert res.is_playable and res.metrics.arc_teleport_count == 0
    red_segs = [e for e in cleaned.events if isinstance(e, ArcNote) and e.is_solid and e.color == 1]
    assert len(red_segs) == 2
    assert abs(red_segs[1].x_start - red_segs[0].x_end) <= 1e-4
    assert abs(red_segs[1].y_start - red_segs[0].y_end) <= 1e-4
    blue_segs = [e for e in cleaned.events if isinstance(e, ArcNote) and e.is_solid and e.color == 0 and e.end_time > e.start_time]
    assert abs(blue_segs[1].x_start - 1.00) <= 1e-4 and abs(blue_segs[1].y_start - 0.00) <= 1e-4

    # 2. ArcaeaStateLogitsProcessor boosts exact prev ARC_END (x, y) tokens when ARC_START follows within 25ms
    cfg = _make_arcaea_cfg()
    tok = Tokenizer(cfg)
    map_sos = tok.context_sos[ContextType.MAP]
    proc = ArcaeaStateLogitsProcessor(tok)
    scores_base = torch.zeros((1, tok.vocab_size_out), dtype=torch.float32)
    end_x_tid = tok.encode(Event(EventType.ARC_X, 15))
    end_y_tid = tok.encode(Event(EventType.ARC_Y, 10))
    prefix_x = [
        map_sos,
        tok.encode(Event(EventType.TIME_SHIFT, 0)),
        tok.encode(Event(EventType.ARC_START)),
        tok.encode(Event(EventType.ARC_COLOR, 1)),
        tok.encode(Event(EventType.ARC_X, 20)),
        tok.encode(Event(EventType.ARC_Y, 20)),
        tok.encode(Event(EventType.ARC_EASING, 0)),
        tok.encode(Event(EventType.ARC_TYPE, 0)),
        tok.encode(Event(EventType.TIME_SHIFT, 20)),
        tok.encode(Event(EventType.ARC_END)),
        tok.encode(Event(EventType.ARC_COLOR, 1)),
        end_x_tid,
        end_y_tid,
        tok.encode(Event(EventType.ARC_START)),
        tok.encode(Event(EventType.ARC_COLOR, 1)),
    ]
    out_x = proc(torch.tensor([prefix_x], dtype=torch.long), scores_base)
    assert out_x[0, end_x_tid].item() >= 5.0
    out_y = proc(torch.tensor([prefix_x + [end_x_tid]], dtype=torch.long), scores_base)
    assert out_y[0, end_y_tid].item() >= 5.0

    # 3. RMS-gated linear flux ending detector ignores ring-out + -45 dB tail (stops at ~4.0-4.6s, not 9.0s)
    sr = 16000
    t_act = np.arange(4 * sr, dtype=np.float32) / sr
    # Percussive bursts on 440Hz carrier in [0..4s)
    bursts = (0.6 + 0.4 * ((np.floor(t_act * 4) % 2) * 2 - 1)) * (1.0 - np.mod(t_act * 4, 1.0) * 0.7)
    sig_active = 0.5 * bursts * np.sin(2.0 * np.pi * 440.0 * t_act)
    t_ring = np.arange(2 * sr, dtype=np.float32) / sr
    sig_ring = 0.12 * np.exp(-1.5 * t_ring) * np.sin(2.0 * np.pi * 440.0 * t_ring)
    sig_noise = 0.002 * np.sin(2.0 * np.pi * 220.0 * np.arange(3 * sr, dtype=np.float32) / sr)
    wave = np.concatenate([sig_active, sig_ring, sig_noise]).astype(np.float32)
    _, _, active_end_ms = compute_audio_energy_profile(wave, sr, step_ms=250)
    assert 3750.0 <= active_end_ms <= 4650.0, f"Unexpected active_end_ms={active_end_ms}"


def test_playtest_overlap_and_color_fixes():
    """Verify general fixes for playtest overlap & sightread issues (+ 2-tap-into-hold cross)."""
    from osuT5.osuT5.dataset.aff_parser import (
        AffChart,
        AffHeader,
        ArcNote,
        ArcTap,
        HoldNote,
        TapNote,
        TimingEvent,
    )
    from osuT5.osuT5.inference.aff_postprocessor import clean_aff_chart
    from osuT5.osuT5.inference.aff_validator import validate_aff

    chart = AffChart(
        header=AffHeader(audio_offset=0),
        events=[
            TimingEvent(0, 184.0, 4.0),
            # 0. 2-tap fast stream into Hold (27880ms pattern): L4->L3 -> HOLD L2
            TapNote(1000, 4),
            TapNote(1082, 3),
            HoldNote(1163, 1489, 2),
            # 1. 471-combo pattern: 24th triplet L3-L4-L3 followed immediately by HOLD L1
            TapNote(3000, 3),
            TapNote(3054, 4),
            TapNote(3108, 3),
            HoldNote(3163, 3489, 1),
            # 2. 556-combo pattern: RED arc ending at (0.50,0.00) with 2 ArcTaps at tail t=5500
            ArcNote(5174, 5500, 0.50, 0.50, "si", 0.0, 0.0, 1, "none", "false"),
            ArcNote(5500, 5501, 0.00, 0.00, "s", 1.0, 1.0, 0, "none", "true", arctaps=[ArcTap(5500)]),
            ArcNote(5500, 5501, 0.50, 0.50, "s", 1.0, 1.0, 0, "none", "true", arctaps=[ArcTap(5500)]),
            # 3. 699-combo pattern: solo right BLUE arc after 8th-note chord (not a fast stream)
            TapNote(7000, 2),
            TapNote(7000, 4),
            ArcNote(7163, 7489, 1.00, 0.50, "soso", 1.0, 0.0, 0, "none", "false"),
            # 4. 1172-combo pattern: low RED arc ending at (0.00,0.00) + ground TAP L2 at tail (+ recent L4 tap at dt=163)
            TapNote(9326, 4),
            ArcNote(9000, 9489, 1.00, 0.00, "sisi", 1.0, 0.0, 1, "none", "false"),
            TapNote(9489, 2),
            # 5. 1205-combo pattern: RED arc ending + BLUE arc starting + extra TAP L4 at t=11489
            ArcNote(11000, 11489, 1.00, 0.25, "sisi", 1.0, 0.0, 1, "none", "false"),
            ArcNote(11489, 11815, 1.00, 0.25, "sisi", 1.0, 0.0, 0, "none", "false"),
            TapNote(11489, 4),
            # 6. 1238-combo pattern: low BLUE arc ending at (0.75,0.00) + ground TAP L3 at tail (+ L1 at dt=163)
            TapNote(13326, 1),
            ArcNote(13000, 13489, 0.00, 0.75, "sisi", 1.0, 0.0, 0, "none", "false"),
            TapNote(13489, 3),
        ],
    )
    cleaned = clean_aff_chart(chart, max_hold_ms=6000, enforce_two_finger=True)
    res = validate_aff(cleaned, max_hold_ms=6000, strict_two_finger=True)
    assert res.is_playable, res.hard_violations
    assert res.metrics.extra_note_over_two_finger_count == 0, res.metrics
    assert res.metrics.arc_tap_collision_count == 0, res.metrics
    assert res.metrics.arctap_arc_overlap_count == 0, res.metrics
    assert res.metrics.single_arc_sightread_mismatch_count == 0, res.metrics
    assert res.metrics.fast_stream_hand_cross_count == 0, res.metrics
    assert res.metrics.fast_3lane_roll_count == 0, res.metrics

    taps = {e.time: e.lane for e in cleaned.events if isinstance(e, TapNote)}
    holds = {h.start_time: h.lane for h in cleaned.events if isinstance(h, HoldNote)}
    solid = [a for a in cleaned.events if isinstance(a, ArcNote) and a.is_solid]
    ats_5500 = [
        round(e.x_start, 2)
        for e in cleaned.events
        if isinstance(e, ArcNote) and not e.is_solid
        for at in e.arctaps
        if at.time == 5500
    ]

    # Case 0: L3 -> L4 -> HOLD L2
    assert (taps[1000], taps[1082], holds[1163]) == (3, 4, 2)
    # Case 1: L3 -> L2 -> L3 -> HOLD L1 (no 3-lane jump!)
    assert (taps[3000], taps[3054], taps[3108], holds[3163]) == (3, 2, 3, 1)
    # Case 2: Only 1 ArcTap kept at 5500, farthest from arc tail (0.00, not 0.50)
    assert ats_5500 == [0.00], ats_5500
    # Case 3: Solo right arc flipped BLUE -> RED
    arc_699 = [a for a in solid if a.start_time == 7163][0]
    assert arc_699.color == 1
    # Case 4: TAP 9489 relocated away from RED(0.00) -> L3 (or L4, no L4 jack since 9326 is L4 -> L3!)
    assert taps[9489] == 3
    # Case 5: Excess TAP 11489 L4 at arc-tail handoff dropped
    assert 11489 not in taps
    # Case 6: TAP 13489 relocated away from BLUE(0.75) -> L2
    assert taps[13489] == 2


def test_high_bpm_rating_and_ergonomics_fixes():
    """Verify high-BPM rating calibration & ergonomics fixes: inverted dual/handoff/pre-tap arc colors, 1-hand Hold+AT bursts, glitch removal, rating stream moderation, and generator O(1) guards."""
    import torch
    from osuT5.osuT5.dataset.aff_parser import (
        AffChart,
        AffHeader,
        ArcNote,
        ArcTap,
        HoldNote,
        TapNote,
        TimingEvent,
    )
    from osuT5.osuT5.event import ContextType, Event, EventType
    from osuT5.osuT5.inference.aff_postprocessor import clean_aff_chart
    from osuT5.osuT5.inference.aff_validator import validate_aff
    from osuT5.osuT5.inference.arcaea_generator import ArcaeaStateLogitsProcessor
    from osuT5.osuT5.tokenizer import Tokenizer

    # 1. Synthetic chart reproducing dual-arc handoff, hold+AT burst, and 222-BPM overcharted deathstream
    evs = [
        TimingEvent(0, 222.0, 4.0),
        # Spot 1 (~2 combo): Inverted fresh dual-arc start (BLUE on right 1.00 + RED on left 0.00)
        ArcNote(4189, 5405, 1.00, 1.00, "s", 0.0, 1.0, 0, "none", "false"),
        ArcNote(4189, 5405, 0.00, 0.00, "s", 0.0, 1.0, 1, "none", "false"),
        # Spot 2 (~193 combo): Two right-hand taps L3 -> RED(0.00->0.50) dual component
        TapNote(8000, 3),
        TapNote(8135, 3),
        ArcNote(8270, 8473, 0.00, 0.50, "s", 1.0, 1.0, 1, "none", "false"),
        ArcNote(8473, 8676, 0.00, 1.00, "s", 1.0, 1.0, 0, "none", "false"),
        ArcNote(8473, 8676, 0.50, 0.50, "s", 1.0, 1.0, 1, "none", "false"),
        # Spot 3 (~276-279 combo): HOLD L4 + 68ms rapid AT + full-width bouncing sky ATs
        HoldNote(11000, 11743, 4),
        ArcNote(11135, 11136, 1.00, 1.00, "s", 1.0, 1.0, 0, "none", "true", arctaps=[ArcTap(11135)]),
        ArcNote(11270, 11271, 1.00, 1.00, "s", 1.0, 1.0, 0, "none", "true", arctaps=[ArcTap(11270)]),
        ArcNote(11405, 11406, 0.00, 0.00, "s", 1.0, 1.0, 0, "none", "true", arctaps=[ArcTap(11405)]),
        ArcNote(11473, 11474, 1.00, 1.00, "s", 1.0, 1.0, 0, "none", "true", arctaps=[ArcTap(11473)]),
        ArcNote(11608, 11609, 0.00, 0.00, "s", 1.0, 1.0, 0, "none", "true", arctaps=[ArcTap(11608)]),
        ArcNote(11743, 11744, 1.00, 1.00, "s", 1.0, 1.0, 0, "none", "true", arctaps=[ArcTap(11743)]),
        # Spot 4 (~704 combo): TAP L4 chorded with left RED(0.00->0.50) + tail dual
        TapNote(14000, 4),
        ArcNote(14000, 14541, 0.00, 0.50, "s", 1.0, 0.5, 1, "none", "false"),
        ArcNote(14541, 14811, 0.50, 1.00, "s", 0.5, 0.0, 1, "none", "false"),
        ArcNote(14811, 15081, 1.00, 0.50, "s", 0.0, 0.0, 1, "none", "false"),
        ArcNote(14811, 15081, 1.00, 0.00, "s", 1.0, 1.0, 0, "none", "false"),
        # Spot 5 (~1119 combo): Left RED(0.00->1.00->0.00->0.75) handing off to right BLUE(1.00->0.75)
        ArcNote(17000, 17270, 0.00, 1.00, "s", 1.0, 0.0, 1, "none", "false"),
        ArcNote(17270, 17541, 1.00, 0.00, "s", 0.0, 1.0, 1, "none", "false"),
        ArcNote(17541, 17811, 0.00, 0.75, "s", 1.0, 0.0, 1, "none", "false"),
        ArcNote(17811, 18081, 1.00, 0.75, "s", 1.0, 0.0, 0, "none", "false"),
        # Guard: Uncrossed dual-arc start that crosses mid-spiral MUST NOT be flipped into an inverted start
        ArcNote(20000, 20270, 0.00, 1.00, "s", 1.0, 1.0, 0, "none", "false"),
        ArcNote(20000, 20270, 1.00, 0.00, "s", 1.0, 1.0, 1, "none", "false"),
        ArcNote(20270, 21081, 1.00, 1.00, "s", 1.0, 1.0, 0, "none", "false"),
        ArcNote(20270, 21081, 0.00, 0.00, "s", 1.0, 1.0, 1, "none", "false"),
        # Sub-playable 22ms glitch double-hit
        TapNote(22000, 2),
        TapNote(22022, 3),
        # Overcharted 222-BPM 68ms 16th-note deathstream (64 notes -> fast_attack_ratio >> 0.22)
        *[TapNote(24000 + i * 68, 2 if i % 2 == 0 else 3) for i in range(64)],
    ]
    chart = AffChart(header=AffHeader(audio_offset=0), events=evs)

    cleaned_107 = clean_aff_chart(chart, max_hold_ms=6000, enforce_two_finger=True, target_rating=10.7)
    res_107 = validate_aff(cleaned_107, max_hold_ms=6000, strict_two_finger=True, target_rating=10.7)
    assert res_107.is_playable, res_107.hard_violations
    assert res_107.metrics.inverted_dual_arc_count == 0, res_107.metrics
    assert res_107.metrics.one_hand_fast_jump_count == 0, res_107.metrics
    assert res_107.metrics.fast_attack_ratio <= 0.28, f"Expected rating-10.7 stream moderation, got fast_r={res_107.metrics.fast_attack_ratio}"

    solid = [a for a in cleaned_107.events if isinstance(a, ArcNote) and a.is_solid]
    taps_107 = [tp.time for tp in cleaned_107.events if isinstance(tp, TapNote)]
    # Spot 1 flipped: x0=0.00 is BLUE(0), x0=1.00 is RED(1)
    s1 = {(round(a.x_start, 2), a.color) for a in solid if a.start_time == 4189}
    assert s1 == {(0.0, 0), (1.0, 1)}, s1
    # Spot 2 flipped: 8270 is BLUE(0)
    assert [a.color for a in solid if a.start_time == 8270] == [0]
    # Spot 3: 68ms AT at 11473 dropped & remaining ATs during Hold L4 have no huge jump
    ats_s3 = sorted(
        (at.time, round(ev.x_start, 2))
        for ev in cleaned_107.events
        if isinstance(ev, ArcNote) and not ev.is_solid
        for at in ev.arctaps
        if 11100 <= at.time <= 11750
    )
    assert all(t != 11473 for t, _ in ats_s3), ats_s3
    assert all(abs(ats_s3[k][1] - ats_s3[k - 1][1]) <= 0.41 for k in range(1, len(ats_s3))), ats_s3
    # Spot 4 flipped: 14000 is BLUE(0)
    assert [a.color for a in solid if a.start_time == 14000] == [0]
    # Spot 5 flipped: 17000 is BLUE(0) & 17811 is RED(1)
    assert [a.color for a in solid if a.start_time == 17000] == [0]
    assert [a.color for a in solid if a.start_time == 17811] == [1]
    # Uncrossed dual start at 20000 NOT inverted
    s_guard = {(round(a.x_start, 2), a.color) for a in solid if a.start_time == 20000}
    assert s_guard == {(0.0, 0), (1.0, 1)}, s_guard
    # Sub-playable 22ms glitch at 22022 dropped
    assert 22000 in taps_107 and 22022 not in taps_107

    # High-rating target (11.5) leaves the 64-note stream largely intact compared to 10.7
    cleaned_115 = clean_aff_chart(chart, max_hold_ms=6000, enforce_two_finger=True, target_rating=11.5)
    res_115 = validate_aff(cleaned_115, max_hold_ms=6000, strict_two_finger=True, target_rating=11.5)
    assert res_115.metrics.fast_attack_ratio > res_107.metrics.fast_attack_ratio + 0.15

    # 2. ArcaeaStateLogitsProcessor O(1) equivalence + rating burst cap + 1-hand AT jump & rapid-jack penalties + dual X prior
    cfg = _make_arcaea_cfg()
    tok = Tokenizer(cfg)
    map_sos = tok.context_sos[ContextType.MAP]
    scores_base = torch.zeros((1, tok.vocab_size_out), dtype=torch.float32)

    # 2a. 6 consecutive 70ms attacks at rating=10.7 trigger fast-burst cap on <=90ms TIME_SHIFT
    seq_burst = [map_sos]
    for i in range(6):
        seq_burst.extend([
            tok.encode(Event(EventType.TIME_SHIFT, i * 7)),
            tok.encode(Event(EventType.CIRCLE)),
            tok.encode(Event(EventType.MANIA_COLUMN, 1 if i % 2 == 0 else 4)),
        ])
    proc_inc = ArcaeaStateLogitsProcessor(tok, target_attack_nps=5.15, target_rating=10.7, beat_ms=270.0)
    proc_ref = ArcaeaStateLogitsProcessor(tok, target_attack_nps=5.15, target_rating=10.7, beat_ms=270.0)
    out_inc = None
    for end_i in range(1, len(seq_burst) + 1):
        out_inc = proc_inc(torch.tensor([seq_burst[:end_i]], dtype=torch.long), scores_base)
    out_ref = proc_ref(torch.tensor([seq_burst], dtype=torch.long), scores_base)
    assert torch.allclose(out_inc, out_ref), "O(1) incremental state diverged on fast burst sequence!"
    ts_70 = tok.encode(Event(EventType.TIME_SHIFT, 35 + 7))  # dt=70ms from last t=350ms
    ts_140 = tok.encode(Event(EventType.TIME_SHIFT, 35 + 14))  # dt=140ms (8th note)
    assert out_inc[0, ts_70].item() < out_inc[0, ts_140].item() - 1.5

    # 2b. Locked Hold + ArcTap at x=1.00 penalizes rapid <=95ms TIME_SHIFT & far-jump ARC_X=0.00 within 185ms
    seq_1h = [
        map_sos,
        tok.encode(Event(EventType.TIME_SHIFT, 100)),
        tok.encode(Event(EventType.HOLD_NOTE)),
        tok.encode(Event(EventType.MANIA_COLUMN, 4)),
        tok.encode(Event(EventType.TIME_SHIFT, 114)),
        tok.encode(Event(EventType.ARCTAP)),
        tok.encode(Event(EventType.ARC_X, 20)),  # x=1.00
        tok.encode(Event(EventType.ARC_Y, 20)),
    ]
    out_1h_ts = proc_ref(torch.tensor([seq_1h], dtype=torch.long), scores_base)
    ts_fast_1h = tok.encode(Event(EventType.TIME_SHIFT, 121))  # dt=70ms while Hold active!
    ts_slow_1h = tok.encode(Event(EventType.TIME_SHIFT, 128))  # dt=140ms while Hold active
    assert out_1h_ts[0, ts_fast_1h].item() < out_1h_ts[0, ts_slow_1h].item() - 2.0

    seq_1h_atx = seq_1h + [tok.encode(Event(EventType.TIME_SHIFT, 128)), tok.encode(Event(EventType.ARCTAP))]
    out_1h_atx = proc_ref(torch.tensor([seq_1h_atx], dtype=torch.long), scores_base)
    ax_0 = tok.encode(Event(EventType.ARC_X, 0))    # x=0.00 (dist=1.00 > 0.50 -> penalized)
    ax_15 = tok.encode(Event(EventType.ARC_X, 15))  # x=0.75 (dist=0.25 -> clean)
    assert out_1h_atx[0, ax_0].item() < out_1h_atx[0, ax_15].item() - 2.0

    # 2c. Fresh BLUE ARC_START boosts left ARC_X over far-right ARC_X
    seq_arc_side = [
        map_sos,
        tok.encode(Event(EventType.TIME_SHIFT, 50)),
        tok.encode(Event(EventType.ARC_START)),
        tok.encode(Event(EventType.ARC_COLOR, 0)),
    ]
    out_side = proc_ref(torch.tensor([seq_arc_side], dtype=torch.long), scores_base)
    assert out_side[0, tok.encode(Event(EventType.ARC_X, 0))].item() > out_side[0, tok.encode(Event(EventType.ARC_X, 20))].item()


def test_mystery_arc_cleanup_beat_phase_and_pattern_reference_cloning(tmp_path):
    """Verify mystery-arc cleanup, red->blue overlap unification, auto beat-phase sync, pattern logits controls, and reference .aff style cloning."""
    import subprocess
    import numpy as np
    import torch
    from osuT5.osuT5.dataset.aff_parser import (
        AffChart,
        AffHeader,
        ArcNote,
        ArcTap,
        TapNote,
        TimingEvent,
    )
    from osuT5.osuT5.event import ContextType, Event, EventType
    from osuT5.osuT5.inference.aff_postprocessor import clean_aff_chart
    from osuT5.osuT5.inference.aff_validator import validate_aff
    from osuT5.osuT5.inference.arcaea_generator import (
        ArcaeaStateLogitsProcessor,
        estimate_beat_phase_ms,
        resolve_style_biases,
    )
    from osuT5.osuT5.inference.arcaea_style import (
        extract_aff_style_profile,
        resolve_pattern_controls,
    )
    from osuT5.osuT5.tokenizer import Tokenizer

    # 1. Postprocessor removes floating detached 0-ms slams & empty void traces, keeps connected slams, and unifies -15ms/0.18-offset RED->BLUE switches
    chart = AffChart(
        header=AffHeader(audio_offset=0),
        events=[
            TimingEvent(0, 195.0, 4.0),
            # 90-combo style RED->BLUE single-arc switch with slight -12ms negative jitter & 0.18 coord offset
            ArcNote(1000, 1320, 0.75, 0.50, "s", 1.0, 1.0, 1, "none", "false"),
            ArcNote(1308, 1615, 0.65, 1.00, "s", 1.0, 1.0, 0, "none", "false"),
            # Connected 0-ms slam (kept!)
            ArcNote(3000, 3308, 0.00, 0.50, "s", 1.0, 1.0, 0, "none", "false"),
            ArcNote(3308, 3308, 0.50, 1.00, "s", 1.0, 0.0, 0, "none", "false"),
            ArcNote(3308, 3615, 1.00, 0.50, "s", 0.0, 0.5, 0, "none", "false"),
            # Detached floating 0-ms slam (dropped!) + empty void trace (dropped!)
            ArcNote(5000, 5000, 0.25, 0.75, "s", 0.0, 1.0, 0, "none", "false"),
            ArcNote(6000, 6500, 0.00, 1.00, "s", 1.0, 1.0, 0, "none", "true", arctaps=[]),
            # Opposite-color RED 0-ms slam touching BLUE arc head (12923 bug -> dropped!)
            ArcNote(6800, 6800, 1.00, 0.00, "s", 1.0, 1.0, 1, "none", "false"),
            ArcNote(6800, 7108, 0.00, 1.00, "si", 1.0, 1.0, 0, "none", "false"),
            # Chained 0-ms BLUE slam spam loop between seamless arcs (111692 bug -> all spam slams dropped!)
            ArcNote(7200, 7500, 0.00, 0.75, "sisi", 1.0, 0.0, 0, "none", "false"),
            ArcNote(7500, 7500, 0.75, 0.50, "s", 0.0, 0.0, 0, "none", "false"),
            ArcNote(7500, 7500, 0.50, 0.25, "s", 0.0, 0.0, 0, "none", "false"),
            ArcNote(7507, 7507, 0.25, 0.75, "s", 0.0, 0.0, 0, "none", "false"),
            ArcNote(7500, 7800, 0.75, 0.50, "sisi", 0.0, 0.0, 0, "none", "false"),
            # 3-hit 16th stack (dt=77ms) + 4-hit spam jack
            TapNote(8000, 2), TapNote(8077, 2), TapNote(8154, 2),
            TapNote(9000, 3), TapNote(9077, 3), TapNote(9154, 3), TapNote(9231, 3),
        ],
    )
    cleaned_std = clean_aff_chart(chart, max_hold_ms=6000, enforce_two_finger=True)
    res_std = validate_aff(cleaned_std, strict_two_finger=True)
    assert res_std.is_playable, res_std.hard_violations
    assert res_std.metrics.detached_mystery_arc_count == 0, res_std.metrics
    assert res_std.metrics.single_arc_color_switch_count == 0, res_std.metrics
    solid_std = [a for a in cleaned_std.events if isinstance(a, ArcNote) and a.is_solid]
    # RED->BLUE pair at 1000..1615 unified to same color
    pair_90 = [a for a in solid_std if 990 <= a.start_time <= 1350]
    assert len(pair_90) == 2 and pair_90[0].color == pair_90[1].color, pair_90
    # Connected slam at 3308 kept; detached slam at 5000, opposite-color slam at 6800, spam burst at 7500..7507, & empty void trace removed
    assert any(a.start_time == 3308 and a.end_time == 3308 for a in solid_std)
    assert not any(a.start_time == 5000 for a in solid_std)
    assert not any(a.start_time == 6800 and a.end_time == 6800 for a in solid_std)
    assert not any(a.start_time in (7500, 7507) and a.end_time == a.start_time for a in solid_std)
    assert not any(isinstance(e, ArcNote) and not e.is_solid and not e.arctaps for e in cleaned_std.events)

    # With allow_fast_jacks=True (jack_16th pattern), 3-hit 16th stack at 8000..8154 is preserved while 4th spam hit at 9231 is broken
    cleaned_jack = clean_aff_chart(chart, max_hold_ms=6000, enforce_two_finger=True, allow_fast_jacks=True)
    taps_j = {tp.time: tp.lane for tp in cleaned_jack.events if isinstance(tp, TapNote)}
    assert (taps_j[8000], taps_j[8077], taps_j[8154]) == (2, 2, 2), taps_j
    assert not (taps_j[9000] == taps_j[9077] == taps_j[9154] == taps_j[9231] == 3), taps_j

    # 2. estimate_beat_phase_ms accurately detects a 154ms shifted 195-BPM beat grid and keeps 0ms-aligned audio at 0
    sr = 16000
    bpm = 195.0
    beat_s = 60.0 / bpm
    n_samps = int(10.0 * sr)

    def _make_click_track(offset_ms: float) -> np.ndarray:
        w = np.zeros(n_samps, dtype=np.float32)
        t = offset_ms / 1000.0
        while t < 9.5:
            i0 = int(round(t * sr))
            i1 = min(n_samps, i0 + int(0.03 * sr))
            if i1 > i0:
                tt = np.arange(i1 - i0, dtype=np.float32) / sr
                w[i0:i1] += np.exp(-tt * 90.0) * np.sin(2.0 * np.pi * 800.0 * tt)
            t += beat_s
        return w

    phase_shifted = estimate_beat_phase_ms(_make_click_track(154.0), sr, bpm)
    assert abs(phase_shifted - 154) <= 16, f"Expected ~154ms beat phase, got {phase_shifted}ms"
    phase_zero = estimate_beat_phase_ms(_make_click_track(0.0), sr, bpm)
    assert phase_zero == 0, f"Expected 0ms phase on zero-aligned audio, got {phase_zero}ms"

    # 2b. Regression test for AffParser.parse_timing with non-zero beat-phase TimingEvent:
    #     must emit beats across the ENTIRE song_length (NOT truncate at the 10ms phase TimingEvent!),
    #     and estimate_bpm_from_audio must accurately detect high-BPM audio without manual BPM input.
    from osuT5.osuT5.dataset.aff_parser import AffParser
    from osuT5.osuT5.inference.arcaea_generator import estimate_bpm_from_audio
    import librosa

    cfg_tp = _make_arcaea_cfg()
    tok_tp = Tokenizer(cfg_tp)
    parser_tp = AffParser(cfg_tp, tok_tp)
    phase_chart = AffChart(
        header=AffHeader(audio_offset=0),
        events=[TimingEvent(0, 191.0, 4.0), TimingEvent(10, 191.0, 4.0)],
    )
    t_evs, t_times = parser_tp.parse_timing(phase_chart, song_length=143403.0)
    assert len(t_times) >= 800, f"Expected full-song timing events, got only {len(t_times)} (max={t_times[-1] if t_times else 0}ms)"
    assert t_times[0] == 10, f"Expected stub t=0 skipped so timing starts cleanly at phase=10ms, got {t_times[0]}"
    assert t_times[-1] >= 142500, f"Timing truncated early at {t_times[-1]}ms!"

    syn_196_ogg = _write_click_track_ogg(tmp_path / "click_196.ogg", bpm=196.0, duration_s=12.0)
    y_ch, sr_ch = librosa.load(str(syn_196_ogg), sr=16000, mono=True)
    est_ch_bpm = estimate_bpm_from_audio(y_ch, sr_ch)
    assert abs(est_ch_bpm - 196.0) <= 0.5, f"Expected auto-BPM 196.0 for synthetic 196 BPM audio, got {est_ch_bpm}"
    est_click_bpm = estimate_bpm_from_audio(_make_click_track(10.0), sr, )
    assert abs(est_click_bpm - 195.0) <= 0.5, f"Expected auto-BPM 195.0 on synthetic click track, got {est_click_bpm}"

    # 3. ArcaeaStateLogitsProcessor pattern controls + ARC_TYPE != 0 masking + O(1) incremental equivalence
    cfg = _make_arcaea_cfg()
    tok = Tokenizer(cfg)
    map_sos = tok.context_sos[ContextType.MAP]
    scores_base = torch.zeros((1, tok.vocab_size_out), dtype=torch.float32)

    ctrl = resolve_pattern_controls(
        resolve_style_biases("balanced"),
        pattern_tags="反手蛇, 16分疊鍵, 天地交互, 雙押, 直角蛇, 出界蛇",
        pattern_strength=1.0,
    )
    assert ctrl.allow_fast_jacks and ctrl.preserve_cross_hand and ctrl.forbid_fast_jack_ms == 0

    proc_pat = ArcaeaStateLogitsProcessor(
        tok,
        forbid_fast_jack_ms=ctrl.forbid_fast_jack_ms,
        forbid_void_arc_type=True,
        cross_hand_bias=ctrl.cross_hand_bias,
        jack_16th_bias=ctrl.jack_16th_bias,
        sky_ground_alt_bias=ctrl.sky_ground_alt_bias,
        chord_bias=ctrl.chord_bias,
        slam_bias=ctrl.slam_bias,
        oob_arc_bias=ctrl.oob_arc_bias,
    )
    proc_pat_ref = ArcaeaStateLogitsProcessor(
        tok,
        forbid_fast_jack_ms=ctrl.forbid_fast_jack_ms,
        forbid_void_arc_type=True,
        cross_hand_bias=ctrl.cross_hand_bias,
        jack_16th_bias=ctrl.jack_16th_bias,
        sky_ground_alt_bias=ctrl.sky_ground_alt_bias,
        chord_bias=ctrl.chord_bias,
        slam_bias=ctrl.slam_bias,
        oob_arc_bias=ctrl.oob_arc_bias,
    )

    # 3a. ARC_TYPE != 0 masked after ARC_EASING; cross_hand boosts BLUE right x=1.00 over x=0.00
    seq_arc_type = [
        map_sos,
        tok.encode(Event(EventType.TIME_SHIFT, 10)),
        tok.encode(Event(EventType.ARC_START)),
        tok.encode(Event(EventType.ARC_COLOR, 0)),
        tok.encode(Event(EventType.ARC_X, 20)),
        tok.encode(Event(EventType.ARC_Y, 20)),
        tok.encode(Event(EventType.ARC_EASING, 0)),
    ]
    out_at = None
    for end_i in range(1, len(seq_arc_type) + 1):
        out_at = proc_pat(torch.tensor([seq_arc_type[:end_i]], dtype=torch.long), scores_base)
    out_at_ref = proc_pat_ref(torch.tensor([seq_arc_type], dtype=torch.long), scores_base)
    assert torch.allclose(out_at, out_at_ref), "O(1) incremental state diverged with pattern controls!"
    assert torch.isfinite(out_at[0, tok.encode(Event(EventType.ARC_TYPE, 0))])
    assert out_at[0, tok.encode(Event(EventType.ARC_TYPE, 1))] == -torch.inf

    out_ch_x = proc_pat_ref(torch.tensor([seq_arc_type[:4]], dtype=torch.long), scores_base)
    assert out_ch_x[0, tok.encode(Event(EventType.ARC_X, 20))].item() > out_ch_x[0, tok.encode(Event(EventType.ARC_X, 0))].item()

    # 3b. jack_16th boosts 2nd & 3rd same-lane hit, then blocks 4th consecutive same-lane hit!
    seq_j2 = [
        map_sos,
        tok.encode(Event(EventType.TIME_SHIFT, 10)), tok.encode(Event(EventType.CIRCLE)), tok.encode(Event(EventType.MANIA_COLUMN, 2)),
        tok.encode(Event(EventType.TIME_SHIFT, 18)), tok.encode(Event(EventType.CIRCLE)),
    ]
    out_j2 = proc_pat_ref(torch.tensor([seq_j2], dtype=torch.long), scores_base)
    assert out_j2[0, tok.encode(Event(EventType.MANIA_COLUMN, 2))].item() > out_j2[0, tok.encode(Event(EventType.MANIA_COLUMN, 4))].item()

    seq_j4 = seq_j2 + [
        tok.encode(Event(EventType.MANIA_COLUMN, 2)),
        tok.encode(Event(EventType.TIME_SHIFT, 26)), tok.encode(Event(EventType.CIRCLE)), tok.encode(Event(EventType.MANIA_COLUMN, 2)),
        tok.encode(Event(EventType.TIME_SHIFT, 34)), tok.encode(Event(EventType.CIRCLE)),
    ]
    out_j4 = proc_pat_ref(torch.tensor([seq_j4], dtype=torch.long), scores_base)
    assert out_j4[0, tok.encode(Event(EventType.MANIA_COLUMN, 2))] == -torch.inf

    # 3c. Anti-slam-loop guard: after 1 valid 0-ms slam at t=500ms, a 2nd 0-ms ARC_END at 500ms or 510ms is masked -inf (and matches O(1) inc)
    seq_slam_loop = [
        map_sos,
        tok.encode(Event(EventType.TIME_SHIFT, 10)),
        tok.encode(Event(EventType.ARC_START)), tok.encode(Event(EventType.ARC_COLOR, 0)),
        tok.encode(Event(EventType.ARC_X, 0)), tok.encode(Event(EventType.ARC_Y, 20)),
        tok.encode(Event(EventType.ARC_EASING, 0)), tok.encode(Event(EventType.ARC_TYPE, 0)),
        tok.encode(Event(EventType.TIME_SHIFT, 50)),
        tok.encode(Event(EventType.ARC_END)), tok.encode(Event(EventType.ARC_COLOR, 0)),
        tok.encode(Event(EventType.ARC_X, 15)), tok.encode(Event(EventType.ARC_Y, 0)),
        # 1st 0-ms slam at t=500ms (step 50)
        tok.encode(Event(EventType.TIME_SHIFT, 50)),
        tok.encode(Event(EventType.ARC_START)), tok.encode(Event(EventType.ARC_COLOR, 0)),
        tok.encode(Event(EventType.ARC_X, 15)), tok.encode(Event(EventType.ARC_Y, 0)),
        tok.encode(Event(EventType.ARC_EASING, 0)), tok.encode(Event(EventType.ARC_TYPE, 0)),
        tok.encode(Event(EventType.TIME_SHIFT, 50)),
        tok.encode(Event(EventType.ARC_END)), tok.encode(Event(EventType.ARC_COLOR, 0)),
        tok.encode(Event(EventType.ARC_X, 10)), tok.encode(Event(EventType.ARC_Y, 0)),
        # Start another BLUE arc at t=510ms (step 51, within 40ms cooldown) -> ARC_END at step 51 must be masked -inf!
        tok.encode(Event(EventType.TIME_SHIFT, 51)),
        tok.encode(Event(EventType.ARC_START)), tok.encode(Event(EventType.ARC_COLOR, 0)),
        tok.encode(Event(EventType.ARC_X, 10)), tok.encode(Event(EventType.ARC_Y, 0)),
        tok.encode(Event(EventType.ARC_EASING, 0)), tok.encode(Event(EventType.ARC_TYPE, 0)),
        tok.encode(Event(EventType.TIME_SHIFT, 51)),
    ]
    proc_sl_inc = ArcaeaStateLogitsProcessor(tok)
    proc_sl_ref = ArcaeaStateLogitsProcessor(tok)
    out_sl = None
    for end_i in range(1, len(seq_slam_loop) + 1):
        out_sl = proc_sl_inc(torch.tensor([seq_slam_loop[:end_i]], dtype=torch.long), scores_base)
    out_sl_ref = proc_sl_ref(torch.tensor([seq_slam_loop], dtype=torch.long), scores_base)
    assert torch.allclose(out_sl, out_sl_ref), "O(1) incremental state diverged on anti-slam-loop guard!"
    assert out_sl[0, tok.encode(Event(EventType.ARC_END))] == -torch.inf, "Expected 2nd 0-ms slam ARC_END masked -inf!"

    # 3d. _score_window_draft penalizes stacked 0-ms slam spam & prefers on-beat chords over 8th-note-late chords
    from osuT5.osuT5.inference.arcaea_generator import ArcaeaChartGenerator

    fine_on = np.zeros(200, dtype=np.float32)  # 4000ms at 20ms bins
    for t_peak in (1000, 1154, 1308, 1615, 1923, 2231):
        fine_on[int(round(t_peak / 20.0))] = 1.4
    evs_on = [
        Event(EventType.TIME_SHIFT, 1000), Event(EventType.CIRCLE), Event(EventType.MANIA_COLUMN, 1), Event(EventType.ARCTAP),
        Event(EventType.TIME_SHIFT, 1154), Event(EventType.CIRCLE), Event(EventType.MANIA_COLUMN, 4), Event(EventType.ARCTAP),
        Event(EventType.TIME_SHIFT, 1308), Event(EventType.CIRCLE), Event(EventType.MANIA_COLUMN, 2), Event(EventType.ARCTAP),
    ]
    evs_late = [
        Event(EventType.TIME_SHIFT, 1154), Event(EventType.CIRCLE), Event(EventType.MANIA_COLUMN, 1), Event(EventType.ARCTAP),
        Event(EventType.TIME_SHIFT, 1308), Event(EventType.CIRCLE), Event(EventType.MANIA_COLUMN, 4), Event(EventType.ARCTAP),
        Event(EventType.TIME_SHIFT, 1462), Event(EventType.CIRCLE), Event(EventType.MANIA_COLUMN, 2), Event(EventType.ARCTAP),
    ]
    evs_spam = evs_on + [
        Event(EventType.TIME_SHIFT, 2000), Event(EventType.ARC_START), Event(EventType.ARC_COLOR, 0), Event(EventType.ARC_X, 0), Event(EventType.ARC_Y, 0), Event(EventType.ARC_TYPE, 0),
        Event(EventType.TIME_SHIFT, 2000), Event(EventType.ARC_END), Event(EventType.ARC_COLOR, 0), Event(EventType.ARC_X, 10), Event(EventType.ARC_Y, 0),
        Event(EventType.TIME_SHIFT, 2000), Event(EventType.ARC_START), Event(EventType.ARC_COLOR, 0), Event(EventType.ARC_X, 10), Event(EventType.ARC_Y, 0), Event(EventType.ARC_TYPE, 0),
        Event(EventType.TIME_SHIFT, 2000), Event(EventType.ARC_END), Event(EventType.ARC_COLOR, 0), Event(EventType.ARC_X, 5), Event(EventType.ARC_Y, 0),
    ]
    sc_kw = dict(
        frame_time_ms=0.0, lb_ms=0.0, win_end_ms=4000.0, win_energy=0.7,
        win_onset_slice=None, energy_step_ms=250, target_attack_nps=5.5,
        beat_ms=307.7, max_hold_ms=6000, initial_open_colors=set(), initial_open_holds={},
        win_fine_onset_slice=fine_on, fine_step_ms=20,
    )
    sc_on = ArcaeaChartGenerator._score_window_draft(evs_on, **sc_kw)
    sc_late = ArcaeaChartGenerator._score_window_draft(evs_late, **sc_kw)
    sc_spam = ArcaeaChartGenerator._score_window_draft(evs_spam, **sc_kw)
    assert sc_on > sc_late + 0.5, f"Expected on-beat chords ({sc_on:.3f}) > 8th-late chords ({sc_late:.3f})"
    assert sc_on > sc_spam + 2.5, f"Expected clean draft ({sc_on:.3f}) >> stacked slam spam ({sc_spam:.3f})"

    # 4. Reference .aff style extraction on rich synthetic chart + CLI flags check
    ref_p = tmp_path / "ref_style.aff"
    ref_p.write_text(_build_rich_synthetic_aff(bpm=196.0, duration_ms=11000), encoding="utf-8")
    prof = extract_aff_style_profile(ref_p)
    assert prof.attack_nps > 1.5 and prof.arc_time_coverage > 0.1
    ctrl_ref = resolve_pattern_controls(resolve_style_biases("balanced"), reference_profile=prof)
    assert ctrl_ref.reference_profile is prof

    cli_res = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "workspace" / "scripts" / "sample_and_rerank.py"),
            "--help",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    for flag in ("--patterns", "--pattern-strength", "--reference-aff", "--no-auto-beat-phase"):
        assert flag in cli_res.stdout, f"Missing CLI flag {flag}"

    # 5. Hold-to-sky-arc teleport cleanup, short hold->tap degradation, logits suppression + O(1) inc,
    #    Lv11 window scoring preference, .aff guard in CLI, and Colab Cell 7 dropdown verification
    import json
    from osuT5.osuT5.dataset.aff_parser import HoldNote

    ht_chart = AffChart(
        header=AffHeader(audio_offset=0),
        events=[
            TimingEvent(0, 164.0, 4.0),
            HoldNote(1634, 2000, 1),
            HoldNote(1634, 2000, 4),
            ArcNote(2000, 2366, 0.0, 0.5, "si", 1.0, 1.0, 0, "none", "false"),
            ArcNote(2000, 2366, 1.0, 0.5, "si", 1.0, 1.0, 1, "none", "false"),
            # Very short hold directly before same-hand sky arc -> degraded to TapNote instead of impossible release
            HoldNote(2900, 3050, 2),
            ArcNote(3050, 3450, 0.0, 0.5, "si", 1.0, 1.0, 0, "none", "false"),
        ],
    )
    ht_cleaned = clean_aff_chart(ht_chart, max_hold_ms=6000, enforce_two_finger=True, target_rating=9.8)
    ht_res = validate_aff(ht_cleaned, target_rating=9.8, strict_two_finger=True)
    assert ht_res.is_playable and ht_res.metrics.hold_to_sky_arc_teleport_count == 0, ht_res.metrics
    ht_holds = [(h.start_time, h.end_time, h.lane) for h in ht_cleaned.events if isinstance(h, HoldNote)]
    ht_taps = [(tp.time, tp.lane) for tp in ht_cleaned.events if isinstance(tp, TapNote)]
    assert (1634, 1817, 1) in ht_holds and (1634, 1817, 4) in ht_holds, ht_holds
    assert (2900, 2) in ht_taps, ht_taps

    # 5b. ArcaeaStateLogitsProcessor suppresses ARC_START & high ARC_Y immediately after HOLD_END (+ O(1) equivalence)
    seq_ht_logits = [
        map_sos,
        tok.encode(Event(EventType.TIME_SHIFT, 10)),
        tok.encode(Event(EventType.HOLD_NOTE)), tok.encode(Event(EventType.MANIA_COLUMN, 1)),
        tok.encode(Event(EventType.TIME_SHIFT, 50)),
        tok.encode(Event(EventType.HOLD_NOTE_END)), tok.encode(Event(EventType.MANIA_COLUMN, 1)),
        tok.encode(Event(EventType.TIME_SHIFT, 52)),
    ]
    proc_ht_inc = ArcaeaStateLogitsProcessor(tok)
    proc_ht_ref = ArcaeaStateLogitsProcessor(tok)
    out_ht = None
    for end_i in range(1, len(seq_ht_logits) + 1):
        out_ht = proc_ht_inc(torch.tensor([seq_ht_logits[:end_i]], dtype=torch.long), scores_base)
    out_ht_ref = proc_ht_ref(torch.tensor([seq_ht_logits], dtype=torch.long), scores_base)
    assert torch.allclose(out_ht, out_ht_ref), "O(1) incremental state diverged on hold_end tracker!"
    assert out_ht[0, tok.encode(Event(EventType.ARC_START))].item() < out_ht[0, tok.encode(Event(EventType.CIRCLE))].item() - 1.0

    seq_ht_y = seq_ht_logits + [
        tok.encode(Event(EventType.ARC_START)), tok.encode(Event(EventType.ARC_COLOR, 0)),
        tok.encode(Event(EventType.ARC_X, 0)),
    ]
    out_hy = proc_ht_ref(torch.tensor([seq_ht_y], dtype=torch.long), scores_base)
    assert out_hy[0, tok.encode(Event(EventType.ARC_Y, 0))].item() > out_hy[0, tok.encode(Event(EventType.ARC_Y, 20))].item() + 1.0

    # 5c. Lv 11.1 _score_window_draft prefers balanced 16th+8th phrasing (88ms @ 191 BPM) over slow quarter-only phrasing
    evs_lv11_s_full = []
    for i in range(12):
        evs_lv11_s_full.extend([Event(EventType.TIME_SHIFT, 1000 + i * 250), Event(EventType.CIRCLE), Event(EventType.MANIA_COLUMN, 1 + (i % 4))])
    evs_lv11_fast_full = []
    t_cur_f = 500
    dts_11 = [88, 88, 88, 157, 157, 157, 88, 88, 88, 157, 157, 157, 88, 88, 88, 157, 157, 157, 88, 88, 88, 157, 157, 157]
    for i in range(len(dts_11) + 1):
        evs_lv11_fast_full.extend([Event(EventType.TIME_SHIFT, t_cur_f), Event(EventType.CIRCLE), Event(EventType.MANIA_COLUMN, 1 if i % 2 == 0 else 4)])
        if i < len(dts_11):
            t_cur_f += dts_11[i]
    kw11 = dict(
        frame_time_ms=0.0, lb_ms=0.0, win_end_ms=4000.0, win_energy=0.80,
        win_onset_slice=None, energy_step_ms=250, target_attack_nps=6.95,
        beat_ms=314.1, max_hold_ms=6000, initial_open_colors=set(), initial_open_holds={},
        max_fast_ratio=0.47, target_rating=11.1,
    )
    sc_s11 = ArcaeaChartGenerator._score_window_draft(evs_lv11_s_full, **kw11)
    sc_f11 = ArcaeaChartGenerator._score_window_draft(evs_lv11_fast_full, **kw11)
    assert sc_f11 > sc_s11 + 1.0, f"Expected Lv 11.1 scorer to prefer 16th burst draft ({sc_f11:.3f}) > slow ({sc_s11:.3f})"

    # 5d. CLI rejects non-.aff file passed to --reference-aff, and public Colab notebooks expose PATTERN dropdowns
    bad_ref = tmp_path / "wrong.ogg"
    bad_ref.write_bytes(b"OggS")
    bad_cli = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "workspace" / "scripts" / "sample_and_rerank.py"),
            "--audio", str(syn_196_ogg),
            "--reference-aff", str(bad_ref),
            "--dry-run",
            "--seed-aff", str(ref_p),
            "--output-dir", str(tmp_path / "bad_out"),
        ],
        capture_output=True,
        text=True,
    )
    assert bad_cli.returncode != 0 and ".aff" in (bad_cli.stdout + bad_cli.stderr)

    for nb_name in ("arccreate_ai_chart_en.ipynb", "arccreate_ai_chart_zh.ipynb"):
        nb_path = PROJECT_ROOT / "colab" / nb_name
        raw_nb = nb_path.read_text(encoding="utf-8")
        for forbidden in ("/Users/", "/home/", "C:\\Users"):
            assert forbidden not in raw_nb, f"Forbidden string {forbidden!r} in {nb_name}"
        assert "preprocess_dataset.py" in raw_nb
        nb = json.loads(raw_nb)
        cell7_src = "".join(nb["cells"][-1]["source"])
        assert "PATTERN_1 =" in cell7_src and "# @param [" in cell7_src
        assert "PATTERN_2 =" in cell7_src and "# @param [" in cell7_src
        assert "PATTERN_3 =" in cell7_src and "# @param [" in cell7_src
        assert "_PATTERN_CHOICE_MAP" in cell7_src
        assert "subprocess.Popen(" in cell7_src




def test_audio_structure_qwen_planner_and_timeline_controls(tmp_path: Path, monkeypatch):
    """Verify automatic song structure analysis, bilingual rule/Qwen planners, token-precision timeline logits + O(1) inc, span-scoped postprocessing, and CLI/Colab integration."""
    import json
    import numpy as np
    import soundfile as sf
    import transformers
    from osuT5.osuT5.dataset.aff_parser import (
        AffChart,
        AffHeader,
        ArcNote,
        HoldNote,
        TapNote,
        TimingEvent,
    )
    from osuT5.osuT5.event import ContextType, Event, EventType
    from osuT5.osuT5.inference.aff_postprocessor import clean_aff_chart
    from osuT5.osuT5.inference.arcaea_generator import (
        ArcaeaChartGenerator,
        ArcaeaStateLogitsProcessor,
        resolve_style_biases,
    )
    from osuT5.osuT5.inference.audio_structure import analyze_song_structure
    from osuT5.osuT5.inference.chart_planner import (
        ChartPlan,
        compile_timeline_segments,
        evaluate_timeline_adherence,
        plan_chart_from_prompt,
        plan_chart_rule,
    )
    from osuT5.osuT5.tokenizer import Tokenizer

    # 1. Synthesize a 60s multi-section audio track (intro 0-12s, verse 12-28s, buildup 28-36s, chorus 36-52s, outro 52-60s)
    sr = 16000
    dur_s = 60.0
    n_samps = int(dur_s * sr)
    t_arr = np.arange(n_samps, dtype=np.float32) / sr
    wave = np.zeros(n_samps, dtype=np.float32)
    bpm = 150.0
    step = 60.0 / bpm
    click_len = int(0.03 * sr)
    ct = np.arange(click_len, dtype=np.float32) / sr
    kick = np.sin(2.0 * np.pi * 140.0 * ct) * np.exp(-ct * 60.0)
    hat = np.sin(2.0 * np.pi * 2400.0 * ct) * np.exp(-ct * 130.0)

    # Harmonic beds distinguishing sections
    wave += (0.06 * np.sin(2.0 * np.pi * 220.0 * t_arr)) * ((t_arr >= 0.0) & (t_arr < 12.0))
    wave += (0.18 * np.sin(2.0 * np.pi * 261.6 * t_arr)) * ((t_arr >= 12.0) & (t_arr < 28.0))
    buildup_env = np.clip((t_arr - 28.0) / 8.0, 0.0, 1.0)
    wave += (0.15 + 0.25 * buildup_env) * np.sin(2.0 * np.pi * 329.6 * t_arr) * ((t_arr >= 28.0) & (t_arr < 36.0))
    wave += (0.45 * np.sin(2.0 * np.pi * 440.0 * t_arr) + 0.25 * np.sin(2.0 * np.pi * 659.3 * t_arr)) * ((t_arr >= 36.0) & (t_arr < 52.0))
    wave += (0.07 * np.sin(2.0 * np.pi * 220.0 * t_arr)) * ((t_arr >= 52.0) & (t_arr < 59.5))

    t_b = 0.0
    while t_b < 59.0:
        pos = int(round(t_b * sr))
        end = min(n_samps, pos + click_len)
        if 36.0 <= t_b < 52.0:
            wave[pos:end] += 0.70 * kick[: end - pos]
            for sub in (0.25, 0.5, 0.75):
                sp = int(round((t_b + sub * step) * sr))
                se = min(n_samps, sp + click_len)
                if se > sp:
                    wave[sp:se] += 0.35 * hat[: se - sp]
        elif 28.0 <= t_b < 36.0:
            gain = 0.25 + 0.35 * ((t_b - 28.0) / 8.0)
            wave[pos:end] += gain * kick[: end - pos]
            sp = int(round((t_b + 0.5 * step) * sr))
            se = min(n_samps, sp + click_len)
            if se > sp:
                wave[sp:se] += 0.22 * hat[: se - sp]
        elif 12.0 <= t_b < 28.0:
            wave[pos:end] += 0.25 * kick[: end - pos]
        elif t_b < 12.0:
            wave[pos:end] += 0.08 * hat[: end - pos]
        t_b += step

    syn_song = tmp_path / "structured_60s.ogg"
    sf.write(str(syn_song), np.clip(wave, -0.95, 0.95), sr, format="OGG", subtype="VORBIS")

    sections, smeta = analyze_song_structure(syn_song, bpm=bpm, backend="dsp")
    assert len(sections) >= 3, f"Expected >=3 sections, got {sections}"
    assert smeta["structure_backend"] == "dsp"
    chorus_secs = [s for s in sections if s.label == "chorus"]
    assert chorus_secs, f"Expected at least one chorus section in {sections}"
    assert any(s.end_s > 38.0 and s.start_s < 50.0 for s in chorus_secs), chorus_secs

    # 2. Bilingual deterministic rule planner (explicit 30-35s override + chorus + target_combo + rating)
    zh_prompt = "整首約 1350 combo，難度 10.8，前奏輕鬆單蛇，30-35秒天地交互加16分疊鍵，副歌爆發反手雙蛇"
    plan_zh = plan_chart_rule(zh_prompt, sections, song_duration_s=60.0)
    assert plan_zh.target_combo == 1350, plan_zh
    assert plan_zh.rating == 10.8, plan_zh
    assert any(abs(s.start_s - 30.0) < 0.2 and abs(s.end_s - 35.0) < 0.2 and "sky_ground" in s.patterns and "jack_16th" in s.patterns and s.priority == 2 for s in plan_zh.segments), plan_zh.segments
    assert any(s.label == "chorus" and "cross_hand" in s.patterns and "dual_arc" in s.patterns and s.density_scale > 1.1 for s in plan_zh.segments), plan_zh.segments

    en_prompt = "Target 1200 combo, chill intro, 0:30-0:35 trill and chords, intense sky_ground on chorus"
    plan_en = plan_chart_rule(en_prompt, sections, song_duration_s=60.0)
    assert plan_en.target_combo == 1200
    assert any(abs(s.start_s - 30.0) < 0.2 and abs(s.end_s - 35.0) < 0.2 and "trill" in s.patterns and "chords" in s.patterns for s in plan_en.segments), plan_en.segments

    compiled = compile_timeline_segments(
        plan_zh,
        base_style="balanced",
        base_biases=resolve_style_biases("balanced"),
        song_duration_ms=60000.0,
    )
    assert len(compiled) >= 2
    for i in range(1, len(compiled)):
        assert compiled[i].start_ms >= compiled[i - 1].end_ms, compiled
    seg_32 = [s for s in compiled if s.start_ms <= 32000 < s.end_ms]
    assert len(seg_32) == 1 and "jack_16th" in seg_32[0].pattern_tags and seg_32[0].allow_fast_jacks

    # 3. Mocked Qwen backend (verifies <think> stripping, fenced JSON parsing, schema validation & VRAM release)
    fake_qwen_json = json.dumps({
        "target_combo": 1420,
        "rating": 11.0,
        "diff_class": 2,
        "global_style": "balanced",
        "global_patterns": [],
        "pattern_strength": 1.1,
        "reasoning": "Mock Qwen plan placing sky_ground + jack_16th at 30-35s.",
        "segments": [
            {"start_s": 30.0, "end_s": 35.0, "label": "burst_30_35", "style": "stream", "patterns": ["sky_ground", "jack_16th"], "pattern_strength": 1.3, "density_scale": 1.3, "priority": 2},
            {"start_s": 36.0, "end_s": 52.0, "label": "chorus", "style": "arc_heavy", "patterns": ["dual_arc", "cross_hand"], "pattern_strength": 1.2, "density_scale": 1.2, "priority": 1},
        ],
    })

    class _FakeTokenizer:
        eos_token_id = 2

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kw):
            return messages[-1]["content"]

        def __call__(self, text, return_tensors="pt"):
            return {"input_ids": torch.tensor([[1, 5, 6]], dtype=torch.long)}

        def decode(self, ids, skip_special_tokens=True):
            return f"<think>Analyzing chorus timestamps...</think>\n```json\n{fake_qwen_json}\n```"

    class _FakeQwenModel:
        device = torch.device("cpu")

        def to(self, dev):
            return self

        def eval(self):
            return self

        def generate(self, **kwargs):
            return torch.tensor([[1, 5, 6, 9, 10, 2]], dtype=torch.long)

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", classmethod(lambda cls, *a, **kw: _FakeTokenizer()))
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", classmethod(lambda cls, *a, **kw: _FakeQwenModel()))

    qwen_plan = plan_chart_from_prompt(
        zh_prompt,
        sections,
        song_duration_s=60.0,
        bpm=bpm,
        backend="qwen",
        model_name="Qwen/Qwen2.5-3B-Instruct",
        device="cpu",
        fallback_to_rule=False,
    )
    assert qwen_plan.backend_used == "qwen"
    assert qwen_plan.target_combo == 1420 and qwen_plan.rating == 11.0
    assert len(qwen_plan.segments) == 2

    # 4. Token-precision ArcaeaStateLogitsProcessor timeline test + O(1) incremental equivalence across 30s boundary
    cfg = _make_arcaea_cfg()
    tok = Tokenizer(cfg)
    map_sos = tok.context_sos[ContextType.MAP]
    scores_base = torch.zeros((1, tok.vocab_size_out), dtype=torch.float32)

    qwen_tl = compile_timeline_segments(
        qwen_plan,
        base_style="balanced",
        base_biases=resolve_style_biases("balanced"),
        song_duration_ms=60000.0,
    )
    seq_cross_boundary = [
        map_sos,
        tok.encode(Event(EventType.TIME_SHIFT, 100)),
        tok.encode(Event(EventType.CIRCLE)),
        tok.encode(Event(EventType.MANIA_COLUMN, 2)),
        tok.encode(Event(EventType.TIME_SHIFT, 106)),
        tok.encode(Event(EventType.CIRCLE)),
    ]
    col2_id = tok.encode(Event(EventType.MANIA_COLUMN, 2))
    proc_tl_inc = ArcaeaStateLogitsProcessor(tok, frame_time_ms=28000.0, timeline=qwen_tl, forbid_fast_jack_ms=95)
    proc_tl_ref = ArcaeaStateLogitsProcessor(tok, frame_time_ms=28000.0, timeline=qwen_tl, forbid_fast_jack_ms=95)
    out_before = None
    for end_i in range(1, len(seq_cross_boundary) + 1):
        out_before = proc_tl_inc(torch.tensor([seq_cross_boundary[:end_i]], dtype=torch.long), scores_base)
    out_before_ref = proc_tl_ref(torch.tensor([seq_cross_boundary], dtype=torch.long), scores_base)
    assert torch.allclose(out_before, out_before_ref), "O(1) incremental diverged before 30s boundary!"
    assert out_before[0, col2_id].item() == -torch.inf, "Expected lane-2 fast jack masked outside 30-35s segment!"

    seq_after = seq_cross_boundary + [
        tok.encode(Event(EventType.MANIA_COLUMN, 3)),
        tok.encode(Event(EventType.TIME_SHIFT, 300)),
        tok.encode(Event(EventType.CIRCLE)),
        tok.encode(Event(EventType.MANIA_COLUMN, 2)),
        tok.encode(Event(EventType.TIME_SHIFT, 306)),
        tok.encode(Event(EventType.CIRCLE)),
    ]
    out_after = None
    for end_i in range(len(seq_cross_boundary) + 1, len(seq_after) + 1):
        out_after = proc_tl_inc(torch.tensor([seq_after[:end_i]], dtype=torch.long), scores_base)
    out_after_ref = ArcaeaStateLogitsProcessor(tok, frame_time_ms=28000.0, timeline=qwen_tl, forbid_fast_jack_ms=95)(
        torch.tensor([seq_after], dtype=torch.long), scores_base
    )
    assert torch.allclose(out_after, out_after_ref), "O(1) incremental diverged after 30s boundary!"
    assert out_after[0, col2_id].item() > 0.3, f"Expected lane-2 jack boosted inside 30-35s segment, got {out_after[0, col2_id].item()}"

    # 5. _score_window_draft prefers draft matching 30-35s sky_ground + jack_16th inside a 26-42s window
    evs_match = []
    evs_plain = []
    for k in range(18):
        t_m = 30200 + k * 100
        evs_plain.extend([Event(EventType.TIME_SHIFT, t_m), Event(EventType.CIRCLE), Event(EventType.MANIA_COLUMN, 1 + (k % 4))])
        if k % 3 == 0:
            evs_match.extend([Event(EventType.TIME_SHIFT, t_m), Event(EventType.CIRCLE), Event(EventType.MANIA_COLUMN, 2)])
        elif k % 3 == 1:
            evs_match.extend([Event(EventType.TIME_SHIFT, t_m), Event(EventType.CIRCLE), Event(EventType.MANIA_COLUMN, 2)])
        else:
            evs_match.extend([Event(EventType.TIME_SHIFT, t_m), Event(EventType.ARCTAP), Event(EventType.ARC_X, 10), Event(EventType.ARC_Y, 20)])
    sc_kw = dict(
        frame_time_ms=26000.0, lb_ms=0.0, win_end_ms=42000.0, win_energy=0.75,
        win_onset_slice=None, energy_step_ms=250, target_attack_nps=5.5,
        beat_ms=400.0, max_hold_ms=6000, initial_open_colors=set(), initial_open_holds={},
        timeline=qwen_tl,
    )
    sc_m = ArcaeaChartGenerator._score_window_draft(evs_match, **sc_kw)
    sc_p = ArcaeaChartGenerator._score_window_draft(evs_plain, **sc_kw)
    assert sc_m > sc_p + 1.0, f"Expected timeline-matching draft ({sc_m:.3f}) > plain ({sc_p:.3f})"

    # 6. Span-scoped AffPostprocessor preserves 16th jack inside [30000, 35000] while fixing jack at 10000ms
    span_chart = AffChart(
        header=AffHeader(audio_offset=0),
        events=[
            TimingEvent(0, 150.0, 4.0),
            TapNote(10000, 2),
            TapNote(10080, 2),
            TapNote(32000, 2),
            TapNote(32080, 2),
        ],
    )
    cleaned_span = clean_aff_chart(
        span_chart,
        allow_fast_jacks=False,
        allow_fast_jack_spans=[(30000, 35000)],
        enforce_two_finger=True,
    )
    span_taps = {tp.time: tp.lane for tp in cleaned_span.events if isinstance(tp, TapNote)}
    assert span_taps[10000] != span_taps[10080], f"Expected 10s jack outside span to be broken: {span_taps}"
    assert span_taps[32000] == span_taps[32080], f"Expected 32s jack inside span to be preserved: {span_taps}"

    tl_adh, tl_rep = evaluate_timeline_adherence(cleaned_span, qwen_tl, base_target_atk_nps=5.0)
    assert len(tl_rep) == len(qwen_tl) and isinstance(tl_adh, float)

    # 7. CLI --plan-only + --plan-json --dry-run + Colab notebook prompt UI check
    plan_file = tmp_path / "saved_plan.json"
    sr_script = Path(__file__).resolve().parent / "sample_and_rerank.py"
    subprocess.run(
        [
            sys.executable, str(sr_script),
            "--audio", str(syn_song),
            "--bpm", "150",
            "--prompt", zh_prompt,
            "--planner-backend", "rule",
            "--save-plan-json", str(plan_file),
            "--plan-only",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert plan_file.is_file()
    loaded_p = ChartPlan.from_dict(json.loads(plan_file.read_text(encoding="utf-8")))
    assert loaded_p.target_combo == 1350 and len(loaded_p.segments) >= 2

    seed_aff = tmp_path / "seed_60s.aff"
    seed_aff.write_text(
        "AudioOffset:0\n-\ntiming(0,150.00,4.00);\n"
        + "\n".join(f"({1000 + i * 400},{1 + (i % 4)});" for i in range(120))
        + "\n",
        encoding="utf-8",
    )
    dry_log = tmp_path / "dry_plan_rerank.json"
    subprocess.run(
        [
            sys.executable, str(sr_script),
            "--audio", str(syn_song),
            "--bpm", "150",
            "--plan-json", str(plan_file),
            "--dry-run",
            "--seed-aff", str(seed_aff),
            "--num-candidates", "2",
            "--output-dir", str(tmp_path / "dry_plan_out"),
            "--log-path", str(dry_log),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    dry_meta = json.loads(dry_log.read_text(encoding="utf-8"))
    assert dry_meta["target_combo"] == 1350
    assert len(dry_meta["compiled_timeline"]) >= 2
    assert len(dry_meta["candidates"][0]["timeline_report"]) >= 2

    proj_root = Path(__file__).resolve().parents[2]
    for nb_name in ("arccreate_ai_chart_en.ipynb", "arccreate_ai_chart_zh.ipynb"):
        c7 = "".join(json.loads((proj_root / "colab" / nb_name).read_text(encoding="utf-8"))["cells"][-1]["source"])
        assert "CHART_PROMPT =" in c7
        assert "PLANNER_BACKEND =" in c7
        assert "PLANNER_MODEL =" in c7
        assert "PLAN_ONLY =" in c7
        assert '"--prompt"' in c7


def test_qwen_guardrails_closed_loop_combo_adaptive_speedup_and_inpainting(tmp_path: Path, monkeypatch):
    """Verify Qwen timestamp/pattern guardrails, DSP high-energy contrast, closed-loop combo, adaptive resampling, and section inpainting."""
    import json
    import numpy as np
    import soundfile as sf
    import transformers
    from osuT5.osuT5.dataset.aff_parser import (
        AffChart,
        AffHeader,
        AffParser,
        ArcNote,
        HoldNote,
        TapNote,
        TimingEvent,
        TimingGroup,
        estimate_arcaea_combo,
        parse_aff_file,
        serialize_aff,
    )
    from osuT5.osuT5.event import ContextType, Event, EventType
    from osuT5.osuT5.inference.aff_postprocessor import (
        clean_aff_chart,
        extract_prefix_subchart,
        splice_inpainted_chart,
    )
    from osuT5.osuT5.inference.aff_validator import validate_aff
    from osuT5.osuT5.inference.arcaea_generator import (
        ArcaeaChartGenerator,
        ArcaeaGenerationConfig,
        ArcaeaStateLogitsProcessor,
    )
    from osuT5.osuT5.inference.audio_structure import SongSection, analyze_song_structure
    from osuT5.osuT5.inference.chart_planner import (
        parse_time_to_seconds,
        plan_chart_from_prompt,
    )
    from osuT5.osuT5.tokenizer import Tokenizer

    # 1. Exact Qwen3B guardrail regression:
    #    "1分33秒至1分37秒" -> 93.0-97.0s (NOT 133.0-137.0s!), strip 5 hallucinated arc tags, enforce stream + trill!
    assert abs(parse_time_to_seconds("1分33秒") - 93.0) < 1e-6
    assert abs(parse_time_to_seconds("1:37.5") - 97.5) < 1e-6
    assert abs(parse_time_to_seconds("42.5s") - 42.5) < 1e-6

    buggy_qwen_json = json.dumps({
        "target_combo": 1800,
        "rating": 11.0,
        "diff_class": 2,
        "global_style": "balanced",
        "global_patterns": ["cross_hand", "chords", "dual_arc", "slam_arc", "oob_arc"],
        "pattern_strength": 1.0,
        "reasoning": "Hallucinated 133s-137s and 5 arc tags.",
        "segments": [
            {
                "start_s": 133.0,
                "end_s": 137.0,
                "label": "climax",
                "style": "balanced",
                "patterns": ["cross_hand", "chords", "dual_arc", "slam_arc", "oob_arc"],
                "pattern_strength": 1.0,
                "density_scale": 1.2,
                "priority": 2,
            }
        ],
    })

    class _BuggyQwenTok:
        eos_token_id = 2

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kw):
            return messages[-1]["content"]

        def __call__(self, text, return_tensors="pt"):
            return {"input_ids": torch.tensor([[1, 5, 6]], dtype=torch.long)}

        def decode(self, ids, skip_special_tokens=True):
            return buggy_qwen_json

    class _BuggyQwenModel:
        device = torch.device("cpu")

        def to(self, dev):
            return self

        def eval(self):
            return self

        def generate(self, **kwargs):
            return torch.tensor([[1, 5, 6, 9, 10, 2]], dtype=torch.long)

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", classmethod(lambda cls, *a, **kw: _BuggyQwenTok()))
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", classmethod(lambda cls, *a, **kw: _BuggyQwenModel()))

    mock_sections = [
        SongSection(0.0, 6.7, "intro", 0.0, 0.0),
        SongSection(6.7, 28.0, "verse", 0.71, 0.80),
        SongSection(28.0, 83.2, "chorus", 0.94, 1.00),
        SongSection(83.2, 90.0, "bridge", 0.58, 0.61),
        SongSection(90.0, 166.4, "chorus", 0.96, 1.00, is_climax=True),
        SongSection(166.4, 172.8, "outro", 0.35, 0.28),
    ]
    fixed_plan = plan_chart_from_prompt(
        "整首約 1800 combo，以連打為主，1分33秒至1分37秒有大量連打，",
        mock_sections,
        song_duration_s=175.9,
        bpm=257.0,
        backend="qwen",
        model_name="Qwen/Qwen2.5-3B-Instruct",
        device="cpu",
        fallback_to_rule=False,
    )
    assert fixed_plan.target_combo == 1800
    assert fixed_plan.global_style == "stream", f"Expected guardrail to restore stream, got {fixed_plan.global_style}"
    assert fixed_plan.global_patterns == ["trill"], f"Expected guardrail to strip 5 arc tags & keep trill, got {fixed_plan.global_patterns}"
    assert len(fixed_plan.segments) == 1
    seg0 = fixed_plan.segments[0]
    assert abs(seg0.start_s - 93.0) < 0.1 and abs(seg0.end_s - 97.0) < 0.1, f"Expected 93-97s, got {seg0}"
    assert seg0.patterns == ["trill"], f"Expected segment patterns=['trill'], got {seg0.patterns}"
    assert seg0.style == "stream" and seg0.density_scale >= 1.25 and seg0.priority == 2

    # 1b. DSP structure on sustained loud track with silent edges should not mark all interior sections as chorus
    sr = 16000
    dur_loud = 96.0
    n_s = int(dur_loud * sr)
    t_ax = np.arange(n_s, dtype=np.float32) / sr
    loud_wave = np.zeros(n_s, dtype=np.float32)
    loud_wave += 0.55 * np.sin(2.0 * np.pi * 440.0 * t_ax) * ((t_ax >= 6.0) & (t_ax < 36.0))
    loud_wave += 0.32 * np.sin(2.0 * np.pi * 330.0 * t_ax) * ((t_ax >= 36.0) & (t_ax < 54.0))
    loud_wave += 0.65 * np.sin(2.0 * np.pi * 523.25 * t_ax) * ((t_ax >= 54.0) & (t_ax < 88.0))
    loud_wave += 0.12 * np.sin(2.0 * np.pi * 220.0 * t_ax) * ((t_ax >= 88.0) & (t_ax < 95.5))
    for tb_i in range(24, 352):
        pos = int(round((tb_i * 0.25) * sr))
        end = min(n_s, pos + 400)
        amp = 0.22 if 36.0 <= tb_i * 0.25 < 54.0 else 0.50
        loud_wave[pos:end] += amp * np.exp(-np.arange(end - pos, dtype=np.float32) / 100.0)
    loud_ogg = tmp_path / "loud_speedcore.ogg"
    sf.write(str(loud_ogg), np.clip(loud_wave, -0.95, 0.95), sr, format="OGG", subtype="VORBIS")
    secs_loud, _ = analyze_song_structure(loud_ogg, bpm=240.0, backend="dsp")
    chorus_cnt = sum(1 for s in secs_loud if s.label == "chorus")
    assert 1 <= chorus_cnt <= 3, f"Expected capped chorus count 1..3 on sustained loud song, got {secs_loud}"
    assert any(s.label in ("verse", "bridge", "buildup") for s in secs_loud), secs_loud

    # 2. Closed-loop combo estimation (including BPM >= 255 rule), combo_pressure logits, and draft combo scoring
    cfg = _make_arcaea_cfg()
    tok = Tokenizer(cfg)
    parser = AffParser(cfg, tok)
    for test_bpm in (150.0, 257.0):
        c_chart = AffChart(
            header=AffHeader(audio_offset=0),
            events=[
                TimingEvent(0, test_bpm, 4.0),
                TapNote(1000, 1),
                TapNote(1200, 2),
                HoldNote(2000, 4000, 3),
                ArcNote(5000, 7000, 0.0, 1.0, "s", 1.0, 1.0, 0, "none", "false"),
            ],
        )
        c_evs, _ = parser.parse(c_chart, emit_traces=False)
        est_c, est_a = ArcaeaChartGenerator._estimate_events_combo(c_evs, c_chart.root_timings(), 0.0, 10000.0)
        true_c = estimate_arcaea_combo(c_chart)
        assert est_c == true_c and est_a == 2, f"BPM={test_bpm}: event est_combo={est_c} vs aff {true_c}"

    map_sos = tok.context_sos[ContextType.MAP]
    in_ts = torch.tensor([[map_sos, tok.encode(Event(EventType.TIME_SHIFT, 100))]], dtype=torch.long)
    scores_z = torch.zeros((1, tok.vocab_size_out), dtype=torch.float32)
    cid = tok.event_start[EventType.CIRCLE]
    aid = tok.event_start[EventType.ARCTAP]
    out_zero = ArcaeaStateLogitsProcessor(tok, combo_pressure=0.0)(in_ts, scores_z)
    out_pos = ArcaeaStateLogitsProcessor(tok, combo_pressure=0.6)(in_ts, scores_z)
    out_neg = ArcaeaStateLogitsProcessor(tok, combo_pressure=-0.6)(in_ts, scores_z)
    assert out_pos[0, cid].item() > out_zero[0, cid].item() + 0.2
    assert out_pos[0, aid].item() > out_zero[0, aid].item() + 0.1
    assert out_neg[0, cid].item() < out_zero[0, cid].item() - 0.15

    dense_evs = []
    for k in range(80):
        dense_evs.extend([Event(EventType.TIME_SHIFT, 1000 + k * 150), Event(EventType.CIRCLE), Event(EventType.MANIA_COLUMN, 1 + (k % 4))])
    sparse_evs = []
    for k in range(20):
        sparse_evs.extend([Event(EventType.TIME_SHIFT, 1000 + k * 600), Event(EventType.CIRCLE), Event(EventType.MANIA_COLUMN, 1 + (k % 4))])
    sc_dense, clean_dense = ArcaeaChartGenerator._score_window_draft_detailed(
        dense_evs, frame_time_ms=0.0, lb_ms=0.0, win_end_ms=14000.0, win_energy=0.80,
        win_onset_slice=None, energy_step_ms=250, target_attack_nps=6.0, beat_ms=300.0,
        max_hold_ms=6000, initial_open_colors=set(), initial_open_holds={},
        win_target_combo=80.0, timings=[TimingEvent(0, 200.0, 4.0)],
    )
    sc_sparse, clean_sparse = ArcaeaChartGenerator._score_window_draft_detailed(
        sparse_evs, frame_time_ms=0.0, lb_ms=0.0, win_end_ms=14000.0, win_energy=0.80,
        win_onset_slice=None, energy_step_ms=250, target_attack_nps=6.0, beat_ms=300.0,
        max_hold_ms=6000, initial_open_colors=set(), initial_open_holds={},
        win_target_combo=80.0, timings=[TimingEvent(0, 200.0, 4.0)],
    )
    assert sc_dense > sc_sparse + 2.0 and clean_dense and not clean_sparse

    # 3. Two-stage Adaptive Window Resampling verifies Stage-1 early exit & Stage-2 fallback
    tiny_vw = VarWhisperConfig(
        d_model=64, encoder_layers=1, decoder_layers=1,
        encoder_attention_heads=4, decoder_attention_heads=4,
        encoder_ffn_dim=128, decoder_ffn_dim=128, num_mel_bins=64, tie_word_embeddings=False,
    )
    monkeypatch.setattr(VarWhisperConfig, "from_pretrained", classmethod(lambda cls, *a, **kw: tiny_vw))
    tiny_model = _get_model(cfg, tok, dtype=torch.float32, attn_implementation="sdpa")
    gen = ArcaeaChartGenerator(tiny_model, tok, src_seq_len=512, tgt_seq_len=256)

    clean_rel_toks: list[int] = []
    for k in range(18):
        clean_rel_toks.extend([
            tok.encode(Event(EventType.TIME_SHIFT, 20 + k * 20)),
            tok.encode(Event(EventType.CIRCLE)),
            tok.encode(Event(EventType.MANIA_COLUMN, 1 + (k % 4))),
        ])
    dirty_rel_toks = [
        tok.encode(Event(EventType.TIME_SHIFT, 20)),
        tok.encode(Event(EventType.ARC_START)),
        tok.encode(Event(EventType.ARC_COLOR, 0)),
        tok.encode(Event(EventType.TIME_SHIFT, 40)),
        tok.encode(Event(EventType.ARC_START)),
        tok.encode(Event(EventType.ARC_COLOR, 0)),
    ]

    recorded_bsz_fast: list[int] = []

    def _fake_batch_clean(enc_h, prompt_ids, *, batch_size=1, **kw):
        recorded_bsz_fast.append(batch_size)
        return [list(clean_rel_toks) for _ in range(batch_size)]

    monkeypatch.setattr(gen, "_generate_window_context_batch", _fake_batch_clean)
    cfg_fast = ArcaeaGenerationConfig(
        rating=10.0, bpm=150.0, window_samples=4, adaptive_window_samples=True,
        adaptive_score_threshold=-2.0, max_windows=2, seed=7,
    )
    gen.generate_candidates(loud_ogg, cfg_fast, num_candidates=1, verbose=False)
    assert recorded_bsz_fast == [1, 1], f"Expected 1st-pass adaptive accept [1, 1], got {recorded_bsz_fast}"

    recorded_bsz_fb: list[int] = []

    def _fake_batch_fallback(enc_h, prompt_ids, *, batch_size=1, **kw):
        recorded_bsz_fb.append(batch_size)
        if batch_size == 1:
            return [list(dirty_rel_toks)]
        return [list(clean_rel_toks) for _ in range(batch_size)]

    monkeypatch.setattr(gen, "_generate_window_context_batch", _fake_batch_fallback)
    cfg_fb = ArcaeaGenerationConfig(
        rating=10.0, bpm=150.0, window_samples=4, adaptive_window_samples=True,
        adaptive_score_threshold=0.0, max_windows=1, energy_guidance=False, seed=8,
    )
    gen.generate_candidates(loud_ogg, cfg_fb, num_candidates=1, verbose=False)
    assert recorded_bsz_fb == [1, 3], f"Expected Stage-1 probe [1] then Stage-2 [3], got {recorded_bsz_fb}"

    # 4. Chart Section Inpainting: splicing boundaries, stream-span protection, targeted 1-window encode, CLI --dry-run, Colab UI
    base_chart = AffChart(
        header=AffHeader(audio_offset=15),
        events=[
            TimingEvent(0, 150.0, 4.0),
            TimingEvent(20000, 180.0, 4.0),
            TapNote(5000, 1),
            HoldNote(9000, 12000, 2),
            ArcNote(9200, 11200, 0.0, 1.0, "s", 0.0, 1.0, 0, "none", "false"),
            TapNote(12500, 4),
            ArcNote(14500, 16500, 1.0, 0.0, "s", 1.0, 0.0, 1, "none", "false"),
            TapNote(18000, 3),
            TimingGroup(attributes="noinput", events=[ArcNote(10000, 15000, 0.5, 0.5, "s", 0.5, 0.5, 0, "none", "true")]),
        ],
    )
    prefix_sub = extract_prefix_subchart(base_chart, 6500, 10000)
    assert any(isinstance(e, HoldNote) and e.start_time == 9000 and e.end_time == 10000 for e in prefix_sub.events)

    infill_chart = AffChart(
        header=AffHeader(audio_offset=0),
        events=[
            TimingEvent(0, 150.0, 4.0),
            TapNote(11000, 2),
            TapNote(11200, 3),
            TapNote(11400, 2),
            TapNote(14000, 1),
        ],
    )
    spliced_chart, _ = splice_inpainted_chart(base_chart, infill_chart, 10000, 15000)
    assert spliced_chart.header.audio_offset == 15
    assert len(spliced_chart.root_timings()) == 2
    assert any(isinstance(e, TimingGroup) and e.is_noinput for e in spliced_chart.events)
    sp_taps = sorted((e.time, e.lane) for e in spliced_chart.events if isinstance(e, TapNote))
    assert (5000, 1) in sp_taps and (18000, 3) in sp_taps
    assert not any(t == 12500 for t, _ in sp_taps), sp_taps
    assert (11000, 2) in sp_taps and (14000, 1) in sp_taps
    sp_holds = [(h.start_time, h.end_time, h.lane) for h in spliced_chart.events if isinstance(h, HoldNote)]
    assert (9000, 10000, 2) in sp_holds, sp_holds
    sp_arcs = [a for a in spliced_chart.events if isinstance(a, ArcNote) and a.is_solid]
    pre_a = [a for a in sp_arcs if a.start_time == 9200]
    assert len(pre_a) == 1 and pre_a[0].end_time == 10000 and abs(pre_a[0].x_end - 0.40) < 0.02 and abs(pre_a[0].y_end - 0.40) < 0.02
    suf_a = [a for a in sp_arcs if a.end_time == 16500]
    assert len(suf_a) == 1 and suf_a[0].start_time == 15000
    assert validate_aff(spliced_chart, strict_two_finger=True).is_playable

    fast_stream_chart = AffChart(
        header=AffHeader(audio_offset=0),
        events=[TimingEvent(0, 200.0, 4.0)] + [TapNote(10000 + i * 75, 1 + (i % 4)) for i in range(44)],
    )
    cleaned_prot = clean_aff_chart(
        fast_stream_chart,
        target_rating=10.2,
        arcaeaify_4k_streams=False,
        preserve_fast_stream_spans=[(10000, 15000)],
    )
    assert len([e for e in cleaned_prot.events if isinstance(e, TapNote)]) == 44

    _, t_frames, _, _ = gen.prepare_targeted_audio_windows(loud_ogg, span_start_ms=20000.0, span_end_ms=22000.0, context_ms=1000.0)
    assert t_frames.shape[0] == 1, f"Expected 1 targeted audio window for 2s inpaint, got {t_frames.shape[0]}"
    monkeypatch.setattr(gen, "_generate_window_context_batch", _fake_batch_clean)
    infill_cands, inp_timings = gen.generate_inpaint_candidates(
        loud_ogg,
        base_chart,
        inpaint_start_ms=10000,
        inpaint_end_ms=12000,
        gen_cfg=ArcaeaGenerationConfig(rating=10.5, style="stream", window_samples=2, seed=11),
        num_candidates=1,
        context_ms=1000,
        verbose=False,
    )
    assert len(infill_cands) == 1 and len(inp_timings) == 2
    infill_ts = [ev.value for ev in infill_cands[0] if ev.type == EventType.TIME_SHIFT]
    assert all(10000 <= t <= 12000 for t in infill_ts), infill_ts

    base_aff_path = tmp_path / "base_for_inpaint.aff"
    base_aff_path.write_text(serialize_aff(base_chart), encoding="utf-8")
    inpaint_log = tmp_path / "inpaint_dry.json"
    sr_script = Path(__file__).resolve().parent / "sample_and_rerank.py"
    subprocess.run(
        [
            sys.executable, str(sr_script),
            "--audio", str(loud_ogg),
            "--inpaint-aff", str(base_aff_path),
            "--inpaint-start", "0:10",
            "--inpaint-end", "0:15",
            "--dry-run",
            "--num-candidates", "2",
            "--output-dir", str(tmp_path / "inpaint_out"),
            "--log-path", str(inpaint_log),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    inp_meta = json.loads(inpaint_log.read_text(encoding="utf-8"))
    assert inp_meta["inpaint_span_s"] == [10.0, 15.0]
    assert (tmp_path / "inpaint_out" / "2.aff").is_file()
    out_parsed = parse_aff_file(tmp_path / "inpaint_out" / "2.aff")
    assert out_parsed.header.audio_offset == 15

    proj_root = Path(__file__).resolve().parents[2]
    for nb_name in ("arccreate_ai_chart_en.ipynb", "arccreate_ai_chart_zh.ipynb"):
        c7 = "".join(json.loads((proj_root / "colab" / nb_name).read_text(encoding="utf-8"))["cells"][-1]["source"])
        assert "ADAPTIVE_WINDOW_SAMPLES =" in c7
        assert "CLOSED_LOOP_COMBO =" in c7
        assert "INPAINT_AFF_PATH =" in c7
        assert "INPAINT_START =" in c7
        assert "INPAINT_END =" in c7

    # 5. Local RTX GPU Gradio Web UI helpers + launcher checks
    import importlib.util

    webui_path = Path(__file__).resolve().parent / "local_webui.py"
    spec = importlib.util.spec_from_file_location("local_webui_test_mod_gh", webui_path)
    assert spec is not None and spec.loader is not None
    wmod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wmod)

    fake_ckpt_root = tmp_path / "fake_proj"
    fake_lora = fake_ckpt_root / "checkpoints" / "checkpoint_3" / "lora"
    fake_lora.mkdir(parents=True)
    (fake_lora / "adapter_config.json").write_text("{}", encoding="utf-8")
    (fake_lora / "adapter_model.safetensors").write_bytes(b"1234")
    found_ckpts = wmod.discover_checkpoints(fake_ckpt_root)
    assert len(found_ckpts) == 1 and found_ckpts[0].endswith("checkpoint_3")
    assert "PyTorch" in wmod.detect_gpu_banner() or "GPU" in wmod.detect_gpu_banner() or "CPU" in wmod.detect_gpu_banner()
    gen_cmd = wmod.build_generation_command(
        python_exe=sys.executable,
        audio_path=loud_ogg,
        checkpoint_dir=fake_lora.parent,
        output_dir=tmp_path / "w_out",
        log_path=tmp_path / "w_log.json",
        rating=11.0,
        target_combo="1800",
        prompt="整首約 1800 combo，以連打為主",
        planner_backend="rule",
        patterns=["trill"],
    )
    assert "--target-combo" in gen_cmd and "1800" in gen_cmd and "--patterns" in gen_cmd
    inp_cmd = wmod.build_inpaint_command(
        python_exe=sys.executable,
        audio_path=loud_ogg,
        inpaint_aff=base_aff_path,
        inpaint_start="1:33",
        inpaint_end="1:37",
        checkpoint_dir=fake_lora.parent,
        output_dir=tmp_path / "w_inp_out",
        log_path=tmp_path / "w_inp_log.json",
    )
    assert "--inpaint-aff" in inp_cmd and "1:33" in inp_cmd and "1:37" in inp_cmd
    assert "生成結果摘要" in wmod.parse_rerank_summary(inpaint_log)
    assert "譜面健檢報告" in wmod.inspect_chart_aff(base_aff_path, rating=10.5)
    assert (proj_root / "start_webui.bat").is_file() and "local_webui.py" in (proj_root / "start_webui.bat").read_text(encoding="utf-8")
    assert (proj_root / "start_webui.sh").is_file() and "local_webui.py" in (proj_root / "start_webui.sh").read_text(encoding="utf-8")
