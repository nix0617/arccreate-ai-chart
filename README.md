# ArcCreate AI Chart Generator

**English** | [繁體中文](README_zh.md)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nix0617/arccreate-ai-chart/blob/main/colab/arccreate_ai_chart_en.ipynb)
[![Watch Demo on YouTube](https://img.shields.io/badge/YouTube-Demo%20Video-red?logo=youtube&logoColor=white)](https://youtu.be/IZ-NMsnKlSY)

An open-source AI chart generation and LoRA fine-tuning pipeline for the **ArcCreate (`.aff`)** rhythm game chart format, built on top of [Mapperatorinator](https://github.com/OliBomby/Mapperatorinator) (`OliBomby/Mapperatorinator-v32`, MIT License).

> [!IMPORTANT]
> **Legal & Data Policy / Disclaimer**
> - This repository contains **code, training/inference configs, Colab notebooks, and unit tests only**.
> - **No datasets, audio files, copyrighted `.aff` charts, or pretrained LoRA weights are included or claimed.**
> - You must **Bring Your Own Dataset (BYOD)** consisting of your own original charts or community charts that you are authorized to use for training.
> - This is an independent community project targeting the **ArcCreate** `.aff` chart specification and is **not affiliated with, endorsed by, or associated with lowiro**.

---

## Demo Video

[![ArcCreate AI Chart Generator Demo](https://img.youtube.com/vi/IZ-NMsnKlSY/hqdefault.jpg)](https://youtu.be/IZ-NMsnKlSY)

> Click the thumbnail above or watch directly on YouTube: [https://youtu.be/IZ-NMsnKlSY](https://youtu.be/IZ-NMsnKlSY)

---

## Key Features

- **Structured v2 `.aff` Token Grammar**: Encodes ArcCreate charts with `TIME -> SNAPPING -> TYPE -> PAYLOAD`, compact `0.05` coordinate grid quantization (`61 x 45` arc/arctap coordinates), `ARC_END`-before-`ARC_START` continuous arc ordering, and single-solid-arc-per-color invariants.
- **Physics & Two-Finger Ergonomics Validator**:
  - Prevents impossible dual-arc wrist rotations (`> 270 deg`), 3+ finger overlaps, ground ArcTap collisions, Hold-to-Sky-Arc teleports, and 0-ms slam loops.
  - Enforces clean hand balance (`Blue = left`, `Red = right`), avoids redundant taps under same-hand arc tails, and calibrates discrete attack density & BPM-relative 16th/24th stream pacing to your target difficulty rating.
- **Best-of-N Window Reranking & Audio Alignment**:
  - Superflux circular-phase comb BPM estimator + automatic first-beat phase alignment (`AUTO_BEAT_PHASE`) — or pass an explicit `--bpm` if known.
  - Audio-energy pacing guidance & silence-tail gating prevents meaningless notes after a song ends.
- **Interactive Pattern Controls & Reference `.aff` Style Cloning**:
  - Choose presets (`balanced`, `stream`, `sky_ground`, `arc_heavy`, `custom`), stack up to 3 pattern tags (`cross_hand`, `jack_16th`, `sky_ground`, `trill`, `chords`, `dual_arc`, `slam_arc`, `oob_arc`, `hold_tech`), or pass `--reference-aff` to mimic a reference chart's stylistic balance.
- **Runs Anywhere**: Supports **Google Colab (T4 / L4 / A100)**, **Local NVIDIA CUDA GPUs (Windows / Linux / WSL2)**, and **Apple Silicon (MPS)**.

---

## Quick Start

### Option A: Google Colab (No Local GPU Required)

1. Click the badge above to open [`colab/arccreate_ai_chart_en.ipynb`](colab/arccreate_ai_chart_en.ipynb) (or [`colab/arccreate_ai_chart_zh.ipynb`](colab/arccreate_ai_chart_zh.ipynb) for Traditional Chinese).
2. In Colab, select **Runtime -> Change runtime type -> GPU (T4 / L4 / A100)**.
3. Replace `nix0617/arccreate-ai-chart` in Cell 2 if you forked the repository, then run Cells 1–5 to train a LoRA adapter on your own `.aff` + audio folder stored inside a single isolated Google Drive subfolder (`MyDrive/arccreate_ai_chart/`).
4. Run Cell 7 to generate a ready-to-import ArcCreate chart folder (`2.aff` + `base.ogg`) directly from any audio file.

### Option B: Local NVIDIA GPU (Windows & Linux / WSL2)

#### Hardware Recommendations
| GPU VRAM | Suggested Batch / Accum | Precision | Notes |
| --- | --- | --- | --- |
| **8 GB** (e.g. RTX 3060 Ti / 4060 / 5060) | `batch_size=16, grad_acc=16, tgt_seq_len=1536` | `bf16` (default in `arcaea_lora_v32_local_gpu`) | Uses `grad_checkpointing=true` & `lora.r=16` |
| **16 GB** (e.g. RTX 4080 / T4) | `batch_size=16, grad_acc=8, tgt_seq_len=1536` | `bf16` (Ampere+) / `fp16` (Turing) | Smooth training and fast multi-candidate inference |
| **24 GB+** (e.g. RTX 3090 / 4090 / L4 / A100) | `batch_size=16..32, grad_acc=4, tgt_seq_len=2048` | `bf16` | Full 2048-token context length |

#### 1. Clone & Install Dependencies

**Windows (PowerShell):**
```powershell
git clone https://github.com/nix0617/arccreate-ai-chart.git
cd arccreate-ai-chart
# Use -CudaIndex cu128 for RTX 50-series Blackwell GPUs; cu124 works for RTX 30/40 series
.\scripts\setup_and_train_windows.ps1 -SkipTrain -CudaIndex cu124
```

**Linux / WSL2 (Bash):**
```bash
git clone https://github.com/nix0617/arccreate-ai-chart.git
cd arccreate-ai-chart
# Use --cuda-index cu128 for RTX 50-series Blackwell GPUs
./scripts/setup_and_train_linux.sh --skip-train --cuda-index cu124
```

<details>
<summary>Manual installation (any OS, including macOS Apple Silicon MPS)</summary>

```bash
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .\.venv\Scripts\Activate.ps1

# Install PyTorch matching your platform first (example: CUDA 12.4)
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124
# For macOS Apple Silicon MPS, use standard PyPI torch:
# pip install torch torchaudio

pip install -r requirements.txt
```

</details>

---

## Preparing Your Own Dataset (BYOD)

Place your original or authorized `.aff` + audio charts inside `dataset/` (gitignored by default). `preprocess_dataset.py` automatically supports **both** layouts, even mixed in the same folder:

**Layout A — ArcCreate Projects (`.arcproj` + `.aff` + audio):**
```text
dataset/
└── my_song_pack/
    └── song_01/
        ├── song_01.arcproj
        ├── 2.aff
        └── base.ogg
```

**Layout B — Standalone `.aff` + audio folders (+ optional `metadata.json`):**
```text
dataset/
└── song_02/
    ├── 2.aff            # Stem 0=PST, 1=PRS, 2=FTR, 3=BYD, 4=ETR
    ├── base.ogg         # .ogg / .wav / .flac / .mp3
    └── metadata.json    # Optional: {"title": "...", "bpm": 180, "rating": 10.5}
```

Run preprocessing:
```bash
python workspace/scripts/preprocess_dataset.py \
  --dataset-root dataset \
  --out-parquet workspace/data/chart_metadata.parquet
```
Optional flags:
- `--extra-root extra_dataset --extra-weight 0.8`: merge a second chart folder into training only (keeps `val` split strictly from `--dataset-root`).
- `--min-duration-s 30 --min-combo 200`: adjust quality-filter thresholds.

---

## Training a LoRA Model

### Stage 1: Full-Difficulty Training
```bash
cd Mapperatorinator-main/osuT5
python train.py --config-name arcaea_lora_v32_local_gpu
```
Or simply run the launcher script without `-SkipTrain` / `--skip-train`:
```bash
./scripts/setup_and_train_linux.sh
```
*(For Apple Silicon MPS development/testing, use `--config-name arcaea_lora_v32`.)*

### Stage 2: High-Difficulty Specialist Curriculum (Optional)
Warm-start a high-difficulty (`rating >= 8.5`) Stage-2 LoRA run from your Stage-1 checkpoint:
```bash
cd Mapperatorinator-main/osuT5
python train.py --config-name arcaea_lora_v32_colab_highdiff \
  device=gpu \
  mixed_precision=bf16 \
  dataloader.num_workers=0 \
  data.train_dataset_path=../../workspace/data/chart_metadata.parquet \
  data.test_dataset_path=../../workspace/data/chart_metadata.parquet \
  data.arcaea_audio_root=../../dataset \
  optim.batch_size=16 \
  optim.grad_acc=16 \
  optim.total_steps=1500 \
  init_lora_path=/path/to/stage1/checkpoints/checkpoint_3/lora
```

---

## Generating Charts (Local Web UI or CLI)

### Option A: One-Click Local GPU Web UI (Recommended for Windows / RTX 5060+)
Place your trained LoRA checkpoint folder (e.g. `checkpoint_3/` containing `lora/` and `custom_checkpoint_0.pkl`) inside `checkpoints/`, then double-click **`start_webui.bat`** (Windows) or run **`./start_webui.sh`** (Linux/macOS).

Your browser will open at `http://127.0.0.1:7860` with three tabs:
- **Full Song Generation**: Drag-and-drop audio, dropdowns for styles & all 9 patterns, live Qwen/rule timeline preview, closed-loop `TARGET_COMBO`, adaptive resampling speedup, and one-click folder open.
- **Section Inpainting (5–15s)**: Send any generated or existing `.aff` chart and rewrite only a specific time range (`1:33`–`1:37`).
- **Playability Inspector**: Instant CPU validation of combo, density, and ergonomics on any `.aff` file.

### Option B: Command-Line Inference (`sample_and_rerank.py`)

Use `workspace/scripts/sample_and_rerank.py` on any `.ogg`, `.wav`, `.flac`, or `.mp3` audio file:

```bash
python workspace/scripts/sample_and_rerank.py \
  --audio /path/to/song.ogg \
  --checkpoint-dir Mapperatorinator-main/osuT5/logs/<run>/checkpoints/checkpoint_latest \
  --diff-class 2 \
  --rating 10.8 \
  --style balanced \
  --patterns "cross_hand,sky_ground" \
  --pattern-strength 1.0 \
  --num-candidates 4 \
  --window-samples 4 \
  --output-dir workspace/outputs/my_generated_chart
```

### Useful CLI Options
- `--bpm`: Known song BPM. **Omit to auto-detect BPM** from the audio.
- `--no-auto-beat-phase`: Disable automatic first-beat phase alignment when `--offset 0`.
- `--style`: `balanced` | `stream` | `sky_ground` | `arc_heavy` | `custom`.
- `--patterns`: Comma-separated list of pattern tags (English or Chinese):
  - `cross_hand` (`反手蛇`) — Cross-hand arcs
  - `jack_16th` (`16分疊鍵`) — Controlled 2–3 hit 16th stacks/jacks
  - `sky_ground` (`天地交互`) — Rapid Tap ↔ ArcTap alternations
  - `trill` (`16分交互`) — Alternating lane bursts/trills
  - `chords` (`雙押`) — Simultaneous 2-finger chords
  - `dual_arc` (`雙蛇`) — Dual simultaneous blue+red arcs
  - `slam_arc` (`直角蛇`) — Crisp vertical/horizontal slam arcs
  - `oob_arc` (`出界蛇`) — Wide out-of-bounds arc sweeps
  - `hold_tech` (`鎖手長條`) — Hold-constrained one-hand patterns
- `--reference-aff /path/to/ref.aff`: Extract note ratios & pattern style from a reference `.aff` file (do not pass audio files).
- `--target-combo 1800`: Closed-loop per-window combo tracking (dynamically adjusts remaining window density to hit your target combo). Pass `--no-closed-loop-combo` to disable.
- `--window-samples 4` + adaptive resampling (ON by default): Accepts clean first-pass windows immediately and only batch-resamples challenging windows (~3–4× faster on Colab T4). Pass `--no-adaptive-samples` to force brute-force resampling on every window.
- `--max-hold-ms 6000`: Cap hold duration (ms).
- `--allow-multifinger`: Disable strict 2-finger enforcement (for gimmick charts).

### Chart Section Inpainting (Targeted Local Rewrite in 10–25s)

Keep the rest of an existing `.aff` chart completely intact (timings, BPM changes, `noinput` effects, prefix/suffix notes) while regenerating ONLY a specific time range (`--inpaint-start` to `--inpaint-end`) conditioned on the preceding chart context:

```bash
python workspace/scripts/sample_and_rerank.py \
  --audio /path/to/song.ogg \
  --checkpoint-dir Mapperatorinator-main/osuT5/logs/<run>/checkpoints/checkpoint_latest \
  --inpaint-aff /path/to/existing_2.aff \
  --inpaint-start "1:33" \
  --inpaint-end "1:37" \
  --style stream \
  --patterns "trill" \
  --rating 11.0 \
  --num-candidates 1 \
  --output-dir workspace/outputs/my_inpainted_chart
```
*(Accepts seconds like `93`, `MM:SS` like `1:33`, or `1分33秒`. Crossing holds/arcs are split cleanly at exact boundary coordinates.)*

### Natural-Language Chart Director (Zero-Retraining Qwen + Auto Song Structure)

Describe target combo, section pacing (`intro`, `verse`, `buildup`, `chorus`, `bridge`, `outro`), and explicit timestamps (e.g. `30-35s`) in English or Chinese. The pipeline automatically segments the audio into musical sections, runs an open-source Qwen planner (immediately freeing VRAM before chart generation), and switches token-level logit controls & window scoring per time range:

```bash
# Preview detected song sections & Qwen JSON plan first (fast, no chart generation):
python workspace/scripts/sample_and_rerank.py \
  --audio /path/to/song.ogg \
  --prompt "Target 1350 combo, chill intro, sky_ground + jack_16th at 30-35s, intense cross_hand dual_arc on chorus" \
  --planner-backend qwen \
  --planner-model Qwen/Qwen2.5-3B-Instruct \
  --save-plan-json workspace/logs/my_plan.json \
  --plan-only

# Generate using the natural-language prompt (or pass --plan-json workspace/logs/my_plan.json):
python workspace/scripts/sample_and_rerank.py \
  --audio /path/to/song.ogg \
  --checkpoint-dir Mapperatorinator-main/osuT5/logs/<run>/checkpoints/checkpoint_latest \
  --prompt "Target 1350 combo, chill intro, sky_ground + jack_16th at 30-35s, intense cross_hand dual_arc on chorus" \
  --planner-backend qwen \
  --planner-model Qwen/Qwen2.5-3B-Instruct \
  --output-dir workspace/outputs/my_directed_chart
```

Planner options:
- `--planner-backend qwen` (default: `Qwen/Qwen2.5-3B-Instruct`; switchable to `Qwen/Qwen2.5-7B-Instruct` or `Qwen/Qwen3-4B`; add `--planner-4bit` for 4-bit CUDA quantization).
- `--planner-backend openai_compat --planner-api-base http://localhost:11434/v1 --planner-model qwen2.5:7b` (use local Ollama, vLLM, LM Studio, or any OpenAI-compatible endpoint).
- `--planner-backend rule` (0-VRAM instant offline bilingual parser).
- `--structure-backend auto|dsp|allin1` (built-in bar-aligned DSP segmentation by default; uses `allin1` automatically if installed).
- `--plan-json path/to/plan.json`: Load and reuse a hand-edited JSON timeline directly.

Each run exports a clean ArcCreate-ready folder containing `2.aff` (or `<diff_class>.aff`) and `base.ogg` (or original audio filename). Copy that folder into ArcCreate or create a `.arcproj` pointing to it!

---

## Running Tests

All unit and end-to-end tests are **100% self-contained** (using synthetic `.aff` fixtures and synthetic click-track audio — no external datasets required):

```bash
pytest -q workspace/scripts/test_validator.py workspace/scripts/test_e2e_pipeline.py
python workspace/scripts/test_roundtrip.py
```

If you have your own dataset folder and want to verify lossless AST & token round-trip over all charts in it:
```bash
python workspace/scripts/test_roundtrip.py --dataset-root dataset
```

---

## Project Structure

```text
├── Mapperatorinator-main/       # Core Transformer/LoRA engine, AFF parser/validator/postprocessor & Hydra configs
├── aff_example/                 # Minimal synthetic .aff syntax reference snippets (7 tiny files)
├── colab/
│   ├── arccreate_ai_chart_en.ipynb  # English Google Colab notebook
│   └── arccreate_ai_chart_zh.ipynb  # Traditional Chinese Google Colab notebook
├── scripts/
│   ├── setup_and_train_linux.sh     # Linux / WSL2 CUDA setup & training launcher
│   └── setup_and_train_windows.ps1  # Windows CUDA setup & training launcher
├── workspace/scripts/
│   ├── preprocess_dataset.py        # BYOD .arcproj / .aff dataset preprocessor -> parquet
│   ├── analyze_dataset.py           # Dataset validator statistics tool
│   ├── sample_and_rerank.py         # Best-of-N chart generator & postprocessor CLI
│   ├── test_validator.py            # Physics & playability validator unit tests
│   ├── test_roundtrip.py            # .aff AST & tokenizer round-trip verification
│   └── test_e2e_pipeline.py         # End-to-end pipeline & regression tests
├── requirements.txt
├── LICENSE
├── README.md
└── README_zh.md
```

---

## Credits & License

- Built on **[Mapperatorinator](https://github.com/OliBomby/Mapperatorinator)** by **OliBomby** (MIT License).
- Targets the open community **[ArcCreate](https://github.com/Arcthesia/ArcCreate)** `.aff` chart format.
- Released under the [MIT License](LICENSE).
