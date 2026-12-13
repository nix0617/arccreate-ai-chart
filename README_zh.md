# ArcCreate AI 譜面生成器

[English](README.md) | **繁體中文**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nix0617/arccreate-ai-chart/blob/main/colab/arccreate_ai_chart_zh.ipynb)
[![YouTube 示範影片](https://img.shields.io/badge/YouTube-Demo%20%E7%A4%BA%E7%AF%84%E5%BD%B1%E7%89%87-red?logo=youtube&logoColor=white)](https://youtu.be/IZ-NMsnKlSY)

基於 [Mapperatorinator](https://github.com/OliBomby/Mapperatorinator)（`OliBomby/Mapperatorinator-v32`，MIT 授權）擴展的 **ArcCreate（`.aff` 格式）** AI 自動寫譜與 LoRA 微調專案。支援 **Google Colab (T4 / L4 / A100)** 與 **本機 NVIDIA CUDA GPU（Windows / Linux / WSL2）** 及 Apple Silicon (MPS)。

> [!IMPORTANT]
> **免責聲明與資料政策（必讀）**
> - 本公開倉庫**僅包含程式碼、訓練與推論設定檔、Colab Notebook 與自動化測試腳本**。
> - **本專案不包含、亦不聲稱使用任何官方資料集、音訊、受版權保護之譜面檔案或預訓練 LoRA 權重**。
> - 使用者必須**自備資料集（BYOD）**——僅限使用你自己的原創譜面或已取得合法授權之社群 `.aff` + 音檔進行訓練。
> - 本專案為支援社群 **ArcCreate** `.aff` 格式之獨立開源工具，**與 lowiro 無任何關聯、贊助或授權關係**。

---

## 示範影片 (Demo Video)

[![ArcCreate AI 譜面生成器示範影片](https://img.youtube.com/vi/IZ-NMsnKlSY/hqdefault.jpg)](https://youtu.be/IZ-NMsnKlSY)

> 點擊上方縮圖，或直接前往 YouTube 觀看：[https://youtu.be/IZ-NMsnKlSY](https://youtu.be/IZ-NMsnKlSY)

---

## 核心特色

- **結構化 v2 `.aff` 語法詞表**：採用 `TIME -> SNAPPING -> TYPE -> PAYLOAD` 順序與 `0.05` 濃縮網格座標（`61 x 45`），強制連續蛇先 `ARC_END` 再 `ARC_START`，並保證每色（藍／紅）同時最多一條實心蛇，避免重疊或斷裂殭屍長蛇。
- **物理限制與雙指手感驗證器（Validator & Postprocessor）**：
  - 自動擋掉不合理的雙手旋轉過度（`> 270°`）、超出雙指的三指以上同時按壓、地面 ArcTap 重疊碰撞、長條結束後瞬間跳天蛇，以及 `0ms` 直角蛇無限迴圈。
  - 自動維持正常左右手分色（藍＝左手、紅＝右手）、清除鎖手重複音，並依目標定數（如 `9.8`、`10.8`、`11.1`）平滑控制節奏密度與 BPM 相對 16／24 分連打。
- **Best-of-N 視窗重排與音訊節拍對齊**：
  - 內建 Superflux 圓周相位 BPM 偵測與首拍相位自動對齊（`AUTO_BEAT_PHASE`）；若已知準確 BPM 亦可手動指定 `--bpm`。
  - 音訊能量引導與尾奏靜音抑制，避免歌曲結束後還生成無意義音符。
- **互動式配置選單與參考 `.aff` 風格模仿**：
  - 支援預設風格（`balanced`、`stream`、`sky_ground`、`arc_heavy`、`custom`）、可複選 9 種譜面配置（反手蛇、16分疊鍵、天地交互、16分交互、雙押、雙蛇、直角蛇、出界蛇、鎖手長條），亦可提供 `--reference-aff` 模仿指定譜面的配置比例。

---

## 快速開始

### 方式一：使用 Google Colab（無需本機顯卡）

1. 點擊上方徽章開啟 [`colab/arccreate_ai_chart_zh.ipynb`](colab/arccreate_ai_chart_zh.ipynb)（英文版為 [`colab/arccreate_ai_chart_en.ipynb`](colab/arccreate_ai_chart_en.ipynb)）。
2. 在 Colab 選單開啟 GPU：**Runtime -> Change runtime type -> T4 / L4 / A100 GPU**。
3. 若有 Fork 本專案，請將 Cell 2 的 `REPO_URL` 改為你的倉庫網址；依序執行 Cell 1–5，即可使用放在獨立 Google Drive 資料夾（`MyDrive/arccreate_ai_chart/`）內的自備 `.aff` + 音檔訓練專屬 LoRA 模型（Notebook 嚴格限定不存取上層 `MyDrive`）。
4. 執行 Cell 7，從下拉選單勾選配置、留空 `BPM` 自動偵測或手動填寫，即可直接在 Drive `outputs/` 匯出可直接匯入 ArcCreate 的 `2.aff` + `base.ogg`。

### 方式二：本機 NVIDIA GPU（Windows / Linux / WSL2）

#### 建議硬體規格
| 顯卡記憶體 (VRAM) | 建議 Batch / 累積步數 | 精度 | 說明 |
| --- | --- | --- | --- |
| **8 GB**（如 RTX 3060 Ti / 4060 / 5060） | `batch_size=16, grad_acc=16, tgt_seq_len=1536` | `bf16`（`arcaea_lora_v32_local_gpu` 預設） | 搭配 `gradient_checkpointing=true` 與 `lora.r=16` |
| **16 GB**（如 RTX 4080 / T4） | `batch_size=16, grad_acc=8, tgt_seq_len=1536` | `bf16`（Ampere+）／`fp16`（Turing） | 訓練與多候選生譜速度流暢 |
| **24 GB+**（如 RTX 3090 / 4090 / L4 / A100） | `batch_size=16..32, grad_acc=4, tgt_seq_len=2048` | `bf16` | 可開啟完整 2048 token 長度 |

#### 1. 下載倉庫並安裝環境

**Windows (PowerShell)：**
```powershell
git clone https://github.com/nix0617/arccreate-ai-chart.git
cd arccreate-ai-chart
# RTX 50 系列 Blackwell 請將 cu124 改為 cu128；RTX 30/40 系列使用 cu124
.\scripts\setup_and_train_windows.ps1 -SkipTrain -CudaIndex cu124
```

**Linux / WSL2 (Bash)：**
```bash
git clone https://github.com/nix0617/arccreate-ai-chart.git
cd arccreate-ai-chart
# RTX 50 系列請改用 --cuda-index cu128
./scripts/setup_and_train_linux.sh --skip-train --cuda-index cu124
```

<details>
<summary>手動安裝步驟（含 macOS Apple Silicon MPS）</summary>

```bash
python3 -m venv .venv
source .venv/bin/activate  # Windows 請改用 .\.venv\Scripts\Activate.ps1

# 請先安裝對應平台的 PyTorch（以 CUDA 12.4 為例）
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124
# 若使用 macOS Apple Silicon MPS，請改為標準 PyTorch：
# pip install torch torchaudio

pip install -r requirements.txt
```

</details>

---

## 準備自備資料集（BYOD）

將你原創或合法授權的 `.aff` + 音檔放進專案根目錄的 `dataset/` 資料夾（已被 `.gitignore` 排除，不會誤傳至 Git）。`preprocess_dataset.py` 同時支援以下兩種資料夾結構：

**結構 A — ArcCreate 專案資料夾（含 `.arcproj` + `.aff` + 音檔）：**
```text
dataset/
└── my_song_pack/
    └── song_01/
        ├── song_01.arcproj
        ├── 2.aff
        └── base.ogg
```

**結構 B — 純 `.aff` + 音檔資料夾（可選附 `metadata.json`）：**
```text
dataset/
└── song_02/
    ├── 2.aff            # 檔名 0=PST, 1=PRS, 2=FTR, 3=BYD, 4=ETR
    ├── base.ogg         # 支援 .ogg / .wav / .flac / .mp3
    └── metadata.json    # 可選：{"title": "...", "bpm": 180, "rating": 10.5}
```

執行前處理產生訓練索引（`chart_metadata.parquet`）：
```bash
python workspace/scripts/preprocess_dataset.py \
  --dataset-root dataset \
  --out-parquet workspace/data/chart_metadata.parquet
```
常用選用參數：
- `--extra-root extra_dataset --extra-weight 0.8`：額外加入第二份補充資料夾一起訓練，並指定抽樣權重（驗證集只會留在主資料夾中）。
- `--min-duration-s 30 --min-combo 200`：調整最短曲長與最小物量過濾門檻。

---

## 訓練 LoRA 模型

### Stage 1：全難度基礎訓練
```bash
cd Mapperatorinator-main/osuT5
python train.py --config-name arcaea_lora_v32_local_gpu
```
或直接執行一鍵啟動腳本（不加 `-SkipTrain` / `--skip-train`）：
```bash
./scripts/setup_and_train_linux.sh
```
*（macOS Apple Silicon MPS 測試請改用 `--config-name arcaea_lora_v32`。）*

### Stage 2：高難度配置專精續訓（可選）
從 Stage-1 訓練好的 LoRA checkpoint 接續訓練高難（`rating >= 8.5`）專精模型：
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
  init_lora_path=/path/to/stage1/checkpoints/checkpoint_latest/lora
```

---

## 本機 GPU 生譜（網頁介面或命令列）

### 方式 A：一鍵本機網頁工作台（推薦 Windows / RTX 5060 用戶）
把訓練好的 LoRA checkpoint（例如 `checkpoint_3/`，內含 `lora/` 與 `custom_checkpoint_0.pkl`）放進 `checkpoints/` 資料夾，直接**雙擊 `start_webui.bat`**（Windows）或執行 **`./start_webui.sh`**（Linux / macOS）。

瀏覽器會自動開啟 `http://127.0.0.1:7860`，提供三大功能分頁：
- **全曲生成**：拖曳音檔、下拉與複選 9 種配置、即時預覽分段排程 JSON、閉環目標物量控制、自適應重抽提速與一鍵開啟輸出資料夾。
- **局部重繪（5–15 秒）**：一鍵把剛生成的譜或任意原譜送入局部重繪，只改寫指定時間段（如 `1:33`–`1:37`）。
- **譜面健檢**：免 GPU 快速檢查任意 `.aff` 譜面的物量、雙指可玩性與手感指標。

### 方式 B：命令列生譜（`sample_and_rerank.py`）

使用 `workspace/scripts/sample_and_rerank.py` 從任意 `.ogg`、`.wav`、`.flac` 或 `.mp3` 音檔生成譜面：

```bash
python workspace/scripts/sample_and_rerank.py \
  --audio /path/to/song.ogg \
  --checkpoint-dir Mapperatorinator-main/osuT5/logs/<run>/checkpoints/checkpoint_latest \
  --diff-class 2 \
  --rating 10.8 \
  --style balanced \
  --patterns "反手蛇,天地交互" \
  --pattern-strength 1.0 \
  --num-candidates 4 \
  --window-samples 4 \
  --output-dir workspace/outputs/my_generated_chart
```

### 常用參數說明
- `--bpm`：指定歌曲 BPM；**不填即自動偵測 BPM**。
- `--no-auto-beat-phase`：停用 `--offset 0` 時的首拍相位自動對齊。
- `--style`：風格預設值 `balanced` | `stream` | `sky_ground` | `arc_heavy` | `custom`。
- `--patterns`：以逗號分隔的配置標籤（中英文皆可）：
  - `cross_hand`（`反手蛇`）— 反手／交叉手雙蛇
  - `jack_16th`（`16分疊鍵`）— 可控的 2–3 連 16 分疊鍵縱連
  - `sky_ground`（`天地交互`）— 地面 Tap ↔ 天空 ArcTap 交互
  - `trill`（`16分交互`）— 雙指 16 分連打交互
  - `chords`（`雙押`）— 雙指同時多押
  - `dual_arc`（`雙蛇`）— 藍紅雙蛇配置
  - `slam_arc`（`直角蛇`）— 直角折線蛇
  - `oob_arc`（`出界蛇`）— 大幅度出界跨屏蛇
  - `hold_tech`（`鎖手長條`）— 長條鎖手搭配單手打擊
- `--reference-aff /path/to/ref.aff`：指定任一 `.aff` 譜面作為風格參考（請勿傳入音檔）。
- `--target-combo 1800`：啟用**逐視窗閉環物量控制**，動態追蹤已生成物量與剩餘歌曲權重，精準逼近目標 combo（加 `--no-closed-loop-combo` 可停用）。
- `--window-samples 4` 搭配**自適應重抽提速（預設開啟）**：首稿乾淨達標即直接接受，僅對困難／高潮視窗批次重抽，Colab T4 提速約 3–4 倍（加 `--no-adaptive-samples` 可改為逐視窗全量重抽）。
- `--max-hold-ms 6000`：長條最大長度上限（毫秒）。
- `--allow-multifinger`：關閉嚴格雙指限制（若要生成特殊四押譜）。

### 局部重繪模式（Chart Section Inpainting，10–25 秒精準改寫指定區間）

完整保留原 `.aff` 譜面的其餘部分（包含 BPM 變速、Timing、`noinput` 特效與前後音符），僅針對指定時間區間（`--inpaint-start` 至 `--inpaint-end`）參考前文無縫重寫：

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
*（時間格式支援秒數 `93`、分秒 `1:33` 或中文 `1分33秒`；跨邊界的長條與蛇會自動精準切分銜接。）*

### 自然語言分段編排器（免重訓：自動副歌偵測 ＋ 千問 Qwen 時間軸控制）

你可以直接用中文或英文描述整首目標物量（combo）、各音樂段落（前奏／主歌／過渡／副歌／橋段／尾奏）與指定秒數（如 `30-35秒`）的配置。程式會自動切出歌曲結構、以開源千問（Qwen）生成結構化 JSON 排程（完成後立即釋放顯存再載入寫譜模型），並在推論時精準依時間軸動態切換配置與視窗評分：

```bash
# 先預覽歌曲自動偵測的副歌時間段與 Qwen 產生的 JSON 排程（不執行生譜，幾秒完成）：
python workspace/scripts/sample_and_rerank.py \
  --audio /path/to/song.ogg \
  --prompt "整首約 1350 combo，前奏輕鬆單蛇，30-35秒天地交互加16分疊鍵，副歌爆發反手雙蛇" \
  --planner-backend qwen \
  --planner-model Qwen/Qwen2.5-3B-Instruct \
  --save-plan-json workspace/logs/my_plan.json \
  --plan-only

# 直接依自然語言指令生譜（或改傳 --plan-json workspace/logs/my_plan.json 使用手動微調過的排程）：
python workspace/scripts/sample_and_rerank.py \
  --audio /path/to/song.ogg \
  --checkpoint-dir Mapperatorinator-main/osuT5/logs/<run>/checkpoints/checkpoint_latest \
  --prompt "整首約 1350 combo，前奏輕鬆單蛇，30-35秒天地交互加16分疊鍵，副歌爆發反手雙蛇" \
  --planner-backend qwen \
  --planner-model Qwen/Qwen2.5-3B-Instruct \
  --output-dir workspace/outputs/my_directed_chart
```

編排器模式選項：
- `--planner-backend qwen`：本機／Colab 執行開源千問（預設 `Qwen/Qwen2.5-3B-Instruct`，可切換 `Qwen/Qwen2.5-7B-Instruct` 或 `Qwen/Qwen3-4B`，加 `--planner-4bit` 可啟用 4-bit 量化）。
- `--planner-backend openai_compat --planner-api-base http://localhost:11434/v1 --planner-model qwen2.5:7b`：串接本機 Ollama、vLLM、LM Studio 或任意 OpenAI 相容 API。
- `--planner-backend rule`：零顯存、免下載權重的即時中英文規則解析模式。
- `--structure-backend auto|dsp|allin1`：預設使用內建無額外權重的小節級 DSP 段落分析（若環境已安裝 `allin1` 會自動啟用）。
- `--plan-json path/to/plan.json`：直接載入並微調現有 JSON 分段排程檔。

執行完成後會在 `--output-dir` 匯出乾淨的 `2.aff`（或對應難度編號）與 `base.ogg`（或原音檔），直接放入 ArcCreate 即可試玩。

---

## 執行自動化測試

專案內附 **100% 獨立的合成測試集**（完全使用合成 `.aff` 與合成節拍音檔，無需任何外部資料集）：

```bash
pytest -q workspace/scripts/test_validator.py workspace/scripts/test_e2e_pipeline.py
python workspace/scripts/test_roundtrip.py
```

若你有自己的資料集資料夾，也可加上 `--dataset-root` 測試整批 `.aff` 的無損解析與詞表編解碼一致性：
```bash
python workspace/scripts/test_roundtrip.py --dataset-root dataset
```

---

## 專案目錄結構

```text
├── Mapperatorinator-main/       # 核心 Transformer/LoRA 引擎、AFF 解析／驗證／後處理與 Hydra 設定
├── aff_example/                 # 極簡合成 .aff 語法範例（僅 7 個小型語法測試檔）
├── colab/
│   ├── arccreate_ai_chart_en.ipynb  # Google Colab 英文版 Notebook
│   └── arccreate_ai_chart_zh.ipynb  # Google Colab 繁體中文版 Notebook
├── scripts/
│   ├── setup_and_train_linux.sh     # Linux / WSL2 CUDA 安裝與一鍵訓練腳本
│   └── setup_and_train_windows.ps1  # Windows CUDA 安裝與一鍵訓練腳本
├── workspace/scripts/
│   ├── preprocess_dataset.py        # 自備 .arcproj / .aff 資料集前處理腳本
│   ├── analyze_dataset.py           # 譜面資料集健康度與統計分析工具
│   ├── sample_and_rerank.py         # Best-of-N 採樣、驗證排序與匯出工具
│   ├── test_validator.py            # 物理限制與雙指手感單元測試
│   ├── test_roundtrip.py            # .aff 語法樹與詞表雙向往返測試
│   └── test_e2e_pipeline.py         # 端對端訓練／推論與回歸測試
├── requirements.txt
├── LICENSE
├── README.md
└── README_zh.md
```

---

## 致謝與授權條款

- 核心模型與訓練架構基於 **OliBomby** 的開源專案 **[Mapperatorinator](https://github.com/OliBomby/Mapperatorinator)**（MIT License）。
- 譜面輸出格式支援開源社群專案 **[ArcCreate](https://github.com/Arcthesia/ArcCreate)** `.aff` 規格。
- 本專案採用 [MIT License](LICENSE) 釋出。
