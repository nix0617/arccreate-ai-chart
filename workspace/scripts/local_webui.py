"""Local GPU Gradio Web UI for ArcCreate (.aff) AI Chart Generation, Section Inpainting & Playability Inspection."""

from __future__ import annotations

import argparse
import inspect
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Iterator, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
REPO_ROOT = PROJECT_ROOT / "Mapperatorinator-main"
SAMPLE_SCRIPT = Path(__file__).resolve().parent / "sample_and_rerank.py"
DEFAULT_OUTPUTS_ROOT = PROJECT_ROOT / "workspace" / "outputs"
DEFAULT_LOGS_ROOT = PROJECT_ROOT / "workspace" / "logs"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

PATTERN_CHOICES: list[tuple[str, str]] = [
    ("反手蛇 / Cross-hand Arcs (cross_hand)", "cross_hand"),
    ("16分疊鍵 / 16th Jacks (jack_16th)", "jack_16th"),
    ("天地交互 / Sky-Ground Alt (sky_ground)", "sky_ground"),
    ("16分交互連打 / 16th Trill & Stream (trill)", "trill"),
    ("雙押 / Chords & Duals (chords)", "chords"),
    ("雙蛇 / Dual Arcs (dual_arc)", "dual_arc"),
    ("直角蛇 / Slam Arcs (slam_arc)", "slam_arc"),
    ("出界大蛇 / Out-of-Bounds Arcs (oob_arc)", "oob_arc"),
    ("鎖手長條 / Hold Tech (hold_tech)", "hold_tech"),
]
_PATTERN_LABEL_TO_TAG: dict[str, str] = {label: tag for label, tag in PATTERN_CHOICES}

DIFF_CLASS_CHOICES: list[tuple[str, int]] = [
    ("0 - Past (PST)", 0),
    ("1 - Present (PRS)", 1),
    ("2 - Future (FTR)", 2),
    ("3 - Beyond (BYD)", 3),
    ("4 - Eternal (ETR)", 4),
]
_DIFF_LABEL_TO_ID: dict[str, int] = {label: idx for label, idx in DIFF_CLASS_CHOICES}

PLANNER_MODEL_CHOICES: list[str] = [
    "Qwen/Qwen2.5-1.5B-Instruct",
    "Qwen/Qwen2.5-3B-Instruct",
    "Qwen/Qwen2.5-7B-Instruct",
    "Qwen/Qwen3-4B",
    "qwen2.5:7b",
    "qwen2.5:3b",
]

PROMPT_EXAMPLES: list[str] = [
    "整首約 1800 combo，以連打為主，1分33秒至1分37秒有大量連打",
    "整首約 1350 combo，前奏輕鬆單蛇，30-35秒天地交互加16分疊鍵，副歌爆發反手雙蛇",
    "Target 1500 combo, stream style, intense 16th trills on chorus, chill bridge",
]

_PROC_LOCK = threading.Lock()
_ACTIVE_PROC: Optional[subprocess.Popen] = None


def _is_valid_lora_dir(path: Path) -> bool:
    if not path.is_dir():
        return False
    direct = (path / "adapter_config.json").is_file() and (
        (path / "adapter_model.safetensors").is_file() or (path / "adapter_model.bin").is_file()
    )
    nested = (path / "lora" / "adapter_config.json").is_file() and (
        (path / "lora" / "adapter_model.safetensors").is_file()
        or (path / "lora" / "adapter_model.bin").is_file()
    )
    return direct or nested


def discover_checkpoints(project_root: Path = PROJECT_ROOT) -> list[str]:
    """Scan common local folders for trained LoRA checkpoints (most recently modified first)."""
    search_roots = [
        project_root / "checkpoints",
        project_root / "workspace" / "checkpoints",
        project_root / "Mapperatorinator-main" / "osuT5" / "logs",
        project_root / "runs",
    ]
    found: dict[Path, float] = {}
    for root in search_roots:
        if not root.is_dir():
            continue
        if _is_valid_lora_dir(root):
            found[root.resolve()] = root.stat().st_mtime
        for cfg_file in root.rglob("adapter_config.json"):
            parent = cfg_file.parent
            cand = parent.parent if parent.name == "lora" else parent
            if _is_valid_lora_dir(cand):
                rc = cand.resolve()
                try:
                    mt = cfg_file.stat().st_mtime
                except OSError:
                    mt = 0.0
                if rc not in found or mt > found[rc]:
                    found[rc] = mt

    ordered = sorted(found.keys(), key=lambda p: found[p], reverse=True)
    return [str(p) for p in ordered]


def detect_gpu_banner() -> str:
    """Return a concise Markdown hardware status line (GPU name, VRAM, bf16 support)."""
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            vram_gb = props.total_memory / (1024.0 ** 3)
            bf16 = "bf16 Ready" if torch.cuda.is_bf16_supported() else "fp16"
            cuda_ver = getattr(torch.version, "cuda", "unknown")
            tip = (
                "（8 GB 顯存建議編排器優先用 `rule` 或 `Qwen2.5-1.5B-Instruct`）"
                if vram_gb <= 9.0
                else ""
            )
            return (
                f"**GPU 就緒**：`{props.name}` · `{vram_gb:.1f} GB VRAM` · "
                f"`PyTorch {torch.__version__} (CUDA {cuda_ver})` · `{bf16}` {tip}"
            )
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return f"**Apple Silicon MPS 就緒**：`PyTorch {torch.__version__}`"
        return (
            f"**目前僅偵測到 CPU**（`PyTorch {torch.__version__}`）。"
            "若你有 RTX 5060，請先執行 `setup_and_train_windows.ps1 -SkipTrain` 安裝 CUDA 12.8 (`cu128`)。"
        )
    except Exception as exc:
        return f"**無法檢測硬體狀態**：`{exc}`"


def sanitize_output_name(raw_name: str, fallback_audio: str = "") -> str:
    """Sanitize a user-provided output folder name or derive one from the audio stem."""
    cleaned = (raw_name or "").strip()
    if not cleaned and fallback_audio:
        cleaned = Path(fallback_audio).stem
    cleaned = re.sub(r"[^A-Za-z0-9_.\-\u4e00-\u9fff]+", "_", cleaned).strip("._ ")
    if not cleaned:
        cleaned = f"chart_{int(time.time())}"
    return cleaned[:80]


def resolve_input_file(uploaded_path: Optional[str], manual_path: str, *, label: str) -> Path:
    """Resolve either a manually typed local path or a Gradio-uploaded file path."""
    raw = (manual_path or "").strip().strip('"').strip("'")
    if not raw and uploaded_path:
        raw = str(uploaded_path).strip()
    if not raw:
        raise ValueError(f"請上傳或填入 {label} 路徑。")
    p = Path(raw).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"找不到 {label}：{p}")
    return p


def _resolve_diff_class(diff_choice: str | int) -> int:
    if isinstance(diff_choice, int):
        return diff_choice
    if diff_choice in _DIFF_LABEL_TO_ID:
        return _DIFF_LABEL_TO_ID[diff_choice]
    m = re.match(r"^\s*([0-4])\b", str(diff_choice))
    return int(m.group(1)) if m else 2


def _resolve_pattern_tags(selected: Optional[list[str]]) -> list[str]:
    out: list[str] = []
    for item in selected or []:
        tag = _PATTERN_LABEL_TO_TAG.get(item, str(item).strip())
        if tag and tag not in out:
            out.append(tag)
    return out


def build_generation_command(
    *,
    python_exe: str,
    audio_path: Path,
    checkpoint_dir: Optional[Path],
    output_dir: Path,
    log_path: Path,
    diff_class: int = 2,
    rating: float = 10.8,
    bpm: str = "",
    auto_beat_phase: bool = True,
    style: str = "balanced",
    patterns: Optional[list[str]] = None,
    pattern_strength: float = 1.0,
    reference_aff: Optional[Path] = None,
    prompt: str = "",
    planner_backend: str = "rule",
    planner_model: str = "Qwen/Qwen2.5-1.5B-Instruct",
    planner_api_base: str = "",
    planner_4bit: bool = False,
    plan_json_path: Optional[Path] = None,
    save_plan_json: Optional[Path] = None,
    plan_only: bool = False,
    target_combo: str = "",
    num_candidates: int = 1,
    window_samples: int = 4,
    adaptive_window_samples: bool = True,
    closed_loop_combo: bool = True,
    energy_guidance: bool = True,
    max_hold_ms: int = 6000,
    enforce_two_finger: bool = True,
    max_new_tokens: int = 1600,
    tap_bias: float = 0.25,
    arc_bias: float = -0.15,
    arctap_bias: float = 0.0,
    dual_arc_bias: float = 0.15,
    curve_arc_bias: float = 0.25,
    seed: int = 42,
    sample_script: Path = SAMPLE_SCRIPT,
) -> list[str]:
    """Build exact subprocess CLI arguments for sample_and_rerank.py (full-song or plan-only)."""
    cmd = [
        python_exe,
        str(sample_script),
        "--audio", str(audio_path),
        "--diff-class", str(int(diff_class)),
        "--rating", str(float(rating)),
        "--style", str(style),
        "--pattern-strength", str(float(pattern_strength)),
        "--num-candidates", str(max(1, int(num_candidates))),
        "--window-samples", str(max(1, int(window_samples))),
        "--max-hold-ms", str(max(0, int(max_hold_ms))),
        "--max-new-tokens", str(max(256, int(max_new_tokens))),
        "--seed", str(int(seed)),
        "--output-dir", str(output_dir),
        "--log-path", str(log_path),
    ]
    if checkpoint_dir is not None:
        cmd.extend(["--checkpoint-dir", str(checkpoint_dir)])
    if patterns:
        cmd.extend(["--patterns", ",".join(patterns)])
    if reference_aff is not None:
        cmd.extend(["--reference-aff", str(reference_aff)])
    if not auto_beat_phase:
        cmd.append("--no-auto-beat-phase")
    if not adaptive_window_samples:
        cmd.append("--no-adaptive-samples")
    if not closed_loop_combo:
        cmd.append("--no-closed-loop-combo")
    if not energy_guidance:
        cmd.append("--no-energy-guidance")
    if not enforce_two_finger:
        cmd.append("--allow-multifinger")
    if style == "custom":
        cmd.extend([
            "--tap-bias", str(float(tap_bias)),
            "--arc-bias", str(float(arc_bias)),
            "--arctap-bias", str(float(arctap_bias)),
            "--dual-arc-bias", str(float(dual_arc_bias)),
            "--curve-arc-bias", str(float(curve_arc_bias)),
        ])
    bpm_s = str(bpm or "").strip()
    if bpm_s:
        bpm_v = float(bpm_s)
        if bpm_v > 0:
            cmd.extend(["--bpm", str(bpm_v)])
    tc_s = str(target_combo or "").strip()
    if tc_s:
        tc_v = int(round(float(tc_s)))
        if tc_v > 0:
            cmd.extend(["--target-combo", str(tc_v)])

    if plan_json_path is not None:
        cmd.extend(["--plan-json", str(plan_json_path)])
    elif (prompt or "").strip():
        cmd.extend([
            "--prompt", prompt.strip(),
            "--planner-backend", str(planner_backend),
            "--planner-model", str(planner_model),
        ])
        if planner_backend == "openai_compat" and (planner_api_base or "").strip():
            cmd.extend(["--planner-api-base", planner_api_base.strip()])
        if planner_4bit:
            cmd.append("--planner-4bit")
        if save_plan_json is not None:
            cmd.extend(["--save-plan-json", str(save_plan_json)])

    if plan_only:
        cmd.append("--plan-only")
    return cmd


def build_inpaint_command(
    *,
    python_exe: str,
    audio_path: Path,
    inpaint_aff: Path,
    inpaint_start: str,
    inpaint_end: str,
    checkpoint_dir: Path,
    output_dir: Path,
    log_path: Path,
    inpaint_context_s: float = 3.5,
    diff_class: int = 2,
    rating: float = 10.8,
    style: str = "stream",
    patterns: Optional[list[str]] = None,
    pattern_strength: float = 1.0,
    prompt: str = "",
    planner_backend: str = "rule",
    target_combo: str = "",
    num_candidates: int = 1,
    window_samples: int = 4,
    adaptive_window_samples: bool = True,
    max_hold_ms: int = 6000,
    enforce_two_finger: bool = True,
    seed: int = 42,
    sample_script: Path = SAMPLE_SCRIPT,
) -> list[str]:
    """Build exact subprocess CLI arguments for sample_and_rerank.py Section Inpainting."""
    cmd = build_generation_command(
        python_exe=python_exe,
        audio_path=audio_path,
        checkpoint_dir=checkpoint_dir,
        output_dir=output_dir,
        log_path=log_path,
        diff_class=diff_class,
        rating=rating,
        style=style,
        patterns=patterns,
        pattern_strength=pattern_strength,
        prompt=prompt,
        planner_backend=planner_backend,
        target_combo=target_combo,
        num_candidates=num_candidates,
        window_samples=window_samples,
        adaptive_window_samples=adaptive_window_samples,
        max_hold_ms=max_hold_ms,
        enforce_two_finger=enforce_two_finger,
        seed=seed,
        sample_script=sample_script,
    )
    cmd.extend([
        "--inpaint-aff", str(inpaint_aff),
        "--inpaint-start", str(inpaint_start).strip(),
        "--inpaint-end", str(inpaint_end).strip(),
        "--inpaint-context-s", str(float(inpaint_context_s)),
    ])
    return cmd


def parse_rerank_summary(log_path: Path) -> str:
    """Render a clean human-readable summary from sample_and_rerank.py's JSON log."""
    if not log_path.is_file():
        return "（尚未找到執行紀錄檔）"
    data = json.loads(log_path.read_text(encoding="utf-8"))
    cands = data.get("candidates") or []
    sel_i = int(data.get("selected_candidate", 0))
    sel = cands[sel_i] if 0 <= sel_i < len(cands) else (cands[0] if cands else {})
    combo = sel.get("combo", 0)
    tgt_c = data.get("target_combo")
    before_c = data.get("inpaint_before_combo")
    combo_str = f"**{combo}**"
    if tgt_c:
        combo_str += f"（目標 {tgt_c}，差距 {combo - int(tgt_c):+d}）"
    elif before_c is not None:
        combo_str += f"（重繪前 {before_c}，變化 {combo - int(before_c):+d}）"

    playable = sel.get("is_playable", False)
    status_badge = "✅ 可玩 (Playable)" if playable else "⚠️ 有硬性違規"
    lines = [
        f"### 生成結果摘要 — {status_badge}",
        f"- **輸出資料夾**：`{data.get('output_dir', '')}`",
        f"- **總物量 (Combo)**：{combo_str} ｜ **打擊密度 (Attack NPS)**：`{sel.get('attack_nps', 0):.2f}/s` ｜ **BPM**：`{data.get('bpm_used', '')}`",
        f"- **風格 / 配置**：`{data.get('style', '')}` / `{data.get('patterns', [])}` ｜ **綜合評分**：`{sel.get('score', 0)}`",
    ]
    if data.get("inpaint_span_s"):
        s0, s1 = data["inpaint_span_s"]
        lines.append(f"- **局部重繪區間**：`{s0:.2f}s .. {s1:.2f}s`")
    hard_v = sel.get("hard_violations") or []
    if hard_v:
        lines.append(f"- **硬性違規代碼**：`{hard_v}`")
    warns = []
    for k, label in (
        ("arc_tap_collisions", "蛇與Tap重疊"),
        ("arctap_arc_overlaps", "ArcTap覆蓋蛇尾"),
        ("sightread_arc_mismatches", "初見紅藍蛇提醒"),
        ("arc_teleports", "蛇瞬移"),
        ("overlong_holds", "超長Hold"),
    ):
        val = sel.get(k, 0)
        if val:
            warns.append(f"{label}={val}")
    if warns:
        lines.append(f"- **試玩檢查提醒**：{', '.join(warns)}")
    return "\n".join(lines)


def inspect_chart_aff(
    aff_path: Path,
    audio_path: Optional[Path] = None,
    *,
    rating: float = 10.5,
    strict_two_finger: bool = True,
) -> str:
    """Run Arcaea playability & ergonomics validation on any .aff chart (fast CPU check)."""
    from osuT5.osuT5.inference.aff_validator import validate_aff

    res = validate_aff(
        aff_path,
        audio_path=audio_path,
        target_rating=float(rating) if rating and float(rating) > 0 else None,
        strict_two_finger=bool(strict_two_finger),
    )
    m = res.metrics
    status = "✅ 可玩 (Playable)" if res.is_playable else f"❌ 發現 {len(res.hard_violations)} 項硬性問題"
    lines = [
        f"### 譜面健檢報告 — {status}",
        f"- **檔案**：`{aff_path.name}`",
        f"- **總物量 (Combo)**：`{m.total_combo}` ｜ **Tap**：`{m.tap_count}` ｜ **ArcTap**：`{m.arctap_count}` ｜ **Hold**：`{m.hold_count}` ｜ **實蛇**：`{m.solid_arc_count}`",
        f"- **有效打擊密度 (Attack NPS)**：`{m.attack_nps:.2f}/s` ｜ **高速 16 分佔比**：`{m.fast_attack_ratio:.2%}` ｜ **蛇時間覆蓋率**：`{m.arc_time_coverage:.2%}`",
        f"- **綜合分數 (Reward)**：`{res.total_reward:.3f}`",
    ]
    if res.hard_violations:
        lines.append("\n#### 硬性違規明細")
        for v in res.hard_violations[:12]:
            lines.append(f"- `{v.code}` @ `{v.time_ms / 1000.0:.2f}s`：{v.detail}")
    lines.append("\n#### 手感與讀譜指標")
    lines.append(
        f"- 蛇與 Tap 碰撞：`{m.arc_tap_collision_count}` ｜ ArcTap 蓋蛇尾：`{m.arctap_arc_overlap_count}` ｜ "
        f"蛇瞬移：`{m.arc_teleport_count}` ｜ 斷蛇微縫：`{m.arc_micro_gap_count}`"
    )
    lines.append(
        f"- 單手極限位移：`{m.one_hand_fast_jump_count}` ｜ 初見紅藍蛇不合：`{m.single_arc_sightread_mismatch_count}` ｜ "
        f"超長 Hold：`{m.overlong_hold_count}` ｜ 4K 疊鍵/階梯：`{m.fast_4k_jack_count}` / `{m.fast_4k_stair_count}`"
    )
    return "\n".join(lines)


def open_folder_in_os(folder_path: str) -> str:
    """Open the exported output directory in Windows Explorer, macOS Finder, or Linux file manager."""
    p = Path((folder_path or "").strip())
    if not p.exists():
        return f"找不到資料夾：{p}"
    target = p if p.is_dir() else p.parent
    system = platform.system().lower()
    try:
        if system == "windows":
            os.startfile(str(target))  # type: ignore[attr-defined]
        elif system == "darwin":
            subprocess.Popen(["open", str(target)])
        else:
            subprocess.Popen(["xdg-open", str(target)])
        return f"已開啟資料夾：`{target}`"
    except Exception as exc:
        return f"無法自動開啟資料夾（請手動前往 `{target}`）：{exc}"


def stop_active_process() -> str:
    """Terminate the currently running inference subprocess if one is active."""
    global _ACTIVE_PROC
    with _PROC_LOCK:
        proc = _ACTIVE_PROC
    if proc is None or proc.poll() is not None:
        return "目前沒有正在執行的任務。"
    try:
        proc.terminate()
        try:
            proc.wait(timeout=4.0)
        except subprocess.TimeoutExpired:
            proc.kill()
        return "⏹️ 已中止目前生譜任務，並釋放 GPU 顯存。"
    except Exception as exc:
        return f"中止任務時發生錯誤：{exc}"


def _stream_subprocess(cmd: list[str]) -> Iterator[tuple[str, Optional[int]]]:
    """Run subprocess with UTF-8 unbuffered streaming, yielding (accumulated_log, exit_code_or_None)."""
    global _ACTIVE_PROC
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"

    header = f"$ {' '.join(cmd)}\n{'-' * 60}\n"
    lines: list[str] = [header]
    yield "".join(lines), None

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        env=env,
    )
    with _PROC_LOCK:
        _ACTIVE_PROC = proc

    try:
        assert proc.stdout is not None
        last_yield = 0.0
        for raw_line in proc.stdout:
            lines.append(raw_line)
            now = time.monotonic()
            if (now - last_yield) >= 0.12 or len(lines) <= 8:
                yield "".join(lines[-250:]), None
                last_yield = now
        ret = proc.wait()
        lines.append(f"\n[Process exited with code {ret}]\n")
        yield "".join(lines[-250:]), ret
    finally:
        with _PROC_LOCK:
            if _ACTIVE_PROC is proc:
                _ACTIVE_PROC = None


def build_app():
    """Construct the Gradio Blocks application (compatible with Gradio 4, 5, and 6)."""
    import gradio as gr

    detected_ckpts = discover_checkpoints()
    default_ckpt = detected_ckpts[0] if detected_ckpts else ""

    def _resolve_ckpt(dropdown_val: str, custom_val: str) -> Path:
        raw = (custom_val or "").strip().strip('"').strip("'") or (dropdown_val or "").strip()
        if not raw:
            raise ValueError(
                "請選擇或填入 LoRA Checkpoint 路徑（例如 D:\\arccreate_ai_chart\\checkpoints\\checkpoint_3）。"
            )
        p = Path(raw).expanduser()
        if not _is_valid_lora_dir(p):
            raise FileNotFoundError(
                f"找不到有效的 LoRA checkpoint（需包含 lora/adapter_config.json 或 adapter_config.json）：{p}"
            )
        return p

    def _refresh_ckpts():
        cands = discover_checkpoints()
        val = cands[0] if cands else ""
        return gr.update(choices=cands, value=val), f"已重新掃描，共找到 {len(cands)} 個可用 LoRA checkpoint。"

    def _run_preview_plan(
        audio_file,
        audio_path_text,
        diff_label,
        rating,
        bpm,
        style,
        patterns_sel,
        pattern_strength,
        prompt,
        planner_backend,
        planner_model,
        planner_api_base,
        planner_4bit,
        target_combo,
    ):
        try:
            audio_p = resolve_input_file(audio_file, audio_path_text, label="音檔")
            if not (prompt or "").strip():
                yield "⚠️ 請先在「自然語言編排指令」輸入需求（例如：整首約 1800 combo，以連打為主，1分33秒至1分37秒有大量連打）。", ""
                return
            plan_tmp = DEFAULT_LOGS_ROOT / f"preview_plan_{int(time.time())}.json"
            DEFAULT_LOGS_ROOT.mkdir(parents=True, exist_ok=True)
            cmd = build_generation_command(
                python_exe=sys.executable,
                audio_path=audio_p,
                checkpoint_dir=None,
                output_dir=DEFAULT_OUTPUTS_ROOT / "_preview",
                log_path=DEFAULT_LOGS_ROOT / "_preview_rerank.json",
                diff_class=_resolve_diff_class(diff_label),
                rating=float(rating),
                bpm=bpm,
                style=style,
                patterns=_resolve_pattern_tags(patterns_sel),
                pattern_strength=float(pattern_strength),
                prompt=prompt,
                planner_backend=planner_backend,
                planner_model=planner_model,
                planner_api_base=planner_api_base,
                planner_4bit=bool(planner_4bit),
                save_plan_json=plan_tmp,
                plan_only=True,
                target_combo=target_combo,
            )
            plan_text = ""
            for log_txt, ret in _stream_subprocess(cmd):
                if ret == 0 and plan_tmp.is_file():
                    plan_text = plan_tmp.read_text(encoding="utf-8")
                yield log_txt, plan_text
        except Exception as exc:
            yield f"❌ 預覽失敗：{exc}", ""

    def _run_full_generation(
        ckpt_dropdown,
        ckpt_custom,
        audio_file,
        audio_path_text,
        output_name,
        diff_label,
        rating,
        bpm,
        auto_beat_phase,
        style,
        patterns_sel,
        pattern_strength,
        ref_aff_file,
        ref_aff_text,
        prompt,
        planner_backend,
        planner_model,
        planner_api_base,
        planner_4bit,
        use_edited_plan_json,
        edited_plan_json,
        target_combo,
        num_candidates,
        window_samples,
        adaptive_window_samples,
        closed_loop_combo,
        energy_guidance,
        max_hold_ms,
        enforce_two_finger,
        max_new_tokens,
        tap_bias,
        arc_bias,
        arctap_bias,
        dual_arc_bias,
        curve_arc_bias,
        seed,
    ):
        try:
            ckpt_p = _resolve_ckpt(ckpt_dropdown, ckpt_custom)
            audio_p = resolve_input_file(audio_file, audio_path_text, label="音檔")
            ref_p: Optional[Path] = None
            if (ref_aff_text or "").strip() or ref_aff_file:
                ref_p = resolve_input_file(ref_aff_file, ref_aff_text, label="參考 .aff")
                if ref_p.suffix.lower() != ".aff":
                    raise ValueError(f"參考譜面必須是 .aff 檔案：{ref_p}")

            diff_id = _resolve_diff_class(diff_label)
            safe_out = sanitize_output_name(output_name, str(audio_p))
            out_dir = DEFAULT_OUTPUTS_ROOT / safe_out
            log_path = DEFAULT_LOGS_ROOT / f"{safe_out}_rerank.json"
            plan_save_path = DEFAULT_LOGS_ROOT / f"{safe_out}_plan.json"
            DEFAULT_LOGS_ROOT.mkdir(parents=True, exist_ok=True)

            plan_in_path: Optional[Path] = None
            if use_edited_plan_json and (edited_plan_json or "").strip():
                json.loads(edited_plan_json)  # Validate JSON syntax before launching
                plan_in_path = DEFAULT_LOGS_ROOT / f"{safe_out}_edited_plan.json"
                plan_in_path.write_text(edited_plan_json, encoding="utf-8")

            cmd = build_generation_command(
                python_exe=sys.executable,
                audio_path=audio_p,
                checkpoint_dir=ckpt_p,
                output_dir=out_dir,
                log_path=log_path,
                diff_class=diff_id,
                rating=float(rating),
                bpm=bpm,
                auto_beat_phase=bool(auto_beat_phase),
                style=style,
                patterns=_resolve_pattern_tags(patterns_sel),
                pattern_strength=float(pattern_strength),
                reference_aff=ref_p,
                prompt=prompt,
                planner_backend=planner_backend,
                planner_model=planner_model,
                planner_api_base=planner_api_base,
                planner_4bit=bool(planner_4bit),
                plan_json_path=plan_in_path,
                save_plan_json=plan_save_path,
                plan_only=False,
                target_combo=target_combo,
                num_candidates=int(num_candidates),
                window_samples=int(window_samples),
                adaptive_window_samples=bool(adaptive_window_samples),
                closed_loop_combo=bool(closed_loop_combo),
                energy_guidance=bool(energy_guidance),
                max_hold_ms=int(max_hold_ms),
                enforce_two_finger=bool(enforce_two_finger),
                max_new_tokens=int(max_new_tokens),
                tap_bias=float(tap_bias),
                arc_bias=float(arc_bias),
                arctap_bias=float(arctap_bias),
                dual_arc_bias=float(dual_arc_bias),
                curve_arc_bias=float(curve_arc_bias),
                seed=int(seed),
            )

            summary = "⏳ 正在 RTX GPU 上生成譜面中..."
            aff_download = None
            out_folder_str = str(out_dir)
            last_audio_str = str(audio_p)
            last_aff_str = ""
            for log_txt, ret in _stream_subprocess(cmd):
                if ret == 0:
                    summary = parse_rerank_summary(log_path)
                    aff_cand = out_dir / f"{diff_id}.aff"
                    if aff_cand.is_file():
                        aff_download = str(aff_cand)
                        last_aff_str = str(aff_cand)
                elif ret is not None:
                    summary = f"❌ 生譜執行失敗（exit code={ret}），請檢查下方日誌。"
                yield log_txt, summary, aff_download, out_folder_str, last_audio_str, last_aff_str
        except Exception as exc:
            yield f"❌ 啟動失敗：{exc}", f"❌ 錯誤：{exc}", None, "", "", ""

    def _run_inpainting(
        ckpt_dropdown,
        ckpt_custom,
        audio_file,
        audio_path_text,
        base_aff_file,
        base_aff_text,
        inpaint_start,
        inpaint_end,
        inpaint_context_s,
        output_name,
        diff_label,
        rating,
        style,
        patterns_sel,
        pattern_strength,
        prompt,
        target_combo,
        window_samples,
        adaptive_window_samples,
        max_hold_ms,
        enforce_two_finger,
        seed,
    ):
        try:
            ckpt_p = _resolve_ckpt(ckpt_dropdown, ckpt_custom)
            audio_p = resolve_input_file(audio_file, audio_path_text, label="音檔")
            aff_p = resolve_input_file(base_aff_file, base_aff_text, label="原譜 .aff")
            if aff_p.suffix.lower() != ".aff":
                raise ValueError(f"原譜必須是 .aff 檔案：{aff_p}")
            if not (inpaint_start or "").strip() or not (inpaint_end or "").strip():
                raise ValueError("請同時填入開始時間（如 1:33）與結束時間（如 1:37）。")

            diff_id = _resolve_diff_class(diff_label)
            raw_out = (output_name or "").strip()
            if not raw_out:
                raw_out = f"{audio_p.stem}_inpaint_{int(time.time()) % 10000}"
            safe_out = sanitize_output_name(raw_out, str(audio_p))
            out_dir = DEFAULT_OUTPUTS_ROOT / safe_out
            log_path = DEFAULT_LOGS_ROOT / f"{safe_out}_inpaint_rerank.json"
            DEFAULT_LOGS_ROOT.mkdir(parents=True, exist_ok=True)

            cmd = build_inpaint_command(
                python_exe=sys.executable,
                audio_path=audio_p,
                inpaint_aff=aff_p,
                inpaint_start=inpaint_start,
                inpaint_end=inpaint_end,
                checkpoint_dir=ckpt_p,
                output_dir=out_dir,
                log_path=log_path,
                inpaint_context_s=float(inpaint_context_s),
                diff_class=diff_id,
                rating=float(rating),
                style=style,
                patterns=_resolve_pattern_tags(patterns_sel),
                pattern_strength=float(pattern_strength),
                prompt=prompt,
                planner_backend="rule",
                target_combo=target_combo,
                num_candidates=1,
                window_samples=int(window_samples),
                adaptive_window_samples=bool(adaptive_window_samples),
                max_hold_ms=int(max_hold_ms),
                enforce_two_finger=bool(enforce_two_finger),
                seed=int(seed),
            )

            summary = "⏳ 正在局部重繪指定時間區間（約 5–15 秒）..."
            aff_download = None
            out_folder_str = str(out_dir)
            new_aff_str = ""
            for log_txt, ret in _stream_subprocess(cmd):
                if ret == 0:
                    summary = parse_rerank_summary(log_path)
                    aff_cand = out_dir / f"{diff_id}.aff"
                    if aff_cand.is_file():
                        aff_download = str(aff_cand)
                        new_aff_str = str(aff_cand)
                elif ret is not None:
                    summary = f"❌ 局部重繪失敗（exit code={ret}），請檢查下方日誌。"
                yield log_txt, summary, aff_download, out_folder_str, new_aff_str
        except Exception as exc:
            yield f"❌ 啟動失敗：{exc}", f"❌ 錯誤：{exc}", None, "", ""

    def _run_inspector(aff_file, aff_path_text, audio_file, audio_path_text, rating, strict_2f):
        try:
            aff_p = resolve_input_file(aff_file, aff_path_text, label=".aff 譜面")
            aud_p: Optional[Path] = None
            if (audio_path_text or "").strip() or audio_file:
                aud_p = resolve_input_file(audio_file, audio_path_text, label="音檔")
            return inspect_chart_aff(aff_p, aud_p, rating=float(rating), strict_two_finger=bool(strict_2f))
        except Exception as exc:
            return f"❌ 健檢失敗：{exc}"

    blocks_kwargs: dict = {"title": "ArcCreate AI Chart Studio (Local GPU)"}
    blocks_sig = inspect.signature(gr.Blocks.__init__)
    if "theme" in blocks_sig.parameters:
        try:
            blocks_kwargs["theme"] = gr.themes.Soft()
        except Exception:
            pass

    with gr.Blocks(**blocks_kwargs) as demo:
        gr.Markdown(
            "# ArcCreate AI Chart Studio（本機 RTX GPU 生譜工作台）\n"
            f"{detect_gpu_banner()}"
        )

        # Shared Checkpoint Selector bar
        with gr.Row():
            ckpt_dropdown = gr.Dropdown(
                label="偵測到的 LoRA Checkpoint（自動掃描 checkpoints/）",
                choices=detected_ckpts,
                value=default_ckpt,
                allow_custom_value=True,
                scale=3,
            )
            ckpt_custom = gr.Textbox(
                label="或手動貼上 Checkpoint 資料夾路徑（留空則用左側下拉）",
                placeholder=r"例如 D:\arccreate_ai_chart\checkpoints\checkpoint_3",
                scale=3,
            )
            refresh_btn = gr.Button("🔄 重新掃描", scale=1)
        ckpt_status = gr.Markdown(
            "提示：把 Colab 訓練好的 `checkpoint_3/lora/` 與 `custom_checkpoint_0.pkl` 放到 `checkpoints/checkpoint_3/` 即可自動偵測。"
        )
        refresh_btn.click(_refresh_ckpts, outputs=[ckpt_dropdown, ckpt_status])

        last_gen_audio = gr.State("")
        last_gen_aff = gr.State("")
        last_inpaint_aff = gr.State("")

        with gr.Tabs():
            # ---------------- TAB 1: Full Chart Generation ----------------
            with gr.Tab("🎵 全曲生成 (Full Song)"):
                with gr.Row():
                    with gr.Column(scale=5):
                        audio_file = gr.File(
                            label="拖曳上傳音檔 (.ogg / .mp3 / .wav / .flac)",
                            file_types=[".ogg", ".mp3", ".wav", ".flac"],
                            type="filepath",
                        )
                        audio_path_text = gr.Textbox(
                            label="或直接貼上本機音檔路徑（優先使用，免複製大檔）",
                            placeholder=r"例如 D:\songs\cosmo.ogg",
                        )
                        with gr.Row():
                            output_name = gr.Textbox(
                                label="輸出資料夾名稱（留空自動用音檔名）",
                                placeholder="例如 cosmo_rtx5060",
                            )
                            diff_label = gr.Dropdown(
                                label="難度類別 (DIFF_CLASS)",
                                choices=[c[0] for c in DIFF_CLASS_CHOICES],
                                value=DIFF_CLASS_CHOICES[2][0],
                            )
                        with gr.Row():
                            rating = gr.Slider(
                                label="定數 (RATING)",
                                minimum=1.0,
                                maximum=12.5,
                                step=0.1,
                                value=10.8,
                            )
                            bpm = gr.Textbox(
                                label="BPM（留空自動偵測）",
                                placeholder="留空自動偵測，或填 184 / 222",
                            )
                            target_combo = gr.Textbox(
                                label="目標物量 TARGET_COMBO（閉環追蹤）",
                                placeholder="留空自動，或填 1800",
                            )
                        with gr.Row():
                            style = gr.Dropdown(
                                label="整體風格 (STYLE)",
                                choices=["balanced", "stream", "sky_ground", "arc_heavy", "custom"],
                                value="balanced",
                            )
                            pattern_strength = gr.Slider(
                                label="配置強度 (PATTERN_STRENGTH)",
                                minimum=0.2,
                                maximum=2.0,
                                step=0.1,
                                value=1.0,
                            )
                        patterns_sel = gr.CheckboxGroup(
                            label="指定配置標籤（可複選，免手動輸入）",
                            choices=[c[0] for c in PATTERN_CHOICES],
                            value=[],
                        )

                        with gr.Accordion("📝 自然語言分段導演 (Chart Director / Qwen)", open=True):
                            prompt = gr.Textbox(
                                label="自然語言指令（支援中文／英文、副歌主歌、分秒區間與總物量）",
                                placeholder="例如：整首約 1800 combo，以連打為主，1分33秒至1分37秒有大量連打",
                                lines=2,
                            )
                            gr.Examples(examples=[[ex] for ex in PROMPT_EXAMPLES], inputs=[prompt], label="快速填入範例")
                            with gr.Row():
                                planner_backend = gr.Dropdown(
                                    label="編排器後端 (8GB RTX 5060 推薦 rule 或 1.5B)",
                                    choices=["rule", "qwen", "openai_compat"],
                                    value="rule",
                                )
                                planner_model = gr.Dropdown(
                                    label="LLM 模型（選 qwen 或 openai_compat 時使用）",
                                    choices=PLANNER_MODEL_CHOICES,
                                    value="Qwen/Qwen2.5-1.5B-Instruct",
                                    allow_custom_value=True,
                                )
                            with gr.Row():
                                planner_api_base = gr.Textbox(
                                    label="OpenAI 相容 API 位址（Ollama 預設）",
                                    value="http://localhost:11434/v1",
                                )
                                planner_4bit = gr.Checkbox(label="Qwen 4-bit 量化 (需 bitsandbytes)", value=False)
                            preview_plan_btn = gr.Button("🔍 先預覽分段計畫 (Preview Plan Only，約 3 秒)")
                            edited_plan_json = gr.Textbox(
                                label="分段計畫 JSON（可預覽並直接手動微調時間與密度）",
                                lines=6,
                                placeholder="點擊上方「先預覽分段計畫」後會顯示自動偵測的副歌與排程 JSON...",
                            )
                            use_edited_plan_json = gr.Checkbox(
                                label="生成時直接套用上方編輯過的 JSON 排程（跳過重新呼叫 LLM）",
                                value=False,
                            )

                        with gr.Accordion("⚙️ 進階速度、參考風格與手感微調", open=False):
                            ref_aff_file = gr.File(
                                label="可選：參考譜面 .aff（模仿風格比例，勿傳音檔）",
                                file_types=[".aff"],
                                type="filepath",
                            )
                            ref_aff_text = gr.Textbox(label="或貼上參考 .aff 路徑", placeholder="")
                            with gr.Row():
                                num_candidates = gr.Slider(label="整曲候選數 (NUM_CANDIDATES)", minimum=1, maximum=4, step=1, value=1)
                                window_samples = gr.Slider(label="視窗重抽上限 (WINDOW_SAMPLES)", minimum=1, maximum=6, step=1, value=4)
                                max_new_tokens = gr.Slider(label="單視窗最大 Token (MAX_NEW_TOKENS)", minimum=800, maximum=2500, step=100, value=1600)
                            with gr.Row():
                                adaptive_window_samples = gr.Checkbox(label="自適應重抽提速 (推薦開啟)", value=True)
                                closed_loop_combo = gr.Checkbox(label="閉環物量追蹤 (推薦開啟)", value=True)
                                energy_guidance = gr.Checkbox(label="音訊能量配速", value=True)
                                auto_beat_phase = gr.Checkbox(label="自動首拍相位對齊", value=True)
                            with gr.Row():
                                max_hold_ms = gr.Number(label="Hold 上限 (ms)", value=6000, precision=0)
                                enforce_two_finger = gr.Checkbox(label="嚴格雙指限制", value=True)
                                seed = gr.Number(label="隨機種子 (Seed)", value=42, precision=0)
                            with gr.Row():
                                tap_bias = gr.Number(label="custom TAP_BIAS", value=0.25)
                                arc_bias = gr.Number(label="custom ARC_BIAS", value=-0.15)
                                arctap_bias = gr.Number(label="custom ARCTAP_BIAS", value=0.0)
                                dual_arc_bias = gr.Number(label="custom DUAL_ARC_BIAS", value=0.15)
                                curve_arc_bias = gr.Number(label="custom CURVE_ARC_BIAS", value=0.25)

                    with gr.Column(scale=5):
                        with gr.Row():
                            gen_btn = gr.Button("🚀 開始生成譜面 (Generate Chart)", variant="primary", scale=3)
                            stop_btn = gr.Button("⏹️ 停止任務", variant="stop", scale=1)
                        gen_summary = gr.Markdown("準備就緒。上傳音檔並點擊 **🚀 開始生成譜面**。")
                        with gr.Row():
                            gen_out_folder = gr.Textbox(label="輸出資料夾路徑", interactive=False, scale=3)
                            open_gen_folder_btn = gr.Button("📂 打開輸出資料夾", scale=1)
                        open_gen_msg = gr.Markdown("")
                        gen_aff_download = gr.File(label="下載生成的 .aff 譜面檔")
                        send_to_inpaint_btn = gr.Button("✂️ 把這張譜送到「局部重繪」分頁微調某幾秒")
                        gen_log = gr.Textbox(label="即時執行日誌 (Live Console)", lines=22, max_lines=30, interactive=False)

            # ---------------- TAB 2: Section Inpainting ----------------
            with gr.Tab("✂️ 局部重繪 (Section Inpainting · 5–15 秒)"):
                gr.Markdown(
                    "### 只改寫不滿意的那幾秒，完整保留整首其餘原譜（含 BPM 變速與 `noinput` 特效）\n"
                    "支援填寫秒數（`93`）、分秒（`1:33`）或中文（`1分33秒`）。"
                )
                with gr.Row():
                    with gr.Column(scale=5):
                        inp_audio_file = gr.File(
                            label="拖曳上傳音檔 (.ogg / .mp3 / .wav / .flac)",
                            file_types=[".ogg", ".mp3", ".wav", ".flac"],
                            type="filepath",
                        )
                        inp_audio_text = gr.Textbox(label="或貼上本機音檔路徑", placeholder=r"例如 D:\songs\cosmo.ogg")
                        inp_aff_file = gr.File(label="拖曳上傳要修改的原譜 .aff", file_types=[".aff"], type="filepath")
                        inp_aff_text = gr.Textbox(label="或貼上原譜 .aff 路徑", placeholder=r"例如 D:\arccreate_ai_chart\outputs\cosmo\2.aff")
                        with gr.Row():
                            inp_start = gr.Textbox(label="開始時間 (INPAINT_START)", placeholder="例如 1:33 或 93 或 1分33秒")
                            inp_end = gr.Textbox(label="結束時間 (INPAINT_END)", placeholder="例如 1:37 或 97 或 1分37秒")
                            inp_ctx_s = gr.Slider(label="前文銜接秒數", minimum=1.0, maximum=5.0, step=0.5, value=3.5)
                        with gr.Row():
                            inp_style = gr.Dropdown(
                                label="該區間風格",
                                choices=["stream", "balanced", "sky_ground", "arc_heavy"],
                                value="stream",
                            )
                            inp_rating = gr.Slider(label="定數 (RATING)", minimum=1.0, maximum=12.5, step=0.1, value=11.0)
                            inp_pat_strength = gr.Slider(label="配置強度", minimum=0.2, maximum=2.0, step=0.1, value=1.2)
                        inp_patterns = gr.CheckboxGroup(
                            label="該區間要塞入的配置（可複選）",
                            choices=[c[0] for c in PATTERN_CHOICES],
                            value=[PATTERN_CHOICES[3][0]],
                        )
                        inp_prompt = gr.Textbox(
                            label="可選：補充自然語言要求",
                            placeholder="例如：大量16分交互連打",
                        )
                        with gr.Row():
                            inp_target_combo = gr.Textbox(label="可選：該區間目標物量（或整首目標）", placeholder="留空自動")
                            inp_output_name = gr.Textbox(label="輸出資料夾名稱（留空自動加 _inpaint）", placeholder="")
                            inp_diff_label = gr.Dropdown(
                                label="輸出難度檔名",
                                choices=[c[0] for c in DIFF_CLASS_CHOICES],
                                value=DIFF_CLASS_CHOICES[2][0],
                            )
                        with gr.Row():
                            inp_win_samples = gr.Slider(label="重抽次數", minimum=1, maximum=6, step=1, value=4)
                            inp_adaptive = gr.Checkbox(label="自適應早停", value=True)
                            inp_max_hold = gr.Number(label="Hold 上限 (ms)", value=6000, precision=0)
                            inp_2f = gr.Checkbox(label="嚴格雙指限制", value=True)
                            inp_seed = gr.Number(label="Seed（換數字可抽不同版本）", value=42, precision=0)

                    with gr.Column(scale=5):
                        with gr.Row():
                            inp_btn = gr.Button("✨ 開始局部重繪 (Run Inpainting)", variant="primary", scale=3)
                            inp_stop_btn = gr.Button("⏹️ 停止任務", variant="stop", scale=1)
                        inp_summary = gr.Markdown("填好原譜與開始／結束時間後點擊 **✨ 開始局部重繪**。")
                        with gr.Row():
                            inp_out_folder = gr.Textbox(label="輸出資料夾路徑", interactive=False, scale=3)
                            open_inp_folder_btn = gr.Button("📂 打開輸出資料夾", scale=1)
                        open_inp_msg = gr.Markdown("")
                        inp_aff_download = gr.File(label="下載重繪後的 .aff 譜面檔")
                        chain_inp_btn = gr.Button("🔄 把這次結果設為「原譜」繼續改下一段")
                        inp_log = gr.Textbox(label="即時執行日誌", lines=20, max_lines=28, interactive=False)

            # ---------------- TAB 3: Playability Inspector ----------------
            with gr.Tab("🩺 譜面健檢 (Playability Inspector)"):
                gr.Markdown("上傳任意 `.aff` 譜面（免 GPU，0.5 秒完成），快速檢查總物量、雙指可玩性、紅藍蛇與手感指標。")
                with gr.Row():
                    with gr.Column(scale=4):
                        chk_aff_file = gr.File(label="拖曳上傳 .aff 譜面", file_types=[".aff"], type="filepath")
                        chk_aff_text = gr.Textbox(label="或貼上 .aff 路徑")
                        chk_audio_file = gr.File(label="可選：搭配音檔檢查踩音對齊", file_types=[".ogg", ".mp3", ".wav", ".flac"], type="filepath")
                        chk_audio_text = gr.Textbox(label="或貼上音檔路徑")
                        with gr.Row():
                            chk_rating = gr.Slider(label="參考定數", minimum=1.0, maximum=12.5, step=0.1, value=10.5)
                            chk_2f = gr.Checkbox(label="嚴格雙指檢查", value=True)
                        chk_btn = gr.Button("🩺 開始健檢", variant="primary")
                    with gr.Column(scale=6):
                        chk_report = gr.Markdown("上傳 `.aff` 後點擊 **🩺 開始健檢**。")

        # Wire events
        preview_plan_btn.click(
            _run_preview_plan,
            inputs=[
                audio_file, audio_path_text, diff_label, rating, bpm, style,
                patterns_sel, pattern_strength, prompt, planner_backend,
                planner_model, planner_api_base, planner_4bit, target_combo,
            ],
            outputs=[gen_log, edited_plan_json],
        )

        gen_btn.click(
            _run_full_generation,
            inputs=[
                ckpt_dropdown, ckpt_custom, audio_file, audio_path_text, output_name,
                diff_label, rating, bpm, auto_beat_phase, style, patterns_sel,
                pattern_strength, ref_aff_file, ref_aff_text, prompt, planner_backend,
                planner_model, planner_api_base, planner_4bit, use_edited_plan_json,
                edited_plan_json, target_combo, num_candidates, window_samples,
                adaptive_window_samples, closed_loop_combo, energy_guidance,
                max_hold_ms, enforce_two_finger, max_new_tokens, tap_bias, arc_bias,
                arctap_bias, dual_arc_bias, curve_arc_bias, seed,
            ],
            outputs=[gen_log, gen_summary, gen_aff_download, gen_out_folder, last_gen_audio, last_gen_aff],
        )

        stop_btn.click(stop_active_process, outputs=[open_gen_msg])
        open_gen_folder_btn.click(open_folder_in_os, inputs=[gen_out_folder], outputs=[open_gen_msg])

        send_to_inpaint_btn.click(
            lambda aud, aff: (
                aud,
                aff,
                f"已帶入音檔與原譜至「✂️ 局部重繪」分頁：`{aff}`" if aff else "請先生成一張譜面再點此按鈕。",
            ),
            inputs=[last_gen_audio, last_gen_aff],
            outputs=[inp_audio_text, inp_aff_text, open_gen_msg],
        )

        inp_btn.click(
            _run_inpainting,
            inputs=[
                ckpt_dropdown, ckpt_custom, inp_audio_file, inp_audio_text,
                inp_aff_file, inp_aff_text, inp_start, inp_end, inp_ctx_s,
                inp_output_name, inp_diff_label, inp_rating, inp_style,
                inp_patterns, inp_pat_strength, inp_prompt, inp_target_combo,
                inp_win_samples, inp_adaptive, inp_max_hold, inp_2f, inp_seed,
            ],
            outputs=[inp_log, inp_summary, inp_aff_download, inp_out_folder, last_inpaint_aff],
        )
        inp_stop_btn.click(stop_active_process, outputs=[open_inp_msg])
        open_inp_folder_btn.click(open_folder_in_os, inputs=[inp_out_folder], outputs=[open_inp_msg])
        chain_inp_btn.click(
            lambda new_aff: (
                new_aff,
                f"已將 `{new_aff}` 設為下一次局部重繪的原譜基底！" if new_aff else "請先完成一次局部重繪。",
            ),
            inputs=[last_inpaint_aff],
            outputs=[inp_aff_text, open_inp_msg],
        )

        chk_btn.click(
            _run_inspector,
            inputs=[chk_aff_file, chk_aff_text, chk_audio_file, chk_audio_text, chk_rating, chk_2f],
            outputs=[chk_report],
        )

    return demo


def main() -> None:
    ap = argparse.ArgumentParser(description="Launch ArcCreate AI Chart Studio local Gradio Web UI.")
    ap.add_argument("--host", type=str, default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--no-browser", action="store_true", help="Do not auto-open browser window on startup.")
    ap.add_argument("--share", action="store_true", help="Create a temporary public Gradio share link.")
    args = ap.parse_args()

    try:
        import gradio as gr  # noqa: F401
    except ImportError as exc:
        raise SystemExit(
            "Gradio is not installed in this Python environment.\n"
            "Install it with: pip install gradio>=4.40.0"
        ) from exc

    demo = build_app()
    demo.queue()
    launch_kwargs: dict = {
        "server_name": args.host,
        "server_port": int(args.port),
        "inbrowser": not args.no_browser,
        "share": bool(args.share),
    }
    launch_sig = inspect.signature(demo.launch)
    if "theme" in launch_sig.parameters and "theme" not in inspect.signature(type(demo).__init__).parameters:
        try:
            import gradio as gr

            launch_kwargs["theme"] = gr.themes.Soft()
        except Exception:
            pass
    demo.launch(**launch_kwargs)


if __name__ == "__main__":
    main()
