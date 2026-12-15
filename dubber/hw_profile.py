"""Automatic GPU / VRAM / Driver & CPU Hardware Profiler (`dubber/hw_profile.py`).

Detects:
- Active NVIDIA CUDA GPUs and classifies VRAM into optimal performance tiers:
    * `nvidia_high` (>= 10.5 GB VRAM): OmniVoice batch=6, Whisper fp16, NLLB fp16 batch=32
    * `nvidia_mid`  (5.0 - 10.4 GB VRAM, e.g. RTX 3050 6GB/8GB): OmniVoice batch=3..4, Whisper int8_float16, NLLB fp16 batch=16
    * `nvidia_low`  (< 5.0 GB VRAM, e.g. GTX 1060 3GB): OmniVoice batch=1 + CPU audio_tokenizer, Whisper int8, NLLB fp16 batch=8
- Physical NVIDIA GPUs whose driver is too old for bundled CUDA 12.6 (< 560.94) so the UI can warn
  the user immediately instead of silently running 10x slower on CPU!
- AMD / Intel GPUs for hardware video decoding/encoding (`d3d11va`, `h264_amf`, `h264_qsv`).
- Optimal worker thread counts for multi-threaded subtitle erasure (`Blurrer`) and CPU inference.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
import re
import subprocess
import sys
import time
from typing import Callable

CREATE_NO_WINDOW = 0x08000000 if hasattr(subprocess, "STARTUPINFO") else 0
MIN_CUDA126_DRIVER = 560.94


@dataclass
class HardwareProfile:
    tier: str                    # "nvidia_high" | "nvidia_mid" | "nvidia_low" | "amd_gpu" | "intel_gpu" | "cpu"
    vendor: str                  # "nvidia" | "amd" | "intel" | "cpu"
    gpu_name: str                # Display GPU name
    vram_gb: float               # Dedicated VRAM in GiB (0.0 if unknown/CPU)
    cuda_available: bool         # True if torch.cuda.is_available() succeeded
    compute_major: int           # CUDA sm major (e.g. 8 for RTX 30xx Ampere, 6 for GTX 10xx Pascal)
    driver_version: str          # NVIDIA driver string if detected (e.g. "566.14")
    driver_outdated: bool        # True if physical NVIDIA GPU exists on PC but CUDA failed to init!
    driver_warning: str          # Actionable Vietnamese message when driver_outdated is True
    # Auto-tuned AI & video parameters
    omni_batch_size: int         # Initial safe batch gear (managed live by AutoPacingGovernor)
    omni_tokenizer_cpu: bool     # Offload audio_tokenizer to CPU on <5GB GPUs
    whisper_compute: str         # "float16" | "int8_float16" | "int8"
    whisper_beam: int            # Beam size (3 = fast & accurate)
    nllb_batch_size: int         # NLLB-200 batch size
    ffmpeg_hwaccel: str          # "cuda" | "d3d11va" | ""
    blur_workers: int            # Parallel OpenCV threads for subtitle strip inpainting
    cpu_threads: int             # Optimal physical-core thread count for CPU torch/whisper
    badge_text: str              # Short human-readable badge for GUI status bar
    ocr_workers: int = 2         # Parallel RapidOCR worker pool size (scales up on Xeon / multi-core CPUs)
    cpu_single_score: float = 1.0  # Real single-core micro-benchmark score (~1.0 = modern Core i5)
    low_cpu_mode: bool = False   # True on <=6-thread or low-clock CPUs (activates 4-Core CPU Shield)

    @property
    def has_cuda(self) -> bool:
        return bool(self.cuda_available)

    @property
    def gpu_vendor(self) -> str:
        return self.vendor


_CACHED_PROFILE: HardwareProfile | None = None
_CACHED_FAST_UI_PROFILE: HardwareProfile | None = None
_CACHED_CPU_BENCH: tuple[float, int, int, int] | None = None
_TORCH_OPT_APPLIED: bool = False


def query_live_vram_gb() -> tuple[float, float]:
    """Return `(free_vram_gb, total_vram_gb)` in real time so Chrome/games/OS usage is accounted for."""
    try:
        import torch
        if torch.cuda.is_available():
            free_b, total_b = torch.cuda.mem_get_info(0)
            return round(free_b / (1024 ** 3), 2), round(total_b / (1024 ** 3), 2)
    except Exception:
        pass
    return 0.0, 0.0


def _benchmark_cpu_topology() -> tuple[float, int, int, int]:
    """Run a fast (~12ms) real single-core memory+math micro-benchmark once per process and compute
    `(single_core_score, cpu_threads, ocr_workers, blur_workers)` tailored to any chip (Core i / Ryzen / Xeon)."""
    global _CACHED_CPU_BENCH
    if _CACHED_CPU_BENCH is not None:
        return _CACHED_CPU_BENCH

    logical = os.cpu_count() or 4
    phys_est = max(2, logical // 2) if logical >= 6 else max(2, logical)

    score = 1.0
    try:
        import numpy as np
        arr = np.linspace(0.1, 2.0, 96_000, dtype=np.float32).reshape(300, 320)
        t0 = time.perf_counter()
        for _ in range(8):
            arr = arr * 0.9999 + 0.0001
            _ = float(arr.sum())
        dt = max(1e-4, time.perf_counter() - t0)
        # ~2.2ms on modern 4.4 GHz Core i5/Ryzen 5 => score ~1.0; ~4.2ms on 2.3 GHz Xeon => score ~0.52
        score = round(float(np.clip(0.0022 / dt, 0.35, 2.2)), 2)
    except Exception:
        score = 1.0

    cpu_threads = max(2, min(12, phys_est))
    # Reserve at least 1 logical thread on <=6-thread chips (4C/4T, 6C/6T) so OS UI & GPU feeder never starve!
    if logical <= 4:
        cpu_threads = max(2, logical - 1)
    elif logical <= 6:
        cpu_threads = min(cpu_threads, logical - 1)

    # Many-core CPUs (especially lower-clock Xeons / Ryzen 9) gain massive speedup from parallel OCR workers,
    # whereas 4-core CPUs must avoid worker oversubscription!
    if logical >= 16:
        ocr_workers = 4 if score < 0.85 else 3
    elif logical >= 8:
        ocr_workers = 3 if score < 0.85 else 2
    elif logical >= 6:
        ocr_workers = 2
    else:
        ocr_workers = 1

    if logical <= 4:
        blur_workers = 2
    elif logical <= 6:
        blur_workers = min(3, max(2, logical - 2))
    else:
        blur_workers = max(2, min(10, phys_est if logical >= 8 else max(2, logical - 1)))
    _CACHED_CPU_BENCH = (score, cpu_threads, ocr_workers, blur_workers)
    return _CACHED_CPU_BENCH


class AutoPacingGovernor:
    """Closed-Loop Real-Time Auto-Pacing Governor ('Hộp Số Tự Động Thời Gian Thực').

    Instead of relying on static GPU name tables, measures actual per-unit latency (`sec / audio_sec`)
    and live free OS VRAM after every batch:
      - Upshifts smoothly when VRAM headroom is comfortable and throughput scales.
      - Downshifts in <0.1s the instant latency per unit spikes (detecting Windows WDDM Shared RAM
        spill over PCIe, thermal throttling, or background GPU load) so no card ever bogs down!
    """

    def __init__(
        self,
        prof: HardwareProfile | None = None,
        use_gpu: bool = True,
        dml_mode: bool = False,
        log: Callable[[str], None] | None = None,
    ):
        self.prof = prof or get_hw_profile()
        self.log = log
        self.cuda_mode = bool(use_gpu and self.prof.cuda_available and not dml_mode)
        self.dml_mode = bool(use_gpu and dml_mode)
        self.gpu_mode = self.cuda_mode or self.dml_mode
        free_gb, _ = query_live_vram_gb() if self.cuda_mode else (self.prof.vram_gb if self.dml_mode else 0.0, self.prof.vram_gb)

        if self.dml_mode:
            if self.prof.vram_gb >= 7.5:
                self.current_gear = 1
                self.max_gear = 3
            elif self.prof.vram_gb >= 5.0:
                # Start at gear=1 to record true single-item baseline, then auto-upshift to gear=2 on 6GB+ GPUs!
                self.current_gear = 1
                self.max_gear = 2
            else:
                self.current_gear = 1
                self.max_gear = 1
        elif not self.cuda_mode or self.prof.compute_major < 7 or free_gb < 3.6:
            self.current_gear = 1
            self.max_gear = 1
        elif free_gb < 6.5:
            self.current_gear = 2
            self.max_gear = 3
        else:
            self.current_gear = 2
            self.max_gear = 4

        self.best_unit_latency: float | None = None
        self.good_streak: int = 0
        self._logged_shift: bool = False

    def pick_next_batch(self, sorted_items: list[dict], start_idx: int) -> list[dict]:
        """Select the next homogeneous-length slice starting at `start_idx` within safe VRAM token budget."""
        if start_idx >= len(sorted_items):
            return []
        if self.current_gear <= 1 or not self.gpu_mode:
            return [sorted_items[start_idx]]

        free_gb, _ = query_live_vram_gb() if self.cuda_mode else (self.prof.vram_gb * 0.75, self.prof.vram_gb)
        if 0 < free_gb < 2.2:
            self.current_gear = 1
            return [sorted_items[start_idx]]

        # Dynamic padded-audio-seconds ceiling scaled strictly by LIVE free VRAM (prevents WDDM sysmem spill!)
        max_padded_sec = min(18.0, max(5.5, (free_gb - 1.2) * 2.4)) if free_gb > 0 else 8.0
        first_dur = float(sorted_items[start_idx].get("est_dur", 2.5))
        if first_dur >= 6.2 and free_gb < 8.5:
            return [sorted_items[start_idx]]

        chosen = [sorted_items[start_idx]]
        max_d = first_dur
        limit_k = min(self.current_gear, len(sorted_items) - start_idx)

        for offset in range(1, limit_k):
            cand = sorted_items[start_idx + offset]
            cdur = float(cand.get("est_dur", 2.5))
            # Never mix a short sentence with one > 1.55x longer in the same batch (zero padding waste!)
            if cdur > max(first_dur * 1.55, first_dur + 1.4):
                break
            new_max = max(max_d, cdur)
            if (len(chosen) + 1) * new_max > max_padded_sec:
                break
            chosen.append(cand)
            max_d = new_max
        return chosen

    def record_step(self, batch_len: int, total_audio_sec: float, elapsed_sec: float) -> None:
        if not self.gpu_mode or self.max_gear <= 1:
            return
        work = max(0.4, float(total_audio_sec))
        unit_lat = float(elapsed_sec) / work
        free_gb, _ = query_live_vram_gb() if self.cuda_mode else (self.prof.vram_gb * 0.75, self.prof.vram_gb)

        if self.best_unit_latency is None:
            self.best_unit_latency = unit_lat
        else:
            self.best_unit_latency = min(self.best_unit_latency, unit_lat * 0.98 + self.best_unit_latency * 0.02)

        # Instant downshift if WDDM Shared GPU RAM spill or thermal contention raises per-second latency!
        if (0 < free_gb < 1.45) or (batch_len > 1 and unit_lat > self.best_unit_latency * 1.38):
            if self.current_gear > 1:
                self.current_gear -= 1
                self.good_streak = 0
                try:
                    import torch
                    torch.cuda.empty_cache()
                except Exception:
                    pass
                if self.log and not self._logged_shift:
                    self._logged_shift = True
                    self.log(
                        f"  ⚙ Hộp số tự động: phát hiện tải VRAM cao ➜ tự cân chỉnh sang lô {self.current_gear} câu (chống tràn RAM chia sẻ)."
                    )
            return

        # Smooth upshift when GPU has >= 2.8 GB free headroom and latency stays crisp
        if free_gb >= 2.8 and unit_lat <= self.best_unit_latency * 1.10:
            self.good_streak += 1
            if self.good_streak >= 2 and self.current_gear < self.max_gear:
                self.current_gear += 1
                self.good_streak = 0
        else:
            self.good_streak = 0

    def on_oom(self) -> None:
        self.max_gear = max(1, self.current_gear - 1)
        self.current_gear = max(1, self.current_gear // 2)
        self.good_streak = 0
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def _probe_nvidia_smi() -> tuple[str, str, float]:
    """Query `nvidia-smi` for `(gpu_name, driver_version, vram_gb)` even when PyTorch CUDA fails."""
    try:
        p = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader,nounits"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=3,
            creationflags=CREATE_NO_WINDOW,
        )
        if p.returncode == 0:
            line = p.stdout.decode("utf-8", errors="ignore").strip().splitlines()[0]
            parts = [x.strip() for x in line.split(",")]
            if len(parts) >= 3:
                vram_mb = float(re.findall(r"[\d.]+", parts[2])[0]) if re.findall(r"[\d.]+", parts[2]) else 0.0
                return parts[0], parts[1], round(vram_mb / 1024.0, 2)
    except Exception:
        pass
    return "", "", 0.0


def _probe_windows_display_adapters() -> list[tuple[str, float]]:
    """Fast (~20ms) Windows Registry lookup of installed GPU adapters `(name, vram_gb)` (64-bit qwMemorySize aware)."""
    if sys.platform != "win32":
        return []
    adapters: list[tuple[str, float]] = []
    seen_names: set[str] = set()
    try:
        import struct
        import winreg
        cls_key = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, cls_key) as root:
            idx = 0
            while True:
                try:
                    sub_name = winreg.EnumKey(root, idx)
                    idx += 1
                except OSError:
                    break
                if not sub_name.isdigit():
                    continue
                try:
                    with winreg.OpenKey(root, sub_name) as sk:
                        desc, _ = winreg.QueryValueEx(sk, "DriverDesc")
                        desc_s = str(desc).strip()
                        if not desc_s or "basic" in desc_s.lower() or desc_s in seen_names:
                            continue
                        vram_b = 0
                        for vn in ("HardwareInformation.qwMemorySize", "HardwareInformation.MemorySize"):
                            try:
                                val, _ = winreg.QueryValueEx(sk, vn)
                                if isinstance(val, int) and val > 0:
                                    vram_b = val
                                    break
                                if isinstance(val, (bytes, bytearray)):
                                    if len(val) >= 8:
                                        vram_b = struct.unpack("<Q", val[:8])[0]
                                    elif len(val) >= 4:
                                        vram_b = struct.unpack("<I", val[:4])[0]
                                    if vram_b > 0:
                                        break
                            except OSError:
                                pass
                        seen_names.add(desc_s)
                        adapters.append((desc_s, round(vram_b / (1024.0 ** 3), 2) if vram_b > 0 else 0.0))
                except OSError:
                    continue
    except Exception:
        pass
    return adapters


def apply_torch_cuda_optimizations() -> None:
    """Enable TensorFloat-32 (TF32), SDPA FlashAttention & cuDNN autotuner on NVIDIA CUDA GPUs."""
    global _TORCH_OPT_APPLIED
    if _TORCH_OPT_APPLIED:
        return
    try:
        import torch
        if torch.cuda.is_available():
            major, _ = torch.cuda.get_device_capability(0)
            torch.backends.cudnn.benchmark = True
            if hasattr(torch.backends.cuda, "enable_flash_sdp"):
                torch.backends.cuda.enable_flash_sdp(True)
                torch.backends.cuda.enable_mem_efficient_sdp(True)
            if major >= 8:
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
                if hasattr(torch, "set_float32_matmul_precision"):
                    torch.set_float32_matmul_precision("high")
            _TORCH_OPT_APPLIED = True
    except Exception:
        pass


def configure_cpu_threads(profile: HardwareProfile | None = None) -> None:
    """Set PyTorch CPU thread count to physical core count to prevent hyper-threading contention."""
    prof = profile or get_hw_profile()
    try:
        import torch
        torch.set_num_threads(prof.cpu_threads)
    except Exception:
        pass


def get_fast_ui_profile() -> HardwareProfile:
    """Instant (~10ms) zero-PyTorch / zero-subprocess GPU & CPU profile from Windows Registry for sub-second UI launch!
    Full CUDA/driver verification runs asynchronously in the background once MainWindow is visible."""
    global _CACHED_FAST_UI_PROFILE
    if _CACHED_PROFILE is not None:
        return _CACHED_PROFILE
    if _CACHED_FAST_UI_PROFILE is not None:
        return _CACHED_FAST_UI_PROFILE

    logical = os.cpu_count() or 4
    phys_est = max(2, logical // 2) if logical >= 6 else max(2, logical)
    cpu_threads = max(2, logical - 1) if logical <= 6 else max(2, min(12, phys_est))
    is_low_cpu = bool(logical <= 6)
    ocr_workers = 3 if logical >= 16 else (2 if logical >= 6 else 1)
    blur_workers = 2 if logical <= 4 else min(8, max(2, phys_est))

    adapters = _probe_windows_display_adapters()
    nv_pair = next(((a, v) for a, v in adapters if any(k in a.lower() for k in ("nvidia", "geforce", "rtx", "gtx"))), ("", 0.0))
    amd_candidates = [(a, v) for a, v in adapters if "amd" in a.lower() or "radeon" in a.lower()]
    amd_candidates.sort(key=lambda av: ("rx " in av[0].lower(), av[1]), reverse=True)
    amd_pair = amd_candidates[0] if amd_candidates else ("", 0.0)
    intel_candidates = [(a, v) for a, v in adapters if any(k in a.lower() for k in ("intel", "arc", "iris"))]
    intel_candidates.sort(key=lambda av: ("arc" in av[0].lower(), av[1]), reverse=True)
    intel_pair = intel_candidates[0] if intel_candidates else ("", 0.0)

    if nv_pair[0]:
        gname, vram = nv_pair
        if vram >= 10.5:
            tier, tier_lbl = "nvidia_high", "Tự thích ứng Turbo (High-VRAM)"
        elif vram >= 5.5:
            tier, tier_lbl = "nvidia_mid", "Tự thích ứng Turbo (Mid-VRAM)"
        else:
            tier, tier_lbl = "nvidia_low", "Tiết kiệm VRAM"
        v_tag = f"{vram:.1f} GB · " if vram > 0 else ""
        prof = HardwareProfile(
            tier=tier, vendor="nvidia", gpu_name=gname, vram_gb=vram, cuda_available=True,
            compute_major=7, driver_version="", driver_outdated=False, driver_warning="",
            omni_batch_size=1, omni_tokenizer_cpu=(vram < 5.5), whisper_compute="int8", whisper_beam=3,
            nllb_batch_size=12, ffmpeg_hwaccel="cuda", blur_workers=blur_workers, cpu_threads=cpu_threads,
            badge_text=f"⚡ GPU: {gname} ({v_tag}{tier_lbl})",
            ocr_workers=ocr_workers, cpu_single_score=1.0, low_cpu_mode=is_low_cpu,
        )
    elif amd_pair[0]:
        gname, vram = amd_pair
        v_tag = f"{vram:.1f} GB · " if vram > 0 else ""
        prof = HardwareProfile(
            tier="amd_gpu", vendor="amd", gpu_name=gname, vram_gb=vram, cuda_available=False,
            compute_major=0, driver_version="", driver_outdated=False, driver_warning="",
            omni_batch_size=1, omni_tokenizer_cpu=True, whisper_compute="int8", whisper_beam=3,
            nllb_batch_size=6, ffmpeg_hwaccel="d3d11va", blur_workers=blur_workers, cpu_threads=cpu_threads,
            badge_text=f"⚡ GPU: {gname} ({v_tag}Direct3D11 + DirectML + AMF)",
            ocr_workers=ocr_workers, cpu_single_score=1.0, low_cpu_mode=is_low_cpu,
        )
    elif intel_pair[0]:
        gname, vram = intel_pair
        v_tag = f"{vram:.1f} GB · " if vram > 0 else ""
        prof = HardwareProfile(
            tier="intel_gpu", vendor="intel", gpu_name=gname, vram_gb=vram, cuda_available=False,
            compute_major=0, driver_version="", driver_outdated=False, driver_warning="",
            omni_batch_size=1, omni_tokenizer_cpu=True, whisper_compute="int8", whisper_beam=3,
            nllb_batch_size=6, ffmpeg_hwaccel="d3d11va", blur_workers=blur_workers, cpu_threads=cpu_threads,
            badge_text=f"⚡ GPU: {gname} ({v_tag}Direct3D11 + DirectML + QSV)",
            ocr_workers=ocr_workers, cpu_single_score=1.0, low_cpu_mode=is_low_cpu,
        )
    else:
        cpu_shield_tag = " · Bảo vệ Chip" if is_low_cpu else ""
        prof = HardwareProfile(
            tier="cpu", vendor="cpu", gpu_name="CPU Mode", vram_gb=0.0, cuda_available=False,
            compute_major=0, driver_version="", driver_outdated=False, driver_warning="",
            omni_batch_size=1, omni_tokenizer_cpu=True, whisper_compute="int8", whisper_beam=1 if is_low_cpu else 3,
            nllb_batch_size=4, ffmpeg_hwaccel="", blur_workers=blur_workers, cpu_threads=cpu_threads,
            badge_text=f"💻 Chế độ CPU ({cpu_threads}/{logical} luồng{cpu_shield_tag})",
            ocr_workers=ocr_workers, cpu_single_score=1.0, low_cpu_mode=is_low_cpu,
        )

    _CACHED_FAST_UI_PROFILE = prof
    return prof


def get_hw_profile(force_refresh: bool = False) -> HardwareProfile:
    """Detect and return cached `HardwareProfile` for the current machine."""
    global _CACHED_PROFILE
    if _CACHED_PROFILE is not None and not force_refresh:
        return _CACHED_PROFILE

    try:
        import dubber as _pkg
        _pkg.ensure_runtime_hooks()
    except Exception:
        pass

    logical_cpus = os.cpu_count() or 4
    cpu_score, cpu_threads, ocr_workers, blur_workers = _benchmark_cpu_topology()
    is_low_cpu = bool(logical_cpus <= 6 or (logical_cpus <= 8 and cpu_score < 0.72))

    smi_name, smi_drv, smi_vram = _probe_nvidia_smi()

    cuda_ok = False
    torch_gpu_name = ""
    torch_vram_gb = 0.0
    comp_major = 0
    try:
        import torch
        cuda_ok = bool(torch.cuda.is_available())
        if cuda_ok:
            props = torch.cuda.get_device_properties(0)
            torch_gpu_name = props.name
            torch_vram_gb = round(props.total_memory / (1024 ** 3), 2)
            comp_major = int(props.major)
            apply_torch_cuda_optimizations()
    except Exception:
        cuda_ok = False

    if cuda_ok:
        vram = torch_vram_gb or smi_vram
        gname = torch_gpu_name or smi_name or "NVIDIA CUDA GPU"
        if vram >= 10.5:
            tier = "nvidia_high"
            omni_bs = 3 if comp_major >= 7 else 1
            omni_tok_cpu = False
            w_comp = "int8_float16" if comp_major >= 7 else "int8"
            nllb_bs = 24
            tier_lbl = "Tự thích ứng Turbo (High-VRAM)"
        elif vram >= 5.5:
            tier = "nvidia_mid"
            omni_bs = 2 if comp_major >= 7 else 1
            omni_tok_cpu = False
            w_comp = "int8_float16" if comp_major >= 7 else "int8"
            nllb_bs = 16
            tier_lbl = "Tự thích ứng Turbo (Mid-VRAM)"
        else:
            tier = "nvidia_low"
            omni_bs = 1
            omni_tok_cpu = True
            w_comp = "int8"
            nllb_bs = 8
            tier_lbl = "Tiết kiệm VRAM"

        prof = HardwareProfile(
            tier=tier,
            vendor="nvidia",
            gpu_name=gname,
            vram_gb=vram,
            cuda_available=True,
            compute_major=comp_major,
            driver_version=smi_drv,
            driver_outdated=False,
            driver_warning="",
            omni_batch_size=omni_bs,
            omni_tokenizer_cpu=omni_tok_cpu,
            whisper_compute=w_comp,
            whisper_beam=3,
            nllb_batch_size=nllb_bs,
            ffmpeg_hwaccel="cuda",
            blur_workers=blur_workers,
            cpu_threads=cpu_threads,
            badge_text=f"⚡ GPU: {gname} ({vram:.1f} GB · {tier_lbl})",
            ocr_workers=ocr_workers,
            cpu_single_score=cpu_score,
            low_cpu_mode=is_low_cpu,
        )
        _CACHED_PROFILE = prof
        return prof

    # CUDA is NOT active -> inspect whether a physical NVIDIA / AMD / Intel GPU exists!
    adapters = _probe_windows_display_adapters()
    nv_pair = next(((a, v) for a, v in adapters if any(k in a.lower() for k in ("nvidia", "geforce", "rtx", "gtx"))), ("", 0.0))
    # Prefer discrete Radeon RX over integrated Radeon Graphics if both exist on Ryzen desktop/laptop
    amd_candidates = [(a, v) for a, v in adapters if "amd" in a.lower() or "radeon" in a.lower()]
    amd_candidates.sort(key=lambda av: ("rx " in av[0].lower(), av[1]), reverse=True)
    amd_pair = amd_candidates[0] if amd_candidates else ("", 0.0)
    intel_candidates = [(a, v) for a, v in adapters if any(k in a.lower() for k in ("intel", "arc", "iris"))]
    intel_candidates.sort(key=lambda av: ("arc" in av[0].lower(), av[1]), reverse=True)
    intel_pair = intel_candidates[0] if intel_candidates else ("", 0.0)

    nv_adapter = smi_name or nv_pair[0]
    amd_adapter, amd_vram = amd_pair
    intel_adapter, intel_vram = intel_pair

    if nv_adapter:
        drv_num = 0.0
        if smi_drv:
            m = re.findall(r"\d+(?:\.\d+)?", smi_drv)
            if m:
                drv_num = float(m[0])
        drv_info = f" (Driver hiện tại: {smi_drv})" if smi_drv else ""
        if 0 < drv_num < MIN_CUDA126_DRIVER:
            warn = (
                f"⚠ Phát hiện card {nv_adapter}{drv_info} nhưng Driver NVIDIA quá cũ (cần >= {MIN_CUDA126_DRIVER}) "
                f"nên CUDA 12.6 không thể kích hoạt! Ứng dụng đang phải chạy bằng CPU (chậm hơn 8–10 lần). "
                f"Hãy cập nhật NVIDIA Driver mới nhất để mở khóa toàn bộ tốc độ card rời!"
            )
        else:
            warn = (
                f"⚠ Phát hiện card {nv_adapter}{drv_info} nhưng CUDA chưa kích hoạt được! "
                f"Vui lòng cài đặt / cập nhật NVIDIA Game Ready hoặc Studio Driver mới nhất (>= 560.94) rồi mở lại ứng dụng."
            )
        prof = HardwareProfile(
            tier="cpu",
            vendor="nvidia",
            gpu_name=nv_adapter,
            vram_gb=smi_vram,
            cuda_available=False,
            compute_major=0,
            driver_version=smi_drv,
            driver_outdated=True,
            driver_warning=warn,
            omni_batch_size=1,
            omni_tokenizer_cpu=True,
            whisper_compute="int8",
            whisper_beam=1 if is_low_cpu else 3,
            nllb_batch_size=6,
            ffmpeg_hwaccel="d3d11va",
            blur_workers=blur_workers,
            cpu_threads=cpu_threads,
            badge_text=f"⚠ {nv_adapter} (Chưa bật được CUDA — Cần cập nhật Driver!)",
            ocr_workers=ocr_workers,
            cpu_single_score=cpu_score,
            low_cpu_mode=is_low_cpu,
        )
        _CACHED_PROFILE = prof
        return prof

    if amd_adapter:
        vram_tag = f"{amd_vram:.1f} GB · " if amd_vram > 0 else ""
        prof = HardwareProfile(
            tier="amd_gpu",
            vendor="amd",
            gpu_name=amd_adapter,
            vram_gb=amd_vram,
            cuda_available=False,
            compute_major=0,
            driver_version="",
            driver_outdated=False,
            driver_warning="",
            omni_batch_size=1,
            omni_tokenizer_cpu=True,
            whisper_compute="int8",
            whisper_beam=3,
            nllb_batch_size=6,
            ffmpeg_hwaccel="d3d11va",
            blur_workers=blur_workers,
            cpu_threads=cpu_threads,
            badge_text=f"⚡ GPU: {amd_adapter} ({vram_tag}Direct3D11 + DirectML + AMF)",
            ocr_workers=ocr_workers,
            cpu_single_score=cpu_score,
            low_cpu_mode=is_low_cpu,
        )
        _CACHED_PROFILE = prof
        return prof

    if intel_adapter:
        vram_tag = f"{intel_vram:.1f} GB · " if intel_vram > 0 else ""
        prof = HardwareProfile(
            tier="intel_gpu",
            vendor="intel",
            gpu_name=intel_adapter,
            vram_gb=intel_vram,
            cuda_available=False,
            compute_major=0,
            driver_version="",
            driver_outdated=False,
            driver_warning="",
            omni_batch_size=1,
            omni_tokenizer_cpu=True,
            whisper_compute="int8",
            whisper_beam=3,
            nllb_batch_size=6,
            ffmpeg_hwaccel="d3d11va",
            blur_workers=blur_workers,
            cpu_threads=cpu_threads,
            badge_text=f"⚡ GPU: {intel_adapter} ({vram_tag}Direct3D11 + DirectML + QSV)",
            ocr_workers=ocr_workers,
            cpu_single_score=cpu_score,
            low_cpu_mode=is_low_cpu,
        )
        _CACHED_PROFILE = prof
        return prof

    cpu_shield_tag = " · Bảo vệ Chip" if is_low_cpu else ""
    prof = HardwareProfile(
        tier="cpu",
        vendor="cpu",
        gpu_name="CPU Mode",
        vram_gb=0.0,
        cuda_available=False,
        compute_major=0,
        driver_version="",
        driver_outdated=False,
        driver_warning="",
        omni_batch_size=1,
        omni_tokenizer_cpu=True,
        whisper_compute="int8",
        whisper_beam=1 if is_low_cpu else 3,
        nllb_batch_size=4,
        ffmpeg_hwaccel="",
        blur_workers=blur_workers,
        cpu_threads=cpu_threads,
        badge_text=f"💻 Chế độ CPU ({cpu_threads}/{logical_cpus} luồng{cpu_shield_tag})",
        ocr_workers=ocr_workers,
        cpu_single_score=cpu_score,
        low_cpu_mode=is_low_cpu,
    )
    _CACHED_PROFILE = prof
    return prof
