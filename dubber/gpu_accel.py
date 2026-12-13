"""Universal Windows GPU Acceleration Runtime (`dubber/gpu_accel.py`).

Unlocks full hardware GPU acceleration across NVIDIA, AMD Radeon (RX 500 / 5000 / 6000 / 7000 / Ryzen iGPU),
and Intel Arc / Iris GPUs on Windows 10/11 — including existing frozen `VideoDubber.exe` installs via HotPatch:

1. Self-Bootstrapping DirectML ONNX Runtime (`DmlExecutionProvider`):
   - Works out-of-the-box if `onnxruntime-directml` or `onnxruntime-gpu` is bundled.
   - If running inside an older frozen `VideoDubber.exe` that only bundled CPU `onnxruntime`, downloads the
     matching Python-ABI `onnxruntime-directml` wheel (~25 MB) once from PyPI into `%LOCALAPPDATA%/VideoDubber/`,
     installs a `sys.meta_path` priority finder (ahead of PyInstaller's `PyiFrozenImporter`), and hot-reloads
     `onnxruntime` live with `DmlExecutionProvider` enabled!
2. Native Direct3D 11 Compute Shader Whisper Engine (`Const-me/Whisper` 1.12.0, ~380 KB):
   - Executes Whisper ASR (`Wave32` / HLSL Compute Shaders) directly on AMD Radeon (e.g. RX 5600 XT 6GB),
     Intel Arc, or non-CUDA GPUs at 6x-15x realtime without CUDA or ROCm.
"""
from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import urllib.request
import zipfile
from pathlib import Path
from typing import Callable, Optional

CREATE_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0

LOCAL_APP_DIR = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local")) / "VideoDubber"
ROAMING_APP_DIR = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming")) / "VideoDubber"

_PY_TAG = f"cp{sys.version_info.major}{sys.version_info.minor}"
DML_ORT_DIR = LOCAL_APP_DIR / f"dml_ort_{_PY_TAG}"
D3D11_WHISPER_DIR = LOCAL_APP_DIR / "tools" / "whisper_d3d11"
GGML_MODELS_DIR = ROAMING_APP_DIR / "models" / "whisper_ggml"
MDX_MODELS_DIR = ROAMING_APP_DIR / "models" / "mdx"

CONSTME_CLI_ZIP_URL = "https://github.com/Const-me/Whisper/releases/download/1.12.0/cli.zip"

GGML_MODEL_URLS: dict[str, tuple[str, str, int]] = {
    "tiny": ("ggml-tiny.bin", "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-tiny.bin", 60_000_000),
    "base": ("ggml-base.bin", "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.bin", 130_000_000),
    "small": ("ggml-small.bin", "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small.bin", 450_000_000),
    "medium": ("ggml-medium.bin", "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-medium.bin", 1_400_000_000),
    "large-v3-turbo": ("ggml-medium.bin", "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-medium.bin", 1_400_000_000),
    "large-v3": ("ggml-large-v2.bin", "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v2.bin", 2_900_000_000),
}

KIM_VOCAL_2_URLS = [
    "https://huggingface.co/Politrees/UVR_resources/resolve/main/models/MDXNet/Kim_Vocal_2.onnx",
    "https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/Kim_Vocal_2.onnx",
]

_ORT_LOCK = threading.Lock()
_DLL_HANDLES: list = []
_DML_BOOT_ATTEMPTED = False


class _DmlOrtMetaFinder(importlib.abc.MetaPathFinder):
    """Priority `sys.meta_path` finder so external `onnxruntime-directml` overrides PyInstaller's frozen CPU copy."""

    def __init__(self, root_dir: Path):
        self.root_str = str(root_dir)

    def find_spec(self, fullname: str, path=None, target=None):
        if fullname == "onnxruntime" or fullname.startswith("onnxruntime."):
            search_path = [self.root_str] if fullname == "onnxruntime" else path
            return importlib.machinery.PathFinder.find_spec(fullname, search_path, target)
        return None


def _install_dml_finder_and_dlls(ort_root: Path) -> bool:
    capi_dir = ort_root / "onnxruntime" / "capi"
    init_py = ort_root / "onnxruntime" / "__init__.py"
    if not init_py.is_file() or not capi_dir.is_dir():
        return False

    capi_s = str(capi_dir)
    if sys.platform == "win32":
        try:
            _DLL_HANDLES.append(os.add_dll_directory(capi_s))
        except Exception:
            pass
        if capi_s not in os.environ.get("PATH", ""):
            os.environ["PATH"] = capi_s + os.pathsep + os.environ.get("PATH", "")
        # Pre-load DirectML & DirectML-enabled onnxruntime.dll by full path so PyInstaller's
        # SetDllDirectoryW(_MEIPASS) never shadows them with _internal's CPU-only onnxruntime.dll!
        import ctypes
        for dll_name in ("onnxruntime_providers_shared.dll", "DirectML.dll", "onnxruntime.dll"):
            dll_p = capi_dir / dll_name
            if dll_p.is_file():
                try:
                    _DLL_HANDLES.append(ctypes.WinDLL(str(dll_p)))
                except Exception:
                    pass

    root_s = str(ort_root)
    if root_s not in sys.path:
        sys.path.insert(0, root_s)

    if not any(isinstance(f, _DmlOrtMetaFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _DmlOrtMetaFinder(ort_root))
    return True


def _has_gpu_ort_dll_on_disk() -> bool:
    """Check on disk WITHOUT importing `onnxruntime` whether DirectML or CUDA ORT DLLs exist.

    Crucial: In CPython on Windows, importing a frozen CPU `onnxruntime_pybind11_state.pyd` locks
    CPython's internal `_extensions` table for the lifetime of the process. Checking on disk first
    lets us download & map DirectML BEFORE `onnxruntime` is imported for the very first time!
    """
    if (DML_ORT_DIR / "onnxruntime" / "capi" / "DirectML.dll").is_file():
        return True
    search_roots: list[Path] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        search_roots.append(Path(meipass))
    try:
        exe_dir = Path(sys.executable).resolve().parent
        search_roots.extend([exe_dir, exe_dir / "_internal"])
    except Exception:
        pass
    for sp in list(sys.path):
        if sp:
            try:
                search_roots.append(Path(sp))
            except Exception:
                pass
    for root in search_roots:
        capi = root / "onnxruntime" / "capi"
        if capi.is_dir():
            if (capi / "DirectML.dll").is_file() or (capi / "onnxruntime_providers_cuda.dll").is_file():
                return True
    return False


def activate_cached_directml_ort() -> bool:
    """Called early at `import dubber` time: activates cached DirectML ONNX Runtime if already downloaded."""
    if sys.platform != "win32":
        return False
    if (DML_ORT_DIR / "onnxruntime" / "capi" / "DirectML.dll").is_file():
        return _install_dml_finder_and_dlls(DML_ORT_DIR)
    return False


def _download_with_progress(
    url: str,
    dst: Path,
    label: str,
    min_bytes: int = 10_000,
    log: Optional[Callable[[str], None]] = None,
    progress: Optional[Callable[[float], None]] = None,
    cancelled: Optional[Callable[[], bool]] = None,
) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and dst.stat().st_size >= min_bytes:
        return dst
    tmp = dst.with_suffix(dst.suffix + f".{os.getpid()}.part")
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) VideoDubber/3.7"},
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as f:
            total = int(resp.headers.get("Content-Length") or 0)
            step_pct = 10 if total >= 100 * 1024 * 1024 else 25
            got = 0
            last_log_pct = -step_pct
            while True:
                if cancelled and cancelled():
                    raise InterruptedError(f"Đã hủy tải {label}")
                chunk = resp.read(256 * 1024)
                if not chunk:
                    break
                f.write(chunk)
                got += len(chunk)
                if total > 0:
                    frac = min(1.0, got / float(total))
                    if progress:
                        progress(frac)
                    pct = int(frac * 100)
                    if log and pct >= last_log_pct + step_pct:
                        last_log_pct = pct
                        log(f"  ⬇ Đang tải {label}: {pct}% ({got / (1024 * 1024):.1f}/{total / (1024 * 1024):.1f} MB)")
        if tmp.stat().st_size < min_bytes:
            raise RuntimeError(f"Tệp {label} tải về không đầy đủ ({tmp.stat().st_size} bytes)")
        tmp.replace(dst)
        return dst
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def ensure_directml_ort(log: Optional[Callable[[str], None]] = None) -> bool:
    """Ensure `onnxruntime` has GPU ExecutionProvider (`CUDAExecutionProvider` or `DmlExecutionProvider`).
    Auto-downloads and hot-loads `onnxruntime-directml` (~25 MB) on Windows if only CPU ORT is present."""
    global _DML_BOOT_ATTEMPTED
    if sys.platform != "win32":
        return False

    with _ORT_LOCK:
        activate_cached_directml_ort()
        # Only inspect `onnxruntime` in memory if ALREADY imported OR if GPU ORT DLLs are already on disk!
        # Never prematurely import a frozen CPU-only `onnxruntime` before downloading DirectML!
        if "onnxruntime" in sys.modules or _has_gpu_ort_dll_on_disk():
            try:
                import onnxruntime as ort
                avail = ort.get_available_providers()
                if "CUDAExecutionProvider" in avail or "DmlExecutionProvider" in avail:
                    return True
            except Exception:
                pass

        if _DML_BOOT_ATTEMPTED:
            return False
        _DML_BOOT_ATTEMPTED = True

        had_prior_cpu_pyd = "onnxruntime.capi.onnxruntime_pybind11_state" in sys.modules
        try:
            if log:
                log("⚡ Lần đầu kích hoạt GPU DirectX 12 (DirectML): đang tải gói tăng tốc ONNX GPU (~24 MB)...")
            req = urllib.request.Request(
                "https://pypi.org/pypi/onnxruntime-directml/json",
                headers={"User-Agent": "Mozilla/5.0 VideoDubber/3.7.1"},
            )
            with urllib.request.urlopen(req, timeout=20) as r:
                meta = json.loads(r.read().decode("utf-8"))
            candidates = [
                u for u in meta.get("urls", [])
                if _PY_TAG in u.get("filename", "") and "win_amd64" in u.get("filename", "") and u.get("filename", "").endswith(".whl")
            ]
            if not candidates:
                return False

            whl_url = candidates[0]["url"]
            tmp_whl = LOCAL_APP_DIR / f"ort_dml_{_PY_TAG}.whl"
            _download_with_progress(whl_url, tmp_whl, "DirectML GPU Runtime", min_bytes=5_000_000, log=log)

            stage_dir = LOCAL_APP_DIR / f"dml_ort_{_PY_TAG}_staging"
            if stage_dir.exists():
                shutil.rmtree(stage_dir, ignore_errors=True)
            stage_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(tmp_whl, "r") as zf:
                zf.extractall(stage_dir)
            tmp_whl.unlink(missing_ok=True)

            if DML_ORT_DIR.exists():
                shutil.rmtree(DML_ORT_DIR, ignore_errors=True)
            stage_dir.replace(DML_ORT_DIR)

            if not _install_dml_finder_and_dlls(DML_ORT_DIR):
                return False

            if had_prior_cpu_pyd:
                for mod_name in [k for k in list(sys.modules.keys()) if k == "onnxruntime" or k.startswith("onnxruntime.")]:
                    sys.modules.pop(mod_name, None)

            ort2 = importlib.import_module("onnxruntime")
            ok = "DmlExecutionProvider" in ort2.get_available_providers()
            if ok and log:
                log("✔ Đã kích hoạt thành công DirectML GPU cho toàn bộ mô hình ONNX (NVIDIA / AMD / Intel)!")
            elif (not ok) and log:
                log("✔ Đã cài xong gói DirectML GPU vào máy — sẽ tự kích hoạt hoàn toàn ngay lần khởi động lại ứng dụng!")
            return ok
        except Exception as e:
            if log:
                log(f"ℹ Không thể tự nạp gói DirectML GPU ({e}) — tiếp tục dùng chế độ hiện tại.")
            return False


def pick_best_dml_device_id() -> int:
    """On dual-GPU systems (e.g. Intel/Ryzen iGPU + discrete AMD RX / NVIDIA GPU), return the discrete adapter index."""
    if sys.platform != "win32":
        return 0
    try:
        # Query DXGI adapter order via Const-me tool if already cached, otherwise registry/default 0
        exe = D3D11_WHISPER_DIR / "main.exe"
        if exe.is_file():
            res = subprocess.run(
                [str(exe), "-la"],
                capture_output=True, text=True, encoding="utf-8", errors="ignore",
                timeout=4, creationflags=CREATE_NO_WINDOW,
            )
            raw = (res.stdout or "") + "\n" + (res.stderr or "")
            adapters = re.findall(r'"([^"]+)"', raw)
            adapters = [a for a in adapters if "basic render" not in a.lower()]
            if len(adapters) >= 2:
                for idx, name in enumerate(adapters):
                    low = name.lower()
                    if any(k in low for k in ("nvidia", "geforce", "rtx", "gtx", "radeon rx", "arc ")):
                        return idx
    except Exception:
        pass
    return 0


def get_ort_gpu_providers(use_gpu: bool = True, log: Optional[Callable[[str], None]] = None) -> list:
    """Return optimal ONNX Runtime providers list (supporting NVIDIA CUDA & DirectML on AMD/NVIDIA/Intel)."""
    if not use_gpu:
        return ["CPUExecutionProvider"]
    ensure_directml_ort(log=log)
    try:
        import onnxruntime as ort
        avail = ort.get_available_providers()
    except Exception:
        return ["CPUExecutionProvider"]

    providers: list = []
    if "CUDAExecutionProvider" in avail:
        providers.append("CUDAExecutionProvider")
    if "DmlExecutionProvider" in avail:
        dev_id = pick_best_dml_device_id()
        if dev_id > 0:
            providers.append(("DmlExecutionProvider", {"device_id": dev_id}))
        else:
            providers.append("DmlExecutionProvider")
    providers.append("CPUExecutionProvider")
    return providers


def provider_display_name(providers: list) -> str:
    if not providers:
        return "CPU"
    first = providers[0][0] if isinstance(providers[0], tuple) else str(providers[0])
    if "CUDA" in first:
        return "GPU CUDA"
    if "Dml" in first:
        return "GPU DirectML (DX12)"
    return "CPU"


# =============================================================================
# DIRECT3D 11 NATIVE GPU WHISPER (AMD Radeon RX / Intel Arc / Non-CUDA Windows)
# =============================================================================
def ensure_d3d11_whisper_cli(
    log: Optional[Callable[[str], None]] = None,
    cancelled: Optional[Callable[[], bool]] = None,
) -> Path:
    """Ensure Const-me Direct3D 11 GPU Whisper (`main.exe` + `Whisper.dll`, 380 KB) is installed locally."""
    exe = D3D11_WHISPER_DIR / "main.exe"
    dll = D3D11_WHISPER_DIR / "Whisper.dll"
    if exe.is_file() and dll.is_file():
        return exe
    D3D11_WHISPER_DIR.mkdir(parents=True, exist_ok=True)
    zip_p = D3D11_WHISPER_DIR / "cli.zip"
    if log:
        log("⬇ Đang tải nhân Whisper GPU Direct3D 11 cho Card AMD / Intel (~0.4 MB)...")
    _download_with_progress(CONSTME_CLI_ZIP_URL, zip_p, "Whisper Direct3D11 GPU", min_bytes=100_000, log=log, cancelled=cancelled)
    with zipfile.ZipFile(zip_p, "r") as zf:
        zf.extractall(D3D11_WHISPER_DIR)
    zip_p.unlink(missing_ok=True)
    if not exe.is_file():
        for p in D3D11_WHISPER_DIR.rglob("main.exe"):
            for f in p.parent.iterdir():
                shutil.copy2(f, D3D11_WHISPER_DIR / f.name)
            break
    if not exe.is_file():
        raise RuntimeError("Không giải nén được main.exe cho Whisper Direct3D 11.")
    return exe


def pick_d3d11_gpu_adapter(exe_path: Path, preferred_hint: str = "") -> str:
    """Return exact Direct3D 11 GPU adapter string for `main.exe -gpu <name>` (e.g. 'AMD Radeon RX 5600 XT')."""
    try:
        res = subprocess.run(
            [str(exe_path), "-la"],
            capture_output=True, text=True, encoding="utf-8", errors="ignore",
            timeout=6, creationflags=CREATE_NO_WINDOW,
        )
        raw = (res.stdout or "") + "\n" + (res.stderr or "")
        adapters = [a.strip() for a in re.findall(r'"([^"]+)"', raw) if a.strip()]
        real_gpus = [a for a in adapters if "basic render" not in a.lower()]
        if not real_gpus:
            return ""
        if preferred_hint:
            ph = preferred_hint.lower()
            for a in real_gpus:
                if ph in a.lower() or a.lower() in ph:
                    return a
        # Prefer discrete Radeon RX / RTX / GTX / Arc over integrated graphics
        for a in real_gpus:
            low = a.lower()
            if any(k in low for k in ("radeon rx", "rtx", "gtx", "geforce", "arc ")):
                return a
        for a in real_gpus:
            if any(k in a.lower() for k in ("amd", "radeon", "nvidia", "intel")):
                return a
        return real_gpus[0]
    except Exception:
        return ""


def _is_valid_fp16_80mel_ggml(p: Path, min_bytes: int) -> bool:
    """Verify GGML file is complete AND uses FP16 80-mel layout (`ftype == 1`) required by DirectCompute HLSL."""
    import struct
    try:
        if not p.is_file() or p.stat().st_size < min_bytes:
            return False
        with open(p, "rb") as f:
            hdr = f.read(48)
        if len(hdr) < 48:
            return False
        vals = struct.unpack("<12i", hdr)
        return vals[0] == 0x67676D6C and vals[10] == 80 and vals[11] == 1
    except Exception:
        return False


def ensure_whisper_ggml_model(
    model_name: str,
    log: Optional[Callable[[str], None]] = None,
    progress: Optional[Callable[[float], None]] = None,
    cancelled: Optional[Callable[[], bool]] = None,
) -> Path:
    """Download/cache FP16 80-mel GGML Whisper weights compatible with Const-me Direct3D 11 GPU Compute Shaders."""
    # Auto-clean any incompatible legacy q5_0 quantized files from earlier builds to reclaim disk space
    if GGML_MODELS_DIR.is_dir():
        for old_q in GGML_MODELS_DIR.glob("*-q5_0.bin"):
            try:
                old_q.unlink(missing_ok=True)
            except Exception:
                pass

    key = (model_name or "medium").strip().lower()
    fname, url, min_b = GGML_MODEL_URLS.get(key, GGML_MODEL_URLS["medium"])
    dst = GGML_MODELS_DIR / fname
    if _is_valid_fp16_80mel_ggml(dst, min_b):
        return dst
    if dst.is_file():
        dst.unlink(missing_ok=True)
    if log:
        log(f"⬇ Lần đầu chạy Whisper trên GPU AMD/Direct3D11: đang tải mô hình chuẩn FP16 '{fname}'...")
    return _download_with_progress(url, dst, fname, min_bytes=min_b, log=log, progress=progress, cancelled=cancelled)


def ensure_kim_vocal_2_onnx(
    log: Optional[Callable[[str], None]] = None,
    progress: Optional[Callable[[float], None]] = None,
    cancelled: Optional[Callable[[], bool]] = None,
) -> Path:
    """Download/cache UVR MDX-Net `Kim_Vocal_2.onnx` (63.7 MB) for DirectML GPU vocal separation."""
    dst = MDX_MODELS_DIR / "Kim_Vocal_2.onnx"
    if dst.is_file() and dst.stat().st_size > 40_000_000:
        return dst
    if log:
        log("⬇ Lần đầu tách nhạc bằng GPU DirectML: đang tải mô hình UVR Kim_Vocal_2.onnx (~64 MB)...")
    last_err = None
    for u in KIM_VOCAL_2_URLS:
        try:
            return _download_with_progress(u, dst, "Kim_Vocal_2.onnx", min_bytes=40_000_000, log=log, progress=progress, cancelled=cancelled)
        except InterruptedError:
            raise
        except Exception as e:
            last_err = e
    raise RuntimeError(f"Không tải được Kim_Vocal_2.onnx: {last_err}")
