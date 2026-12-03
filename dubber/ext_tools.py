"""On-Demand Modular Tool & AI Model Manager (keeps installer lightweight like K-Media Downloader).

Automatically downloads, caches, and updates external binaries & optional AI weights inside
`%LOCALAPPDATA%\\VideoDubber\\tools` only when needed:
- `yt-dlp.exe`      : 1,800+ site video/playlist/livestream extractor (auto-updated, stable or nightly)
- `aria2c.exe`      : 16-connection turbo download accelerator
- `gallery-dl.exe`  : 300+ site photo, album & social post extractor
- `deno.exe`        : JS challenge solver for YouTube 4K/8K streams
- `bandit-v2-multi.onnx` : 3-stem audio separator (Speech / Music / SFX, CC BY-SA 4.0)
- `llama-server.exe` + `qwen2.5-3b-instruct-q4_k_m.gguf` : Optional 100% Offline Local LLM
"""
from __future__ import annotations

import json
import os
import shutil
import ssl
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Callable, Optional

LOCAL_APP_ROOT = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local")) / "VideoDubber"
TOOLS_DIR = LOCAL_APP_ROOT / "tools"
MODELS_DIR = LOCAL_APP_ROOT / "models"

# Official upstream release endpoints
YTDLP_STABLE_URL = "https://github.com/yt-dlp/yt-dlp/releases/latest/download/yt-dlp.exe"
YTDLP_NIGHTLY_URL = "https://github.com/yt-dlp/yt-dlp-nightly-builds/releases/latest/download/yt-dlp.exe"
GALLERY_DL_URL = "https://github.com/mikf/gallery-dl/releases/latest/download/gallery-dl.exe"
DENO_ZIP_URL = "https://github.com/denoland/deno/releases/latest/download/deno-x86_64-pc-windows-msvc.zip"
ARIA2_API_LATEST = "https://api.github.com/repos/aria2/aria2/releases/latest"
ARIA2_FALLBACK_ZIP = (
    "https://github.com/aria2/aria2/releases/download/release-1.37.0/aria2-1.37.0-win-64bit-build1.zip"
)

# BandIt v2 3-stem (speech, music, sfx) ONNX (CC BY-SA 4.0)
BANDIT_ONNX_URLS = [
    "https://github.com/xuankhanh/MediaDownloader/releases/download/separator-models-v1/bandit-v2-multi.onnx",
]

# Offline Local LLM (llama.cpp official Windows CPU/Vulkan server + Qwen2.5-3B-Instruct GGUF ~1.9 GB)
LLAMA_CPP_API_LATEST = "https://api.github.com/repos/ggml-org/llama.cpp/releases/latest"
OFFLINE_GGUF_MODELS = {
    "qwen2.5-3b": {
        "label": "Qwen 2.5 3B Instruct (Nhẹ ~1.9 GB — Chạy nhanh trên mọi máy)",
        "filename": "qwen2.5-3b-instruct-q4_k_m.gguf",
        "url": "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q4_k_m.gguf",
    },
    "qwen2.5-7b": {
        "label": "Qwen 2.5 7B Instruct (Chuẩn cao ~4.7 GB — Khuyên dùng cho GPU >= 6GB)",
        "filename": "qwen2.5-7b-instruct-q4_k_m.gguf",
        "url": "https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF/resolve/main/qwen2.5-7b-instruct-q4_k_m.gguf",
    },
}


def _ssl_contexts_for(url: str) -> list:
    ctxs = []
    try:
        import certifi
        c = ssl.create_default_context(cafile=certifi.where())
        try:
            c.load_default_certs()
        except Exception:
            pass
        ctxs.append(c)
    except Exception:
        pass
    ctxs.append(ssl.create_default_context())
    host = (urllib.parse.urlparse(url).hostname or "").lower()
    if any(host == h or host.endswith("." + h) for h in ("github.com", "githubusercontent.com", "huggingface.co")):
        ctxs.append(ssl._create_unverified_context())
    return ctxs


def download_file_resilient(
    url: str,
    dest: Path,
    label: str = "tài nguyên",
    progress: Optional[Callable[[float], None]] = None,
    log: Optional[Callable[[str], None]] = None,
    cancelled: Optional[Callable[[], bool]] = None,
    timeout: int = 60,
) -> Path:
    """Download `url` atomically to `dest` with SSL resilience, retry, and live progress."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    headers = {"User-Agent": "VideoDubberStudio/3.0"}

    last_err: Optional[Exception] = None
    for attempt in range(3):
        if cancelled and cancelled():
            raise InterruptedError("Đã hủy tải công cụ")
        for ctx in _ssl_contexts_for(url):
            try:
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
                    total = int(resp.headers.get("Content-Length", "0") or 0)
                    got = 0
                    last_log_t = 0.0
                    with open(tmp, "wb") as f:
                        while True:
                            if cancelled and cancelled():
                                raise InterruptedError("Đã hủy tải công cụ")
                            chunk = resp.read(256 * 1024)
                            if not chunk:
                                break
                            f.write(chunk)
                            got += len(chunk)
                            if total > 0 and progress:
                                progress(min(0.99, got / total))
                            now = time.time()
                            if log and total > 15 * 1024 * 1024 and (now - last_log_t) >= 2.5:
                                last_log_t = now
                                log(
                                    f"  ⬇ Đang tải {label}: {got / (1024*1024):.1f} / "
                                    f"{total / (1024*1024):.1f} MB ({got * 100.0 / total:.0f}%)"
                                )
                if dest.exists():
                    try:
                        dest.unlink()
                    except OSError:
                        pass
                tmp.replace(dest)
                if progress:
                    progress(1.0)
                return dest
            except InterruptedError:
                raise
            except urllib.error.HTTPError as e:
                last_err = e
                break
            except Exception as e:
                last_err = e
                err_u = str(e).upper()
                if "SSL" in err_u or "CERTIFICATE" in err_u:
                    continue
                break
        time.sleep(1.0 * (attempt + 1))

    raise RuntimeError(f"Không thể tải {label} ({last_err})")


def find_ffmpeg_dir() -> str:
    """Return directory containing bundled `ffmpeg.exe` & `ffprobe.exe` if present."""
    for base in (
        Path(sys.executable).parent / "bin",
        Path(sys.executable).parent / "_internal" / "bin",
        Path(__file__).resolve().parent.parent / "bin",
        TOOLS_DIR / "bin",
    ):
        if (base / "ffmpeg.exe").is_file():
            return str(base)
    which_ff = shutil.which("ffmpeg")
    return str(Path(which_ff).parent) if which_ff else ""


def ensure_ytdlp(
    nightly: bool = False,
    log: Optional[Callable[[str], None]] = None,
    progress: Optional[Callable[[float], None]] = None,
    cancelled: Optional[Callable[[], bool]] = None,
) -> Path:
    """Ensure `yt-dlp.exe` exists in TOOLS_DIR; downloads (~17 MB) on first use."""
    TOOLS_DIR.mkdir(parents=True, exist_ok=True)
    exe = TOOLS_DIR / "yt-dlp.exe"
    if exe.is_file() and exe.stat().st_size > 2_000_000:
        return exe
    url = YTDLP_NIGHTLY_URL if nightly else YTDLP_STABLE_URL
    if log:
        log("⬇ Lần đầu sử dụng: đang tải công cụ tải đa nền tảng yt-dlp (~17 MB)...")
    return download_file_resilient(url, exe, "yt-dlp.exe", progress=progress, log=log, cancelled=cancelled)


def update_ytdlp_async_safe(nightly: bool = False, log: Optional[Callable[[str], None]] = None) -> bool:
    """Self-update `yt-dlp.exe` silently on app startup (at most once every 12 hours)."""
    stamp_file = TOOLS_DIR / "ytdlp_last_check.txt"
    exe = TOOLS_DIR / "yt-dlp.exe"
    if not exe.is_file():
        return False
    try:
        if stamp_file.is_file():
            age = time.time() - float(stamp_file.read_text(encoding="utf-8").strip() or "0")
            if age < 12 * 3600:
                return False
    except Exception:
        pass

    try:
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        args = [str(exe), "-U"]
        if nightly:
            args = [str(exe), "--update-to", "nightly"]
        res = subprocess.run(args, capture_output=True, text=True, timeout=45, creationflags=flags)
        stamp_file.write_text(str(time.time()), encoding="utf-8")
        if log and res.returncode == 0 and "Updated yt-dlp" in (res.stdout or ""):
            log("✔ Đã tự động cập nhật yt-dlp lên phiên bản mới nhất.")
        return res.returncode == 0
    except Exception:
        return False


def ensure_aria2(
    log: Optional[Callable[[str], None]] = None,
    cancelled: Optional[Callable[[], bool]] = None,
) -> Optional[Path]:
    """Ensure `aria2c.exe` exists for multi-connection turbo downloads (~5 MB)."""
    TOOLS_DIR.mkdir(parents=True, exist_ok=True)
    exe = TOOLS_DIR / "aria2c.exe"
    if exe.is_file() and exe.stat().st_size > 1_000_000:
        return exe

    which_a = shutil.which("aria2c")
    if which_a:
        return Path(which_a)

    dl_url = ARIA2_FALLBACK_ZIP
    try:
        for ctx in _ssl_contexts_for(ARIA2_API_LATEST):
            try:
                req = urllib.request.Request(ARIA2_API_LATEST, headers={"User-Agent": "VideoDubberStudio/3.0"})
                with urllib.request.urlopen(req, timeout=10, context=ctx) as resp:
                    rel = json.loads(resp.read().decode("utf-8"))
                    for a in rel.get("assets", []):
                        nm = a.get("name", "").lower()
                        if "win-64bit" in nm and nm.endswith(".zip"):
                            dl_url = a["browser_download_url"]
                            break
                break
            except Exception:
                continue
    except Exception:
        pass

    try:
        if log:
            log("⬇ Đang tải bộ tăng tốc tải đa luồng aria2 (~5 MB)...")
        zpath = Path(tempfile.gettempdir()) / "vd_aria2.zip"
        download_file_resilient(dl_url, zpath, "aria2", log=log, cancelled=cancelled)
        with zipfile.ZipFile(zpath, "r") as zf:
            for member in zf.namelist():
                if member.lower().endswith("aria2c.exe"):
                    data = zf.read(member)
                    exe.write_bytes(data)
                    break
        try:
            zpath.unlink()
        except OSError:
            pass
        return exe if exe.is_file() else None
    except Exception as e:
        if log:
            log(f"ℹ Không tải được aria2 ({e}) — sẽ dùng trình tải mặc định.")
        return None


def ensure_deno(
    log: Optional[Callable[[str], None]] = None,
    cancelled: Optional[Callable[[], bool]] = None,
) -> Optional[Path]:
    """Ensure `deno.exe` exists so YouTube unlocks full 4K/8K stream formats."""
    TOOLS_DIR.mkdir(parents=True, exist_ok=True)
    exe = TOOLS_DIR / "deno.exe"
    if exe.is_file() and exe.stat().st_size > 10_000_000:
        return exe
    which_d = shutil.which("deno")
    if which_d:
        return Path(which_d)
    try:
        if log:
            log("⬇ Đang tải trình giải mã luồng chất lượng cao YouTube (Deno)...")
        zpath = Path(tempfile.gettempdir()) / "vd_deno.zip"
        download_file_resilient(DENO_ZIP_URL, zpath, "Deno", log=log, cancelled=cancelled, timeout=90)
        with zipfile.ZipFile(zpath, "r") as zf:
            for member in zf.namelist():
                if member.lower().endswith("deno.exe"):
                    exe.write_bytes(zf.read(member))
                    break
        try:
            zpath.unlink()
        except OSError:
            pass
        return exe if exe.is_file() else None
    except Exception:
        return None


def ensure_gallery_dl(
    log: Optional[Callable[[str], None]] = None,
    cancelled: Optional[Callable[[], bool]] = None,
) -> Path:
    """Ensure `gallery-dl.exe` exists for 300+ photo, gallery & social post sites."""
    TOOLS_DIR.mkdir(parents=True, exist_ok=True)
    exe = TOOLS_DIR / "gallery-dl.exe"
    if exe.is_file() and exe.stat().st_size > 5_000_000:
        return exe
    if log:
        log("⬇ Đang tải công cụ tải ảnh & bài đăng gallery-dl (~22 MB)...")
    return download_file_resilient(GALLERY_DL_URL, exe, "gallery-dl.exe", log=log, cancelled=cancelled)


def ensure_bandit_model(
    log: Optional[Callable[[str], None]] = None,
    progress: Optional[Callable[[float], None]] = None,
    cancelled: Optional[Callable[[], bool]] = None,
) -> Path:
    """Ensure `bandit-v2-multi.onnx` (142.3 MB, CC BY-SA 4.0) exists for 3-stem Speech/Music/SFX separation."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    onnx_p = MODELS_DIR / "bandit-v2-multi.onnx"
    if onnx_p.is_file() and onnx_p.stat().st_size > 140_000_000:
        return onnx_p
    if log:
        log("⬇ Lần đầu dùng Tách 3 luồng (Giọng / Nhạc / SFX): đang tải mô hình BandIt v2 (~142 MB)...")
    last_err = None
    for url in BANDIT_ONNX_URLS:
        try:
            return download_file_resilient(
                url, onnx_p, "Mô hình BandIt v2 3-Stem", progress=progress, log=log, cancelled=cancelled, timeout=120
            )
        except Exception as e:
            last_err = e
    raise RuntimeError(f"Không thể tải mô hình BandIt v2: {last_err}")


def ensure_offline_llm(
    model_key: str = "qwen2.5-3b",
    log: Optional[Callable[[str], None]] = None,
    progress: Optional[Callable[[float], None]] = None,
    cancelled: Optional[Callable[[], bool]] = None,
) -> tuple[Path, Path]:
    """Ensure `llama-server.exe` + selected Qwen GGUF model are downloaded for 100% Offline AI mode."""
    llama_dir = TOOLS_DIR / "llama_cpp"
    llama_dir.mkdir(parents=True, exist_ok=True)
    server_exe = llama_dir / "llama-server.exe"

    if not server_exe.is_file():
        if log:
            log("⬇ Đang tải bộ chạy AI Offline (llama.cpp server)...")
        dl_url = ""
        for ctx in _ssl_contexts_for(LLAMA_CPP_API_LATEST):
            try:
                req = urllib.request.Request(LLAMA_CPP_API_LATEST, headers={"User-Agent": "VideoDubberStudio/3.0"})
                with urllib.request.urlopen(req, timeout=15, context=ctx) as resp:
                    rel = json.loads(resp.read().decode("utf-8"))
                    assets = rel.get("assets", [])
                    # Prefer Vulkan (works on NVIDIA, AMD, and Intel GPUs!) or CPU x64 build
                    for kw in ("bin-win-vulkan-x64.zip", "bin-win-cpu-x64.zip", "win-x64.zip"):
                        for a in assets:
                            nm = a.get("name", "").lower()
                            if nm.endswith(kw):
                                dl_url = a["browser_download_url"]
                                break
                        if dl_url:
                            break
                break
            except Exception:
                continue
        if not dl_url:
            raise RuntimeError("Không tìm thấy gói llama-server cho Windows trên GitHub.")
        zpath = Path(tempfile.gettempdir()) / "vd_llama_cpp.zip"
        download_file_resilient(dl_url, zpath, "llama-server", log=log, cancelled=cancelled, timeout=120)
        with zipfile.ZipFile(zpath, "r") as zf:
            for member in zf.namelist():
                bn = Path(member).name
                if bn.lower().endswith((".exe", ".dll")):
                    (llama_dir / bn).write_bytes(zf.read(member))
        try:
            zpath.unlink()
        except OSError:
            pass

    spec = OFFLINE_GGUF_MODELS.get(model_key, OFFLINE_GGUF_MODELS["qwen2.5-3b"])
    gguf_dir = MODELS_DIR / "llm"
    gguf_dir.mkdir(parents=True, exist_ok=True)
    gguf_path = gguf_dir / spec["filename"]
    if not (gguf_path.is_file() and gguf_path.stat().st_size > 500_000_000):
        if log:
            log(f"⬇ Đang tải mô hình ngôn ngữ AI Offline {spec['label']}...")
        download_file_resilient(
            spec["url"], gguf_path, spec["filename"], progress=progress, log=log, cancelled=cancelled, timeout=300
        )

    return server_exe, gguf_path
