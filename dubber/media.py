"""FFmpeg helpers with optional GPU hardware-accelerated frame decoding (`cuda` / `d3d11va`)."""
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import numpy as np

CREATE_NO_WINDOW = 0x08000000 if hasattr(subprocess, "STARTUPINFO") else 0
BELOW_NORMAL_PRIORITY = 0x00004000 if sys.platform == "win32" else 0

_PROBE_CACHE_LOCK = threading.Lock()
_PROBE_CACHE_LOADED = False
_PROBE_CACHE: dict[str, dict] = {}
_PROBE_CACHE_DIRTY = False
_PROBE_CACHE_LAST_SAVE = 0.0
_PROBE_CACHE_FILE = (
    Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local")))
    / "VideoDubber"
    / "probe_cache.json"
)


def _ensure_probe_cache_loaded() -> None:
    global _PROBE_CACHE_LOADED, _PROBE_CACHE
    if _PROBE_CACHE_LOADED:
        return
    with _PROBE_CACHE_LOCK:
        if _PROBE_CACHE_LOADED:
            return
        _PROBE_CACHE_LOADED = True
        try:
            if _PROBE_CACHE_FILE.is_file():
                raw = json.loads(_PROBE_CACHE_FILE.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    _PROBE_CACHE = raw
        except Exception:
            _PROBE_CACHE = {}


def _probe_cache_key(path: str) -> str | None:
    try:
        ap = os.path.normcase(os.path.abspath(str(path)))
        st = os.stat(ap)
        if st.st_size <= 0:
            return None
        return f"{ap}|{st.st_size}|{st.st_mtime_ns}"
    except OSError:
        return None


def flush_probe_cache(force: bool = False) -> None:
    global _PROBE_CACHE_DIRTY, _PROBE_CACHE_LAST_SAVE, _PROBE_CACHE
    if not _PROBE_CACHE_DIRTY:
        return
    now = time.time()
    if not force and (now - _PROBE_CACHE_LAST_SAVE) < 1.5:
        return
    with _PROBE_CACHE_LOCK:
        if not _PROBE_CACHE_DIRTY:
            return
        try:
            if len(_PROBE_CACHE) > 3500:
                keep_keys = list(_PROBE_CACHE.keys())[-2800:]
                _PROBE_CACHE = {k: _PROBE_CACHE[k] for k in keep_keys}
            _PROBE_CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
            _PROBE_CACHE_FILE.write_text(
                json.dumps(_PROBE_CACHE, ensure_ascii=False, separators=(",", ":")),
                encoding="utf-8",
            )
            _PROBE_CACHE_DIRTY = False
            _PROBE_CACHE_LAST_SAVE = now
        except Exception:
            pass


def get_cached_probe(path: str) -> dict | None:
    """Instant 0ms lookup of previously probed video metadata without spawning `ffprobe`."""
    _ensure_probe_cache_loaded()
    key = _probe_cache_key(str(path))
    if not key:
        return None
    with _PROBE_CACHE_LOCK:
        hit = _PROBE_CACHE.get(key)
        return dict(hit) if isinstance(hit, dict) else None


def _worker_creationflags() -> int:
    """Lower background FFmpeg priority on <=6-thread CPUs so Windows UI & GPU feeder stay 100% responsive."""
    if (os.cpu_count() or 4) <= 6:
        return CREATE_NO_WINDOW | BELOW_NORMAL_PRIORITY
    return CREATE_NO_WINDOW


def _sw_decode_thread_args(hw: str) -> list[str]:
    """Prevent software FFmpeg decode from spawning 12-16 threads on 4-core CPUs."""
    if not hw and (os.cpu_count() or 4) <= 6:
        return ["-threads", str(max(2, (os.cpu_count() or 4) - 1))]
    return []


def run(cmd, cwd=None):
    p = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       creationflags=_worker_creationflags())
    if p.returncode != 0:
        raise RuntimeError("Lệnh thất bại: " + " ".join(map(str, cmd)) + "\n"
                           + p.stderr.decode("utf-8", "ignore")[-3000:])
    return p


def probe(path):
    global _PROBE_CACHE_DIRTY
    _ensure_probe_cache_loaded()
    ckey = _probe_cache_key(str(path))
    if ckey:
        with _PROBE_CACHE_LOCK:
            cached = _PROBE_CACHE.get(ckey)
            if isinstance(cached, dict) and cached.get("width") and "duration" in cached:
                return dict(cached)

    p = run(["ffprobe", "-v", "error", "-print_format", "json", "-show_streams",
             "-show_format", str(path)])
    info = json.loads(p.stdout)
    v = next((s for s in info["streams"] if s["codec_type"] == "video"), None)
    a = next((s for s in info["streams"] if s["codec_type"] == "audio"), None)
    if v is None:
        raise RuntimeError("File không có luồng video")
    num, den = (v.get("avg_frame_rate") or v.get("r_frame_rate") or "25/1").split("/")
    fps = float(num) / float(den) if float(den) else 25.0
    if not (1 <= fps <= 240):
        num, den = v.get("r_frame_rate", "25/1").split("/")
        fps = float(num) / float(den)
    w, h = int(v["width"]), int(v["height"])
    rot = 0
    for sd in v.get("side_data_list", []) or []:
        if "rotation" in sd:
            rot = int(sd["rotation"])
    if abs(rot) in (90, 270):
        w, h = h, w
    res = {
        "width": w, "height": h, "fps": fps,
        "fps_str": v.get("avg_frame_rate") if v.get("avg_frame_rate", "0/0") != "0/0" else v.get("r_frame_rate"),
        "duration": float(info["format"].get("duration", 0) or 0),
        "has_audio": a is not None,
        "vcodec": str(v.get("codec_name") or "").lower(),
    }
    if ckey:
        with _PROBE_CACHE_LOCK:
            _PROBE_CACHE[ckey] = dict(res)
            _PROBE_CACHE_DIRTY = True
        flush_probe_cache(force=False)
    return res


def hwaccel_input_args(info: dict | None, use_gpu: bool = True) -> list[str]:
    """Return codec-safe FFmpeg input hardware decoding flags (`['-hwaccel', 'cuda'|'d3d11va']`).
    Automatically avoids passing `-hwaccel` on AV1 streams when the GPU lacks native AV1 hardware decode
    (e.g. Pascal GTX 10-series / Turing RTX 20-series), preventing FFmpeg seek stalls while lighting up
    100% hardware NVDEC/VCN decoding on H.264, HEVC, VP9, and RTX 3000+ AV1."""
    if not use_gpu:
        return []
    try:
        from .hw_profile import get_hw_profile
        prof = get_hw_profile()
        hw = (prof.ffmpeg_hwaccel or "").strip()
        if not hw:
            return []
        vc = str((info or {}).get("vcodec") or "").lower()
        if vc == "av1":
            # NVIDIA NVDEC AV1 requires Ampere+ (compute capability >= 8.0); older cards decode AV1 10x faster via dav1d
            if prof.vendor == "nvidia" and int(getattr(prof, "compute_major", 0) or 0) < 8:
                return []
            if prof.vendor in ("amd", "intel"):
                return []
        return ["-hwaccel", hw]
    except Exception:
        return []


def load_audio(path, sr=44100, channels=2):
    """Decode any media file to float32 numpy array of shape (channels, n)."""
    p = run(["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-f", "f32le",
             "-acodec", "pcm_f32le", "-ac", str(channels), "-ar", str(sr), "-"])
    data = np.frombuffer(p.stdout, dtype=np.float32)
    return data.reshape(-1, channels).T.copy()


def load_audio_chunk(path, start_sec: float, dur_sec: float, sr=44100, channels=2):
    """Decode a `[start_sec, start_sec + dur_sec]` audio slice without loading the full movie into RAM."""
    p = run([
        "ffmpeg", "-v", "error",
        "-ss", f"{max(0.0, float(start_sec)):.3f}",
        "-t", f"{max(0.1, float(dur_sec)):.3f}",
        "-i", str(path), "-vn", "-f", "f32le",
        "-acodec", "pcm_f32le", "-ac", str(channels), "-ar", str(sr), "-",
    ])
    data = np.frombuffer(p.stdout, dtype=np.float32)
    if data.size == 0:
        return np.zeros((channels, 0), dtype=np.float32)
    return data.reshape(-1, channels).T.copy()


def save_wav(path, audio, sr=44100):
    import soundfile as sf
    a = np.asarray(audio, dtype=np.float32)
    if a.ndim == 2:
        a = a.T
    sf.write(str(path), a, sr, subtype="FLOAT")


def read_frames(path, fps, width, height, scale_width=None, sample_fps=None, hwaccel: str = ""):
    """Yield `(index, frame BGR uint8)` decoded by ffmpeg with automatic GPU hwaccel fallback."""
    vf = []
    out_fps = sample_fps or fps
    vf.append(f"fps={out_fps}")
    w, h = width, height
    if scale_width and scale_width < width:
        w = int(scale_width) // 2 * 2
        h = int(round(height * w / width)) // 2 * 2
        vf.append(f"scale={w}:{h}")

    size = w * h * 3

    def _spawn(hw: str):
        cmd = ["ffmpeg", "-v", "error"]
        if hw:
            cmd += ["-hwaccel", hw]
        else:
            cmd += _sw_decode_thread_args(hw)
        cmd += ["-i", str(path), "-an", "-vf", ",".join(vf), "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
        return subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            creationflags=_worker_creationflags(), bufsize=size * 4,
        )

    proc = _spawn(hwaccel)
    i = 0
    try:
        first_buf = proc.stdout.read(size)
        if len(first_buf) < size and hwaccel:
            # Codec/driver unsupported by hwaccel -> transparently fall back to software decode
            try:
                proc.stdout.close()
                proc.wait(timeout=2)
            except Exception:
                proc.kill()
            proc = _spawn("")
            first_buf = proc.stdout.read(size)

        if len(first_buf) == size:
            yield 0, np.frombuffer(first_buf, np.uint8).reshape(h, w, 3)
            i = 1
            while True:
                buf = proc.stdout.read(size)
                if len(buf) < size:
                    break
                yield i, np.frombuffer(buf, np.uint8).reshape(h, w, 3)
                i += 1
    finally:
        try:
            if proc.stdout:
                proc.stdout.close()
        except Exception:
            pass
        proc.wait()


def read_crop_frames(
    path,
    fps,
    width: int,
    height: int,
    crop_x: int,
    crop_y: int,
    crop_w: int,
    crop_h: int,
    hwaccel: str = "",
):
    """Stream ONLY the `(crop_w x crop_h)` subtitle strip from FFmpeg (`~95%` less pipe bandwidth than full frame!)."""
    vf = f"fps={fps},crop={crop_w}:{crop_h}:{crop_x}:{crop_y}"
    size = crop_w * crop_h * 3

    def _spawn(hw: str):
        cmd = ["ffmpeg", "-v", "error"]
        if hw:
            cmd += ["-hwaccel", hw]
        else:
            cmd += _sw_decode_thread_args(hw)
        cmd += ["-i", str(path), "-an", "-vf", vf, "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
        return subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            creationflags=_worker_creationflags(), bufsize=max(size * 8, 256 * 1024),
        )

    proc = _spawn(hwaccel)
    i = 0
    try:
        first_buf = proc.stdout.read(size)
        if len(first_buf) < size and hwaccel:
            try:
                proc.stdout.close()
                proc.wait(timeout=2)
            except Exception:
                proc.kill()
            proc = _spawn("")
            first_buf = proc.stdout.read(size)

        if len(first_buf) == size:
            yield 0, np.frombuffer(first_buf, np.uint8).reshape(crop_h, crop_w, 3)
            i = 1
            while True:
                buf = proc.stdout.read(size)
                if len(buf) < size:
                    break
                yield i, np.frombuffer(buf, np.uint8).reshape(crop_h, crop_w, 3)
                i += 1
    finally:
        try:
            if proc.stdout:
                proc.stdout.close()
        except Exception:
            pass
        proc.wait()


# =============================================================================
# ATOMIC MP4 STAGING (`.vdpart`) & WINDOWS KERNEL OPLOCK-SAFE UNLOCK / DELETE
# =============================================================================
_FULLWIDTH_CHAR_MAP = str.maketrans({
    "｜": "-",
    "│": "-",
    "┃": "-",
    "：": " - ",
    "；": " - ",
    "／": "-",
    "＼": "-",
    "？": "",
    "！": "",
    "＊": "",
    "＂": "'",
    "＜": "(",
    "＞": ")",
})


def sanitize_safe_stem(raw_title: str, max_len: int = 108) -> str:
    """Normalize fullwidth punctuation (like `｜` U+FF5C) and forbidden Win32 chars so Windows
    Explorer / Media Foundation shell handlers never choke on output video filenames."""
    import re
    s = str(raw_title or "").translate(_FULLWIDTH_CHAR_MAP)
    s = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", s)
    s = re.sub(r"\s+", " ", s).strip(" ._-")
    if len(s) > max_len:
        cut = s[:max_len].rsplit(" ", 1)[0]
        s = (cut if len(cut) >= max_len // 2 else s[:max_len]).strip(" ._-")
    return s or "Video_Output"


def _release_inapp_player_locks(target_path: str | None = None) -> None:
    mod = sys.modules.get("dubber.video_player")
    if mod is not None and hasattr(mod, "release_file_locks"):
        try:
            mod.release_file_locks(target_path)
        except Exception:
            pass


def recycle_stuck_shell_thumbnail_surrogates() -> int:
    """Safely terminate stuck current-user `dllhost.exe` COM Surrogate thumbnail/property workers
    (`OleMainThreadWndName`) that deadlock on 1GB-8GB 4K MP4 files holding NTFS Filter Oplocks.
    Never touches Session 0 / Services `dllhost.exe` instances."""
    if sys.platform != "win32":
        return 0
    killed = 0
    try:
        import csv
        import io
        out = subprocess.check_output(
            ["tasklist", "/FI", "IMAGENAME eq dllhost.exe", "/V", "/FO", "CSV"],
            text=True, encoding="utf-8", errors="ignore", timeout=3,
            creationflags=CREATE_NO_WINDOW,
        )
        reader = csv.reader(io.StringIO(out))
        rows = list(reader)
        for row in rows[1:]:
            if len(row) < 9:
                continue
            pid_s, sess_name, sess_num, title = row[1].strip(), row[2].strip(), row[3].strip(), row[8].strip()
            if sess_num == "0" or sess_name.lower() == "services":
                continue
            if "olemainthreadwndname" in title.lower() and pid_s.isdigit():
                r = subprocess.run(
                    ["taskkill", "/F", "/PID", pid_s],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    timeout=2, creationflags=CREATE_NO_WINDOW,
                )
                if r.returncode == 0:
                    killed += 1
    except Exception:
        pass
    return killed


def make_atomic_mp4_stage(final_mp4_path) -> "os.PathLike":
    """Return a non-`.mp4` staging path (`.~<stem>.<pid>.vdpart`) in the destination folder so Windows
    Explorer & `dllhost.exe` (`mfmp4srcsnk.dll`) never acquire Filter Oplocks while FFmpeg is still
    muxing or shifting `+faststart` `moov` atoms on 1GB+ 4K videos. Pass `'-f', 'mp4'` to FFmpeg."""
    from pathlib import Path
    dest = Path(final_mp4_path).resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    _release_inapp_player_locks(str(dest))
    short_stem = sanitize_safe_stem(dest.stem, max_len=48)
    stage = dest.with_name(f".~{short_stem}.{os.getpid()}.vdpart")
    try:
        if stage.exists():
            stage.unlink()
    except OSError:
        pass
    return stage


def commit_atomic_mp4_stage(stage_vdpart, final_mp4_path):
    """Atomically publish a finalized `+faststart` `.vdpart` file to `<final>.mp4`."""
    from pathlib import Path
    import stat
    import time
    st_p = Path(stage_vdpart)
    dest = Path(final_mp4_path).resolve()
    if not st_p.is_file():
        return dest
    _release_inapp_player_locks(str(dest))
    for attempt in range(3):
        try:
            if dest.exists():
                try:
                    os.chmod(str(dest), stat.S_IWRITE)
                except OSError:
                    pass
            os.replace(str(st_p), str(dest))
            return dest
        except PermissionError:
            if attempt == 0:
                recycle_stuck_shell_thumbnail_surrogates()
                time.sleep(0.30)
            elif attempt == 1:
                time.sleep(0.35)
    # Never lose a completed 20-minute GPU render if an external player (e.g. VLC) holds the old file open!
    idx = 2
    while True:
        alt = dest.with_name(f"{dest.stem} ({idx}){dest.suffix}")
        if not alt.exists():
            os.replace(str(st_p), str(alt))
            return alt
        idx += 1


def _probe_win32_delete_ready(target_path: str, timeout_s: float = 1.2) -> dict:
    """Run `CreateFileW(DELETE)` inside a bounded daemon thread so even a kernel Filter Oplock
    deadlock NEVER blocks the calling UI thread."""
    import threading
    if sys.platform != "win32":
        return {"done": True, "ok": os.path.exists(target_path), "err": 0 if os.path.exists(target_path) else 2}
    res = {"done": False, "ok": False, "err": -1}

    def _worker():
        import ctypes
        import ctypes.wintypes as wt
        k32 = ctypes.windll.kernel32
        k32.CreateFileW.restype = wt.HANDLE
        h = k32.CreateFileW(target_path, 0x00010000, 7, None, 3, 0, None)
        err = int(k32.GetLastError())
        if h not in (None, -1, 0xFFFFFFFF, wt.HANDLE(-1).value):
            k32.CloseHandle(h)
            res["ok"] = True
            res["err"] = 0
        else:
            res["err"] = err
        res["done"] = True

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    t.join(timeout_s)
    return res


def _query_locking_apps_bounded(target_path: str, timeout_s: float = 1.2) -> list[str]:
    """Query Windows Restart Manager (`rstrtmgr.dll`) in a bounded daemon thread for locking app names."""
    import threading
    if sys.platform != "win32":
        return []
    found: list[str] = []

    def _worker():
        try:
            import ctypes
            import ctypes.wintypes as wt
            rm = ctypes.windll.rstrtmgr
            sess = wt.DWORD()
            key = (ctypes.c_wchar * 64)()
            if rm.RmStartSession(ctypes.byref(sess), 0, key) != 0:
                return
            try:
                arr = (wt.LPCWSTR * 1)(target_path)
                rm.RmRegisterResources(sess, 1, arr, 0, None, 0, None)
                needed, count, reason = wt.DWORD(0), wt.DWORD(16), wt.DWORD(0)

                class RM_UNIQUE_PROCESS(ctypes.Structure):
                    _fields_ = [("dwProcessId", wt.DWORD), ("ProcessStartTime", wt.FILETIME)]

                class RM_PROCESS_INFO(ctypes.Structure):
                    _fields_ = [
                        ("Process", RM_UNIQUE_PROCESS),
                        ("strAppName", ctypes.c_wchar * 256),
                        ("strServiceShortName", wt.WCHAR * 64),
                        ("ApplicationType", wt.DWORD),
                        ("AppStatus", wt.ULONG),
                        ("TSSessionId", wt.DWORD),
                        ("bRestartable", wt.BOOL),
                    ]

                infos = (RM_PROCESS_INFO * 16)()
                if rm.RmGetList(sess, ctypes.byref(needed), ctypes.byref(count), infos, ctypes.byref(reason)) == 0:
                    for i in range(count.value):
                        nm = str(infos[i].strAppName or "").strip()
                        pid = int(infos[i].Process.dwProcessId)
                        if nm:
                            found.append(f"{nm} (PID {pid})")
            finally:
                rm.RmEndSession(sess)
        except Exception:
            pass

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    t.join(timeout_s)
    return found


def force_unlock_and_delete_file(file_path, delete_companions: bool = False) -> tuple[bool, str]:
    """Unlock in-app `QMediaPlayer` + stuck Windows `dllhost.exe` COM Surrogate thumbnail locks and
    delete `file_path` (plus optional `.srt` / `.post.txt` companions) without ever freezing the UI."""
    from pathlib import Path
    import stat
    import threading
    import time

    p = Path(str(file_path or "").strip())
    if not str(p):
        return False, "Đường dẫn tệp trống."

    _release_inapp_player_locks(str(p))

    def _delete_companions_of(base_p: Path):
        if not delete_companions or not base_p.parent.is_dir():
            return
        stem = base_p.stem
        for ext in (".srt", ".vi.srt", ".en.srt", ".zh.srt", ".post.txt", ".textedit.json"):
            cand = base_p.with_name(f"{stem}{ext}")
            try:
                if cand.is_file():
                    cand.unlink()
            except OSError:
                pass
        thumb = base_p.with_name(f"{stem}_thumbnail.jpg")
        try:
            if thumb.is_file():
                thumb.unlink()
        except OSError:
            pass

    pr = _probe_win32_delete_ready(str(p), timeout_s=1.2)
    if pr["done"] and pr["err"] in (2, 3):
        _delete_companions_of(p)
        return True, "Tệp không còn trên ổ đĩa (đã dọn sạch khỏi danh sách)."

    unlocked_surrogate = False
    if (not pr["done"]) or (not pr["ok"]):
        n_k = recycle_stuck_shell_thumbnail_surrogates()
        if n_k > 0:
            unlocked_surrogate = True
            time.sleep(0.35)
        pr = _probe_win32_delete_ready(str(p), timeout_s=1.2)
        if pr["done"] and pr["err"] in (2, 3):
            # File was in NTFS DELETE_PENDING state and finished deleting the instant dllhost released it!
            _delete_companions_of(p)
            return True, "Đã gỡ khóa tiến trình Thumbnail Windows bị kẹt và xóa hoàn tất tệp video!"

    if not pr["done"]:
        apps = _query_locking_apps_bounded(str(p), timeout_s=1.0)
        who = ", ".join(apps) if apps else "Windows Explorer / Trình phát video"
        return False, f"Tệp đang bị giữ khóa nhân hệ thống bởi: {who}. Hãy đóng cửa sổ đang mở tệp này rồi thử lại."

    del_res = {"done": False, "ok": False, "msg": ""}

    def _do_unlink():
        try:
            try:
                os.chmod(str(p), stat.S_IWRITE)
            except OSError:
                pass
            if os.path.exists(str(p)):
                os.unlink(str(p))
            del_res["ok"] = True
        except Exception as exc:
            del_res["msg"] = str(exc)
        finally:
            del_res["done"] = True

    t_del = threading.Thread(target=_do_unlink, daemon=True)
    t_del.start()
    t_del.join(2.0)

    if del_res["done"] and del_res["ok"]:
        _delete_companions_of(p)
        if unlocked_surrogate:
            return True, "Đã tự động gỡ khóa Thumbnail Windows và xóa tệp video thành công!"
        return True, "Đã xóa tệp video khỏi máy thành công."

    apps = _query_locking_apps_bounded(str(p), timeout_s=1.0)
    if apps:
        return False, f"Không thể xóa vì tệp đang được mở bởi: {', '.join(apps)}. Hãy đóng ứng dụng đó trước."
    detail = del_res["msg"] or f"Mã lỗi WinError {pr['err']}"
    return False, f"Không thể xóa tệp ({detail}) — hãy kiểm tra trình phát video đang mở."
