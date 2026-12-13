"""FFmpeg helpers with optional GPU hardware-accelerated frame decoding (`cuda` / `d3d11va`)."""
import json
import os
import subprocess
import sys
import numpy as np

CREATE_NO_WINDOW = 0x08000000 if hasattr(subprocess, "STARTUPINFO") else 0
BELOW_NORMAL_PRIORITY = 0x00004000 if sys.platform == "win32" else 0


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
    return {
        "width": w, "height": h, "fps": fps,
        "fps_str": v.get("avg_frame_rate") if v.get("avg_frame_rate", "0/0") != "0/0" else v.get("r_frame_rate"),
        "duration": float(info["format"].get("duration", 0) or 0),
        "has_audio": a is not None,
    }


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
    else:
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
    vf = f"fps={fps},scale={width}:{height},crop={crop_w}:{crop_h}:{crop_x}:{crop_y}"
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
