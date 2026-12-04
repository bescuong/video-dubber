"""1,800+ Site Media Downloader Engine (yt-dlp + aria2c + gallery-dl + Deno + Live Chat + Extension Bridge).

Implements full K-Media Downloader capabilities:
- 1,800+ video/audio sites (144p..8K HDR 60fps, exact stream picker, universal MP4 H.264 GPU conversion)
- 300+ photo/album/post sites via gallery-dl (all or latest N posts / last N days)
- Playlist & Channel smart history (remembers downloaded video IDs so only new videos are ticked)
- Multi-connection turbo downloads via aria2c with automatic single-stream fallback
- Time-range cutting, Chapter splitting, YouTube SponsorBlock, Livestream recording & Live Chat CSV/JSON
- Persistent Download Queue across restarts + Local HTTP Bridge (127.0.0.1:19527) for Chrome/Edge/Brave Extension
"""
from __future__ import annotations

import csv
import http.server
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

from . import ext_tools, media, security

APP_DATA_DIR = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming")) / "VideoDubber"
HISTORY_FILE = APP_DATA_DIR / "download_history.json"
QUEUE_FILE = APP_DATA_DIR / "download_queue.json"
DOWNLOADER_CFG_FILE = APP_DATA_DIR / "downloader_settings.json"
TEMP_COOKIE_DIR = Path(tempfile.gettempdir()) / "VideoDubber_ExtCookies"

BRIDGE_PORT = 19527


@dataclass
class DownloaderSettings:
    save_dir: str = str(Path.home() / "Downloads" / "VideoDubber")
    filename_template: str = "%(title).120B.%(ext)s"
    file_date_mode: str = "downloaded"   # "downloaded" | "posted"
    max_concurrent: int = 3
    use_aria2: bool = True
    ytdlp_nightly: bool = False
    proxy_url: str = ""
    speed_limit_kbps: int = 0            # 0 = unlimited
    concurrent_fragments: int = 8
    impersonate_browser: str = ""        # "" | "chrome" | "edge" | "firefox" | "safari"
    remove_sponsors: bool = False        # YouTube SponsorBlock
    embed_metadata: bool = True
    embed_thumbnail: bool = True
    embed_chapters: bool = True
    embed_subs: bool = False
    sub_langs: str = "vi,en"
    clipboard_watch: bool = False
    shutdown_when_done: bool = False

    def save(self):
        APP_DATA_DIR.mkdir(parents=True, exist_ok=True)
        DOWNLOADER_CFG_FILE.write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls) -> "DownloaderSettings":
        if DOWNLOADER_CFG_FILE.is_file():
            try:
                raw = json.loads(DOWNLOADER_CFG_FILE.read_text(encoding="utf-8"))
                known = {k: v for k, v in raw.items() if k in cls.__dataclass_fields__}
                return cls(**known)
            except Exception:
                pass
        return cls()


@dataclass
class DownloadTaskSpec:
    task_id: str
    url: str
    title: str = ""
    media_mode: str = "video_mp4_h264"   # video_mp4_h264 | video_original | video_only | audio | photos
    quality_height: int = 1080           # 0 = best (8K/4K), 2160, 1440, 1080, 720, 480, 360...
    exact_format_spec: str = ""          # e.g. "137+140" from Choose Streams dialog
    audio_format: str = "mp3"            # mp3 | m4a | aac | opus | flac | wav
    audio_bitrate: str = "192K"          # 128K | 192K | 256K | 320K
    save_dir: str = ""
    custom_filename: str = ""
    clip_start: str = ""                 # e.g. "00:01:15"
    clip_end: str = ""                   # e.g. "00:03:40"
    split_chapters: bool = False
    selected_chapters: List[str] = field(default_factory=list)
    photos_limit: int = 0                # 0 = all, or latest N posts
    photos_days: int = 0                 # 0 = all, or last N days
    live_from_start: bool = False
    cookie_file: str = ""
    auto_action_after: str = "none"      # "none" | "dub" | "reup" | "dub_and_reup" | "upload"
    status: str = "queued"               # queued | downloading | paused | done | error | cancelled
    progress: float = 0.0
    speed_text: str = ""
    output_path: str = ""
    video_id_key: str = ""
    error_msg: str = ""
    log_lines: List[str] = field(default_factory=list)


# =============================================================================
# DOWNLOAD HISTORY & PERSISTENT QUEUE
# =============================================================================
def _load_history_set() -> set[str]:
    if HISTORY_FILE.is_file():
        try:
            data = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return set(str(x) for x in data)
        except Exception:
            pass
    return set()


def mark_video_downloaded(vid_key: str, file_path: str = "", title: str = "", url: str = ""):
    """Record downloaded item in history (for Playlist grey-out) and unified Library."""
    if not vid_key:
        return
    APP_DATA_DIR.mkdir(parents=True, exist_ok=True)
    hist = _load_history_set()
    hist.add(vid_key)
    HISTORY_FILE.write_text(json.dumps(sorted(hist), ensure_ascii=False, indent=2), encoding="utf-8")

    # Also register in unified Media Library if social_hub is present
    if file_path and os.path.isfile(file_path):
        try:
            from . import social_hub
            social_hub.register_library_item(
                file_path=file_path,
                title=title or Path(file_path).stem,
                source_url=url,
                video_id_key=vid_key,
                kind="downloaded",
            )
        except Exception:
            pass


def is_already_downloaded(extractor: str, vid_id: str) -> bool:
    if not vid_id:
        return False
    key = f"{(extractor or 'site').lower()}:{vid_id}"
    return key in _load_history_set()


def save_persistent_queue(tasks: List[DownloadTaskSpec]):
    APP_DATA_DIR.mkdir(parents=True, exist_ok=True)
    serial = []
    for t in tasks:
        d = asdict(t)
        d["log_lines"] = d.get("log_lines", [])[-30:]
        # Reset mid-flight 'downloading' to 'queued' so next launch resumes cleanly
        if d["status"] == "downloading":
            d["status"] = "queued"
        serial.append(d)
    QUEUE_FILE.write_text(json.dumps(serial, ensure_ascii=False, indent=2), encoding="utf-8")


def load_persistent_queue() -> List[DownloadTaskSpec]:
    if not QUEUE_FILE.is_file():
        return []
    try:
        raw = json.loads(QUEUE_FILE.read_text(encoding="utf-8"))
        out = []
        known_f = set(DownloadTaskSpec.__dataclass_fields__.keys())
        for item in raw:
            if isinstance(item, dict):
                clean = {k: v for k, v in item.items() if k in known_f}
                out.append(DownloadTaskSpec(**clean))
        return out
    except Exception:
        return []


# =============================================================================
# URL & STREAM ANALYZER
# =============================================================================
def extract_urls_from_text(text: str) -> List[str]:
    """Extract one or multiple HTTP(S) URLs from pasted text or dropped .txt/.url content."""
    urls = []
    seen = set()
    for m in re.finditer(r"https?://[^\s<>\"']+", text or ""):
        u = m.group(0).rstrip(".,;)]}")
        if u not in seen:
            seen.add(u)
            urls.append(u)
    return urls


def _resolve_cookie_for_url(url: str, explicit_cookie: str = "") -> str:
    if explicit_cookie and os.path.isfile(explicit_cookie):
        return explicit_cookie
    # Check temporary cookies sent from Chrome/Edge/Brave Extension
    host = (urllib.parse.urlparse(url).hostname or "").lower().lstrip("www.")
    if TEMP_COOKIE_DIR.is_dir() and host:
        for cf in TEMP_COOKIE_DIR.glob("*.txt"):
            if cf.stem in host or host.endswith(cf.stem):
                return str(cf)
    # Check signed-in platform accounts from social_hub
    try:
        from . import social_hub
        cpath = social_hub.get_default_cookie_for_url(url)
        if cpath and os.path.isfile(cpath):
            return cpath
    except Exception:
        pass
    return ""


def analyze_media_url(
    url: str,
    cfg: Optional[DownloaderSettings] = None,
    cookie_file: str = "",
    log: Optional[Callable[[str], None]] = None,
    cancelled: Optional[Callable[[], bool]] = None,
) -> dict:
    """Inspect a URL via yt-dlp (with gallery-dl fallback for photo posts).

    Returns normalized dict:
      `kind`: 'video' | 'playlist' | 'photos'
      `title`, `uploader`, `duration`, `thumbnail`, `webpage_url`, `is_live`
      `qualities`: `[{'height': 1080, 'label': '1080p Full HD (60fps) ~ 84.2 MB', 'size_mb': 84.2}, ...]`
      `streams`: full video & audio stream list for 'Choose streams...'
      `chapters`: `[{'title': ..., 'start_time': ..., 'end_time': ...}]`
      `entries`: playlist items `[{'id', 'title', 'url', 'duration', 'already_downloaded', 'key'}]`
    """
    cfg = cfg or DownloaderSettings.load()
    ytdlp = ext_tools.ensure_ytdlp(nightly=cfg.ytdlp_nightly, log=log, cancelled=cancelled)
    if "youtube.com" in url.lower() or "youtu.be" in url.lower():
        ext_tools.ensure_deno(log=log, cancelled=cancelled)

    ff_dir = ext_tools.find_ffmpeg_dir()
    cfile = _resolve_cookie_for_url(url, cookie_file)

    cmd = [
        str(ytdlp),
        "--dump-single-json",
        "--no-warnings",
        "--flat-playlist",
        "--socket-timeout", "20",
    ]
    if ff_dir:
        cmd += ["--ffmpeg-location", ff_dir]
    if cfile:
        cmd += ["--cookies", cfile]
    if cfg.proxy_url.strip():
        cmd += ["--proxy", cfg.proxy_url.strip()]
    if cfg.impersonate_browser:
        cmd += ["--impersonate", cfg.impersonate_browser]
    cmd += ["--", security.validate_safe_http_url(url)]

    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", creationflags=flags)

    if proc.returncode != 0 or not (proc.stdout or "").strip():
        # Fallback: check if gallery-dl recognizes it as a photo album / social post
        try:
            gdl = ext_tools.ensure_gallery_dl(log=log, cancelled=cancelled)
            gcmd = [str(gdl), "--dump-json", "--range", "1-15"]
            if cfile:
                gcmd += ["--cookies", cfile]
            gcmd.append(url)
            gp = subprocess.run(
                gcmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=25, creationflags=flags
            )
            if gp.returncode == 0 and (gp.stdout or "").strip():
                return {
                    "kind": "photos",
                    "title": f"Bài đăng / Album ảnh ({urllib.parse.urlparse(url).hostname})",
                    "uploader": urllib.parse.urlparse(url).hostname or "",
                    "duration": 0.0,
                    "thumbnail": "",
                    "webpage_url": url,
                    "is_live": False,
                    "qualities": [],
                    "streams": [],
                    "chapters": [],
                    "entries": [],
                    "video_id_key": f"gallery:{hash(url) & 0xFFFFFFFF:08x}",
                }
        except Exception:
            pass
        err_tail = (proc.stderr or proc.stdout or "Không đọc được liên kết").strip().splitlines()[-1:]
        if any(d in url.lower() for d in ("douyin.com", "iesdouyin.com")):
            raise RuntimeError(
                "Douyin (抖音) yêu cầu phiên trình duyệt thật (Fresh Cookies) để đọc chi tiết video.\n"
                "👉 Bạn có thể bấm thẳng nút '⬇ Tải Ngay' (ứng dụng sẽ tự mở phiên trình duyệt Douyin để lấy luồng tải), "
                "hoặc thêm tài khoản tại '🌐 Đa Kênh & Xu Hướng' ➔ '🔐 Tài Khoản Các Trang' ➔ 'Douyin (抖音)'!"
            )
        raise RuntimeError(
            f"Không phân tích được liên kết: {err_tail[0] if err_tail else 'Lỗi không xác định'}\n"
            "👉 Nếu đây là bài đăng riêng tư / giới hạn độ tuổi hoặc YouTube yêu cầu xác minh, "
            "hãy đăng nhập tài khoản trong thẻ '🌐 Đa Kênh & Xu Hướng' (hoặc gửi từ Tiện ích trình duyệt)."
        )

    info = json.loads(proc.stdout.strip().splitlines()[-1])

    # Playlist or Channel
    if info.get("_type") in ("playlist", "multi_video") or isinstance(info.get("entries"), list):
        hist = _load_history_set()
        entries = []
        extractor = (info.get("extractor_key") or info.get("extractor") or "playlist").lower()
        for idx, ent in enumerate(info.get("entries") or []):
            if not ent:
                continue
            eid = str(ent.get("id") or idx)
            e_ext = (ent.get("ie_key") or ent.get("extractor") or extractor).lower()
            vkey = f"{e_ext}:{eid}"
            e_url = ent.get("url") or ent.get("webpage_url") or ""
            if e_url and not e_url.startswith("http"):
                if "youtube" in e_ext:
                    e_url = f"https://www.youtube.com/watch?v={eid}"
            entries.append({
                "index": idx + 1,
                "id": eid,
                "title": ent.get("title") or f"Video #{idx + 1}",
                "url": e_url or url,
                "duration": float(ent.get("duration") or 0.0),
                "already_downloaded": vkey in hist,
                "key": vkey,
            })
        return {
            "kind": "playlist",
            "title": info.get("title") or "Danh sách phát / Kênh",
            "uploader": info.get("uploader") or info.get("channel") or "",
            "duration": sum(x["duration"] for x in entries),
            "thumbnail": (info.get("thumbnails") or [{}])[-1].get("url", ""),
            "webpage_url": info.get("webpage_url") or url,
            "is_live": False,
            "qualities": [],
            "streams": [],
            "chapters": [],
            "entries": entries,
            "video_id_key": "",
        }

    # Single Video / Audio / Live Stream
    formats = info.get("formats") or []
    best_audio_bytes = 0
    streams = []
    by_height: Dict[int, dict] = {}

    for f in formats:
        vcodec = f.get("vcodec") or "none"
        acodec = f.get("acodec") or "none"
        fsize = int(f.get("filesize") or f.get("filesize_approx") or 0)
        if vcodec == "none" and acodec != "none":
            best_audio_bytes = max(best_audio_bytes, fsize)

        if vcodec != "none" or acodec != "none":
            streams.append({
                "format_id": str(f.get("format_id", "")),
                "ext": f.get("ext", ""),
                "vcodec": vcodec,
                "acodec": acodec,
                "height": int(f.get("height") or 0),
                "fps": float(f.get("fps") or 0),
                "dynamic_range": f.get("dynamic_range") or "SDR",
                "language": f.get("language") or "",
                "tbr": float(f.get("tbr") or 0),
                "size_mb": round(fsize / (1024 * 1024), 1) if fsize > 0 else 0.0,
            })

        if vcodec != "none" and f.get("height"):
            h = int(f["height"])
            fps = float(f.get("fps") or 30)
            hdr = f.get("dynamic_range") or "SDR"
            est_total = fsize + (0 if acodec != "none" else best_audio_bytes)
            cur = by_height.get(h)
            score = (fps, 1 if hdr != "SDR" else 0, est_total)
            if cur is None or score > cur["_score"]:
                tag_parts = [f"{h}p"]
                if h >= 4320:
                    tag_parts.append("8K")
                elif h >= 2160:
                    tag_parts.append("4K")
                elif h >= 1440:
                    tag_parts.append("2K")
                elif h >= 1080:
                    tag_parts.append("Full HD")
                elif h >= 720:
                    tag_parts.append("HD")
                if fps >= 50:
                    tag_parts.append(f"{int(round(fps))}fps")
                if hdr and hdr != "SDR":
                    tag_parts.append(hdr)
                sz_str = f" ~ {est_total / (1024 * 1024):.1f} MB" if est_total > 0 else ""
                by_height[h] = {
                    "height": h,
                    "label": " ".join(tag_parts) + sz_str,
                    "size_mb": round(est_total / (1024 * 1024), 1) if est_total > 0 else 0.0,
                    "_score": score,
                }

    qualities = [
        {k: v for k, v in item.items() if k != "_score"}
        for _, item in sorted(by_height.items(), key=lambda kv: kv[0], reverse=True)
    ]

    extractor = (info.get("extractor_key") or info.get("extractor") or "site").lower()
    vid_id = str(info.get("id") or "")
    vkey = f"{extractor}:{vid_id}" if vid_id else ""

    return {
        "kind": "video",
        "title": info.get("title") or "Video không tiêu đề",
        "description": info.get("description") or "",
        "tags": info.get("tags") or [],
        "uploader": info.get("uploader") or info.get("channel") or "",
        "duration": float(info.get("duration") or 0.0),
        "thumbnail": info.get("thumbnail") or "",
        "webpage_url": info.get("webpage_url") or url,
        "is_live": bool(info.get("is_live")),
        "qualities": qualities,
        "streams": streams,
        "chapters": info.get("chapters") or [],
        "subtitles": list((info.get("subtitles") or {}).keys()),
        "entries": [],
        "video_id_key": vkey,
        "already_downloaded": vkey in _load_history_set() if vkey else False,
    }


# =============================================================================
# CORE DOWNLOAD EXECUTION (VIDEO / AUDIO / PHOTOS / LIVESTREAM)
# =============================================================================
_PROG_RE = re.compile(r"\[download\]\s+(\d+(?:\.\d+)?)%.*?at\s+([^\s]+)")


def _convert_to_universal_mp4_h264(src_file: Path, use_gpu: bool = True, log: Optional[Callable[[str], None]] = None) -> Path:
    """Ensure downloaded file plays everywhere (TV, phone, car, Premiere/CapCut) as MP4 H.264 AAC."""
    try:
        ffprobe_out = media.run([
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=codec_name,pix_fmt", "-of", "json", str(src_file)
        ])
        sdata = json.loads(ffprobe_out).get("streams", [{}])[0]
        vcodec = (sdata.get("codec_name") or "").lower()
        pix = (sdata.get("pix_fmt") or "").lower()
    except Exception:
        vcodec, pix = "", ""

    target_mp4 = src_file.with_suffix(".mp4")
    if src_file.suffix.lower() == ".mp4" and vcodec == "h264" and "10le" not in pix:
        return src_file

    if log:
        log(f"🔄 Đang chuyển đổi ({vcodec or src_file.suffix} ➔ MP4 H.264 tương thích mọi thiết bị bằng GPU)...")

    tmp_out = src_file.with_name(src_file.stem + "._h264_tmp.mp4")
    from .pipeline import _pick_encoder, _enc_args
    info = media.probe(str(src_file))
    enc = _pick_encoder(use_gpu, info["width"], info["height"])
    enc_flags = _enc_args(enc, 20, info["width"], info["height"], info["fps"])

    cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(src_file)] + enc_flags + [
        "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(tmp_out)
    ]
    media.run(cmd)
    if tmp_out.is_file() and tmp_out.stat().st_size > 1024:
        try:
            src_file.unlink()
        except OSError:
            pass
        if target_mp4.exists():
            target_mp4.unlink()
        tmp_out.replace(target_mp4)
        return target_mp4
    return src_file


def _download_bilibili_html5_fallback(
    url: str,
    save_dir: Path,
    custom_filename: str = "",
    on_progress: Optional[Callable[[float, str], None]] = None,
    on_log: Optional[Callable[[str], None]] = None,
    stop_flag: Optional[Callable[[], str]] = None,
) -> str:
    """Direct Bilibili guest-session MP4 downloader (`spi` buvid3/buvid4 + `platform=html5`) when
    Bilibili's Akamai DASH mirror rejects international IPs with HTTP 403."""
    m_bv = re.search(r"(BV[0-9A-Za-z]{10})", url)
    if not m_bv:
        raise RuntimeError("Không tìm thấy mã BV trong liên kết Bilibili.")
    bvid = m_bv.group(1)

    if on_log:
        on_log(f"🌐 Đang khởi tạo phiên khách Bilibili (buvid) để tải trực tiếp {bvid}...")

    ua = (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    )
    base_hdr = {"User-Agent": ua, "Referer": f"https://www.bilibili.com/video/{bvid}/"}
    ctx = ext_tools._ssl_contexts_for(url)[0]

    with urllib.request.urlopen(
        urllib.request.Request("https://api.bilibili.com/x/frontend/finger/spi", headers=base_hdr),
        timeout=12, context=ctx,
    ) as r_spi:
        spi = json.loads(r_spi.read().decode("utf-8")).get("data", {})
    ck = f"buvid3={spi.get('b_3', '')}; buvid4={spi.get('b_4', '')}"
    api_hdr = {**base_hdr, "Cookie": ck}

    with urllib.request.urlopen(
        urllib.request.Request(f"https://api.bilibili.com/x/web-interface/view?bvid={bvid}", headers=api_hdr),
        timeout=12, context=ctx,
    ) as r_v:
        vdata = json.loads(r_v.read().decode("utf-8")).get("data") or {}

    cid = vdata.get("cid")
    if not cid:
        raise RuntimeError("Không đọc được thông tin luồng phát từ Bilibili.")
    raw_title = custom_filename.strip() or vdata.get("title") or bvid
    safe_title = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", raw_title).strip(" ._")[:110] or bvid

    play_url = (
        f"https://api.bilibili.com/x/player/playurl?bvid={bvid}&cid={cid}"
        "&qn=80&fnval=1&platform=html5&high_quality=1"
    )
    with urllib.request.urlopen(urllib.request.Request(play_url, headers=api_hdr), timeout=12, context=ctx) as r_p:
        pdata = json.loads(r_p.read().decode("utf-8")).get("data") or {}
    durls = pdata.get("durl") or []
    if not durls or not durls[0].get("url"):
        raise RuntimeError("Bilibili không trả về luồng MP4 trực tiếp cho video này.")

    stream_url = durls[0]["url"]
    out_file = save_dir / f"{safe_title}.mp4"
    tmp_part = save_dir / f"{safe_title}.mp4.part"

    t0 = time.time()
    downloaded = 0
    with urllib.request.urlopen(urllib.request.Request(stream_url, headers=base_hdr), timeout=45, context=ctx) as resp:
        total = int(resp.headers.get("Content-Length", "0") or 0)
        with open(tmp_part, "wb") as out_f:
            while True:
                if stop_flag and stop_flag() == "cancel":
                    raise InterruptedError("Đã hủy lượt tải")
                buf = resp.read(256 * 1024)
                if not buf:
                    break
                out_f.write(buf)
                downloaded += len(buf)
                if on_progress and total > 0:
                    spd_mb = (downloaded / (1024 * 1024)) / max(0.1, time.time() - t0)
                    on_progress(min(98.0, downloaded * 100.0 / total), f"{spd_mb:.1f} MB/s")

    if out_file.exists():
        out_file.unlink(missing_ok=True)
    tmp_part.replace(out_file)
    return str(out_file)


def _download_douyin_browser_fallback(
    url: str,
    save_dir: Path,
    custom_filename: str = "",
    on_progress: Optional[Callable[[float, str], None]] = None,
    on_log: Optional[Callable[[str], None]] = None,
    stop_flag: Optional[Callable[[], str]] = None,
) -> Tuple[str, str, str]:
    """Open Douyin in the user's isolated visible Edge/Chrome profile to obtain fresh cookies,
    resolve Hot Topic / short-share URLs to canonical `/video/<id>`, and stream `<video>` MP4 directly.
    Returns `(saved_mp4_path_or_empty, fresh_cookie_file, resolved_video_url)`."""
    from . import social_hub

    browser_exe = social_hub.find_chromium_browser()
    if not browser_exe:
        raise RuntimeError(
            "Không tìm thấy trình duyệt Microsoft Edge hoặc Chrome để xác thực Cookie Douyin."
        )

    prof_dir, cookie_path, acc_id = social_hub.get_or_create_platform_profile("douyin")
    port = social_hub._pick_free_port()

    if on_log:
        on_log(
            "🌐 Đang mở phiên trình duyệt Douyin để làm mới Cookie & lấy luồng video gốc...\n"
            "👉 Nếu lần đầu mở Douyin hiện bảng đăng nhập hoặc xác minh, bạn chỉ cần đóng popup / xác nhận trực tiếp trên cửa sổ trình duyệt!"
        )

    cmd = [
        browser_exe,
        f"--user-data-dir={prof_dir}",
        f"--remote-debugging-port={port}",
        "--no-first-run",
        "--no-default-browser-check",
        "--mute-audio",
        "--new-window",
        security.validate_safe_http_url(url),
    ]
    proc = subprocess.Popen(cmd)

    js_probe = r"""
    (() => {
        const href = location.href || '';
        const isTopicOrSearch = /douyin\.com\/(search|hot)\b/.test(href) && !/[?&]modal_id=\d{18,20}/.test(href);
        let firstCardVid = '';
        if (isTopicOrSearch) {
            for (const a of document.querySelectorAll('a[href]')) {
                const h = a.href || a.getAttribute('href') || '';
                const m = h.match(/\/video\/(\d{18,20})/) || h.match(/[?&]modal_id=(\d{18,20})/);
                if (m) { firstCardVid = m[1]; break; }
            }
        }
        const mCur = href.match(/\/video\/(\d{18,20})/) || href.match(/[?&]modal_id=(\d{18,20})/);
        const curVid = mCur ? mCur[1] : '';
        const srcs = [];
        for (const v of document.querySelectorAll('video')) {
            if (v.currentSrc && /^https?:\/\//.test(v.currentSrc)) srcs.push(v.currentSrc);
            if (v.src && /^https?:\/\//.test(v.src)) srcs.push(v.src);
            for (const s of v.querySelectorAll('source')) {
                if (s.src && /^https?:\/\//.test(s.src)) srcs.push(s.src);
            }
        }
        const hasVideoEl = document.querySelectorAll('video').length > 0;
        return JSON.stringify({
            href: href,
            isTopicOrSearch: isTopicOrSearch,
            firstCardVid: firstCardVid,
            curVid: curVid,
            srcs: Array.from(new Set(srcs)),
            hasVideoEl: hasVideoEl,
            title: document.title || '',
            ua: navigator.userAgent || ''
        });
    })()
    """

    captured_cookies: List[dict] = []
    media_srcs: List[str] = []
    resolved_url = url
    page_title = ""
    browser_ua = (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    )
    navigated_topic = False
    video_ready_ticks = 0
    t0 = time.time()

    try:
        while proc.poll() is None:
            if stop_flag and stop_flag() == "cancel":
                proc.terminate()
                raise InterruptedError("Đã hủy lượt tải")
            if time.time() - t0 > 120:
                break
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/json", timeout=1.5) as r:
                    tabs = json.loads(r.read().decode("utf-8"))
                page_tabs = [t for t in tabs if t.get("type") == "page" and t.get("webSocketDebuggerUrl")]
                if page_tabs:
                    ws_u = page_tabs[0]["webSocketDebuggerUrl"]
                    ck_res = social_hub._cdp_call(ws_u, "Network.getAllCookies", timeout=3.0)
                    if ck_res.get("cookies"):
                        captured_cookies = ck_res["cookies"]

                    ev = social_hub._cdp_call(ws_u, "Runtime.evaluate", {"expression": js_probe, "returnByValue": True}, timeout=3.5)
                    pinfo = json.loads(((ev.get("result") or {}).get("value")) or "{}")
                    if pinfo.get("ua"):
                        browser_ua = pinfo["ua"]

                    if pinfo.get("isTopicOrSearch") and pinfo.get("firstCardVid") and not navigated_topic:
                        navigated_topic = True
                        target_v = f"https://www.douyin.com/video/{pinfo['firstCardVid']}"
                        resolved_url = target_v
                        if on_log:
                            on_log(f"🎯 Đã chọn video dẫn đầu xu hướng Douyin: {target_v}")
                        social_hub._cdp_call(ws_u, "Page.navigate", {"url": target_v}, timeout=3.0)
                        time.sleep(1.5)
                        continue

                    if pinfo.get("curVid"):
                        resolved_url = f"https://www.douyin.com/video/{pinfo['curVid']}"
                    if pinfo.get("title"):
                        clean_t = re.sub(r"\s*-\s*抖音.*$", "", pinfo["title"]).strip()
                        if clean_t and clean_t != "抖音":
                            page_title = clean_t

                    if pinfo.get("srcs"):
                        media_srcs = pinfo["srcs"]
                        try:
                            social_hub._cdp_call(ws_u, "Browser.close", timeout=2.0)
                        except Exception:
                            pass
                        break
                    elif pinfo.get("hasVideoEl") and pinfo.get("curVid"):
                        video_ready_ticks += 1
                        if video_ready_ticks >= 5:
                            try:
                                social_hub._cdp_call(ws_u, "Browser.close", timeout=2.0)
                            except Exception:
                                pass
                            break
            except Exception:
                pass
            time.sleep(1.0)
    finally:
        if proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass

    fresh_cfile = ""
    if captured_cookies:
        fresh_cfile = social_hub.save_captured_cookies_for_platform(
            "douyin", acc_id, prof_dir, cookie_path, captured_cookies
        )

    cookie_hdr = "; ".join(
        f"{c.get('name')}={c.get('value')}"
        for c in captured_cookies
        if c.get("name") and c.get("value") is not None
    )
    raw_stem = custom_filename.strip() or page_title or f"douyin_{int(time.time())}"
    raw_stem = re.sub(r"^🔥\s*\[Top\s*#\d+\]\s*", "", raw_stem).strip()
    safe_title = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", raw_stem).strip(" ._")[:110] or "douyin_video"

    for s_url in media_srcs:
        try:
            ctx = ext_tools._ssl_contexts_for(s_url)[0]
            hdr = {
                "User-Agent": browser_ua,
                "Referer": "https://www.douyin.com/",
                "Accept": "*/*",
            }
            if cookie_hdr:
                hdr["Cookie"] = cookie_hdr
            out_file = save_dir / f"{safe_title}.mp4"
            tmp_part = save_dir / f"{safe_title}.mp4.part"
            dl_t0 = time.time()
            downloaded = 0
            with urllib.request.urlopen(urllib.request.Request(s_url, headers=hdr), timeout=45, context=ctx) as resp:
                ct = (resp.headers.get("Content-Type") or "").lower()
                if "text/html" in ct or "application/json" in ct:
                    continue
                total = int(resp.headers.get("Content-Length", "0") or 0)
                with open(tmp_part, "wb") as out_f:
                    while True:
                        if stop_flag and stop_flag() == "cancel":
                            raise InterruptedError("Đã hủy lượt tải")
                        buf = resp.read(256 * 1024)
                        if not buf:
                            break
                        out_f.write(buf)
                        downloaded += len(buf)
                        if on_progress and total > 0:
                            spd_mb = (downloaded / (1024 * 1024)) / max(0.1, time.time() - dl_t0)
                            on_progress(min(97.0, downloaded * 100.0 / total), f"{spd_mb:.1f} MB/s")
            if tmp_part.is_file() and tmp_part.stat().st_size > 32 * 1024:
                if out_file.exists():
                    out_file.unlink(missing_ok=True)
                tmp_part.replace(out_file)
                return str(out_file), fresh_cfile, resolved_url
            else:
                tmp_part.unlink(missing_ok=True)
        except InterruptedError:
            raise
        except Exception:
            continue

    return "", fresh_cfile, resolved_url


def execute_download_task(
    task: DownloadTaskSpec,
    cfg: Optional[DownloaderSettings] = None,
    on_progress: Optional[Callable[[float, str], None]] = None,
    on_log: Optional[Callable[[str], None]] = None,
    stop_flag: Optional[Callable[[], str]] = None,  # returns "" | "cancel" | "stop_save"
) -> str:
    """Run a single download task (`video`, `audio`, or `photos`). Returns saved file/folder path."""
    cfg = cfg or DownloaderSettings.load()
    save_dir = Path(task.save_dir or cfg.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    cfile = _resolve_cookie_for_url(task.url, task.cookie_file)

    def _emit_log(msg: str):
        task.log_lines.append(msg)
        if on_log:
            on_log(msg)

    # 1. Photos & Social Posts Mode (gallery-dl)
    if task.media_mode == "photos":
        gdl = ext_tools.ensure_gallery_dl(log=_emit_log)
        gcmd = [str(gdl), "-d", str(save_dir)]
        if cfile:
            gcmd += ["--cookies", cfile]
        if cfg.proxy_url.strip():
            gcmd += ["--proxy", cfg.proxy_url.strip()]
        if task.photos_limit > 0:
            gcmd += ["--range", f"1-{task.photos_limit}"]
        if task.photos_days > 0:
            cutoff = time.strftime("%Y-%m-%d", time.localtime(time.time() - task.photos_days * 86400))
            gcmd += ["--filter", f"date >= datetime.fromisoformat('{cutoff}')"]
        gcmd.append(task.url)

        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        p = subprocess.Popen(gcmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", creationflags=flags)
        count = 0
        assert p.stdout is not None
        for line in p.stdout:
            if stop_flag and stop_flag() == "cancel":
                p.terminate()
                raise InterruptedError("Đã hủy tải ảnh")
            s = line.strip()
            if s:
                count += 1
                _emit_log(s)
                if on_progress:
                    on_progress(min(95.0, count * 5.0), f"Đã lưu {count} tệp")
        p.wait()
        if p.returncode != 0 and count == 0:
            raise RuntimeError("Không tải được ảnh từ bài đăng này.")
        if on_progress:
            on_progress(100.0, f"Hoàn tất ({count} ảnh)")
        task.output_path = str(save_dir)
        return str(save_dir)

    # 2. Video / Audio / Livestream via yt-dlp (+ optional aria2c turbo)
    ytdlp = ext_tools.ensure_ytdlp(nightly=cfg.ytdlp_nightly, log=_emit_log)
    ff_dir = ext_tools.find_ffmpeg_dir()
    is_bilibili = any(d in task.url.lower() for d in ("bilibili.com", "b23.tv"))
    is_douyin = any(d in task.url.lower() for d in ("douyin.com", "iesdouyin.com"))
    is_douyin_topic = is_douyin and bool(re.search(r"douyin\.com/(search|hot)\b", task.url.lower()))
    # Bilibili & Douyin CDNs reject multi-connection aria2 without Referer/Cookie; skip aria2 on both
    aria2_exe = (
        ext_tools.ensure_aria2(log=_emit_log)
        if (cfg.use_aria2 and not is_bilibili and not is_douyin and not task.live_from_start and not task.clip_start)
        else None
    )

    def _run_ytdlp_once(allow_aria2: bool, override_url: str = "", override_cookie: str = "") -> str:
        eff_url = override_url or task.url
        eff_cookie = override_cookie or cfile
        if task.custom_filename.strip():
            safe_stem = re.sub(r'[<>:"/\\|?*]+', "_", task.custom_filename.strip())[:110]
            out_tmpl = str(save_dir / f"{safe_stem}.%(ext)s")
        else:
            out_tmpl = str(save_dir / cfg.filename_template)

        print_after_file = Path(tempfile.gettempdir()) / f"vd_dl_out_{task.task_id}_{int(time.time()*1000)}.txt"
        cmd = [
            str(ytdlp),
            "--newline",
            "--no-playlist",
            "--windows-filenames",
            "--concurrent-fragments", str(max(1, cfg.concurrent_fragments)),
            "-o", out_tmpl,
            "--print-to-file", "after_move:filepath", str(print_after_file),
        ]
        if ff_dir:
            cmd += ["--ffmpeg-location", ff_dir]
        if eff_cookie:
            cmd += ["--cookies", eff_cookie]
        if cfg.proxy_url.strip():
            cmd += ["--proxy", cfg.proxy_url.strip()]
        if cfg.speed_limit_kbps > 0:
            cmd += ["--limit-rate", f"{cfg.speed_limit_kbps}K"]
        if cfg.impersonate_browser:
            cmd += ["--impersonate", cfg.impersonate_browser]
        if cfg.file_date_mode == "downloaded":
            cmd.append("--no-mtime")
        if cfg.embed_metadata:
            cmd.append("--embed-metadata")
        if cfg.embed_chapters:
            cmd.append("--embed-chapters")
        if cfg.embed_subs:
            cmd += ["--embed-subs", "--sub-langs", cfg.sub_langs or "vi,en"]
        if cfg.remove_sponsors:
            cmd += ["--sponsorblock-remove", "sponsor,intro,outro,selfpromo,interaction"]

        if allow_aria2 and aria2_exe and aria2_exe.is_file():
            cmd += [
                "--downloader", str(aria2_exe),
                "--downloader-args", "aria2c:-x 16 -s 16 -k 1M --file-allocation=none --summary-interval=1",
            ]

        # Format selection
        if task.exact_format_spec.strip():
            cmd += ["-f", task.exact_format_spec.strip()]
            if task.media_mode == "video_mp4_h264":
                cmd += ["--merge-output-format", "mp4"]
        elif task.media_mode == "audio":
            cmd += [
                "-f", "bestaudio/best",
                "-x",
                "--audio-format", task.audio_format,
                "--audio-quality", task.audio_bitrate,
            ]
            if cfg.embed_thumbnail and task.audio_format in ("mp3", "m4a", "flac", "opus"):
                cmd.append("--embed-thumbnail")
        elif task.media_mode == "video_only":
            h_flt = f"[height<={task.quality_height}]" if task.quality_height > 0 else ""
            cmd += ["-f", f"bestvideo{h_flt}/best"]
        elif task.media_mode == "video_mp4_h264":
            h_flt = f"[height<={task.quality_height}]" if task.quality_height > 0 else ""
            # Prefer native H.264+M4A first to avoid re-encoding when available, else best + GPU convert
            cmd += [
                "-f",
                f"bestvideo[vcodec^=avc1]{h_flt}+bestaudio[acodec^=mp4a]/bestvideo{h_flt}+bestaudio/best{h_flt}/best",
                "--merge-output-format", "mp4",
            ]
            if cfg.embed_thumbnail:
                cmd.append("--embed-thumbnail")
        else:
            h_flt = f"[height<={task.quality_height}]" if task.quality_height > 0 else ""
            cmd += ["-f", f"bestvideo{h_flt}+bestaudio/best{h_flt}/best"]

        # Clipping / Chapters / Livestream
        if task.clip_start.strip() or task.clip_end.strip():
            s_part = task.clip_start.strip() or "0"
            e_part = task.clip_end.strip() or "inf"
            cmd += ["--download-sections", f"*{s_part}-{e_part}", "--force-keyframes-at-cuts"]
        if task.split_chapters:
            cmd += ["--split-chapters"]
        if task.live_from_start:
            cmd += ["--live-from-start"]

        cmd += ["--", security.validate_safe_http_url(eff_url)]

        flags = 0
        if sys.platform == "win32":
            flags = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP

        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", creationflags=flags
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            act = stop_flag() if stop_flag else ""
            if act == "cancel":
                proc.kill()
                raise InterruptedError("Đã hủy lượt tải")
            if act == "stop_save":
                # Graceful stop for livestream so ffmpeg finalizes container
                try:
                    if sys.platform == "win32":
                        proc.send_signal(signal.CTRL_BREAK_EVENT)
                    else:
                        proc.send_signal(signal.SIGINT)
                except Exception:
                    proc.terminate()
                break

            s = line.strip()
            if not s:
                continue
            _emit_log(s)
            m = _PROG_RE.search(s)
            if m and on_progress:
                pct = float(m.group(1))
                spd = m.group(2)
                on_progress(min(97.0, pct), spd)

        proc.wait(timeout=30)
        saved_file = ""
        if print_after_file.is_file():
            lines = [x.strip() for x in print_after_file.read_text(encoding="utf-8", errors="replace").splitlines() if x.strip()]
            if lines:
                saved_file = lines[-1]
            try:
                print_after_file.unlink()
            except OSError:
                pass

        if proc.returncode != 0 and not saved_file:
            raise RuntimeError("yt-dlp trả về mã lỗi khi tải.")
        return saved_file

    def _run_douyin_fallback() -> str:
        direct_mp4, fresh_ck, res_url = _download_douyin_browser_fallback(
            task.url, save_dir, task.custom_filename or task.title,
            on_progress=on_progress, on_log=_emit_log, stop_flag=stop_flag,
        )
        if direct_mp4 and os.path.isfile(direct_mp4):
            if task.media_mode == "audio":
                aud_ext = (task.audio_format or "mp3").lower()
                aud_out = Path(direct_mp4).with_suffix(f".{aud_ext}")
                media.run(["ffmpeg", "-y", "-v", "error", "-i", direct_mp4, "-vn", str(aud_out)])
                if aud_out.is_file() and aud_out.stat().st_size > 1024:
                    try:
                        Path(direct_mp4).unlink()
                    except OSError:
                        pass
                    return str(aud_out)
            return direct_mp4
        if fresh_ck and res_url and "/video/" in res_url:
            _emit_log("🔄 Đã lưu Cookie Douyin mới ➜ Đang tải luồng video bằng yt-dlp...")
            return _run_ytdlp_once(allow_aria2=False, override_url=res_url, override_cookie=fresh_ck)
        raise RuntimeError(
            "Không lấy được luồng video từ Douyin. Hãy mở '🌐 Đa Kênh & Xu Hướng' ➔ '🔐 Tài Khoản Các Trang' ➔ thêm tài khoản 'Douyin (抖音)' rồi thử lại!"
        )

    if is_douyin_topic:
        final_path = _run_douyin_fallback()
    else:
        try:
            final_path = _run_ytdlp_once(allow_aria2=bool(aria2_exe))
        except InterruptedError:
            raise
        except Exception:
            if aria2_exe:
                _emit_log("ℹ Trang web từ chối đa kết nối aria2 ➜ Tự động thử lại bằng kết nối tiêu chuẩn...")
                try:
                    final_path = _run_ytdlp_once(allow_aria2=False)
                except InterruptedError:
                    raise
                except Exception:
                    if is_bilibili and task.media_mode != "audio":
                        final_path = _download_bilibili_html5_fallback(
                            task.url, save_dir, task.custom_filename or task.title,
                            on_progress=on_progress, on_log=_emit_log, stop_flag=stop_flag,
                        )
                    elif is_douyin:
                        final_path = _run_douyin_fallback()
                    else:
                        raise
            elif is_bilibili and task.media_mode != "audio":
                _emit_log("ℹ Máy chủ DASH Bilibili chặn IP quốc tế (403) ➜ Tự động chuyển sang luồng HTML5 trực tiếp...")
                final_path = _download_bilibili_html5_fallback(
                    task.url, save_dir, task.custom_filename or task.title,
                    on_progress=on_progress, on_log=_emit_log, stop_flag=stop_flag,
                )
            elif is_douyin:
                _emit_log("ℹ Douyin yêu cầu Cookie phiên trình duyệt thật ➜ Đang mở trình duyệt Douyin để lấy luồng video...")
                final_path = _run_douyin_fallback()
            else:
                raise

    if final_path and os.path.isfile(final_path) and task.media_mode == "video_mp4_h264":
        final_path = str(_convert_to_universal_mp4_h264(Path(final_path), use_gpu=True, log=_emit_log))

    if on_progress:
        on_progress(100.0, "Hoàn tất")
    task.output_path = final_path
    if task.video_id_key:
        mark_video_downloaded(task.video_id_key, final_path, task.title, task.url)
    return final_path


# =============================================================================
# THUMBNAIL, SUBTITLE EXTRACTOR & LIVE CHAT ARCHIVER
# =============================================================================
def download_best_thumbnail(url: str, dest_dir: Path, log: Optional[Callable[[str], None]] = None) -> str:
    """Save the highest-resolution cover thumbnail of a video URL."""
    ytdlp = ext_tools.ensure_ytdlp(log=log)
    dest_dir.mkdir(parents=True, exist_ok=True)
    pfile = Path(tempfile.gettempdir()) / f"vd_thumb_{int(time.time()*1000)}.txt"
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    cmd = [
        str(ytdlp), "--skip-download", "--write-thumbnail", "--convert-thumbnails", "jpg",
        "-o", str(dest_dir / "%(title).100B_thumbnail.%(ext)s"),
        "--print-to-file", "after_move:filepath", str(pfile),
        url,
    ]
    subprocess.run(cmd, capture_output=True, text=True, creationflags=flags)
    for f in sorted(dest_dir.glob("*_thumbnail.jpg"), key=lambda x: x.stat().st_mtime, reverse=True):
        return str(f)
    raise RuntimeError("Không tìm thấy ảnh thu nhỏ cho liên kết này.")


def download_live_chat(
    url: str,
    dest_dir: Path,
    filter_regex: str = "",
    log: Optional[Callable[[str], None]] = None,
) -> tuple[str, str, int]:
    """Download YouTube Live Chat / Premiere replay and export both CSV (Excel UTF-8 BOM) and JSON."""
    ytdlp = ext_tools.ensure_ytdlp(log=log)
    dest_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix="vd_livechat_"))
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    cmd = [
        str(ytdlp), "--skip-download", "--write-subs", "--sub-langs", "live_chat",
        "-o", str(tmp_dir / "chat.%(ext)s"), url,
    ]
    if log:
        log("💬 Đang tải dữ liệu bình luận trực tiếp (Live Chat / SuperChat)...")
    subprocess.run(cmd, capture_output=True, text=True, creationflags=flags)

    chat_files = list(tmp_dir.glob("*live_chat.json*"))
    if not chat_files:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise RuntimeError("Video này không có bản ghi Live Chat hoặc chưa kết thúc công chiếu.")

    rx = re.compile(filter_regex, re.IGNORECASE) if filter_regex.strip() else None
    rows = []
    with open(chat_files[0], "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                actions = obj.get("replayChatItemAction", {}).get("actions", [])
                offset_ms = int(obj.get("replayChatItemAction", {}).get("videoOffsetTimeMsec", "0") or 0)
                for act in actions:
                    item = act.get("addChatItemAction", {}).get("item", {})
                    renderer = (
                        item.get("liveChatTextMessageRenderer")
                        or item.get("liveChatPaidMessageRenderer")
                        or item.get("liveChatMembershipItemRenderer")
                    )
                    if not renderer:
                        continue
                    author = renderer.get("authorName", {}).get("simpleText", "")
                    runs = renderer.get("message", {}).get("runs", [])
                    msg = "".join(r.get("text", "") for r in runs).strip()
                    paid = renderer.get("purchaseAmountText", {}).get("simpleText", "")
                    if rx and not (rx.search(msg) or rx.search(author)):
                        continue
                    sec = max(0, offset_ms // 1000)
                    ts_str = f"{sec // 3600:02d}:{(sec % 3600) // 60:02d}:{sec % 60:02d}"
                    rows.append({
                        "time": ts_str,
                        "seconds": sec,
                        "author": author,
                        "message": msg,
                        "superchat": paid,
                    })
            except Exception:
                continue

    shutil.rmtree(tmp_dir, ignore_errors=True)
    stamp = int(time.time())
    csv_p = dest_dir / f"LiveChat_{stamp}.csv"
    json_p = dest_dir / f"LiveChat_{stamp}.json"

    with open(csv_p, "w", encoding="utf-8-sig", newline="") as cf:
        w = csv.DictWriter(cf, fieldnames=["time", "seconds", "author", "message", "superchat"])
        w.writeheader()
        w.writerows(rows)
    json_p.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    return str(csv_p), str(json_p), len(rows)


# =============================================================================
# LOCAL BROWSER EXTENSION BRIDGE SERVER (127.0.0.1:19527)
# =============================================================================
def _clean_cookie_token(v: str) -> str:
    return re.sub(r"[\r\n\t\x00]+", "", str(v or ""))


def _write_netscape_cookies(domain_key: str, cookies: list[dict]) -> str:
    TEMP_COOKIE_DIR.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"[^a-z0-9._-]+", "_", domain_key.lower())
    out_p = TEMP_COOKIE_DIR / f"{safe}.txt"
    lines = ["# Netscape HTTP Cookie File"]
    for c in cookies:
        dom = _clean_cookie_token(c.get("domain") or "")
        if not dom:
            continue
        include_sub = "TRUE" if dom.startswith(".") else "FALSE"
        path = _clean_cookie_token(c.get("path") or "/")
        secure = "TRUE" if c.get("secure") else "FALSE"
        exp = int(c.get("expirationDate") or (time.time() + 86400))
        name = _clean_cookie_token(c.get("name") or "")
        val = _clean_cookie_token(c.get("value") or "")
        lines.append(f"{dom}\t{include_sub}\t{path}\t{secure}\t{exp}\t{name}\t{val}")
    out_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(out_p)


def cleanup_temp_extension_cookies():
    if TEMP_COOKIE_DIR.is_dir():
        shutil.rmtree(TEMP_COOKIE_DIR, ignore_errors=True)


class ExtensionBridgeServer:
    """Hardened localhost HTTP listener accepting ONLY browser extension origins (`chrome-extension://` / `moz-extension://`)."""

    def __init__(self, on_url_received: Callable[[str, str], None]):
        self.on_url_received = on_url_received
        self._httpd: Optional[http.server.HTTPServer] = None

    def start(self):
        parent = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                pass

            def _is_trusted_origin(self) -> tuple[bool, str]:
                origin = (self.headers.get("Origin") or "").strip()
                # Allow browser extensions (`chrome-extension://`, `moz-extension://`) or local CLI with no Origin;
                # strictly BLOCK normal websites (`http://`, `https://`) from cross-site localhost requests!
                if not origin:
                    return True, ""
                if origin.startswith(("chrome-extension://", "moz-extension://")):
                    return True, origin
                return False, origin

            def _send_cors(self, code: int = 200, allowed_origin: str = ""):
                self.send_response(code)
                if allowed_origin:
                    self.send_header("Access-Control-Allow-Origin", allowed_origin)
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type")
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.end_headers()

            def do_OPTIONS(self):
                ok, orig = self._is_trusted_origin()
                self._send_cors(200 if ok else 403, orig if ok else "")

            def do_GET(self):
                ok, orig = self._is_trusted_origin()
                if not ok:
                    self._send_cors(403)
                    return
                self._send_cors(200, orig)
                self.wfile.write(json.dumps({"app": "VideoDubberStudio", "status": "ok"}).encode("utf-8"))

            def do_POST(self):
                ok, orig = self._is_trusted_origin()
                if not ok:
                    self._send_cors(403)
                    self.wfile.write(json.dumps({"ok": False, "error": "Forbidden web origin"}).encode("utf-8"))
                    return
                try:
                    clen = int(self.headers.get("Content-Length", "0") or 0)
                    if clen <= 0 or clen > 256 * 1024:
                        raise ValueError("Payload size out of bounds")
                    payload = json.loads(self.rfile.read(clen).decode("utf-8"))
                    url = security.validate_safe_http_url(str(payload.get("url") or ""))
                    cookies = payload.get("cookies") or []
                    cookie_path = ""
                    if url and cookies and isinstance(cookies, list):
                        host = (urllib.parse.urlparse(url).hostname or "").lower().lstrip("www.")
                        if host:
                            cookie_path = _write_netscape_cookies(host, cookies[:200])
                    if url:
                        parent.on_url_received(url, cookie_path)
                    self._send_cors(200, orig)
                    self.wfile.write(json.dumps({"ok": True}).encode("utf-8"))
                except Exception as e:
                    self._send_cors(400, orig)
                    self.wfile.write(json.dumps({"ok": False, "error": str(e)}).encode("utf-8"))

        def _serve():
            try:
                self._httpd = http.server.HTTPServer(("127.0.0.1", BRIDGE_PORT), _Handler)
                self._httpd.serve_forever()
            except Exception:
                pass

        threading.Thread(target=_serve, daemon=True, name="VDExtensionBridge").start()

    def stop(self):
        if self._httpd:
            try:
                self._httpd.shutdown()
            except Exception:
                pass
        cleanup_temp_extension_cookies()
