"""7-Platform Channel Scanner, Cookie Session Manager & Batch Media Downloader.

Supports:
- YouTube (Channels, @handle, Shorts, Playlists)
- TikTok (Profiles, Videos, no-watermark)
- Douyin (抖音 user sec_uid MS4wLjAB... + video links)
- Facebook Reels (Page Reels & single Reels)
- Bilibili (space.bilibili.com/<uid> with automatic HTTP 412 retry & cookie support)
- Weibo (weibo.com/u/<uid> video list & long videos)
- Hongguo (红果短剧 episode list & public MP4 extraction)
- Local video files (.mp4, .mov, .mkv, .avi, .webm...)
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from . import ext_tools, media
from .pipeline import NoSpeechError
from .translate import translate_title_vi

APP_DATA_DIR = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming")) / "VideoDubber"
SESSIONS_DIR = APP_DATA_DIR / "browser_sessions"
THUMB_CACHE_DIR = Path(tempfile.gettempdir()) / "VideoDubber_Thumbs"

PLATFORM_LABELS = {
    "youtube": ("▶", "YouTube", "#ef4444"),
    "tiktok": ("♪", "TikTok", "#14b8a6"),
    "douyin": ("♫", "Douyin", "#f43f5e"),
    "facebook": ("f", "Facebook", "#3b82f6"),
    "bilibili": ("B", "Bilibili", "#06b6d4"),
    "weibo": ("W", "Weibo", "#f59e0b"),
    "hongguo": ("H", "Hongguo", "#ec4899"),
    "local": ("📁", "Máy tính", "#71717a"),
    "other": ("🌐", "Web", "#0d9488"),
}

PLATFORM_LOGIN_URLS = {
    "bilibili": "https://passport.bilibili.com/login",
    "douyin": "https://www.douyin.com/",
    "tiktok": "https://www.tiktok.com/login",
    "facebook": "https://www.facebook.com/login/",
    "weibo": "https://weibo.com/login.php",
    "youtube": "https://www.youtube.com/",
    "hongguo": "https://hongguoduanju.com/",
}


@dataclass
class ChannelVideoItem:
    item_id: str
    source_type: str = "url"           # "url" | "local"
    platform: str = "other"
    url: str = ""
    title_orig: str = ""
    title_vi: str = ""
    thumbnail_url: str = ""
    thumbnail_path: str = ""
    duration_sec: float = 0.0
    view_count: int = 0
    upload_date: str = ""              # DD/MM/YYYY or YYYYMMDD
    local_path: str = ""
    dubbed_path: str = ""
    checked: bool = True
    dl_state: str = "pending"          # pending | downloading | done | error | skipped
    dl_pct: int = 0
    dub_state: str = "waiting"         # waiting | dubbing | done | no_speech | error
    dub_pct: int = 0
    error_msg: str = ""


def detect_platform(url_or_path: str) -> str:
    s = (url_or_path or "").strip()
    if not s:
        return "other"
    if os.path.exists(s) or (len(s) >= 2 and s[1] == ":"):
        return "local"
    low = s.lower()
    if "youtube.com" in low or "youtu.be" in low:
        return "youtube"
    if "tiktok.com" in low:
        return "tiktok"
    if "douyin.com" in low or "iesdouyin.com" in low:
        return "douyin"
    if "facebook.com" in low or "fb.watch" in low or "fb.com" in low:
        return "facebook"
    if "bilibili.com" in low or "b23.tv" in low:
        return "bilibili"
    if "weibo.com" in low or "weibo.cn" in low:
        return "weibo"
    if "hongguoduanju.com" in low or "novelquickapp.com" in low or "hongguo" in low:
        return "hongguo"
    return "other"


def format_view_count(n: int) -> str:
    try:
        v = int(n or 0)
    except Exception:
        return ""
    if v <= 0:
        return ""
    if v >= 1_000_000:
        return f"{v / 1_000_000:.1f}M"
    if v >= 1_000:
        return f"{v / 1_000:.1f}K"
    return str(v)


def format_duration_mmss(sec: float) -> str:
    try:
        s = int(max(0, round(float(sec or 0))))
    except Exception:
        return "00:00"
    if s >= 3600:
        return f"{s // 3600:d}:{(s % 3600) // 60:02d}:{s % 60:02d}"
    return f"{s // 60:02d}:{s % 60:02d}"


def format_upload_date(raw: str) -> str:
    s = re.sub(r"\D", "", str(raw or ""))
    if len(s) == 8:
        return f"{s[6:8]}/{s[4:6]}/{s[0:4]}"
    return str(raw or "").strip()


def get_saved_cookie_file(platform: str) -> str:
    p = SESSIONS_DIR / f"cookies_{platform}.txt"
    return str(p) if p.is_file() and p.stat().st_size > 32 else ""


def _build_cookie_args(platform: str, cookie_source: str = "auto", cookie_file: str = "", url: str = "") -> list[str]:
    if cookie_file and os.path.isfile(cookie_file):
        return ["--cookies", cookie_file]
    saved = get_saved_cookie_file(platform)
    if saved:
        return ["--cookies", saved]
    if url:
        try:
            from . import social_hub
            sh_ck = social_hub.get_default_cookie_for_url(url)
            if sh_ck and os.path.isfile(sh_ck):
                return ["--cookies", sh_ck]
        except Exception:
            pass
    cs = (cookie_source or "auto").strip().lower()
    if cs in ("chrome", "edge", "firefox", "brave"):
        return ["--cookies-from-browser", cs]
    return []


def _popen_hidden(cmd: list[str], stdout=subprocess.PIPE, stderr=subprocess.PIPE):
    kw = {}
    if sys.platform == "win32":
        kw["creationflags"] = subprocess.CREATE_NO_WINDOW
    return subprocess.Popen(cmd, stdout=stdout, stderr=stderr, text=True, encoding="utf-8", errors="replace", **kw)


def _ensure_ytdlp(log=print) -> str:
    try:
        p = ext_tools.ensure_ytdlp(log=log)
        if p and os.path.isfile(str(p)):
            return str(p)
    except Exception as e:
        log(f"⚠ Không tự tải được yt-dlp.exe ({e}), thử tìm yt-dlp trong hệ thống...")
    for cand in (
        Path(os.environ.get("LOCALAPPDATA", "")) / "VideoDubber" / "tools" / "yt-dlp.exe",
        Path(sys.executable).parent / "yt-dlp.exe",
    ):
        if cand.is_file():
            return str(cand)
    return "yt-dlp"


_BILI_WBI_MIXIN = [
    46, 47, 18, 2, 53, 8, 23, 32, 15, 50, 10, 31, 58, 3, 45, 35,
    27, 43, 5, 49, 33, 9, 42, 19, 29, 28, 14, 39, 12, 38, 41, 13,
    37, 48, 7, 16, 24, 55, 40, 61, 26, 17, 0, 1, 60, 51, 30, 4,
    22, 25, 54, 21, 56, 59, 6, 63, 57, 62, 11, 36, 20, 34, 44, 52,
]


def _parse_mmss_to_sec(s: str) -> float:
    parts = [p for p in str(s or "").strip().split(":") if p.isdigit()]
    if len(parts) == 2:
        return float(int(parts[0]) * 60 + int(parts[1]))
    if len(parts) == 3:
        return float(int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2]))
    return 0.0


def _read_cookie_header_from_netscape(cookie_file: str, domain_hint: str) -> str:
    if not cookie_file or not os.path.isfile(cookie_file):
        return ""
    pairs = []
    try:
        for ln in Path(cookie_file).read_text(encoding="utf-8", errors="ignore").splitlines():
            ln = ln.strip()
            if not ln or ln.startswith("#"):
                continue
            cols = ln.split("\t")
            if len(cols) >= 7 and domain_hint in cols[0].lower():
                pairs.append(f"{cols[5]}={cols[6]}")
    except Exception:
        return ""
    return "; ".join(pairs)


def _scan_bilibili_space(
    url: str,
    limit: int,
    sort_by: str = "newest",
    cookie_file: str = "",
    log=print,
    progress=None,
    cancelled=None,
) -> list[ChannelVideoItem]:
    """Native Bilibili Space WBI + buvid3 scanner (bypasses HTTP 412 cleanly with zero login required)."""
    m = re.search(r"space\.bilibili\.com/(\d+)", url)
    if not m:
        return []
    mid = m.group(1)
    ua = (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    )
    referer = f"https://space.bilibili.com/{mid}/video"

    def _get_json(u: str, ck: str = ""):
        h = {
            "User-Agent": ua,
            "Referer": referer,
            "Origin": "https://space.bilibili.com",
            "Accept": "application/json, text/plain, */*",
        }
        if ck:
            h["Cookie"] = ck
        with urllib.request.urlopen(urllib.request.Request(u, headers=h), timeout=15) as r:
            return json.loads(r.read().decode("utf-8", errors="replace"))

    try:
        spi = (_get_json("https://api.bilibili.com/x/frontend/finger/spi").get("data") or {})
        base_ck = f"buvid3={spi.get('b_3', '')}; buvid4={spi.get('b_4', '')}; b_nut={int(time.time())}"
        saved_ck = _read_cookie_header_from_netscape(cookie_file or get_saved_cookie_file("bilibili"), "bilibili.com")
        ck = f"{base_ck}; {saved_ck}" if saved_ck else base_ck

        nav_data = (_get_json("https://api.bilibili.com/x/web-interface/nav", ck).get("data") or {})
        wbi = nav_data.get("wbi_img") or {}
        img_k = str(wbi.get("img_url") or "").rsplit("/", 1)[-1].split(".")[0]
        sub_k = str(wbi.get("sub_url") or "").rsplit("/", 1)[-1].split(".")[0]
        raw_k = img_k + sub_k
        if len(raw_k) < 64:
            return []
        mixin_key = "".join(raw_k[i] for i in _BILI_WBI_MIXIN)[:32]

        order = "click" if sort_by == "most_viewed" else "pubdate"
        items: list[ChannelVideoItem] = []
        pn = 1
        while len(items) < limit and pn <= 5:
            if cancelled and cancelled():
                raise InterruptedError("Đã hủy quét kênh")
            ps = min(30, limit - len(items))
            params = {
                "mid": mid,
                "ps": str(ps),
                "pn": str(pn),
                "order": order,
                "platform": "web",
                "web_location": "1550101",
                "wts": str(int(time.time())),
            }
            q = urllib.parse.urlencode(sorted(params.items()))
            w_rid = hashlib.md5((q + mixin_key).encode("utf-8")).hexdigest()
            api_url = f"https://api.bilibili.com/x/space/wbi/arc/search?{q}&w_rid={w_rid}"

            res = None
            for attempt in range(3):
                try:
                    res = _get_json(api_url, ck)
                    if res.get("code") == 0:
                        break
                    if res.get("code") in (-352, -412, -799):
                        time.sleep(1.5 * (attempt + 1))
                        continue
                    break
                except Exception:
                    time.sleep(1.2 * (attempt + 1))

            if not res or res.get("code") != 0:
                if pn == 1:
                    log(f"ℹ Bilibili WBI trả về mã {res.get('code') if res else 'err'}, thử dự phòng...")
                break

            vlist = ((res.get("data") or {}).get("list") or {}).get("vlist") or []
            if not vlist:
                break
            for v in vlist:
                bvid = str(v.get("bvid") or "").strip()
                if not bvid:
                    continue
                vid_url = f"https://www.bilibili.com/video/{bvid}"
                pic = str(v.get("pic") or "").strip()
                if pic.startswith("//"):
                    pic = "https:" + pic
                created_ts = int(v.get("created") or 0)
                date_str = time.strftime("%d/%m/%Y", time.localtime(created_ts)) if created_ts > 0 else ""
                try:
                    views = int(v.get("play") or 0)
                except Exception:
                    views = 0
                title = str(v.get("title") or bvid).strip()
                items.append(ChannelVideoItem(
                    item_id=f"bilibili_{bvid}",
                    source_type="url",
                    platform="bilibili",
                    url=vid_url,
                    title_orig=title,
                    title_vi=title,
                    thumbnail_url=pic,
                    duration_sec=_parse_mmss_to_sec(str(v.get("length") or "")),
                    view_count=views,
                    upload_date=date_str,
                ))
                if len(items) >= limit:
                    break
            if progress:
                progress(min(0.65, 0.12 + 0.53 * (len(items) / float(max(1, limit)))))
            if len(vlist) < ps:
                break
            pn += 1
            time.sleep(0.35)
        return items
    except InterruptedError:
        raise
    except Exception as e:
        log(f"ℹ Bilibili WBI gặp sự cố ({e}), chuyển sang yt-dlp...")
        return []


def _normalize_channel_url(url: str, platform: str) -> str:
    u = (url or "").strip()
    if platform == "youtube":
        # If user pasted channel root like https://www.youtube.com/@handle, append /videos for clean flat scan
        if re.match(r"^https?://(www\.)?youtube\.com/(@[^/?#]+|channel/[^/?#]+|c/[^/?#]+)/?$", u, re.I):
            return u.rstrip("/") + "/videos"
    return u


def _scan_weibo_channel(url: str, limit: int, log=print) -> list[ChannelVideoItem]:
    """Scan Weibo user video feed via public ajax endpoint when yt-dlp doesn't enumerate the profile."""
    m = re.search(r"weibo\.(?:com|cn)/(?:u/|profile/)?(\d{6,})", url)
    if not m:
        return []
    uid = m.group(1)
    api = f"https://weibo.com/ajax/statuses/mymblog?uid={uid}&page=1&feature=0"
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
        ),
        "Referer": f"https://weibo.com/u/{uid}",
        "Accept": "application/json, text/plain, */*",
    }
    try:
        req = urllib.request.Request(api, headers=headers)
        with urllib.request.urlopen(req, timeout=15) as r:
            data = json.loads(r.read().decode("utf-8", errors="replace"))
    except Exception as e:
        log(f"ℹ Weibo API trực tiếp không khả dụng ({e}), chuyển sang trình quét dự phòng...")
        return []

    items: list[ChannelVideoItem] = []
    posts = (data.get("data") or {}).get("list") or []
    for p in posts:
        if len(items) >= limit:
            break
        pi = p.get("page_info") or {}
        if pi.get("object_type") != "video" and not pi.get("media_info"):
            continue
        mi = pi.get("media_info") or {}
        vid_url = (
            mi.get("mp4_720p_mp4")
            or mi.get("mp4_hd_url")
            or mi.get("stream_url_hd")
            or mi.get("stream_url")
            or f"https://weibo.com/{uid}/{p.get('mblogid', '')}"
        )
        raw_title = pi.get("page_title") or pi.get("content1") or p.get("text_raw") or f"Video Weibo {p.get('id', '')}"
        raw_title = re.sub(r"\s+", " ", str(raw_title)).strip()[:140]
        items.append(ChannelVideoItem(
            item_id=hashlib.md5(vid_url.encode("utf-8", errors="ignore")).hexdigest()[:12],
            source_type="url",
            platform="weibo",
            url=vid_url,
            title_orig=raw_title,
            title_vi=raw_title,
            thumbnail_url=str(pi.get("page_pic") or ""),
            duration_sec=float(mi.get("duration") or 0),
            view_count=int(mi.get("online_users_number") or p.get("reposts_count") or 0),
            upload_date="",
        ))
    return items


def _scan_hongguo_channel(url: str, limit: int, log=print) -> list[ChannelVideoItem]:
    """Scan Hongguo (红果短剧) episode pages & extract public MP4 links."""
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
        ),
        "Referer": "https://hongguoduanju.com/",
    }
    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=18) as r:
            html = r.read().decode("utf-8", errors="replace")
    except Exception as e:
        log(f"ℹ Không tải trực tiếp được trang Hongguo ({e}), chuyển sang yt-dlp...")
        return []

    items: list[ChannelVideoItem] = []
    seen = set()
    # Extract direct mp4 URLs or episode URLs embedded in SSR state JSON
    for idx, mp4_u in enumerate(re.findall(r"https?://[^\"'\\\s<>]+?\.mp4(?:\?[^\"'\\\s<>]*)?", html), 1):
        clean_u = mp4_u.replace("\\u002F", "/").replace("\\/", "/")
        if clean_u in seen:
            continue
        seen.add(clean_u)
        items.append(ChannelVideoItem(
            item_id=hashlib.md5(clean_u.encode("utf-8", errors="ignore")).hexdigest()[:12],
            source_type="url",
            platform="hongguo",
            url=clean_u,
            title_orig=f"Hongguo Tập {idx}",
            title_vi=f"Hongguo Tập {idx}",
        ))
        if len(items) >= limit:
            break
    return items


def _parse_metric_number(raw: str) -> int:
    s = str(raw or "").strip().replace(",", "").replace(" ", "")
    if not s:
        return 0
    m = re.match(r"^(\d+(?:\.\d+)?)\s*([kKmMbB万亿wW]?)$", s)
    if not m:
        return 0
    val = float(m.group(1))
    unit = m.group(2)
    mult = {
        "": 1,
        "k": 1_000, "K": 1_000,
        "w": 10_000, "W": 10_000, "万": 10_000,
        "m": 1_000_000, "M": 1_000_000,
        "亿": 100_000_000,
        "b": 1_000_000_000, "B": 1_000_000_000,
    }.get(unit, 1)
    return int(round(val * mult))


def _scan_channel_via_cdp(
    url: str,
    platform: str,
    limit: int = 20,
    sort_by: str = "newest",
    log: Callable[[str], None] = print,
    progress: Optional[Callable[[float], None]] = None,
    cancelled: Optional[Callable[[], bool]] = None,
) -> list[ChannelVideoItem]:
    """Scan channel/profile page using native Microsoft Edge / Google Chrome CDP (zero Playwright required).

    Bypasses Bilibili 412/-352 and anti-bot checks cleanly using the real browser TLS/JS engine,
    extracts rendered video cards (titles, views, durations, thumbnails), and saves fresh session cookies.
    """
    try:
        from . import social_hub
    except Exception:
        return []
    browser_exe = social_hub.find_chromium_browser()
    if not browser_exe:
        return []

    target_url = url
    if platform == "bilibili":
        m = re.search(r"space\.bilibili\.com/(\d+)", url)
        if m:
            mid = m.group(1)
            target_url = f"https://space.bilibili.com/{mid}/upload/video"

    SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
    prof_dir = SESSIONS_DIR / f"profile_{platform}"
    prof_dir.mkdir(parents=True, exist_ok=True)
    cookie_txt = SESSIONS_DIR / f"cookies_{platform}.txt"
    port = social_hub._pick_free_port()

    log(f"🌐 Đang quét kênh {PLATFORM_LABELS.get(platform, ('🌐', platform))[1]} bằng trình duyệt Edge/Chrome tích hợp (vượt chặn 412/anti-bot)...")

    cmd = [
        browser_exe,
        f"--user-data-dir={prof_dir}",
        f"--remote-debugging-port={port}",
        "--headless=new",
        "--disable-gpu",
        "--no-first-run",
        "--no-default-browser-check",
        "--mute-audio",
        "--window-size=1366,900",
        target_url,
    ]
    kw = {}
    if sys.platform == "win32":
        kw["creationflags"] = subprocess.CREATE_NO_WINDOW
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **kw)

    js_extract = r"""
    (() => {
        const out = [];
        const byId = new Map();

        // 1. Bilibili Space Video Cards
        const biliCards = document.querySelectorAll('.bili-video-card, .upload-video-card, .small-item');
        for (const card of biliCards) {
            const a = card.querySelector('a[href*="/video/BV"]');
            if (!a) continue;
            const m = (a.href || '').match(/\/video\/(BV[0-9A-Za-z]+)/);
            if (!m || byId.has(m[1])) continue;
            let title = '';
            const tEl = card.querySelector('.bili-video-card__title a, .bili-video-card__title, a.title');
            if (tEl) title = (tEl.getAttribute('title') || tEl.innerText || '').trim();
            if (!title) {
                for (const aa of card.querySelectorAll('a[href*="/video/BV"]')) {
                    const cand = (aa.getAttribute('title') || aa.innerText || '').trim();
                    if (cand && !/^[\d.,kKmM万亿:\s]+$/.test(cand) && cand.length > title.length) title = cand;
                }
            }
            const img = card.querySelector('img');
            let thumb = img ? (img.getAttribute('src') || img.getAttribute('data-src') || '') : '';
            if (thumb.startsWith('//')) thumb = 'https:' + thumb;
            const lines = (card.innerText || '').split(/\r?\n/).map(s => s.trim()).filter(Boolean);
            let dur = '', views = '', dateStr = '';
            for (const ln of lines) {
                if (!dur && /^(?:\d{1,2}:)?\d{1,2}:\d{2}$/.test(ln)) { dur = ln; continue; }
                if (!views && /^\d+(?:\.\d+)?[kKmM万亿wW]?$/.test(ln)) { views = ln; continue; }
                if (!dateStr && (/^\d{4}-\d{1,2}-\d{1,2}$/.test(ln) || /^\d{1,2}-\d{1,2}$/.test(ln))) { dateStr = ln; continue; }
            }
            const item = { id: m[1], platform: 'bilibili', url: 'https://www.bilibili.com/video/' + m[1], title: title || m[1], thumb, dur, views, dateStr };
            byId.set(m[1], item);
            out.push(item);
        }

        // 2. Fallback generic anchor scan (Bilibili / Douyin / TikTok / FB Reels / Weibo)
        if (out.length === 0) {
            for (const a of document.querySelectorAll('a[href]')) {
                const href = a.href || a.getAttribute('href') || '';
                let id = '', vurl = '', plat = '';
                let m;
                if ((m = href.match(/\/video\/(BV[0-9A-Za-z]+)/))) {
                    id = m[1]; vurl = 'https://www.bilibili.com/video/' + id; plat = 'bilibili';
                } else if ((m = href.match(/douyin\.com\/video\/(\d{15,22})/)) || (m = href.match(/[?&]modal_id=(\d{15,22})/))) {
                    id = m[1]; vurl = 'https://www.douyin.com/video/' + id; plat = 'douyin';
                } else if ((m = href.match(/tiktok\.com\/(@[^/?#]+)\/video\/(\d{15,22})/))) {
                    id = m[2]; vurl = 'https://www.tiktok.com/' + m[1] + '/video/' + id; plat = 'tiktok';
                } else if ((m = href.match(/facebook\.com\/reel\/(\d{8,22})/))) {
                    id = m[1]; vurl = 'https://www.facebook.com/reel/' + id; plat = 'facebook';
                } else if ((m = href.match(/weibo\.com\/tv\/show\/([\d:]+)/))) {
                    id = m[1]; vurl = 'https://weibo.com/tv/show/' + id; plat = 'weibo';
                }
                if (!id) continue;
                const candTitle = (a.getAttribute('title') || a.innerText || '').trim();
                const card = a.closest('li, article, div[class*="card"], div[class*="Card"], div[class*="item"]') || a.parentElement || a;
                const img = card.querySelector('img');
                let thumb = img ? (img.getAttribute('src') || img.getAttribute('data-src') || '') : '';
                if (thumb.startsWith('//')) thumb = 'https:' + thumb;
                if (byId.has(id)) {
                    const prev = byId.get(id);
                    if (candTitle && !/^[\d.,kKmM万亿:\s]+$/.test(candTitle) && candTitle.length > (prev.title || '').length) {
                        prev.title = candTitle;
                    }
                    if (!prev.thumb && thumb) prev.thumb = thumb;
                    continue;
                }
                const lines = (card.innerText || '').split(/\r?\n/).map(s => s.trim()).filter(Boolean);
                let dur = '', views = '';
                for (const ln of lines) {
                    if (!dur && /^(?:\d{1,2}:)?\d{1,2}:\d{2}$/.test(ln)) { dur = ln; continue; }
                    if (!views && /^\d+(?:\.\d+)?[kKmM万亿wW]?$/.test(ln)) { views = ln; continue; }
                }
                const cleanTitle = (candTitle && !/^[\d.,kKmM万亿:\s]+$/.test(candTitle)) ? candTitle : (lines.find(l => l.length > 4 && !/^[\d.,kKmM万亿:\s]+$/.test(l)) || id);
                const item = { id, platform: plat, url: vurl, title: cleanTitle.slice(0, 150), thumb, dur, views, dateStr: '' };
                byId.set(id, item);
                out.push(item);
            }
        }
        return JSON.stringify(out);
    })()
    """

    found: list[dict] = []
    try:
        ws_u = ""
        for _ in range(30):
            if cancelled and cancelled():
                raise InterruptedError("Đã hủy quét kênh")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/json", timeout=1.5) as r:
                    tabs = json.loads(r.read().decode("utf-8"))
                pt = [t for t in tabs if t.get("type") == "page" and t.get("webSocketDebuggerUrl")]
                if pt:
                    ws_u = pt[0]["webSocketDebuggerUrl"]
                    break
            except Exception:
                pass
            time.sleep(0.35)

        if ws_u:
            for tick in range(18):
                if cancelled and cancelled():
                    raise InterruptedError("Đã hủy quét kênh")
                time.sleep(0.8)
                res = social_hub._cdp_call(ws_u, "Runtime.evaluate", {"expression": js_extract, "returnByValue": True}, timeout=5.0)
                val = ((res.get("result") or {}).get("value")) or "[]"
                try:
                    cur = json.loads(val)
                except Exception:
                    cur = []
                if len(cur) > len(found):
                    found = cur
                    if progress:
                        progress(min(0.65, 0.15 + 0.50 * (len(found) / float(max(1, limit)))))
                if len(found) >= limit:
                    break
                if found and tick >= 4:
                    # Scroll once to load more items if channel has > 1 screen of videos
                    social_hub._cdp_call(ws_u, "Runtime.evaluate", {"expression": "window.scrollBy(0, 1400);"}, timeout=3.0)
                    if tick >= 8 and len(found) == len(cur):
                        break

            # Save fresh cookies captured by Edge/Chrome for subsequent downloads
            try:
                ck_res = social_hub._cdp_call(ws_u, "Network.getAllCookies", timeout=3.0)
                if ck_res.get("cookies"):
                    _write_netscape_cookies(cookie_txt, ck_res["cookies"])
            except Exception:
                pass
    finally:
        try:
            proc.terminate()
            proc.wait(timeout=4)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass

    items: list[ChannelVideoItem] = []
    for x in found[: max(limit, limit * 2 if sort_by == "most_viewed" else limit)]:
        plat = x.get("platform") or platform
        vid_id = str(x.get("id") or "")
        title = str(x.get("title") or vid_id).strip()
        items.append(ChannelVideoItem(
            item_id=f"{plat}_{vid_id}",
            source_type="url",
            platform=plat,
            url=str(x.get("url") or ""),
            title_orig=title,
            title_vi=title,
            thumbnail_url=str(x.get("thumb") or ""),
            duration_sec=_parse_mmss_to_sec(str(x.get("dur") or "")),
            view_count=_parse_metric_number(str(x.get("views") or "")),
            upload_date=str(x.get("dateStr") or ""),
        ))
    return items


def scan_channel_videos(
    url: str,
    limit: int = 20,
    sort_by: str = "newest",          # "newest" | "most_viewed"
    cookie_source: str = "auto",
    cookie_file: str = "",
    translate_titles: bool = True,
    target_lang: str = "vi",
    log: Callable[[str], None] = print,
    progress: Optional[Callable[[float], None]] = None,
    cancelled: Optional[Callable[[], bool]] = None,
) -> list[ChannelVideoItem]:
    """Scan a channel/profile/playlist across 7 platforms and return previewable ChannelVideoItem list."""
    raw_url = (url or "").strip()
    if not raw_url:
        return []
    platform = detect_platform(raw_url)
    norm_url = _normalize_channel_url(raw_url, platform)
    limit = max(1, min(100, int(limit or 20)))

    log(f"🔍 Đang quét kênh {PLATFORM_LABELS.get(platform, ('🌐', platform))[1]} (tối đa {limit} video)...")
    if progress:
        progress(0.08)

    items: list[ChannelVideoItem] = []

    if platform == "bilibili" and "space.bilibili.com/" in norm_url.lower():
        items = _scan_bilibili_space(
            norm_url,
            limit=limit,
            sort_by=sort_by,
            cookie_file=cookie_file,
            log=log,
            progress=progress,
            cancelled=cancelled,
        )
        if not items:
            items = _scan_channel_via_cdp(
                norm_url, platform="bilibili", limit=limit, sort_by=sort_by,
                log=log, progress=progress, cancelled=cancelled,
            )
    elif platform == "weibo":
        items = _scan_weibo_channel(norm_url, limit, log=log)
    elif platform == "hongguo":
        items = _scan_hongguo_channel(norm_url, limit, log=log)

    if not items:
        ytdlp = _ensure_ytdlp(log=log)
        # Fetch extra candidates when sorting by most_viewed so ranking is meaningful
        fetch_n = min(100, max(limit, limit * 2)) if sort_by == "most_viewed" else limit
        cookie_args = _build_cookie_args(platform, cookie_source, cookie_file, url=norm_url)

        base_cmd = [
            ytdlp,
            "--flat-playlist",
            "--dump-json",
            "--no-warnings",
            "--ignore-errors",
            "--playlist-end", str(fetch_n),
        ] + cookie_args

        if platform == "bilibili":
            base_cmd += ["--add-header", "Referer:https://www.bilibili.com/"]
        elif platform == "douyin":
            base_cmd += ["--add-header", "Referer:https://www.douyin.com/"]

        base_cmd.append(norm_url)

        # Bilibili HTTP 412 automatic retry with progressive backoff
        max_tries = 3 if platform == "bilibili" else 1
        lines: list[str] = []
        stderr_all = ""
        for attempt in range(max_tries):
            if cancelled and cancelled():
                raise InterruptedError("Đã hủy quét kênh")
            proc = _popen_hidden(base_cmd)
            cur_lines = []
            try:
                assert proc.stdout is not None
                for ln in proc.stdout:
                    if cancelled and cancelled():
                        proc.terminate()
                        raise InterruptedError("Đã hủy quét kênh")
                    ln = ln.strip()
                    if ln.startswith("{"):
                        cur_lines.append(ln)
                        if progress:
                            progress(min(0.65, 0.10 + 0.55 * (len(cur_lines) / float(fetch_n))))
                err_txt = proc.stderr.read() if proc.stderr else ""
                proc.wait(timeout=15)
            except InterruptedError:
                raise
            except Exception as e:
                err_txt = str(e)
            stderr_all = err_txt
            if cur_lines:
                lines = cur_lines
                break
            if platform == "bilibili" and ("412" in err_txt or "403" in err_txt) and attempt + 1 < max_tries:
                wait_s = 2.0 * (attempt + 1)
                log(f"⚠ Bilibili giới hạn 412/403 — tự động thử lại lần {attempt + 2}/{max_tries} sau {wait_s:.0f}s...")
                time.sleep(wait_s)
                continue
            break

        if not lines and stderr_all:
            low_e = stderr_all.lower()
            if platform == "douyin" and "sec_uid" not in norm_url and "ms4w" not in norm_url.lower():
                log("💡 Gợi ý Douyin: Link kênh Douyin cần dạng đầy đủ https://www.douyin.com/user/MS4wLjAB... hoặc bấm '🔐 Đăng nhập trình duyệt'.")
            elif any(k in low_e for k in ("412", "403", "login", "captcha", "cookie", "sign in", "verify")):
                log(f"⚠ Nền tảng {platform} yêu cầu phiên đăng nhập/cookie. Hãy chọn Trình duyệt Cookie hoặc bấm '🔐 Đăng nhập trình duyệt' 1 lần.")

        for idx, ln in enumerate(lines):
            try:
                obj = json.loads(ln)
            except Exception:
                continue
            vid_url = str(obj.get("webpage_url") or obj.get("url") or obj.get("original_url") or "").strip()
            if not vid_url:
                continue
            if not vid_url.startswith("http"):
                if platform == "youtube":
                    vid_url = f"https://www.youtube.com/watch?v={vid_url}"
                elif platform == "bilibili":
                    vid_url = f"https://www.bilibili.com/video/{vid_url}"
            title = str(obj.get("title") or obj.get("fulltitle") or f"Video #{idx + 1}").strip()
            thumb = str(obj.get("thumbnail") or "")
            if not thumb and isinstance(obj.get("thumbnails"), list) and obj["thumbnails"]:
                thumb = str(obj["thumbnails"][-1].get("url") or "")
            vid_id = str(obj.get("id") or hashlib.md5(vid_url.encode("utf-8", errors="ignore")).hexdigest()[:12])
            items.append(ChannelVideoItem(
                item_id=f"{platform}_{vid_id}",
                source_type="url",
                platform=detect_platform(vid_url) if platform == "other" else platform,
                url=vid_url,
                title_orig=title,
                title_vi=title,
                thumbnail_url=thumb,
                duration_sec=float(obj.get("duration") or 0),
                view_count=int(obj.get("view_count") or 0),
                upload_date=format_upload_date(obj.get("upload_date") or ""),
            ))

    if not items and platform in ("douyin", "tiktok", "facebook", "weibo", "bilibili"):
        items = _scan_channel_via_cdp(
            norm_url, platform=platform, limit=limit, sort_by=sort_by,
            log=log, progress=progress, cancelled=cancelled,
        )

    if sort_by == "most_viewed" and items:
        items.sort(key=lambda x: int(x.view_count or 0), reverse=True)
    items = items[:limit]

    # Auto-translate titles to target language (Vietnamese by default)
    # Uses High-Quota Gemini/Gemma batch translation (29,800+ RPD, 1 single request!) when configured,
    # falling back seamlessly to parallel free translator.
    if translate_titles and items:
        log(f"🏷️ Đang tự động dịch {len(items)} tiêu đề video sang Tiếng Việt...")
        if progress:
            progress(0.72)

        batch_done = False
        try:
            from . import auth, config, gemini_translate
            acc_key = auth.get_account_gemini_key()
            if acc_key:
                lang_nm = config.LANGUAGES.get(target_lang, config.LANGUAGES["vi"]).name
                tr_list = gemini_translate.translate_titles_batch_gemini(
                    [it.title_orig for it in items], lang_nm, acc_key
                )
                if tr_list and len(tr_list) == len(items):
                    for it, t_vi in zip(items, tr_list):
                        it.title_vi = t_vi.strip() or it.title_orig
                    batch_done = True
        except Exception:
            batch_done = False

        if not batch_done:
            def _tr_one(it: ChannelVideoItem):
                if cancelled and cancelled():
                    return
                it.title_vi = translate_title_vi(it.title_orig, tgt_lang=target_lang)

            with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
                list(ex.map(_tr_one, items))

    if progress:
        progress(1.0)
    log(f"✔ Quét xong {len(items)} video từ {PLATFORM_LABELS.get(platform, ('🌐', platform))[1]}.")
    return items


def build_local_items(paths: list[str]) -> list[ChannelVideoItem]:
    items: list[ChannelVideoItem] = []
    for p in paths:
        if not os.path.isfile(p):
            continue
        dur = 0.0
        try:
            dur = float(media.probe(p).get("duration") or 0.0)
        except Exception:
            dur = 0.0
        name = Path(p).stem
        items.append(ChannelVideoItem(
            item_id="loc_" + hashlib.md5(os.path.abspath(p).encode("utf-8", errors="ignore")).hexdigest()[:12],
            source_type="local",
            platform="local",
            url=p,
            title_orig=name,
            title_vi=name,
            duration_sec=dur,
            local_path=p,
            dl_state="done",
            dl_pct=100,
        ))
    return items


def build_link_items(raw_text: str, translate_titles: bool = False) -> list[ChannelVideoItem]:
    items: list[ChannelVideoItem] = []
    seen = set()
    for ln in (raw_text or "").splitlines():
        u = ln.strip()
        if not u or not u.startswith(("http://", "https://")) or u in seen:
            continue
        seen.add(u)
        plat = detect_platform(u)
        slug = u.rstrip("/").split("/")[-1][:40] or "video"
        items.append(ChannelVideoItem(
            item_id=f"{plat}_{hashlib.md5(u.encode('utf-8', errors='ignore')).hexdigest()[:10]}",
            source_type="url",
            platform=plat,
            url=u,
            title_orig=f"Video {PLATFORM_LABELS.get(plat, ('🌐', plat))[1]} · {slug}",
            title_vi=f"Video {PLATFORM_LABELS.get(plat, ('🌐', plat))[1]} · {slug}",
        ))
    return items


def fetch_thumbnail_file(url: str) -> str:
    """Download and cache thumbnail image locally for Grid View cards."""
    if not (url or "").startswith(("http://", "https://")):
        return ""
    THUMB_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    key = hashlib.md5(url.encode("utf-8", errors="ignore")).hexdigest()
    dst = THUMB_CACHE_DIR / f"{key}.jpg"
    if dst.is_file() and dst.stat().st_size > 256:
        return str(dst)
    try:
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
            ),
        }
        if "hdslb.com" in url or "bilibili" in url:
            headers["Referer"] = "https://www.bilibili.com/"
        elif "douyin" in url or "byteimg" in url:
            headers["Referer"] = "https://www.douyin.com/"
        elif "sinaimg" in url or "weibo" in url:
            headers["Referer"] = "https://weibo.com/"
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=10) as r:
            raw = r.read()
        if len(raw) > 256:
            dst.write_bytes(raw)
            return str(dst)
    except Exception:
        return ""
    return ""


def download_video_for_batch(
    item: ChannelVideoItem,
    out_dir: str,
    cookie_source: str = "auto",
    cookie_file: str = "",
    log: Callable[[str], None] = print,
    progress_cb: Optional[Callable[[int], None]] = None,
    cancelled: Optional[Callable[[], bool]] = None,
) -> str:
    """Download a single batch video to MP4 with live 0..100% progress & Bilibili 412 retry."""
    if item.source_type == "local" and item.local_path and os.path.isfile(item.local_path):
        if progress_cb:
            progress_cb(100)
        return item.local_path
    if item.local_path and os.path.isfile(item.local_path) and os.path.getsize(item.local_path) > 4096:
        if progress_cb:
            progress_cb(100)
        return item.local_path

    os.makedirs(out_dir, exist_ok=True)
    # Detect TikTok Photo Mode (slideshow without video stream)
    if item.platform == "tiktok" and "/photo/" in item.url.lower():
        raise NoSpeechError("Bài đăng TikTok dạng ảnh (Photo Mode slideshow), không có luồng video thoại.")

    safe_stem = re.sub(r"[\\/:*?\"<>|\r\n]+", "_", item.title_vi or item.title_orig or item.item_id).strip(" ._")[:75]
    if not safe_stem:
        safe_stem = item.item_id
    out_tmpl = os.path.join(out_dir, f"{safe_stem}_{item.item_id[-6:]}.%(ext)s")

    ytdlp = _ensure_ytdlp(log=log)
    cookie_args = _build_cookie_args(item.platform, cookie_source, cookie_file, url=item.url)

    cmd = [
        ytdlp,
        "--newline",
        "--no-warnings",
        "--no-playlist",
        "-f", "bv*[height<=1080][ext=mp4]+ba[ext=m4a]/b[height<=1080][ext=mp4]/bv*+ba/b",
        "--merge-output-format", "mp4",
        "-o", out_tmpl,
        "--print", "after_move:filepath",
    ] + cookie_args

    if item.platform == "bilibili":
        cmd += ["--add-header", "Referer:https://www.bilibili.com/"]
    elif item.platform == "douyin":
        cmd += ["--add-header", "Referer:https://www.douyin.com/"]
    cmd.append(item.url)

    max_tries = 3 if item.platform == "bilibili" else 2
    last_err = ""
    final_path = ""

    for attempt in range(max_tries):
        if cancelled and cancelled():
            raise InterruptedError("Đã dừng tải")
        proc = _popen_hidden(cmd)
        err_lines: list[str] = []
        assert proc.stdout is not None
        for raw_ln in proc.stdout:
            if cancelled and cancelled():
                proc.terminate()
                raise InterruptedError("Đã dừng tải")
            ln = raw_ln.strip()
            m_pct = re.search(r"\[download\]\s+(\d+(?:\.\d+)?)%", ln)
            if m_pct and progress_cb:
                progress_cb(min(99, max(1, int(float(m_pct.group(1))))))
            elif os.path.isfile(ln):
                final_path = ln
        if proc.stderr:
            err_lines = proc.stderr.read().splitlines()
        rc = proc.wait()

        if final_path and os.path.isfile(final_path):
            if progress_cb:
                progress_cb(100)
            return final_path

        # Check expected mp4 file on disk even if --print was swallowed
        cand = os.path.join(out_dir, f"{safe_stem}_{item.item_id[-6:]}.mp4")
        if os.path.isfile(cand) and os.path.getsize(cand) > 4096:
            if progress_cb:
                progress_cb(100)
            return cand

        last_err = "\n".join(err_lines[-4:]).strip() or f"yt-dlp thoát mã {rc}"
        if "412" in last_err or "403" in last_err or "timed out" in last_err.lower():
            if attempt + 1 < max_tries:
                time.sleep(2.0 * (attempt + 1))
                continue
        break

    # Built-in battle-tested fallbacks from dubber.downloader for Bilibili 403 & Douyin verification
    if item.platform == "bilibili":
        try:
            from . import downloader
            log("ℹ Chuyển sang trình tải HTML5 trực tiếp cho Bilibili (vượt 403/412)...")
            fb = downloader._download_bilibili_html5_fallback(
                item.url, Path(out_dir), safe_stem,
                on_progress=(lambda f, _s="": progress_cb(min(99, int(f * 100)))) if progress_cb else None,
                on_log=log,
                stop_flag=(lambda: "cancel" if (cancelled and cancelled()) else ""),
            )
            if fb and os.path.isfile(fb):
                if progress_cb:
                    progress_cb(100)
                return fb
        except Exception as fb_e:
            last_err = f"{last_err} | HTML5 fallback: {fb_e}"
    elif item.platform == "douyin":
        try:
            from . import downloader
            log("ℹ Chuyển sang trình tải phiên trình duyệt tích hợp cho Douyin...")
            fb_mp4, _ck, _ru = downloader._download_douyin_browser_fallback(
                item.url, Path(out_dir), safe_stem,
                on_progress=(lambda f, _s="": progress_cb(min(99, int(f * 100)))) if progress_cb else None,
                on_log=log,
                stop_flag=(lambda: "cancel" if (cancelled and cancelled()) else ""),
            )
            if fb_mp4 and os.path.isfile(fb_mp4):
                if progress_cb:
                    progress_cb(100)
                return fb_mp4
        except Exception as fb_e:
            last_err = f"{last_err} | Douyin fallback: {fb_e}"

    raise RuntimeError(f"Tải thất bại ({item.platform}): {last_err[:220]}")


def open_platform_login_browser(platform_or_url: str, log: Callable[[str], None] = print) -> tuple[bool, str]:
    """Open an isolated Microsoft Edge / Google Chrome window via native CDP so the user can log in once,
    then automatically capture & save Netscape cookies locally (zero Playwright dependency required)."""
    plat = platform_or_url if platform_or_url in PLATFORM_LOGIN_URLS else detect_platform(platform_or_url)
    target_url = PLATFORM_LOGIN_URLS.get(plat, platform_or_url if platform_or_url.startswith("http") else "https://www.douyin.com/")
    SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
    profile_dir = SESSIONS_DIR / f"profile_{plat}"
    profile_dir.mkdir(parents=True, exist_ok=True)
    cookie_txt = SESSIONS_DIR / f"cookies_{plat}.txt"

    try:
        from . import social_hub
        browser_exe = social_hub.find_chromium_browser()
    except Exception:
        browser_exe = ""

    if not browser_exe:
        import webbrowser
        webbrowser.open(target_url)
        return (
            False,
            f"Đã mở trang đăng nhập {plat} trên trình duyệt mặc định.\n"
            f"Sau khi đăng nhập, hãy chọn đúng trình duyệt đó (Chrome / Edge / Firefox) ở mục Cookie trình duyệt.",
        )

    port = social_hub._pick_free_port()
    log(f"🔐 Đang mở trình duyệt tích hợp ({plat})... Hãy đăng nhập rồi đóng cửa sổ trình duyệt để tự động lưu phiên Cookie.")
    cmd = [
        browser_exe,
        f"--user-data-dir={profile_dir}",
        f"--remote-debugging-port={port}",
        "--no-first-run",
        "--no-default-browser-check",
        "--new-window",
        target_url,
    ]
    try:
        proc = subprocess.Popen(cmd)
        captured: list[dict] = []
        t0 = time.time()
        while proc.poll() is None and (time.time() - t0 < 360):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/json", timeout=1.5) as r:
                    tabs = json.loads(r.read().decode("utf-8"))
                pt = [t for t in tabs if t.get("type") == "page" and t.get("webSocketDebuggerUrl")]
                if pt:
                    res = social_hub._cdp_call(pt[0]["webSocketDebuggerUrl"], "Network.getAllCookies", timeout=3.0)
                    if res.get("cookies"):
                        captured = res["cookies"]
                        _write_netscape_cookies(cookie_txt, captured)
            except Exception:
                pass
            time.sleep(1.3)
        if captured and cookie_txt.is_file() and cookie_txt.stat().st_size > 40:
            log(f"✅ Đã lưu phiên Cookie cục bộ cho {plat}: {cookie_txt.name}")
            return True, str(cookie_txt)
        return False, "Chưa thu được cookie phiên mới (hãy đợi trang tải xong và đăng nhập trước khi đóng cửa sổ)."
    except Exception as e:
        return False, f"Không thể mở trình duyệt tích hợp: {e}"


def _write_netscape_cookies(path: Path, cookies: list[dict]):
    lines = ["# Netscape HTTP Cookie File", "# Saved locally by Video Dubber Studio"]
    for c in cookies:
        dom = str(c.get("domain") or "")
        if not dom:
            continue
        inc_sub = "TRUE" if dom.startswith(".") else "FALSE"
        p = str(c.get("path") or "/")
        sec = "TRUE" if c.get("secure") else "FALSE"
        exp = int(float(c.get("expires") or 0))
        if exp < 0:
            exp = 0
        name = str(c.get("name") or "")
        val = str(c.get("value") or "")
        lines.append(f"{dom}\t{inc_sub}\t{p}\t{sec}\t{exp}\t{name}\t{val}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
