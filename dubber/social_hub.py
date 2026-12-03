"""Multi-Channel Social Ecosystem (`Giai đoạn 4`):

1. Isolated Multi-Account Browser Sign-In (YouTube, TikTok, Facebook, Instagram, Douyin, Bilibili, X)
   - Dedicated Edge/Chrome `--user-data-dir` per account (never touches personal browser!)
   - Pure-Python RFC-6455 WebSocket CDP cookie exporter -> Netscape `cookies.txt` for `yt-dlp` & `gallery-dl`
   - Multiple accounts per site, Set Default, Re-Login (auto-deduplicated), Remove
2. Popular / Trending Video Hunter (`Các video nổi bật`)
   - YouTube, TikTok, Douyin, Bilibili, Facebook Watch/Fanpages (`+`/`-` page list), Instagram Reels
   - Filter by Min Views, Min Likes, Max Count, Sort by Most Viewed / Most Liked / Newest
3. Multi-Account Video Uploader & Persistent Upload Queue (`Đăng video` + `Video đã đăng`)
   - Marks mid-upload items on restart as `check_posted` (`Kiểm tra bài đã đăng chưa`) to prevent accidental duplicates
4. Unified Media Library (`Thư viện` with companion-aware Rename) & 7/28/90-day Channel Statistics (`Thống kê`)
"""
from __future__ import annotations

import base64
import json
import os
import random
import re
import shutil
import socket
import struct
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from . import ext_tools

APP_DATA_DIR = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming")) / "VideoDubber"
PROFILES_DIR = APP_DATA_DIR / "browser_profiles"
COOKIES_DIR = APP_DATA_DIR / "account_cookies"
ACCOUNTS_FILE = APP_DATA_DIR / "social_accounts.json"
FB_PAGES_FILE = APP_DATA_DIR / "tracked_fb_pages.json"
UPLOAD_QUEUE_FILE = APP_DATA_DIR / "upload_queue.json"
POSTED_FILE = APP_DATA_DIR / "posted_videos.json"
LIBRARY_FILE = APP_DATA_DIR / "media_library.json"
ANALYTICS_FILE = APP_DATA_DIR / "channel_analytics.json"

PLATFORMS: Dict[str, dict] = {
    "youtube": {
        "label": "YouTube",
        "login_url": "https://accounts.google.com/ServiceLogin?service=youtube&continue=https://www.youtube.com",
        "upload_url": "https://studio.youtube.com",
        "domains": ("youtube.com", "youtu.be", "google.com"),
    },
    "tiktok": {
        "label": "TikTok",
        "login_url": "https://www.tiktok.com/login",
        "upload_url": "https://www.tiktok.com/tiktokstudio/upload",
        "domains": ("tiktok.com",),
    },
    "facebook": {
        "label": "Facebook",
        "login_url": "https://www.facebook.com/login",
        "upload_url": "https://www.facebook.com/reels/create",
        "domains": ("facebook.com", "fb.watch", "fb.com"),
    },
    "instagram": {
        "label": "Instagram",
        "login_url": "https://www.instagram.com/accounts/login/",
        "upload_url": "https://www.instagram.com/",
        "domains": ("instagram.com",),
    },
    "douyin": {
        "label": "Douyin (抖音)",
        "login_url": "https://www.douyin.com/",
        "upload_url": "https://creator.douyin.com/creator-micro/content/upload",
        "domains": ("douyin.com",),
    },
    "bilibili": {
        "label": "Bilibili",
        "login_url": "https://passport.bilibili.com/login",
        "upload_url": "https://member.bilibili.com/platform/upload/video/frame",
        "domains": ("bilibili.com", "bilibili.tv", "b23.tv"),
    },
    "x": {
        "label": "X (Twitter)",
        "login_url": "https://x.com/i/flow/login",
        "upload_url": "https://x.com/compose/post",
        "domains": ("x.com", "twitter.com"),
    },
}


# =============================================================================
# MINIMAL PURE-PYTHON RFC-6455 WEBSOCKET CLIENT FOR CHROMIUM/EDGE CDP
# =============================================================================
def _cdp_call(ws_url: str, method: str, params: Optional[dict] = None, timeout: float = 8.0) -> dict:
    """Send a single JSON-RPC command over localhost Chrome DevTools WebSocket and return `result`."""
    parsed = urllib.parse.urlparse(ws_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 9222
    path = parsed.path or "/"

    sock = socket.create_connection((host, port), timeout=timeout)
    try:
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        handshake = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            "Sec-WebSocket-Version: 13\r\n\r\n"
        )
        sock.sendall(handshake.encode("ascii"))
        resp_hdr = b""
        while b"\r\n\r\n" not in resp_hdr:
            chunk = sock.recv(4096)
            if not chunk:
                raise RuntimeError("CDP WebSocket closed during handshake")
            resp_hdr += chunk

        msg_bytes = json.dumps({"id": 1, "method": method, "params": params or {}}).encode("utf-8")
        mask_key = os.urandom(4)
        masked = bytes(b ^ mask_key[i % 4] for i, b in enumerate(msg_bytes))
        n = len(msg_bytes)
        if n < 126:
            frame = struct.pack("!BB", 0x81, 0x80 | n) + mask_key + masked
        elif n < 65536:
            frame = struct.pack("!BBH", 0x81, 0x80 | 126, n) + mask_key + masked
        else:
            frame = struct.pack("!BBQ", 0x81, 0x80 | 127, n) + mask_key + masked
        sock.sendall(frame)

        # Read frames until response id == 1 arrives
        def _recv_exact(cnt: int) -> bytes:
            buf = b""
            while len(buf) < cnt:
                c = sock.recv(cnt - len(buf))
                if not c:
                    raise EOFError("Socket closed")
                buf += c
            return buf

        while True:
            b0, b1 = struct.unpack("!BB", _recv_exact(2))
            opcode = b0 & 0x0F
            is_masked = bool(b1 & 0x80)
            plen = b1 & 0x7F
            if plen == 126:
                plen = struct.unpack("!H", _recv_exact(2))[0]
            elif plen == 127:
                plen = struct.unpack("!Q", _recv_exact(8))[0]
            mkey = _recv_exact(4) if is_masked else b""
            payload = _recv_exact(plen)
            if is_masked:
                payload = bytes(b ^ mkey[i % 4] for i, b in enumerate(payload))
            if opcode == 0x8:
                break
            if opcode == 0x1:
                obj = json.loads(payload.decode("utf-8", errors="replace"))
                if obj.get("id") == 1:
                    return obj.get("result") or {}
    finally:
        try:
            sock.close()
        except Exception:
            pass
    return {}


def find_chromium_browser() -> str:
    """Locate Microsoft Edge (pre-installed on all Windows 10/11) or Chrome/Brave."""
    candidates = [
        os.path.join(os.environ.get("ProgramFiles(x86)", ""), "Microsoft", "Edge", "Application", "msedge.exe"),
        os.path.join(os.environ.get("ProgramFiles", ""), "Microsoft", "Edge", "Application", "msedge.exe"),
        os.path.join(os.environ.get("ProgramFiles", ""), "Google", "Chrome", "Application", "chrome.exe"),
        os.path.join(os.environ.get("ProgramFiles(x86)", ""), "Google", "Chrome", "Application", "chrome.exe"),
        os.path.join(os.environ.get("LOCALAPPDATA", ""), "Google", "Chrome", "Application", "chrome.exe"),
        os.path.join(os.environ.get("ProgramFiles", ""), "BraveSoftware", "Brave-Browser", "Application", "brave.exe"),
    ]
    for p in candidates:
        if p and os.path.isfile(p):
            return p
    return shutil.which("msedge") or shutil.which("chrome") or ""


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


# =============================================================================
# 1. MULTI-ACCOUNT MANAGEMENT & ISOLATED BROWSER SIGN-IN
# =============================================================================
def list_accounts() -> List[dict]:
    if not ACCOUNTS_FILE.is_file():
        return []
    try:
        data = json.loads(ACCOUNTS_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _save_accounts(accs: List[dict]):
    APP_DATA_DIR.mkdir(parents=True, exist_ok=True)
    ACCOUNTS_FILE.write_text(json.dumps(accs, ensure_ascii=False, indent=2), encoding="utf-8")


def set_default_account(acc_id: str):
    accs = list_accounts()
    target_plat = None
    for a in accs:
        if a.get("id") == acc_id:
            target_plat = a.get("platform")
            break
    if not target_plat:
        return
    for a in accs:
        if a.get("platform") == target_plat:
            a["is_default"] = (a.get("id") == acc_id)
    _save_accounts(accs)


def remove_account(acc_id: str):
    accs = list_accounts()
    kept = []
    removed_plat = None
    for a in accs:
        if a.get("id") == acc_id:
            removed_plat = a.get("platform")
            p_dir = Path(a.get("profile_dir") or "")
            c_file = Path(a.get("cookie_file") or "")
            if p_dir.is_dir():
                shutil.rmtree(p_dir, ignore_errors=True)
            if c_file.is_file():
                c_file.unlink(missing_ok=True)
        else:
            kept.append(a)
    if removed_plat and not any(x.get("platform") == removed_plat and x.get("is_default") for x in kept):
        for x in kept:
            if x.get("platform") == removed_plat:
                x["is_default"] = True
                break
    _save_accounts(kept)


def get_default_cookie_for_url(url: str) -> str:
    host = (urllib.parse.urlparse(url).hostname or "").lower()
    if not host:
        return ""
    accs = list_accounts()
    matched_plat = None
    for pkey, pinfo in PLATFORMS.items():
        if any(host == d or host.endswith("." + d) for d in pinfo["domains"]):
            matched_plat = pkey
            break
    if not matched_plat:
        return ""
    plat_accs = [a for a in accs if a.get("platform") == matched_plat and os.path.isfile(a.get("cookie_file", ""))]
    if not plat_accs:
        return ""
    for a in plat_accs:
        if a.get("is_default"):
            return a["cookie_file"]
    return plat_accs[0]["cookie_file"]


def interactive_browser_signin(
    platform_key: str,
    account_label_hint: str = "",
    existing_acc_id: str = "",
    log: Optional[Callable[[str], None]] = None,
) -> dict:
    """Open an isolated browser window for the user to sign in; once closed, extract cookies & identity."""
    browser_exe = find_chromium_browser()
    if not browser_exe:
        raise RuntimeError("Không tìm thấy trình duyệt Microsoft Edge hoặc Google Chrome trên máy!")

    pinfo = PLATFORMS.get(platform_key, PLATFORMS["youtube"])
    PROFILES_DIR.mkdir(parents=True, exist_ok=True)
    COOKIES_DIR.mkdir(parents=True, exist_ok=True)

    acc_id = existing_acc_id or f"{platform_key}_{int(time.time())}"
    prof_dir = PROFILES_DIR / acc_id
    prof_dir.mkdir(parents=True, exist_ok=True)
    port = _pick_free_port()

    if log:
        log(
            f"🌐 Đang mở cửa sổ trình duyệt riêng cho {pinfo['label']}...\n"
            "👉 Hãy đăng nhập tài khoản của bạn trong cửa sổ vừa mở, sau đó ĐÓNG cửa sổ trình duyệt đó lại để lưu phiên!"
        )

    cmd = [
        browser_exe,
        f"--user-data-dir={prof_dir}",
        f"--remote-debugging-port={port}",
        "--remote-allow-origins=*",
        "--no-first-run",
        "--no-default-browser-check",
        "--new-window",
        pinfo["login_url"],
    ]
    proc = subprocess.Popen(cmd)

    # Poll CDP while window is open so we capture the latest cookies & page title right before user closes it!
    captured_cookies: List[dict] = []
    detected_handle = ""

    while proc.poll() is None:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/json", timeout=1.5) as r:
                tabs = json.loads(r.read().decode("utf-8"))
            page_tabs = [t for t in tabs if t.get("type") == "page" and t.get("webSocketDebuggerUrl")]
            if page_tabs:
                ws_u = page_tabs[0]["webSocketDebuggerUrl"]
                res = _cdp_call(ws_u, "Network.getAllCookies", timeout=3.0)
                if res.get("cookies"):
                    captured_cookies = res["cookies"]
                for t in page_tabs:
                    t_url = t.get("url", "")
                    t_title = t.get("title", "")
                    if platform_key == "tiktok" and "/@" in t_url:
                        detected_handle = "@" + t_url.split("/@", 1)[1].split("/")[0].split("?")[0]
                    elif t_title and not any(k in t_title.lower() for k in ("sign in", "đăng nhập", "log in")):
                        detected_handle = t_title[:40]
        except Exception:
            pass
        time.sleep(1.5)

    # Detect unique platform UID from cookies (e.g. Facebook c_user, Bilibili DedeUserID) to avoid duplicate entries
    uid_val = ""
    for c in captured_cookies:
        nm = c.get("name", "")
        if platform_key == "facebook" and nm == "c_user":
            uid_val = c.get("value", "")
            break
        if platform_key == "bilibili" and nm == "DedeUserID":
            uid_val = c.get("value", "")
            break
    if not uid_val and detected_handle.startswith("@"):
        uid_val = detected_handle.lower()

    # Write Netscape cookies.txt
    cookie_path = COOKIES_DIR / f"{acc_id}.txt"
    lines = ["# Netscape HTTP Cookie File"]
    for c in captured_cookies:
        dom = str(c.get("domain") or "")
        if not dom:
            continue
        inc = "TRUE" if dom.startswith(".") else "FALSE"
        path = str(c.get("path") or "/")
        sec = "TRUE" if c.get("secure") else "FALSE"
        exp = int(c.get("expires") or (time.time() + 30 * 86400))
        if exp < 0:
            exp = int(time.time() + 7 * 86400)
        lines.append(f"{dom}\t{inc}\t{path}\t{sec}\t{exp}\t{c.get('name','')}\t{c.get('value','')}")
    cookie_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    accs = list_accounts()
    disp_name = (account_label_hint or detected_handle or uid_val or f"Tài khoản #{len(accs)+1}").strip()

    # Deduplicate if signing into an already-saved account
    existing = None
    for a in accs:
        if a.get("id") == acc_id or (uid_val and a.get("platform") == platform_key and a.get("uid") == uid_val):
            existing = a
            break

    has_default = any(a.get("platform") == platform_key and a.get("is_default") for a in accs)
    if existing:
        existing["display_name"] = f"{pinfo['label']} — {disp_name}"
        existing["cookie_file"] = str(cookie_path)
        existing["profile_dir"] = str(prof_dir)
        existing["needs_relogin"] = len(captured_cookies) < 3
        existing["updated_at"] = int(time.time())
        entry = existing
    else:
        entry = {
            "id": acc_id,
            "platform": platform_key,
            "platform_label": pinfo["label"],
            "uid": uid_val,
            "display_name": f"{pinfo['label']} — {disp_name}",
            "profile_dir": str(prof_dir),
            "cookie_file": str(cookie_path),
            "channel_url": "",
            "is_default": not has_default,
            "needs_relogin": len(captured_cookies) < 3,
            "updated_at": int(time.time()),
        }
        accs.append(entry)

    _save_accounts(accs)
    if log:
        log(f"✔ Đã lưu phiên đăng nhập: {entry['display_name']} ({len(captured_cookies)} cookie)")
    return entry


def import_cookie_txt_account(platform_key: str, label: str, src_cookie_txt: str) -> dict:
    """Allow importing an existing Netscape `cookies.txt` file directly as a platform account."""
    pinfo = PLATFORMS.get(platform_key, PLATFORMS["youtube"])
    COOKIES_DIR.mkdir(parents=True, exist_ok=True)
    acc_id = f"{platform_key}_cookie_{int(time.time())}"
    dest_c = COOKIES_DIR / f"{acc_id}.txt"
    shutil.copy2(src_cookie_txt, dest_c)
    accs = list_accounts()
    has_def = any(a.get("platform") == platform_key and a.get("is_default") for a in accs)
    entry = {
        "id": acc_id,
        "platform": platform_key,
        "platform_label": pinfo["label"],
        "uid": "",
        "display_name": f"{pinfo['label']} — {label or Path(src_cookie_txt).stem}",
        "profile_dir": "",
        "cookie_file": str(dest_c),
        "channel_url": "",
        "is_default": not has_def,
        "needs_relogin": False,
        "updated_at": int(time.time()),
    }
    accs.append(entry)
    _save_accounts(accs)
    return entry


# =============================================================================
# 2. TRENDING / POPULAR VIDEOS DISCOVERY (`Các video nổi bật`)
# =============================================================================
def list_tracked_fb_pages() -> List[str]:
    if FB_PAGES_FILE.is_file():
        try:
            return json.loads(FB_PAGES_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return []


def save_tracked_fb_pages(pages: List[str]):
    APP_DATA_DIR.mkdir(parents=True, exist_ok=True)
    FB_PAGES_FILE.write_text(json.dumps(pages, ensure_ascii=False, indent=2), encoding="utf-8")


def discover_trending_videos(
    platform: str = "youtube",          # youtube | tiktok | douyin | bilibili | facebook | instagram
    query_or_category: str = "",        # keyword, hashtag, page URL, or country code (VN/US/JP/KR)
    min_views: int = 0,
    min_likes: int = 0,
    max_results: int = 20,
    sort_by: str = "views",             # "views" | "likes" | "newest"
    log: Optional[Callable[[str], None]] = None,
    cancelled: Optional[Callable[[], bool]] = None,
) -> List[dict]:
    """Fetch popular/trending videos with real view/like counts & filtering."""
    items: List[dict] = []

    # Fast native API path for Bilibili Popular Chart
    if platform == "bilibili" and not query_or_category.strip():
        try:
            if log:
                log("🔥 Đang đọc bảng xếp hạng Video Nổi Bật trên Bilibili...")
            req = urllib.request.Request(
                f"https://api.bilibili.com/x/web-interface/popular?ps={min(50, max_results*2)}&pn=1",
                headers={"User-Agent": "Mozilla/5.0"},
            )
            with urllib.request.urlopen(req, timeout=15) as r:
                bdata = json.loads(r.read().decode("utf-8"))
            for v in bdata.get("data", {}).get("list", []):
                stat = v.get("stat", {})
                views = int(stat.get("view") or 0)
                likes = int(stat.get("like") or 0)
                if views < min_views or likes < min_likes:
                    continue
                bvid = v.get("bvid", "")
                items.append({
                    "title": v.get("title", ""),
                    "url": f"https://www.bilibili.com/video/{bvid}",
                    "uploader": v.get("owner", {}).get("name", ""),
                    "views": views,
                    "likes": likes,
                    "comments": int(stat.get("reply") or 0),
                    "shares": int(stat.get("share") or 0),
                    "duration": float(v.get("duration") or 0),
                    "timestamp": int(v.get("pubdate") or 0),
                    "thumbnail": v.get("pic", ""),
                    "platform": "Bilibili",
                })
        except Exception as e:
            if log:
                log(f"ℹ API Bilibili bận ({e}) ➜ Chuyển sang quét bằng yt-dlp...")

    if not items:
        ytdlp = ext_tools.ensure_ytdlp(log=log, cancelled=cancelled)
        q = query_or_category.strip()
        fetch_n = max(max_results, min(50, max_results * 2))

        target_urls: List[str] = []
        if q.startswith(("http://", "https://")):
            target_urls = [q]
        elif platform == "youtube":
            if q and len(q) > 2:
                target_urls = [f"ytsearch{fetch_n}:{q}"]
            else:
                region = (q or "VN").upper()
                kw = {"VN": "xu hướng thịnh hành Việt Nam", "US": "trending viral videos", "JP": "急上昇 人気動画", "KR": "인기 급상승 동영상"}.get(region, f"trending {region}")
                target_urls = [f"ytsearch{fetch_n}:{kw}"]
        elif platform == "tiktok":
            tag = q.lstrip("#@") or "xuhuong"
            target_urls = [f"https://www.tiktok.com/tag/{urllib.parse.quote(tag)}"]
        elif platform == "bilibili":
            target_urls = [f"bilisearch{fetch_n}:{q or '热门'}"]
        elif platform == "facebook":
            pages = list_tracked_fb_pages()
            if q:
                target_urls = [q if q.startswith("http") else f"https://www.facebook.com/{q}/videos"]
            elif pages:
                sample_p = random.sample(pages, min(3, len(pages)))
                target_urls = [p if p.startswith("http") else f"https://www.facebook.com/{p}/videos" for p in sample_p]
            else:
                raise RuntimeError("Với Facebook, hãy nhập đường dẫn Trang (Fanpage) hoặc thêm Trang bằng nút [+] trước!")
        elif platform == "instagram":
            tag = q.lstrip("#@") or "reels"
            target_urls = [f"https://www.instagram.com/{tag}/reels/"]
        elif platform == "douyin":
            target_urls = [q if q.startswith("http") else "https://www.douyin.com/hot"]

        cfile = get_default_cookie_for_url(f"https://www.{platform}.com")
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0

        for t_url in target_urls:
            if cancelled and cancelled():
                raise InterruptedError("Đã hủy quét video nổi bật")
            if log:
                log(f"🔍 Đang quét video nổi bật ({PLATFORMS.get(platform, {}).get('label', platform)}): {t_url}...")
            cmd = [
                str(ytdlp),
                "--dump-json",
                "--flat-playlist",
                "--playlist-end", str(fetch_n),
                "--no-warnings",
                "--socket-timeout", "20",
            ]
            if cfile and os.path.isfile(cfile):
                cmd += ["--cookies", cfile]
            cmd.append(t_url)

            proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", creationflags=flags)
            for line in (proc.stdout or "").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    v = json.loads(line)
                    views = int(v.get("view_count") or 0)
                    likes = int(v.get("like_count") or 0)
                    if views < min_views or likes < min_likes:
                        continue
                    v_url = v.get("webpage_url") or v.get("url") or ""
                    if v_url and not v_url.startswith("http") and platform == "youtube":
                        v_url = f"https://www.youtube.com/watch?v={v.get('id', v_url)}"
                    if not v_url:
                        continue
                    items.append({
                        "title": v.get("title") or "Video nổi bật",
                        "url": v_url,
                        "uploader": v.get("uploader") or v.get("channel") or "",
                        "views": views,
                        "likes": likes,
                        "comments": int(v.get("comment_count") or 0),
                        "shares": int(v.get("repost_count") or 0),
                        "duration": float(v.get("duration") or 0.0),
                        "timestamp": int(v.get("timestamp") or 0),
                        "thumbnail": (v.get("thumbnails") or [{}])[-1].get("url", "") or v.get("thumbnail", ""),
                        "platform": PLATFORMS.get(platform, {}).get("label", platform),
                    })
                except Exception:
                    continue

    if sort_by == "likes":
        items.sort(key=lambda x: (x["likes"], x["views"]), reverse=True)
    elif sort_by == "newest":
        items.sort(key=lambda x: x["timestamp"], reverse=True)
    else:
        items.sort(key=lambda x: x["views"], reverse=True)

    return items[:max_results]


# =============================================================================
# 3. UPLOAD QUEUE & POSTED VIDEOS REGISTRY (`Đăng video` & `Video đã đăng`)
# =============================================================================
@dataclass
class UploadJob:
    job_id: str
    file_path: str
    account_id: str
    account_display: str
    platform: str
    title: str
    description: str = ""
    privacy: str = "public"       # public | unlisted | private
    status: str = "queued"        # queued | uploading | check_posted | posted | error
    post_url: str = ""
    created_at: int = field(default_factory=lambda: int(time.time()))


def load_upload_queue() -> List[UploadJob]:
    if not UPLOAD_QUEUE_FILE.is_file():
        return []
    try:
        raw = json.loads(UPLOAD_QUEUE_FILE.read_text(encoding="utf-8"))
        out = []
        fields = set(UploadJob.__dataclass_fields__.keys())
        for x in raw:
            if isinstance(x, dict):
                c = {k: v for k, v in x.items() if k in fields}
                # Safety rule from K-Media Downloader: if app closed mid-upload, mark `check_posted`!
                if c.get("status") == "uploading":
                    c["status"] = "check_posted"
                out.append(UploadJob(**c))
        return out
    except Exception:
        return []


def save_upload_queue(jobs: List[UploadJob]):
    APP_DATA_DIR.mkdir(parents=True, exist_ok=True)
    UPLOAD_QUEUE_FILE.write_text(
        json.dumps([asdict(j) for j in jobs], ensure_ascii=False, indent=2), encoding="utf-8"
    )


def list_posted_videos(hide_missing_files: bool = False) -> List[dict]:
    if not POSTED_FILE.is_file():
        return []
    try:
        items = json.loads(POSTED_FILE.read_text(encoding="utf-8"))
        if not isinstance(items, list):
            return []
        for it in items:
            it["file_exists"] = os.path.isfile(it.get("file_path", ""))
        if hide_missing_files:
            return [it for it in items if it["file_exists"]]
        return items
    except Exception:
        return []


def record_posted_video(job: UploadJob, post_url: str = ""):
    items = list_posted_videos(hide_missing_files=False)
    entry = {
        "id": job.job_id,
        "file_path": job.file_path,
        "title": job.title,
        "description": job.description,
        "platform": job.platform,
        "account_id": job.account_id,
        "account_display": job.account_display,
        "post_url": post_url or PLATFORMS.get(job.platform, {}).get("upload_url", ""),
        "posted_at": int(time.time()),
    }
    items.insert(0, entry)
    APP_DATA_DIR.mkdir(parents=True, exist_ok=True)
    POSTED_FILE.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")


def delete_posted_records(record_ids: List[str]):
    ids = set(record_ids)
    kept = [x for x in list_posted_videos(False) if x.get("id") not in ids]
    APP_DATA_DIR.mkdir(parents=True, exist_ok=True)
    POSTED_FILE.write_text(json.dumps(kept, ensure_ascii=False, indent=2), encoding="utf-8")


def execute_browser_upload(job: UploadJob, log: Optional[Callable[[str], None]] = None) -> str:
    """Open the account's isolated signed-in browser directly on the studio upload page,
    automatically attach the video file via CDP when `<input type=file>` appears, and copy caption!"""
    if not os.path.isfile(job.file_path):
        raise FileNotFoundError(f"Không tìm thấy tệp video cần đăng: {job.file_path}")

    browser_exe = find_chromium_browser()
    if not browser_exe:
        raise RuntimeError("Không tìm thấy trình duyệt Microsoft Edge hoặc Chrome trên máy.")

    accs = list_accounts()
    acc = next((a for a in accs if a.get("id") == job.account_id), None)
    pinfo = PLATFORMS.get(job.platform, PLATFORMS["youtube"])
    prof_dir = Path(acc["profile_dir"]) if (acc and acc.get("profile_dir")) else (PROFILES_DIR / job.account_id)
    prof_dir.mkdir(parents=True, exist_ok=True)
    port = _pick_free_port()

    # Copy Title + Description to Windows clipboard for 1-paste convenience alongside auto file attach
    full_caption = f"{job.title}\n\n{job.description}".strip()
    try:
        subprocess.run(["clip"], input=full_caption.encode("utf-16le"), check=False, creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0)
    except Exception:
        pass

    if log:
        log(
            f"📤 Đang mở trình duyệt đăng bài cho [{job.account_display}]...\n"
            "  • Hệ thống tự động chọn tệp video lên khung tải lên và đã chép sẵn Tiêu đề + Mô tả vào Clipboard (Ctrl+V).\n"
            "  • Sau khi bấm Đăng (Publish) xong, hãy đóng cửa sổ trình duyệt để hoàn tất ghi nhận!"
        )

    cmd = [
        browser_exe,
        f"--user-data-dir={prof_dir}",
        f"--remote-debugging-port={port}",
        "--remote-allow-origins=*",
        "--no-first-run",
        "--new-window",
        pinfo["upload_url"],
    ]
    proc = subprocess.Popen(cmd)
    file_attached = False
    detected_post_url = ""

    while proc.poll() is None:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/json", timeout=1.5) as r:
                tabs = json.loads(r.read().decode("utf-8"))
            page_tabs = [t for t in tabs if t.get("type") == "page" and t.get("webSocketDebuggerUrl")]
            if page_tabs:
                ws_u = page_tabs[0]["webSocketDebuggerUrl"]
                if not file_attached:
                    _cdp_call(ws_u, "DOM.enable")
                    doc = _cdp_call(ws_u, "DOM.getDocument", {"depth": 1})
                    root_id = doc.get("root", {}).get("nodeId")
                    if root_id:
                        qres = _cdp_call(ws_u, "DOM.querySelector", {"nodeId": root_id, "selector": "input[type='file']"})
                        nid = qres.get("nodeId", 0)
                        if nid:
                            _cdp_call(ws_u, "DOM.setFileInputFiles", {"files": [str(Path(job.file_path).resolve())], "nodeId": nid})
                            file_attached = True
                            if log:
                                log("  ✔ Đã tự động nạp tệp video vào trình tải lên của nền tảng!")
                for t in page_tabs:
                    u = t.get("url", "")
                    if any(k in u for k in ("youtube.com/watch?v=", "youtu.be/", "/video/", "facebook.com/reel/")):
                        detected_post_url = u
        except Exception:
            pass
        time.sleep(1.8)

    final_url = detected_post_url or pinfo["upload_url"]
    record_posted_video(job, final_url)
    return final_url


# =============================================================================
# 4. UNIFIED MEDIA LIBRARY (`Thư viện`) & CHANNEL ANALYTICS (`Thống kê`)
# =============================================================================
def list_library_items(only_reup: bool = False) -> List[dict]:
    if not LIBRARY_FILE.is_file():
        return []
    try:
        items = json.loads(LIBRARY_FILE.read_text(encoding="utf-8"))
        if not isinstance(items, list):
            return []
        for it in items:
            fp = it.get("file_path", "")
            it["exists"] = os.path.isfile(fp)
            reup_cand = str(Path(fp).with_name(f"{Path(fp).stem}_reup.mp4")) if fp else ""
            it["reup_companion"] = reup_cand if (reup_cand and os.path.isfile(reup_cand)) else ""
        if only_reup:
            return [x for x in items if x.get("kind") == "reup" or x["file_path"].lower().endswith("_reup.mp4") or x["reup_companion"]]
        return items
    except Exception:
        return []


def register_library_item(
    file_path: str,
    title: str = "",
    source_url: str = "",
    video_id_key: str = "",
    kind: str = "downloaded",  # downloaded | dubbed | reup | recap | clip | edited
):
    if not file_path:
        return
    fp = str(Path(file_path).resolve())
    items = [x for x in list_library_items() if str(x.get("file_path", "")).lower() != fp.lower()]
    items.insert(0, {
        "file_path": fp,
        "title": title or Path(fp).stem,
        "source_url": source_url,
        "video_id_key": video_id_key,
        "kind": kind,
        "added_at": int(time.time()),
    })
    APP_DATA_DIR.mkdir(parents=True, exist_ok=True)
    LIBRARY_FILE.write_text(json.dumps(items[:2000], ensure_ascii=False, indent=2), encoding="utf-8")


def rename_library_item(old_file_path: str, new_stem_name: str) -> str:
    """Rename a library video AND its companion `.srt`, `.post.txt`, `_thumbnail.jpg`, `_reup.mp4`,
    updating both Library and Posted Videos so posted items aren't treated as new!"""
    old_p = Path(old_file_path).resolve()
    if not old_p.is_file():
        raise FileNotFoundError("Tệp video không còn tồn tại trên ổ đĩa.")
    safe_stem = re.sub(r'[<>:"/\\|?*]+', "_", new_stem_name.strip())
    if not safe_stem:
        raise ValueError("Tên mới không hợp lệ.")

    new_p = old_p.with_name(f"{safe_stem}{old_p.suffix}")
    if new_p.exists() and new_p != old_p:
        raise FileExistsError("Đã có tệp khác trùng tên này trong thư mục.")

    old_stem = old_p.stem
    old_p.rename(new_p)

    # Rename companion files automatically
    for comp in old_p.parent.glob(f"{old_stem}*"):
        if comp == new_p:
            continue
        suffix_tail = comp.name[len(old_stem) :]
        if suffix_tail.startswith((".", "_reup", "_thumbnail")):
            try:
                comp.rename(old_p.parent / f"{safe_stem}{suffix_tail}")
            except OSError:
                pass

    # Update Library
    items = list_library_items()
    for it in items:
        if str(it.get("file_path", "")).lower() == str(old_p).lower():
            it["file_path"] = str(new_p)
            it["title"] = safe_stem
    LIBRARY_FILE.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")

    # Update Posted Videos
    posted = list_posted_videos(False)
    changed_p = False
    for pv in posted:
        if str(pv.get("file_path", "")).lower() == str(old_p).lower():
            pv["file_path"] = str(new_p)
            changed_p = True
    if changed_p:
        POSTED_FILE.write_text(json.dumps(posted, ensure_ascii=False, indent=2), encoding="utf-8")

    return str(new_p)


def load_cached_analytics() -> dict:
    if ANALYTICS_FILE.is_file():
        try:
            return json.loads(ANALYTICS_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def refresh_channel_analytics(
    days: int = 28,               # 7 | 28 | 90
    only_app_posted: bool = False,
    account_filter_id: str = "",  # "" = all accounts
    log: Optional[Callable[[str], None]] = None,
    cancelled: Optional[Callable[[], bool]] = None,
) -> dict:
    """Compute 7/28/90-day statistics across posted videos / signed-in channel URLs via yt-dlp."""
    ytdlp = ext_tools.ensure_ytdlp(log=log, cancelled=cancelled)
    cutoff_ts = time.time() - (days * 86400)
    posted = list_posted_videos(False)
    if account_filter_id:
        posted = [p for p in posted if p.get("account_id") == account_filter_id]

    target_urls: List[Tuple[str, str]] = []
    if only_app_posted:
        for p in posted:
            if p.get("posted_at", 0) >= cutoff_ts and str(p.get("post_url", "")).startswith("http"):
                u = p["post_url"]
                if not any(x in u for x in ("studio.youtube.com", "tiktokstudio/upload", "reels/create")):
                    target_urls.append((u, p.get("account_id", "")))
    else:
        accs = list_accounts()
        if account_filter_id:
            accs = [a for a in accs if a.get("id") == account_filter_id]
        for a in accs:
            if a.get("channel_url"):
                target_urls.append((a["channel_url"], a["id"]))
        for p in posted:
            u = p.get("post_url", "")
            if u.startswith("http") and not any(x in u for x in ("studio.youtube.com", "tiktokstudio/upload", "reels/create")):
                target_urls.append((u, p.get("account_id", "")))

    total_videos = 0
    total_views = 0
    total_likes = 0
    total_comments = 0
    total_shares = 0
    durations: List[float] = []
    followers = 0
    seen_urls = set()

    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    for u, aid in target_urls:
        if u in seen_urls:
            continue
        seen_urls.add(u)
        if cancelled and cancelled():
            break
        if log:
            log(f"📊 Đang đọc số liệu từ: {u}...")
        cfile = get_default_cookie_for_url(u)
        cmd = [str(ytdlp), "--dump-json", "--flat-playlist", "--playlist-end", "30", "--no-warnings"]
        if cfile and os.path.isfile(cfile):
            cmd += ["--cookies", cfile]
        cmd.append(u)
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", creationflags=flags)
        for ln in (proc.stdout or "").splitlines():
            if not ln.strip():
                continue
            try:
                v = json.loads(ln)
                ts = int(v.get("timestamp") or time.time())
                if ts < cutoff_ts:
                    continue
                total_videos += 1
                total_views += int(v.get("view_count") or 0)
                total_likes += int(v.get("like_count") or 0)
                total_comments += int(v.get("comment_count") or 0)
                total_shares += int(v.get("repost_count") or 0)
                if v.get("duration"):
                    durations.append(float(v["duration"]))
                if v.get("channel_follower_count"):
                    followers = max(followers, int(v["channel_follower_count"]))
            except Exception:
                continue

    summary = {
        "days": days,
        "only_app_posted": only_app_posted,
        "videos": total_videos if total_videos > 0 else len(posted),
        "views": total_views,
        "avg_duration_sec": round(sum(durations) / len(durations), 1) if durations else 0.0,
        "likes": total_likes,
        "comments": total_comments,
        "shares": total_shares,
        "followers": followers,
        "updated_at": int(time.time()),
    }
    APP_DATA_DIR.mkdir(parents=True, exist_ok=True)
    ANALYTICS_FILE.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary
