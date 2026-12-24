"""Per-Account Tracked Channels & Multi-Action Video Lifecycle Passport (`dubber/channel_tracker.py`).

Tracks every stage a user performs on a channel's video (bound strictly to logged-in `uid` + Firestore sync):
- `downloaded` : Video gốc đã được tải về máy (nhớ vĩnh viễn kể cả khi đã xóa tệp `.mp4` để dọn ổ cứng)
- `dubbed`     : Đã Dịch & Lồng tiếng / Làm phụ đề
- `recapped`   : Đã làm Tóm tắt / Review Phim (hoặc chia tập Series)
- `clipped`    : Đã cắt Clip ngắn Viral / Đóng khung Re-up 9:16 / Sửa video
- `posted`     : Đã đăng lên kênh mạng xã hội (YouTube / TikTok / Facebook...)
- `ignored`    : Đã đánh dấu bỏ qua (quảng cáo, trailer, video không muốn tải)

Includes automatic `local_path -> video_key` reverse linking (`record_action_for_source`) so even when a
downloaded `.mp4` is opened later as a local file in Tab 1 (Lồng tiếng), Tab 3 (Review Phim / Cắt Clip),
or Tab 4 (Đăng kênh), the corresponding video on the saved channel automatically lights up its badge!
"""
from __future__ import annotations

import base64
import datetime
import hashlib
import json
import os
import re
import threading
import time
import urllib.parse
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

APP_DATA_DIR = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming")) / "VideoDubber"
TRACKER_DIR = APP_DATA_DIR / "account_channels"

_LOCK = threading.RLock()
_SYNC_TIMER: Optional[threading.Timer] = None

VALID_ACTIONS = ("downloaded", "dubbed", "recapped", "clipped", "posted", "ignored")
_SHORT_ACT_ENCODE = {
    "downloaded": "dl",
    "dubbed": "du",
    "recapped": "rc",
    "clipped": "cl",
    "posted": "po",
    "ignored": "ig",
}
_SHORT_ACT_DECODE = {v: k for k, v in _SHORT_ACT_ENCODE.items()}
_STATUS_RANK = {"new": 0, "ignored": 1, "downloaded": 2, "clipped": 3, "dubbed": 4, "recapped": 4, "posted": 5}


def get_active_uid() -> str:
    """Return the strictly isolated account UID currently signed in (`'local_guest'` if unauthenticated)."""
    try:
        from . import auth
        u = auth.get_current_user()
        if isinstance(u, dict) and u.get("uid"):
            raw = str(u["uid"]).strip()
            safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw)
            return safe or "local_guest"
    except Exception:
        pass
    return "local_guest"


def _ledger_path(uid: Optional[str] = None) -> Path:
    TRACKER_DIR.mkdir(parents=True, exist_ok=True)
    u = re.sub(r"[^A-Za-z0-9_.-]+", "_", (uid or get_active_uid()).strip()) or "local_guest"
    return TRACKER_DIR / f"{u}.json"


def _empty_ledger(uid: str) -> dict:
    return {
        "uid": uid,
        "version": 2,
        "updated_at": int(time.time()),
        "channels": {},          # channel_key -> channel dict
        "scan_snapshots": {},    # channel_key -> lightweight last-scan snapshot (works even before ⭐ saving!)
        "deleted_channels": {},  # channel_key -> deleted_at ts
        "videos": {},            # video_key -> multi-action record dict
        "path_index": {},        # normcase(abspath) -> video_key (reverse lookup from local .mp4!)
    }


def _normalize_record_actions(rec: dict) -> Dict[str, dict]:
    """Ensure backward-compatible `actions` dict exists on every video record."""
    acts = rec.get("actions")
    if not isinstance(acts, dict):
        acts = {}
    ts = int(rec.get("updated_at") or time.time())
    st = str(rec.get("status") or "").strip()
    if st in VALID_ACTIONS and st not in acts:
        acts[st] = {"ts": ts}
    if st == "dubbed" and "downloaded" not in acts and rec.get("local_path"):
        acts["downloaded"] = {"ts": ts, "path": str(rec.get("local_path") or "")}
    if rec.get("local_path") and "downloaded" not in acts and st != "ignored":
        acts["downloaded"] = {"ts": ts, "path": str(rec.get("local_path") or "")}
    if rec.get("dubbed_path") and "dubbed" not in acts:
        acts["dubbed"] = {"ts": ts, "path": str(rec.get("dubbed_path") or "")}
    if rec.get("recap_path") and "recapped" not in acts:
        acts["recapped"] = {"ts": ts, "path": str(rec.get("recap_path") or "")}
    if rec.get("clip_path") and "clipped" not in acts:
        acts["clipped"] = {"ts": ts, "path": str(rec.get("clip_path") or "")}
    if rec.get("post_url") and "posted" not in acts:
        acts["posted"] = {"ts": ts, "url": str(rec.get("post_url") or "")}
    rec["actions"] = acts
    return acts


def _primary_status_from_actions(acts: Dict[str, dict]) -> str:
    if not acts:
        return "new"
    if "ignored" in acts and len(acts) == 1:
        return "ignored"
    for k in ("recapped", "dubbed", "posted", "clipped", "downloaded", "ignored"):
        if k in acts:
            return k
    return "downloaded"


def _load_ledger(uid: Optional[str] = None) -> dict:
    u = uid or get_active_uid()
    fp = _ledger_path(u)
    with _LOCK:
        if fp.is_file():
            try:
                data = json.loads(fp.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    data.setdefault("uid", u)
                    data.setdefault("channels", {})
                    data.setdefault("scan_snapshots", {})
                    data.setdefault("deleted_channels", {})
                    data.setdefault("videos", {})
                    data.setdefault("path_index", {})
                    return data
            except Exception:
                pass
        return _empty_ledger(u)


def _index_file_path(data: dict, file_path: str, vk: str) -> None:
    if not file_path or not vk:
        return
    try:
        np_key = os.path.normcase(os.path.abspath(str(file_path).strip()))
        p_idx = data.setdefault("path_index", {})
        p_idx[np_key] = vk
        if len(p_idx) > 30000:
            # Trim oldest keys
            for old_k in list(p_idx.keys())[:5000]:
                p_idx.pop(old_k, None)
    except Exception:
        pass


def _save_ledger(data: dict, uid: Optional[str] = None, trigger_cloud_sync: bool = True) -> None:
    u = uid or str(data.get("uid") or get_active_uid())
    fp = _ledger_path(u)
    data["uid"] = u
    data["version"] = 2
    data["updated_at"] = int(time.time())
    vids = data.get("videos") or {}
    if len(vids) > 25000:
        sorted_items = sorted(vids.items(), key=lambda kv: int((kv[1] or {}).get("updated_at", 0)), reverse=True)
        data["videos"] = dict(sorted_items[:25000])
    with _LOCK:
        tmp = fp.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(str(tmp), str(fp))
    if trigger_cloud_sync and u not in ("", "local_guest", "admin"):
        _schedule_cloud_sync(u)


# =============================================================================
# 1. ZLIB + BASE64 CLOUD SYNC WITH FIREBASE FIRESTORE (`users/{uid}`)
# =============================================================================
def encode_cloud_blob(data: dict) -> str:
    """Pack channels + multi-action video ledger into a compact zlib+base64 string (`VDCT2:...`)."""
    compact_videos = {}
    for vk, v in (data.get("videos") or {}).items():
        if not isinstance(v, dict):
            continue
        acts = _normalize_record_actions(v)
        act_codes = [_SHORT_ACT_ENCODE[a] for a in acts if a in _SHORT_ACT_ENCODE]
        compact_videos[vk] = {
            "s": _primary_status_from_actions(acts),
            "a": act_codes,
            "c": v.get("channel_key", ""),
            "t": str(v.get("title", ""))[:90],
            "u": int(v.get("updated_at") or 0),
        }
    payload = {
        "v": 2,
        "ts": int(data.get("updated_at") or time.time()),
        "ch": data.get("channels") or {},
        "del_ch": data.get("deleted_channels") or {},
        "vid": compact_videos,
    }
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    comp = zlib.compress(raw, level=6)
    return "VDCT2:" + base64.b64encode(comp).decode("ascii")


def decode_cloud_blob(blob_str: str) -> Optional[dict]:
    s = str(blob_str or "").strip()
    if not (s.startswith("VDCT1:") or s.startswith("VDCT2:")):
        return None
    try:
        comp = base64.b64decode(s[6:])
        raw = zlib.decompress(comp)
        obj = json.loads(raw.decode("utf-8"))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def merge_cloud_blob_for_uid(uid: str, blob_str: str) -> bool:
    """Losslessly merge Firestore `channel_tracker_blob` (`VDCT1` or `VDCT2`) into local `<uid>.json`."""
    if not uid or not blob_str:
        return False
    cloud = decode_cloud_blob(blob_str)
    if not cloud:
        return False

    with _LOCK:
        local = _load_ledger(uid)
        changed = False

        del_map: Dict[str, int] = dict(local.get("deleted_channels") or {})
        for ck, d_ts in (cloud.get("del_ch") or {}).items():
            ts_int = int(d_ts or 0)
            if ts_int > int(del_map.get(ck, 0)):
                del_map[ck] = ts_int
                changed = True
        local["deleted_channels"] = del_map

        ch_map: Dict[str, dict] = dict(local.get("channels") or {})
        for ck, c_info in (cloud.get("ch") or {}).items():
            if not isinstance(c_info, dict):
                continue
            c_ts = int(c_info.get("updated_at") or c_info.get("added_at") or 0)
            if int(del_map.get(ck, 0)) > c_ts:
                if ck in ch_map:
                    ch_map.pop(ck, None)
                    changed = True
                continue
            cur = ch_map.get(ck)
            cur_ts = int((cur or {}).get("updated_at") or (cur or {}).get("added_at") or 0)
            if cur is None or c_ts > cur_ts:
                ch_map[ck] = c_info
                changed = True
        for ck in list(ch_map.keys()):
            c_ts = int((ch_map[ck] or {}).get("updated_at") or (ch_map[ck] or {}).get("added_at") or 0)
            if int(del_map.get(ck, 0)) > c_ts:
                ch_map.pop(ck, None)
                changed = True
        local["channels"] = ch_map

        v_map: Dict[str, dict] = dict(local.get("videos") or {})
        for vk, cv in (cloud.get("vid") or {}).items():
            if not isinstance(cv, dict):
                continue
            c_st = str(cv.get("s") or "downloaded")
            c_ts = int(cv.get("u") or 0)
            c_acts_codes = cv.get("a") or []
            c_act_names = [_SHORT_ACT_DECODE[c] for c in c_acts_codes if c in _SHORT_ACT_DECODE]
            if not c_act_names and c_st in VALID_ACTIONS:
                c_act_names = [c_st]

            cur = v_map.get(vk)
            if cur is None:
                acts_new = {a: {"ts": c_ts} for a in c_act_names}
                v_map[vk] = {
                    "status": _primary_status_from_actions(acts_new),
                    "actions": acts_new,
                    "channel_key": str(cv.get("c") or ""),
                    "title": str(cv.get("t") or ""),
                    "url": "",
                    "local_path": "",
                    "dubbed_path": "",
                    "recap_path": "",
                    "clip_path": "",
                    "post_url": "",
                    "updated_at": c_ts,
                }
                changed = True
            else:
                cur_acts = _normalize_record_actions(cur)
                for a in c_act_names:
                    if a not in cur_acts:
                        cur_acts[a] = {"ts": c_ts}
                        changed = True
                new_prim = _primary_status_from_actions(cur_acts)
                if cur.get("status") != new_prim:
                    cur["status"] = new_prim
                    changed = True
                if c_ts > int(cur.get("updated_at") or 0):
                    cur["updated_at"] = c_ts
                if cv.get("c") and not cur.get("channel_key"):
                    cur["channel_key"] = str(cv["c"])
                    changed = True
                if cv.get("t") and not cur.get("title"):
                    cur["title"] = str(cv["t"])
                    changed = True
        local["videos"] = v_map

        if changed:
            _save_ledger(local, uid=uid, trigger_cloud_sync=False)
        return changed


def _schedule_cloud_sync(uid: str) -> None:
    global _SYNC_TIMER
    with _LOCK:
        if _SYNC_TIMER is not None:
            try:
                _SYNC_TIMER.cancel()
            except Exception:
                pass

        def _push():
            try:
                from . import auth
                data = _load_ledger(uid)
                blob = encode_cloud_blob(data)
                if len(blob) < 850_000:
                    auth.patch_account_firestore_field("channel_tracker_blob", blob, uid_expected=uid)
            except Exception:
                pass

        _SYNC_TIMER = threading.Timer(2.2, _push)
        _SYNC_TIMER.daemon = True
        _SYNC_TIMER.start()


# =============================================================================
# 2. CANONICAL CHANNEL URL & VIDEO KEY NORMALIZATION (7+ PLATFORMS)
# =============================================================================
def canonicalize_channel_url(raw_url: str) -> Tuple[str, str, str]:
    """Normalize any dirty channel URL into `(channel_key, clean_channel_url, platform)`."""
    from . import channel_scanner
    s = (raw_url or "").strip()
    if not s:
        return "", "", "other"
    if not s.startswith(("http://", "https://")) and "." in s:
        s = "https://" + s

    plat = channel_scanner.detect_platform(s)
    parsed = urllib.parse.urlparse(s)
    path = (parsed.path or "").strip("/")
    qs = urllib.parse.parse_qs(parsed.query or "")

    if plat == "bilibili":
        m = re.search(r"space\.bilibili\.com/(?:[a-z]{2}(?:-[a-z]{2,4})?/)?(\d+)", s, re.I)
        if m:
            mid = m.group(1)
            return f"bilibili:{mid}", f"https://space.bilibili.com/{mid}", "bilibili"
        m_tv = re.search(r"bilibili\.tv/(?:[a-z]{2}/)?space/(\d+)", s, re.I)
        if m_tv:
            mid = m_tv.group(1)
            return f"bilibili:tv_{mid}", f"https://www.bilibili.tv/en/space/{mid}", "bilibili"

    elif plat == "youtube":
        if "list" in qs and qs["list"]:
            lid = qs["list"][0].strip()
            return f"youtube:list_{lid}", f"https://www.youtube.com/playlist?list={lid}", "youtube"
        m_h = re.search(r"youtube\.com/(@[^/?#]+)", s, re.I)
        if m_h:
            handle = m_h.group(1)
            return f"youtube:{handle.lower()}", f"https://www.youtube.com/{handle}", "youtube"
        m_c = re.search(r"youtube\.com/(channel|c|user)/([^/?#]+)", s, re.I)
        if m_c:
            kind, cid = m_c.group(1).lower(), m_c.group(2)
            return f"youtube:{cid.lower()}", f"https://www.youtube.com/{kind}/{cid}", "youtube"

    elif plat == "douyin":
        m_d = re.search(r"douyin\.com/user/([A-Za-z0-9_-]+)", s, re.I)
        if m_d:
            sec = m_d.group(1)
            return f"douyin:{sec}", f"https://www.douyin.com/user/{sec}", "douyin"

    elif plat == "tiktok":
        m_t = re.search(r"tiktok\.com/(@[A-Za-z0-9_.-]+)", s, re.I)
        if m_t:
            usr = m_t.group(1)
            return f"tiktok:{usr.lower()}", f"https://www.tiktok.com/{usr}", "tiktok"

    elif plat == "facebook":
        if "id" in qs and qs["id"]:
            fid = qs["id"][0].strip()
            return f"facebook:{fid}", f"https://www.facebook.com/profile.php?id={fid}", "facebook"
        parts = [p for p in path.split("/") if p and p.lower() not in ("reels", "videos", "posts", "pg")]
        if parts:
            slug = parts[0]
            return f"facebook:{slug.lower()}", f"https://www.facebook.com/{slug}/reels/", "facebook"

    elif plat == "weibo":
        m_w = re.search(r"weibo\.(?:com|cn)/(?:u/|n/|p/)?([A-Za-z0-9_-]+)", s, re.I)
        if m_w:
            wid = m_w.group(1)
            return f"weibo:{wid}", f"https://weibo.com/u/{wid}", "weibo"

    elif plat == "hongguo":
        base_clean = f"{parsed.scheme}://{parsed.netloc}/{path}".rstrip("/")
        hid = hashlib.md5(base_clean.lower().encode("utf-8")).hexdigest()[:12]
        return f"hongguo:{hid}", base_clean, "hongguo"

    clean_generic = f"{parsed.scheme}://{parsed.netloc}/{path}".rstrip("/")
    gid = hashlib.md5(clean_generic.lower().encode("utf-8")).hexdigest()[:12]
    return f"{plat}:{gid}", clean_generic or s, plat


def canonicalize_video_key(platform: str = "", item_id_or_vid: str = "", url: str = "") -> str:
    """Extract deterministic `<platform>:<video_id>` matching across Channel Scanner, Downloader & AI Tools."""
    from . import channel_scanner
    u = (url or "").strip()
    plat = (platform or "").strip().lower()
    if not plat or plat in ("other", "site"):
        plat = channel_scanner.detect_platform(u) if u else "web"
    if ":" in plat:
        plat = plat.split(":", 1)[0]
    if plat.startswith("bili"):
        plat = "bilibili"
    elif plat.startswith("youtube"):
        plat = "youtube"
    elif plat.startswith("douyin"):
        plat = "douyin"
    elif plat.startswith("tiktok"):
        plat = "tiktok"
    elif plat.startswith("facebook"):
        plat = "facebook"

    if u:
        m_bv = re.search(r"/(BV[0-9A-Za-z]{10}|av\d+)", u)
        if m_bv:
            return f"bilibili:{m_bv.group(1)}"
        m_yt = re.search(r"(?:v=|youtu\.be/|youtube\.com/shorts/)([A-Za-z0-9_-]{11})", u)
        if m_yt:
            return f"youtube:{m_yt.group(1)}"
        if "douyin.com" in u.lower():
            m_dy = re.search(r"(?:/video/|modal_id=)(\d{10,24})", u)
            if m_dy:
                return f"douyin:{m_dy.group(1)}"
        if "tiktok.com" in u.lower():
            m_tt = re.search(r"/(?:video|photo)/(\d{10,24})", u)
            if m_tt:
                return f"tiktok:{m_tt.group(1)}"
        if "facebook.com" in u.lower() or "fb.watch" in u.lower():
            m_fb = re.search(r"(?:/reel/|/videos/|v=)(\d{8,24})", u)
            if m_fb:
                return f"facebook:{m_fb.group(1)}"

    raw_id = (item_id_or_vid or "").strip()
    if raw_id:
        if ":" in raw_id:
            p0, v0 = raw_id.split(":", 1)
            p0 = p0.lower()
            if p0.startswith("bili"):
                p0 = "bilibili"
            elif p0.startswith("youtube"):
                p0 = "youtube"
            return f"{p0}:{v0}"
        if "_" in raw_id:
            p0, v0 = raw_id.split("_", 1)
            if p0.lower() in ("youtube", "bilibili", "douyin", "tiktok", "facebook", "weibo", "hongguo", "other"):
                return f"{p0.lower()}:{v0}"
        return f"{plat}:{raw_id}"

    if u:
        return f"{plat}:{hashlib.md5(u.encode('utf-8', errors='ignore')).hexdigest()[:12]}"
    return ""


def _guess_default_channel_name(clean_url: str, channel_key: str, platform: str) -> str:
    from .channel_scanner import PLATFORM_LABELS
    plat_lbl = PLATFORM_LABELS.get(platform, ("🌐", platform.title(), "#0d9488"))[1]
    slug = channel_key.split(":", 1)[1] if ":" in channel_key else clean_url[-24:]
    return f"{plat_lbl} · {slug}"


# =============================================================================
# 3. PUBLIC API: SAVED CHANNELS & MULTI-ACTION VIDEO PASSPORT
# =============================================================================
def list_saved_channels(uid: Optional[str] = None) -> List[dict]:
    """Return all saved channels for the active account with live counts of `downloaded`, `dubbed`, `recapped`."""
    data = _load_ledger(uid)
    channels = data.get("channels") or {}
    videos = data.get("videos") or {}

    dl_counts: Dict[str, int] = {}
    dub_counts: Dict[str, int] = {}
    recap_counts: Dict[str, int] = {}
    for v in videos.values():
        if not isinstance(v, dict):
            continue
        ck = str(v.get("channel_key") or "")
        if not ck:
            continue
        acts = _normalize_record_actions(v)
        if any(a in acts for a in ("downloaded", "dubbed", "recapped", "clipped", "posted")):
            dl_counts[ck] = dl_counts.get(ck, 0) + 1
        if "dubbed" in acts:
            dub_counts[ck] = dub_counts.get(ck, 0) + 1
        if "recapped" in acts:
            recap_counts[ck] = recap_counts.get(ck, 0) + 1

    out: List[dict] = []
    for ck, info in channels.items():
        if not isinstance(info, dict):
            continue
        row = dict(info)
        row["channel_key"] = ck
        row["downloaded_count"] = dl_counts.get(ck, 0)
        row["dubbed_count"] = dub_counts.get(ck, 0)
        row["recapped_count"] = recap_counts.get(ck, 0)
        out.append(row)
    out.sort(
        key=lambda x: (
            int(x.get("last_known_new_count") or 0) > 0,
            int(x.get("updated_at") or x.get("added_at") or 0),
        ),
        reverse=True,
    )
    return out


def find_saved_channel_by_url(raw_url: str, uid: Optional[str] = None) -> Optional[dict]:
    ck, _, _ = canonicalize_channel_url(raw_url)
    if not ck:
        return None
    for ch in list_saved_channels(uid):
        if ch.get("channel_key") == ck:
            return ch
    return None


def save_tracked_channel(
    raw_url: str,
    name: str = "",
    custom_save_dir: str = "",
    uid: Optional[str] = None,
) -> dict:
    ck, clean_url, plat = canonicalize_channel_url(raw_url)
    if not ck:
        raise ValueError("Đường dẫn kênh không hợp lệ.")
    now = int(time.time())
    with _LOCK:
        data = _load_ledger(uid)
        existing = (data.get("channels") or {}).get(ck) or {}
        final_name = (name or "").strip() or existing.get("name") or _guess_default_channel_name(clean_url, ck, plat)
        entry = {
            "channel_key": ck,
            "url": clean_url,
            "raw_url": raw_url.strip(),
            "platform": plat,
            "name": final_name,
            "custom_save_dir": (custom_save_dir or existing.get("custom_save_dir") or "").strip(),
            "added_at": int(existing.get("added_at") or now),
            "updated_at": now,
            "last_checked_at": int(existing.get("last_checked_at") or 0),
            "last_known_new_count": int(existing.get("last_known_new_count") or 0),
            "total_scanned_last": int(existing.get("total_scanned_last") or 0),
        }
        data.setdefault("channels", {})[ck] = entry
        (data.get("deleted_channels") or {}).pop(ck, None)
        _save_ledger(data, uid=uid)
        return entry


def remove_tracked_channel(channel_key_or_url: str, uid: Optional[str] = None) -> bool:
    s = (channel_key_or_url or "").strip()
    if not s:
        return False
    ck = s if (":" in s and not s.startswith("http")) else canonicalize_channel_url(s)[0]
    if not ck:
        return False
    now = int(time.time())
    with _LOCK:
        data = _load_ledger(uid)
        ch_map = data.get("channels") or {}
        if ck not in ch_map:
            return False
        ch_map.pop(ck, None)
        data.setdefault("deleted_channels", {})[ck] = now
        _save_ledger(data, uid=uid)
        return True


def record_video_status(
    platform: str = "",
    item_id_or_vid: str = "",
    url: str = "",
    status: str = "downloaded",  # "downloaded" | "dubbed" | "recapped" | "clipped" | "posted" | "ignored"
    channel_url_or_key: str = "",
    title: str = "",
    local_path: str = "",
    dubbed_path: str = "",
    recap_path: str = "",
    clip_path: str = "",
    post_url: str = "",
    uid: Optional[str] = None,
) -> str:
    """Record a lifecycle action (`downloaded`, `dubbed`, `recapped`, `clipped`, `posted`, `ignored`) WITHOUT erasing prior actions."""
    vk = canonicalize_video_key(platform=platform, item_id_or_vid=item_id_or_vid, url=url)
    if not vk:
        return ""
    ck = ""
    if channel_url_or_key:
        ck = (
            channel_url_or_key
            if (":" in channel_url_or_key and not channel_url_or_key.startswith("http"))
            else canonicalize_channel_url(channel_url_or_key)[0]
        )
    now = int(time.time())
    with _LOCK:
        data = _load_ledger(uid)
        v_map = data.setdefault("videos", {})
        cur = v_map.get(vk) or {}
        was_brand_new = not bool(cur)
        acts = _normalize_record_actions(cur)

        if status == "ignored":
            acts["ignored"] = {"ts": now}
        elif status in VALID_ACTIONS:
            acts.pop("ignored", None)
            act_meta: Dict[str, Any] = {"ts": now}
            out_ref = dubbed_path or recap_path or clip_path or local_path or post_url
            if out_ref:
                act_meta["path"] = str(out_ref)
            acts[status] = act_meta
            # Performing dubbing / recap / clipping implies the source video was downloaded
            if status in ("dubbed", "recapped", "clipped") and "downloaded" not in acts:
                acts["downloaded"] = {"ts": now, "path": str(local_path or "")}

        cur_local = str(cur.get("local_path") or "").strip()
        if status == "downloaded" and local_path:
            eff_local = local_path.strip()
        else:
            eff_local = cur_local or (local_path or "").strip()
        eff_dub = (dubbed_path or str(cur.get("dubbed_path") or "")).strip()
        eff_recap = (recap_path or str(cur.get("recap_path") or "")).strip()
        eff_clip = (clip_path or str(cur.get("clip_path") or "")).strip()
        eff_post = (post_url or str(cur.get("post_url") or "")).strip()

        v_map[vk] = {
            "status": _primary_status_from_actions(acts),
            "actions": acts,
            "channel_key": ck or str(cur.get("channel_key") or ""),
            "title": (title or str(cur.get("title") or "")).strip()[:160],
            "url": (url or str(cur.get("url") or "")).strip(),
            "local_path": eff_local,
            "dubbed_path": eff_dub,
            "recap_path": eff_recap,
            "clip_path": eff_clip,
            "post_url": eff_post,
            "updated_at": now,
        }
        for fp_i in (eff_local, eff_dub, eff_recap, eff_clip):
            if fp_i:
                _index_file_path(data, fp_i, vk)

        eff_ck = v_map[vk]["channel_key"]
        if was_brand_new and eff_ck and eff_ck in (data.get("channels") or {}):
            ch_entry = data["channels"][eff_ck]
            ch_entry["last_known_new_count"] = max(0, int(ch_entry.get("last_known_new_count") or 0) - 1)
            ch_entry["updated_at"] = now
        _save_ledger(data, uid=uid)
    return vk


def resolve_video_key_from_source(source_or_path: str, uid: Optional[str] = None) -> str:
    """Resolve a local `.mp4` path OR online URL back to its tracked `<platform>:<vid_id>` key!"""
    s = (source_or_path or "").strip()
    if not s:
        return ""
    if s.startswith(("http://", "https://")):
        return canonicalize_video_key(url=s)

    data = _load_ledger(uid)
    p_idx = data.get("path_index") or {}
    norm_p = os.path.normcase(os.path.abspath(s))
    if norm_p in p_idx:
        return str(p_idx[norm_p])

    v_map = data.get("videos") or {}
    # Direct path match across stored fields
    for vk, rec in v_map.items():
        if not isinstance(rec, dict):
            continue
        for fld in ("local_path", "dubbed_path", "recap_path", "clip_path"):
            val = str(rec.get(fld) or "").strip()
            if val and os.path.normcase(os.path.abspath(val)) == norm_p:
                return vk

    # Filename suffix / embedded Bilibili BV ID or 6-char batch hash match
    stem = Path(s).stem
    m_bv = re.search(r"(BV[0-9A-Za-z]{10})", stem)
    if m_bv:
        cand_vk = f"bilibili:{m_bv.group(1)}"
        if cand_vk in v_map:
            return cand_vk
    for vk in v_map.keys():
        vid_part = vk.split(":", 1)[-1]
        if len(vid_part) >= 6 and (vid_part in stem or stem.endswith(f"_{vid_part[-6:]}")):
            return vk
    return ""


def record_action_for_source(
    source_or_url: str,
    action: str,  # "dubbed" | "recapped" | "clipped" | "posted" | "downloaded"
    output_path: str = "",
    post_url: str = "",
    title: str = "",
    uid: Optional[str] = None,
) -> str:
    """Automatically light up a lifecycle badge (`dubbed`, `recapped`, `clipped`, `posted`) whenever a user
    processes a previously downloaded channel video (or direct URL) in ANY tab of Video Dubber Studio!"""
    vk = resolve_video_key_from_source(source_or_url, uid=uid)
    if not vk:
        return ""
    plat, vid = vk.split(":", 1) if ":" in vk else ("web", vk)
    kw: Dict[str, str] = {}
    if action == "dubbed" and output_path:
        kw["dubbed_path"] = output_path
    elif action == "recapped" and output_path:
        kw["recap_path"] = output_path
    elif action == "clipped" and output_path:
        kw["clip_path"] = output_path
    elif action == "downloaded" and output_path:
        kw["local_path"] = output_path
    if post_url:
        kw["post_url"] = post_url
    if not str(source_or_url).startswith(("http://", "https://")) and os.path.isfile(str(source_or_url)):
        kw.setdefault("local_path", str(source_or_url))
    return record_video_status(
        platform=plat,
        item_id_or_vid=vid,
        url=source_or_url if str(source_or_url).startswith(("http://", "https://")) else "",
        status=action,
        title=title,
        uid=uid,
        **kw,
    )


def record_bulk_video_status(
    items: List[Any],
    status: str,  # "downloaded" | "dubbed" | "recapped" | "ignored" | "new" (reset)
    channel_url: str = "",
    uid: Optional[str] = None,
) -> int:
    if not items:
        return 0
    ck = canonicalize_channel_url(channel_url)[0] if channel_url else ""
    now = int(time.time())
    changed = 0
    with _LOCK:
        data = _load_ledger(uid)
        v_map = data.setdefault("videos", {})
        for it in items:
            vk = getattr(it, "video_key", "") or canonicalize_video_key(
                getattr(it, "platform", ""), getattr(it, "item_id", ""), getattr(it, "url", "")
            )
            if not vk:
                continue
            if status == "new":
                if vk in v_map:
                    v_map.pop(vk, None)
                    changed += 1
            else:
                cur = v_map.get(vk) or {}
                acts = _normalize_record_actions(cur)
                if status == "ignored":
                    acts = {"ignored": {"ts": now}}
                else:
                    acts.pop("ignored", None)
                    acts[status] = {"ts": now}
                v_map[vk] = {
                    "status": _primary_status_from_actions(acts),
                    "actions": acts,
                    "channel_key": ck or getattr(it, "channel_key", "") or str(cur.get("channel_key") or ""),
                    "title": (getattr(it, "title_vi", "") or getattr(it, "title_orig", "") or str(cur.get("title") or ""))[:160],
                    "url": getattr(it, "url", "") or str(cur.get("url") or ""),
                    "local_path": getattr(it, "local_path", "") or str(cur.get("local_path") or ""),
                    "dubbed_path": getattr(it, "dubbed_path", "") or str(cur.get("dubbed_path") or ""),
                    "recap_path": getattr(it, "recap_path", "") or str(cur.get("recap_path") or ""),
                    "clip_path": getattr(it, "clip_path", "") or str(cur.get("clip_path") or ""),
                    "post_url": getattr(it, "post_url", "") or str(cur.get("post_url") or ""),
                    "updated_at": now,
                }
                changed += 1
        if changed:
            _save_ledger(data, uid=uid)
    return changed


def get_video_record(platform: str = "", item_id_or_vid: str = "", url: str = "", uid: Optional[str] = None) -> Optional[dict]:
    vk = canonicalize_video_key(platform=platform, item_id_or_vid=item_id_or_vid, url=url)
    if not vk:
        return None
    data = _load_ledger(uid)
    rec = (data.get("videos") or {}).get(vk)
    if isinstance(rec, dict):
        out = dict(rec)
        out["actions"] = _normalize_record_actions(out)
        return out
    return None


def _fmt_short_date(ts: int) -> str:
    if not ts:
        return ""
    try:
        return datetime.datetime.fromtimestamp(int(ts)).strftime("%d/%m")
    except Exception:
        return ""


def format_actions_summary_vi(acts: Dict[str, dict], dl_file_exists: bool = False) -> str:
    """Human-friendly Vietnamese summary of everything already done to a video."""
    if not acts:
        return "🆕 Mới · Chưa tải về máy"
    if "ignored" in acts and len(acts) == 1:
        return "⏭ Đã đánh dấu bỏ qua"
    parts = []
    if "downloaded" in acts:
        dt = _fmt_short_date(int((acts["downloaded"] or {}).get("ts") or 0))
        d_s = f" {dt}" if dt else ""
        parts.append(f"✓ Đã tải{d_s}" + (" (còn tệp)" if dl_file_exists else " (đã dọn tệp)"))
    if "dubbed" in acts:
        parts.append("✓ Đã lồng tiếng")
    if "recapped" in acts:
        parts.append("✓ Đã tóm tắt")
    if "clipped" in acts:
        parts.append("✓ Đã cắt Clip/Re-up")
    if "posted" in acts:
        parts.append("✓ Đã đăng kênh")
    return "  ·  ".join(parts) if parts else "✓ Đã xử lý"


def get_channel_milestones(channel_url: str, uid: Optional[str] = None) -> dict:
    """Return all known download & scan milestones for `channel_url` to power smart delta scanning
    (`🎯 Từ video tải gần nhất` & `⚡ Từ lần quét gần nhất`)."""
    ck, _, plat = canonicalize_channel_url(channel_url) if channel_url else ("", "", "other")
    data = _load_ledger(uid)
    v_map = data.get("videos") or {}
    ch_info = (data.get("channels") or {}).get(ck) or {}
    snap_info = (data.get("scan_snapshots") or {}).get(ck) or {}

    dl_keys: set[str] = set()
    ch_dl_keys: set[str] = set()
    last_dl_key = ""
    last_dl_title = ""
    last_dl_at = 0

    for vk, rec in v_map.items():
        if not isinstance(rec, dict):
            continue
        acts = _normalize_record_actions(rec)
        is_done = bool("downloaded" in acts or (set(acts.keys()) - {"ignored"}))
        if not is_done:
            continue
        if not plat or plat == "other" or vk.startswith(f"{plat}:"):
            dl_keys.add(vk)
        if ck and rec.get("channel_key") == ck:
            ch_dl_keys.add(vk)
            dl_ts = int((acts.get("downloaded") or {}).get("ts") or rec.get("updated_at") or 0)
            if dl_ts >= last_dl_at:
                last_dl_at = dl_ts
                last_dl_key = vk
                last_dl_title = str(rec.get("title") or vk)

    prev_checked_at = int(ch_info.get("last_checked_at") or snap_info.get("last_checked_at") or 0)
    prev_seen_list = list(ch_info.get("last_seen_keys") or snap_info.get("last_seen_keys") or [])
    prev_latest_key = str(ch_info.get("latest_video_key") or snap_info.get("latest_video_key") or (prev_seen_list[0] if prev_seen_list else ""))

    return {
        "channel_key": ck,
        "platform": plat,
        "downloaded_keys": dl_keys,
        "channel_downloaded_keys": ch_dl_keys,
        "last_dl_key": last_dl_key,
        "last_dl_title": last_dl_title,
        "last_dl_at": last_dl_at,
        "prev_checked_at": prev_checked_at,
        "prev_seen_keys": set(prev_seen_list),
        "prev_latest_key": prev_latest_key,
    }


def annotate_scanned_items(
    items: List[Any],
    channel_url: str = "",
    detected_channel_name: str = "",
    uid: Optional[str] = None,
) -> dict:
    """Enrich every `ChannelVideoItem` with its full Multi-Action Lifecycle Passport (`done_actions`,
    `dl_file_exists`, `is_last_dl_milestone`, `is_new_since_last_scan`, `track_status`, `track_note`),
    compute exact upload delta since last scan & last download, and auto-tick ONLY brand-new videos
    while keeping all previously downloaded videos visible as milestone anchors!"""
    ck, _clean_url, _plat = canonicalize_channel_url(channel_url) if channel_url else ("", "", "other")
    counts: Dict[str, Any] = {
        "total": len(items),
        "new": 0,
        "downloaded": 0,
        "dubbed": 0,
        "recapped": 0,
        "clipped": 0,
        "posted": 0,
        "ignored": 0,
        "channel_key": ck,
        "prev_checked_at": 0,
        "uploaded_since_last_scan": 0,
        "new_above_last_dl": 0,
        "first_dl_index": -1,
        "milestone_title": "",
    }
    if not items:
        return counts

    now = int(time.time())
    with _LOCK:
        data = _load_ledger(uid)
        v_map = data.get("videos") or {}
        ch_map = data.get("channels") or {}
        snap_map = data.setdefault("scan_snapshots", {})
        old_ch = ch_map.get(ck) or snap_map.get(ck) or {}
        prev_checked_at = int(old_ch.get("last_checked_at") or 0)
        prev_seen_keys = set(old_ch.get("last_seen_keys") or [])
        prev_latest_key = str(old_ch.get("latest_video_key") or "")
        counts["prev_checked_at"] = prev_checked_at

        ledger_dirty = False
        scanned_vks: List[str] = []
        hit_prev_boundary = False
        first_dl_idx = -1

        for idx, it in enumerate(items):
            it.is_last_dl_milestone = False
            it.is_new_since_last_scan = False

            if getattr(it, "source_type", "url") == "local":
                vk_loc = resolve_video_key_from_source(getattr(it, "local_path", ""), uid=uid)
                rec_loc = v_map.get(vk_loc) if vk_loc else None
                acts_loc = _normalize_record_actions(rec_loc) if isinstance(rec_loc, dict) else {"downloaded": {"ts": now}}
                it.done_actions = list(acts_loc.keys())
                it.dl_file_exists = True
                it.track_status = _primary_status_from_actions(acts_loc)
                it.track_note = format_actions_summary_vi(acts_loc, dl_file_exists=True)
                counts["downloaded"] += 1
                if "dubbed" in acts_loc:
                    counts["dubbed"] += 1
                if "recapped" in acts_loc:
                    counts["recapped"] += 1
                continue

            vk = canonicalize_video_key(
                platform=getattr(it, "platform", ""),
                item_id_or_vid=getattr(it, "item_id", ""),
                url=getattr(it, "url", ""),
            )
            it.video_key = vk
            if vk:
                scanned_vks.append(vk)
            if ck:
                it.channel_key = ck

            rec = v_map.get(vk) if vk else None

            # Determine if this video was uploaded AFTER the previous scan
            if prev_checked_at > 0 and vk:
                if prev_seen_keys:
                    if vk in prev_seen_keys or vk == prev_latest_key:
                        hit_prev_boundary = True
                    elif not hit_prev_boundary and rec is None:
                        it.is_new_since_last_scan = True
                        counts["uploaded_since_last_scan"] += 1
                else:
                    # Fallback for legacy channels scanned before `last_seen_keys` existed:
                    # any brand-new video above the first known/downloaded record is newly uploaded!
                    if rec is not None:
                        hit_prev_boundary = True
                    elif not hit_prev_boundary:
                        it.is_new_since_last_scan = True
                        counts["uploaded_since_last_scan"] += 1

            if isinstance(rec, dict):
                acts = _normalize_record_actions(rec)
                if ck and not rec.get("channel_key"):
                    rec["channel_key"] = ck
                    ledger_dirty = True

                lp = str(rec.get("local_path") or "")
                dp = str(rec.get("dubbed_path") or "")
                rp = str(rec.get("recap_path") or "")
                cp = str(rec.get("clip_path") or "")
                pu = str(rec.get("post_url") or "")

                has_lp = bool(lp and os.path.isfile(lp))
                has_dp = bool(dp and os.path.isfile(dp))
                has_rp = bool(rp and os.path.isfile(rp))
                has_cp = bool(cp and os.path.isfile(cp))

                if has_lp:
                    it.local_path = lp
                    it.dl_state = "done"
                    it.dl_pct = 100
                if has_dp:
                    it.dubbed_path = dp
                    it.dub_state = "done"
                    it.dub_pct = 100
                if has_rp:
                    it.recap_path = rp
                if has_cp:
                    it.clip_path = cp
                if pu:
                    it.post_url = pu

                it.done_actions = list(acts.keys())
                it.dl_file_exists = has_lp
                prim = _primary_status_from_actions(acts)
                it.track_status = prim
                it.track_note = format_actions_summary_vi(acts, dl_file_exists=has_lp)
                it.checked = False

                if prim == "ignored":
                    counts["ignored"] += 1
                else:
                    if first_dl_idx < 0:
                        first_dl_idx = idx
                        it.is_last_dl_milestone = True
                        counts["first_dl_index"] = idx
                        counts["milestone_title"] = (getattr(it, "title_vi", "") or getattr(it, "title_orig", ""))[:72]
                    if "downloaded" in acts or prim in ("dubbed", "recapped", "clipped", "posted"):
                        counts["downloaded"] += 1
                    if "dubbed" in acts:
                        counts["dubbed"] += 1
                    if "recapped" in acts:
                        counts["recapped"] += 1
                    if "clipped" in acts:
                        counts["clipped"] += 1
                    if "posted" in acts:
                        counts["posted"] += 1
            else:
                it.done_actions = []
                it.dl_file_exists = False
                it.track_status = "new"
                it.track_note = (
                    "✨ Mới đăng sau lần quét trước · Chưa tải"
                    if it.is_new_since_last_scan
                    else "🆕 Mới · Chưa tải về máy"
                )
                it.checked = True
                counts["new"] += 1
                if first_dl_idx < 0:
                    counts["new_above_last_dl"] += 1

        if first_dl_idx < 0:
            counts["new_above_last_dl"] = counts["new"]

        if ck:
            seen_merge = list(dict.fromkeys(scanned_vks + list(old_ch.get("last_seen_keys") or [])))[:500]
            snap_payload = {
                "prev_checked_at": prev_checked_at,
                "last_checked_at": now,
                "latest_video_key": scanned_vks[0] if scanned_vks else prev_latest_key,
                "last_seen_keys": seen_merge,
                "last_known_new_count": counts["new"],
                "uploaded_since_prev": counts["uploaded_since_last_scan"],
                "total_scanned_last": counts["total"],
            }
            snap_map[ck] = snap_payload
            if len(snap_map) > 300:
                for old_sk in list(snap_map.keys())[:60]:
                    if old_sk not in ch_map:
                        snap_map.pop(old_sk, None)
            if ck in ch_map:
                ch_entry = ch_map[ck]
                ch_entry.update(snap_payload)
                ch_entry["updated_at"] = now
                if detected_channel_name and ("·" in str(ch_entry.get("name") or "")):
                    ch_entry["name"] = detected_channel_name.strip()[:80]
            ledger_dirty = True

        if ledger_dirty:
            _save_ledger(data, uid=uid)

    return counts
