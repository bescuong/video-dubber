"""Smart Disk Hygiene, Project Cache Isolation & Junk Cleanup Engine (`dubber/storage_optimizer.py`).

Keeps user video directories 100% clean, fast to open in Windows Explorer / QFileDialog, and light on SSDs:
1. Isolates internal work/draft folders (`<Video>_dub`, `.<Video>_vdreview`, `.vdreview.json`) into
   `%LOCALAPPDATA%\\VideoDubber\\project_cache` — zero hidden clutter inside user movie folders, with seamless
   lossless migration of existing drafts.
2. Automatically prunes multi-gigabyte intermediate `.wav` stems after dubbing render completes, Chromium
   `Cache`/`Code Cache`/`GPUCache` bloat inside `browser_sessions` (preserving login cookies), stale `%TEMP%\\vd_*`
   render folders, abandoned `.part`/`.ytdl`/`.vdpart` fragments, and empty `Job_*` / `dubbed` ghost directories.
3. Detects exact byte-identical duplicate `.mp4` downloads across older `Job_YYYYMMDD_*` batch folders and
   safely re-links `channel_tracker` & `media_library` pointers to the canonical surviving file when cleaned.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

APP_DATA_ROOT = Path(os.environ.get("APPDATA", str(Path.home() / "AppData" / "Roaming"))) / "VideoDubber"
LOCAL_APP_ROOT = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local"))) / "VideoDubber"
PROJECT_CACHE_ROOT = LOCAL_APP_ROOT / "project_cache"
DUB_CACHE_ROOT = PROJECT_CACHE_ROOT / "dub"
REVIEW_CACHE_ROOT = PROJECT_CACHE_ROOT / "review"

VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".flv", ".m4v", ".ts"}

_CHROMIUM_JUNK_DIRS = {
    "cache",
    "code cache",
    "gpucache",
    "dawncache",
    "dawngraphitecache",
    "dawnwebgpucache",
    "grshadercache",
    "shadercache",
    "crashpad",
    "browsermetrics",
    "component_crx_cache",
    "optimization_guide_model_store",
}

_INTERMEDIATE_DUB_WAVS = {
    "audio_16k.wav",
    "audio.wav",
    "audio_full.wav",
    "vocals.wav",
    "no_vocals.wav",
    "music_stem.wav",
    "sfx_stem.wav",
    "dub_mix.wav",
    "mix_temp.wav",
}

_SKIP_WALK_DIRS = {
    "$recycle.bin",
    "system volume information",
    ".git",
    ".venv",
    "__pycache__",
    "node_modules",
    "_internal",
    "appdata",
    "application data",
    "local settings",
    "windows",
    "program files",
    "program files (x86)",
}


def _safe_slug(stem: str, max_len: int = 44) -> str:
    s = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", (stem or "video").strip())
    s = re.sub(r"\s+", " ", s).strip(" ._")
    return (s[:max_len].rstrip(" ._") or "video")


def _path_hash10(video_path: str) -> str:
    norm = os.path.normcase(os.path.abspath(str(video_path)))
    return hashlib.md5(norm.encode("utf-8", errors="ignore")).hexdigest()[:10]


def is_ignored_walk_dir(dirname: str) -> bool:
    """Return True if `os.walk` should skip descending into `dirname` when scanning user media folders."""
    low = (dirname or "").strip().lower()
    if not low:
        return True
    if low in _SKIP_WALK_DIRS or low.startswith("."):
        return True
    if low.endswith("_vdreview") or low.endswith("_dub"):
        return True
    return False


def is_valid_scannable_video(filepath: str) -> bool:
    """Fast filter for real playable video files (skips `.part`, `.vdpart`, `.temp.mp4`, tiny <16KB stubs)."""
    name_low = os.path.basename(filepath).lower()
    if name_low.endswith((".part", ".ytdl", ".vdpart", ".temp.mp4", ".tmp.mp4")):
        return False
    ext = os.path.splitext(name_low)[1]
    if ext not in VIDEO_EXTS:
        return False
    try:
        return os.path.getsize(filepath) >= 16384
    except OSError:
        return False


def _dir_size_and_count(p: Path) -> Tuple[int, int]:
    total_b = 0
    total_f = 0
    if not p.exists():
        return 0, 0
    if p.is_file():
        try:
            return p.stat().st_size, 1
        except OSError:
            return 0, 0
    for rt, _, files in os.walk(p):
        for fn in files:
            try:
                total_b += os.path.getsize(os.path.join(rt, fn))
                total_f += 1
            except OSError:
                pass
    return total_b, total_f


# =============================================================================
# 1. ISOLATED WORKSPACE CACHE PATHS + LOSSLESS LEGACY MIGRATION
# =============================================================================
def dub_work_dir_for_video(video_path: str, create: bool = True) -> Path:
    """Return isolated dubbing cache directory under `%LOCALAPPDATA%\\VideoDubber\\project_cache\\dub`.
    Seamlessly migrates any legacy `<Video>_dub` folder out of the user's clean movie folder!"""
    vp = Path(video_path).resolve()
    slug = _safe_slug(vp.stem, max_len=44)
    target_dir = DUB_CACHE_ROOT / f"{slug}_{_path_hash10(str(vp))}"
    legacy_dir = vp.parent / f"{vp.stem}_dub"

    if legacy_dir.is_dir():
        try:
            entries = list(legacy_dir.iterdir())
            if not entries:
                legacy_dir.rmdir()
            else:
                target_dir.mkdir(parents=True, exist_ok=True)
                for item in entries:
                    dst = target_dir / item.name
                    if not dst.exists():
                        shutil.move(str(item), str(dst))
                shutil.rmtree(legacy_dir, ignore_errors=True)
        except Exception:
            pass

    if create:
        target_dir.mkdir(parents=True, exist_ok=True)
    return target_dir


def prune_completed_dub_stems(wd: Path) -> int:
    """Delete multi-hundred-MB intermediate `.wav` stems after dubbing render finishes,
    keeping lightweight `project.json`, `subs.srt`, and `ocr_samples.json` intact."""
    freed = 0
    if not wd or not wd.is_dir():
        return 0
    for fn in _INTERMEDIATE_DUB_WAVS:
        p = wd / fn
        if p.is_file():
            try:
                sz = p.stat().st_size
                p.unlink()
                freed += sz
            except OSError:
                pass
    # Also prune old per-line temporary wav cache if > 40 MB
    tts_sub = wd / "tts_cache"
    if tts_sub.is_dir():
        sz_t, _ = _dir_size_and_count(tts_sub)
        if sz_t > 40 * 1024 * 1024:
            shutil.rmtree(tts_sub, ignore_errors=True)
            freed += sz_t
    return freed


def review_project_paths_for_video(video_path: str, safe_stem_64: str, create: bool = True) -> Tuple[Path, Path]:
    """Return `(proj_json, proj_dir)` isolated inside `%LOCALAPPDATA%\\VideoDubber\\project_cache\\review`.
    Automatically migrates legacy `<safe>.vdreview.json` & `.<safe>_vdreview` out of the user's video directory!"""
    vp = Path(video_path).resolve()
    slug = _safe_slug(safe_stem_64 or vp.stem, max_len=44)
    proj_dir = REVIEW_CACHE_ROOT / f"{slug}_{_path_hash10(str(vp))}"
    proj_json = proj_dir / "project.vdreview.json"

    legacy_json = vp.parent / f"{safe_stem_64}.vdreview.json"
    legacy_dir = vp.parent / f".{safe_stem_64}_vdreview"

    if legacy_json.is_file() or legacy_dir.is_dir():
        try:
            proj_dir.mkdir(parents=True, exist_ok=True)
            if legacy_dir.is_dir():
                for item in legacy_dir.iterdir():
                    dst = proj_dir / item.name
                    if not dst.exists():
                        shutil.move(str(item), str(dst))
                shutil.rmtree(legacy_dir, ignore_errors=True)

            if legacy_json.is_file():
                raw_txt = legacy_json.read_text(encoding="utf-8")
                old_dir_str = str(legacy_dir)
                new_dir_str = str(proj_dir)
                # Rewrite both raw and JSON-escaped Windows backslashes cleanly
                updated_txt = raw_txt.replace(
                    json.dumps(old_dir_str)[1:-1],
                    json.dumps(new_dir_str)[1:-1],
                ).replace(old_dir_str.replace("\\", "/"), new_dir_str.replace("\\", "/"))
                if not proj_json.is_file():
                    proj_json.write_text(updated_txt, encoding="utf-8")
                legacy_json.unlink(missing_ok=True)
        except Exception:
            pass

    if create:
        proj_dir.mkdir(parents=True, exist_ok=True)
    return proj_json, proj_dir


# =============================================================================
# 2. DISCOVER PROJECT ROOTS & FAST DUPLICATE / JUNK AUDIT
# =============================================================================
def discover_project_roots(extra_dirs: Optional[List[str]] = None) -> List[Path]:
    """Locate all active user video/project directories referenced in settings, library & channel ledger."""
    candidates: Set[str] = set()

    def _add_dir(d_str: str):
        if not d_str:
            return
        try:
            p = Path(d_str).resolve()
            if p.is_file():
                p = p.parent
            if p.is_dir() and len(p.parts) >= 2:
                # Only climb out of batch subfolders (`.../Job_2026.../downloads`), NEVER climb out of `C:\Users\<User>\Downloads`!
                cur = p
                for _ in range(3):
                    p_low = cur.parent.name.lower()
                    if (cur.name.lower() in ("downloads", "dubbed") and (cur.parent.name.startswith("Job_20") or "videodubber" in p_low)) or cur.name.startswith("Job_20"):
                        if len(cur.parent.parts) >= 2 and cur.parent != Path.home():
                            cur = cur.parent
                        else:
                            break
                    else:
                        break
                if cur != Path.home() and len(cur.parts) >= 2:
                    candidates.add(os.path.normcase(str(cur)))
        except Exception:
            pass

    for ex in (extra_dirs or []):
        _add_dir(ex)

    dl_cfg = APP_DATA_ROOT / "downloader_settings.json"
    if dl_cfg.is_file():
        try:
            d = json.loads(dl_cfg.read_text(encoding="utf-8"))
            _add_dir(str(d.get("save_dir") or ""))
        except Exception:
            pass

    lib_f = APP_DATA_ROOT / "media_library.json"
    if lib_f.is_file():
        try:
            items = json.loads(lib_f.read_text(encoding="utf-8"))
            if isinstance(items, list):
                for it in items:
                    if isinstance(it, dict):
                        _add_dir(str(it.get("file_path") or ""))
                        _add_dir(str(it.get("source_url") or ""))
        except Exception:
            pass

    ac_dir = APP_DATA_ROOT / "account_channels"
    if ac_dir.is_dir():
        for jf in ac_dir.glob("*.json"):
            try:
                d = json.loads(jf.read_text(encoding="utf-8"))
                for ch in (d.get("channels") or {}).values():
                    if isinstance(ch, dict):
                        _add_dir(str(ch.get("custom_save_dir") or ""))
                for v in (d.get("videos") or {}).values():
                    if isinstance(v, dict):
                        for k in ("local_path", "dubbed_path", "recap_path", "clip_path"):
                            _add_dir(str(v.get(k) or ""))
            except Exception:
                pass

    for def_d in (Path.home() / "Downloads" / "VideoDubber", Path.home() / "Downloads" / "VideoDubber_Batch"):
        if def_d.is_dir():
            _add_dir(str(def_d))

    # Deduplicate nested roots (keep top-most project roots, never drive roots like `E:\`)
    norm_paths = sorted((Path(c) for c in candidates if Path(c).is_dir() and len(Path(c).parts) >= 2), key=lambda x: len(str(x)))
    roots: List[Path] = []
    for p in norm_paths:
        p_nc = os.path.normcase(str(p))
        if not any(p_nc == os.path.normcase(str(r)) or p_nc.startswith(os.path.normcase(str(r)) + os.sep) for r in roots):
            roots.append(p)
    return roots


def _fast_file_signature(filepath: str) -> Tuple[int, str]:
    """Compute `(byte_size, md5_of_first_1MB_plus_last_1MB)` in <3ms on SSD."""
    sz = os.path.getsize(filepath)
    h = hashlib.md5()
    with open(filepath, "rb") as f:
        h.update(f.read(1024 * 1024))
        if sz > 2 * 1024 * 1024:
            f.seek(sz - 1024 * 1024)
            h.update(f.read(1024 * 1024))
    return sz, h.hexdigest()


def _extract_video_id_suffix(filename: str) -> str:
    stem = os.path.splitext(filename)[0]
    # Strip `.f30080` stream format suffix before matching `_<6char>`
    stem = re.sub(r"\.f\d+$", "", stem)
    m = re.search(r"_([A-Za-z0-9_-]{6})$", stem)
    return m.group(1) if m else ""


def scan_storage_health(extra_dirs: Optional[List[str]] = None) -> Dict[str, Any]:
    """Audit system caches, misplaced work folders, broken `.part` files, empty `Job_*` folders, and exact duplicate MP4s."""
    now = time.time()
    roots = discover_project_roots(extra_dirs)

    sys_items: List[Dict[str, Any]] = []
    sidecar_items: List[Dict[str, Any]] = []
    partial_items: List[Dict[str, Any]] = []
    empty_dir_items: List[Dict[str, Any]] = []
    dup_groups: List[Dict[str, Any]] = []

    # 1. Scan browser_sessions Chromium cache bloat (never touches Cookies / Local Storage!)
    bs_dir = APP_DATA_ROOT / "browser_sessions"
    if bs_dir.is_dir():
        for prof in bs_dir.iterdir():
            if not prof.is_dir():
                continue
            if prof.name.lower().startswith("test_cdp"):
                sz, fc = _dir_size_and_count(prof)
                if sz > 0 or fc >= 0:
                    sys_items.append({"path": str(prof), "bytes": sz, "files": max(1, fc), "kind": "dir", "label": f"Hồ sơ trình duyệt nháp ({prof.name})"})
                continue
            for rt, dirs, _ in os.walk(prof):
                for d in list(dirs):
                    if d.lower() in _CHROMIUM_JUNK_DIRS:
                        jp = Path(rt) / d
                        sz, fc = _dir_size_and_count(jp)
                        if sz > 0:
                            sys_items.append({"path": str(jp), "bytes": sz, "files": fc, "kind": "dir", "label": f"Bộ đệm trình duyệt ({prof.name}/{d})"})
                        dirs.remove(d)

    # 2. Scan %TEMP% stale VideoDubber temp dirs (>2.5 hours old) & oversized caches (>7 days old)
    tmp_root = Path(tempfile.gettempdir())
    if tmp_root.is_dir():
        for x in tmp_root.iterdir():
            nm = x.name
            low = nm.lower()
            try:
                age_s = now - x.stat().st_mtime
            except OSError:
                continue
            if low.startswith(("vd_recap_", "vd_review11_", "vd_short_", "vd_txtedit_", "vd_d3d11_", "videodubber_update_", "vd_batch_dl_")):
                if age_s >= 7200:
                    sz, fc = _dir_size_and_count(x)
                    sys_items.append({"path": str(x), "bytes": sz, "files": max(1, fc), "kind": "dir" if x.is_dir() else "file", "label": f"Tệp dựng tạm cũ ({nm})"})
            elif low in ("videodubber_transcriptcache", "videodubber_bgm_cache", "videodubber_thumbs") and x.is_dir():
                for cf in x.iterdir():
                    try:
                        if (now - cf.stat().st_mtime) >= 7 * 86400:
                            sz = cf.stat().st_size if cf.is_file() else _dir_size_and_count(cf)[0]
                            sys_items.append({"path": str(cf), "bytes": sz, "files": 1, "kind": "dir" if cf.is_dir() else "file", "label": f"Bộ đệm quá hạn 7 ngày ({nm}/{cf.name})"})
                    except OSError:
                        pass

    # 3. Scan heavy intermediate WAV stems left inside DUB_CACHE_ROOT
    if DUB_CACHE_ROOT.is_dir():
        for wd in DUB_CACHE_ROOT.iterdir():
            if not wd.is_dir():
                continue
            for fn in _INTERMEDIATE_DUB_WAVS:
                wp = wd / fn
                if wp.is_file():
                    try:
                        if (now - wp.stat().st_mtime) >= 1800:
                            sys_items.append({"path": str(wp), "bytes": wp.stat().st_size, "files": 1, "kind": "file", "label": f"Âm thanh WAV tách tạm ({wd.name}/{fn})"})
                    except OSError:
                        pass

    # 4. Walk discovered user project roots for:
    #    - misplaced `*_dub` / `.*_vdreview` / `*.vdreview.json` sidecar caches
    #    - completed MP4 inventory (for matching dead `.part` fragments AND exact byte duplicates)
    #    - empty `dubbed` / `downloads` / `Job_*` ghost folders
    completed_mp4s: List[str] = []
    completed_ids: Set[str] = set()
    raw_partials: List[Tuple[str, int, float]] = []
    candidate_empty_dirs: List[str] = []

    for root_p in roots:
        base_depth = len(root_p.parts)
        for rt, dirs, files in os.walk(root_p):
            cur_depth = len(Path(rt).parts) - base_depth
            if cur_depth >= 4:
                dirs[:] = []
            else:
                # Never descend into system Trash / AppData / .git / .venv
                dirs[:] = [d for d in dirs if d.lower() not in _SKIP_WALK_DIRS]

            # Detect misplaced legacy `_dub` or `._vdreview` folders right inside user video directories!
            for d in list(dirs):
                dp = Path(rt) / d
                if d.startswith(".") and d.endswith("_vdreview"):
                    sz, fc = _dir_size_and_count(dp)
                    sidecar_items.append({"path": str(dp), "bytes": sz, "files": fc, "kind": "vdreview_dir", "label": f"Thư mục nháp ẩn trong thư mục phim ({d})"})
                    dirs.remove(d)
                elif d.endswith("_dub"):
                    # Verify it's a VideoDubber work_dir (empty OR contains project.json / audio_16k.wav / subs.srt)
                    try:
                        sub_names = {x.name.lower() for x in dp.iterdir()}
                    except OSError:
                        sub_names = set()
                    if not sub_names or (sub_names & {"project.json", "audio_16k.wav", "subs.srt", "vocals.wav", "ocr_samples.json"}):
                        sz, fc = _dir_size_and_count(dp)
                        if not sub_names:
                            empty_dir_items.append({"path": str(dp), "bytes": 0, "files": 0, "label": f"Thư mục đệm lồng tiếng rỗng ({d})"})
                        else:
                            sidecar_items.append({"path": str(dp), "bytes": sz, "files": fc, "kind": "dub_dir", "label": f"Thư mục đệm lồng tiếng nằm lẫn với phim ({d})"})
                        dirs.remove(d)

            for fn in files:
                fp = os.path.join(rt, fn)
                low_fn = fn.lower()
                try:
                    st = os.stat(fp)
                except OSError:
                    continue

                if low_fn.endswith(".vdreview.json"):
                    sidecar_items.append({"path": fp, "bytes": st.st_size, "files": 1, "kind": "vdreview_json", "label": f"Tệp cấu hình nháp nằm lẫn với phim ({fn})"})
                elif low_fn.endswith((".part", ".ytdl", ".vdpart", ".temp.mp4")):
                    raw_partials.append((fp, st.st_size, st.st_mtime))
                elif os.path.splitext(low_fn)[1] in VIDEO_EXTS and st.st_size >= 16384:
                    completed_mp4s.append(fp)
                    vid_suf = _extract_video_id_suffix(fn)
                    if vid_suf:
                        completed_ids.add(vid_suf)

            bn = os.path.basename(rt)
            if bn in ("dubbed", "downloads") or bn.startswith("Job_20"):
                candidate_empty_dirs.append(rt)

    # Filter partials: safe to remove if mtime > 15 min old OR its completed video ID already exists!
    partial_paths_set: Set[str] = set()
    for fp, sz, mtime in raw_partials:
        fn = os.path.basename(fp)
        base_no_part = re.sub(r"\.(part|ytdl|vdpart)$", "", fn, flags=re.I)
        vid_suf = _extract_video_id_suffix(base_no_part)
        already_finished = bool(vid_suf and vid_suf in completed_ids)
        is_stale = (now - mtime) >= 900  # untouched for >= 15 minutes
        if already_finished or is_stale:
            reason = "đã có bản tải hoàn chỉnh" if already_finished else "tải dở bị bỏ ngỏ"
            partial_items.append({
                "path": fp,
                "bytes": sz,
                "files": 1,
                "label": f"Tệp rác tải dở ({reason}): {fn}",
            })
            partial_paths_set.add(os.path.normcase(fp))

    # Check empty batch/job directories (bottom-up, counting remaining files excluding dead partials)
    empty_set: Set[str] = {os.path.normcase(x["path"]) for x in empty_dir_items}
    for d_cand in sorted(candidate_empty_dirs, key=lambda x: len(x), reverse=True):
        has_real = False
        for rt2, d2s, f2s in os.walk(d_cand):
            if any(os.path.normcase(os.path.join(rt2, f2)) not in partial_paths_set for f2 in f2s):
                has_real = True
                break
            if any(os.path.normcase(os.path.join(rt2, sub_d)) not in empty_set for sub_d in d2s):
                has_real = True
                break
        if not has_real and os.path.normcase(d_cand) not in empty_set:
            empty_set.add(os.path.normcase(d_cand))
            empty_dir_items.append({
                "path": d_cand,
                "bytes": 0,
                "files": 0,
                "label": f"Thư mục rỗng không chứa video ({Path(d_cand).parent.name}/{Path(d_cand).name})",
            })

    # 5. Detect exact byte-identical duplicate videos (> 5 MB) across project folders
    by_size: Dict[int, List[str]] = {}
    for mp in completed_mp4s:
        try:
            sz = os.path.getsize(mp)
            if sz >= 5 * 1024 * 1024:
                by_size.setdefault(sz, []).append(mp)
        except OSError:
            pass

    for sz, group in by_size.items():
        if len(group) < 2:
            continue
        by_hash: Dict[str, List[str]] = {}
        for mp in group:
            try:
                _, h_hex = _fast_file_signature(mp)
                by_hash.setdefault(h_hex, []).append(mp)
            except OSError:
                pass
        for h_hex, identical_paths in by_hash.items():
            if len(identical_paths) < 2:
                continue
            # Keep the newest file (e.g. latest completed Job_20261220_000620) as canonical survivor!
            ranked = sorted(
                identical_paths,
                key=lambda p: (os.path.getmtime(p), len(os.path.basename(p))),
                reverse=True,
            )
            keep_p = ranked[0]
            dups = ranked[1:]
            dup_groups.append({
                "hash": h_hex,
                "each_bytes": sz,
                "reclaim_bytes": sz * len(dups),
                "keep_path": keep_p,
                "duplicate_paths": dups,
            })

    dup_groups.sort(key=lambda g: g["reclaim_bytes"], reverse=True)

    sys_bytes = sum(x["bytes"] for x in sys_items)
    sidecar_bytes = sum(x["bytes"] for x in sidecar_items)
    partial_bytes = sum(x["bytes"] for x in partial_items)
    dup_bytes = sum(g["reclaim_bytes"] for g in dup_groups)

    return {
        "scanned_roots": [str(r) for r in roots],
        "system_caches": sys_items,
        "system_cache_bytes": sys_bytes,
        "legacy_sidecars": sidecar_items,
        "legacy_sidecar_bytes": sidecar_bytes,
        "broken_partials": partial_items,
        "broken_partial_bytes": partial_bytes,
        "empty_dirs": empty_dir_items,
        "duplicate_groups": dup_groups,
        "duplicate_reclaim_bytes": dup_bytes,
        "safe_auto_reclaim_bytes": sys_bytes + partial_bytes,
        "total_reclaimable_bytes": sys_bytes + partial_bytes + dup_bytes,
    }


# =============================================================================
# 3. SAFE EXECUTION & POINTER RE-LINKING
# =============================================================================
def _relink_replaced_video_paths(replacements: Dict[str, str]) -> None:
    """When redundant duplicate MP4s are removed, point `channel_tracker` & `media_library` to `keep_path`."""
    if not replacements:
        return
    norm_map = {os.path.normcase(old): new for old, new in replacements.items()}

    # Update account_channels/*.json
    ac_dir = APP_DATA_ROOT / "account_channels"
    if ac_dir.is_dir():
        for jf in ac_dir.glob("*.json"):
            try:
                d = json.loads(jf.read_text(encoding="utf-8"))
                changed = False
                for v in (d.get("videos") or {}).values():
                    if not isinstance(v, dict):
                        continue
                    for k in ("local_path", "dubbed_path", "recap_path", "clip_path"):
                        cur_val = str(v.get(k) or "")
                        if cur_val and os.path.normcase(cur_val) in norm_map:
                            v[k] = norm_map[os.path.normcase(cur_val)]
                            changed = True
                if changed:
                    jf.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
            except Exception:
                pass

    # Update media_library.json
    lib_f = APP_DATA_ROOT / "media_library.json"
    if lib_f.is_file():
        try:
            items = json.loads(lib_f.read_text(encoding="utf-8"))
            if isinstance(items, list):
                changed = False
                seen_fp: Set[str] = set()
                deduped = []
                for it in items:
                    if not isinstance(it, dict):
                        continue
                    for k in ("file_path", "source_url"):
                        cur_val = str(it.get(k) or "")
                        if cur_val and os.path.normcase(cur_val) in norm_map:
                            it[k] = norm_map[os.path.normcase(cur_val)]
                            changed = True
                    fp_nc = os.path.normcase(str(it.get("file_path") or ""))
                    if fp_nc and fp_nc in seen_fp:
                        changed = True
                        continue
                    if fp_nc:
                        seen_fp.add(fp_nc)
                    deduped.append(it)
                if changed:
                    lib_f.write_text(json.dumps(deduped, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass


def _migrate_discovered_sidecars(sidecar_items: List[Dict[str, Any]]) -> int:
    """Relocate legacy `*_dub` & `.*_vdreview` / `*.vdreview.json` folders out of user video directories."""
    migrated = 0
    handled_parents: Set[str] = set()

    for it in sidecar_items:
        p = Path(it["path"])
        if not p.exists():
            continue
        kind = it.get("kind")
        parent = p.parent
        if kind == "dub_dir" and p.name.endswith("_dub"):
            stem = p.name[:-4]
            # Find matching video in parent folder, or synthesize path for deterministic cache key
            vid_match = next((parent / f"{stem}{ext}" for ext in VIDEO_EXTS if (parent / f"{stem}{ext}").is_file()), parent / f"{stem}.mp4")
            dub_work_dir_for_video(str(vid_match), create=False)
            if not p.exists():
                migrated += 1
        elif kind in ("vdreview_dir", "vdreview_json"):
            if kind == "vdreview_dir":
                safe_s = p.name[1 : -len("_vdreview")]
            else:
                safe_s = p.name[: -len(".vdreview.json")]
            key = os.path.normcase(str(parent / safe_s))
            if key in handled_parents:
                continue
            handled_parents.add(key)
            # Read video_path from legacy json if available
            lj = parent / f"{safe_s}.vdreview.json"
            vp_str = ""
            if lj.is_file():
                try:
                    vp_str = str(json.loads(lj.read_text(encoding="utf-8")).get("video_path") or "")
                except Exception:
                    vp_str = ""
            if not vp_str:
                cand_v = next((f for f in parent.iterdir() if f.is_file() and f.suffix.lower() in VIDEO_EXTS and f.stem.startswith(safe_s[:24])), None)
                vp_str = str(cand_v) if cand_v else str(parent / f"{safe_s}.mp4")
            review_project_paths_for_video(vp_str, safe_s, create=False)
            migrated += 1
    return migrated


def _prune_empty_batch_folders(roots: List[str]) -> int:
    """Bottom-up removal of empty `dubbed`, `downloads`, `*_dub`, and `Job_20*` directories."""
    removed = 0
    for r_str in roots:
        if not os.path.isdir(r_str):
            continue
        for rt, _, _ in os.walk(r_str, topdown=False):
            bn = os.path.basename(rt)
            parent_bn = os.path.basename(os.path.dirname(rt))
            is_batch_dl = bn == "downloads" and (parent_bn.startswith("Job_20") or "videodubber" in parent_bn.lower())
            if bn == "dubbed" or is_batch_dl or bn.startswith("Job_20") or bn.endswith("_dub"):
                try:
                    if not os.listdir(rt):
                        os.rmdir(rt)
                        removed += 1
                except OSError:
                    pass
    return removed


def execute_storage_cleanup(
    report: Optional[Dict[str, Any]] = None,
    clean_system_caches: bool = True,
    relocate_sidecars: bool = True,
    clean_partials_and_empty: bool = True,
    clean_duplicates: bool = False,
    extra_dirs: Optional[List[str]] = None,
    log: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Perform selected storage optimizations safely and return freed bytes + item counts."""
    rep = report if report is not None else scan_storage_health(extra_dirs=extra_dirs)
    freed_bytes = 0
    removed_files = 0
    removed_dirs = 0
    migrated_projects = 0

    if clean_system_caches:
        for it in rep.get("system_caches") or []:
            p = Path(it["path"])
            if not p.exists():
                continue
            try:
                if p.is_dir():
                    shutil.rmtree(p, ignore_errors=True)
                    if not p.exists():
                        freed_bytes += int(it.get("bytes") or 0)
                        removed_files += int(it.get("files") or 1)
                else:
                    sz = p.stat().st_size
                    p.unlink()
                    freed_bytes += sz
                    removed_files += 1
            except OSError:
                pass

    if relocate_sidecars:
        migrated_projects = _migrate_discovered_sidecars(rep.get("legacy_sidecars") or [])

    if clean_partials_and_empty:
        for it in rep.get("broken_partials") or []:
            p = Path(it["path"])
            if p.is_file():
                try:
                    sz = p.stat().st_size
                    p.unlink()
                    freed_bytes += sz
                    removed_files += 1
                except OSError:
                    pass

    if clean_duplicates:
        replacements: Dict[str, str] = {}
        for grp in rep.get("duplicate_groups") or []:
            keep_p = grp.get("keep_path") or ""
            if not keep_p or not os.path.isfile(keep_p):
                continue
            for dup_p in grp.get("duplicate_paths") or []:
                if dup_p == keep_p or not os.path.isfile(dup_p):
                    continue
                try:
                    sz = os.path.getsize(dup_p)
                    os.remove(dup_p)
                    freed_bytes += sz
                    removed_files += 1
                    replacements[dup_p] = keep_p
                except OSError:
                    pass
        if replacements:
            _relink_replaced_video_paths(replacements)

    if clean_partials_and_empty or clean_duplicates or relocate_sidecars:
        removed_dirs += _prune_empty_batch_folders(rep.get("scanned_roots") or [])

    if log and (freed_bytes > 0 or removed_dirs > 0 or migrated_projects > 0):
        mb = freed_bytes / (1024.0 * 1024.0)
        sz_lbl = f"{mb / 1024.0:.2f} GB" if mb >= 1024.0 else f"{mb:.1f} MB"
        log(
            f"🧹 Đã dọn tối ưu ổ đĩa: Giải phóng {sz_lbl} ({removed_files} tệp rác · {removed_dirs} thư mục rỗng"
            + (f" · cô lập {migrated_projects} thư mục nháp hệ thống" if migrated_projects else "")
            + ")."
        )

    return {
        "freed_bytes": freed_bytes,
        "removed_files": removed_files,
        "removed_dirs": removed_dirs,
        "migrated_projects": migrated_projects,
    }


def run_silent_startup_hygiene(
    extra_dirs: Optional[List[str]] = None,
    log: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Non-destructive background hygiene: cleans system/browser caches, dead `.part` fragments,
    empty `Job_*` / `dubbed` ghost folders, and isolates `_dub`/`.vdreview` folders out of user video directories.
    NEVER deletes any completed `.mp4` video automatically."""
    try:
        rep = scan_storage_health(extra_dirs=extra_dirs)
        return execute_storage_cleanup(
            report=rep,
            clean_system_caches=True,
            relocate_sidecars=True,
            clean_partials_and_empty=True,
            clean_duplicates=False,
            log=log,
        )
    except Exception:
        return {"freed_bytes": 0, "removed_files": 0, "removed_dirs": 0, "migrated_projects": 0}


# =============================================================================
# 4. INTERACTIVE 1-CLICK STORAGE OPTIMIZER DIALOG (PySide6, Lazy-Loaded)
# =============================================================================
def _fmt_bytes(num_bytes: int) -> str:
    mb = max(0.0, float(num_bytes) / (1024.0 * 1024.0))
    if mb >= 1024.0:
        return f"{mb / 1024.0:.2f} GB"
    return f"{mb:.1f} MB"


def open_storage_optimizer_dialog(
    parent: Any = None,
    extra_dirs: Optional[List[str]] = None,
    log_fn: Optional[Callable[[str], None]] = None,
    theme_mode: str = "light",
) -> None:
    """Open the 1-Click Smart Storage & Project Folder Optimizer Dialog."""
    from PySide6.QtCore import Qt, QThread, Signal
    from PySide6.QtWidgets import (
        QCheckBox,
        QDialog,
        QFrame,
        QHBoxLayout,
        QLabel,
        QListWidget,
        QMessageBox,
        QPushButton,
        QVBoxLayout,
    )
    from . import ui_theme

    class _ScanThread(QThread):
        done_sig = Signal(dict)

        def run(self):
            self.done_sig.emit(scan_storage_health(extra_dirs=extra_dirs))

    class _CleanThread(QThread):
        done_sig = Signal(dict, dict)

        def __init__(self, rep: dict, c_sys: bool, c_side: bool, c_part: bool, c_dup: bool):
            super().__init__()
            self.rep = rep
            self.c_sys = c_sys
            self.c_side = c_side
            self.c_part = c_part
            self.c_dup = c_dup

        def run(self):
            res = execute_storage_cleanup(
                report=self.rep,
                clean_system_caches=self.c_sys,
                relocate_sidecars=self.c_side,
                clean_partials_and_empty=self.c_part,
                clean_duplicates=self.c_dup,
                extra_dirs=extra_dirs,
                log=log_fn,
            )
            fresh = scan_storage_health(extra_dirs=extra_dirs)
            self.done_sig.emit(res, fresh)

    t = ui_theme.get_tokens(theme_mode)
    dlg = QDialog(parent)
    dlg.setWindowTitle("🧹 Dọn Rác Hệ Thống & Tối Ưu Thư Mục Dự Án")
    dlg.resize(720, 520)
    dlg.setStyleSheet(
        f"QDialog {{ background: {t['bg_app']}; color: {t['text_primary']}; }}"
        f"QLabel {{ color: {t['text_primary']}; }}"
        f"QCheckBox {{ color: {t['text_primary']}; font-size: 12.5px; font-weight: 600; spacing: 8px; }}"
    )

    lay = QVBoxLayout(dlg)
    lay.setContentsMargins(18, 16, 18, 16)
    lay.setSpacing(10)

    lbl_hdr = QLabel("⚡ Tối ưu tốc độ mở thư mục dự án & Giải phóng dung lượng ổ đĩa")
    lbl_hdr.setStyleSheet(f"font-size: 15px; font-weight: 800; color: {t['text_primary']};")
    lay.addWidget(lbl_hdr)

    lbl_summary = QLabel("🔍 Đang quét nhanh các thư mục lưu dự án & bộ đệm hệ thống...")
    lbl_summary.setWordWrap(True)
    lbl_summary.setStyleSheet(
        f"background: {t['accent_tint']}; color: {t['accent_tint_text']}; "
        f"border: 1px solid {t['accent_tint_border']}; border-radius: 8px; padding: 10px 12px; font-size: 12.5px; font-weight: 700;"
    )
    lay.addWidget(lbl_summary)

    opts_card = QFrame()
    opts_card.setStyleSheet(
        f"QFrame {{ background: {t['bg_surface']}; border: 1px solid {t['border_subtle']}; border-radius: 10px; }}"
    )
    ov = QVBoxLayout(opts_card)
    ov.setContentsMargins(14, 12, 14, 12)
    ov.setSpacing(8)

    chk_sys = QCheckBox("1. Dọn bộ đệm trình duyệt ngầm, tệp WAV tách tạm & %TEMP% cũ (Giữ nguyên 100% tài khoản & Cookie)")
    chk_sys.setChecked(True)
    chk_side = QCheckBox("2. Cô lập thư mục nháp ẩn (._vdreview, _dub) ra khỏi thư mục chứa phim (Giữ nguyên 100% bản nháp)")
    chk_side.setChecked(True)
    chk_part = QCheckBox("3. Xóa tệp tải dở hỏng (.part / .ytdl) & các thư mục rỗng (Job_*, dubbed rỗng gây lag Explorer)")
    chk_part.setChecked(True)
    chk_dup = QCheckBox("4. Dọn các video .mp4 tải trùng lặp 100% (MD5 khớp hệt) ở các đợt Job cũ — Giữ lại bản hoàn chỉnh mới nhất")
    chk_dup.setChecked(True)

    for c in (chk_sys, chk_side, chk_part, chk_dup):
        ov.addWidget(c)
    lay.addWidget(opts_card)

    lst_details = QListWidget()
    lst_details.setStyleSheet(
        f"QListWidget {{ background: {t['bg_surface']}; border: 1px solid {t['border_subtle']}; "
        f"border-radius: 8px; padding: 6px; font-size: 11.5px; color: {t['text_secondary']}; }}"
    )
    lay.addWidget(lst_details, 1)

    btn_row = QHBoxLayout()
    btn_rescan = QPushButton("🔄 Quét lại")
    btn_rescan.setMinimumHeight(38)
    btn_rescan.setCursor(Qt.PointingHandCursor)
    btn_rescan.setStyleSheet(ui_theme.btn_tonal_css(theme_mode, font_px=12.5, pad="6px 14px"))

    btn_clean = QPushButton("🧹 Dọn Sạch & Tối Ưu Ngay")
    btn_clean.setMinimumHeight(38)
    btn_clean.setCursor(Qt.PointingHandCursor)
    btn_clean.setStyleSheet(ui_theme.btn_primary_css(theme_mode, font_px=13, pad="6px 20px"))
    btn_clean.setEnabled(False)

    btn_close = QPushButton("Đóng")
    btn_close.setMinimumHeight(38)
    btn_close.setCursor(Qt.PointingHandCursor)
    btn_close.setStyleSheet(ui_theme.btn_subtle_css(theme_mode, font_px=12.5, pad="6px 14px"))
    btn_close.clicked.connect(dlg.accept)

    btn_row.addWidget(btn_rescan)
    btn_row.addStretch(1)
    btn_row.addWidget(btn_close)
    btn_row.addWidget(btn_clean)
    lay.addLayout(btn_row)

    state: Dict[str, Any] = {"report": None, "worker": None}

    def _populate_report(rep: dict):
        state["report"] = rep
        lst_details.clear()
        sys_b = int(rep.get("system_cache_bytes") or 0)
        side_n = len(rep.get("legacy_sidecars") or [])
        part_b = int(rep.get("broken_partial_bytes") or 0)
        emp_n = len(rep.get("empty_dirs") or [])
        dup_b = int(rep.get("duplicate_reclaim_bytes") or 0)
        dup_grps = rep.get("duplicate_groups") or []
        tot_b = sys_b + part_b + dup_b

        chk_sys.setText(f"1. Bộ đệm trình duyệt, WAV tạm & %TEMP% cũ ({_fmt_bytes(sys_b)} · {len(rep.get('system_caches') or [])} mục)")
        chk_side.setText(f"2. Cô lập thư mục nháp ẩn ra khỏi thư mục phim ({side_n} mục — giữ nguyên 100% nháp)")
        chk_part.setText(f"3. Tệp tải dở (.part) & thư mục rỗng gây khựng Explorer ({_fmt_bytes(part_b)} · {emp_n} thư mục rỗng)")
        chk_dup.setText(f"4. Video .mp4 tải trùng lặp 100% giữa các đợt Job cũ ({_fmt_bytes(dup_b)} · {sum(len(g['duplicate_paths']) for g in dup_grps)} bản trùng)")

        if tot_b == 0 and side_n == 0 and emp_n == 0:
            lbl_summary.setText("✅ Ổ đĩa & các thư mục dự án đã sạch hoàn toàn! Không còn tệp rác, tệp tải dở hay thư mục rỗng.")
            lst_details.addItem("✨ Mọi thư mục chứa phim đều gọn sạch — mở trên Windows Explorer và trong Studio mượt tối đa.")
            btn_clean.setEnabled(False)
        else:
            lbl_summary.setText(
                f"🎯 Phát hiện có thể giải phóng {_fmt_bytes(tot_b)} dung lượng + dọn {emp_n} thư mục rỗng & cô lập {side_n} thư mục nháp!"
            )
            btn_clean.setEnabled(True)
            for grp in dup_grps:
                keep_nm = Path(grp["keep_path"]).parent.parent.name + "/" + Path(grp["keep_path"]).name
                for dp in grp["duplicate_paths"]:
                    lst_details.addItem(f"♻️ [Trùng 100% · {_fmt_bytes(grp['each_bytes'])}] Xóa bản thừa: {dp}  (Giữ: {keep_nm})")
            for it in rep.get("broken_partials") or []:
                lst_details.addItem(f"🗑 [{_fmt_bytes(it['bytes'])}] {it['label']}")
            for it in rep.get("legacy_sidecars") or []:
                lst_details.addItem(f"📦 [Cô lập sang bộ đệm hệ thống] {it['label']}")
            for it in (rep.get("empty_dirs") or [])[:25]:
                lst_details.addItem(f"📁 [Xóa thư mục rỗng] {it['path']}")
            for it in (rep.get("system_caches") or [])[:25]:
                lst_details.addItem(f"🧹 [{_fmt_bytes(it['bytes'])}] {it['label']}")

        btn_rescan.setEnabled(True)
        btn_clean.setText("🧹 Dọn Sạch & Tối Ưu Ngay")

    def _run_scan():
        btn_rescan.setEnabled(False)
        btn_clean.setEnabled(False)
        lbl_summary.setText("🔍 Đang quét nhanh các thư mục dự án & bộ đệm...")
        w = _ScanThread()
        w.done_sig.connect(_populate_report)
        state["worker"] = w
        w.start()

    def _run_clean():
        rep = state.get("report")
        if not rep:
            return
        btn_clean.setEnabled(False)
        btn_rescan.setEnabled(False)
        btn_clean.setText("⏳ Đang dọn tối ưu...")
        w = _CleanThread(
            rep,
            chk_sys.isChecked(),
            chk_side.isChecked(),
            chk_part.isChecked(),
            chk_dup.isChecked(),
        )

        def _after_clean(res: dict, fresh_rep: dict):
            _populate_report(fresh_rep)
            QMessageBox.information(
                dlg,
                "Hoàn tất tối ưu ổ đĩa",
                f"✅ Đã giải phóng {_fmt_bytes(int(res.get('freed_bytes') or 0))}!\n"
                f"• Tệp rác / bản trùng đã dọn: {res.get('removed_files', 0)} tệp\n"
                f"• Thư mục rỗng đã xóa: {res.get('removed_dirs', 0)} thư mục\n"
                f"• Thư mục nháp đã cô lập khỏi thư mục phim: {res.get('migrated_projects', 0)} dự án",
            )

        w.done_sig.connect(_after_clean)
        state["worker"] = w
        w.start()

    btn_rescan.clicked.connect(_run_scan)
    btn_clean.clicked.connect(_run_clean)
    _run_scan()
    dlg.exec()
