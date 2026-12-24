"""Intelligent Channel Milestone Tracker & Bulk Download/Dubbing Studio (`dubber/batch_studio.py`).

v4.7.0 Complete UX & Architecture Upgrade:
1. Milestone-Aware Channel Scanning (`🎯 Từ video tải gần nhất` & `⚡ Từ lần quét gần nhất` + 15/30/50/100/200/500):
   - Always keeps previously downloaded videos visible beneath new uploads as clear visual anchors (`🏁 MỐC TẢI GẦN NHẤT`).
   - Displays a real-time **Channel Intelligence Banner** showing:
       • Exact time of previous scan & how many new videos the channel uploaded since then (`📈 +N video mới đăng`).
       • Exact count of undownloaded videos above the most recent download milestone (`🏁 Mốc tải gần nhất`).
2. 100% Reliable Multi-Threaded Bulk Selection & Download:
   - Atomic batch dispatch (`encoder_queue.enqueue_tasks_batch`) with isolated per-worker cookies and full support
     for downloading 10–200+ checked videos (including explicit re-download when already-downloaded items are ticked).
3. Modern 2-Zone Resizable Studio Workspace:
   - Up-front Scan Scope & Sort controls, spacious Tracked Channels Hub, visible Save Folder strip,
     1-click Bulk Selection Chips (`☑ Chọn Mới`, `🏁 Chọn tới Mốc đã tải`, `☑ Chọn tất cả`, `☐ Bỏ chọn`),
     instant title/ID search filter, and synchronized Card Grid + 8-Column Lifecycle Matrix Table.
"""
from __future__ import annotations

import concurrent.futures
import copy
import datetime
import os
import queue
import re
import threading
from pathlib import Path
from typing import Callable, Optional

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QColor, QDragEnterEvent, QDropEvent, QFont, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from . import channel_scanner, channel_tracker, encoder_queue, pipeline, ui_theme, video_player
from .channel_scanner import (
    PLATFORM_LABELS,
    ChannelVideoItem,
    format_duration_mmss,
    format_view_count,
)
from .config import Settings

VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".flv", ".m4v", ".ts"}

SCAN_SCOPE_PRESETS: list[tuple[str, object]] = [
    ("🎯 Từ video tải gần nhất (+mốc cũ)", "since_last_dl"),
    ("⚡ Từ lần quét gần nhất (+mốc cũ)", "since_last_scan"),
    ("📥 15 video mới nhất", 15),
    ("📥 30 video mới nhất", 30),
    ("📥 50 video mới nhất", 50),
    ("📥 100 video mới nhất", 100),
    ("📥 200 video mới nhất", 200),
    ("📥 500 video / Toàn bộ kênh", 500),
]


def _fmt_relative_scan_time(ts: int) -> str:
    if not ts or ts <= 0:
        return "Chưa có lần quét trước"
    try:
        dt = datetime.datetime.fromtimestamp(int(ts))
        now = datetime.datetime.now()
        diff_s = max(0, int((now - dt).total_seconds()))
        hm = dt.strftime("%H:%M %d/%m")
        if diff_s < 120:
            return f"Vừa xong ({hm})"
        if diff_s < 3600:
            return f"{diff_s // 60} phút trước ({hm})"
        if diff_s < 86400:
            return f"{diff_s // 3600} giờ trước ({hm})"
        return f"{diff_s // 86400} ngày trước ({hm})"
    except Exception:
        return ""


def _fmt_total_hours_mins(total_sec: float) -> str:
    s = int(max(0.0, float(total_sec or 0.0)))
    if s <= 0:
        return ""
    h = s // 3600
    m = (s % 3600) // 60
    if h > 0:
        return f"{h}h{m:02d}p"
    return f"{max(1, m)}p"


# =============================================================================
# BACKGROUND WORKERS
# =============================================================================
class _ChannelScanWorker(QThread):
    log_sig = Signal(str)
    prog_sig = Signal(float)
    done_sig = Signal(list, dict, str)

    def __init__(self, url: str, scope_val: object, sort_by: str, cookie_src: str, cookie_file: str, tr_titles: bool):
        super().__init__()
        self.url = url
        self.scope_val = scope_val
        self.sort_by = sort_by
        self.cookie_src = cookie_src
        self.cookie_file = cookie_file
        self.tr_titles = tr_titles
        self._cancel = threading.Event()

    def cancel(self):
        self._cancel.set()

    def run(self):
        try:
            scan_mode = str(self.scope_val) if isinstance(self.scope_val, str) else "fixed"
            lim_arg = self.scope_val if isinstance(self.scope_val, str) else int(self.scope_val or 30)
            items = channel_scanner.scan_channel_videos(
                url=self.url,
                limit=lim_arg,
                sort_by=self.sort_by,
                cookie_source=self.cookie_src,
                cookie_file=self.cookie_file,
                translate_titles=self.tr_titles,
                scan_mode=scan_mode,
                log=lambda m: self.log_sig.emit(m),
                progress=lambda f: self.prog_sig.emit(float(f)),
                cancelled=self._cancel.is_set,
            )
            stats = channel_scanner.get_last_scan_stats(self.url)
            self.done_sig.emit(items, stats, "")
        except InterruptedError:
            self.done_sig.emit([], {}, "Đã hủy quét kênh.")
        except Exception as e:
            self.done_sig.emit([], {}, str(e))


class _CheckSavedChannelsWorker(QThread):
    """Scan all saved channels using `since_last_dl` milestone mode — keeps milestone anchor videos visible
    so the user sees both new uploads AND previously downloaded reference episodes!"""
    log_sig = Signal(str)
    prog_sig = Signal(float)
    done_sig = Signal(list, int, int)

    def __init__(self, channels: list[dict], cookie_src: str, cookie_file: str, tr_titles: bool):
        super().__init__()
        self.channels = list(channels)
        self.cookie_src = cookie_src
        self.cookie_file = cookie_file
        self.tr_titles = tr_titles
        self._cancel = threading.Event()

    def cancel(self):
        self._cancel.set()

    def run(self):
        combined_pool: list[ChannelVideoItem] = []
        ch_with_new = 0
        total_new_found = 0
        n_ch = len(self.channels)
        for i, ch in enumerate(self.channels, 1):
            if self._cancel.is_set():
                break
            u = str(ch.get("url") or "").strip()
            nm = str(ch.get("name") or u)
            if not u:
                continue
            self.log_sig.emit(f"🔄 [{i}/{n_ch}] Đối chiếu mốc tải kênh đã lưu: {nm}...")
            try:
                scanned = channel_scanner.scan_channel_videos(
                    url=u,
                    limit="since_last_dl",
                    sort_by="newest",
                    cookie_source=self.cookie_src,
                    cookie_file=self.cookie_file,
                    translate_titles=self.tr_titles,
                    scan_mode="since_last_dl",
                    log=lambda m: self.log_sig.emit(m),
                    cancelled=self._cancel.is_set,
                )
                for x in scanned:
                    if not x.channel_name:
                        x.channel_name = nm
                fresh_cnt = sum(
                    1 for x in scanned
                    if "downloaded" not in getattr(x, "done_actions", []) and getattr(x, "track_status", "new") == "new"
                )
                if fresh_cnt > 0:
                    ch_with_new += 1
                    total_new_found += fresh_cnt
                # Keep all scanned items (new + milestone downloaded anchors) so user sees full context!
                combined_pool.extend(scanned)
            except Exception as e:
                self.log_sig.emit(f"⚠ Không quét được kênh '{nm}': {e}")
            self.prog_sig.emit(i / float(max(1, n_ch)))
        self.done_sig.emit(combined_pool, ch_with_new, total_new_found)


class _ThumbLoaderWorker(QThread):
    thumb_ready = Signal(str, str)

    def __init__(self, pairs: list[tuple[str, str]]):
        super().__init__()
        self.pairs = pairs

    def run(self):
        def _one(pair):
            iid, url = pair
            p = channel_scanner.fetch_thumbnail_file(url)
            if p:
                self.thumb_ready.emit(iid, p)

        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
            list(ex.map(_one, self.pairs))


class _LocalDurationProbeWorker(QThread):
    """Non-blocking background `ffprobe` pool so opening folders with 50–200 large movies renders in <30ms!"""
    dur_ready = Signal(str, float)

    def __init__(self, pairs: list[tuple[str, str]]):
        super().__init__()
        self.pairs = list(pairs)

    def run(self):
        from . import media

        def _probe_one(pair: tuple[str, str]):
            iid, path = pair
            try:
                d = float(media.probe(path).get("duration") or 0.0)
                if d > 0:
                    self.dur_ready.emit(iid, d)
            except Exception:
                pass

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            list(ex.map(_probe_one, self.pairs))
        media.flush_probe_cache(force=True)


def _resolve_clean_batch_output_dirs(
    base_dir: str,
    save_mode: str,
    run_stage: str,
    channel_label: str = "",
) -> tuple[str, str]:
    """Build clutter-free output paths: NEVER pre-creates empty `dubbed/` folders during download-only jobs."""
    base = (base_dir or "").strip() or str(Path.home() / "Downloads" / "VideoDubber_Batch")
    if save_mode == "job_folder":
        stamp = datetime.datetime.now().strftime("Job_%Y%m%d_%H%M%S")
        run_dir = os.path.join(base, stamp)
        dl_dir = os.path.join(run_dir, "downloads")
        dub_dir = os.path.join(run_dir, "dubbed")
    elif save_mode == "channel_folder":
        raw_lbl = re.sub(r"^[^\wÀ-ỹ\u4e00-\u9fff]+", "", (channel_label or "")).strip()
        clean_ch = re.sub(r'[\\/:*?"<>|\r\n]+', "_", raw_lbl).strip(" ._")[:48]
        skip_names = {"Kết quả quét kênh", "Danh sách video", "Bảng kiểm soát video theo kênh"}
        run_dir = os.path.join(base, clean_ch) if (clean_ch and clean_ch not in skip_names) else base
        dl_dir = run_dir
        dub_dir = os.path.join(run_dir, "Lồng tiếng")
    else:
        dl_dir = base
        dub_dir = os.path.join(base, "Lồng tiếng")

    if run_stage in ("download_only", "both"):
        os.makedirs(dl_dir, exist_ok=True)
    if run_stage in ("dub_only", "both"):
        os.makedirs(dub_dir, exist_ok=True)
    return dl_dir, dub_dir


class _LoginBrowserWorker(QThread):
    log_sig = Signal(str)
    done_sig = Signal(bool, str)

    def __init__(self, plat_or_url: str):
        super().__init__()
        self.plat_or_url = plat_or_url

    def run(self):
        ok, msg = channel_scanner.open_platform_login_browser(self.plat_or_url, log=lambda m: self.log_sig.emit(m))
        self.done_sig.emit(ok, msg)


class _ProducerConsumerWorker(QThread):
    """Fallback direct worker when central queue is bypassed."""
    log_sig = Signal(str)
    item_dl_sig = Signal(str, str, int, str, str)
    item_dub_sig = Signal(str, str, int, str, str)
    overall_sig = Signal(float, str)
    done_sig = Signal(int, int, int, bool)

    def __init__(
        self,
        items: list[ChannelVideoItem],
        settings: Settings,
        out_dir: str,
        save_mode: str,
        dl_threads: int,
        dub_threads: int,
        cookie_src: str,
        cookie_file: str,
        run_stage: str = "download_only",
        force_redownload_ids: Optional[set[str]] = None,
    ):
        super().__init__()
        self.items = list(items)
        self.settings = settings
        self.out_dir = out_dir
        self.save_mode = save_mode
        self.dl_threads = max(1, min(4, int(dl_threads or 2)))
        self.dub_threads = max(1, min(2, int(dub_threads or 1)))
        self.cookie_src = cookie_src
        self.cookie_file = cookie_file
        self.run_stage = run_stage
        self.force_ids = set(force_redownload_ids or set())
        self._cancel = threading.Event()

    def cancel(self):
        self._cancel.set()

    def run(self):
        total = len(self.items)
        if total == 0:
            self.done_sig.emit(0, 0, 0, False)
            return

        dl_dir, dub_dir = _resolve_clean_batch_output_dirs(self.out_dir, self.save_mode, self.run_stage)
        dub_q: queue.Queue[Optional[ChannelVideoItem]] = queue.Queue()
        lock = threading.Lock()
        stats = {"ok": 0, "no_speech": 0, "err": 0, "done_units": 0}
        total_units = max(1, total * (1 if self.run_stage in ("download_only", "dub_only") else 2))

        def _bump(label: str):
            with lock:
                frac = min(0.99, stats["done_units"] / float(total_units))
            self.overall_sig.emit(frac, label)

        def _producer_one(idx: int, it: ChannelVideoItem):
            if self._cancel.is_set():
                return
            try:
                self.item_dl_sig.emit(it.item_id, "downloading", 2, "", "")
                p_local = channel_scanner.download_video_for_batch(
                    it,
                    dl_dir,
                    cookie_source=self.cookie_src,
                    cookie_file=self.cookie_file,
                    force_redownload=(it.item_id in self.force_ids),
                    log=lambda m: self.log_sig.emit(f"[{idx}] {m}"),
                    progress_cb=lambda pct, _iid=it.item_id: self.item_dl_sig.emit(_iid, "downloading", pct, "", ""),
                    cancelled=self._cancel.is_set,
                )
                it.local_path = p_local
                self.item_dl_sig.emit(it.item_id, "done", 100, p_local, "")
                with lock:
                    stats["done_units"] += 1
                    if self.run_stage == "download_only":
                        stats["ok"] += 1
                _bump(f"[{idx}/{total}] Đã tải xong")
                if self.run_stage != "download_only" and not self._cancel.is_set():
                    dub_q.put(it)
            except Exception as e:
                self.item_dl_sig.emit(it.item_id, "error", 0, "", str(e))
                with lock:
                    stats["err"] += 1
                    stats["done_units"] += (1 if self.run_stage == "download_only" else 2)

        if self.run_stage == "download_only":
            with concurrent.futures.ThreadPoolExecutor(max_workers=self.dl_threads) as pool:
                list(pool.map(lambda p: _producer_one(p[0], p[1]), enumerate(self.items, 1)))
            self.overall_sig.emit(1.0, "Hoàn tất tải video")
            self.done_sig.emit(stats["ok"], stats["no_speech"], stats["err"], self._cancel.is_set())
            return

        def _consumer_loop(wi: int):
            while True:
                it = dub_q.get()
                if it is None:
                    dub_q.task_done()
                    break
                try:
                    self.item_dub_sig.emit(it.item_id, "dubbing", 10, "", "")
                    cb = pipeline.Callbacks(log=lambda m: self.log_sig.emit(f"[AI-{wi}] {m}"), cancelled=self._cancel.is_set)
                    segs, _ = pipeline.analyze(it.local_path, self.settings, cb)
                    out_p = os.path.join(dub_dir, f"{Path(it.local_path).stem}_{self.settings.target_lang}_dub.mp4")
                    final_out = str(pipeline.render(it.local_path, self.settings, segs, cb=cb, output=out_p))
                    it.dubbed_path = final_out
                    self.item_dub_sig.emit(it.item_id, "done", 100, final_out, "")
                    with lock:
                        stats["ok"] += 1
                        stats["done_units"] += 1
                except pipeline.NoSpeechError as ns_e:
                    self.item_dub_sig.emit(it.item_id, "no_speech", 100, "", str(ns_e))
                    with lock:
                        stats["no_speech"] += 1
                        stats["done_units"] += 1
                except Exception as e:
                    self.item_dub_sig.emit(it.item_id, "error", 0, "", str(e))
                    with lock:
                        stats["err"] += 1
                        stats["done_units"] += 1
                finally:
                    dub_q.task_done()

        consumers = [threading.Thread(target=_consumer_loop, args=(wi,), daemon=True) for wi in range(1, self.dub_threads + 1)]
        for t in consumers:
            t.start()
        if self.run_stage == "dub_only":
            for it in self.items:
                dub_q.put(it)
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=self.dl_threads) as pool:
                list(pool.map(lambda p: _producer_one(p[0], p[1]), enumerate(self.items, 1)))
        for _ in consumers:
            dub_q.put(None)
        for t in consumers:
            t.join()
        self.overall_sig.emit(1.0, "Hoàn tất xử lý")
        self.done_sig.emit(stats["ok"], stats["no_speech"], stats["err"], self._cancel.is_set())


# =============================================================================
# MODERN LIFECYCLE & MILESTONE VIDEO CARD
# =============================================================================
class BatchVideoCard(QFrame):
    checked_changed = Signal(str, bool)
    play_requested = Signal(str)
    folder_requested = Signal(str)
    edit_requested = Signal(str)
    recap_requested = Signal(str)
    download_requested = Signal(str)

    def __init__(self, index: int, item: ChannelVideoItem, theme_mode: str = "light", parent=None):
        super().__init__(parent)
        self.item = item
        self._index = index
        self._mode = theme_mode
        self.setObjectName("LifecycleVideoCard")
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setMinimumWidth(236)

        root = QVBoxLayout(self)
        root.setContentsMargins(11, 9, 11, 10)
        root.setSpacing(6)

        # 1. Top Header: Checkbox + Status / Milestone Pill + Platform Tag
        top = QHBoxLayout()
        top.setSpacing(5)
        self.chk = QCheckBox(f"#{index}")
        self.chk.setCursor(Qt.PointingHandCursor)
        self.chk.setChecked(item.checked)
        self.chk.toggled.connect(lambda v: self.checked_changed.emit(self.item.item_id, v))

        self.lbl_hero_state = QLabel()
        self.lbl_milestone = QLabel()
        self.lbl_milestone.setVisible(False)

        glyph, plat_name, plat_col = PLATFORM_LABELS.get(item.platform, ("🌐", item.platform, "#0d9488"))
        self.lbl_plat = QLabel(f"{glyph} {plat_name}")
        self.lbl_plat.setStyleSheet(
            f"background: {plat_col}18; color: {plat_col}; border: 1px solid {plat_col}44; "
            f"border-radius: 5px; padding: 1px 6px; font-size: 10px; font-weight: 700;"
        )
        top.addWidget(self.chk)
        top.addWidget(self.lbl_hero_state)
        top.addWidget(self.lbl_milestone)
        top.addStretch(1)
        top.addWidget(self.lbl_plat)
        root.addLayout(top)

        # 2. 16:9 Thumbnail Cover
        self.thumb_box = QLabel()
        self.thumb_box.setFixedHeight(128)
        self.thumb_box.setAlignment(Qt.AlignCenter)
        self.thumb_box.setCursor(Qt.PointingHandCursor)
        self.thumb_box.setStyleSheet(
            "QLabel { background: #18181b; color: #a1a1aa; border-radius: 8px; font-size: 15px; font-weight: 600; border: 1px solid #27272a; }"
        )
        dur_txt = format_duration_mmss(item.duration_sec) if item.duration_sec > 0 else "Video"
        self.thumb_box.setText(f"{glyph}   {dur_txt}")
        self.thumb_box.mousePressEvent = lambda _e: self._on_cover_clicked()
        root.addWidget(self.thumb_box)

        # 3. Title (2 clean lines, tooltip shows original title + full history!)
        self.lbl_title = QLabel(item.title_vi or item.title_orig)
        self.lbl_title.setWordWrap(True)
        self.lbl_title.setFixedHeight(36)
        self.lbl_title.setToolTip(
            f"{item.title_vi or item.title_orig}\nGốc: {item.title_orig}\n{getattr(item, 'track_note', '')}"
        )
        root.addWidget(self.lbl_title)

        # 4. 4-Pill Multi-Action Lifecycle Passport
        pills = QHBoxLayout()
        pills.setSpacing(4)
        self.pill_dl = QPushButton()
        self.pill_dub = QPushButton()
        self.pill_recap = QPushButton()
        self.pill_clip = QPushButton()
        for p_btn in (self.pill_dl, self.pill_dub, self.pill_recap, self.pill_clip):
            p_btn.setCursor(Qt.PointingHandCursor)
            p_btn.setFixedHeight(23)
            pills.addWidget(p_btn, 1)

        self.pill_dl.clicked.connect(self._on_pill_dl_clicked)
        self.pill_dub.clicked.connect(self._on_pill_dub_clicked)
        self.pill_recap.clicked.connect(self._on_pill_recap_clicked)
        self.pill_clip.clicked.connect(self._on_pill_clip_clicked)
        root.addLayout(pills)

        # 5. Live Progress Bar (ONLY shown when actively downloading / dubbing / error)
        self.bar_live = QProgressBar()
        self.bar_live.setRange(0, 100)
        self.bar_live.setFixedHeight(17)
        self.bar_live.setVisible(False)
        root.addWidget(self.bar_live)

        # 6. Footer Meta + Quick Folder/Play Buttons
        foot = QHBoxLayout()
        foot.setSpacing(4)
        meta_parts = []
        if item.channel_name:
            meta_parts.append(item.channel_name[:18])
        vc = format_view_count(item.view_count)
        if vc:
            meta_parts.append(f"👁 {vc}")
        if item.upload_date:
            meta_parts.append(item.upload_date)
        if item.duration_sec > 0:
            meta_parts.append(format_duration_mmss(item.duration_sec))
        self.lbl_meta = QLabel(" · ".join(meta_parts) if meta_parts else (item.url[:38] if item.url else ""))
        self.lbl_dur = self.lbl_meta

        self.btn_open_dir = QPushButton("📂")
        self.btn_open_dir.setFixedSize(26, 22)
        self.btn_open_dir.setCursor(Qt.PointingHandCursor)
        self.btn_open_dir.setToolTip("Mở vị trí tệp trên máy tính")
        self.btn_open_dir.clicked.connect(self._open_best_folder)

        self.btn_play_best = QPushButton("▶")
        self.btn_play_best.setFixedSize(26, 22)
        self.btn_play_best.setCursor(Qt.PointingHandCursor)
        self.btn_play_best.setToolTip("Phát ngay video đã lưu trên máy")
        self.btn_play_best.clicked.connect(self._on_cover_clicked)

        foot.addWidget(self.lbl_meta, 1)
        foot.addWidget(self.btn_open_dir)
        foot.addWidget(self.btn_play_best)
        root.addLayout(foot)

        self.apply_theme(theme_mode)
        if item.thumbnail_path and os.path.isfile(item.thumbnail_path):
            self.set_thumbnail(item.thumbnail_path)

    def _best_existing_path(self) -> str:
        it = self.item
        for p in (it.dubbed_path, it.recap_path, it.clip_path, it.local_path):
            if p and os.path.isfile(p):
                return p
        return ""

    def _on_cover_clicked(self):
        p = self._best_existing_path()
        if p:
            self.play_requested.emit(p)

    def _open_best_folder(self):
        p = self._best_existing_path()
        if p:
            self.folder_requested.emit(p)

    def _on_pill_dl_clicked(self):
        if self.item.local_path and os.path.isfile(self.item.local_path):
            self.play_requested.emit(self.item.local_path)
        elif self.item.dl_state not in ("downloading", "queued") and self.item.url:
            self.download_requested.emit(self.item.item_id)

    def _on_pill_dub_clicked(self):
        if self.item.dubbed_path and os.path.isfile(self.item.dubbed_path):
            self.play_requested.emit(self.item.dubbed_path)
        elif self.item.local_path and os.path.isfile(self.item.local_path):
            self.edit_requested.emit(self.item.local_path)

    def _on_pill_recap_clicked(self):
        if self.item.recap_path and os.path.isfile(self.item.recap_path):
            self.play_requested.emit(self.item.recap_path)
        else:
            src = self.item.local_path if (self.item.local_path and os.path.isfile(self.item.local_path)) else self.item.url
            if src:
                self.recap_requested.emit(src)

    def _on_pill_clip_clicked(self):
        if self.item.clip_path and os.path.isfile(self.item.clip_path):
            self.play_requested.emit(self.item.clip_path)

    def set_thumbnail(self, img_path: str):
        if not img_path or not os.path.isfile(img_path):
            return
        pm = QPixmap(img_path)
        if not pm.isNull():
            scaled = pm.scaled(265, 128, Qt.KeepAspectRatioByExpanding, Qt.SmoothTransformation)
            self.thumb_box.setPixmap(scaled)

    def _style_pill(self, btn: QPushButton, done: bool, text_done: str, text_idle: str, color_hex: str, tip: str):
        t = ui_theme.get_tokens(self._mode)
        btn.setText(text_done if done else text_idle)
        btn.setToolTip(tip)
        if done:
            btn.setStyleSheet(
                f"QPushButton {{ background: {color_hex}; color: #ffffff; border: none; "
                f"border-radius: 5px; font-size: 10px; font-weight: 700; padding: 1px 4px; }}"
                f"QPushButton:hover {{ opacity: 0.92; }}"
            )
        else:
            btn.setStyleSheet(
                f"QPushButton {{ background: {t['bg_subtle']}; color: {t['text_muted']}; "
                f"border: 1px solid {t['border_subtle']}; border-radius: 5px; font-size: 10px; font-weight: 600; padding: 1px 4px; }}"
                f"QPushButton:hover {{ color: {t['text_primary']}; border-color: {t['border_control']}; }}"
            )

    def apply_theme(self, mode: str):
        self._mode = mode
        t = ui_theme.get_tokens(mode)
        self.lbl_title.setStyleSheet(
            f"font-weight: 700; font-size: 12px; color: {t['text_primary']}; border: none; background: transparent;"
        )
        self.lbl_meta.setStyleSheet(
            f"font-size: 10.5px; color: {t['text_muted']}; font-weight: 600; border: none; background: transparent;"
        )
        b_css = ui_theme.btn_subtle_css(mode, font_px=11, pad="0px")
        self.btn_open_dir.setStyleSheet(b_css)
        self.btn_play_best.setStyleSheet(b_css)
        self.refresh_state()

    def refresh_state(self):
        it = self.item
        t = ui_theme.get_tokens(self._mode)
        acts = set(getattr(it, "done_actions", []) or [])
        if it.dl_state == "done":
            acts.add("downloaded")
        if it.dub_state == "done":
            acts.add("dubbed")

        has_local = bool(it.local_path and os.path.isfile(it.local_path))
        has_dub = bool(it.dubbed_path and os.path.isfile(it.dubbed_path))
        has_recap = bool(it.recap_path and os.path.isfile(it.recap_path))
        has_clip_or_post = bool("clipped" in acts or "posted" in acts)
        is_ignored = ("ignored" in acts and len(acts) == 1)
        is_brand_new = (not acts and it.track_status == "new")

        # Milestone / New-Since-Last-Scan Ribbon
        if getattr(it, "is_last_dl_milestone", False):
            self.lbl_milestone.setText("🏁 MỐC ĐÃ TẢI")
            self.lbl_milestone.setStyleSheet(
                "background: #f59e0b; color: #ffffff; border-radius: 5px; padding: 2px 6px; font-size: 9.5px; font-weight: 800;"
            )
            self.lbl_milestone.setToolTip("Cột mốc video mới nhất bạn đã tải từ kênh này — các video nằm phía trên là tập mới đăng sau mốc này!")
            self.lbl_milestone.setVisible(True)
        elif getattr(it, "is_new_since_last_scan", False) and is_brand_new:
            self.lbl_milestone.setText("✨ MỚI ĐĂNG")
            self.lbl_milestone.setStyleSheet(
                "background: #10b98122; color: #059669; border: 1px solid #10b98166; border-radius: 5px; padding: 1px 6px; font-size: 9.5px; font-weight: 800;"
            )
            self.lbl_milestone.setToolTip("Video kênh mới đăng lên tính từ sau thời điểm bạn quét lần trước")
            self.lbl_milestone.setVisible(True)
        else:
            self.lbl_milestone.setVisible(False)

        # Card Frame Contrast & Live Hero Badge
        if it.dl_state == "downloading":
            self.setStyleSheet(
                f"QFrame#LifecycleVideoCard {{ background: {t['bg_surface']}; border: 2px solid #0284c7; border-radius: 11px; }}"
            )
            self.lbl_hero_state.setText(f"⬇ ĐANG TẢI {max(1, int(it.dl_pct))}%")
            self.lbl_hero_state.setStyleSheet(
                "background: #0284c7; color: #ffffff; border-radius: 5px; padding: 2px 7px; font-size: 10px; font-weight: 800;"
            )
        elif it.dl_state == "queued":
            self.setStyleSheet(
                f"QFrame#LifecycleVideoCard {{ background: {t['bg_surface']}; border: 1.5px solid #d97706; border-radius: 11px; }}"
            )
            self.lbl_hero_state.setText("⏳ CHỜ TẢI")
            self.lbl_hero_state.setStyleSheet(
                "background: #d97706; color: #ffffff; border-radius: 5px; padding: 2px 7px; font-size: 10px; font-weight: 800;"
            )
        elif is_brand_new:
            self.setStyleSheet(
                f"QFrame#LifecycleVideoCard {{ background: {t['bg_surface']}; border: 1.6px solid #0d9488; border-radius: 11px; }}"
            )
            self.lbl_hero_state.setText("🆕 CHƯA TẢI")
            self.lbl_hero_state.setStyleSheet(
                "background: #0d9488; color: #ffffff; border-radius: 5px; padding: 2px 7px; font-size: 10px; font-weight: 800;"
            )
        elif getattr(it, "is_last_dl_milestone", False):
            self.setStyleSheet(
                f"QFrame#LifecycleVideoCard {{ background: {t['bg_surface']}; border: 1.8px solid #f59e0b; border-radius: 11px; }}"
            )
            self.lbl_hero_state.setText("✓ ĐÃ TẢI")
            self.lbl_hero_state.setStyleSheet(
                "background: #2563eb22; color: #2563eb; border: 1px solid #2563eb55; border-radius: 5px; padding: 1px 6px; font-size: 10px; font-weight: 700;"
            )
        elif is_ignored:
            self.setStyleSheet(
                f"QFrame#LifecycleVideoCard {{ background: {t['bg_subtle']}; border: 1px solid {t['border_subtle']}; border-radius: 11px; }}"
            )
            self.lbl_hero_state.setText("⏭ ĐÃ BỎ QUA")
            self.lbl_hero_state.setStyleSheet(
                "background: #71717a33; color: #71717a; border-radius: 5px; padding: 2px 7px; font-size: 10px; font-weight: 700;"
            )
        else:
            self.setStyleSheet(
                f"QFrame#LifecycleVideoCard {{ background: {t['bg_surface']}; border: 1px solid {t['border_subtle']}; border-radius: 11px; }}"
            )
            if has_local:
                self.lbl_hero_state.setText("✓ ĐÃ TẢI (CÒN TỆP)")
                self.lbl_hero_state.setStyleSheet(
                    "background: #2563eb22; color: #2563eb; border: 1px solid #2563eb55; border-radius: 5px; padding: 1px 6px; font-size: 10px; font-weight: 700;"
                )
            else:
                self.lbl_hero_state.setText("✓ ĐÃ TẢI (ĐÃ DỌN TỆP)")
                self.lbl_hero_state.setStyleSheet(
                    "background: #64748b22; color: #64748b; border: 1px solid #64748b55; border-radius: 5px; padding: 1px 6px; font-size: 10px; font-weight: 700;"
                )

        dl_done = ("downloaded" in acts or has_local)
        if it.dl_state == "downloading":
            self._style_pill(
                self.pill_dl, True, f"⬇ {max(1, int(it.dl_pct))}%", "⬇ Tải về", "#0284c7",
                f"Đang tải về máy: {getattr(it, 'dl_detail', '') or (str(it.dl_pct) + '%')}",
            )
        elif it.dl_state == "queued":
            self._style_pill(self.pill_dl, True, "⏳ Chờ tải", "⬇ Tải về", "#d97706", "Đang xếp hàng chờ tới lượt tải tự động")
        else:
            self._style_pill(
                self.pill_dl, dl_done, "✓ Đã tải" if has_local else "✓ Đã tải*", "⬇ Tải về",
                "#2563eb" if has_local else "#475569",
                "Đã tải về máy — Bấm để xem video gốc" if has_local else ("Đã từng tải về máy (tích chọn nếu muốn tải lại)" if dl_done else "Bấm để tải ngay video này về máy"),
            )
        self._style_pill(
            self.pill_dub, ("dubbed" in acts or has_dub), "✓ Đã lồng", "○ Lồng", "#059669",
            "Đã dịch & lồng tiếng — Bấm để phát" if has_dub else "Bấm để đưa sang bàn Dịch & Lồng Tiếng",
        )
        self._style_pill(
            self.pill_recap, ("recapped" in acts or has_recap), "✓ Tóm tắt", "○ Tóm tắt", "#7c3aed",
            "Đã tóm tắt / Review — Bấm để phát" if has_recap else "Bấm để đưa sang Tóm Tắt / Review Phim AI",
        )
        self._style_pill(
            self.pill_clip, has_clip_or_post, "🚀 Đã đăng" if "posted" in acts else "✓ Đã cắt", "○ Clip", "#d97706",
            "Đã đăng kênh / cắt Clip" if has_clip_or_post else "Chưa cắt Clip ngắn / đăng kênh",
        )

        if it.dub_state == "dubbing":
            self.bar_live.setVisible(True)
            self.bar_live.setValue(max(5, it.dub_pct))
            self.bar_live.setFormat(f"🎙 Đang lồng tiếng AI ({it.dub_pct}%)")
            chunk = "#0d9488"
        elif it.dl_state == "downloading":
            self.bar_live.setVisible(True)
            self.bar_live.setValue(max(2, it.dl_pct))
            det = (getattr(it, "dl_detail", "") or "").strip()
            self.bar_live.setFormat(f"⬇ {det}" if det else f"⬇ Đang tải về máy ({it.dl_pct}%)")
            chunk = "#0284c7"
        elif it.dl_state == "queued":
            self.bar_live.setVisible(True)
            self.bar_live.setValue(100)
            self.bar_live.setFormat("⏳ Đang xếp hàng chờ tải...")
            chunk = "#d97706"
        elif it.dl_state == "error" or it.dub_state == "error":
            self.bar_live.setVisible(True)
            self.bar_live.setValue(100)
            self.bar_live.setFormat(f"❌ {(it.error_msg or 'Lỗi xử lý')[:34]}")
            chunk = "#dc2626"
        else:
            self.bar_live.setVisible(False)
            chunk = "#0d9488"

        if self.bar_live.isVisible():
            self.bar_live.setStyleSheet(
                f"QProgressBar {{ background: {t['bg_subtle']}; border: 1px solid {t['border_subtle']}; "
                f"border-radius: 5px; text-align: center; font-size: 10px; font-weight: 700; color: {t['text_primary']}; }}"
                f"QProgressBar::chunk {{ background: {chunk}; border-radius: 4px; }}"
            )

        best_p = self._best_existing_path()
        self.btn_open_dir.setEnabled(bool(best_p))
        self.btn_play_best.setEnabled(bool(best_p))


# =============================================================================
# MAIN INTELLIGENT CHANNEL & BATCH STUDIO TAB (v4.7.0)
# =============================================================================
class BatchStudioTab(QWidget):
    send_to_dubber = Signal(str, bool)
    send_to_recap = Signal(str)

    def __init__(
        self,
        get_settings_fn: Callable[[], Settings],
        append_global_log_fn: Callable[[str], None],
        open_logs_dialog_fn: Callable[[], None],
        parent=None,
    ):
        super().__init__(parent)
        self._get_settings = get_settings_fn
        self._append_global_log = append_global_log_fn
        self._open_logs_dialog = open_logs_dialog_fn
        self._theme_mode = ui_theme.load_theme_mode()

        self.items: list[ChannelVideoItem] = []
        self._cards: dict[str, BatchVideoCard] = {}
        self._row_map: dict[str, int] = {}
        self._table_chks: dict[str, QCheckBox] = {}
        self._view_mode: str = "grid"
        self._left_collapsed: bool = False
        self._adv_expanded: bool = False
        self._scan_worker: Optional[_ChannelScanWorker] = None
        self._check_saved_worker: Optional[_CheckSavedChannelsWorker] = None
        self._thumb_worker: Optional[_ThumbLoaderWorker] = None
        self._dur_probe_worker: Optional[_LocalDurationProbeWorker] = None
        self._login_worker: Optional[_LoginBrowserWorker] = None
        self._run_worker: Optional[_ProducerConsumerWorker] = None
        self._open_players: list[video_player.VideoPlayerDialog] = []
        self._active_track_filter: str = "all"
        self._search_query: str = ""
        self._last_scanned_channel_url: str = ""
        self._last_scan_stats: dict = {}
        self._tracked_uid_loaded: str = ""
        self._filter_pills: dict[str, QPushButton] = {}
        self._custom_cookie_file: str = ""
        self._active_dl_dir: str = ""

        # Hidden combo aliases for backward compatibility
        self.cb_saved_channels = QComboBox(self)
        self.cb_saved_channels.setVisible(False)
        self.cb_track_filter = QComboBox(self)
        self.cb_track_filter.setVisible(False)

        self.setAcceptDrops(True)
        self._build_ui()
        self.apply_theme(self._theme_mode)

    def _build_ui(self):
        outer = QHBoxLayout(self)
        outer.setContentsMargins(10, 8, 10, 8)
        outer.setSpacing(0)

        self.main_splitter = QSplitter(Qt.Horizontal, self)
        self.main_splitter.setChildrenCollapsible(False)
        self.main_splitter.setHandleWidth(8)

        # ==================== 1. LEFT INTELLIGENT COMMAND HUB ====================
        self.left_panel = QFrame()
        self.left_panel.setObjectName("StudioCard")
        self.left_panel.setMinimumWidth(308)
        self.left_panel.setMaximumWidth(430)
        lv = QVBoxLayout(self.left_panel)
        lv.setContentsMargins(12, 10, 12, 10)
        lv.setSpacing(8)

        # Source Mode Segmented Switcher
        src_top = QHBoxLayout()
        src_top.setSpacing(4)
        self.btn_src_channel = QPushButton("🌐 Quét kênh")
        self.btn_src_links = QPushButton("🔗 Dán link")
        self.btn_src_local = QPushButton("📂 Tệp máy")
        self.btn_collapse_left = QPushButton("◧")
        self.btn_collapse_left.setFixedSize(28, 28)
        self.btn_collapse_left.setToolTip("Thu gọn cột kênh bên trái để mở rộng tối đa lưới video")
        self.btn_collapse_left.clicked.connect(self._toggle_left_panel)

        for idx, b in enumerate((self.btn_src_channel, self.btn_src_links, self.btn_src_local)):
            b.setCursor(Qt.PointingHandCursor)
            b.setMinimumHeight(30)
            b.clicked.connect(lambda _c=False, i=idx: self._switch_source_mode(i))
            src_top.addWidget(b, 1)
        src_top.addWidget(self.btn_collapse_left)
        lv.addLayout(src_top)

        self.src_stack = QStackedWidget()

        # ── Page 0: Channel Scanner + Up-Front Milestone Scope + Spacious Saved Channels ──
        p_ch = QWidget()
        ch_v = QVBoxLayout(p_ch)
        ch_v.setContentsMargins(0, 2, 0, 2)
        ch_v.setSpacing(7)

        self.ed_channel_url = QLineEdit()
        self.ed_channel_url.setMinimumHeight(35)
        self.ed_channel_url.setClearButtonEnabled(True)
        self.ed_channel_url.setPlaceholderText("Dán link kênh YouTube, Bilibili, Douyin, TikTok, FB...")
        self.ed_channel_url.returnPressed.connect(self._start_channel_scan)
        ch_v.addWidget(self.ed_channel_url)

        # Up-Front Scan Milestone Scope & Sort Row (No longer buried!)
        scope_row = QHBoxLayout()
        scope_row.setSpacing(5)
        self.cb_scan_limit = QComboBox()
        self.cb_scan_limit.setMinimumHeight(32)
        self.cb_scan_limit.setToolTip(
            "Chọn phạm vi quét:\n"
            "• 🎯 Từ video tải gần nhất: Tự động quét từ tập mới nhất hiện tại lùi về đúng mốc bạn tải gần nhất (+kèm các tập đã tải phía dưới để đối chiếu)!\n"
            "• ⚡ Từ lần quét gần nhất: Quét toàn bộ video mới đăng từ lần kiểm tra trước.\n"
            "• Hoặc chọn cố định 15 / 30 / 50 / 100 / 200 / 500 video."
        )
        for lbl_s, val_s in SCAN_SCOPE_PRESETS:
            self.cb_scan_limit.addItem(lbl_s, val_s)
        self.cb_scan_limit.setCurrentIndex(0)

        self.cb_scan_sort = QComboBox()
        self.cb_scan_sort.setMinimumHeight(32)
        self.cb_scan_sort.addItem("🕒 Mới nhất", "newest")
        self.cb_scan_sort.addItem("🔥 Xem nhiều", "most_viewed")
        scope_row.addWidget(self.cb_scan_limit, 3)
        scope_row.addWidget(self.cb_scan_sort, 2)
        ch_v.addLayout(scope_row)

        scan_row = QHBoxLayout()
        scan_row.setSpacing(6)
        self.btn_scan_channel = QPushButton("🔍 Quét & Đối chiếu mốc")
        self.btn_scan_channel.setMinimumHeight(35)
        self.btn_scan_channel.setCursor(Qt.PointingHandCursor)
        self.btn_scan_channel.clicked.connect(self._start_channel_scan)

        self.btn_save_channel = QPushButton("⭐ Lưu kênh")
        self.btn_save_channel.setMinimumHeight(35)
        self.btn_save_channel.setCursor(Qt.PointingHandCursor)
        self.btn_save_channel.setToolTip("Lưu kênh vào tài khoản để theo dõi tập mới & đồng bộ lịch sử tải")
        self.btn_save_channel.clicked.connect(self._save_current_channel_to_account)
        scan_row.addWidget(self.btn_scan_channel, 3)
        scan_row.addWidget(self.btn_save_channel, 2)
        ch_v.addLayout(scan_row)

        # Saved Tracked Channels Hub (Expands dynamically!)
        saved_hdr = QHBoxLayout()
        saved_hdr.setSpacing(4)
        self.lbl_saved_ch = QLabel("📌 Tủ kênh theo dõi (0)")
        self.lbl_saved_ch.setStyleSheet("font-weight: 800; font-size: 11.5px; border: none; background: transparent;")
        self.btn_check_saved = QPushButton("🔄 Quét tất cả kênh")
        self.btn_check_saved.setCursor(Qt.PointingHandCursor)
        self.btn_check_saved.setToolTip("Quét toàn bộ kênh đã lưu từ mốc tải gần nhất (hiển thị cả tập mới & mốc đã tải)")
        self.btn_check_saved.clicked.connect(self._check_all_saved_channels)
        self.btn_del_saved_ch = QPushButton("✕")
        self.btn_del_saved_ch.setFixedWidth(26)
        self.btn_del_saved_ch.setCursor(Qt.PointingHandCursor)
        self.btn_del_saved_ch.setToolTip("Bỏ theo dõi kênh đang chọn (lịch sử video đã tải vẫn giữ nguyên)")
        self.btn_del_saved_ch.clicked.connect(self._remove_selected_saved_channel)
        saved_hdr.addWidget(self.lbl_saved_ch, 1)
        saved_hdr.addWidget(self.btn_check_saved)
        saved_hdr.addWidget(self.btn_del_saved_ch)
        ch_v.addLayout(saved_hdr)

        self.list_saved_channels = QListWidget()
        self.list_saved_channels.setMinimumHeight(140)
        self.list_saved_channels.setCursor(Qt.PointingHandCursor)
        self.list_saved_channels.setToolTip("Nhấp vào kênh bất kỳ để quét ngay từ mốc video tải gần nhất")
        self.list_saved_channels.itemClicked.connect(self._on_saved_list_clicked)
        ch_v.addWidget(self.list_saved_channels, 1)

        self.src_stack.addWidget(p_ch)

        # ── Page 1: Multi-Link Paste ──
        p_ln = QWidget()
        ln_v = QVBoxLayout(p_ln)
        ln_v.setContentsMargins(0, 4, 0, 2)
        ln_v.setSpacing(6)
        ln_v.addWidget(QLabel("🔗 Dán danh sách link video (mỗi dòng 1 link):"))
        self.txt_multi_links = QPlainTextEdit()
        self.txt_multi_links.setPlaceholderText(
            "https://www.youtube.com/watch?v=...\n"
            "https://www.bilibili.com/video/BV1...\n"
            "https://www.douyin.com/video/..."
        )
        self.btn_add_links = QPushButton("➕ Đưa vào danh sách tải")
        self.btn_add_links.setMinimumHeight(35)
        self.btn_add_links.setCursor(Qt.PointingHandCursor)
        self.btn_add_links.clicked.connect(self._add_pasted_links)
        ln_v.addWidget(self.txt_multi_links, 1)
        ln_v.addWidget(self.btn_add_links)
        self.src_stack.addWidget(p_ln)

        # ── Page 2: Local Files / Folder ──
        p_loc = QWidget()
        loc_v = QVBoxLayout(p_loc)
        loc_v.setContentsMargins(0, 4, 0, 2)
        loc_v.setSpacing(7)
        self.btn_batch_add = QPushButton("➕ Chọn nhiều tệp video trên máy...")
        self.btn_batch_add.setMinimumHeight(35)
        self.btn_batch_add.setCursor(Qt.PointingHandCursor)
        self.btn_batch_add.clicked.connect(self.add_local_files_dialog)
        self.btn_add_folder = QPushButton("📁 Quét nhanh thư mục chứa phim...")
        self.btn_add_folder.setMinimumHeight(35)
        self.btn_add_folder.setCursor(Qt.PointingHandCursor)
        self.btn_add_folder.clicked.connect(self.add_local_folder_dialog)
        lbl_drop = QLabel("💡 Mẹo: Kéo thả trực tiếp các tệp hoặc thư mục phim vào khung bên phải (nạp tức thì 0ms lag).")
        lbl_drop.setWordWrap(True)
        loc_v.addWidget(self.btn_batch_add)
        loc_v.addWidget(self.btn_add_folder)
        loc_v.addWidget(lbl_drop)
        loc_v.addStretch(1)
        self.src_stack.addWidget(p_loc)

        lv.addWidget(self.src_stack, 1)

        # Always-Visible Destination Folder Strip
        dir_box = QFrame()
        dir_box.setObjectName("DestStrip")
        db_l = QVBoxLayout(dir_box)
        db_l.setContentsMargins(8, 6, 8, 6)
        db_l.setSpacing(5)

        r_dir = QHBoxLayout()
        r_dir.setSpacing(5)
        self.ed_batch_out = QLineEdit(str(Path.home() / "Downloads" / "VideoDubber_Batch"))
        self.ed_batch_out.setMinimumHeight(29)
        self.ed_batch_out.setToolTip("Thư mục gốc lưu video tải về")
        btn_dir = QPushButton("📂 Nơi lưu")
        btn_dir.setMinimumHeight(29)
        btn_dir.setCursor(Qt.PointingHandCursor)
        btn_dir.clicked.connect(self._browse_out_dir)
        r_dir.addWidget(self.ed_batch_out, 1)
        r_dir.addWidget(btn_dir)
        db_l.addLayout(r_dir)

        self.cb_save_mode = QComboBox()
        self.cb_save_mode.setMinimumHeight(28)
        self.cb_save_mode.addItem("📂 Gom gọn theo Tên Kênh (Sạch · Chống trùng)", "channel_folder")
        self.cb_save_mode.addItem("📂 Lưu chung vào 1 thư mục", "shared_folder")
        self.cb_save_mode.addItem("📁 Tạo thư mục theo đợt (Job_YYYYMMDD)", "job_folder")
        db_l.addWidget(self.cb_save_mode)
        lv.addWidget(dir_box)

        # Compact Collapsible Drawer for Cookies / Threads / Title Translation
        self.btn_adv_toggle = QPushButton("⚙ Cookie, Dịch tiêu đề & Luồng song song ▸")
        self.btn_adv_toggle.setCursor(Qt.PointingHandCursor)
        self.btn_adv_toggle.clicked.connect(self._toggle_adv_drawer)
        lv.addWidget(self.btn_adv_toggle)

        self.w_adv_drawer = QWidget()
        adv_l = QVBoxLayout(self.w_adv_drawer)
        adv_l.setContentsMargins(2, 2, 2, 4)
        adv_l.setSpacing(5)

        self.chk_tr_titles = QCheckBox("🏷️ Tự dịch tiêu đề video sang Tiếng Việt")
        self.chk_tr_titles.setChecked(True)
        adv_l.addWidget(self.chk_tr_titles)

        r_ck = QHBoxLayout()
        r_ck.setSpacing(5)
        self.cb_cookie_src = QComboBox()
        self.cb_cookie_src.addItem("Cookie: Tự động", "auto")
        self.cb_cookie_src.addItem("Cookie: Chrome", "chrome")
        self.cb_cookie_src.addItem("Cookie: Edge", "edge")
        self.cb_cookie_src.addItem("Cookie: Firefox", "firefox")
        self.cb_cookie_src.addItem("Cookie: Brave", "brave")
        self.btn_pick_cookie = QPushButton("📄")
        self.btn_pick_cookie.setFixedWidth(30)
        self.btn_pick_cookie.setToolTip("Chọn file cookies.txt thủ công")
        self.btn_pick_cookie.clicked.connect(self._browse_cookie_file)
        self.btn_login_browser = QPushButton("🔐 Đăng nhập")
        self.btn_login_browser.setToolTip("Đăng nhập trình duyệt 1 lần cho Bilibili / Douyin / TikTok / FB")
        self.btn_login_browser.clicked.connect(self._open_login_browser)
        r_ck.addWidget(self.cb_cookie_src, 1)
        r_ck.addWidget(self.btn_pick_cookie)
        r_ck.addWidget(self.btn_login_browser)
        adv_l.addLayout(r_ck)

        r_thr = QHBoxLayout()
        r_thr.setSpacing(6)
        self.sp_dl_threads = QSpinBox()
        self.sp_dl_threads.setRange(1, 4)
        self.sp_dl_threads.setValue(2)
        self.sp_dl_threads.setPrefix("Tải: ")
        self.sp_dl_threads.setSuffix(" luồng")
        self.sp_dub_threads = QSpinBox()
        self.sp_dub_threads.setRange(1, 2)
        self.sp_dub_threads.setValue(1)
        self.sp_dub_threads.setPrefix("Lồng AI: ")
        self.sp_dub_threads.setSuffix(" luồng")
        r_thr.addWidget(self.sp_dl_threads, 1)
        r_thr.addWidget(self.sp_dub_threads, 1)
        adv_l.addLayout(r_thr)

        self.w_adv_drawer.setVisible(False)
        lv.addWidget(self.w_adv_drawer)

        # Primary Execution Dock
        self.btn_batch_dl_only = QPushButton("⬇ Tải các video đã tích chọn")
        self.btn_batch_dl_only.setMinimumHeight(42)
        self.btn_batch_dl_only.setCursor(Qt.PointingHandCursor)
        self.btn_batch_dl_only.setToolTip("Tải toàn bộ các video bạn đang tích chọn (kể cả chọn hàng loạt 10–200 video hoặc tải lại video cũ)")
        self.btn_batch_dl_only.clicked.connect(lambda: self._start_processing(mode="selected", run_stage="download_only"))
        lv.addWidget(self.btn_batch_dl_only)

        r_cta2 = QHBoxLayout()
        r_cta2.setSpacing(6)
        self.btn_batch_dub_only = QPushButton("🎙 Lồng mục chọn")
        self.btn_batch_dub_only.setMinimumHeight(34)
        self.btn_batch_dub_only.setCursor(Qt.PointingHandCursor)
        self.btn_batch_dub_only.clicked.connect(lambda: self._start_processing(mode="all", run_stage="dub_only"))

        self.btn_batch_start = QPushButton("⚡ Tải & Lồng luôn")
        self.btn_batch_start.setMinimumHeight(34)
        self.btn_batch_start.setCursor(Qt.PointingHandCursor)
        self.btn_batch_start.clicked.connect(lambda: self._start_processing(mode="selected", run_stage="both"))
        r_cta2.addWidget(self.btn_batch_dub_only, 1)
        r_cta2.addWidget(self.btn_batch_start, 1)
        lv.addLayout(r_cta2)

        self.main_splitter.addWidget(self.left_panel)

        # ==================== 2. RIGHT INTELLIGENT CHANNEL TIMELINE WORKSPACE ====================
        right_col = QWidget()
        rv = QVBoxLayout(right_col)
        rv.setContentsMargins(8, 0, 0, 0)
        rv.setSpacing(8)

        hdr_card = QFrame()
        hdr_card.setObjectName("HeaderBar")
        hv = QVBoxLayout(hdr_card)
        hv.setContentsMargins(14, 10, 14, 10)
        hv.setSpacing(7)

        # Row 1: Channel Title + Quick Search + Folder / View Toggle / Logs
        h_row = QHBoxLayout()
        h_row.setSpacing(7)

        self.btn_expand_left = QPushButton("◨ Mở cột kênh")
        self.btn_expand_left.setVisible(False)
        self.btn_expand_left.setCursor(Qt.PointingHandCursor)
        self.btn_expand_left.clicked.connect(self._toggle_left_panel)

        self.lbl_list_title = QLabel("📺 Trung tâm Quét Kênh & Kiểm Soát Cột Mốc Video")
        h_row.addWidget(self.btn_expand_left)
        h_row.addWidget(self.lbl_list_title, 1)

        self.ed_quick_search = QLineEdit()
        self.ed_quick_search.setMinimumHeight(30)
        self.ed_quick_search.setMaximumWidth(235)
        self.ed_quick_search.setClearButtonEnabled(True)
        self.ed_quick_search.setPlaceholderText("🔍 Tìm nhanh tiêu đề / mã BV...")
        self.ed_quick_search.textChanged.connect(self._on_quick_search_changed)
        h_row.addWidget(self.ed_quick_search)

        self.btn_open_dl_folder = QPushButton("📂 Thư mục tải")
        self.btn_open_dl_folder.setCursor(Qt.PointingHandCursor)
        self.btn_open_dl_folder.setToolTip("Mở ngay thư mục chứa video đang tải / đã tải")
        self.btn_open_dl_folder.clicked.connect(self._open_active_batch_folder)

        self.btn_toggle_view = QPushButton("☰ Dạng bảng")
        self.btn_toggle_view.setCursor(Qt.PointingHandCursor)
        self.btn_toggle_view.setToolTip("Chuyển đổi giữa Lưới Thẻ Ảnh Bìa và Bảng Chi Tiết 8 Cột")
        self.btn_toggle_view.clicked.connect(self._toggle_view_mode)

        self.btn_open_logs = QPushButton("📜 Nhật ký")
        self.btn_open_logs.setCursor(Qt.PointingHandCursor)
        self.btn_open_logs.clicked.connect(self._open_logs_dialog)

        h_row.addWidget(self.btn_open_dl_folder)
        h_row.addWidget(self.btn_toggle_view)
        h_row.addWidget(self.btn_open_logs)
        hv.addLayout(h_row)

        # Row 2: Channel Milestone & Upload Delta Intelligence Strip (Always Clear!)
        self.w_intel_banner = QFrame()
        self.w_intel_banner.setObjectName("IntelBanner")
        ib_l = QHBoxLayout(self.w_intel_banner)
        ib_l.setContentsMargins(11, 7, 11, 7)
        ib_l.setSpacing(14)

        self.lbl_intel_delta = QLabel("🕒 Chưa quét kênh — Chọn kênh bên trái hoặc dán link để đối chiếu tập mới")
        self.lbl_intel_milestone = QLabel("🏁 Các tập đã tải sẽ luôn hiển thị làm cột mốc đối chiếu bên dưới tập mới")
        self.lbl_stats = QLabel("")
        ib_l.addWidget(self.lbl_intel_delta, 3)
        ib_l.addWidget(self.lbl_intel_milestone, 3)
        ib_l.addWidget(self.lbl_stats, 2)
        hv.addWidget(self.w_intel_banner)

        # Row 3: Segmented Filter Pills + Direct 1-Click Bulk Selection Chips
        ctrl_row = QHBoxLayout()
        ctrl_row.setSpacing(5)
        filter_defs = [
            ("all", "Tất cả (0)"),
            ("new", "🆕 Chưa tải (0)"),
            ("since_scan", "✨ Mới đăng (0)"),
            ("downloaded", "⬇ Đã tải (0)"),
            ("dubbed", "🎙 Đã lồng (0)"),
            ("recapped", "🎬 Đã tóm tắt (0)"),
            ("ignored", "⏭ Bỏ qua (0)"),
        ]
        for f_key, f_lbl in filter_defs:
            b_p = QPushButton(f_lbl)
            b_p.setCursor(Qt.PointingHandCursor)
            b_p.setMinimumHeight(27)
            b_p.clicked.connect(lambda _c=False, k=f_key: self._set_track_filter(k))
            self._filter_pills[f_key] = b_p
            ctrl_row.addWidget(b_p)

        ctrl_row.addStretch(1)

        # Direct 1-Click Bulk Selection Buttons (No more hunting inside dropdowns!)
        self.btn_sel_new = QPushButton("☑ Chọn Mới")
        self.btn_sel_new.setMinimumHeight(27)
        self.btn_sel_new.setCursor(Qt.PointingHandCursor)
        self.btn_sel_new.setToolTip("Chỉ tích chọn các video Mới chưa từng tải về máy")
        self.btn_sel_new.clicked.connect(self._select_only_new_items)

        self.btn_sel_milestone = QPushButton("🏁 Chọn tới Mốc tải")
        self.btn_sel_milestone.setMinimumHeight(27)
        self.btn_sel_milestone.setCursor(Qt.PointingHandCursor)
        self.btn_sel_milestone.setToolTip("Tích chọn toàn bộ các video đăng mới nằm phía trên cột mốc video bạn đã tải gần nhất")
        self.btn_sel_milestone.clicked.connect(self._select_above_last_download_milestone)

        self.btn_sel_all = QPushButton("☑ Chọn tất cả")
        self.btn_sel_all.setMinimumHeight(27)
        self.btn_sel_all.setCursor(Qt.PointingHandCursor)
        self.btn_sel_all.setToolTip("Tích chọn toàn bộ video đang hiển thị trên màn hình để tải hàng loạt")
        self.btn_sel_all.clicked.connect(lambda: self._set_all_visible_checked(True))

        self.btn_unsel_all = QPushButton("☐ Bỏ chọn")
        self.btn_unsel_all.setMinimumHeight(27)
        self.btn_unsel_all.setCursor(Qt.PointingHandCursor)
        self.btn_unsel_all.setToolTip("Bỏ tích chọn toàn bộ danh sách")
        self.btn_unsel_all.clicked.connect(lambda: self._set_all_visible_checked(False))

        self.btn_actions_menu = QPushButton("⚡ Đánh dấu ▾")
        self.btn_actions_menu.setMinimumHeight(27)
        self.btn_actions_menu.setCursor(Qt.PointingHandCursor)
        self._build_actions_menu()

        for b_sel in (self.btn_sel_new, self.btn_sel_milestone, self.btn_sel_all, self.btn_unsel_all, self.btn_actions_menu):
            ctrl_row.addWidget(b_sel)
        hv.addLayout(ctrl_row)

        # Row 4: Live Batch Transport Status & Thin Progress Bar
        p_row = QHBoxLayout()
        p_row.setSpacing(8)
        self.lbl_batch_status = QLabel("Sẵn sàng · Nhấp vào kênh đã lưu bên trái hoặc dán link kênh mới để quét & đối chiếu mốc")
        self.lbl_batch_pct = QLabel("")
        p_row.addWidget(self.lbl_batch_status, 1)
        p_row.addWidget(self.lbl_batch_pct)
        hv.addLayout(p_row)

        self.progress_batch = QProgressBar()
        self.progress_batch.setRange(0, 1000)
        self.progress_batch.setValue(0)
        self.progress_batch.setTextVisible(False)
        self.progress_batch.setFixedHeight(5)
        self.progress_batch.setVisible(False)
        hv.addWidget(self.progress_batch)
        rv.addWidget(hdr_card)

        # Dual View Stack: Page 0 = 3-Column Card Grid | Page 1 = 8-Column Matrix Table
        self.view_stack = QStackedWidget()

        self.grid_scroll = QScrollArea()
        self.grid_scroll.setWidgetResizable(True)
        self.grid_scroll.setFrameShape(QFrame.NoFrame)
        self.grid_host = QWidget()
        self.grid_lay = QGridLayout(self.grid_host)
        self.grid_lay.setContentsMargins(2, 2, 6, 8)
        self.grid_lay.setSpacing(10)
        self.grid_lay.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.grid_scroll.setWidget(self.grid_host)
        self.view_stack.addWidget(self.grid_scroll)

        self.list_table = QTableWidget(0, 8)
        self.list_table.setHorizontalHeaderLabels([
            "Chọn", "#", "Tiêu đề video & Cột mốc", "⬇ Trạng thái tải", "🎙 Lồng tiếng", "🎬 Tóm tắt", "✂️ Clip / Đăng", "Thao tác nhanh"
        ])
        self.list_table.verticalHeader().setVisible(False)
        self.list_table.verticalHeader().setDefaultSectionSize(42)
        self.list_table.setAlternatingRowColors(True)
        hdr = self.list_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.Fixed)
        self.list_table.setColumnWidth(0, 46)
        hdr.setSectionResizeMode(1, QHeaderView.Fixed)
        self.list_table.setColumnWidth(1, 38)
        hdr.setSectionResizeMode(2, QHeaderView.Stretch)
        for col_i, w_col in ((3, 174), (4, 116), (5, 112), (6, 114), (7, 166)):
            hdr.setSectionResizeMode(col_i, QHeaderView.Fixed)
            self.list_table.setColumnWidth(col_i, w_col)
        self.view_stack.addWidget(self.list_table)

        rv.addWidget(self.view_stack, 1)
        self.main_splitter.addWidget(right_col)
        self.main_splitter.setStretchFactor(0, 0)
        self.main_splitter.setStretchFactor(1, 1)
        self.main_splitter.setSizes([336, 1020])
        outer.addWidget(self.main_splitter, 1)

        self._switch_source_mode(0)
        self._refresh_saved_channels_list()
        self._rebuild_views()

    def _build_actions_menu(self):
        menu = QMenu(self)
        menu.addAction("☑ Đảo ngược lựa chọn đang hiển thị", self._invert_visible_checked)
        menu.addSeparator()
        menu.addAction("✓ Đánh dấu mục đã chọn là: Đã tải về", lambda: self._manual_mark_selected("downloaded"))
        menu.addAction("🎙 Đánh dấu mục đã chọn là: Đã lồng tiếng", lambda: self._manual_mark_selected("dubbed"))
        menu.addAction("🎬 Đánh dấu mục đã chọn là: Đã tóm tắt / Review", lambda: self._manual_mark_selected("recapped"))
        menu.addAction("⏭ Đánh dấu mục đã chọn là: Bỏ qua vĩnh viễn", lambda: self._manual_mark_selected("ignored"))
        menu.addAction("↺ Đặt lại mục đã chọn thành: Mới chưa tải (cho tải lại)", lambda: self._manual_mark_selected("new"))
        menu.addSeparator()
        menu.addAction("🔁 Tải / chạy lại các mục bị lỗi", lambda: self._start_processing(mode="errors"))
        menu.addAction("⏸ Tạm dừng Hàng Chờ Trung Tâm", self._cancel_processing)
        menu.addAction("🧹 Xóa danh sách trên màn hình", self._clear_all)
        self.btn_actions_menu.setMenu(menu)

    def _toggle_adv_drawer(self):
        self._adv_expanded = not self._adv_expanded
        self.w_adv_drawer.setVisible(self._adv_expanded)
        arrow = "▾" if self._adv_expanded else "▸"
        self.btn_adv_toggle.setText(f"⚙ Cookie, Dịch tiêu đề & Luồng song song {arrow}")

    # ------------------------------------------------------------------ Drag & Drop
    def dragEnterEvent(self, e: QDragEnterEvent):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e: QDropEvent):
        from . import storage_optimizer
        paths = []
        for u in e.mimeData().urls():
            p = u.toLocalFile()
            if os.path.isfile(p) and storage_optimizer.is_valid_scannable_video(p):
                paths.append(p)
            elif os.path.isdir(p):
                for root_d, dirs_d, files in os.walk(p):
                    dirs_d[:] = [sd for sd in dirs_d if not storage_optimizer.is_ignored_walk_dir(sd)]
                    for fn in sorted(files):
                        fp = os.path.join(root_d, fn)
                        if storage_optimizer.is_valid_scannable_video(fp):
                            paths.append(fp)
        if paths:
            self.add_local_paths(paths)

    # ------------------------------------------------------------------ Theme & Filter Styling
    def apply_theme(self, mode: str):
        self._theme_mode = mode
        t = ui_theme.get_tokens(mode)
        self.lbl_list_title.setStyleSheet(
            f"font-size: 14.5px; font-weight: 800; color: {t['text_primary']}; border: none; background: transparent;"
        )
        self.w_intel_banner.setStyleSheet(
            f"QFrame#IntelBanner {{ background: {t['accent_tint']}; border: 1px solid {t['accent_tint_border']}; border-radius: 9px; }}"
        )
        self.lbl_intel_delta.setStyleSheet(
            f"font-size: 11.5px; font-weight: 800; color: {t['accent_tint_text']}; border: none; background: transparent;"
        )
        self.lbl_intel_milestone.setStyleSheet(
            f"font-size: 11.5px; font-weight: 700; color: {t['text_primary']}; border: none; background: transparent;"
        )
        self.lbl_stats.setStyleSheet(
            f"font-size: 11.5px; color: {t['text_secondary']}; font-weight: 700; border: none; background: transparent;"
        )
        self.lbl_batch_status.setStyleSheet(
            f"font-size: 11.5px; color: {t['text_muted']}; border: none; background: transparent;"
        )
        self.lbl_batch_pct.setStyleSheet(
            f"font-size: 12px; font-weight: 700; color: {t['accent_tint_text']}; border: none; background: transparent;"
        )
        self.list_saved_channels.setStyleSheet(
            f"QListWidget {{ background: {t['bg_subtle']}; border: 1px solid {t['border_subtle']}; border-radius: 8px; padding: 4px; font-size: 11.5px; }}"
            f"QListWidget::item {{ padding: 7px 8px; border-radius: 6px; margin-bottom: 3px; }}"
            f"QListWidget::item:selected {{ background: #0d948822; color: {t['text_primary']}; border: 1px solid #0d948866; }}"
            f"QListWidget::item:hover {{ background: {t['bg_surface']}; }}"
        )
        self.btn_scan_channel.setStyleSheet(ui_theme.btn_primary_css(mode, font_px=12.5, pad="6px 12px"))
        self.btn_save_channel.setStyleSheet(ui_theme.btn_tonal_css(mode, font_px=12, pad="6px 10px"))
        self.btn_check_saved.setStyleSheet(ui_theme.btn_tonal_css(mode, font_px=11, pad="3px 9px"))
        self.btn_del_saved_ch.setStyleSheet(ui_theme.btn_subtle_css(mode, font_px=11, pad="3px 6px"))
        self.btn_adv_toggle.setStyleSheet(ui_theme.btn_subtle_css(mode, font_px=11.5, pad="5px 10px"))
        self.btn_add_links.setStyleSheet(ui_theme.btn_tonal_css(mode, font_px=12, pad="6px 10px"))
        self.btn_batch_add.setStyleSheet(ui_theme.btn_tonal_css(mode, font_px=12, pad="7px 10px"))
        self.btn_add_folder.setStyleSheet(ui_theme.btn_subtle_css(mode, font_px=12, pad="7px 10px"))
        self.btn_batch_dl_only.setStyleSheet(ui_theme.btn_primary_css(mode, font_px=13, pad="8px 14px"))
        self.btn_batch_dub_only.setStyleSheet(ui_theme.btn_tonal_css(mode, font_px=12, pad="5px 8px"))
        self.btn_batch_start.setStyleSheet(ui_theme.btn_subtle_css(mode, font_px=12, pad="5px 8px"))
        self.btn_open_dl_folder.setStyleSheet(ui_theme.btn_tonal_css(mode, font_px=11.5, pad="5px 10px"))
        self.btn_toggle_view.setStyleSheet(ui_theme.btn_tonal_css(mode, font_px=11.5, pad="5px 11px"))
        self.btn_open_logs.setStyleSheet(ui_theme.btn_subtle_css(mode, font_px=11.5, pad="5px 9px"))

        chip_css = ui_theme.btn_tonal_css(mode, font_px=11, pad="3px 9px")
        sub_chip_css = ui_theme.btn_subtle_css(mode, font_px=11, pad="3px 9px")
        self.btn_sel_new.setStyleSheet(chip_css)
        self.btn_sel_milestone.setStyleSheet(chip_css)
        self.btn_sel_all.setStyleSheet(sub_chip_css)
        self.btn_unsel_all.setStyleSheet(sub_chip_css)
        self.btn_actions_menu.setStyleSheet(sub_chip_css)

        self._switch_source_mode(self.src_stack.currentIndex())
        self._style_filter_pills()
        for card in self._cards.values():
            card.apply_theme(mode)

    def _style_filter_pills(self):
        t = ui_theme.get_tokens(self._theme_mode)
        for k, btn in self._filter_pills.items():
            if k == self._active_track_filter:
                btn.setStyleSheet(
                    "QPushButton { background: #0d9488; color: #ffffff; border: none; border-radius: 13px; "
                    "padding: 4px 11px; font-size: 11px; font-weight: 700; }"
                )
            else:
                btn.setStyleSheet(
                    f"QPushButton {{ background: {t['bg_subtle']}; color: {t['text_secondary']}; "
                    f"border: 1px solid {t['border_subtle']}; border-radius: 13px; padding: 4px 10px; font-size: 11px; font-weight: 600; }}"
                    f"QPushButton:hover {{ border-color: #0d948888; color: {t['text_primary']}; }}"
                )

    def _set_track_filter(self, key: str):
        self._active_track_filter = key
        self._style_filter_pills()
        self._rebuild_views()

    def _on_quick_search_changed(self, txt: str):
        self._search_query = (txt or "").strip().lower()
        self._rebuild_views()

    def _switch_source_mode(self, idx: int):
        self.src_stack.setCurrentIndex(idx)
        for i, b in enumerate((self.btn_src_channel, self.btn_src_links, self.btn_src_local)):
            if i == idx:
                b.setStyleSheet(ui_theme.btn_tonal_css(self._theme_mode, font_px=11.5, pad="5px 6px"))
            else:
                b.setStyleSheet(ui_theme.btn_subtle_css(self._theme_mode, font_px=11.5, pad="5px 6px"))

    def _toggle_left_panel(self):
        self._left_collapsed = not self._left_collapsed
        self.left_panel.setVisible(not self._left_collapsed)
        self.btn_expand_left.setVisible(self._left_collapsed)

    def _toggle_view_mode(self):
        if self._view_mode == "grid":
            self._view_mode = "list"
            self.view_stack.setCurrentIndex(1)
            self.btn_toggle_view.setText("⊞ Dạng thẻ")
        else:
            self._view_mode = "grid"
            self.view_stack.setCurrentIndex(0)
            self.btn_toggle_view.setText("☰ Dạng bảng")

    # ------------------------------------------------------------------ Saved Channels & Account Sync
    def showEvent(self, event):
        super().showEvent(event)
        cur_uid = channel_tracker.get_active_uid()
        if cur_uid != self._tracked_uid_loaded:
            self._tracked_uid_loaded = cur_uid
            self._refresh_saved_channels_list()

    def _refresh_saved_channels_list(self):
        channels = channel_tracker.list_saved_channels()
        self.lbl_saved_ch.setText(f"📌 Tủ kênh theo dõi ({len(channels)})")
        cur_url = self.ed_channel_url.text().strip()
        cur_ck = channel_tracker.canonicalize_channel_url(cur_url)[0] if cur_url else ""

        self.list_saved_channels.blockSignals(True)
        self.cb_saved_channels.blockSignals(True)
        self.list_saved_channels.clear()
        self.cb_saved_channels.clear()
        self.cb_saved_channels.addItem(f"📌 Tủ kênh ({len(channels)})", None)

        for ch in channels:
            plat = str(ch.get("platform") or "other")
            glyph, _, _ = PLATFORM_LABELS.get(plat, ("🌐", plat, "#0d9488"))
            nm = str(ch.get("name") or ch.get("channel_key") or "Kênh")
            dl_n = int(ch.get("downloaded_count") or 0)
            dub_n = int(ch.get("dubbed_count") or 0)
            rc_n = int(ch.get("recapped_count") or 0)
            new_n = int(ch.get("last_known_new_count") or 0)
            up_prev = int(ch.get("uploaded_since_prev") or 0)
            last_chk = int(ch.get("last_checked_at") or 0)

            badges = []
            if new_n > 0:
                badges.append(f"🆕 {new_n} chưa tải")
            if up_prev > 0:
                badges.append(f"✨ +{up_prev} mới đăng")
            badge_s = f"  [{' · '.join(badges)}]" if badges else ""

            sub_parts = [f"⬇ {dl_n} đã tải"]
            if dub_n > 0:
                sub_parts.append(f"🎙 {dub_n} lồng")
            if rc_n > 0:
                sub_parts.append(f"🎬 {rc_n} tóm tắt")
            if last_chk > 0:
                sub_parts.append(f"🕒 {datetime.datetime.fromtimestamp(last_chk).strftime('%H:%M %d/%m')}")

            row_text = f"{glyph}  {nm}{badge_s}\n    {' · '.join(sub_parts)}"
            lw_it = QListWidgetItem(row_text)
            lw_it.setData(Qt.UserRole, ch)
            lw_it.setToolTip(
                f"{nm}\nLink: {ch.get('url')}\n"
                f"Quét gần nhất: {_fmt_relative_scan_time(last_chk)}\n"
                "Nhấp để quét thông minh từ mốc video tải gần nhất!"
            )
            self.list_saved_channels.addItem(lw_it)
            self.cb_saved_channels.addItem(nm, ch)
            if cur_ck and ch.get("channel_key") == cur_ck:
                self.list_saved_channels.setCurrentItem(lw_it)

        self.list_saved_channels.blockSignals(False)
        self.cb_saved_channels.blockSignals(False)

    def _on_saved_list_clicked(self, item: QListWidgetItem):
        ch = item.data(Qt.UserRole)
        if not isinstance(ch, dict):
            return
        u = str(ch.get("url") or "").strip()
        if not u:
            return
        self.ed_channel_url.setText(u)
        c_dir = str(ch.get("custom_save_dir") or "").strip()
        if c_dir:
            self.ed_batch_out.setText(c_dir)
        self.lbl_list_title.setText(f"📺 {ch.get('name', 'Kênh đã lưu')}")
        self._start_channel_scan()

    def _save_current_channel_to_account(self):
        url = self.ed_channel_url.text().strip()
        if not url:
            QMessageBox.information(self, "Chưa có link kênh", "Hãy dán link kênh cần theo dõi vào ô trên cùng trước.")
            return
        existing = channel_tracker.find_saved_channel_by_url(url)
        det_name = next((x.channel_name for x in self.items if getattr(x, "channel_name", "")), "")
        ck, _clean_u, plat = channel_tracker.canonicalize_channel_url(url)
        plat_lbl = PLATFORM_LABELS.get(plat, ("🌐", plat.title(), "#0d9488"))[1]
        default_nm = (existing or {}).get("name") or det_name or f"{plat_lbl} · {ck.split(':', 1)[-1]}"
        nm, ok = QInputDialog.getText(
            self,
            "⭐ Lưu theo dõi kênh",
            "Tên hiển thị của kênh trong tủ theo dõi tài khoản:",
            text=default_nm,
        )
        if not ok:
            return
        entry = channel_tracker.save_tracked_channel(url, name=nm.strip() or default_nm)
        if self.items:
            st = channel_tracker.annotate_scanned_items(self.items, channel_url=url, detected_channel_name=entry["name"])
            self._last_scan_stats = st
            self._update_intelligence_banner(st)
        self._refresh_saved_channels_list()
        self.lbl_list_title.setText(f"📺 {entry['name']}")
        self.lbl_batch_status.setText(f"⭐ Đã lưu kênh '{entry['name']}' vào tài khoản — mọi mốc tải & quét sẽ tự động ghi nhớ!")

    def _remove_selected_saved_channel(self):
        cur_it = self.list_saved_channels.currentItem()
        ch = cur_it.data(Qt.UserRole) if cur_it is not None else None
        if not isinstance(ch, dict):
            url = self.ed_channel_url.text().strip()
            ch = channel_tracker.find_saved_channel_by_url(url) if url else None
        if not isinstance(ch, dict):
            QMessageBox.information(self, "Chọn kênh", "Hãy chọn một kênh trong '📌 Tủ kênh theo dõi' để bỏ lưu.")
            return
        ans = QMessageBox.question(
            self,
            "Bỏ theo dõi kênh",
            f"Bỏ kênh '{ch.get('name')}' khỏi tủ theo dõi?\n(Lịch sử các video đã tải / lồng / tóm tắt vẫn được giữ nguyên).",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if ans == QMessageBox.Yes:
            channel_tracker.remove_tracked_channel(str(ch.get("channel_key") or ""))
            self._refresh_saved_channels_list()

    def _check_all_saved_channels(self):
        channels = channel_tracker.list_saved_channels()
        if not channels:
            QMessageBox.information(self, "Chưa có kênh theo dõi", "Hãy dán link kênh rồi bấm '⭐ Lưu kênh' trước.")
            return
        if (self._scan_worker and self._scan_worker.isRunning()) or (self._check_saved_worker and self._check_saved_worker.isRunning()):
            return
        self.btn_check_saved.setEnabled(False)
        self.btn_check_saved.setText("⏳ Đang quét...")
        self.progress_batch.setVisible(True)
        self.lbl_batch_status.setText(f"🔄 Đang quét từ mốc tải gần nhất trên {len(channels)} kênh đã lưu...")
        self._check_saved_worker = _CheckSavedChannelsWorker(
            channels=channels,
            cookie_src=str(self.cb_cookie_src.currentData() or "auto"),
            cookie_file=self._custom_cookie_file,
            tr_titles=self.chk_tr_titles.isChecked(),
        )
        self._check_saved_worker.log_sig.connect(self._log)
        self._check_saved_worker.prog_sig.connect(lambda f: self.progress_batch.setValue(int(f * 1000)))
        self._check_saved_worker.done_sig.connect(self._on_check_saved_done)
        self._check_saved_worker.start()

    def _on_check_saved_done(self, combined_items: list, ch_with_new: int, total_new_found: int):
        self.btn_check_saved.setEnabled(True)
        self.btn_check_saved.setText("🔄 Quét tất cả kênh")
        self.progress_batch.setVisible(False)
        self.progress_batch.setValue(0)
        self._refresh_saved_channels_list()
        if not combined_items:
            self.lbl_batch_status.setText("Không thu thập được dữ liệu từ các kênh đã lưu.")
            return

        self.items.clear()
        self.lbl_list_title.setText(f"📺 Tổng hợp {len(channel_tracker.list_saved_channels())} kênh theo dõi (Tập mới + Mốc đã tải)")
        self._active_track_filter = "all"
        self._style_filter_pills()
        self._append_items(combined_items)

        self.lbl_intel_delta.setText(
            f"📈 Kết quả quét toàn tủ: {total_new_found} tập mới chưa tải trên {ch_with_new} kênh"
            if total_new_found > 0
            else "✅ Toàn bộ các kênh theo dõi chưa đăng thêm tập mới nào vượt mốc bạn đã tải"
        )
        self.lbl_intel_milestone.setText(
            "🏁 Đang hiển thị đầy đủ cả tập mới (đã tích ☑) và các tập mốc đã tải (☐) bên dưới để bạn dễ kiểm soát"
        )
        self.lbl_batch_status.setText(
            f"✔ Quét xong: {total_new_found} tập mới chưa tải (trên tổng {len(combined_items)} video đối chiếu)."
        )

    # ------------------------------------------------------------------ Input & Channel Scanning
    def _browse_cookie_file(self):
        p, _ = QFileDialog.getOpenFileName(self, "Chọn file cookies.txt", "", "Cookie (*.txt);;Tất cả (*.*)")
        if p:
            self._custom_cookie_file = p
            self.btn_pick_cookie.setToolTip(f"Đang dùng: {p}")

    def _browse_out_dir(self):
        d = QFileDialog.getExistingDirectory(self, "Chọn thư mục lưu kết quả", self.ed_batch_out.text())
        if d:
            self.ed_batch_out.setText(d)

    def _open_login_browser(self):
        u = self.ed_channel_url.text().strip() or "douyin"
        self.btn_login_browser.setEnabled(False)
        self.btn_login_browser.setText("⏳...")
        self._login_worker = _LoginBrowserWorker(u)
        self._login_worker.log_sig.connect(self._log)
        self._login_worker.done_sig.connect(self._on_login_done)
        self._login_worker.start()

    def _on_login_done(self, ok: bool, msg: str):
        self.btn_login_browser.setEnabled(True)
        self.btn_login_browser.setText("🔐 Đăng nhập")
        QMessageBox.information(self, "Phiên đăng nhập trình duyệt", "Đã lưu phiên Cookie thành công!" if ok else msg)

    def _start_channel_scan(self):
        url = self.ed_channel_url.text().strip()
        if not url:
            QMessageBox.information(self, "Thiếu link kênh", "Vui lòng dán link kênh cần quét vào ô địa chỉ.")
            return
        if self._scan_worker and self._scan_worker.isRunning():
            return
        self._last_scanned_channel_url = url
        scope_val = self.cb_scan_limit.currentData()
        if scope_val is None:
            scope_val = "since_last_dl"
        self.btn_scan_channel.setEnabled(False)
        self.btn_scan_channel.setText("⏳ Đang quét...")
        self.progress_batch.setVisible(True)
        self.progress_batch.setValue(60)
        self.lbl_batch_status.setText("🔍 Đang quét kênh & đối chiếu mốc video tải gần nhất + lượng video mới đăng...")
        self._scan_worker = _ChannelScanWorker(
            url=url,
            scope_val=scope_val,
            sort_by=str(self.cb_scan_sort.currentData() or "newest"),
            cookie_src=str(self.cb_cookie_src.currentData() or "auto"),
            cookie_file=self._custom_cookie_file,
            tr_titles=self.chk_tr_titles.isChecked(),
        )
        self._scan_worker.log_sig.connect(self._log)
        self._scan_worker.prog_sig.connect(lambda f: self.progress_batch.setValue(int(f * 1000)))
        self._scan_worker.done_sig.connect(self._on_scan_done)
        self._scan_worker.start()

    def _update_intelligence_banner(self, stats: dict):
        if not stats:
            return
        prev_ts = int(stats.get("prev_checked_at") or 0)
        up_delta = int(stats.get("uploaded_since_last_scan") or 0)
        above_dl = int(stats.get("new_above_last_dl") or 0)
        ms_title = str(stats.get("milestone_title") or "").strip()
        first_dl_idx = int(stats.get("first_dl_index", -1))

        if prev_ts > 0:
            rel_s = _fmt_relative_scan_time(prev_ts)
            if up_delta > 0:
                self.lbl_intel_delta.setText(f"📈 Từ lần quét trước ({rel_s}): Kênh đã đăng thêm +{up_delta} video mới!")
            else:
                self.lbl_intel_delta.setText(f"🕒 Quét trước: {rel_s} · Chưa có thêm video mới đăng sau lần quét đó")
        else:
            self.lbl_intel_delta.setText("🕒 Lần quét đầu tiên của kênh này — Đã tự động đặt mốc theo dõi thời gian thực")

        if first_dl_idx >= 0:
            short_ms = (ms_title[:34] + "…") if len(ms_title) > 35 else ms_title
            if above_dl > 0:
                self.lbl_intel_milestone.setText(f"🏁 Có {above_dl} video mới tính từ mốc tải gần nhất (“{short_ms}”)")
            else:
                self.lbl_intel_milestone.setText(f"🏁 Đã tải kịp tới video mới nhất của kênh (Mốc: “{short_ms}”)")
        else:
            n_new = int(stats.get("new") or 0)
            self.lbl_intel_milestone.setText(f"🆕 Chưa có video nào từng tải trong phạm vi quét này ({n_new} tập mới sẵn sàng tải)")

    def _on_scan_done(self, new_items: list, stats: dict, err: str):
        self.btn_scan_channel.setEnabled(True)
        self.btn_scan_channel.setText("🔍 Quét & Đối chiếu mốc")
        self.progress_batch.setVisible(False)
        self.progress_batch.setValue(0)
        if err and not new_items:
            self.lbl_batch_status.setText(f"⚠ {err[:95]}")
            QMessageBox.warning(self, "Chưa quét được kênh", err)
            return
        if not new_items:
            self.lbl_batch_status.setText("Không tìm thấy video nào trên đường dẫn này.")
            return

        self.items.clear()
        self._last_scan_stats = dict(stats or {})
        self._active_track_filter = "all"
        self._style_filter_pills()
        saved_ch = channel_tracker.find_saved_channel_by_url(self._last_scanned_channel_url)
        det_nm = next((x.channel_name for x in new_items if getattr(x, "channel_name", "")), "")
        if saved_ch:
            self.lbl_list_title.setText(f"📺 {saved_ch['name']}")
        elif det_nm:
            self.lbl_list_title.setText(f"📺 {det_nm}")
        else:
            self.lbl_list_title.setText("📺 Kết quả quét kênh & đối chiếu cột mốc")

        self._append_items(new_items)
        self._update_intelligence_banner(self._last_scan_stats)
        self._refresh_saved_channels_list()

        n_new = sum(1 for x in new_items if self._item_matches_filter(x, "new"))
        n_dl = sum(1 for x in new_items if self._item_matches_filter(x, "downloaded"))
        up_delta = int(self._last_scan_stats.get("uploaded_since_last_scan") or 0)
        tip = "" if saved_ch else "  ·  💡 Bấm '⭐ Lưu kênh' để ghim vào tủ theo dõi!"
        self.lbl_batch_status.setText(
            f"✔ Hiển thị đầy đủ {len(new_items)} video: 🆕 {n_new} tập mới (đã tích sẵn ☑) + ✓ {n_dl} tập đã tải (làm mốc đối chiếu)"
            + (f" · ✨ +{up_delta} đăng mới từ lần quét trước" if up_delta > 0 else "")
            + tip
        )

    def _add_pasted_links(self):
        raw = self.txt_multi_links.toPlainText().strip()
        items = channel_scanner.build_link_items(raw, translate_titles=self.chk_tr_titles.isChecked())
        if not items:
            QMessageBox.information(self, "Chưa có link", "Hãy dán ít nhất 1 đường dẫn http:// hoặc https://")
            return
        channel_tracker.annotate_scanned_items(items)
        self._append_items(items)
        self.txt_multi_links.clear()

    def add_local_files_dialog(self):
        files, _ = QFileDialog.getOpenFileNames(
            self, "Chọn nhiều video trên máy", self.ed_batch_out.text(),
            "Video (*.mp4 *.mkv *.mov *.avi *.webm *.flv *.m4v *.ts);;Tất cả (*.*)"
        )
        if files:
            self.add_local_paths(files)

    def add_local_folder_dialog(self):
        from . import storage_optimizer
        d = QFileDialog.getExistingDirectory(self, "Chọn thư mục chứa video", self.ed_batch_out.text())
        if not d:
            return
        paths: list[str] = []
        for root_d, dirs_d, files in os.walk(d):
            dirs_d[:] = [sd for sd in dirs_d if not storage_optimizer.is_ignored_walk_dir(sd)]
            for fn in sorted(files):
                fp = os.path.join(root_d, fn)
                if storage_optimizer.is_valid_scannable_video(fp):
                    paths.append(fp)
        if paths:
            self.add_local_paths(paths)

    def add_local_paths(self, paths: list[str]):
        new_items = channel_scanner.build_local_items(paths, fast_cached_only=True)
        if new_items:
            channel_tracker.annotate_scanned_items(new_items)
            self._append_items(new_items)
            unprobed = [(it.item_id, it.local_path) for it in new_items if it.duration_sec <= 0.0 and it.local_path]
            if unprobed:
                self._dur_probe_worker = _LocalDurationProbeWorker(unprobed)
                self._dur_probe_worker.dur_ready.connect(self._on_local_dur_ready)
                self._dur_probe_worker.start()

    def _on_local_dur_ready(self, item_id: str, dur_sec: float):
        for it in self.items:
            if it.item_id == item_id:
                it.duration_sec = dur_sec
                card = self._cards.get(item_id)
                if card is not None and hasattr(card, "lbl_meta"):
                    card.lbl_meta.setText(format_duration_mmss(dur_sec))
                row_idx = self._row_map.get(item_id)
                if row_idx is not None:
                    t_it = self.list_table.item(row_idx, 2)
                    if t_it is not None:
                        glyph, _, _ = PLATFORM_LABELS.get(it.platform, ("🌐", it.platform, "#0d9488"))
                        t_it.setText(f"{glyph} {it.title_vi or it.title_orig} [{format_duration_mmss(dur_sec)}]")
                break
        self._update_cta_counts()

    def _append_items(self, new_items: list[ChannelVideoItem]):
        existing = {it.item_id for it in self.items}
        added = []
        for it in new_items:
            if it.item_id not in existing:
                self.items.append(it)
                existing.add(it.item_id)
                added.append(it)
        if not added:
            return
        self._rebuild_views()
        pairs = [(it.item_id, it.thumbnail_url) for it in added if it.thumbnail_url]
        if pairs:
            self._thumb_worker = _ThumbLoaderWorker(pairs)
            self._thumb_worker.thumb_ready.connect(self._on_thumb_ready)
            self._thumb_worker.start()

    def _on_thumb_ready(self, item_id: str, jpg_path: str):
        for it in self.items:
            if it.item_id == item_id:
                it.thumbnail_path = jpg_path
                break
        card = self._cards.get(item_id)
        if card is not None:
            card.set_thumbnail(jpg_path)

    # ------------------------------------------------------------------ Filtering & 1-Click Bulk Selection
    def _item_matches_filter(self, it: ChannelVideoItem, flt: str) -> bool:
        if flt == "all":
            return True
        acts = set(getattr(it, "done_actions", []) or [])
        if it.dl_state == "done":
            acts.add("downloaded")
        if it.dub_state == "done":
            acts.add("dubbed")
        if flt == "new":
            return (not acts) and getattr(it, "track_status", "new") == "new"
        if flt == "since_scan":
            return bool(getattr(it, "is_new_since_last_scan", False))
        if flt == "ignored":
            return "ignored" in acts
        if flt == "downloaded":
            return ("downloaded" in acts or bool(acts - {"ignored"})) and "ignored" not in acts
        if flt == "dubbed":
            return "dubbed" in acts
        if flt == "recapped":
            return "recapped" in acts
        return True

    def _filtered_items(self) -> list[ChannelVideoItem]:
        flt = self._active_track_filter or "all"
        q = self._search_query
        out: list[ChannelVideoItem] = []
        for it in self.items:
            if not self._item_matches_filter(it, flt):
                continue
            if q:
                hay = f"{it.title_vi} {it.title_orig} {it.item_id} {it.url} {it.channel_name}".lower()
                if q not in hay:
                    continue
            out.append(it)
        return out

    def _sync_all_checkbox_widgets(self):
        for it in self.items:
            card = self._cards.get(it.item_id)
            if card is not None and card.chk.isChecked() != bool(it.checked):
                card.chk.blockSignals(True)
                card.chk.setChecked(bool(it.checked))
                card.chk.blockSignals(False)
            t_chk = self._table_chks.get(it.item_id)
            if t_chk is not None and t_chk.isChecked() != bool(it.checked):
                t_chk.blockSignals(True)
                t_chk.setChecked(bool(it.checked))
                t_chk.blockSignals(False)
        self._update_cta_counts()

    def _select_only_new_items(self):
        for it in self.items:
            it.checked = self._item_matches_filter(it, "new")
        self._sync_all_checkbox_widgets()

    def _select_above_last_download_milestone(self):
        """Tick every video positioned above the topmost already-downloaded milestone video!"""
        hit_milestone = False
        ticked = 0
        for it in self.items:
            if getattr(it, "is_last_dl_milestone", False) or self._item_matches_filter(it, "downloaded"):
                hit_milestone = True
            should_tick = (not hit_milestone) and (not self._item_matches_filter(it, "ignored"))
            it.checked = should_tick
            if should_tick:
                ticked += 1
        self._sync_all_checkbox_widgets()
        self.lbl_batch_status.setText(f"🏁 Đã tích chọn {ticked} video đăng mới nằm phía trên cột mốc video đã tải gần nhất.")

    def _set_all_visible_checked(self, checked: bool):
        vis_ids = {it.item_id for it in self._filtered_items()}
        for it in self.items:
            if it.item_id in vis_ids:
                it.checked = bool(checked)
        self._sync_all_checkbox_widgets()

    def _invert_visible_checked(self):
        vis_ids = {it.item_id for it in self._filtered_items()}
        for it in self.items:
            if it.item_id in vis_ids:
                it.checked = not bool(it.checked)
        self._sync_all_checkbox_widgets()

    def _manual_mark_selected(self, target_status: str):
        picked = [it for it in self.items if it.checked]
        if not picked:
            cur_r = self.list_table.currentRow()
            vis = self._filtered_items()
            if self._view_mode == "list" and 0 <= cur_r < len(vis):
                picked = [vis[cur_r]]
        if not picked:
            QMessageBox.information(self, "Chưa chọn video", "Hãy tích chọn ít nhất 1 video trước khi đánh dấu trạng thái.")
            return
        channel_tracker.record_bulk_video_status(picked, status=target_status, channel_url=self._last_scanned_channel_url)
        st = channel_tracker.annotate_scanned_items(self.items, channel_url=self._last_scanned_channel_url)
        self._last_scan_stats = st
        self._update_intelligence_banner(st)
        if target_status == "new":
            for it in picked:
                it.checked = True
                if not (it.local_path and os.path.isfile(it.local_path)):
                    it.dl_state = "pending"
                    it.dl_pct = 0
        self._refresh_saved_channels_list()
        self._rebuild_views()

    # ------------------------------------------------------------------ Rebuild Clean Cards & Matrix Table
    def _rebuild_views(self):
        self.setUpdatesEnabled(False)
        try:
            self._rebuild_views_inner()
        finally:
            self.setUpdatesEnabled(True)

    def _rebuild_views_inner(self):
        while self.grid_lay.count():
            child = self.grid_lay.takeAt(0)
            w_old = child.widget()
            if w_old is not None:
                w_old.hide()
                w_old.setParent(None)
                w_old.deleteLater()
        self._cards.clear()
        self._row_map.clear()
        self._table_chks.clear()

        vis_items = self._filtered_items()
        if not vis_items:
            empty_msg = (
                "Không có video nào khớp với bộ lọc / từ khóa tìm kiếm hiện tại.\n"
                "👉 Hãy xóa ô tìm kiếm hoặc bấm viên thuốc 'Tất cả' để hiển thị toàn bộ danh sách."
                if self.items
                else (
                    "📺 Chưa có danh sách video trên màn hình\n\n"
                    "• Nhấp vào kênh bất kỳ trong '📌 Tủ kênh theo dõi' bên trái, hoặc dán link kênh mới rồi bấm '🔍 Quét & Đối chiếu mốc'.\n"
                    "• Hệ thống mặc định quét thông minh '🎯 Từ video tải gần nhất' — giữ nguyên các tập đã tải phía dưới làm cột mốc\n"
                    "  và tự tích sẵn (☑) các tập mới đăng ở phía trên để bạn bấm 1 chạm tải trọn bộ!"
                )
            )
            empty = QLabel(empty_msg)
            empty.setAlignment(Qt.AlignCenter)
            empty.setWordWrap(True)
            empty.setMinimumHeight(250)
            t = ui_theme.get_tokens(self._theme_mode)
            empty.setStyleSheet(f"color: {t['text_muted']}; font-size: 13px; padding: 36px; border: none; background: transparent;")
            self.grid_lay.addWidget(empty, 0, 0, 1, 3)
            self.list_table.setRowCount(0)
            self._update_stats()
            return

        cols = 3
        self.list_table.setRowCount(len(vis_items))
        for idx, it in enumerate(vis_items):
            card = BatchVideoCard(idx + 1, it, theme_mode=self._theme_mode)
            card.checked_changed.connect(self._on_item_checked)
            card.play_requested.connect(self._play_video_modal)
            card.folder_requested.connect(video_player.open_in_folder)
            card.edit_requested.connect(self._send_item_to_tab1)
            card.recap_requested.connect(self.send_to_recap.emit)
            card.download_requested.connect(self._download_single_item_by_id)
            self._cards[it.item_id] = card
            self.grid_lay.addWidget(card, idx // cols, idx % cols)

            self._row_map[it.item_id] = idx
            self._populate_matrix_row(idx, it)

        for c in range(cols):
            self.grid_lay.setColumnStretch(c, 1)
        self._update_stats()

    def _make_status_table_item(self, text: str, fg_hex: str, bold: bool = True, tip: str = "") -> QTableWidgetItem:
        it_w = QTableWidgetItem(text)
        it_w.setTextAlignment(Qt.AlignCenter)
        it_w.setForeground(QColor(fg_hex))
        if bold:
            f = QFont("Segoe UI", 9)
            f.setBold(True)
            it_w.setFont(f)
        if tip:
            it_w.setToolTip(tip)
        return it_w

    def _populate_matrix_row(self, row: int, it: ChannelVideoItem):
        acts = set(getattr(it, "done_actions", []) or [])
        if it.dl_state == "done":
            acts.add("downloaded")
        if it.dub_state == "done":
            acts.add("dubbed")
        has_local = bool(it.local_path and os.path.isfile(it.local_path))
        has_dub = bool(it.dubbed_path and os.path.isfile(it.dubbed_path))
        has_recap = bool(it.recap_path and os.path.isfile(it.recap_path))

        chk_w = QWidget()
        chk_l = QHBoxLayout(chk_w)
        chk_l.setContentsMargins(13, 0, 0, 0)
        chk_b = QCheckBox()
        chk_b.setCursor(Qt.PointingHandCursor)
        chk_b.setChecked(bool(it.checked))
        chk_b.toggled.connect(lambda v, iid=it.item_id: self._on_item_checked(iid, v))
        self._table_chks[it.item_id] = chk_b
        chk_l.addWidget(chk_b)
        self.list_table.setCellWidget(row, 0, chk_w)

        num_it = QTableWidgetItem(str(row + 1))
        num_it.setTextAlignment(Qt.AlignCenter)
        self.list_table.setItem(row, 1, num_it)

        glyph, _pname, _ = PLATFORM_LABELS.get(it.platform, ("🌐", it.platform, "#0d9488"))
        dur_s = f" [{format_duration_mmss(it.duration_sec)}]" if it.duration_sec > 0 else ""
        ms_tag = "🏁 [MỐC TẢI GẦN NHẤT] " if getattr(it, "is_last_dl_milestone", False) else (
            "✨ [MỚI ĐĂNG] " if getattr(it, "is_new_since_last_scan", False) else ""
        )
        t_item = QTableWidgetItem(f"{ms_tag}{glyph} {it.title_vi or it.title_orig}{dur_s}")
        if getattr(it, "is_last_dl_milestone", False):
            t_item.setForeground(QColor("#d97706"))
        t_item.setToolTip(f"{getattr(it, 'track_note', '')}\nGốc: {it.title_orig}\nLink: {it.url}")
        self.list_table.setItem(row, 2, t_item)

        if it.dl_state == "downloading":
            det_s = getattr(it, "dl_detail", "") or f"{it.dl_pct}%"
            dl_cell = self._make_status_table_item(f"⬇ {det_s}", "#0284c7")
        elif it.dl_state == "queued":
            dl_cell = self._make_status_table_item("⏳ Chờ tải", "#d97706")
        elif it.dl_state == "error":
            dl_cell = self._make_status_table_item("❌ Lỗi tải", "#dc2626", tip=it.error_msg)
        elif "ignored" in acts and len(acts) == 1:
            dl_cell = self._make_status_table_item("⏭ Đã bỏ qua", "#71717a", bold=False)
        elif "downloaded" in acts or has_local:
            lbl_dl = "🏁 Mốc đã tải" if getattr(it, "is_last_dl_milestone", False) else (
                "✔ Đã tải (còn tệp)" if has_local else "✔ Đã tải (đã dọn)"
            )
            dl_cell = self._make_status_table_item(
                lbl_dl,
                "#d97706" if getattr(it, "is_last_dl_milestone", False) else ("#2563eb" if has_local else "#64748b"),
                tip=it.local_path or "Tệp gốc đã dọn ổ cứng nhưng lịch sử cột mốc tải vẫn được bảo toàn",
            )
        else:
            dl_cell = self._make_status_table_item("🆕 Chưa tải", "#0d9488")
        self.list_table.setItem(row, 3, dl_cell)

        if it.dub_state == "dubbing":
            dub_cell = self._make_status_table_item(f"🎙 Đang lồng {it.dub_pct}%", "#0d9488")
        elif "dubbed" in acts or has_dub:
            dub_cell = self._make_status_table_item("✔ Đã lồng", "#059669", tip=it.dubbed_path)
        else:
            dub_cell = self._make_status_table_item("—", "#94a3b8", bold=False)
        self.list_table.setItem(row, 4, dub_cell)

        if "recapped" in acts or has_recap:
            rc_cell = self._make_status_table_item("✔ Đã tóm tắt", "#7c3aed", tip=it.recap_path)
        else:
            rc_cell = self._make_status_table_item("—", "#94a3b8", bold=False)
        self.list_table.setItem(row, 5, rc_cell)

        if "posted" in acts:
            cp_cell = self._make_status_table_item("🚀 Đã đăng", "#d97706", tip=it.post_url)
        elif "clipped" in acts:
            cp_cell = self._make_status_table_item("✂️ Đã cắt", "#d97706", tip=it.clip_path)
        else:
            cp_cell = self._make_status_table_item("—", "#94a3b8", bold=False)
        self.list_table.setItem(row, 6, cp_cell)

        act_w = QWidget()
        act_h = QHBoxLayout(act_w)
        act_h.setContentsMargins(4, 2, 4, 2)
        act_h.setSpacing(4)
        best_p = next((p for p in (it.dubbed_path, it.recap_path, it.clip_path, it.local_path) if p and os.path.isfile(p)), "")
        b_dl_now = QPushButton("⬇")
        b_dl_now.setFixedSize(26, 24)
        b_dl_now.setEnabled(bool(it.url and it.dl_state not in ("downloading", "queued")))
        b_dl_now.setToolTip("Tải ngay video này về máy")
        b_dl_now.clicked.connect(lambda _c=False, iid=it.item_id: self._download_single_item_by_id(iid))

        b_play = QPushButton("▶")
        b_play.setFixedSize(26, 24)
        b_play.setEnabled(bool(best_p))
        b_play.setToolTip("Xem video trên máy")
        b_play.clicked.connect(lambda _c=False, p=best_p: self._play_video_modal(p))

        b_dub = QPushButton("🎙")
        b_dub.setFixedSize(26, 24)
        b_dub.setEnabled(has_local)
        b_dub.setToolTip("Đưa sang bàn Dịch & Lồng Tiếng")
        b_dub.clicked.connect(lambda _c=False, p=it.local_path: self._send_item_to_tab1(p))

        b_rc = QPushButton("🎬")
        b_rc.setFixedSize(26, 24)
        b_rc.setEnabled(bool(has_local or it.url))
        b_rc.setToolTip("Đưa sang công cụ Tóm Tắt / Review Phim AI")
        b_rc.clicked.connect(lambda _c=False, s=(it.local_path if has_local else it.url): self.send_to_recap.emit(s))

        b_dir = QPushButton("📂")
        b_dir.setFixedSize(26, 24)
        b_dir.setEnabled(bool(best_p))
        b_dir.setToolTip("Mở thư mục chứa tệp")
        b_dir.clicked.connect(lambda _c=False, p=best_p: video_player.open_in_folder(p))

        for b_x in (b_dl_now, b_play, b_dub, b_rc, b_dir):
            b_x.setCursor(Qt.PointingHandCursor)
            act_h.addWidget(b_x)
        self.list_table.setCellWidget(row, 7, act_w)

    def _on_item_checked(self, item_id: str, checked: bool):
        for it in self.items:
            if it.item_id == item_id:
                it.checked = bool(checked)
                break
        card = self._cards.get(item_id)
        if card and card.chk.isChecked() != bool(checked):
            card.chk.blockSignals(True)
            card.chk.setChecked(bool(checked))
            card.chk.blockSignals(False)
        t_chk = self._table_chks.get(item_id)
        if t_chk and t_chk.isChecked() != bool(checked):
            t_chk.blockSignals(True)
            t_chk.setChecked(bool(checked))
            t_chk.blockSignals(False)
        self._update_cta_counts()

    def _clear_all(self):
        if self._run_worker and self._run_worker.isRunning():
            return
        self.items.clear()
        self._rebuild_views()

    def _update_cta_counts(self):
        sel_items = [x for x in self.items if x.checked]
        n_sel = len(sel_items)
        tot_dur = sum(float(x.duration_sec or 0.0) for x in sel_items)
        dur_tag = f" · {_fmt_total_hours_mins(tot_dur)}" if tot_dur > 0 else ""
        if n_sel > 0:
            self.btn_batch_dl_only.setText(f"⬇ Tải ngay {n_sel} video đang chọn{dur_tag}")
        else:
            self.btn_batch_dl_only.setText("⬇ Tải các video đã tích chọn")

    def _update_stats(self):
        tot = len(self.items)
        n_new = sum(1 for x in self.items if self._item_matches_filter(x, "new"))
        n_since = sum(1 for x in self.items if self._item_matches_filter(x, "since_scan"))
        n_dl = sum(1 for x in self.items if self._item_matches_filter(x, "downloaded"))
        n_dub = sum(1 for x in self.items if self._item_matches_filter(x, "dubbed"))
        n_rc = sum(1 for x in self.items if self._item_matches_filter(x, "recapped"))
        n_ign = sum(1 for x in self.items if self._item_matches_filter(x, "ignored"))

        self.lbl_stats.setText(f"📊 Tổng {tot} · 🆕 {n_new} mới · ✓ {n_dl} đã tải")
        pill_texts = {
            "all": f"Tất cả ({tot})",
            "new": f"🆕 Chưa tải ({n_new})",
            "since_scan": f"✨ Mới đăng ({n_since})",
            "downloaded": f"⬇ Đã tải ({n_dl})",
            "dubbed": f"🎙 Đã lồng ({n_dub})",
            "recapped": f"🎬 Đã tóm tắt ({n_rc})",
            "ignored": f"⏭ Bỏ qua ({n_ign})",
        }
        for k, txt in pill_texts.items():
            if k in self._filter_pills:
                self._filter_pills[k].setText(txt)
        self._update_cta_counts()

    # ------------------------------------------------------------------ Execution & Atomic Bulk Queue Dispatch
    def _open_active_batch_folder(self):
        target_d = self._active_dl_dir or self.ed_batch_out.text().strip()
        if not target_d:
            target_d = str(Path.home() / "Downloads" / "VideoDubber_Batch")
        os.makedirs(target_d, exist_ok=True)
        video_player.open_in_folder(target_d)

    def _download_single_item_by_id(self, item_id: str):
        hit = next((x for x in self.items if x.item_id == item_id), None)
        if not hit or hit.dl_state in ("downloading", "queued"):
            return
        settings = self._get_settings()
        force_ids = {hit.item_id} if (hit.local_path and os.path.isfile(hit.local_path)) else set()
        qm = encoder_queue.get_queue_manager()
        if qm is not None:
            self._enqueue_targets_to_central_queue([hit], settings, "download_only", force_redownload_ids=force_ids)
            return
        hit.checked = True
        self._start_processing(mode="selected", run_stage="download_only")

    def _send_item_to_tab1(self, path: str):
        if path and os.path.isfile(path):
            self.send_to_dubber.emit(path, False)

    def _start_processing(self, mode: str = "selected", run_stage: str = "download_only"):
        if self._run_worker and self._run_worker.isRunning():
            return
        if not self.items:
            QMessageBox.information(self, "Chưa có video", "Hãy chọn kênh bên trái để quét hoặc dán link video trước.")
            return

        force_redownload_ids: set[str] = set()

        if mode == "errors":
            targets = [x for x in self.items if x.dl_state == "error" or x.dub_state == "error"]
            if not targets:
                QMessageBox.information(self, "Không có mục lỗi", "Hiện không có video nào bị lỗi để chạy lại.")
                return
        elif run_stage == "download_only":
            checked_items = [x for x in self.items if x.checked and x.dl_state not in ("downloading", "queued")]
            if not checked_items:
                if any(x.checked and x.dl_state in ("downloading", "queued") for x in self.items):
                    QMessageBox.information(self, "Đang trong Hàng Chờ", "Các video bạn chọn đã được xếp vào Hàng Chờ và đang tải!")
                else:
                    QMessageBox.information(
                        self,
                        "Chưa tích chọn video",
                        "Hiện chưa có video nào được tích chọn.\n\n"
                        "👉 Bấm '☑ Chọn Mới', '🏁 Chọn tới Mốc tải', hoặc '☑ Chọn tất cả' ở thanh công cụ phía trên rồi bấm Tải!",
                    )
                return

            need_fresh = [x for x in checked_items if not (x.local_path and os.path.isfile(x.local_path))]
            already_on_disk = [x for x in checked_items if (x.local_path and os.path.isfile(x.local_path))]

            if already_on_disk and need_fresh:
                # User bulk-selected ALL items (both new & already-downloaded): ask clearly so neither gets dropped silently!
                ans = QMessageBox.question(
                    self,
                    "Tùy chọn tải hàng loạt",
                    f"Bạn đang tích chọn tổng cộng {len(checked_items)} video:\n"
                    f"• 🆕 {len(need_fresh)} video chưa có tệp trên máy\n"
                    f"• ✓ {len(already_on_disk)} video đã tải sẵn trên ổ đĩa\n\n"
                    "Bấm [Yes] để TẢI TẤT CẢ (tải mới cả các video đã có).\n"
                    "Bấm [No] để CHỈ TẢI {0} VIDEO CHƯA CÓ (nhanh & tiết kiệm dung lượng).".format(len(need_fresh)),
                    QMessageBox.Yes | QMessageBox.No | QMessageBox.Cancel,
                    QMessageBox.No,
                )
                if ans == QMessageBox.Cancel:
                    return
                if ans == QMessageBox.Yes:
                    targets = checked_items
                    force_redownload_ids = {x.item_id for x in already_on_disk}
                else:
                    targets = need_fresh
            elif already_on_disk and not need_fresh:
                ans = QMessageBox.question(
                    self,
                    "Tải lại các video đã có?",
                    f"Cả {len(already_on_disk)} video đang chọn đều đã có tệp trên máy.\nBạn có muốn tải lại toàn bộ {len(already_on_disk)} video này không?",
                    QMessageBox.Yes | QMessageBox.No,
                    QMessageBox.Yes,
                )
                if ans != QMessageBox.Yes:
                    return
                targets = already_on_disk
                force_redownload_ids = {x.item_id for x in already_on_disk}
            else:
                targets = need_fresh
        elif run_stage == "dub_only":
            checked_items = [x for x in self.items if x.checked and x.local_path and os.path.isfile(x.local_path)]
            targets = checked_items or [
                x for x in self.items
                if x.local_path and os.path.isfile(x.local_path) and "dubbed" not in getattr(x, "done_actions", [])
            ]
            if not targets:
                QMessageBox.information(self, "Chưa có tệp chờ lồng", "Hãy tải video về máy trước hoặc tích chọn video đã tải để lồng tiếng.")
                return
        else:
            targets = [x for x in self.items if x.checked]
            if not targets:
                QMessageBox.information(self, "Chưa tích chọn video", "Hãy tích chọn ít nhất 1 video trước khi chạy.")
                return

        settings = self._get_settings()
        qm = encoder_queue.get_queue_manager()
        if qm is not None:
            self._enqueue_targets_to_central_queue(targets, settings, run_stage, force_redownload_ids=force_redownload_ids)
            return

        self._run_worker = _ProducerConsumerWorker(
            items=targets,
            settings=settings,
            out_dir=self.ed_batch_out.text().strip(),
            save_mode=str(self.cb_save_mode.currentData() or "channel_folder"),
            dl_threads=int(self.sp_dl_threads.value()),
            dub_threads=int(self.sp_dub_threads.value()),
            cookie_src=str(self.cb_cookie_src.currentData() or "auto"),
            cookie_file=self._custom_cookie_file,
            run_stage=run_stage,
            force_redownload_ids=force_redownload_ids,
        )
        self._run_worker.log_sig.connect(self._log)
        self._run_worker.item_dl_sig.connect(self._on_item_dl)
        self._run_worker.item_dub_sig.connect(self._on_item_dub)
        self._run_worker.overall_sig.connect(self._on_overall)
        self._run_worker.done_sig.connect(self._on_run_done)
        self._run_worker.start()

    def _enqueue_targets_to_central_queue(
        self,
        targets: list[ChannelVideoItem],
        settings: Settings,
        run_stage: str,
        force_redownload_ids: Optional[set[str]] = None,
    ):
        settings_snap = copy.deepcopy(settings)
        out_dir = self.ed_batch_out.text().strip()
        save_mode = str(self.cb_save_mode.currentData() or "channel_folder")
        cookie_src = str(self.cb_cookie_src.currentData() or "auto")
        cookie_file = self._custom_cookie_file
        force_set = set(force_redownload_ids or set())

        ch_lbl = next((x.channel_name for x in targets if getattr(x, "channel_name", "")), "") or self.lbl_list_title.text()
        dl_dir, dub_dir = _resolve_clean_batch_output_dirs(out_dir, save_mode, run_stage, channel_label=ch_lbl)
        self._active_dl_dir = dl_dir
        dest_target = dl_dir if run_stage == "download_only" else dub_dir

        total = len(targets)
        self.setUpdatesEnabled(False)
        try:
            for t_init in targets:
                is_forced = t_init.item_id in force_set
                if run_stage in ("download_only", "both") and (is_forced or not (t_init.local_path and os.path.isfile(t_init.local_path))):
                    t_init.dl_detail = "Đang xếp hàng..."
                    t_init.error_msg = ""
                    self._on_item_dl(t_init.item_id, "queued", 0, "", "")
        finally:
            self.setUpdatesEnabled(True)

        self._on_overall(0.02, f"⬇ Đã xếp hàng {total} video ➔ Lưu tại: {dl_dir}")
        tracker = {"done": 0}
        stage_bands = {
            pipeline.STAGE_SEPARATE: (0.04, 0.18),
            pipeline.STAGE_ASR: (0.18, 0.35),
            pipeline.STAGE_DIARIZE: (0.35, 0.43),
            pipeline.STAGE_TRANSLATE: (0.43, 0.52),
            pipeline.STAGE_TTS: (0.52, 0.74),
            pipeline.STAGE_MIX: (0.74, 0.80),
            pipeline.STAGE_OCR: (0.80, 0.88),
            pipeline.STAGE_RENDER: (0.88, 0.99),
        }

        cat_lbl = (
            "📺 Tải Kênh Hàng Loạt" if run_stage == "download_only"
            else ("🎙 Lồng Kênh Hàng Loạt" if run_stage == "dub_only" else "📺 Tải & Lồng Hàng Loạt")
        )
        tts_lbl = "OmniVoice AI" if settings_snap.tts_engine == "omnivoice" else "Edge Neural"

        batch_specs: list[dict] = []
        for idx, it in enumerate(targets, 1):
            title_lbl = (it.title_vi or it.title_orig or f"Video #{idx}").strip()
            preset_txt = (
                f"Tải video ({it.platform}) ➔ {Path(dl_dir).name}"
                if run_stage == "download_only"
                else f"{settings_snap.source_lang}→{settings_snap.target_lang} · {tts_lbl}"
            )
            force_this = it.item_id in force_set

            def _make_item_callbacks(item_ref: ChannelVideoItem, item_idx: int, item_title: str, force_dl: bool):
                def _runner(log_cb, prog_cb, cancel_cb):
                    p_local = item_ref.local_path
                    need_dl = run_stage in ("download_only", "both") and (
                        force_dl
                        or not (
                            item_ref.source_type == "local"
                            or (p_local and os.path.isfile(p_local) and os.path.getsize(p_local) > 4096)
                        )
                    )
                    if need_dl:
                        log_cb(f"[{item_idx}/{total}] ⬇ Đang tải ({item_ref.platform}): {item_title[:58]}")
                        p_local = channel_scanner.download_video_for_batch(
                            item_ref,
                            dl_dir,
                            cookie_source=cookie_src,
                            cookie_file=cookie_file,
                            force_redownload=force_dl,
                            log=log_cb,
                            progress_cb=lambda pct: prog_cb(
                                "⬇ Tải video",
                                (float(pct) / 100.0) * (1.0 if run_stage == "download_only" else 0.16),
                            ),
                            cancelled=cancel_cb,
                        )
                        item_ref.local_path = p_local

                    if run_stage == "download_only":
                        return {"status": "dl_only", "local_path": p_local, "dubbed_path": "", "output": p_local}

                    if not p_local or not os.path.isfile(p_local):
                        raise FileNotFoundError("Không tìm thấy tệp video đã tải để lồng tiếng.")

                    dl_offset = 0.16 if run_stage == "both" else 0.0
                    dub_span = 1.0 - dl_offset

                    def _stage_prog(st_name: str, frac: float):
                        lo, hi = stage_bands.get(st_name, (0.50, 0.96))
                        prog_cb(st_name, dl_offset + dub_span * (lo + (hi - lo) * max(0.0, min(1.0, float(frac)))))

                    cb = pipeline.Callbacks(log=log_cb, progress=_stage_prog, cancelled=cancel_cb)
                    try:
                        segs, _ = pipeline.analyze(p_local, settings_snap, cb)
                        if cancel_cb():
                            raise InterruptedError("Đã hủy")
                        out_p = os.path.join(dub_dir, f"{Path(p_local).stem}_{settings_snap.target_lang}_dub.mp4")
                        final_out = str(pipeline.render(p_local, settings_snap, segs, cb=cb, output=out_p))
                        return {"status": "ok", "local_path": p_local, "dubbed_path": final_out, "output": final_out}
                    except pipeline.NoSpeechError as ns_e:
                        return {"status": "no_speech", "local_path": p_local, "dubbed_path": "", "output": p_local, "msg": str(ns_e)}

                def _on_prog(pct: float, stage_lbl: str):
                    if "Tải video" in stage_lbl:
                        dl_p = pct if run_stage == "download_only" else min(99.0, pct / 0.16)
                        self._on_item_dl(item_ref.item_id, "downloading", int(max(1, round(dl_p))), "", "")
                        avg_f = sum(
                            (1.0 if x.dl_state == "done" else (float(x.dl_pct) / 100.0))
                            for x in targets
                        ) / float(max(1, total))
                        det_txt = getattr(item_ref, "dl_detail", "") or f"{dl_p:.1f}%"
                        self._on_overall(
                            min(0.99, max(0.02, avg_f)),
                            f"⬇ Đang tải [{item_idx}/{total}] {item_title[:42]}  —  {det_txt}   (Lưu tại: {Path(dl_dir).name})",
                        )
                    else:
                        if item_ref.dl_state != "done" and item_ref.local_path:
                            self._on_item_dl(item_ref.item_id, "done", 100, item_ref.local_path, "")
                        self._on_item_dub(item_ref.item_id, "dubbing", int(max(4, min(98, round(pct)))), "", "")

                def _on_done(res: dict):
                    if not isinstance(res, dict):
                        return
                    lp = str(res.get("local_path") or item_ref.local_path or "")
                    if lp:
                        item_ref.dl_detail = "100% · Đã lưu"
                        self._on_item_dl(item_ref.item_id, "done", 100, lp, "")
                    st = res.get("status")
                    if st == "dl_only":
                        item_ref.checked = False
                    elif st == "no_speech":
                        self._on_item_dub(item_ref.item_id, "no_speech", 100, "", str(res.get("msg") or ""))
                        item_ref.checked = False
                    else:
                        dp = str(res.get("dubbed_path") or "")
                        self._on_item_dub(item_ref.item_id, "done", 100, dp, "")
                        item_ref.checked = False
                    self._sync_all_checkbox_widgets()
                    tracker["done"] += 1
                    done_frac = tracker["done"] / float(max(1, total))
                    if tracker["done"] >= total:
                        self._on_overall(1.0, f"✅ Đã tải/xử lý hoàn tất {total}/{total} video! Bấm '📂 Thư mục tải' để mở tệp.")
                    else:
                        self._on_overall(done_frac, f"✔ Xong [{tracker['done']}/{total}]: {item_title[:45]}")

                def _on_err(err_msg: str):
                    is_cancel = err_msg == "CANCELLED"
                    if run_stage == "download_only" or not (item_ref.local_path and os.path.isfile(item_ref.local_path)):
                        self._on_item_dl(item_ref.item_id, "pending" if is_cancel else "error", 0, "", "" if is_cancel else err_msg)
                    else:
                        self._on_item_dub(item_ref.item_id, "waiting" if is_cancel else "error", 0, "", "" if is_cancel else err_msg)

                return _runner, _on_prog, _on_done, _on_err

            r_fn, p_fn, d_fn, e_fn = _make_item_callbacks(it, idx, title_lbl, force_this)
            batch_specs.append({
                "category": cat_lbl,
                "title": title_lbl,
                "source_label": it.url or it.local_path,
                "preset_summary": preset_txt,
                "runner_fn": r_fn,
                "output_target": dest_target,
                "is_gpu_heavy": (run_stage != "download_only"),
                "on_complete_ui": d_fn,
                "on_error_ui": e_fn,
                "on_progress_ui": p_fn,
            })

        qm_cur = encoder_queue.get_queue_manager()
        auto_go_dl = bool(getattr(qm_cur, "_queue_state", "") != "paused")
        encoder_queue.enqueue_tasks_batch(batch_specs, start_immediately=auto_go_dl)

        self.lbl_batch_status.setText(
            f"⚡ Đã kích hoạt tải hàng loạt {total} video ➔ Lưu tại: {dl_dir} (theo dõi % trực tiếp ngay trên từng thẻ hoặc tại tab Hàng Chờ)"
        )

    def _cancel_processing(self):
        if self._run_worker and self._run_worker.isRunning():
            self._run_worker.cancel()
            return
        qm = encoder_queue.get_queue_manager()
        if qm is not None:
            qm.pause_queue()
            self.lbl_batch_status.setText("⏸ Đã tạm dừng Hàng Chờ Trung Tâm.")

    def _on_item_dl(self, item_id: str, state: str, pct: int, local_path: str, err: str):
        for it in self.items:
            if it.item_id == item_id:
                it.dl_state = state
                it.dl_pct = pct
                if local_path:
                    it.local_path = local_path
                if err:
                    it.error_msg = err
                if state == "done":
                    if "downloaded" not in it.done_actions:
                        it.done_actions.append("downloaded")
                    it.dl_file_exists = bool(it.local_path and os.path.isfile(it.local_path))
                    if it.source_type == "url":
                        channel_tracker.record_video_status(
                            platform=it.platform,
                            item_id_or_vid=it.video_key or it.item_id,
                            url=it.url,
                            status="downloaded",
                            channel_url_or_key=it.channel_key or self._last_scanned_channel_url,
                            title=it.title_vi or it.title_orig,
                            local_path=it.local_path,
                        )
                        self._refresh_saved_channels_list()
                if item_id in self._cards:
                    self._cards[item_id].refresh_state()
                if item_id in self._row_map:
                    self._populate_matrix_row(self._row_map[item_id], it)
                break
        self._update_stats()

    def _on_item_dub(self, item_id: str, state: str, pct: int, dubbed_path: str, err: str):
        for it in self.items:
            if it.item_id == item_id:
                it.dub_state = state
                it.dub_pct = pct
                if dubbed_path:
                    it.dubbed_path = dubbed_path
                if err:
                    it.error_msg = err
                if state == "done":
                    for a_add in ("downloaded", "dubbed"):
                        if a_add not in it.done_actions:
                            it.done_actions.append(a_add)
                    if it.source_type == "url":
                        channel_tracker.record_video_status(
                            platform=it.platform,
                            item_id_or_vid=it.video_key or it.item_id,
                            url=it.url,
                            status="dubbed",
                            channel_url_or_key=it.channel_key or self._last_scanned_channel_url,
                            title=it.title_vi or it.title_orig,
                            local_path=it.local_path,
                            dubbed_path=it.dubbed_path,
                        )
                        self._refresh_saved_channels_list()
                if item_id in self._cards:
                    self._cards[item_id].refresh_state()
                if item_id in self._row_map:
                    self._populate_matrix_row(self._row_map[item_id], it)
                break
        self._update_stats()

    def _on_overall(self, frac: float, msg: str):
        f = max(0.0, min(1.0, float(frac)))
        self.progress_batch.setVisible(f < 0.999)
        self.progress_batch.setValue(int(round(f * 1000)))
        self.lbl_batch_pct.setText(f"{f * 100:.0f}%" if f < 0.999 else "")
        self.lbl_batch_status.setText(msg)

    def _on_run_done(self, ok: int, no_speech: int, err: int, cancelled: bool):
        self.progress_batch.setVisible(False)
        self.lbl_batch_pct.setText("")
        msg = f"{'⏹ Đã dừng' if cancelled else '✅ Hoàn tất'} · Thành công: {ok} · Không thoại: {no_speech} · Lỗi: {err}"
        self.lbl_batch_status.setText(msg)
        self._log(msg)

    def _play_video_modal(self, path: str):
        if not path or not os.path.isfile(path):
            return
        dlg = video_player.VideoPlayerDialog(path, parent=self, theme_mode=self._theme_mode)
        self._open_players = [p for p in self._open_players if p.isVisible()]
        self._open_players.append(dlg)
        dlg.show()

    def _log(self, msg: str):
        self._append_global_log(msg)
