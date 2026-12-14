"""2-Stage Producer-Consumer Channel Scanner & Batch Dubbing Studio (Grid View / List View).

Upgrades Batch processing with:
- 3 input modes: 7-Platform Channel Scanner (YouTube, TikTok, Douyin, Facebook Reels, Bilibili, Weibo, Hongguo),
  Multi-Link paste, and Local Files/Folder with drag-and-drop.
- Automatic Vietnamese title translation (tooltip preserves original title).
- Parallel Producer-Consumer 2-Stage Pipeline: Background multi-threaded downloading feeds AI dubbing queue live.
- Instant Grid View (3-column thumbnail cards) <-> List View (detailed table) toggle.
- Smart Retry-Failed ('Chạy lỗi' skips already downloaded files), Run-Selected ('Chạy chọn'),
  music-only ('Không có thoại') detection, Job_YYYYMMDD_HHMMSS folders, collapsible left panel,
  and embedded VideoPlayerDialog on every card/row.
"""
from __future__ import annotations

import concurrent.futures
import copy
import datetime
import os
import queue
import threading
import time
from pathlib import Path
from typing import Callable, Optional

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QDragEnterEvent, QDropEvent, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from . import channel_scanner, encoder_queue, pipeline, ui_theme, video_player
from .channel_scanner import (
    PLATFORM_LABELS,
    ChannelVideoItem,
    format_duration_mmss,
    format_view_count,
)
from .config import Settings

VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".flv", ".m4v", ".ts"}


# =============================================================================
# BACKGROUND WORKERS
# =============================================================================
class _ChannelScanWorker(QThread):
    log_sig = Signal(str)
    prog_sig = Signal(float)
    done_sig = Signal(list, str)

    def __init__(self, url: str, limit: int, sort_by: str, cookie_src: str, cookie_file: str, tr_titles: bool):
        super().__init__()
        self.url = url
        self.limit = limit
        self.sort_by = sort_by
        self.cookie_src = cookie_src
        self.cookie_file = cookie_file
        self.tr_titles = tr_titles
        self._cancel = threading.Event()

    def cancel(self):
        self._cancel.set()

    def run(self):
        try:
            items = channel_scanner.scan_channel_videos(
                url=self.url,
                limit=self.limit,
                sort_by=self.sort_by,
                cookie_source=self.cookie_src,
                cookie_file=self.cookie_file,
                translate_titles=self.tr_titles,
                log=lambda m: self.log_sig.emit(m),
                progress=lambda f: self.prog_sig.emit(float(f)),
                cancelled=self._cancel.is_set,
            )
            self.done_sig.emit(items, "")
        except InterruptedError:
            self.done_sig.emit([], "Đã hủy quét kênh.")
        except Exception as e:
            self.done_sig.emit([], str(e))


class _ThumbLoaderWorker(QThread):
    thumb_ready = Signal(str, str)  # item_id, local_jpg_path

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
    """2-Stage Parallel Pipeline: Producer downloads in parallel -> Consumer dubs immediately as each finishes."""
    log_sig = Signal(str)
    item_dl_sig = Signal(str, str, int, str, str)   # item_id, state, pct, local_path, err
    item_dub_sig = Signal(str, str, int, str, str)  # item_id, state, pct, dubbed_path, err
    overall_sig = Signal(float, str)
    done_sig = Signal(int, int, int, bool)          # ok, no_speech, err, cancelled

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
        run_stage: str = "download_only",   # "download_only" | "dub_only" | "both"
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
        self._cancel = threading.Event()

    def cancel(self):
        self._cancel.set()

    def run(self):
        total = len(self.items)
        if total == 0:
            self.done_sig.emit(0, 0, 0, False)
            return

        # Prepare job directory
        base_dir = (self.out_dir or "").strip() or str(Path.home() / "Downloads" / "VideoDubber_Batch")
        if self.save_mode == "job_folder":
            stamp = datetime.datetime.now().strftime("Job_%Y%m%d_%H%M%S")
            run_dir = os.path.join(base_dir, stamp)
        else:
            run_dir = base_dir
        os.makedirs(run_dir, exist_ok=True)
        dl_dir = os.path.join(run_dir, "downloads")
        dub_dir = os.path.join(run_dir, "dubbed")
        os.makedirs(dl_dir, exist_ok=True)
        os.makedirs(dub_dir, exist_ok=True)

        if self.run_stage == "download_only":
            self.log_sig.emit(f"=== TẢI VÀO HÀNG CHỜ ({total} video · {self.dl_threads} luồng — Chưa tự động dịch) ===")
        elif self.run_stage == "dub_only":
            self.log_sig.emit(f"=== LỒNG TIẾNG HÀNG CHỜ ({total} video đã tải · {self.dub_threads} luồng AI) ===")
        else:
            self.log_sig.emit(
                f"=== BẮT ĐẦU XỬ LÝ 2 GIAI ĐOẠN ({total} video · Tải {self.dl_threads} luồng ➔ Lồng tiếng {self.dub_threads} luồng) ==="
            )
        self.log_sig.emit(f"📁 Thư mục đợt chạy: {run_dir}")

        dub_q: queue.Queue[Optional[ChannelVideoItem]] = queue.Queue()
        lock = threading.Lock()
        stats = {"ok": 0, "no_speech": 0, "err": 0, "done_units": 0}
        total_units = max(1, total if self.run_stage in ("download_only", "dub_only") else total * 2)

        def _bump_overall(msg: str):
            with lock:
                pct = min(1.0, stats["done_units"] / float(total_units))
            self.overall_sig.emit(pct, msg)

        def _producer_one(idx: int, it: ChannelVideoItem):
            if self._cancel.is_set():
                return
            if it.source_type == "local" or (it.local_path and os.path.isfile(it.local_path) and os.path.getsize(it.local_path) > 4096):
                self.item_dl_sig.emit(it.item_id, "done", 100, it.local_path, "")
                with lock:
                    stats["done_units"] += 1
                    if self.run_stage == "download_only":
                        stats["ok"] += 1
                if self.run_stage == "download_only":
                    self.item_dub_sig.emit(it.item_id, "ready", 0, "", "")
                    _bump_overall(f"[{idx}/{total}] Đã sẵn sàng trong Hàng Chờ: {it.title_vi[:42]}")
                else:
                    _bump_overall(f"[{idx}/{total}] Sẵn sàng lồng tiếng: {it.title_vi[:42]}")
                    dub_q.put(it)
                return

            self.item_dl_sig.emit(it.item_id, "downloading", 3, "", "")
            self.log_sig.emit(f"[{idx}/{total}] ⬇ Đang tải ({it.platform}): {it.title_vi[:55]}")
            try:
                p_local = channel_scanner.download_video_for_batch(
                    it,
                    dl_dir,
                    cookie_source=self.cookie_src,
                    cookie_file=self.cookie_file,
                    log=lambda m: self.log_sig.emit(f"[{idx}] {m}"),
                    progress_cb=lambda pct: self.item_dl_sig.emit(it.item_id, "downloading", int(pct), "", ""),
                    cancelled=self._cancel.is_set,
                )
                it.local_path = p_local
                self.item_dl_sig.emit(it.item_id, "done", 100, p_local, "")
                self.log_sig.emit(f"[{idx}/{total}] ✔ Đã tải xong: {Path(p_local).name}")
                with lock:
                    stats["done_units"] += 1
                    if self.run_stage == "download_only":
                        stats["ok"] += 1
                if self.run_stage == "download_only":
                    self.item_dub_sig.emit(it.item_id, "ready", 0, "", "")
                    _bump_overall(f"[{idx}/{total}] Đã đưa vào Hàng Chờ: {Path(p_local).name[:38]}")
                else:
                    _bump_overall(f"[{idx}/{total}] Đã tải xong — đẩy sang hàng đợi lồng tiếng")
                    dub_q.put(it)
            except pipeline.NoSpeechError as ns_e:
                self.item_dl_sig.emit(it.item_id, "done", 100, "", "")
                self.item_dub_sig.emit(it.item_id, "no_speech", 100, "", str(ns_e))
                self.log_sig.emit(f"[{idx}/{total}] 🎵 Bỏ qua (không có thoại/slide ảnh): {it.title_vi[:50]}")
                with lock:
                    stats["no_speech"] += 1
                    stats["done_units"] += (1 if self.run_stage == "download_only" else 2)
                _bump_overall(f"[{idx}/{total}] Không có thoại")
            except InterruptedError:
                self.item_dl_sig.emit(it.item_id, "pending", 0, "", "Đã dừng")
            except Exception as e:
                self.item_dl_sig.emit(it.item_id, "error", 0, "", str(e))
                if self.run_stage != "download_only":
                    self.item_dub_sig.emit(it.item_id, "error", 0, "", f"Chưa tải được: {e}")
                self.log_sig.emit(f"[{idx}/{total}] ❌ Lỗi tải: {e}")
                with lock:
                    stats["err"] += 1
                    stats["done_units"] += (1 if self.run_stage == "download_only" else 2)
                _bump_overall(f"[{idx}/{total}] Lỗi tải video")

        # On low-VRAM GPUs (< 6 GB like GTX 1060 3GB), guard concurrent AI workers to avoid CUDA OOM
        gpu_lock = threading.Lock()
        low_vram_guard = False
        try:
            from . import hw_profile
            prof = hw_profile.get_hw_profile()
            if self.settings.use_gpu and prof.vram_gb > 0 and prof.vram_gb < 6.0 and self.dub_threads > 1:
                low_vram_guard = True
                self.log_sig.emit(f"ℹ GPU {prof.vram_gb:.1f} GB VRAM: tự động xếp hàng an toàn phần GPU để không tràn VRAM.")
        except Exception:
            pass

        _STAGE_BANDS = {
            pipeline.STAGE_SEPARATE: (0.05, 0.18),
            pipeline.STAGE_ASR: (0.18, 0.35),
            pipeline.STAGE_DIARIZE: (0.35, 0.43),
            pipeline.STAGE_TRANSLATE: (0.43, 0.50),
            pipeline.STAGE_TTS: (0.50, 0.74),
            pipeline.STAGE_MIX: (0.74, 0.80),
            pipeline.STAGE_OCR: (0.80, 0.89),
            pipeline.STAGE_RENDER: (0.89, 0.98),
        }

        def _consumer_loop(worker_idx: int):
            while True:
                it = dub_q.get()
                if it is None:
                    dub_q.task_done()
                    break
                if self._cancel.is_set():
                    dub_q.task_done()
                    continue
                if not it.local_path or not os.path.isfile(it.local_path):
                    self.item_dub_sig.emit(it.item_id, "error", 0, "", "Không tìm thấy file đã tải")
                    with lock:
                        stats["err"] += 1
                        stats["done_units"] += 1
                    dub_q.task_done()
                    continue

                self.item_dub_sig.emit(it.item_id, "dubbing", 4, "", "")
                self.log_sig.emit(f"[AI-{worker_idx}] 🎙 Bắt đầu phân tích & lồng tiếng: {Path(it.local_path).name}")

                last_pct = [4]

                def _on_stage_prog(stage_name: str, frac: float, _iid=it.item_id):
                    lo, hi = _STAGE_BANDS.get(stage_name, (0.50, 0.95))
                    pct = min(98, max(last_pct[0], int(round((lo + (hi - lo) * max(0.0, min(1.0, float(frac)))) * 100))))
                    last_pct[0] = pct
                    self.item_dub_sig.emit(_iid, "dubbing", pct, "", "")

                cb = pipeline.Callbacks(
                    log=lambda m: self.log_sig.emit(f"[AI-{worker_idx}] {m}"),
                    progress=_on_stage_prog,
                    cancelled=self._cancel.is_set,
                )

                try:
                    import contextlib
                    guard = gpu_lock if low_vram_guard else contextlib.nullcontext()
                    with guard:
                        segs, _src = pipeline.analyze(it.local_path, self.settings, cb)
                        if self._cancel.is_set():
                            raise InterruptedError("Đã hủy")

                        if self.save_mode == "beside_source" and it.source_type == "local":
                            out_p = str(Path(it.local_path).with_name(f"{Path(it.local_path).stem}_{self.settings.target_lang}_dub.mp4"))
                        else:
                            out_p = os.path.join(dub_dir, f"{Path(it.local_path).stem}_{self.settings.target_lang}_dub.mp4")

                        final_out = pipeline.render(it.local_path, self.settings, segs, cb=cb, output=out_p)
                    it.dubbed_path = str(final_out)
                    self.item_dub_sig.emit(it.item_id, "done", 100, str(final_out), "")
                    self.log_sig.emit(f"[AI-{worker_idx}] 🎉 XUẤT THÀNH CÔNG: {Path(final_out).name}")
                    with lock:
                        stats["ok"] += 1
                        stats["done_units"] += 1
                    _bump_overall(f"Hoàn tất lồng tiếng: {Path(final_out).name[:40]}")
                except pipeline.NoSpeechError as ns_e:
                    self.item_dub_sig.emit(it.item_id, "no_speech", 100, "", str(ns_e))
                    self.log_sig.emit(f"[AI-{worker_idx}] 🎵 Không có thoại (chỉ nhạc nền): {Path(it.local_path).name}")
                    with lock:
                        stats["no_speech"] += 1
                        stats["done_units"] += 1
                    _bump_overall(f"Không có thoại: {Path(it.local_path).name[:36]}")
                except InterruptedError:
                    self.item_dub_sig.emit(it.item_id, "waiting", 0, "", "Đã dừng")
                except Exception as e:
                    self.item_dub_sig.emit(it.item_id, "error", 0, "", str(e))
                    self.log_sig.emit(f"[AI-{worker_idx}] ❌ Lỗi lồng tiếng: {e}")
                    with lock:
                        stats["err"] += 1
                        stats["done_units"] += 1
                    _bump_overall(f"Lỗi lồng tiếng: {Path(it.local_path).name[:36]}")
                finally:
                    dub_q.task_done()

        # Execute according to run_stage ('download_only' | 'dub_only' | 'both')
        if self.run_stage == "download_only":
            with concurrent.futures.ThreadPoolExecutor(max_workers=self.dl_threads) as dl_pool:
                futs = [dl_pool.submit(_producer_one, idx, it) for idx, it in enumerate(self.items, 1)]
                for f in futs:
                    try:
                        f.result()
                    except Exception:
                        pass
            self.overall_sig.emit(1.0, "Đã tải xong vào Hàng Chờ — Bạn có thể bấm '✏' chỉnh từng video hoặc bấm '🎙 Lồng Hàng Chờ'")
            self.done_sig.emit(stats["ok"], stats["no_speech"], stats["err"], self._cancel.is_set())
            return

        consumers = []
        for wi in range(1, self.dub_threads + 1):
            t = threading.Thread(target=_consumer_loop, args=(wi,), daemon=True)
            t.start()
            consumers.append(t)

        if self.run_stage == "dub_only":
            for it in self.items:
                dub_q.put(it)
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=self.dl_threads) as dl_pool:
                futs = [dl_pool.submit(_producer_one, idx, it) for idx, it in enumerate(self.items, 1)]
                for f in futs:
                    try:
                        f.result()
                    except Exception:
                        pass

        for _ in consumers:
            dub_q.put(None)
        for t in consumers:
            t.join()

        self.overall_sig.emit(1.0, "Hoàn tất đợt xử lý hàng loạt")
        self.done_sig.emit(stats["ok"], stats["no_speech"], stats["err"], self._cancel.is_set())


# =============================================================================
# VISUAL GRID CARD WIDGET (Suki-style Dual-Progress Card in Zinc + Studio Teal)
# =============================================================================
class BatchVideoCard(QFrame):
    checked_changed = Signal(str, bool)
    play_requested = Signal(str)
    folder_requested = Signal(str)
    edit_requested = Signal(str)

    def __init__(self, index: int, item: ChannelVideoItem, theme_mode: str = "light", parent=None):
        super().__init__(parent)
        self.item = item
        self._index = index
        self._mode = theme_mode
        self.setObjectName("StudioCard")
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setMinimumWidth(225)

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 8, 10, 10)
        root.setSpacing(6)

        # Top row: Checkbox + #Index + Platform badge
        top = QHBoxLayout()
        top.setSpacing(6)
        self.chk = QCheckBox(f"#{index}")
        self.chk.setChecked(item.checked)
        self.chk.toggled.connect(lambda v: self.checked_changed.emit(self.item.item_id, v))

        glyph, plat_name, plat_col = PLATFORM_LABELS.get(item.platform, ("🌐", item.platform, "#0d9488"))
        self.lbl_plat = QLabel(f"{glyph} {plat_name}")
        self.lbl_plat.setStyleSheet(
            f"background: {plat_col}22; color: {plat_col}; border: 1px solid {plat_col}55; "
            f"border-radius: 5px; padding: 1px 6px; font-size: 10.5px; font-weight: 700;"
        )
        top.addWidget(self.chk)
        top.addStretch(1)
        top.addWidget(self.lbl_plat)
        root.addLayout(top)

        # 16:9 Thumbnail box with duration badge
        self.thumb_box = QLabel()
        self.thumb_box.setFixedHeight(132)
        self.thumb_box.setAlignment(Qt.AlignCenter)
        self.thumb_box.setStyleSheet(
            "QLabel { background: #18181b; color: #71717a; border-radius: 7px; font-size: 20px; border: 1px solid #27272a; }"
        )
        self.thumb_box.setText(f"{glyph}  {format_duration_mmss(item.duration_sec)}")
        root.addWidget(self.thumb_box)

        # Title (Vietnamese translated, tooltip shows original!)
        self.lbl_title = QLabel(item.title_vi or item.title_orig)
        self.lbl_title.setWordWrap(True)
        self.lbl_title.setFixedHeight(36)
        if item.title_orig and item.title_orig != item.title_vi:
            self.lbl_title.setToolTip(f"Tiêu đề gốc:\n{item.title_orig}")
        else:
            self.lbl_title.setToolTip(item.title_vi or item.url)
        root.addWidget(self.lbl_title)

        # Meta line: views + date + duration
        meta_parts = []
        vc = format_view_count(item.view_count)
        if vc:
            meta_parts.append(f"{vc} xem")
        if item.upload_date:
            meta_parts.append(item.upload_date)
        if item.duration_sec > 0:
            meta_parts.append(format_duration_mmss(item.duration_sec))
        self.lbl_meta = QLabel(" · ".join(meta_parts) if meta_parts else (item.url[:42] if item.url else ""))
        root.addWidget(self.lbl_meta)

        # Dual Progress Row 1: Download
        r_dl = QHBoxLayout()
        r_dl.setSpacing(5)
        self.lbl_dl = QLabel("Tải")
        self.lbl_dl.setFixedWidth(56)
        self.bar_dl = QProgressBar()
        self.bar_dl.setRange(0, 100)
        self.bar_dl.setFixedHeight(18)
        self.bar_dl.setTextVisible(True)
        self.btn_dl_dir = QPushButton("📂")
        self.btn_dl_dir.setFixedSize(26, 22)
        self.btn_dl_dir.setToolTip("Mở thư mục chứa video gốc đã tải")
        self.btn_dl_dir.clicked.connect(lambda: self.folder_requested.emit(self.item.local_path))
        self.btn_dl_play = QPushButton("▶")
        self.btn_dl_play.setFixedSize(24, 22)
        self.btn_dl_play.setToolTip("Xem video gốc đã tải")
        self.btn_dl_play.clicked.connect(lambda: self.play_requested.emit(self.item.local_path))
        self.btn_dl_edit = QPushButton("✏")
        self.btn_dl_edit.setFixedSize(24, 22)
        self.btn_dl_edit.setToolTip("Đẩy video này sang Tab 1 để vẽ khung xóa sub/logo, sửa kịch bản & chọn giọng chi tiết")
        self.btn_dl_edit.clicked.connect(lambda: self.edit_requested.emit(self.item.local_path))
        r_dl.addWidget(self.lbl_dl)
        r_dl.addWidget(self.bar_dl, 1)
        r_dl.addWidget(self.btn_dl_dir)
        r_dl.addWidget(self.btn_dl_play)
        r_dl.addWidget(self.btn_dl_edit)
        root.addLayout(r_dl)

        # Dual Progress Row 2: Dubbing
        r_dub = QHBoxLayout()
        r_dub.setSpacing(5)
        self.lbl_dub = QLabel("Lồng tiếng")
        self.lbl_dub.setFixedWidth(56)
        self.bar_dub = QProgressBar()
        self.bar_dub.setRange(0, 100)
        self.bar_dub.setFixedHeight(18)
        self.bar_dub.setTextVisible(True)
        self.btn_dub_dir = QPushButton("📂")
        self.btn_dub_dir.setFixedSize(26, 22)
        self.btn_dub_dir.setToolTip("Mở thư mục chứa video đã lồng tiếng")
        self.btn_dub_dir.clicked.connect(lambda: self.folder_requested.emit(self.item.dubbed_path))
        self.btn_dub_play = QPushButton("▶")
        self.btn_dub_play.setFixedSize(26, 22)
        self.btn_dub_play.setToolTip("Xem trước video đã lồng tiếng")
        self.btn_dub_play.clicked.connect(lambda: self.play_requested.emit(self.item.dubbed_path))
        r_dub.addWidget(self.lbl_dub)
        r_dub.addWidget(self.bar_dub, 1)
        r_dub.addWidget(self.btn_dub_dir)
        r_dub.addWidget(self.btn_dub_play)
        root.addLayout(r_dub)

        self.apply_theme(theme_mode)
        self.refresh_state()
        if item.thumbnail_path and os.path.isfile(item.thumbnail_path):
            self.set_thumbnail(item.thumbnail_path)

    def apply_theme(self, mode: str):
        self._mode = mode
        t = ui_theme.get_tokens(mode)
        self.lbl_title.setStyleSheet(
            f"font-weight: 700; font-size: 12px; color: {t['text_primary']}; border: none; background: transparent;"
        )
        self.lbl_meta.setStyleSheet(
            f"font-size: 11px; color: {t['accent_tint_text']}; font-weight: 600; border: none; background: transparent;"
        )
        lbl_css = f"font-size: 11px; color: {t['text_muted']}; font-weight: 600; border: none; background: transparent;"
        self.lbl_dl.setStyleSheet(lbl_css)
        self.lbl_dub.setStyleSheet(lbl_css)
        btn_css = ui_theme.btn_subtle_css(mode, font_px=11, pad="0px")
        for b in (self.btn_dl_dir, self.btn_dl_play, self.btn_dub_dir, self.btn_dub_play):
            b.setStyleSheet(btn_css)
        self.btn_dl_edit.setStyleSheet(ui_theme.btn_tonal_css(mode, font_px=11, pad="0px"))
        self.refresh_state()

    def set_thumbnail(self, img_path: str):
        if not img_path or not os.path.isfile(img_path):
            return
        pm = QPixmap(img_path)
        if not pm.isNull():
            scaled = pm.scaled(260, 132, Qt.KeepAspectRatioByExpanding, Qt.SmoothTransformation)
            self.thumb_box.setPixmap(scaled)

    def _style_bar(self, bar: QProgressBar, state: str, pct: int, wait_label: str):
        t = ui_theme.get_tokens(self._mode)
        if state == "done":
            bar.setValue(100)
            bar.setFormat("100%")
            chunk = "#0d9488"
        elif state == "no_speech":
            bar.setValue(100)
            bar.setFormat("Không có thoại")
            chunk = "#64748b"
        elif state == "error":
            bar.setValue(100)
            bar.setFormat("Lỗi")
            chunk = "#dc2626"
        elif state == "ready":
            bar.setValue(0)
            bar.setFormat("Chờ chỉnh & lồng")
            chunk = "#0d9488"
        elif state in ("downloading", "dubbing"):
            bar.setValue(max(2, min(99, int(pct))))
            bar.setFormat(f"{int(pct)}%")
            chunk = "#14b8a6"
        else:
            bar.setValue(0)
            bar.setFormat(wait_label)
            chunk = t["border_control"]
        bar.setStyleSheet(
            f"QProgressBar {{ background: {t['bg_subtle']}; border: 1px solid {t['border_subtle']}; "
            f"border-radius: 5px; text-align: center; font-size: 10.5px; font-weight: 700; color: {t['text_primary']}; }}"
            f"QProgressBar::chunk {{ background: {chunk}; border-radius: 4px; }}"
        )

    def refresh_state(self):
        it = self.item
        self._style_bar(self.bar_dl, it.dl_state, it.dl_pct, "Chờ tải")
        self._style_bar(self.bar_dub, it.dub_state, it.dub_pct, "Chờ lượt")
        has_dl = bool(it.local_path and os.path.isfile(it.local_path))
        has_dub = bool(it.dubbed_path and os.path.isfile(it.dubbed_path))
        self.btn_dl_dir.setEnabled(has_dl)
        self.btn_dl_play.setEnabled(has_dl)
        self.btn_dl_edit.setEnabled(has_dl)
        self.btn_dub_dir.setEnabled(has_dub)
        self.btn_dub_play.setEnabled(has_dub)
        if it.error_msg:
            self.bar_dub.setToolTip(it.error_msg)
            self.bar_dl.setToolTip(it.error_msg)


# =============================================================================
# MAIN BATCH STUDIO TAB (Replaces Tab 5 with Suki-Grade Channel + Batch Studio)
# =============================================================================
class BatchStudioTab(QWidget):
    send_to_dubber = Signal(str, bool)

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
        self._view_mode: str = "grid"  # "grid" | "list"
        self._left_collapsed: bool = False
        self._scan_worker: Optional[_ChannelScanWorker] = None
        self._thumb_worker: Optional[_ThumbLoaderWorker] = None
        self._login_worker: Optional[_LoginBrowserWorker] = None
        self._run_worker: Optional[_ProducerConsumerWorker] = None
        self._open_players: list[video_player.VideoPlayerDialog] = []

        self.setAcceptDrops(True)
        self._build_ui()
        self.apply_theme(self._theme_mode)

    def _build_ui(self):
        outer = QHBoxLayout(self)
        outer.setContentsMargins(12, 10, 12, 10)
        outer.setSpacing(10)

        # ==================== LEFT CONFIG PANEL (Collapsible) ====================
        self.left_panel = QFrame()
        self.left_panel.setObjectName("StudioCard")
        self.left_panel.setFixedWidth(308)
        lv = QVBoxLayout(self.left_panel)
        lv.setContentsMargins(12, 10, 12, 10)
        lv.setSpacing(8)

        # 3-Mode Source Switcher + Collapse button
        src_top = QHBoxLayout()
        src_top.setSpacing(4)
        self.btn_src_channel = QPushButton("🌐 Từ kênh")
        self.btn_src_links = QPushButton("🔗 Từ link")
        self.btn_src_local = QPushButton("📂 Có sẵn")
        self.btn_collapse_left = QPushButton("◧")
        self.btn_collapse_left.setFixedSize(28, 28)
        self.btn_collapse_left.setToolTip("Thu gọn bảng thiết lập bên trái để xem danh sách rộng hơn")
        self.btn_collapse_left.clicked.connect(self._toggle_left_panel)

        for idx, b in enumerate((self.btn_src_channel, self.btn_src_links, self.btn_src_local)):
            b.setCursor(Qt.PointingHandCursor)
            b.setMinimumHeight(28)
            b.clicked.connect(lambda _c=False, i=idx: self._switch_source_mode(i))
            src_top.addWidget(b, 1)
        src_top.addWidget(self.btn_collapse_left)
        lv.addLayout(src_top)

        self.src_stack = QStackedWidget()

        # Page 0: 7-Platform Channel Scanner
        p_ch = QWidget()
        ch_v = QVBoxLayout(p_ch)
        ch_v.setContentsMargins(0, 4, 0, 2)
        ch_v.setSpacing(7)

        ch_hdr = QHBoxLayout()
        lbl_ch = QLabel("📺 Link kênh / trang (7 nền tảng)")
        lbl_ch.setStyleSheet("font-weight: 700; font-size: 11.5px; border: none; background: transparent;")
        self.btn_scan_channel = QPushButton("🔍 Quét trước")
        self.btn_scan_channel.setCursor(Qt.PointingHandCursor)
        self.btn_scan_channel.clicked.connect(self._start_channel_scan)
        ch_hdr.addWidget(lbl_ch, 1)
        ch_hdr.addWidget(self.btn_scan_channel)
        ch_v.addLayout(ch_hdr)

        self.ed_channel_url = QLineEdit()
        self.ed_channel_url.setPlaceholderText("YouTube, TikTok, Douyin (MS4w...), FB Reels, Bilibili, Weibo, Hongguo...")
        self.ed_channel_url.returnPressed.connect(self._start_channel_scan)
        ch_v.addWidget(self.ed_channel_url)

        r_opt = QHBoxLayout()
        r_opt.setSpacing(6)
        self.cb_scan_limit = QComboBox()
        for n in (5, 10, 20, 50, 100):
            self.cb_scan_limit.addItem(f"{n} video", n)
        self.cb_scan_limit.setCurrentIndex(2)  # 20 video
        self.cb_scan_sort = QComboBox()
        self.cb_scan_sort.addItem("Mới nhất", "newest")
        self.cb_scan_sort.addItem("Nhiều lượt xem nhất", "most_viewed")
        r_opt.addWidget(self.cb_scan_limit, 4)
        r_opt.addWidget(self.cb_scan_sort, 6)
        ch_v.addLayout(r_opt)

        self.chk_tr_titles = QCheckBox("🏷️ Tự dịch tiêu đề sang Tiếng Việt")
        self.chk_tr_titles.setChecked(True)
        ch_v.addWidget(self.chk_tr_titles)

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
        self.btn_login_browser.setToolTip("Mở trình duyệt tích hợp để đăng nhập / xác minh Bilibili, Douyin, TikTok, Facebook 1 lần")
        self.btn_login_browser.clicked.connect(self._open_login_browser)
        self._custom_cookie_file = ""
        r_ck.addWidget(self.cb_cookie_src, 1)
        r_ck.addWidget(self.btn_pick_cookie)
        r_ck.addWidget(self.btn_login_browser)
        ch_v.addLayout(r_ck)

        self.lbl_scan_tip = QLabel("Hỗ trợ: YouTube · TikTok · Douyin · FB Reels · Bilibili (auto-retry 412) · Weibo · Hongguo")
        self.lbl_scan_tip.setWordWrap(True)
        ch_v.addWidget(self.lbl_scan_tip)
        ch_v.addStretch(1)
        self.src_stack.addWidget(p_ch)

        # Page 1: Multi-Link Paste
        p_ln = QWidget()
        ln_v = QVBoxLayout(p_ln)
        ln_v.setContentsMargins(0, 4, 0, 2)
        ln_v.setSpacing(6)
        ln_v.addWidget(QLabel("🔗 Dán danh sách link video (mỗi dòng 1 link):"))
        self.txt_multi_links = QPlainTextEdit()
        self.txt_multi_links.setPlaceholderText("https://www.youtube.com/watch?v=...\nhttps://www.tiktok.com/@...\nhttps://www.douyin.com/video/...")
        self.txt_multi_links.setMaximumHeight(118)
        self.btn_add_links = QPushButton("➕ Nạp các link vào danh sách")
        self.btn_add_links.setCursor(Qt.PointingHandCursor)
        self.btn_add_links.clicked.connect(self._add_pasted_links)
        ln_v.addWidget(self.txt_multi_links)
        ln_v.addWidget(self.btn_add_links)
        ln_v.addStretch(1)
        self.src_stack.addWidget(p_ln)

        # Page 2: Local Files / Folder
        p_loc = QWidget()
        loc_v = QVBoxLayout(p_loc)
        loc_v.setContentsMargins(0, 4, 0, 2)
        loc_v.setSpacing(7)
        self.btn_batch_add = QPushButton("➕ Chọn nhiều video trên máy...")
        self.btn_batch_add.setCursor(Qt.PointingHandCursor)
        self.btn_batch_add.clicked.connect(self.add_local_files_dialog)
        self.btn_add_folder = QPushButton("📁 Quét toàn bộ thư mục video...")
        self.btn_add_folder.setCursor(Qt.PointingHandCursor)
        self.btn_add_folder.clicked.connect(self.add_local_folder_dialog)
        lbl_drop = QLabel("💡 Hoặc kéo thả trực tiếp các file .mp4 / .mov / .mkv vào vùng danh sách bên phải.")
        lbl_drop.setWordWrap(True)
        loc_v.addWidget(self.btn_batch_add)
        loc_v.addWidget(self.btn_add_folder)
        loc_v.addWidget(lbl_drop)
        loc_v.addStretch(1)
        self.src_stack.addWidget(p_loc)

        lv.addWidget(self.src_stack)

        # Divider + Batch Output & Threading Controls
        div = QFrame()
        div.setFrameShape(QFrame.HLine)
        lv.addWidget(div)

        lbl_cfg = QLabel("⚙ Thiết lập lưu & Luồng song song")
        lbl_cfg.setStyleSheet("font-weight: 700; font-size: 12px; border: none; background: transparent;")
        lv.addWidget(lbl_cfg)

        self.cb_save_mode = QComboBox()
        self.cb_save_mode.addItem("📁 Tạo thư mục theo đợt (Job_YYYYMMDD_HHMMSS)", "job_folder")
        self.cb_save_mode.addItem("📂 Lưu chung vào thư mục chỉ định", "shared_folder")
        self.cb_save_mode.addItem("📌 Lưu ngay cạnh từng tệp gốc (video trên máy)", "beside_source")
        lv.addWidget(self.cb_save_mode)

        r_dir = QHBoxLayout()
        r_dir.setSpacing(5)
        self.ed_batch_out = QLineEdit()
        self.ed_batch_out.setText(str(Path.home() / "Downloads" / "VideoDubber_Batch"))
        self.ed_batch_out.setPlaceholderText("Thư mục cha lưu kết quả...")
        btn_dir = QPushButton("📂")
        btn_dir.setFixedWidth(34)
        btn_dir.clicked.connect(self._browse_out_dir)
        r_dir.addWidget(self.ed_batch_out, 1)
        r_dir.addWidget(btn_dir)
        lv.addLayout(r_dir)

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
        self.sp_dub_threads.setToolTip("Mặc định 1 luồng AI để tối ưu VRAM GTX 1060 3GB; GPU >= 8GB có thể tăng lên 2 luồng.")
        r_thr.addWidget(self.sp_dl_threads, 1)
        r_thr.addWidget(self.sp_dub_threads, 1)
        lv.addLayout(r_thr)

        self.lbl_sync_note = QLabel("ℹ Tự động dùng Giọng đọc, Tốc độ, Tông giọng, Chế độ dịch & Trộn âm bạn đã chọn ở tab Dịch & Lồng Tiếng.")
        self.lbl_sync_note.setWordWrap(True)
        lv.addWidget(self.lbl_sync_note)

        lv.addStretch(1)

        # Bottom CTA rows: (1) Download to Review Queue + Stop, (2) Dub Queue + Auto 2-Stage
        r_cta1 = QHBoxLayout()
        r_cta1.setSpacing(6)
        self.btn_batch_dl_only = QPushButton("⬇ Tải vào Hàng Chờ")
        self.btn_batch_dl_only.setMinimumHeight(38)
        self.btn_batch_dl_only.setCursor(Qt.PointingHandCursor)
        self.btn_batch_dl_only.setToolTip(
            "Tải toàn bộ video đã chọn về máy và đưa vào Hàng Chờ để bạn kiểm tra, vẽ khung xóa sub/logo hoặc chỉnh giọng trước khi lồng tiếng"
        )
        self.btn_batch_dl_only.clicked.connect(lambda: self._start_processing(mode="all", run_stage="download_only"))

        self.btn_batch_cancel = QPushButton("⏸ Hàng Chờ")
        self.btn_batch_cancel.setMinimumHeight(38)
        self.btn_batch_cancel.setEnabled(True)
        self.btn_batch_cancel.setCursor(Qt.PointingHandCursor)
        self.btn_batch_cancel.setToolTip("Tạm dừng tiến trình đang chạy trong Hàng Chờ Trung Tâm")
        self.btn_batch_cancel.clicked.connect(self._cancel_processing)
        r_cta1.addWidget(self.btn_batch_dl_only, 1)
        r_cta1.addWidget(self.btn_batch_cancel)
        lv.addLayout(r_cta1)

        r_cta2 = QHBoxLayout()
        r_cta2.setSpacing(6)
        self.btn_batch_dub_only = QPushButton("🎙 Lồng Hàng Chờ")
        self.btn_batch_dub_only.setMinimumHeight(34)
        self.btn_batch_dub_only.setCursor(Qt.PointingHandCursor)
        self.btn_batch_dub_only.setToolTip(
            "Đẩy toàn bộ video đã tải sẵn sang Hàng Chờ Trung Tâm để lồng tiếng (dùng đúng giọng, tốc độ, pitch & khung xóa logo ở Tab 1)"
        )
        self.btn_batch_dub_only.clicked.connect(lambda: self._start_processing(mode="all", run_stage="dub_only"))

        self.btn_batch_start = QPushButton("🎞 Đẩy Tải && Lồng")
        self.btn_batch_start.setMinimumHeight(34)
        self.btn_batch_start.setCursor(Qt.PointingHandCursor)
        self.btn_batch_start.setToolTip("Đẩy chuỗi tác vụ Tải + Dịch & Lồng Tiếng từng video sang Hàng Chờ Trung Tâm (Media Encoder)")
        self.btn_batch_start.clicked.connect(lambda: self._start_processing(mode="all", run_stage="both"))
        r_cta2.addWidget(self.btn_batch_dub_only, 1)
        r_cta2.addWidget(self.btn_batch_start, 1)
        lv.addLayout(r_cta2)

        outer.addWidget(self.left_panel)

        # ==================== RIGHT WORKSPACE (Grid View <-> List View) ====================
        right_col = QWidget()
        rv = QVBoxLayout(right_col)
        rv.setContentsMargins(0, 0, 0, 0)
        rv.setSpacing(8)

        # Top Action & Live Stats Header Card
        hdr_card = QFrame()
        hdr_card.setObjectName("HeaderBar")
        hv = QVBoxLayout(hdr_card)
        hv.setContentsMargins(12, 8, 12, 8)
        hv.setSpacing(6)

        h_row = QHBoxLayout()
        h_row.setSpacing(6)

        self.btn_expand_left = QPushButton("◨ Mở bảng trái")
        self.btn_expand_left.setVisible(False)
        self.btn_expand_left.setCursor(Qt.PointingHandCursor)
        self.btn_expand_left.clicked.connect(self._toggle_left_panel)

        self.lbl_list_title = QLabel("Danh sách video")
        self.lbl_stats = QLabel("Tổng: 0  ·  Tải về: 0 ✅  0 ⏳  0 ❌  ·  Lồng tiếng: 0 ✅  0 ⏳  0 ❌")

        self.btn_toggle_view = QPushButton("☰ Bảng")
        self.btn_toggle_view.setCursor(Qt.PointingHandCursor)
        self.btn_toggle_view.setToolTip("Chuyển đổi qua lại giữa Thẻ lưới ảnh bìa (Grid) và Bảng chi tiết (List)")
        self.btn_toggle_view.clicked.connect(self._toggle_view_mode)

        self.btn_retry_err = QPushButton("🔁 Chạy lỗi")
        self.btn_retry_err.setCursor(Qt.PointingHandCursor)
        self.btn_retry_err.setToolTip("Chạy lại riêng các mục gặp lỗi (nếu đã tải xong chỉ chạy lại bước lồng tiếng)")
        self.btn_retry_err.clicked.connect(lambda: self._start_processing(mode="errors"))

        self.btn_run_sel = QPushButton("☑ Chạy chọn")
        self.btn_run_sel.setCursor(Qt.PointingHandCursor)
        self.btn_run_sel.setToolTip("Chỉ tải & lồng tiếng những video đang tích checkbox")
        self.btn_run_sel.clicked.connect(lambda: self._start_processing(mode="selected"))

        self.btn_del_sel = QPushButton("➖ Xoá")
        self.btn_del_sel.setToolTip("Xoá các video đang tích chọn khỏi danh sách")
        self.btn_del_sel.clicked.connect(self._remove_checked)

        self.btn_del_all = QPushButton("🗑 Hết")
        self.btn_del_all.setToolTip("Xoá toàn bộ danh sách video")
        self.btn_del_all.clicked.connect(self._clear_all)

        self.btn_open_logs = QPushButton("📜 Logs")
        self.btn_open_logs.setCursor(Qt.PointingHandCursor)
        self.btn_open_logs.clicked.connect(self._open_logs_dialog)

        title_stack = QVBoxLayout()
        title_stack.setContentsMargins(0, 0, 0, 0)
        title_stack.setSpacing(2)
        t_top = QHBoxLayout()
        t_top.setSpacing(6)
        t_top.addWidget(self.btn_expand_left)
        t_top.addWidget(self.lbl_list_title)
        t_top.addStretch(1)
        title_stack.addLayout(t_top)
        title_stack.addWidget(self.lbl_stats)

        h_row.addLayout(title_stack, 1)
        h_row.addWidget(self.btn_toggle_view)
        h_row.addWidget(self.btn_retry_err)
        h_row.addWidget(self.btn_run_sel)
        h_row.addWidget(self.btn_del_sel)
        h_row.addWidget(self.btn_del_all)
        h_row.addWidget(self.btn_open_logs)
        hv.addLayout(h_row)

        # Overall batch progress bar
        p_row = QHBoxLayout()
        p_row.setSpacing(8)
        self.progress_batch = QProgressBar()
        self.progress_batch.setRange(0, 1000)
        self.progress_batch.setValue(0)
        self.progress_batch.setTextVisible(False)
        self.progress_batch.setFixedHeight(7)
        self.lbl_batch_status = QLabel("Sẵn sàng · Quét kênh 7 nền tảng, dán link hoặc kéo thả video vào đây")
        self.lbl_batch_pct = QLabel("0%")
        p_row.addWidget(self.lbl_batch_status, 1)
        p_row.addWidget(self.lbl_batch_pct)
        hv.addLayout(p_row)
        hv.addWidget(self.progress_batch)
        rv.addWidget(hdr_card)

        # Dual View Stack: Page 0 = Grid View | Page 1 = List View
        self.view_stack = QStackedWidget()

        # Page 0: Scrollable 3-Column Visual Grid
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

        # Page 1: Detailed List View Table
        self.list_table = QTableWidget(0, 7)
        self.list_table.setHorizontalHeaderLabels([
            "Chọn", "#", "Nền tảng", "Tiêu đề video (Tiếng Việt)", "Thông tin", "Tải về", "Lồng tiếng"
        ])
        self.list_table.verticalHeader().setVisible(False)
        self.list_table.verticalHeader().setDefaultSectionSize(42)
        self.list_table.setAlternatingRowColors(True)
        hdr = self.list_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.Fixed)
        self.list_table.setColumnWidth(0, 44)
        hdr.setSectionResizeMode(1, QHeaderView.Fixed)
        self.list_table.setColumnWidth(1, 40)
        hdr.setSectionResizeMode(2, QHeaderView.Fixed)
        self.list_table.setColumnWidth(2, 92)
        hdr.setSectionResizeMode(3, QHeaderView.Stretch)
        hdr.setSectionResizeMode(4, QHeaderView.Interactive)
        self.list_table.setColumnWidth(4, 115)
        hdr.setSectionResizeMode(5, QHeaderView.Fixed)
        self.list_table.setColumnWidth(5, 175)
        hdr.setSectionResizeMode(6, QHeaderView.Fixed)
        self.list_table.setColumnWidth(6, 185)
        self.view_stack.addWidget(self.list_table)

        rv.addWidget(self.view_stack, 1)
        outer.addWidget(right_col, 1)

        self._switch_source_mode(0)
        self._rebuild_views()

    # ------------------------------------------------------------------ Drag & Drop
    def dragEnterEvent(self, e: QDragEnterEvent):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e: QDropEvent):
        paths = []
        for u in e.mimeData().urls():
            p = u.toLocalFile()
            if os.path.isfile(p) and Path(p).suffix.lower() in VIDEO_EXTS:
                paths.append(p)
            elif os.path.isdir(p):
                for root_d, _, files in os.walk(p):
                    for fn in sorted(files):
                        if Path(fn).suffix.lower() in VIDEO_EXTS:
                            paths.append(os.path.join(root_d, fn))
        if paths:
            self.add_local_paths(paths)

    # ------------------------------------------------------------------ Theme & Modes
    def apply_theme(self, mode: str):
        self._theme_mode = mode
        t = ui_theme.get_tokens(mode)
        self.lbl_list_title.setStyleSheet(
            f"font-size: 14px; font-weight: 700; color: {t['text_primary']}; border: none; background: transparent;"
        )
        self.lbl_stats.setStyleSheet(
            f"font-size: 11.5px; color: {t['text_secondary']}; font-weight: 600; border: none; background: transparent;"
        )
        self.lbl_batch_status.setStyleSheet(
            f"font-size: 11.5px; color: {t['text_muted']}; border: none; background: transparent;"
        )
        self.lbl_batch_pct.setStyleSheet(
            f"font-size: 12px; font-weight: 700; color: {t['accent_tint_text']}; font-family: 'Cascadia Mono', Consolas; border: none; background: transparent;"
        )
        self.lbl_scan_tip.setStyleSheet(
            f"font-size: 10.5px; color: {t['text_muted']}; border: none; background: transparent;"
        )
        self.lbl_sync_note.setStyleSheet(
            f"font-size: 11px; color: {t['text_muted']}; background: {t['bg_subtle']}; "
            f"border: 1px solid {t['border_subtle']}; border-radius: 7px; padding: 6px 8px;"
        )
        self.btn_scan_channel.setStyleSheet(ui_theme.btn_tonal_css(mode, font_px=12, pad="5px 10px"))
        self.btn_add_links.setStyleSheet(ui_theme.btn_tonal_css(mode, font_px=12, pad="6px 10px"))
        self.btn_batch_add.setStyleSheet(ui_theme.btn_tonal_css(mode, font_px=12, pad="7px 10px"))
        self.btn_batch_dl_only.setStyleSheet(ui_theme.btn_primary_css(mode, font_px=12.5, pad="6px 12px"))
        self.btn_batch_dub_only.setStyleSheet(ui_theme.btn_tonal_css(mode, font_px=12, pad="5px 8px"))
        self.btn_batch_start.setStyleSheet(ui_theme.btn_subtle_css(mode, font_px=12, pad="5px 8px"))
        self.btn_batch_cancel.setStyleSheet(ui_theme.btn_danger_css(mode, font_px=12, pad="6px 10px"))
        self.btn_del_sel.setStyleSheet(ui_theme.btn_danger_css(mode, font_px=11.5, pad="5px 9px"))
        self.btn_del_all.setStyleSheet(ui_theme.btn_danger_css(mode, font_px=11.5, pad="5px 9px"))
        self.btn_toggle_view.setStyleSheet(ui_theme.btn_tonal_css(mode, font_px=11.5, pad="5px 10px"))
        self.btn_retry_err.setStyleSheet(ui_theme.btn_subtle_css(mode, font_px=11.5, pad="5px 9px"))
        self.btn_run_sel.setStyleSheet(ui_theme.btn_subtle_css(mode, font_px=11.5, pad="5px 9px"))
        self.btn_open_logs.setStyleSheet(ui_theme.btn_subtle_css(mode, font_px=11.5, pad="5px 9px"))
        self._switch_source_mode(self.src_stack.currentIndex())
        for card in self._cards.values():
            card.apply_theme(mode)
        for it in self.items:
            row = self._row_map.get(it.item_id)
            if row is not None:
                self._set_list_action_cell(row, 5, it, is_dub=False)
                self._set_list_action_cell(row, 6, it, is_dub=True)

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
            self.btn_toggle_view.setText("⊞ Lưới")
        else:
            self._view_mode = "grid"
            self.view_stack.setCurrentIndex(0)
            self.btn_toggle_view.setText("☰ Bảng")

    # ------------------------------------------------------------------ Input Actions
    def _browse_cookie_file(self):
        p, _ = QFileDialog.getOpenFileName(self, "Chọn file cookies.txt", "", "Cookie (*.txt);;Tất cả (*.*)")
        if p:
            self._custom_cookie_file = p
            self.btn_pick_cookie.setToolTip(f"Đang dùng: {p}")
            self._log(f"📄 Đã chọn file Cookie: {Path(p).name}")

    def _browse_out_dir(self):
        d = QFileDialog.getExistingDirectory(self, "Chọn thư mục cha lưu kết quả hàng loạt", self.ed_batch_out.text())
        if d:
            self.ed_batch_out.setText(d)

    def _open_login_browser(self):
        u = self.ed_channel_url.text().strip() or "douyin"
        self.btn_login_browser.setEnabled(False)
        self.btn_login_browser.setText("⏳ Đang mở...")
        self._login_worker = _LoginBrowserWorker(u)
        self._login_worker.log_sig.connect(self._log)
        self._login_worker.done_sig.connect(self._on_login_done)
        self._login_worker.start()

    def _on_login_done(self, ok: bool, msg: str):
        self.btn_login_browser.setEnabled(True)
        self.btn_login_browser.setText("🔐 Đăng nhập")
        if ok:
            self._log(f"✅ Đã lưu phiên đăng nhập trình duyệt: {msg}")
            QMessageBox.information(self, "Đã lưu phiên Cookie", f"Đã lưu phiên cookie thành công!\nBây giờ bạn có thể bấm '🔍 Quét trước' để quét kênh mượt mà.")
        else:
            QMessageBox.information(self, "Đăng nhập trình duyệt", msg)

    def _start_channel_scan(self):
        url = self.ed_channel_url.text().strip()
        if not url:
            QMessageBox.information(self, "Thiếu link kênh", "Vui lòng dán link kênh YouTube, TikTok, Douyin, FB Reels, Bilibili, Weibo hoặc Hongguo.")
            return
        if self._scan_worker and self._scan_worker.isRunning():
            return
        self.btn_scan_channel.setEnabled(False)
        self.btn_scan_channel.setText("⏳ Đang quét...")
        self.lbl_batch_status.setText("🔍 Đang quét danh sách video từ kênh...")
        self._scan_worker = _ChannelScanWorker(
            url=url,
            limit=int(self.cb_scan_limit.currentData() or 20),
            sort_by=str(self.cb_scan_sort.currentData() or "newest"),
            cookie_src=str(self.cb_cookie_src.currentData() or "auto"),
            cookie_file=self._custom_cookie_file,
            tr_titles=self.chk_tr_titles.isChecked(),
        )
        self._scan_worker.log_sig.connect(self._log)
        self._scan_worker.prog_sig.connect(lambda f: self.progress_batch.setValue(int(f * 1000)))
        self._scan_worker.done_sig.connect(self._on_scan_done)
        self._scan_worker.start()

    def _on_scan_done(self, new_items: list, err: str):
        self.btn_scan_channel.setEnabled(True)
        self.btn_scan_channel.setText("🔍 Quét trước")
        self.progress_batch.setValue(0)
        if err and not new_items:
            self.lbl_batch_status.setText(f"⚠ {err[:90]}")
            QMessageBox.warning(self, "Chưa quét được kênh", err)
            return
        if not new_items:
            self.lbl_batch_status.setText("Không tìm thấy video nào từ đường dẫn này.")
            return
        self._append_items(new_items)
        self.lbl_batch_status.setText(f"✔ Đã nạp {len(new_items)} video từ kênh — Bấm '⚡ Bắt đầu Tải & Lồng tiếng' để chạy!")

    def _add_pasted_links(self):
        raw = self.txt_multi_links.toPlainText().strip()
        items = channel_scanner.build_link_items(raw)
        if not items:
            QMessageBox.information(self, "Chưa có link hợp lệ", "Hãy dán ít nhất 1 đường dẫn bắt đầu bằng http:// hoặc https://")
            return
        self._append_items(items)
        self.txt_multi_links.clear()
        self.lbl_batch_status.setText(f"✔ Đã thêm {len(items)} link video vào hàng đợi.")

    def add_local_files_dialog(self):
        files, _ = QFileDialog.getOpenFileNames(
            self, "Chọn nhiều video trên máy", "", "Video (*.mp4 *.mkv *.mov *.avi *.webm *.flv *.m4v *.ts);;Tất cả (*.*)"
        )
        if files:
            self.add_local_paths(files)

    def add_local_folder_dialog(self):
        d = QFileDialog.getExistingDirectory(self, "Chọn thư mục chứa video")
        if not d:
            return
        paths = []
        for root_d, _, files in os.walk(d):
            for fn in sorted(files):
                if Path(fn).suffix.lower() in VIDEO_EXTS:
                    paths.append(os.path.join(root_d, fn))
        if not paths:
            QMessageBox.information(self, "Thư mục trống", "Không tìm thấy tệp video nào trong thư mục này.")
            return
        self.add_local_paths(paths)

    def add_local_paths(self, paths: list[str]):
        new_items = channel_scanner.build_local_items(paths)
        if new_items:
            self._append_items(new_items)
            self.lbl_batch_status.setText(f"✔ Đã thêm {len(new_items)} video có sẵn vào danh sách.")

    def _append_items(self, new_items: list[ChannelVideoItem]):
        existing = {it.item_id for it in self.items}
        added: list[ChannelVideoItem] = []
        for it in new_items:
            if it.item_id not in existing:
                self.items.append(it)
                existing.add(it.item_id)
                added.append(it)
        if not added:
            return
        self._rebuild_views()
        # Async thumbnail fetch for Grid View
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

    # ------------------------------------------------------------------ Rebuild Grid & List
    def _rebuild_views(self):
        # Clear Grid
        while self.grid_lay.count():
            child = self.grid_lay.takeAt(0)
            w_old = child.widget()
            if w_old is not None:
                w_old.hide()
                w_old.setParent(None)
                w_old.deleteLater()
        self._cards.clear()
        self._row_map.clear()

        if not self.items:
            empty = QLabel(
                "📺 Danh sách trống\n\n"
                "• Dán link kênh YouTube / TikTok / Douyin / Facebook Reels / Bilibili / Weibo / Hongguo ở cột trái rồi bấm '🔍 Quét trước'\n"
                "• Hoặc dán nhiều link video, hoặc kéo thả các tệp .mp4 / .mov / .mkv trực tiếp vào đây."
            )
            empty.setAlignment(Qt.AlignCenter)
            empty.setWordWrap(True)
            empty.setMinimumHeight(260)
            t = ui_theme.get_tokens(self._theme_mode)
            empty.setStyleSheet(f"color: {t['text_muted']}; font-size: 13px; padding: 36px; border: none; background: transparent;")
            self.grid_lay.addWidget(empty, 0, 0, 1, 3)
            self.list_table.setRowCount(0)
            self._update_stats()
            return

        cols = 3
        self.list_table.setRowCount(len(self.items))
        for idx, it in enumerate(self.items):
            # 1. Grid Card
            card = BatchVideoCard(idx + 1, it, theme_mode=self._theme_mode)
            card.checked_changed.connect(self._on_item_checked)
            card.play_requested.connect(self._play_video_modal)
            card.folder_requested.connect(video_player.open_in_folder)
            card.edit_requested.connect(self._send_item_to_tab1)
            self._cards[it.item_id] = card
            self.grid_lay.addWidget(card, idx // cols, idx % cols)

            # 2. List Row
            self._row_map[it.item_id] = idx
            chk_w = QWidget()
            chk_l = QHBoxLayout(chk_w)
            chk_l.setContentsMargins(10, 0, 0, 0)
            chk_b = QCheckBox()
            chk_b.setChecked(it.checked)
            chk_b.toggled.connect(lambda v, iid=it.item_id: self._on_item_checked(iid, v))
            chk_l.addWidget(chk_b)
            self.list_table.setCellWidget(idx, 0, chk_w)

            self.list_table.setItem(idx, 1, QTableWidgetItem(str(idx + 1)))
            glyph, plat_name, _ = PLATFORM_LABELS.get(it.platform, ("🌐", it.platform, "#0d9488"))
            self.list_table.setItem(idx, 2, QTableWidgetItem(f"{glyph} {plat_name}"))

            t_item = QTableWidgetItem(it.title_vi or it.title_orig)
            if it.title_orig and it.title_orig != it.title_vi:
                t_item.setToolTip(f"Tiêu đề gốc:\n{it.title_orig}")
            self.list_table.setItem(idx, 3, t_item)

            meta_str = " · ".join(x for x in (format_duration_mmss(it.duration_sec) if it.duration_sec else "", format_view_count(it.view_count)) if x)
            self.list_table.setItem(idx, 4, QTableWidgetItem(meta_str or "—"))

            self._set_list_action_cell(idx, 5, it, is_dub=False)
            self._set_list_action_cell(idx, 6, it, is_dub=True)

        for c in range(cols):
            self.grid_lay.setColumnStretch(c, 1)
        self._update_stats()

    def _set_list_action_cell(self, row: int, col: int, it: ChannelVideoItem, is_dub: bool):
        w = QWidget()
        h = QHBoxLayout(w)
        h.setContentsMargins(4, 4, 4, 4)
        h.setSpacing(4)
        bar = QProgressBar()
        bar.setRange(0, 100)
        bar.setFixedHeight(20)
        bar.setAlignment(Qt.AlignCenter)
        state = it.dub_state if is_dub else it.dl_state
        pct = it.dub_pct if is_dub else it.dl_pct
        path = it.dubbed_path if is_dub else it.local_path
        t = ui_theme.get_tokens(self._theme_mode)
        if state == "done":
            bar.setValue(100)
            bar.setFormat("100%")
            chunk = "#0d9488"
        elif state == "no_speech":
            bar.setValue(100)
            bar.setFormat("Không thoại")
            chunk = "#64748b"
        elif state == "error":
            bar.setValue(100)
            bar.setFormat("Lỗi")
            chunk = "#dc2626"
        elif state == "ready":
            bar.setValue(0)
            bar.setFormat("Chờ chỉnh & lồng")
            chunk = "#0d9488"
        elif state in ("downloading", "dubbing"):
            bar.setValue(max(2, min(99, int(pct))))
            bar.setFormat(f"{int(pct)}%")
            chunk = "#14b8a6"
        else:
            bar.setValue(0)
            bar.setFormat("Chờ lượt" if is_dub else "Chờ tải")
            chunk = t["border_control"]
        bar.setStyleSheet(
            f"QProgressBar {{ background: {t['bg_subtle']}; border: 1px solid {t['border_subtle']}; "
            f"border-radius: 5px; text-align: center; font-size: 10.5px; font-weight: 700; color: {t['text_primary']}; }}"
            f"QProgressBar::chunk {{ background: {chunk}; border-radius: 4px; }}"
        )
        b_dir = QPushButton("📂")
        b_dir.setFixedSize(24, 22)
        b_dir.setEnabled(bool(path and os.path.isfile(path)))
        b_dir.clicked.connect(lambda _c=False, p=path: video_player.open_in_folder(p))
        b_play = QPushButton("▶")
        b_play.setFixedSize(24, 22)
        b_play.setEnabled(bool(path and os.path.isfile(path)))
        b_play.clicked.connect(lambda _c=False, p=path: self._play_video_modal(p))
        h.addWidget(bar, 1)
        h.addWidget(b_dir)
        h.addWidget(b_play)
        if not is_dub:
            b_edit = QPushButton("✏")
            b_edit.setFixedSize(24, 22)
            b_edit.setToolTip("Đẩy video này sang Tab 1 chỉnh sub/logo/giọng chi tiết")
            b_edit.setEnabled(bool(path and os.path.isfile(path)))
            b_edit.clicked.connect(lambda _c=False, p=path: self._send_item_to_tab1(p))
            h.addWidget(b_edit)
        self.list_table.setCellWidget(row, col, w)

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

    def _remove_checked(self):
        if self._run_worker and self._run_worker.isRunning():
            return
        self.items = [it for it in self.items if not it.checked]
        self._rebuild_views()

    def _clear_all(self):
        if self._run_worker and self._run_worker.isRunning():
            return
        self.items.clear()
        self._rebuild_views()
        self.progress_batch.setValue(0)
        self.lbl_batch_pct.setText("0%")
        self.lbl_batch_status.setText("Danh sách trống · Quét kênh 7 nền tảng hoặc thêm video để bắt đầu")

    def _update_stats(self):
        tot = len(self.items)
        dl_ok = sum(1 for x in self.items if x.dl_state == "done")
        dl_run = sum(1 for x in self.items if x.dl_state == "downloading")
        dl_err = sum(1 for x in self.items if x.dl_state == "error")
        dub_ok = sum(1 for x in self.items if x.dub_state in ("done", "no_speech"))
        dub_run = sum(1 for x in self.items if x.dub_state == "dubbing")
        dub_err = sum(1 for x in self.items if x.dub_state == "error")
        self.lbl_stats.setText(
            f"Tổng: {tot}  ·  Tải về: {dl_ok} ✅  {dl_run} ⏳  {dl_err} ❌  ·  "
            f"Lồng tiếng: {dub_ok} ✅  {dub_run} ⏳  {dub_err} ❌"
        )

    # ------------------------------------------------------------------ 2-Stage Execution
    def _send_item_to_tab1(self, path: str):
        if path and os.path.isfile(path):
            self.send_to_dubber.emit(path, False)

    def _start_processing(self, mode: str = "all", run_stage: str = "both"):
        if self._run_worker and self._run_worker.isRunning():
            return
        if not self.items:
            QMessageBox.information(self, "Danh sách trống", "Vui lòng quét kênh, dán link hoặc thêm video trước.")
            return

        if run_stage == "download_only":
            checked_items = [x for x in self.items if x.checked]
            pool_src = checked_items if checked_items else list(self.items)
            targets = [x for x in pool_src if x.dl_state != "done" or not (x.local_path and os.path.isfile(x.local_path))]
            if not targets:
                QMessageBox.information(
                    self,
                    "Đã tải đủ vào Hàng Chờ",
                    "Toàn bộ video đã chọn đều đã có sẵn trên máy!\n"
                    "👉 Bấm '✏' trên từng video để chỉnh sửa chi tiết ở Tab 1, hoặc bấm '🎙 Lồng Hàng Chờ' để lồng tiếng hàng loạt.",
                )
                return
        elif run_stage == "dub_only":
            checked_items = [x for x in self.items if x.checked]
            pool_src = checked_items if checked_items else list(self.items)
            targets = [
                x for x in pool_src
                if x.local_path and os.path.isfile(x.local_path) and x.dub_state not in ("done", "no_speech")
            ]
            if not targets:
                QMessageBox.information(
                    self,
                    "Chưa có video sẵn sàng trong Hàng Chờ",
                    "Chưa có video nào đã tải xong (chưa lồng tiếng) trong danh sách.\n"
                    "👉 Hãy bấm '⬇ Tải vào Hàng Chờ' trước rồi điều chỉnh và bấm '🎙 Lồng Hàng Chờ'.",
                )
                return
        elif mode == "errors":
            targets = [x for x in self.items if x.dl_state == "error" or x.dub_state == "error"]
            if not targets:
                QMessageBox.information(self, "Không có mục lỗi", "Hiện tại không có video nào bị lỗi để chạy lại.")
                return
            for x in targets:
                if x.dl_state == "error":
                    x.dl_state = "pending"
                    x.dl_pct = 0
                x.dub_state = "waiting"
                x.dub_pct = 0
                x.error_msg = ""
        elif mode == "selected":
            targets = [x for x in self.items if x.checked]
            if not targets:
                QMessageBox.information(self, "Chưa tích chọn video", "Hãy tích chọn ít nhất 1 video ở góc trên thẻ/bảng.")
                return
        else:
            targets = [x for x in self.items if x.dub_state not in ("done", "no_speech")]
            if not targets:
                targets = list(self.items)

        settings = self._get_settings()
        qm = encoder_queue.get_queue_manager()
        if qm is not None:
            self._enqueue_targets_to_central_queue(targets, settings, run_stage)
            return

        self.btn_batch_dl_only.setEnabled(False)
        self.btn_batch_dub_only.setEnabled(False)
        self.btn_batch_start.setEnabled(False)
        self.btn_retry_err.setEnabled(False)
        self.btn_run_sel.setEnabled(False)
        self.btn_batch_cancel.setEnabled(True)
        self.progress_batch.setValue(0)
        self.lbl_batch_pct.setText("0%")

        self._run_worker = _ProducerConsumerWorker(
            items=targets,
            settings=settings,
            out_dir=self.ed_batch_out.text().strip(),
            save_mode=str(self.cb_save_mode.currentData() or "job_folder"),
            dl_threads=int(self.sp_dl_threads.value()),
            dub_threads=int(self.sp_dub_threads.value()),
            cookie_src=str(self.cb_cookie_src.currentData() or "auto"),
            cookie_file=self._custom_cookie_file,
            run_stage=run_stage,
        )
        self._run_worker.log_sig.connect(self._log)
        self._run_worker.item_dl_sig.connect(self._on_item_dl)
        self._run_worker.item_dub_sig.connect(self._on_item_dub)
        self._run_worker.overall_sig.connect(self._on_overall)
        self._run_worker.done_sig.connect(self._on_run_done)
        self._run_worker.start()

    def _enqueue_targets_to_central_queue(self, targets: list[ChannelVideoItem], settings: Settings, run_stage: str):
        settings_snap = copy.deepcopy(settings)
        out_dir = self.ed_batch_out.text().strip()
        save_mode = str(self.cb_save_mode.currentData() or "job_folder")
        cookie_src = str(self.cb_cookie_src.currentData() or "auto")
        cookie_file = self._custom_cookie_file

        base_dir = out_dir or str(Path.home() / "Downloads" / "VideoDubber_Batch")
        if save_mode == "job_folder":
            stamp = datetime.datetime.now().strftime("Job_%Y%m%d_%H%M%S")
            run_dir = os.path.join(base_dir, stamp)
        else:
            run_dir = base_dir
        dl_dir = os.path.join(run_dir, "downloads")
        dub_dir = os.path.join(run_dir, "dubbed")
        os.makedirs(dl_dir, exist_ok=True)
        os.makedirs(dub_dir, exist_ok=True)

        total = len(targets)
        tracker = {"done": 0, "ok": 0, "no_speech": 0, "err": 0}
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

        if run_stage == "download_only":
            cat_lbl = "📺 Tải Kênh Hàng Loạt"
        elif run_stage == "dub_only":
            cat_lbl = "🎙 Lồng Kênh Hàng Loạt"
        else:
            cat_lbl = "📺 Tải & Lồng Hàng Loạt"

        tts_lbl = "OmniVoice AI" if settings_snap.tts_engine == "omnivoice" else "Edge Neural"

        for idx, it in enumerate(targets, 1):
            title_lbl = (it.title_vi or it.title_orig or f"Video #{idx}").strip()
            if run_stage == "download_only":
                preset_txt = f"Chỉ tải về ({it.platform}) ➔ {Path(dl_dir).parent.name}"
            else:
                preset_txt = f"{settings_snap.source_lang}→{settings_snap.target_lang} · {tts_lbl}"

            def _make_item_callbacks(item_ref: ChannelVideoItem, item_idx: int):
                def _runner(log_cb, prog_cb, cancel_cb):
                    p_local = item_ref.local_path
                    need_dl = run_stage in ("download_only", "both") and not (
                        item_ref.source_type == "local"
                        or (p_local and os.path.isfile(p_local) and os.path.getsize(p_local) > 4096)
                    )
                    if need_dl:
                        log_cb(f"[{item_idx}/{total}] ⬇ Đang tải ({item_ref.platform}): {title_lbl[:55]}")
                        p_local = channel_scanner.download_video_for_batch(
                            item_ref,
                            dl_dir,
                            cookie_source=cookie_src,
                            cookie_file=cookie_file,
                            log=log_cb,
                            progress_cb=lambda pct: prog_cb(
                                "⬇ Tải video",
                                (float(pct) / 100.0) * (1.0 if run_stage == "download_only" else 0.16),
                            ),
                            cancelled=cancel_cb,
                        )
                        item_ref.local_path = p_local

                    if run_stage == "download_only":
                        return {
                            "status": "dl_only",
                            "local_path": p_local,
                            "dubbed_path": "",
                            "output": p_local,
                        }

                    if not p_local or not os.path.isfile(p_local):
                        raise FileNotFoundError("Không tìm thấy tệp video đã tải để lồng tiếng.")

                    dl_offset = 0.16 if run_stage == "both" else 0.0
                    dub_span = 1.0 - dl_offset

                    def _stage_prog(st_name: str, frac: float):
                        lo, hi = stage_bands.get(st_name, (0.50, 0.96))
                        sub_f = lo + (hi - lo) * max(0.0, min(1.0, float(frac)))
                        prog_cb(st_name, dl_offset + dub_span * sub_f)

                    cb = pipeline.Callbacks(log=log_cb, progress=_stage_prog, cancelled=cancel_cb)
                    try:
                        segs, _src_l = pipeline.analyze(p_local, settings_snap, cb)
                        if cancel_cb():
                            raise InterruptedError("Đã hủy")
                        if save_mode == "beside_source" and item_ref.source_type == "local":
                            out_p = str(Path(p_local).with_name(f"{Path(p_local).stem}_{settings_snap.target_lang}_dub.mp4"))
                        else:
                            out_p = os.path.join(dub_dir, f"{Path(p_local).stem}_{settings_snap.target_lang}_dub.mp4")
                        final_out = str(pipeline.render(p_local, settings_snap, segs, cb=cb, output=out_p))
                        return {
                            "status": "ok",
                            "local_path": p_local,
                            "dubbed_path": final_out,
                            "output": final_out,
                        }
                    except pipeline.NoSpeechError as ns_e:
                        log_cb(f"🎵 Không có thoại (chỉ nhạc nền): {Path(p_local).name}")
                        return {
                            "status": "no_speech",
                            "local_path": p_local,
                            "dubbed_path": "",
                            "output": p_local,
                            "msg": str(ns_e),
                        }

                def _on_prog(pct: float, stage_lbl: str):
                    if "Tải video" in stage_lbl:
                        dl_p = pct if run_stage == "download_only" else min(99.0, pct / 0.16)
                        self._on_item_dl(item_ref.item_id, "downloading", int(round(dl_p)), "", "")
                    else:
                        if item_ref.dl_state != "done" and item_ref.local_path:
                            self._on_item_dl(item_ref.item_id, "done", 100, item_ref.local_path, "")
                        self._on_item_dub(item_ref.item_id, "dubbing", int(max(4, min(98, round(pct)))), "", "")

                def _on_done(res: dict):
                    if not isinstance(res, dict):
                        return
                    lp = str(res.get("local_path") or item_ref.local_path or "")
                    if lp:
                        self._on_item_dl(item_ref.item_id, "done", 100, lp, "")
                    st = res.get("status")
                    if st == "dl_only":
                        self._on_item_dub(item_ref.item_id, "ready", 0, "", "")
                        tracker["ok"] += 1
                    elif st == "no_speech":
                        self._on_item_dub(item_ref.item_id, "no_speech", 100, "", str(res.get("msg") or ""))
                        tracker["no_speech"] += 1
                    else:
                        dp = str(res.get("dubbed_path") or "")
                        self._on_item_dub(item_ref.item_id, "done", 100, dp, "")
                        tracker["ok"] += 1
                    tracker["done"] += 1
                    self._on_overall(
                        tracker["done"] / float(max(1, total)),
                        f"Hàng Chờ hoàn tất [{tracker['done']}/{total}]: {title_lbl[:42]}",
                    )

                def _on_err(err_msg: str):
                    is_cancel = err_msg == "CANCELLED"
                    if run_stage == "download_only" or not (item_ref.local_path and os.path.isfile(item_ref.local_path)):
                        self._on_item_dl(item_ref.item_id, "pending" if is_cancel else "error", 0, "", "" if is_cancel else err_msg)
                    if run_stage != "download_only":
                        self._on_item_dub(item_ref.item_id, "waiting" if is_cancel else "error", 0, "", "" if is_cancel else err_msg)
                    if not is_cancel:
                        tracker["err"] += 1
                    tracker["done"] += 1
                    self._on_overall(
                        tracker["done"] / float(max(1, total)),
                        f"{'Đã hủy' if is_cancel else 'Lỗi'} [{tracker['done']}/{total}]: {title_lbl[:40]}",
                    )

                return _runner, _on_prog, _on_done, _on_err

            r_fn, p_fn, d_fn, e_fn = _make_item_callbacks(it, idx)
            encoder_queue.enqueue_task(
                category=cat_lbl,
                title=title_lbl,
                source_label=it.local_path or it.url,
                preset_summary=preset_txt,
                runner_fn=r_fn,
                output_target=run_dir,
                is_gpu_heavy=(run_stage != "download_only"),
                on_complete_ui=d_fn,
                on_error_ui=e_fn,
                on_progress_ui=p_fn,
            )

        self.progress_batch.setValue(0)
        self.lbl_batch_pct.setText("0%")
        self.lbl_batch_status.setText(
            f"🎞 Đã đẩy {total} video sang Hàng Chờ Trung Tâm — Mở tab '🎞 Hàng Chờ' để Bắt đầu / Tạm dừng / Sắp xếp!"
        )

    def _cancel_processing(self):
        if self._run_worker and self._run_worker.isRunning():
            self._run_worker.cancel()
            self.lbl_batch_status.setText("⏹ Đang dừng an toàn các luồng tải & lồng tiếng...")
            return
        qm = encoder_queue.get_queue_manager()
        if qm is not None:
            qm.pause_queue()
            self.lbl_batch_status.setText("⏸ Đã tạm dừng Hàng Chờ Trung Tâm (0% CPU/GPU).")

    def _on_item_dl(self, item_id: str, state: str, pct: int, local_path: str, err: str):
        for it in self.items:
            if it.item_id == item_id:
                it.dl_state = state
                it.dl_pct = pct
                if local_path:
                    it.local_path = local_path
                if err:
                    it.error_msg = err
                if item_id in self._cards:
                    self._cards[item_id].refresh_state()
                if item_id in self._row_map:
                    self._set_list_action_cell(self._row_map[item_id], 5, it, is_dub=False)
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
                if item_id in self._cards:
                    self._cards[item_id].refresh_state()
                if item_id in self._row_map:
                    self._set_list_action_cell(self._row_map[item_id], 6, it, is_dub=True)
                break
        self._update_stats()

    def _on_overall(self, frac: float, msg: str):
        f = max(0.0, min(1.0, float(frac)))
        self.progress_batch.setValue(int(round(f * 1000)))
        self.lbl_batch_pct.setText(f"{f * 100:.0f}%")
        self.lbl_batch_status.setText(msg)

    def _on_run_done(self, ok: int, no_speech: int, err: int, cancelled: bool):
        self.btn_batch_dl_only.setEnabled(True)
        self.btn_batch_dub_only.setEnabled(True)
        self.btn_batch_start.setEnabled(True)
        self.btn_retry_err.setEnabled(True)
        self.btn_run_sel.setEnabled(True)
        self.btn_batch_cancel.setEnabled(False)
        status = (
            f"⏹ Đã dừng · Thành công: {ok} · Không có thoại: {no_speech} · Lỗi: {err}"
            if cancelled
            else f"✅ Hoàn tất · Thành công: {ok} · Không có thoại: {no_speech} · Lỗi: {err}"
        )
        self.lbl_batch_status.setText(status)
        self._log(status)

    def _play_video_modal(self, path: str):
        if not path or not os.path.isfile(path):
            return
        dlg = video_player.VideoPlayerDialog(path, parent=self, theme_mode=self._theme_mode)
        self._open_players = [p for p in self._open_players if p.isVisible()]
        self._open_players.append(dlg)
        dlg.show()

    def _log(self, msg: str):
        self._append_global_log(msg)
