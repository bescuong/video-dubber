"""Studio v3.0 PySide6 Panels & Dialogs for Stages 1–4:
- `VoiceRecorderDialog`: Live Windows Microphone voice recorder + Personal Voice Vault
- `DownloaderTab`      : 1,800+ Site Downloader (yt-dlp + aria2 + gallery-dl + Playlists + Live Chat + Extension)
- `ContentStudioTab`   : AI Shorts Clipper, AI Movie Recap, Text-Based Video Editor, GPU Frame & 3-Stem Tools
- `SocialEcosystemTab` : Multi-Account Browser Sign-In, Trending Hunter, Video Uploader, Library & Analytics
"""
from __future__ import annotations

import copy
import os
import subprocess
import sys
import tempfile
import time
import webbrowser
from pathlib import Path
from typing import Callable, Dict, List, Optional

from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from . import (
    bandit_sep,
    bgm_studio,
    channel_tracker,
    config,
    content_tools,
    copyright_shield,
    encoder_queue,
    recap_roi_dialog,
    review_studio_ui,
    ui_theme,
    downloader,
    llm_engine,
    media,
    omnivoice_tts,
    reup,
    social_hub,
    voice_recorder,
    watermark,
)


def _open_file_or_folder(path_str: str):
    p = Path(path_str)
    if not p.exists():
        return
    if sys.platform == "win32":
        if p.is_file():
            subprocess.Popen(["explorer", "/select,", str(p)])
        else:
            os.startfile(str(p))  # type: ignore[attr-defined]


def _play_media_default(path_str: str):
    if os.path.exists(path_str) and sys.platform == "win32":
        os.startfile(path_str)  # type: ignore[attr-defined]


_LIVE_QTHREADS: set[QThread] = set()


def keep_qthread_alive(th: QThread):
    """Hold a strong Python reference to `th` until Qt's C++ OS thread has completely finished exiting,
    preventing `qFatal('QThread: Destroyed while thread is still running')` crashes."""
    _LIVE_QTHREADS.add(th)
    th.finished.connect(lambda t=th: QTimer.singleShot(600, lambda: _LIVE_QTHREADS.discard(t)))


class GenericTaskWorker(QThread):
    """Reusable background QThread for non-blocking studio tasks."""
    log_sig = Signal(str)
    prog_sig = Signal(float)
    done_sig = Signal(object)
    err_sig = Signal(str)

    def __init__(self, fn: Callable, *args, **kwargs):
        super().__init__()
        keep_qthread_alive(self)
        self.fn = fn
        self.args = args
        self.kwargs = kwargs
        self._cancelled = False

    def cancel(self):
        self._cancelled = True

    def is_cancelled(self) -> bool:
        return self._cancelled

    def run(self):
        try:
            res = self.fn(
                *self.args,
                log=self.log_sig.emit,
                progress=self.prog_sig.emit,
                cancelled=self.is_cancelled,
                **self.kwargs,
            )
            self.done_sig.emit(res)
        except InterruptedError:
            self.err_sig.emit("⏹ Đã dừng tác vụ theo yêu cầu.")
        except Exception as e:
            self.err_sig.emit(str(e))


# =============================================================================
# 1. MICROPHONE VOICE RECORDER DIALOG (`🎙 Thu giọng của tôi...`)
# =============================================================================
class VoiceRecorderDialog(QDialog):
    """Record 10s personal voice sample on Microphone, check SNR/volume, and manage Saved Voices."""
    voices_changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("🎙 Thu Giọng Của Tôi & Kho Giọng Cá Nhân (OmniVoice 600+ Ngôn ngữ)")
        self.resize(700, 560)

        self._recorder: Optional[voice_recorder.WinMMRecorder] = None
        self._raw_pcm = None
        self._processed_pcm = None
        self._tmp_wav = str(Path(tempfile.gettempdir()) / "vd_mic_preview.wav")
        mode = getattr(parent, "_theme_mode", None) or ui_theme.load_theme_mode()
        t = ui_theme.get_tokens(mode)
        self.setStyleSheet(ui_theme.build_app_stylesheet(mode))

        lay = QVBoxLayout(self)
        lay.setSpacing(10)

        tip = QLabel(
            "💡 Đọc đoạn văn mẫu bên dưới trong khoảng 8–12 giây ở nơi yên tĩnh. "
            "Điểm vượt trội: Bản thu tiếng Việt của bạn dùng được để lồng tiếng sang cả Tiếng Việt lẫn 600+ ngoại ngữ (Anh, Nhật, Hàn, Trung...)!"
        )
        tip.setWordWrap(True)
        tip.setStyleSheet(ui_theme.info_banner_css(mode, font_px=12.0, pad="8px 12px"))
        lay.addWidget(tip)

        mic_row = QHBoxLayout()
        self.cb_mic = QComboBox()
        for dev_id, dev_name in voice_recorder.list_microphones():
            self.cb_mic.addItem(dev_name, dev_id)
        mic_row.addWidget(QLabel("Chọn Micro:"))
        mic_row.addWidget(self.cb_mic, 1)
        lay.addLayout(mic_row)

        script_box = QGroupBox("Đoạn văn mẫu gợi ý để đọc (hoặc bạn có thể nói tự nhiên 10 giây)")
        sb_v = QVBoxLayout(script_box)
        lbl_passage = QLabel(f"“{voice_recorder.SAMPLE_READING_PASSAGE_VI}”")
        lbl_passage.setWordWrap(True)
        lbl_passage.setFont(QFont("Segoe UI", 11, QFont.Bold))
        lbl_passage.setStyleSheet(f"color:{t['text_primary']}; padding:6px; background:transparent; border:none;")
        sb_v.addWidget(lbl_passage)
        lay.addWidget(script_box)

        vu_row = QHBoxLayout()
        self.lbl_timer = QLabel("⏱ 00.0s")
        self.lbl_timer.setFont(QFont("Consolas", 12, QFont.Bold))
        self.vu_bar = QProgressBar()
        self.vu_bar.setRange(0, 100)
        self.vu_bar.setValue(0)
        self.vu_bar.setFormat("Âm lượng Micro: %p%")
        vu_row.addWidget(self.lbl_timer)
        vu_row.addWidget(self.vu_bar, 1)
        lay.addLayout(vu_row)

        rec_btns = QHBoxLayout()
        self.btn_rec = QPushButton("🔴 Bắt đầu Thu âm")
        self.btn_rec.setCursor(Qt.PointingHandCursor)
        self.btn_rec.setStyleSheet(ui_theme.btn_danger_css(mode, font_px=12.5, pad="8px 16px"))
        self.btn_rec.clicked.connect(self._toggle_record)

        self.btn_play = QPushButton("▶ Nghe lại bản vừa thu")
        self.btn_play.setEnabled(False)
        self.btn_play.clicked.connect(self._play_recorded)

        self.ed_voice_name = QLineEdit()
        self.ed_voice_name.setPlaceholderText("Đặt tên giọng (VD: Giọng Minh Review)...")

        self.btn_save = QPushButton("💾 Lưu vào Kho giọng")
        self.btn_save.setEnabled(False)
        self.btn_save.setCursor(Qt.PointingHandCursor)
        self.btn_save.setStyleSheet(ui_theme.btn_primary_css(mode, font_px=12.5, pad="8px 14px"))
        self.btn_save.clicked.connect(self._save_voice)

        rec_btns.addWidget(self.btn_rec)
        rec_btns.addWidget(self.btn_play)
        rec_btns.addWidget(self.ed_voice_name, 1)
        rec_btns.addWidget(self.btn_save)
        lay.addLayout(rec_btns)

        self.lbl_diag = QLabel("Nhấn '🔴 Bắt đầu Thu âm' để bắt đầu.")
        self.lbl_diag.setWordWrap(True)
        self.lbl_diag.setStyleSheet(f"color:{t['text_secondary']}; font-size:12px; background:transparent;")
        lay.addWidget(self.lbl_diag)

        vault_box = QGroupBox("📚 Kho Giọng Đã Lưu Trên Máy")
        vb_v = QVBoxLayout(vault_box)
        self.tbl_voices = QTableWidget(0, 3)
        self.tbl_voices.setHorizontalHeaderLabels(["Tên giọng đã lưu", "Thời lượng", "Đường dẫn tệp mẫu"])
        self.tbl_voices.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.tbl_voices.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.tbl_voices.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        vb_v.addWidget(self.tbl_voices, 1)

        v_btns = QHBoxLayout()
        btn_listen_saved = QPushButton("🔊 Nghe lại bản gốc đã chọn")
        btn_listen_saved.clicked.connect(self._listen_saved_voice)
        btn_import_wav = QPushButton("📂 Nhập thêm từ file .wav/.mp3...")
        btn_import_wav.clicked.connect(self._import_external_voice)
        btn_del_saved = QPushButton("🗑 Xóa giọng đã chọn")
        btn_del_saved.clicked.connect(self._delete_selected_voice)
        v_btns.addWidget(btn_listen_saved)
        v_btns.addWidget(btn_import_wav)
        v_btns.addWidget(btn_del_saved)
        v_btns.addStretch(1)
        btn_close = QPushButton("Đóng")
        btn_close.clicked.connect(self.accept)
        v_btns.addWidget(btn_close)
        vb_v.addLayout(v_btns)
        lay.addWidget(vault_box, 1)

        self._ui_timer = QTimer(self)
        self._ui_timer.setInterval(80)
        self._ui_timer.timeout.connect(self._poll_vu)
        self._refresh_vault_table()

    def _toggle_record(self):
        if self._recorder is None:
            dev_id = int(self.cb_mic.currentData() if self.cb_mic.currentData() is not None else -1)
            self._recorder = voice_recorder.WinMMRecorder(device_id=dev_id, sr=44100)
            self._recorder.start()
            self._ui_timer.start()
            self.btn_rec.setText("⏹ Dừng Thu âm")
            self.btn_play.setEnabled(False)
            self.btn_save.setEnabled(False)
            self.lbl_diag.setText("🎙 Đang thu âm... Hãy đọc rõ ràng vào Micro (khoảng 8–12 giây).")
        else:
            self._ui_timer.stop()
            pcm = self._recorder.stop()
            self._recorder = None
            self.btn_rec.setText("🔴 Thu lại")
            self.vu_bar.setValue(0)
            ok, msgs, clean_y = voice_recorder.analyze_recording_quality(pcm, 44100)
            self._processed_pcm = clean_y
            self.lbl_diag.setText("\n".join(msgs))
            if ok and clean_y.size > 0:
                import wave
                import numpy as np
                pcm16 = (np.clip(clean_y, -0.99, 0.99) * 32767.0).astype(np.int16)
                with wave.open(self._tmp_wav, "wb") as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)
                    wf.setframerate(44100)
                    wf.writeframes(pcm16.tobytes())
                self.btn_play.setEnabled(True)
                self.btn_save.setEnabled(True)

    def _poll_vu(self):
        if self._recorder is not None:
            self.vu_bar.setValue(int(min(100, self._recorder.current_level * 100)))
            self.lbl_timer.setText(f"⏱ {self._recorder.elapsed_sec:04.1f}s")

    def _play_recorded(self):
        if os.path.isfile(self._tmp_wav) and sys.platform == "win32":
            import winsound
            winsound.PlaySound(self._tmp_wav, winsound.SND_FILENAME | winsound.SND_ASYNC)

    def _save_voice(self):
        if self._processed_pcm is None or self._processed_pcm.size == 0:
            return
        nm = self.ed_voice_name.text().strip()
        if not nm:
            QMessageBox.warning(self, "Thiếu tên giọng", "Hãy nhập một cái tên cho giọng đọc (ví dụ: Giọng Nam Review).")
            return
        entry = voice_recorder.save_voice_profile(nm, self._processed_pcm, 44100)
        self.ed_voice_name.clear()
        self._refresh_vault_table()
        self.voices_changed.emit()
        QMessageBox.information(
            self, "Đã lưu giọng",
            f"✅ Đã lưu '{entry['name']}' ({entry['duration']}s)!\n"
            "Giọng này đã xuất hiện ngay trong danh sách Kiểu giọng AI (OmniVoice)."
        )

    def _import_external_voice(self):
        p, _ = QFileDialog.getOpenFileName(self, "Chọn file giọng mẫu sạch (4–15 giây)", "", "Audio (*.wav *.mp3 *.m4a *.flac)")
        if not p:
            return
        nm, ok = QInputDialog.getText(self, "Đặt tên giọng", "Nhập tên hiển thị cho giọng này:", text=Path(p).stem)
        if not ok or not nm.strip():
            return
        from . import media
        y = media.load_audio(p, 44100, 1)[0][: 44100 * 18]
        voice_recorder.save_voice_profile(nm.strip(), y, 44100)
        self._refresh_vault_table()
        self.voices_changed.emit()

    def _refresh_vault_table(self):
        voices = voice_recorder.list_saved_voices()
        self.tbl_voices.setRowCount(0)
        for v in voices:
            r = self.tbl_voices.rowCount()
            self.tbl_voices.insertRow(r)
            it = QTableWidgetItem(f"🎙 {v['name']}")
            it.setData(Qt.UserRole, v)
            self.tbl_voices.setItem(r, 0, it)
            self.tbl_voices.setItem(r, 1, QTableWidgetItem(f"{v.get('duration', 0):.1f}s"))
            self.tbl_voices.setItem(r, 2, QTableWidgetItem(v.get("wav_path", "")))

    def _listen_saved_voice(self):
        r = self.tbl_voices.currentRow()
        if r < 0:
            return
        v = self.tbl_voices.item(r, 0).data(Qt.UserRole)
        if v and os.path.isfile(v.get("wav_path", "")) and sys.platform == "win32":
            import winsound
            winsound.PlaySound(v["wav_path"], winsound.SND_FILENAME | winsound.SND_ASYNC)

    def _delete_selected_voice(self):
        r = self.tbl_voices.currentRow()
        if r < 0:
            return
        v = self.tbl_voices.item(r, 0).data(Qt.UserRole)
        if not v:
            return
        if QMessageBox.question(self, "Xóa giọng đã lưu", f"Bạn có chắc muốn xóa giọng '{v['name']}'?") == QMessageBox.Yes:
            voice_recorder.delete_saved_voice(v["id"])
            self._refresh_vault_table()
            self.voices_changed.emit()


# =============================================================================
# 2. DOWNLOADER TAB (`⬇ Tải Đa Nền Tảng 1.800+ Trang`)
# =============================================================================
class StreamPickerDialog(QDialog):
    """Exact Video + Audio stream picker (`Chọn luồng...`: Codec H.264/VP9/AV1, HDR, Language, Size)."""

    def __init__(self, streams: List[dict], parent=None):
        super().__init__(parent)
        self.setWindowTitle("🎛 Chọn Đúng Luồng Video & Âm Thanh (Codec / HDR / Ngôn ngữ)")
        self.resize(760, 480)
        self.selected_spec = ""
        mode = getattr(parent, "_theme_mode", None) or ui_theme.load_theme_mode()
        self.setStyleSheet(ui_theme.build_app_stylesheet(mode))

        lay = QVBoxLayout(self)
        lay.addWidget(QLabel("Chọn 1 luồng Hình ảnh (Video) và 1 luồng Âm thanh (Audio):"))

        self.tbl_v = QTableWidget(0, 6)
        self.tbl_v.setHorizontalHeaderLabels(["Mã ID", "Độ phân giải", "FPS / HDR", "Codec hình", "Định dạng", "Dung lượng"])
        self.tbl_v.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.tbl_v.setSelectionBehavior(QTableWidget.SelectRows)

        self.tbl_a = QTableWidget(0, 5)
        self.tbl_a.setHorizontalHeaderLabels(["Mã ID", "Ngôn ngữ", "Codec tiếng", "Bitrate", "Dung lượng"])
        self.tbl_a.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.tbl_a.setSelectionBehavior(QTableWidget.SelectRows)

        for s in streams:
            if s["vcodec"] != "none":
                r = self.tbl_v.rowCount()
                self.tbl_v.insertRow(r)
                self.tbl_v.setItem(r, 0, QTableWidgetItem(s["format_id"]))
                self.tbl_v.setItem(r, 1, QTableWidgetItem(f"{s['height']}p" if s["height"] else "Video"))
                self.tbl_v.setItem(r, 2, QTableWidgetItem(f"{int(s['fps'])}fps · {s['dynamic_range']}"))
                self.tbl_v.setItem(r, 3, QTableWidgetItem(s["vcodec"]))
                self.tbl_v.setItem(r, 4, QTableWidgetItem(s["ext"]))
                self.tbl_v.setItem(r, 5, QTableWidgetItem(f"{s['size_mb']} MB" if s["size_mb"] else "—"))
            if s["acodec"] != "none" and s["vcodec"] == "none":
                r = self.tbl_a.rowCount()
                self.tbl_a.insertRow(r)
                self.tbl_a.setItem(r, 0, QTableWidgetItem(s["format_id"]))
                self.tbl_a.setItem(r, 1, QTableWidgetItem(s["language"] or "Gốc"))
                self.tbl_a.setItem(r, 2, QTableWidgetItem(s["acodec"]))
                self.tbl_a.setItem(r, 3, QTableWidgetItem(f"{int(s['tbr'])} kbps" if s["tbr"] else "—"))
                self.tbl_a.setItem(r, 4, QTableWidgetItem(f"{s['size_mb']} MB" if s["size_mb"] else "—"))

        lay.addWidget(QLabel("🎞 Luồng Hình Ảnh (Video Streams):"))
        lay.addWidget(self.tbl_v, 2)
        lay.addWidget(QLabel("🔊 Luồng Âm Thanh (Audio Streams):"))
        lay.addWidget(self.tbl_a, 1)

        btns = QHBoxLayout()
        btns.addStretch(1)
        b_ok = QPushButton("✅ Dùng luồng này")
        b_ok.setCursor(Qt.PointingHandCursor)
        b_ok.setStyleSheet(ui_theme.btn_primary_css(mode, font_px=12.5, pad="7px 16px"))
        b_ok.clicked.connect(self._accept_sel)
        b_cancel = QPushButton("Hủy")
        b_cancel.clicked.connect(self.reject)
        btns.addWidget(b_ok)
        btns.addWidget(b_cancel)
        lay.addLayout(btns)

    def _accept_sel(self):
        vr = self.tbl_v.currentRow()
        ar = self.tbl_a.currentRow()
        vid = self.tbl_v.item(vr, 0).text() if vr >= 0 else ""
        aid = self.tbl_a.item(ar, 0).text() if ar >= 0 else ""
        if vid and aid:
            self.selected_spec = f"{vid}+{aid}"
        elif vid or aid:
            self.selected_spec = vid or aid
        self.accept()


class PlaylistPickerDialog(QDialog):
    """Playlist & Channel video selector — already-downloaded videos are greyed out & unticked!"""

    def __init__(self, title: str, entries: List[dict], parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"📋 Danh sách phát / Kênh: {title} ({len(entries)} mục)")
        self.resize(780, 520)
        self.chosen_entries: List[dict] = []
        mode = getattr(parent, "_theme_mode", None) or ui_theme.load_theme_mode()
        self.setStyleSheet(ui_theme.build_app_stylesheet(mode))

        lay = QVBoxLayout(self)
        new_cnt = sum(1 for e in entries if not e.get("already_downloaded"))
        lay.addWidget(QLabel(
            f"💡 Có {len(entries)} video trong danh sách ({new_cnt} video mới chưa tải được tích sẵn; "
            f"{len(entries) - new_cnt} video đã tải trước đó được làm mờ và bỏ tích tự động)."
        ))

        self.tbl = QTableWidget(0, 4)
        self.tbl.setHorizontalHeaderLabels(["Chọn", "#", "Tiêu đề video (Bấm đúp để sửa tên lưu)", "Trạng thái"])
        self.tbl.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.tbl.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.tbl.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.tbl.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeToContents)

        for ent in entries:
            r = self.tbl.rowCount()
            self.tbl.insertRow(r)
            chk = QTableWidgetItem()
            already = bool(ent.get("already_downloaded"))
            chk.setCheckState(Qt.Unchecked if already else Qt.Checked)
            chk.setData(Qt.UserRole, ent)
            self.tbl.setItem(r, 0, chk)
            self.tbl.setItem(r, 1, QTableWidgetItem(str(ent["index"])))
            it_t = QTableWidgetItem(ent["title"])
            if already:
                it_t.setForeground(QColor("#9ca3af"))
            self.tbl.setItem(r, 2, it_t)
            st_lbl = QTableWidgetItem("✔ Đã tải trước đó" if already else "🆕 Video mới")
            if already:
                st_lbl.setForeground(QColor("#9ca3af"))
            self.tbl.setItem(r, 3, st_lbl)

        lay.addWidget(self.tbl, 1)
        row_b = QHBoxLayout()
        b_all = QPushButton("Tích tất cả")
        b_all.clicked.connect(lambda: self._set_all(True))
        b_none = QPushButton("Bỏ tích tất cả")
        b_none.clicked.connect(lambda: self._set_all(False))
        row_b.addWidget(b_all)
        row_b.addWidget(b_none)
        row_b.addStretch(1)
        b_ok = QPushButton("⬇ Thêm các video đã tích vào Hàng đợi")
        b_ok.setCursor(Qt.PointingHandCursor)
        b_ok.setStyleSheet(ui_theme.btn_primary_css(mode, font_px=12.5, pad="8px 16px"))
        b_ok.clicked.connect(self._confirm)
        row_b.addWidget(b_ok)
        lay.addLayout(row_b)

    def _set_all(self, val: bool):
        for r in range(self.tbl.rowCount()):
            self.tbl.item(r, 0).setCheckState(Qt.Checked if val else Qt.Unchecked)

    def _confirm(self):
        out = []
        for r in range(self.tbl.rowCount()):
            it = self.tbl.item(r, 0)
            if it.checkState() == Qt.Checked:
                ent = dict(it.data(Qt.UserRole))
                ent["custom_title"] = self.tbl.item(r, 2).text().strip()
                out.append(ent)
        self.chosen_entries = out
        self.accept()


class _DownloadItemThread(QThread):
    prog_sig = Signal(str, float, str)
    done_sig = Signal(str, str)
    err_sig = Signal(str, str)

    def __init__(self, task: downloader.DownloadTaskSpec, cfg: downloader.DownloaderSettings):
        super().__init__()
        keep_qthread_alive(self)
        self.task = task
        self.cfg = cfg
        self._stop_mode = ""  # "" | "cancel" | "stop_save"

    def request_stop(self, mode: str = "cancel"):
        self._stop_mode = mode

    def run(self):
        try:
            saved = downloader.execute_download_task(
                self.task,
                cfg=self.cfg,
                on_progress=lambda pct, spd: self.prog_sig.emit(self.task.task_id, pct, spd),
                stop_flag=lambda: self._stop_mode,
            )
            self.done_sig.emit(self.task.task_id, saved)
        except InterruptedError:
            self.err_sig.emit(self.task.task_id, "CANCELLED")
        except Exception as e:
            self.err_sig.emit(self.task.task_id, str(e))


class DownloaderTab(QWidget):
    """Full K-Media Downloader Tab inside Video Dubber Studio."""
    send_to_dubber = Signal(str, bool)  # (local_video_path, auto_start)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.cfg = downloader.DownloaderSettings.load()
        self.tasks: List[downloader.DownloadTaskSpec] = downloader.load_persistent_queue()
        self._active_threads: dict[str, _DownloadItemThread] = {}
        self._queued_job_ids: dict[str, str] = {}
        self._last_analyzed: Optional[dict] = None
        self._exact_stream_spec: str = ""
        self._last_clip_text: str = ""
        self._analyze_worker: Optional[GenericTaskWorker] = None

        self._build_ui()
        self._refresh_queue_table()

        # Resume any unfinished tasks from previous session if desired, and watch clipboard if enabled
        self._clip_timer = QTimer(self)
        self._clip_timer.setInterval(1500)
        self._clip_timer.timeout.connect(self._check_clipboard)
        self._clip_timer.start()

    def receive_external_url(self, url: str, cookie_path: str = ""):
        self.ed_url.setText(url)
        self._ext_cookie_path = cookie_path
        self._analyze_clicked()

    def enqueue_urls_batch(self, items_or_urls: List, auto_action: str = "none"):
        for entry in items_or_urls:
            if isinstance(entry, dict):
                u = str(entry.get("url") or "").strip()
                t_title = str(entry.get("title") or u).strip()
            else:
                u = str(entry).strip()
                t_title = u
            if not u:
                continue
            tid = f"dl_{int(time.time()*1000)}_{len(self.tasks)}"
            t = downloader.DownloadTaskSpec(
                task_id=tid,
                url=u,
                title=t_title,
                custom_filename=t_title if t_title != u else "",
                media_mode=self.cb_mode.currentData() or "video_mp4_h264",
                quality_height=int(self.cb_quality.currentData() if self.cb_quality.currentData() is not None else 1080),
                save_dir=self.ed_save_dir.text().strip() or self.cfg.save_dir,
                auto_action_after=auto_action,
            )
            self.tasks.append(t)
        downloader.save_persistent_queue(self.tasks)
        self._refresh_queue_table()
        self._pump_queue()

    def _build_ui(self):
        self._ext_cookie_path = ""
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(12)

        # ── Hero Search & Quick Download Card (Clean, Uncluttered) ──────
        hero = QFrame()
        hero.setObjectName("StudioCard")
        hv = QVBoxLayout(hero)
        hv.setContentsMargins(18, 16, 18, 16)
        hv.setSpacing(10)

        top_hdr = QHBoxLayout()
        self.lbl_dl_h = QLabel("⬇ Tải Video, Nhạc & Ảnh Đa Nền Tảng")
        self.lbl_dl_h.setFont(QFont("Segoe UI", 14, QFont.Bold))
        self.lbl_dl_sub = QLabel("Hỗ trợ YouTube, TikTok, Douyin, Facebook, Bilibili, Instagram & hơn 1.800 trang")
        top_hdr.addWidget(self.lbl_dl_h)
        top_hdr.addSpacing(8)
        top_hdr.addWidget(self.lbl_dl_sub)
        top_hdr.addStretch(1)

        btn_ext = QPushButton("🧩 Cài Tiện ích Chrome / Edge")
        btn_ext.setCursor(Qt.PointingHandCursor)
        btn_ext.setToolTip("Gửi video kèm phiên đăng nhập 1 chạm từ trình duyệt sang ứng dụng")
        btn_ext.clicked.connect(self._show_extension_guide)
        top_hdr.addWidget(btn_ext)
        hv.addLayout(top_hdr)

        url_row = QHBoxLayout()
        url_row.setSpacing(8)
        self.ed_url = QLineEdit()
        self.ed_url.setMinimumHeight(40)
        self.ed_url.setPlaceholderText(
            "🔗 Dán liên kết video, danh sách phát, kênh hoặc bài đăng vào đây rồi bấm Tải Ngay..."
        )
        self.ed_url.returnPressed.connect(self._add_to_queue_clicked)

        self.btn_dl_analyze = QPushButton("🔍 Kiểm tra dung lượng")
        self.btn_dl_analyze.setMinimumHeight(40)
        self.btn_dl_analyze.setCursor(Qt.PointingHandCursor)
        self.btn_dl_analyze.clicked.connect(self._analyze_clicked)

        self.btn_dl_go = QPushButton("⬇ Đẩy vào Hàng Chờ")
        self.btn_dl_go.setMinimumHeight(40)
        self.btn_dl_go.setCursor(Qt.PointingHandCursor)
        self.btn_dl_go.setToolTip("Đưa liên kết cần tải vào Hàng Chờ Xử Lý Trung Tâm (Media Encoder) để quản lý, tạm dừng hoặc chạy tuần tự")
        self.btn_dl_go.clicked.connect(self._add_to_queue_clicked)

        url_row.addWidget(self.ed_url, 1)
        url_row.addWidget(self.btn_dl_analyze)
        url_row.addWidget(self.btn_dl_go)
        hv.addLayout(url_row)

        self.lbl_analyzed = QLabel("💡 Mẹo: Bạn có thể dán nhiều liên kết cùng lúc. Muốn tải xong tự động dịch & lồng tiếng luôn, hãy chọn ở ô 'Sau khi tải' bên dưới.")
        hv.addWidget(self.lbl_analyzed)

        # Essential 1-Row Quick Selectors
        r1 = QHBoxLayout()
        r1.setSpacing(8)
        self.cb_mode = QComboBox()
        self.cb_mode.addItem("🎬 Video MP4 H.264 (Mọi thiết bị)", "video_mp4_h264")
        self.cb_mode.addItem("🎞 Video gốc (MKV / WebM / HDR)", "video_original")
        self.cb_mode.addItem("🎵 Chỉ lấy Nhạc / Âm thanh", "audio")
        self.cb_mode.addItem("🔇 Chỉ lấy Hình (Không tiếng)", "video_only")
        self.cb_mode.addItem("🖼 Tải Ảnh bài đăng (gallery-dl)", "photos")

        self.cb_quality = QComboBox()
        for h_val, lbl in [
            (0, "🌟 Cao nhất (8K / 4K HDR)"),
            (2160, "4K Ultra HD (2160p)"),
            (1440, "2K QHD (1440p)"),
            (1080, "Full HD (1080p - Khuyên dùng)"),
            (720, "HD (720p)"),
            (480, "SD (480p)"),
            (360, "Nhẹ (360p)"),
        ]:
            self.cb_quality.addItem(lbl, h_val)
        self.cb_quality.setCurrentIndex(3)

        self.cb_after = QComboBox()
        self.cb_after.addItem("Lưu tệp vào máy", "none")
        self.cb_after.addItem("🎙 Tải xong ➔ Tự Dịch & Lồng tiếng!", "dub")
        self.cb_after.addItem("📱 Tải xong ➔ Làm Re-up 9:16", "reup")

        self.btn_toggle_dl_adv = QPushButton("⚙ Tùy chọn nâng cao ▾")
        self.btn_toggle_dl_adv.setCheckable(True)
        self.btn_toggle_dl_adv.setCursor(Qt.PointingHandCursor)
        self.btn_toggle_dl_adv.toggled.connect(lambda on: (
            self.w_dl_adv.setVisible(on),
            self.btn_toggle_dl_adv.setText("⚙ Ẩn tùy chọn nâng cao ▴" if on else "⚙ Tùy chọn nâng cao ▾")
        ))

        r1.addWidget(QLabel("Định dạng:"))
        r1.addWidget(self.cb_mode, 2)
        r1.addWidget(QLabel("Chất lượng:"))
        r1.addWidget(self.cb_quality, 2)
        r1.addWidget(QLabel("Sau khi tải:"))
        r1.addWidget(self.cb_after, 2)
        r1.addWidget(self.btn_toggle_dl_adv)
        hv.addLayout(r1)

        # Collapsible Advanced Drawer (Hidden by default for ultra-clean UX!)
        self.w_dl_adv = QFrame()
        self.w_dl_adv.setObjectName("PillRail")
        self.w_dl_adv.setVisible(False)
        adv_v = QVBoxLayout(self.w_dl_adv)
        adv_v.setContentsMargins(12, 10, 12, 10)
        adv_v.setSpacing(8)

        r2 = QHBoxLayout()
        self.ed_clip_s = QLineEdit()
        self.ed_clip_s.setPlaceholderText("Từ (00:30)")
        self.ed_clip_s.setMaximumWidth(95)
        self.ed_clip_e = QLineEdit()
        self.ed_clip_e.setPlaceholderText("Đến (02:15)")
        self.ed_clip_e.setMaximumWidth(95)

        self.btn_streams = QPushButton("🎛 Chọn luồng Codec...")
        self.btn_streams.setEnabled(False)
        self.btn_streams.clicked.connect(self._open_stream_picker)

        self.cb_audio_fmt = QComboBox()
        for af in ("mp3", "m4a", "flac", "wav", "aac", "opus"):
            self.cb_audio_fmt.addItem(af.upper(), af)

        self.chk_chapters = QCheckBox("Tách theo Chương")
        self.chk_sponsor = QCheckBox("Cắt quảng cáo YouTube")
        self.chk_sponsor.setChecked(self.cfg.remove_sponsors)
        self.chk_aria2 = QCheckBox("⚡ Tăng tốc đa luồng aria2")
        self.chk_aria2.setChecked(self.cfg.use_aria2)
        self.chk_live_start = QCheckBox("Ghi Live từ đầu")

        r2.addWidget(QLabel("Cắt đoạn:"))
        r2.addWidget(self.ed_clip_s)
        r2.addWidget(QLabel("→"))
        r2.addWidget(self.ed_clip_e)
        r2.addWidget(self.btn_streams)
        r2.addWidget(QLabel("Nhạc:"))
        r2.addWidget(self.cb_audio_fmt)
        r2.addWidget(self.chk_chapters)
        r2.addWidget(self.chk_sponsor)
        r2.addWidget(self.chk_aria2)
        r2.addWidget(self.chk_live_start)
        r2.addStretch(1)
        adv_v.addLayout(r2)

        r3 = QHBoxLayout()
        self.ed_save_dir = QLineEdit(self.cfg.save_dir)
        btn_dir = QPushButton("📂 Đổi thư mục lưu...")
        btn_dir.clicked.connect(self._pick_save_dir)
        self.chk_clip_watch = QCheckBox("📋 Tự bắt link Copy")
        self.chk_clip_watch.setChecked(self.cfg.clipboard_watch)
        self.chk_nightly = QCheckBox("yt-dlp Nightly")
        self.chk_nightly.setChecked(self.cfg.ytdlp_nightly)
        self.sp_concurrent = QSpinBox()
        self.sp_concurrent.setRange(1, 8)
        self.sp_concurrent.setValue(self.cfg.max_concurrent)
        self.ed_proxy = QLineEdit(self.cfg.proxy_url)
        self.ed_proxy.setPlaceholderText("Proxy (tùy chọn)...")
        btn_thumb = QPushButton("🖼 Lưu ảnh bìa")
        btn_thumb.clicked.connect(self._save_thumbnail_only)
        btn_chat = QPushButton("💬 Lưu Live Chat")
        btn_chat.clicked.connect(self._save_live_chat)

        r3.addWidget(QLabel("Lưu tại:"))
        r3.addWidget(self.ed_save_dir, 2)
        r3.addWidget(btn_dir)
        r3.addWidget(self.chk_clip_watch)
        r3.addWidget(self.chk_nightly)
        r3.addWidget(QLabel("Cùng lúc:"))
        r3.addWidget(self.sp_concurrent)
        r3.addWidget(self.ed_proxy, 1)
        r3.addWidget(btn_thumb)
        r3.addWidget(btn_chat)
        adv_v.addLayout(r3)
        hv.addWidget(self.w_dl_adv)

        lay.addWidget(hero)

        # ── Clean Spacious Queue Card ───────────────────────────────────
        q_card = QFrame()
        q_card.setObjectName("StudioCard")
        qv = QVBoxLayout(q_card)
        qv.setContentsMargins(16, 12, 16, 12)
        qv.setSpacing(8)

        self.tbl_q = QTableWidget(0, 6)
        self.tbl_q.setHorizontalHeaderLabels([
            "Chọn", "Tiêu đề video / bài đăng", "Loại", "Trạng thái", "Tiến trình", "Đường dẫn tệp (Bấm đúp để mở)"
        ])
        hdr = self.tbl_q.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.Stretch)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(4, QHeaderView.Interactive)
        self.tbl_q.setColumnWidth(4, 185)
        hdr.setSectionResizeMode(5, QHeaderView.Stretch)
        self.tbl_q.verticalHeader().setVisible(False)
        self.tbl_q.setAlternatingRowColors(True)
        self.tbl_q.cellDoubleClicked.connect(self._open_row_file)
        qv.addWidget(self.tbl_q, 1)

        q_bar = QHBoxLayout()
        q_bar.setSpacing(6)
        self.btn_resume_q = QPushButton("▶ Chạy / Thử lại")
        self.btn_resume_q.clicked.connect(self._resume_or_retry_selected)

        self.btn_dub_sel = QPushButton("🎙 Đẩy sang Lồng tiếng")
        self.btn_dub_sel.clicked.connect(self._send_selected_to_dub)

        btn_resume_q = self.btn_resume_q
        btn_dub_sel = self.btn_dub_sel

        btn_reup_sel = QPushButton("📱 Re-up 9:16")
        btn_reup_sel.setToolTip("Đóng khung dọc 9:16 kèm viền mờ cho video đã chọn")
        btn_reup_sel.clicked.connect(self._reup_selected)

        btn_stop_live = QPushButton("⏹ Dừng && Lưu Live")
        btn_stop_live.clicked.connect(lambda: self._stop_selected("stop_save"))

        btn_cancel = QPushButton("✖ Hủy chọn")
        btn_cancel.clicked.connect(lambda: self._stop_selected("cancel"))

        btn_clear_done = QPushButton("🧹 Dọn đã xong")
        btn_clear_done.clicked.connect(self._clear_finished)

        btn_view_log = QPushButton("📄 Nhật ký")
        btn_view_log.clicked.connect(self._view_task_log)

        self.chk_shutdown = QCheckBox("⏻ Tắt máy khi xong")

        q_bar.addWidget(btn_resume_q)
        q_bar.addWidget(btn_dub_sel)
        q_bar.addWidget(btn_reup_sel)
        q_bar.addWidget(btn_stop_live)
        q_bar.addWidget(btn_cancel)
        q_bar.addWidget(btn_clear_done)
        q_bar.addWidget(btn_view_log)
        q_bar.addStretch(1)
        q_bar.addWidget(self.chk_shutdown)
        qv.addLayout(q_bar)
        lay.addWidget(q_card, 1)

        self.apply_theme()

    def apply_theme(self, mode: str | None = None):
        t = ui_theme.get_tokens(mode)
        self.lbl_dl_h.setStyleSheet(f"color:{t['text_primary']}; border:none; background:transparent;")
        self.lbl_dl_sub.setStyleSheet(f"color:{t['text_muted']}; font-size:12px; border:none; background:transparent;")
        self.lbl_analyzed.setStyleSheet(f"color:{t['text_secondary']}; font-size:12px; border:none; background:transparent;")
        self.btn_dl_analyze.setStyleSheet(ui_theme.btn_tonal_css(mode, font_px=12.5, pad="0 16px"))
        self.btn_dl_go.setStyleSheet(ui_theme.btn_primary_css(mode, font_px=13, pad="0 24px"))
        self.btn_resume_q.setStyleSheet(ui_theme.btn_tonal_css(mode, font_px=12, pad="6px 12px"))
        self.btn_dub_sel.setStyleSheet(ui_theme.btn_tonal_css(mode, font_px=12, pad="6px 12px"))

    def _sync_cfg(self):
        self.cfg.save_dir = self.ed_save_dir.text().strip() or self.cfg.save_dir
        self.cfg.use_aria2 = self.chk_aria2.isChecked()
        self.cfg.remove_sponsors = self.chk_sponsor.isChecked()
        self.cfg.clipboard_watch = self.chk_clip_watch.isChecked()
        self.cfg.ytdlp_nightly = self.chk_nightly.isChecked()
        self.cfg.max_concurrent = int(self.sp_concurrent.value())
        self.cfg.proxy_url = self.ed_proxy.text().strip()
        self.cfg.save()

    def _check_clipboard(self):
        if not self.chk_clip_watch.isChecked():
            return
        cb_txt = (QApplication.clipboard().text() or "").strip()
        if cb_txt and cb_txt != self._last_clip_text and cb_txt.startswith(("http://", "https://")):
            if any(d in cb_txt.lower() for d in ("youtube.com/watch", "youtu.be/", "tiktok.com/", "douyin.com/", "facebook.com/", "fb.watch/", "bilibili.com/", "instagram.com/reel")):
                self._last_clip_text = cb_txt
                self.ed_url.setText(cb_txt)
                self.lbl_analyzed.setText(f"📋 Đã tự động bắt liên kết từ Clipboard: {cb_txt[:85]}")

    def _pick_save_dir(self):
        d = QFileDialog.getExistingDirectory(self, "Chọn thư mục lưu tệp tải về", self.ed_save_dir.text())
        if d:
            self.ed_save_dir.setText(d)
            self._sync_cfg()

    def _analyze_clicked(self):
        urls = downloader.extract_urls_from_text(self.ed_url.text())
        if not urls:
            QMessageBox.information(self, "Chưa có liên kết", "Hãy dán ít nhất một liên kết hợp lệ (http:// hoặc https://).")
            return
        self._sync_cfg()
        self._exact_stream_spec = ""
        self.lbl_analyzed.setText("⏳ Đang phân tích liên kết, vui lòng đợi vài giây...")
        self._analyze_worker = GenericTaskWorker(
            lambda log, progress, cancelled: downloader.analyze_media_url(
                urls[0], cfg=self.cfg, cookie_file=self._ext_cookie_path, log=log, cancelled=cancelled
            )
        )
        self._analyze_worker.done_sig.connect(self._on_analyzed_ok)
        self._analyze_worker.err_sig.connect(lambda e: QMessageBox.warning(self, "Phân tích liên kết", e))
        self._analyze_worker.start()

    def _on_analyzed_ok(self, info: dict):
        self._last_analyzed = info
        if info["kind"] == "playlist":
            dlg = PlaylistPickerDialog(info["title"], info["entries"], self)
            if dlg.exec() == QDialog.Accepted and dlg.chosen_entries:
                for ent in dlg.chosen_entries:
                    tid = f"dl_{int(time.time()*1000)}_{len(self.tasks)}"
                    self.tasks.append(downloader.DownloadTaskSpec(
                        task_id=tid,
                        url=ent["url"],
                        title=ent.get("custom_title") or ent["title"],
                        custom_filename=ent.get("custom_title") or "",
                        media_mode=self.cb_mode.currentData() or "video_mp4_h264",
                        quality_height=int(self.cb_quality.currentData() or 1080),
                        audio_format=self.cb_audio_fmt.currentData() or "mp3",
                        save_dir=self.cfg.save_dir,
                        auto_action_after=self.cb_after.currentData() or "none",
                        video_id_key=ent.get("key", ""),
                    ))
                downloader.save_persistent_queue(self.tasks)
                self._refresh_queue_table()
                self._pump_queue(user_triggered=True)
            return

        if info["kind"] == "photos":
            idx_p = self.cb_mode.findData("photos")
            if idx_p >= 0:
                self.cb_mode.setCurrentIndex(idx_p)
            self.lbl_analyzed.setText(f"🖼 Phát hiện Album ảnh / Bài đăng: {info['title']} — bấm '⬇ Thêm vào Hàng đợi tải' để lưu ảnh.")
            return

        # Populate exact qualities with file sizes
        if info.get("qualities"):
            self.cb_quality.clear()
            self.cb_quality.addItem("🌟 Tối đa có sẵn", 0)
            for q in info["qualities"]:
                self.cb_quality.addItem(q["label"], q["height"])
            if self.cb_quality.count() > 1:
                self.cb_quality.setCurrentIndex(1)

        self.btn_streams.setEnabled(bool(info.get("streams")))
        acct_rec = channel_tracker.get_video_record(
            item_id_or_vid=str(info.get("video_id_key") or ""),
            url=str(info.get("webpage_url") or ""),
        )
        alr = ""
        if acct_rec:
            st_lbl = "đã lồng tiếng" if acct_rec.get("status") == "dubbed" else "đã tải"
            alr = f" (📌 Tài khoản của bạn {st_lbl} video này trước đó)"
        elif info.get("already_downloaded"):
            alr = " (⚠ Video này bạn đã tải trước đó)"
        live_tag = " · 🔴 ĐANG PHÁT TRỰC TIẾP" if info.get("is_live") else ""
        self.lbl_analyzed.setText(
            f"✅ {info['title']}  —  Kênh: {info.get('uploader','?')}  ·  "
            f"Thời lượng: {int(info['duration']//60)}:{int(info['duration']%60):02d}{live_tag}{alr}"
        )

    def _open_stream_picker(self):
        if not self._last_analyzed or not self._last_analyzed.get("streams"):
            return
        dlg = StreamPickerDialog(self._last_analyzed["streams"], self)
        if dlg.exec() == QDialog.Accepted and dlg.selected_spec:
            self._exact_stream_spec = dlg.selected_spec
            self.lbl_analyzed.setText(f"🎛 Đã khóa luồng tùy chọn: [{self._exact_stream_spec}] — bấm '⬇ Thêm vào Hàng đợi tải'.")

    def _add_to_queue_clicked(self):
        urls = downloader.extract_urls_from_text(self.ed_url.text())
        if not urls:
            QMessageBox.information(self, "Chưa có liên kết", "Hãy dán liên kết cần tải vào ô địa chỉ.")
            return
        # If user pasted a channel / playlist URL directly and clicked Download without Analyze, scan & open picker!
        if len(urls) == 1 and any(k in urls[0].lower() for k in ("space.bilibili.com/", "/playlist?list=", "youtube.com/@")):
            self._analyze_clicked()
            return
        self._sync_cfg()
        for idx, u in enumerate(urls):
            info = self._last_analyzed if (idx == 0 and self._last_analyzed and self._last_analyzed.get("webpage_url") in (u, self._last_analyzed.get("webpage_url"))) else None
            tid = f"dl_{int(time.time()*1000)}_{len(self.tasks)}"
            self.tasks.append(downloader.DownloadTaskSpec(
                task_id=tid,
                url=u,
                title=(info.get("title") if info else "") or u,
                media_mode=self.cb_mode.currentData() or "video_mp4_h264",
                quality_height=int(self.cb_quality.currentData() if self.cb_quality.currentData() is not None else 1080),
                exact_format_spec=self._exact_stream_spec if idx == 0 else "",
                audio_format=self.cb_audio_fmt.currentData() or "mp3",
                save_dir=self.cfg.save_dir,
                clip_start=self.ed_clip_s.text().strip(),
                clip_end=self.ed_clip_e.text().strip(),
                split_chapters=self.chk_chapters.isChecked(),
                live_from_start=self.chk_live_start.isChecked(),
                cookie_file=self._ext_cookie_path,
                auto_action_after=self.cb_after.currentData() or "none",
                video_id_key=(info.get("video_id_key") if info else "") or "",
            ))
        self.ed_url.clear()
        self._exact_stream_spec = ""
        downloader.save_persistent_queue(self.tasks)
        self._refresh_queue_table()
        self._pump_queue(user_triggered=True)

    def _enqueue_download_spec(self, t: downloader.DownloadTaskSpec, start_immediately: bool = False):
        qm = encoder_queue.get_queue_manager()
        if qm is None:
            return
        cfg_snap = copy.deepcopy(self.cfg)
        q_lbl = "Max" if not t.quality_height else f"{t.quality_height}p"
        after_map = {"dub": " ➔ Tự Dịch & Lồng", "reup": " ➔ Tự Re-up 9:16"}
        preset_txt = f"{t.media_mode} · {q_lbl}{after_map.get(t.auto_action_after, '')}"

        def _runner(log_cb, prog_cb, cancel_cb):
            return downloader.execute_download_task(
                t,
                cfg=cfg_snap,
                on_log=log_cb,
                on_progress=lambda pct, spd: (
                    setattr(t, "speed_text", spd),
                    prog_cb(f"Đang tải {spd}".strip(), float(pct) / 100.0),
                ),
                stop_flag=lambda: ("cancel" if cancel_cb() else ""),
            )

        def _on_prog(pct: float, _stage: str):
            if t.status != "downloading":
                t.status = "downloading"
                self._refresh_queue_table()
            self._on_task_prog(t.task_id, pct, t.speed_text)

        def _on_done(saved_path: str):
            self._queued_job_ids.pop(t.task_id, None)
            self._on_task_done(t.task_id, str(saved_path or ""))

        def _on_err(err_msg: str):
            self._queued_job_ids.pop(t.task_id, None)
            self._on_task_err(t.task_id, err_msg)

        qjob = encoder_queue.enqueue_task(
            category="⬇ Tải Video / Nhạc",
            title=t.title or t.url,
            source_label=t.url,
            preset_summary=preset_txt,
            runner_fn=_runner,
            output_target=t.save_dir or cfg_snap.save_dir,
            is_gpu_heavy=False,
            on_complete_ui=_on_done,
            on_error_ui=_on_err,
            on_progress_ui=_on_prog,
            start_immediately=start_immediately,
        )
        if qjob is not None:
            self._queued_job_ids[t.task_id] = qjob.job_id

    def _pump_queue(self, user_triggered: bool = False):
        qm = encoder_queue.get_queue_manager()
        if qm is not None:
            auto_go = bool(user_triggered and getattr(qm, "_queue_state", "") != "paused")
            for t in self.tasks:
                if t.status == "queued" and t.task_id not in self._queued_job_ids:
                    self._enqueue_download_spec(t, start_immediately=auto_go)
            self._refresh_queue_table()
            return

        max_c = max(1, self.cfg.max_concurrent)
        if len(self._active_threads) >= max_c:
            return
        for t in self.tasks:
            if len(self._active_threads) >= max_c:
                break
            if t.status == "queued" and t.task_id not in self._active_threads:
                t.status = "downloading"
                th = _DownloadItemThread(t, self.cfg)
                th.prog_sig.connect(self._on_task_prog)
                th.done_sig.connect(self._on_task_done)
                th.err_sig.connect(self._on_task_err)
                self._active_threads[t.task_id] = th
                th.start()
        self._refresh_queue_table()

    def _on_task_prog(self, tid: str, pct: float, spd: str):
        for r, t in enumerate(self.tasks):
            if t.task_id == tid:
                t.progress = pct
                t.speed_text = spd
                if r < self.tbl_q.rowCount():
                    it = self.tbl_q.item(r, 4)
                    if it is not None:
                        it.setText(f"{pct:.1f}%  ({spd})")
                break

    def _on_task_done(self, tid: str, saved_path: str):
        self._active_threads.pop(tid, None)
        done_task = None
        for t in self.tasks:
            if t.task_id == tid:
                t.status = "done"
                t.progress = 100.0
                t.output_path = saved_path
                done_task = t
                break
        downloader.save_persistent_queue(self.tasks)
        self._refresh_queue_table()

        if done_task and saved_path and os.path.isfile(saved_path):
            if done_task.auto_action_after == "dub":
                self.send_to_dubber.emit(saved_path, True)
            elif done_task.auto_action_after == "reup":
                if encoder_queue.get_queue_manager() is not None:
                    encoder_queue.enqueue_task(
                        category="📱 Re-up 9:16",
                        title=f"Re-up 9:16: {Path(saved_path).name}",
                        source_label=saved_path,
                        preset_summary="Đóng khung dọc 9:16 viền mờ",
                        runner_fn=lambda log, progress, cancelled, p=saved_path: reup.render_standalone_reup(
                            p, aspect_code="9:16", log=log
                        ),
                        is_gpu_heavy=True,
                    )
                else:
                    threading_reup = GenericTaskWorker(
                        lambda log, progress, cancelled, p=saved_path: reup.render_standalone_reup(p, aspect_code="9:16", log=log)
                    )
                    threading_reup.start()
                    self._bg_reup = threading_reup

        self._pump_queue()
        if not self._active_threads and not any(x.status == "queued" for x in self.tasks):
            if self.chk_shutdown.isChecked() and sys.platform == "win32":
                res = QMessageBox.question(
                    self, "Hàng đợi đã tải xong",
                    "Tất cả lượt tải đã hoàn tất! Máy tính sẽ tắt sau 60 giây.\nBấm 'No' nếu bạn muốn hủy tắt máy.",
                    QMessageBox.Yes | QMessageBox.No,
                )
                if res == QMessageBox.Yes:
                    subprocess.Popen(["shutdown", "/s", "/t", "60"])

    def _on_task_err(self, tid: str, err: str):
        self._active_threads.pop(tid, None)
        for t in self.tasks:
            if t.task_id == tid:
                t.status = "cancelled" if err == "CANCELLED" else "error"
                t.error_msg = "" if err == "CANCELLED" else err
                break
        downloader.save_persistent_queue(self.tasks)
        self._refresh_queue_table()
        self._pump_queue()

    def _refresh_queue_table(self):
        self.tbl_q.setRowCount(len(self.tasks))
        status_map = {
            "queued": "⏳ Đang chờ",
            "downloading": "⬇ Đang tải...",
            "done": "✅ Đã xong",
            "error": "❌ Lỗi",
            "cancelled": "⏹ Đã hủy",
        }
        for r, t in enumerate(self.tasks):
            chk = QTableWidgetItem()
            chk.setCheckState(Qt.Unchecked)
            self.tbl_q.setItem(r, 0, chk)
            self.tbl_q.setItem(r, 1, QTableWidgetItem(t.title or t.url))
            self.tbl_q.setItem(r, 2, QTableWidgetItem(t.media_mode))
            self.tbl_q.setItem(r, 3, QTableWidgetItem(status_map.get(t.status, t.status)))
            prog_txt = f"{t.progress:.1f}% {t.speed_text}".strip() if t.status == "downloading" else (t.error_msg[:45] if t.status == "error" else f"{t.progress:.0f}%")
            self.tbl_q.setItem(r, 4, QTableWidgetItem(prog_txt))
            self.tbl_q.setItem(r, 5, QTableWidgetItem(t.output_path or ""))

    def _selected_task_indices(self) -> List[int]:
        ticked = [r for r in range(self.tbl_q.rowCount()) if self.tbl_q.item(r, 0) and self.tbl_q.item(r, 0).checkState() == Qt.Checked]
        if ticked:
            return ticked
        cur = self.tbl_q.currentRow()
        return [cur] if cur >= 0 else []

    def _stop_selected(self, mode: str):
        qm = encoder_queue.get_queue_manager()
        for r in self._selected_task_indices():
            t = self.tasks[r]
            jid = self._queued_job_ids.pop(t.task_id, None)
            if jid and qm is not None:
                qm._remove_or_cancel_job(jid)
            th = self._active_threads.get(t.task_id)
            if th:
                th.request_stop(mode)
            elif t.status in ("queued", "downloading"):
                t.status = "cancelled"
        self._refresh_queue_table()

    def _resume_or_retry_selected(self):
        idxs = self._selected_task_indices()
        if idxs:
            for r in idxs:
                if self.tasks[r].status in ("error", "cancelled", "queued"):
                    self.tasks[r].status = "queued"
                    self.tasks[r].error_msg = ""
        else:
            for t in self.tasks:
                if t.status in ("error", "queued"):
                    t.status = "queued"
                    t.error_msg = ""
        downloader.save_persistent_queue(self.tasks)
        self._refresh_queue_table()
        self._pump_queue()
        qm = encoder_queue.get_queue_manager()
        if qm is not None:
            qm.start_or_resume_queue()

    def _clear_finished(self):
        self.tasks = [t for t in self.tasks if t.status in ("queued", "downloading")]
        downloader.save_persistent_queue(self.tasks)
        self._refresh_queue_table()

    def _open_row_file(self, r: int, _c: int):
        if 0 <= r < len(self.tasks) and self.tasks[r].output_path:
            p = self.tasks[r].output_path
            if os.path.isfile(p) and Path(p).suffix.lower() in {".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v"}:
                from . import video_player
                dlg = video_player.VideoPlayerDialog(p, parent=self)
                if not hasattr(self, "_open_players"):
                    self._open_players = []
                self._open_players = [x for x in self._open_players if x.isVisible()]
                self._open_players.append(dlg)
                dlg.show()
                return
            _open_file_or_folder(p)

    def _send_selected_to_dub(self):
        for r in self._selected_task_indices():
            p = self.tasks[r].output_path
            if p and os.path.isfile(p):
                self.send_to_dubber.emit(p, False)
                return
        QMessageBox.information(self, "Chưa có tệp", "Hãy chọn một mục đã tải xong để đẩy sang Lồng tiếng.")

    def _reup_selected(self):
        idxs = self._selected_task_indices()
        files = [self.tasks[r].output_path for r in idxs if self.tasks[r].output_path and os.path.isfile(self.tasks[r].output_path)]
        if not files:
            QMessageBox.information(self, "Chưa có tệp", "Hãy chọn ít nhất 1 video đã tải xong để làm Re-up.")
            return

        if encoder_queue.get_queue_manager() is not None:
            for f in files:
                encoder_queue.enqueue_task(
                    category="📱 Re-up 9:16",
                    title=f"Re-up 9:16: {Path(f).name}",
                    source_label=f,
                    preset_summary="Đóng khung dọc 9:16 nền mờ",
                    runner_fn=lambda log, progress, cancelled, fp=f: reup.render_standalone_reup(
                        fp, aspect_code="9:16", layout_code="blur_pad", log=log
                    ),
                    is_gpu_heavy=True,
                )
            return

        def _job(log, progress, cancelled):
            outs = []
            for i, f in enumerate(files, 1):
                if cancelled():
                    raise InterruptedError()
                outs.append(reup.render_standalone_reup(f, aspect_code="9:16", layout_code="blur_pad", log=log))
                progress(i / len(files))
            return outs

        self._reup_w = GenericTaskWorker(_job)
        self._reup_w.done_sig.connect(lambda outs: QMessageBox.information(self, "Hoàn tất Re-up", f"✅ Đã tạo {len(outs)} video Re-up 9:16:\n" + "\n".join(outs[:5])))
        self._reup_w.err_sig.connect(lambda e: QMessageBox.warning(self, "Re-up", e))
        self._reup_w.start()

    def _view_task_log(self):
        idxs = self._selected_task_indices()
        if not idxs:
            return
        t = self.tasks[idxs[0]]
        dlg = QDialog(self)
        dlg.setWindowTitle(f"Nhật ký tải: {t.title[:50]}")
        dlg.resize(680, 420)
        v = QVBoxLayout(dlg)
        ed = QPlainTextEdit("\n".join(t.log_lines) or t.error_msg or "Chưa có nhật ký.")
        ed.setReadOnly(True)
        v.addWidget(ed)
        dlg.exec()

    def _save_thumbnail_only(self):
        urls = downloader.extract_urls_from_text(self.ed_url.text())
        if not urls:
            QMessageBox.information(self, "Nhập liên kết", "Hãy dán liên kết video vào ô địa chỉ trước.")
            return
        self._sync_cfg()
        save_d = str(self.cfg.save_dir)
        u0 = urls[0]
        if encoder_queue.get_queue_manager() is not None:
            encoder_queue.enqueue_task(
                category="🖼 Lưu Ảnh Bìa",
                title=f"Ảnh bìa gốc: {u0[:56]}",
                source_label=u0,
                preset_summary="Tải Thumbnail độ phân giải cao nhất",
                runner_fn=lambda log, progress, cancelled: downloader.download_best_thumbnail(u0, Path(save_d), log=log),
                output_target=save_d,
                is_gpu_heavy=False,
                on_complete_ui=lambda p: _open_file_or_folder(p) if p else None,
            )
            return
        w = GenericTaskWorker(lambda log, progress, cancelled: downloader.download_best_thumbnail(u0, Path(save_d), log=log))
        w.done_sig.connect(lambda p: (_open_file_or_folder(p), QMessageBox.information(self, "Đã lưu ảnh bìa", f"Đã lưu ảnh bìa độ phân giải cao nhất:\n{p}")))
        w.err_sig.connect(lambda e: QMessageBox.warning(self, "Lưu ảnh bìa", e))
        self._thumb_w = w
        w.start()

    def _save_live_chat(self):
        urls = downloader.extract_urls_from_text(self.ed_url.text())
        if not urls:
            QMessageBox.information(self, "Nhập liên kết", "Hãy dán liên kết buổi phát trực tiếp / công chiếu YouTube vào ô địa chỉ.")
            return
        flt, ok = QInputDialog.getText(self, "Lưu Live Chat", "Lọc theo từ khóa / Regex (để trống = lưu tất cả):")
        if not ok:
            return
        self._sync_cfg()
        save_d = str(self.cfg.save_dir)
        u0 = urls[0]
        if encoder_queue.get_queue_manager() is not None:
            encoder_queue.enqueue_task(
                category="💬 Lưu Live Chat",
                title=f"Live Chat CSV/JSON: {u0[:52]}",
                source_label=u0,
                preset_summary=f"Lọc: {flt or 'Tất cả tin nhắn'}",
                runner_fn=lambda log, progress, cancelled: downloader.download_live_chat(u0, Path(save_d), filter_regex=flt, log=log),
                output_target=save_d,
                is_gpu_heavy=False,
                on_complete_ui=lambda res: _open_file_or_folder(res[0]) if res else None,
            )
            return
        w = GenericTaskWorker(lambda log, progress, cancelled: downloader.download_live_chat(u0, Path(save_d), filter_regex=flt, log=log))
        w.done_sig.connect(lambda res: QMessageBox.information(self, "Đã lưu Live Chat", f"✅ Đã lưu {res[2]} tin nhắn ra Excel CSV & JSON:\n{res[0]}"))
        w.err_sig.connect(lambda e: QMessageBox.warning(self, "Live Chat", e))
        self._chat_w = w
        w.start()

    def _show_extension_guide(self):
        ext_dir = Path(__file__).resolve().parent.parent / "browser_extension"
        QApplication.clipboard().setText(str(ext_dir))
        _open_file_or_folder(str(ext_dir))
        QMessageBox.information(
            self,
            "🧩 Cài Tiện Ích Chrome / Edge / Brave (Chỉ 1 lần)",
            f"Đường dẫn thư mục tiện ích đã được CHÉP SẴN vào Clipboard:\n{ext_dir}\n\n"
            "Cách thêm vào trình duyệt:\n"
            "1. Mở chrome://extensions (hoặc edge://extensions) và bật 'Chế độ nhà phát triển' (Developer mode).\n"
            "2. Bấm 'Tải tiện ích đã giải nén' (Load unpacked) và dán (Ctrl+V) đường dẫn trên.\n"
            "3. Từ nay trên bất kỳ trang video/bài đăng riêng tư nào, bấm nút tiện ích hoặc chuột phải chọn "
            "'🎬 Tải & Dịch bằng Video Dubber Studio' là liên kết + cookie được gửi thẳng sang ứng dụng!",
        )


# =============================================================================
# 3. CONTENT CREATION STUDIO TAB (`✂️ Studio Dựng AI` — Stage 3 Tools)
# =============================================================================
class ContentStudioTab(QWidget):
    """CapCut-style 6-Card Visual Launcher Grid + Dedicated Spacious Tool Workspaces (zero nested tabs!)."""

    def __init__(self, get_ai_prefs: Callable[[], tuple[str, str]], parent=None):
        super().__init__(parent)
        self.get_ai_prefs = get_ai_prefs  # returns (ai_mode, offline_model_key)
        self._worker: Optional[GenericTaskWorker] = None
        self._shorts_video = ""
        self._shorts_segs: List[dict] = []
        self._shorts_clips: List[dict] = []
        self._edit_video = ""
        self._edit_rows: List[dict] = []

        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(10)

        # Clean Breadcrumb Header Bar (visible only when inside a specific tool)
        self.w_tool_hdr = QFrame()
        self.w_tool_hdr.setObjectName("StudioCard")
        self.w_tool_hdr.setVisible(False)
        th = QHBoxLayout(self.w_tool_hdr)
        th.setContentsMargins(14, 10, 14, 10)
        btn_back = QPushButton("← Quay lại Kho Công Cụ AI")
        btn_back.setCursor(Qt.PointingHandCursor)
        btn_back.clicked.connect(lambda: self._open_tool_page(0, ""))
        self.lbl_active_tool = QLabel("")
        self.lbl_active_tool.setFont(QFont("Segoe UI", 13, QFont.Bold))
        th.addWidget(btn_back)
        th.addSpacing(10)
        th.addWidget(self.lbl_active_tool, 1)
        lay.addWidget(self.w_tool_hdr)

        # Stacked Pages: Page 0 = 6-Card Grid Launcher, Pages 1..6 = Individual Clean Workspaces
        self._launcher_ico_lbls: List[QLabel] = []
        self._launcher_title_lbls: List[QLabel] = []
        self._launcher_desc_lbls: List[QLabel] = []
        self._launcher_open_btns: List[QPushButton] = []

        self.stack = QStackedWidget()
        self.stack.addWidget(self._build_launcher_grid())     # 0
        self.stack.addWidget(self._build_shorts_ui())         # 1
        self.stack.addWidget(self._build_recap_ui())          # 2
        self.stack.addWidget(self._build_text_edit_ui())      # 3
        self.stack.addWidget(self._build_3stem_ui())          # 4
        self.stack.addWidget(self._build_frames_ui())         # 5
        self.stack.addWidget(self._build_sub_hash_ui())       # 6
        self.review_studio_tab = review_studio_ui.ReviewStudioWidget(
            run_bg_fn=self._run_bg,
            get_ai_prefs_fn=self.get_ai_prefs,
            parent=self,
        )
        self.stack.addWidget(self.review_studio_tab)          # 7
        lay.addWidget(self.stack, 1)

        # Sleek Bottom Progress Strip
        prog_card = QFrame()
        prog_card.setObjectName("StudioCard")
        prog_row = QHBoxLayout(prog_card)
        prog_row.setContentsMargins(14, 8, 14, 8)
        self.lbl_status = QLabel("✨ Chọn một công cụ ở trên để bắt đầu.")
        self.prog = QProgressBar()
        self.prog.setRange(0, 100)
        self.prog.setFixedHeight(8)
        self.prog.setTextVisible(False)
        btn_stop = QPushButton("⏹ Dừng")
        btn_stop.clicked.connect(self._cancel_active)
        prog_row.addWidget(self.lbl_status, 2)
        prog_row.addWidget(self.prog, 2)
        prog_row.addWidget(btn_stop)
        lay.addWidget(prog_card)
        self.apply_theme()

    def apply_theme(self, mode: str | None = None):
        t = ui_theme.get_tokens(mode)
        self.lbl_active_tool.setStyleSheet(f"color:{t['text_primary']}; border:none; background:transparent;")
        self.lbl_status.setStyleSheet(f"color:{t['text_secondary']}; font-weight:600; border:none; background:transparent;")
        if hasattr(self, "lbl_launch_hdr"):
            self.lbl_launch_hdr.setStyleSheet(f"color:{t['text_primary']}; border:none; background:transparent;")
            self.lbl_launch_sub.setStyleSheet(f"color:{t['text_muted']}; font-size:12.5px; border:none; background:transparent;")
        for ico in self._launcher_ico_lbls:
            ico.setStyleSheet(
                f"background:{t['accent_tint']}; color:{t['accent_tint_text']}; border:1px solid {t['accent_tint_border']}; border-radius:10px;"
            )
        for lbl_t in self._launcher_title_lbls:
            lbl_t.setStyleSheet(f"color:{t['text_primary']}; border:none; background:transparent;")
        for lbl_d in self._launcher_desc_lbls:
            lbl_d.setStyleSheet(f"color:{t['text_secondary']}; font-size:12px; border:none; background:transparent;")
        for b in self._launcher_open_btns:
            b.setStyleSheet(ui_theme.btn_tonal_css(mode, font_px=12, pad="7px 14px"))
        if hasattr(self, "lbl_rc_badge"):
            self.lbl_rc_badge.setStyleSheet(
                f"background:{t['accent_tint']}; color:{t['accent_tint_text']}; border:1px solid {t['accent_tint_border']}; border-radius:8px; padding:6px 12px; font-size:12px; font-weight:600;"
            )
        if hasattr(self, "lbl_rc_plan"):
            self.lbl_rc_plan.setStyleSheet(
                f"color:{t['text_secondary']}; font-size:12px; font-weight:600; border:none; background:transparent; padding:2px 4px;"
            )
        if hasattr(self, "btn_rc_go"):
            self.btn_rc_go.setStyleSheet(ui_theme.btn_primary_css(mode, font_px=13, pad="0 20px"))
        if hasattr(self, "_rc_drawer_btns"):
            self._switch_rc_drawer_page(getattr(self, "_rc_drawer_idx", 0), mode=mode)
        for btn_attr in ("btn_sh_find", "btn_sh_cut", "btn_te_render", "btn_st_run", "btn_fr_run", "btn_sb_sum"):
            b_obj = getattr(self, btn_attr, None)
            if b_obj is not None:
                b_obj.setStyleSheet(ui_theme.btn_primary_css(mode, font_px=12.5, pad="7px 18px"))
        for btn_tonal in ("btn_te_read", "btn_sb_sub", "btn_rc_to_rv", "btn_rc_bgm_prev", "btn_rc_pick_roi"):
            b_obj = getattr(self, btn_tonal, None)
            if b_obj is not None:
                b_obj.setStyleSheet(ui_theme.btn_tonal_css(mode, font_px=12, pad="6px 12px"))
        for lbl_attr in ("lbl_st_desc", "lbl_fr_desc"):
            l_obj = getattr(self, lbl_attr, None)
            if l_obj is not None:
                l_obj.setStyleSheet(f"color:{t['text_secondary']}; background:transparent; border:none;")
        if hasattr(self, "review_studio_tab"):
            self.review_studio_tab.apply_theme(mode or ui_theme.load_theme_mode())

    def _open_tool_page(self, idx: int, title: str):
        self.stack.setCurrentIndex(idx)
        self.w_tool_hdr.setVisible(idx > 0)
        self.lbl_active_tool.setText(title)

    def _build_launcher_grid(self) -> QWidget:
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(6, 4, 6, 4)
        v.setSpacing(12)

        self.lbl_launch_hdr = QLabel("✨ Kho Công Cụ Sáng Tạo AI")
        self.lbl_launch_hdr.setFont(QFont("Segoe UI", 16, QFont.Bold))
        self.lbl_launch_sub = QLabel("Nhận cả Tệp trong máy tính lẫn Liên kết trực tuyến (YouTube, TikTok, Douyin, Facebook...).")
        v.addWidget(self.lbl_launch_hdr)
        v.addWidget(self.lbl_launch_sub)

        grid = QGridLayout()
        grid.setSpacing(12)

        cards = [
            (7, "🎬", "Xưởng Review & Bình Luận Phim (Tối Giản · GPU)", "Chọn phim ➔ 1 chạm Làm Tự Động A→Z hoặc 2 bước Soạn Kịch Bản & Xuất Video GPU. Hỗ trợ giọng Việt VieNeu 48kHz, Nhật VOICEVOX, Hàn Supertonic & chống bản quyền."),
            (2, "🎞", "Tóm Tắt Phim & Chia Tập Tự Động", "Tóm tắt phim 1-chạm hoặc tự động chia Phim dài 5h–30h thành Series nhiều tập nối mạch, khóa tên nhân vật & 20 nhạc nền."),
            (1, "✂️", "Cắt Clip Ngắn Viral", "AI tự chọn đoạn cao trào từ video dài, gắn phụ đề Karaoke & đóng khung dọc 9:16 cho Shorts, Reels, TikTok."),
            (3, "📝", "Sửa Video Bằng Chữ", "Hiện lời thoại thành danh sách câu: bỏ tích câu nào là cắt câu đó, tự động loại khoảng im lặng & từ thừa."),
            (4, "🎵", "Tách Giọng · Nhạc · SFX", "Mô hình BandIt v2 AI tách thành 3 tệp độc lập: Lời nói sạch, Nhạc nền và Tiếng động hiệu ứng SFX."),
            (5, "🖼", "Tách Ảnh Khung Hình GPU", "Trích xuất hàng loạt ảnh nét cao theo mỗi vài giây, tự động lúc chuyển cảnh hoặc tạo ảnh lưới tổng hợp."),
            (6, "📄", "Xuất Phụ Đề & Hashtag SEO", "Xuất SRT, VTT, LRC, Song ngữ 2 dòng, Karaoke MP4 và tự viết Tiêu đề, Mô tả, bộ Hashtag chuẩn SEO."),
        ]

        for i, (page_idx, icon_txt, title_txt, desc_txt) in enumerate(cards):
            card = QFrame()
            card.setObjectName("ToolLauncherCard")
            card.setMaximumHeight(235)
            cv = QVBoxLayout(card)
            cv.setContentsMargins(18, 16, 18, 16)
            cv.setSpacing(10)

            top_r = QHBoxLayout()
            top_r.setSpacing(10)
            ico = QLabel(icon_txt)
            ico.setFixedSize(40, 40)
            ico.setAlignment(Qt.AlignCenter)
            ico.setFont(QFont("Segoe UI Emoji", 17))
            self._launcher_ico_lbls.append(ico)

            lbl_t = QLabel(title_txt)
            lbl_t.setFont(QFont("Segoe UI", 13, QFont.Bold))
            lbl_t.setWordWrap(True)
            self._launcher_title_lbls.append(lbl_t)

            top_r.addWidget(ico)
            top_r.addWidget(lbl_t, 1)
            cv.addLayout(top_r)

            lbl_d = QLabel(desc_txt)
            lbl_d.setWordWrap(True)
            self._launcher_desc_lbls.append(lbl_d)

            btn_open = QPushButton("Mở công cụ  →")
            btn_open.setCursor(Qt.PointingHandCursor)
            btn_open.clicked.connect(lambda _=False, p_i=page_idx, ic=icon_txt, tt=title_txt: self._open_tool_page(p_i, f"{ic}  {tt}"))
            self._launcher_open_btns.append(btn_open)

            cv.addWidget(lbl_d, 1)
            cv.addWidget(btn_open)
            grid.addWidget(card, i // 3, i % 3)

        v.addLayout(grid)
        v.addStretch(1)
        return page

    def _cancel_active(self):
        if self._worker and self._worker.isRunning():
            self._worker.cancel()
            return
        qm = encoder_queue.get_queue_manager()
        if qm is not None:
            qm.pause_queue()

    def _run_bg(
        self,
        fn: Callable,
        on_done: Callable,
        *,
        title: str = "Tác vụ Công cụ AI",
        category: str = "✨ Kho Công Cụ AI",
        source: str = "",
        preset: str = "Studio AI",
        is_gpu_heavy: bool = True,
        use_queue: bool = True,
    ):
        qm = encoder_queue.get_queue_manager()
        if use_queue and qm is not None:
            self.prog.setValue(0)
            self.lbl_status.setText(f"🎞 Đã đẩy '{title}' vào Hàng Chờ — Mở tab Hàng Chờ để Bắt đầu / Tạm dừng.")
            encoder_queue.enqueue_task(
                category=category,
                title=title,
                source_label=source or title,
                preset_summary=preset,
                runner_fn=fn,
                is_gpu_heavy=is_gpu_heavy,
                on_progress_ui=lambda pct, st: (
                    self.prog.setValue(int(min(100, round(pct)))),
                    self.lbl_status.setText(f"▶ {title}: {st}"),
                ),
                on_complete_ui=lambda res: (
                    self.prog.setValue(100),
                    self.lbl_status.setText(f"✅ Hoàn tất: {title}"),
                    on_done(res),
                ),
                on_error_ui=lambda err: self.lbl_status.setText(f"⚠ {title}: {err}"),
            )
            return

        if self._worker and self._worker.isRunning():
            QMessageBox.information(self, "Đang xử lý", "Một công cụ đang chạy, vui lòng đợi xong hoặc bấm Dừng.")
            return
        self.prog.setValue(2)
        self.lbl_status.setText("⏳ Đang xử lý...")
        w = GenericTaskWorker(fn)
        w.log_sig.connect(lambda s: self.lbl_status.setText(s))
        w.prog_sig.connect(lambda f: self.prog.setValue(int(min(100, f * 100))))
        w.done_sig.connect(lambda res: (self.prog.setValue(100), self.lbl_status.setText("✅ Hoàn tất!"), on_done(res)))
        w.err_sig.connect(lambda e: (self.lbl_status.setText(f"⚠ {e}"), QMessageBox.warning(self, "Thông báo", e)))
        self._worker = w
        w.start()

    # ---- 3A: Viral Shorts Clipper ----
    def _build_shorts_ui(self) -> QWidget:
        w = QFrame()
        w.setObjectName("StudioCard")
        v = QVBoxLayout(w)
        v.setContentsMargins(16, 14, 16, 14)
        v.setSpacing(10)

        r1 = QHBoxLayout()
        self.ed_sh_src = QLineEdit()
        self.ed_sh_src.setMinimumHeight(38)
        self.ed_sh_src.setPlaceholderText("Chọn tệp video dài trong máy hoặc dán liên kết YouTube / Facebook / TikTok...")
        b_pick = QPushButton("📂 Chọn video...")
        b_pick.setMinimumHeight(38)
        b_pick.clicked.connect(lambda: self._pick_file_into(self.ed_sh_src))
        r1.addWidget(self.ed_sh_src, 1)
        r1.addWidget(b_pick)
        v.addLayout(r1)

        r1b = QHBoxLayout()
        self.cb_sh_dur = QComboBox()
        self.cb_sh_dur.addItem("Ngắn gọn (15–30 giây)", "15-30")
        self.cb_sh_dur.addItem("Tiêu chuẩn (30–60 giây)", "30-60")
        self.cb_sh_dur.addItem("Chi tiết (60–90 giây)", "60-90")
        self.cb_sh_dur.setCurrentIndex(1)
        self.sp_sh_max = QSpinBox()
        self.sp_sh_max.setRange(1, 10)
        self.sp_sh_max.setValue(6)
        b_find = QPushButton("🔍 AI Tìm Khoảnh Khắc Viral")
        self.btn_sh_find = b_find
        b_find.setMinimumHeight(38)
        b_find.setCursor(Qt.PointingHandCursor)
        b_find.clicked.connect(self._shorts_find)
        r1b.addWidget(QLabel("Độ dài mỗi clip:"))
        r1b.addWidget(self.cb_sh_dur)
        r1b.addSpacing(8)
        r1b.addWidget(QLabel("Số clip tối đa:"))
        r1b.addWidget(self.sp_sh_max)
        r1b.addStretch(1)
        r1b.addWidget(b_find)
        v.addLayout(r1b)

        self.tbl_shorts = QTableWidget(0, 6)
        self.tbl_shorts.setHorizontalHeaderLabels(["Chọn", "Điểm Viral", "Bắt đầu (s)", "Kết thúc (s)", "Tiêu đề đề xuất (Sửa được)", "Lý do thu hút"])
        self.tbl_shorts.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.tbl_shorts.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.tbl_shorts.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.tbl_shorts.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeToContents)
        self.tbl_shorts.horizontalHeader().setSectionResizeMode(4, QHeaderView.Stretch)
        self.tbl_shorts.horizontalHeader().setSectionResizeMode(5, QHeaderView.Stretch)
        v.addWidget(self.tbl_shorts, 1)

        r2 = QHBoxLayout()
        self.cb_sh_sub = QComboBox()
        self.cb_sh_sub.addItem("🎤 In phụ đề Karaoke đổi màu từng chữ", "karaoke")
        self.cb_sh_sub.addItem("📝 In phụ đề theo dòng chuẩn", "line")
        self.cb_sh_sub.addItem("Không in phụ đề", "none")
        self.chk_sh_916 = QCheckBox("📱 Đóng khung dọc 9:16 nền mờ (Shorts/Reels/TikTok)")
        self.chk_sh_916.setChecked(True)
        self.ed_sh_logo = QLineEdit()
        self.ed_sh_logo.setPlaceholderText("Logo góc tùy chọn (.png)...")
        b_logo = QPushButton("Logo...")
        b_logo.clicked.connect(lambda: self._pick_img_into(self.ed_sh_logo))
        b_cut = QPushButton("✂️ Xuất Các Clip Ngắn Đã Chọn")
        self.btn_sh_cut = b_cut
        b_cut.setCursor(Qt.PointingHandCursor)
        b_cut.clicked.connect(self._shorts_export)

        r2.addWidget(self.cb_sh_sub)
        r2.addWidget(self.chk_sh_916)
        r2.addWidget(self.ed_sh_logo, 1)
        r2.addWidget(b_logo)
        r2.addWidget(b_cut)
        v.addLayout(r2)
        return w

    def _shorts_find(self):
        src = self.ed_sh_src.text().strip()
        if not src:
            return
        ai_m, off_k = self.get_ai_prefs()
        dur_p = self.cb_sh_dur.currentData()
        mx = int(self.sp_sh_max.value())
        src_nm = Path(src).name if os.path.exists(src) else src[:46]
        self._run_bg(
            lambda log, progress, cancelled: content_tools.find_viral_clips(
                src, duration_preset=dur_p, max_clips=mx, ai_mode=ai_m, offline_model_key=off_k,
                log=log, progress=progress, cancelled=cancelled
            ),
            self._on_shorts_found,
            title=f"Tìm khoảnh khắc Viral: {src_nm}",
            category="🔥 Tìm Clip Viral",
            source=src,
            preset=f"Độ dài {dur_p}s · Tối đa {mx} clip",
        )

    def _on_shorts_found(self, res):
        self._shorts_video, self._shorts_segs, self._shorts_clips = res
        self.tbl_shorts.setRowCount(len(self._shorts_clips))
        for r, c in enumerate(self._shorts_clips):
            chk = QTableWidgetItem()
            chk.setCheckState(Qt.Checked)
            self.tbl_shorts.setItem(r, 0, chk)
            self.tbl_shorts.setItem(r, 1, QTableWidgetItem(f"🔥 {c['score']}/100"))
            self.tbl_shorts.setItem(r, 2, QTableWidgetItem(f"{c['start']:.2f}"))
            self.tbl_shorts.setItem(r, 3, QTableWidgetItem(f"{c['end']:.2f}"))
            self.tbl_shorts.setItem(r, 4, QTableWidgetItem(c["title"]))
            self.tbl_shorts.setItem(r, 5, QTableWidgetItem(c["reason"]))

    def _shorts_export(self):
        if not self._shorts_video:
            return
        sel = []
        for r in range(self.tbl_shorts.rowCount()):
            if self.tbl_shorts.item(r, 0).checkState() == Qt.Checked:
                sel.append({
                    "start": float(self.tbl_shorts.item(r, 2).text()),
                    "end": float(self.tbl_shorts.item(r, 3).text()),
                    "title": self.tbl_shorts.item(r, 4).text().strip(),
                })
        if not sel:
            return
        sub_m = self.cb_sh_sub.currentData()
        r916 = self.chk_sh_916.isChecked()
        lg = self.ed_sh_logo.text().strip()
        vid_snap = self._shorts_video
        segs_snap = copy.deepcopy(self._shorts_segs)
        sel_snap = copy.deepcopy(sel)
        self._run_bg(
            lambda log, progress, cancelled: content_tools.export_viral_clips(
                vid_snap, segs_snap, sel_snap, burn_sub_mode=sub_m,
                reup_916=r916, logo_path=lg, log=log, progress=progress, cancelled=cancelled
            ),
            lambda outs: _open_file_or_folder(outs[0]) if outs else None,
            title=f"Xuất {len(sel_snap)} Clip Ngắn ({Path(vid_snap).name})",
            category="✂️ Xuất Clip Viral",
            source=vid_snap,
            preset=f"Sub: {sub_m} · {'Khung 9:16' if r916 else 'Khung gốc'}",
        )

    # ---- 3B: Movie Recap & Long-Movie Multi-Episode Series (6-Layer Shield + Clean 2-Row Setup + 3-Pill Studio Drawer) ----
    def _build_recap_ui(self) -> QWidget:
        w = QFrame()
        w.setObjectName("StudioCard")
        v = QVBoxLayout(w)
        v.setContentsMargins(16, 14, 16, 14)
        v.setSpacing(8)

        self.lbl_rc_badge = QLabel(
            "🛡 Khiên Bản Quyền Gen-2 (Lát mỏng 0.6x–1.0x · Đảo lùi nội cảnh · Hòa quang học · Khung 16:9 2 tiêu đề AI)  ·  🔥 Hook Cao Trào 15s đầu  ·  🎙 Khóa 1 giọng 100%"
        )
        self.lbl_rc_badge.setWordWrap(True)
        v.addWidget(self.lbl_rc_badge)

        # ── Row 1: Movie File / Online Link + Quick Jump to Review Studio ──
        r_file = QHBoxLayout()
        r_file.setSpacing(8)
        self.ed_rc_src = QLineEdit()
        self.ed_rc_src.setMinimumHeight(38)
        self.ed_rc_src.setPlaceholderText(
            "Chọn tệp bộ phim (.mp4, .mkv — phim lẻ 2h hoặc phim gộp dài 10–25 tiếng) hoặc dán liên kết trực tuyến..."
        )
        self.ed_rc_src.textChanged.connect(self._update_recap_plan_preview)
        b_pick = QPushButton("📂 Chọn phim...")
        b_pick.setMinimumHeight(38)
        b_pick.setCursor(Qt.PointingHandCursor)
        b_pick.clicked.connect(lambda: (self._pick_file_into(self.ed_rc_src), self._update_recap_plan_preview()))
        b_to_rv = QPushButton("🎬 Mở ở Xưởng Review")
        self.btn_rc_to_rv = b_to_rv
        b_to_rv.setMinimumHeight(38)
        b_to_rv.setCursor(Qt.PointingHandCursor)
        b_to_rv.setToolTip("Đưa phim này sang Xưởng Review để xem & sửa kịch bản hoặc làm Review chuyên sâu")
        b_to_rv.clicked.connect(lambda: (
            self._open_tool_page(7, "🎬  Xưởng Review & Bình Luận Phim (Tối Giản · GPU)"),
            self.review_studio_tab.load_external_source(self.ed_rc_src.text().strip()) if self.ed_rc_src.text().strip() else None,
        ))
        r_file.addWidget(QLabel("Tệp phim:"))
        r_file.addWidget(self.ed_rc_src, 1)
        r_file.addWidget(b_pick)
        r_file.addWidget(b_to_rv)
        v.addLayout(r_file)

        # ── Row 2: Core Production Controls (Episode Mode · Target Minutes · Language · Narrator Voice · Speed · Run) ──
        r_core = QHBoxLayout()
        r_core.setSpacing(6)
        self.cb_rc_split_mode = QComboBox()
        self.cb_rc_split_mode.setMinimumHeight(38)
        self.cb_rc_split_mode.addItem("🎬 Làm 1 Video Tóm Tắt Gọn (Phim lẻ)", "single")
        self.cb_rc_split_mode.addItem("📚 Tự động Series YouTube / FB (~2h gốc ➔ ~14p/tập)", "auto_yt")
        self.cb_rc_split_mode.addItem("📱 Tự động Series TikTok / Reels (~38p gốc ➔ ~3.8p/phần)", "auto_short")
        self.cb_rc_split_mode.addItem("🔢 Chia theo Số Tập cố định (VD: 8 tập, 12 tập...)", "by_count")
        self.cb_rc_split_mode.addItem("⏱ Chia theo Phút phim gốc mỗi tập (VD: 120p/tập)", "by_src_mins")
        self.cb_rc_split_mode.currentIndexChanged.connect(self._on_recap_split_mode_changed)

        self.lbl_rc_ep_cnt = QLabel("Số tập:")
        self.sp_rc_ep_count = QSpinBox()
        self.sp_rc_ep_count.setMinimumHeight(38)
        self.sp_rc_ep_count.setRange(2, 120)
        self.sp_rc_ep_count.setSuffix(" tập")
        self.sp_rc_ep_count.setValue(8)
        self.sp_rc_ep_count.valueChanged.connect(self._update_recap_plan_preview)

        self.lbl_rc_src_m = QLabel("Cắt:")
        self.sp_rc_src_mins = QSpinBox()
        self.sp_rc_src_mins.setMinimumHeight(38)
        self.sp_rc_src_mins.setRange(15, 360)
        self.sp_rc_src_mins.setSingleStep(15)
        self.sp_rc_src_mins.setSuffix("p gốc")
        self.sp_rc_src_mins.setValue(120)
        self.sp_rc_src_mins.valueChanged.connect(self._update_recap_plan_preview)

        self.sp_rc_min = QDoubleSpinBox()
        self.sp_rc_min.setMinimumHeight(38)
        self.sp_rc_min.setRange(1.0, 25.0)
        self.sp_rc_min.setSingleStep(0.5)
        self.sp_rc_min.setPrefix("⏱ ")
        self.sp_rc_min.setSuffix(" phút/tập")
        self.sp_rc_min.setValue(4.5)
        self.sp_rc_min.valueChanged.connect(self._update_recap_plan_preview)

        self.cb_rc_lang = QComboBox()
        self.cb_rc_lang.setMinimumHeight(38)
        for code, lobj in config.LANGUAGES.items():
            self.cb_rc_lang.addItem(lobj.name, code)

        self.cb_rc_voice = QComboBox()
        self.cb_rc_voice.setMinimumHeight(38)
        self._populate_recap_voices(str(self.cb_rc_lang.currentData() or "vi"))
        self.cb_rc_lang.currentIndexChanged.connect(self._on_recap_lang_changed)

        self.sp_rc_speed = QDoubleSpinBox()
        self.sp_rc_speed.setMinimumHeight(38)
        self.sp_rc_speed.setRange(0.70, 1.50)
        self.sp_rc_speed.setSingleStep(0.05)
        self.sp_rc_speed.setDecimals(2)
        self.sp_rc_speed.setPrefix("⏩ ")
        self.sp_rc_speed.setSuffix("x")
        self.sp_rc_speed.setValue(1.00)
        self.sp_rc_speed.setToolTip("Điều chỉnh tốc độ giọng đọc thuyết minh (0.85x chậm rãi · 1.00x chuẩn · 1.15x nhanh gọn)")

        self.btn_rc_go = QPushButton("🎬 Đẩy Vào Hàng Chờ Tạo Review")
        self.btn_rc_go.setMinimumHeight(40)
        self.btn_rc_go.setMinimumWidth(215)
        self.btn_rc_go.setCursor(Qt.PointingHandCursor)
        self.btn_rc_go.clicked.connect(self._recap_run)

        r_core.addWidget(self.cb_rc_split_mode, 2)
        r_core.addWidget(self.lbl_rc_ep_cnt)
        r_core.addWidget(self.sp_rc_ep_count)
        r_core.addWidget(self.lbl_rc_src_m)
        r_core.addWidget(self.sp_rc_src_mins)
        r_core.addWidget(self.sp_rc_min)
        r_core.addWidget(self.cb_rc_lang, 1)
        r_core.addWidget(self.cb_rc_voice, 3)
        r_core.addWidget(self.sp_rc_speed)
        r_core.addWidget(self.btn_rc_go)
        v.addLayout(r_core)

        # ── Row 3: Sleek 3-Pill Studio Drawer Switcher (Zero Clutter, 1-Click Access!) ──
        self._rc_custom_bgm_path: str = ""
        self._rc_sub_roi = (0.04, 0.78, 0.96, 0.96)
        self._rc_wm_boxes: List[List[float]] = []
        self._rc_wm_moving: bool = False
        self._rc_bgm_playing: bool = False
        self._rc_drawer_idx: int = 0

        drawer_bar = QHBoxLayout()
        drawer_bar.setSpacing(6)
        pill_box = QFrame()
        pill_box.setObjectName("PillRail")
        ph = QHBoxLayout(pill_box)
        ph.setContentsMargins(3, 3, 3, 3)
        ph.setSpacing(3)

        self._rc_drawer_btns: List[QPushButton] = []
        drawer_titles = [
            "🛡 Khiên Bản Quyền & Khung Tiêu Đề 2 Dòng",
            "🎯 Hook Cao Trào & Nhịp Hình / Phụ Đề",
            "🎵 Nhạc Nền (20 Thể Loại) & Xóa Sub/Logo",
        ]
        for d_i, d_lbl in enumerate(drawer_titles):
            b_d = QPushButton(d_lbl)
            b_d.setMinimumHeight(30)
            b_d.setCursor(Qt.PointingHandCursor)
            b_d.clicked.connect(lambda _=False, idx=d_i: self._switch_rc_drawer_page(idx))
            ph.addWidget(b_d)
            self._rc_drawer_btns.append(b_d)

        self.btn_rc_fold_drawer = QPushButton("▴ Thu gọn")
        self.btn_rc_fold_drawer.setCheckable(True)
        self.btn_rc_fold_drawer.setMinimumHeight(30)
        self.btn_rc_fold_drawer.setCursor(Qt.PointingHandCursor)
        self.btn_rc_fold_drawer.toggled.connect(lambda folded: (
            self.w_rc_drawer_host.setVisible(not folded),
            self.btn_rc_fold_drawer.setText("▾ Mở cài đặt nâng cao" if folded else "▴ Thu gọn"),
        ))

        drawer_bar.addWidget(pill_box, 1)
        drawer_bar.addWidget(self.btn_rc_fold_drawer)
        v.addLayout(drawer_bar)

        self.w_rc_drawer_host = QFrame()
        self.w_rc_drawer_host.setObjectName("SubtleDrawer")
        dh_lay = QVBoxLayout(self.w_rc_drawer_host)
        dh_lay.setContentsMargins(12, 8, 12, 8)
        dh_lay.setSpacing(0)
        self.rc_drawer_stack = QStackedWidget()

        # --- Drawer Page 0: 6-Layer Hollywood Copyright Shield & Hybrid 2-Line Title Frame ---
        pg_shield = QWidget()
        ps_v = QVBoxLayout(pg_shield)
        ps_v.setContentsMargins(0, 0, 0, 0)
        ps_v.setSpacing(6)

        rs1 = QHBoxLayout()
        rs1.setSpacing(8)
        self.cb_rc_shield = QComboBox()
        self.cb_rc_shield.setMinimumHeight(34)
        for sh_c, sh_l in copyright_shield.SHIELD_MODES:
            self.cb_rc_shield.addItem(sh_l, sh_c)
        idx_sh_def = self.cb_rc_shield.findData("hollywood_max")
        if idx_sh_def >= 0:
            self.cb_rc_shield.setCurrentIndex(idx_sh_def)
        self.cb_rc_shield.currentIndexChanged.connect(self._on_rc_shield_changed)

        self.cb_rc_banner_style = QComboBox()
        self.cb_rc_banner_style.setMinimumHeight(34)
        for bs_c, bs_l in copyright_shield.BANNER_STYLES:
            self.cb_rc_banner_style.addItem(bs_l, bs_c)
        self.cb_rc_banner_style.currentIndexChanged.connect(self._on_rc_shield_changed)

        rs1.addWidget(QLabel("🛡 Khiên:"))
        rs1.addWidget(self.cb_rc_shield, 3)
        rs1.addWidget(QLabel("🎨 Khung chữ:"))
        rs1.addWidget(self.cb_rc_banner_style, 2)
        ps_v.addLayout(rs1)

        rs2 = QHBoxLayout()
        rs2.setSpacing(8)
        self.ed_rc_top_title = QLineEdit()
        self.ed_rc_top_title.setMinimumHeight(34)
        self.ed_rc_top_title.setPlaceholderText("Thanh chữ TRÊN (căn phải) — Để trống = AI tự điền Tên phim Quốc tế (VD: Avengers: Doomsday)")
        self.ed_rc_bot_title = QLineEdit()
        self.ed_rc_bot_title.setMinimumHeight(34)
        self.ed_rc_bot_title.setPlaceholderText("Thanh chữ DƯỚI (căn trái) — Để trống = AI tự dịch Tên phim theo ngôn ngữ đích")
        rs2.addWidget(QLabel("🏷️ Tiêu đề khung:"))
        rs2.addWidget(self.ed_rc_top_title, 1)
        rs2.addWidget(self.ed_rc_bot_title, 1)
        ps_v.addLayout(rs2)
        self.rc_drawer_stack.addWidget(pg_shield)

        # --- Drawer Page 1: Opening Hook, Base Pacing, Karaoke Subtitles & SEO Pack ---
        pg_hook = QWidget()
        ph_v = QVBoxLayout(pg_hook)
        ph_v.setContentsMargins(0, 2, 0, 2)
        ph_v.setSpacing(6)
        rh1 = QHBoxLayout()
        rh1.setSpacing(8)
        self.cb_rc_hook = QComboBox()
        self.cb_rc_hook.setMinimumHeight(34)
        from . import hook_director
        for hm_code, hm_lbl in hook_director.HOOK_MODES:
            self.cb_rc_hook.addItem(hm_lbl, hm_code)

        self.cb_rc_vspeed = QComboBox()
        self.cb_rc_vspeed.setMinimumHeight(34)
        for vs_code, vs_lbl in content_tools.RECAP_VISUAL_SPEED_PRESETS:
            self.cb_rc_vspeed.addItem(vs_lbl, vs_code)

        self.chk_rc_burn = QCheckBox("🎤 Phụ đề Karaoke 1:1")
        self.chk_rc_burn.setChecked(True)
        self.chk_rc_seo = QCheckBox("📝 Kèm Tiêu đề & Hashtag (.post.txt)")
        self.chk_rc_seo.setChecked(True)

        rh1.addWidget(QLabel("🎯 Hook 15s đầu:"))
        rh1.addWidget(self.cb_rc_hook, 3)
        rh1.addWidget(QLabel("🎞 Nhịp hình:"))
        rh1.addWidget(self.cb_rc_vspeed, 2)
        rh1.addWidget(self.chk_rc_burn)
        rh1.addWidget(self.chk_rc_seo)
        ph_v.addLayout(rh1)
        self.rc_drawer_stack.addWidget(pg_hook)

        # --- Drawer Page 2: 20-Genre BGM + Original Audio + Post-Montage De-Sub / De-Logo ---
        pg_aud_clean = QWidget()
        pac_v = QVBoxLayout(pg_aud_clean)
        pac_v.setContentsMargins(0, 0, 0, 0)
        pac_v.setSpacing(6)

        r_aud = QHBoxLayout()
        r_aud.setSpacing(6)
        self.cb_rc_bgm = QComboBox()
        self.cb_rc_bgm.setMinimumHeight(33)
        for b_code, b_lbl in bgm_studio.BGM_PRESETS:
            self.cb_rc_bgm.addItem(b_lbl, b_code)
        self.cb_rc_bgm.setCurrentIndex(1)
        self.cb_rc_bgm.activated.connect(self._on_rc_bgm_activated)

        self.btn_rc_bgm_prev = QPushButton("🔊 Nghe thử")
        self.btn_rc_bgm_prev.setMinimumHeight(33)
        self.btn_rc_bgm_prev.setCursor(Qt.PointingHandCursor)
        self.btn_rc_bgm_prev.clicked.connect(self._toggle_rc_bgm_preview)

        self.sp_rc_bgm_vol = QSpinBox()
        self.sp_rc_bgm_vol.setMinimumHeight(33)
        self.sp_rc_bgm_vol.setRange(0, 55)
        self.sp_rc_bgm_vol.setValue(12)
        self.sp_rc_bgm_vol.setSuffix("%")

        self.cb_rc_orig_mode = QComboBox()
        self.cb_rc_orig_mode.setMinimumHeight(33)
        for om_code, om_lbl in bgm_studio.ORIG_AUDIO_MODES:
            self.cb_rc_orig_mode.addItem(om_lbl, om_code)
        self.cb_rc_orig_mode.currentIndexChanged.connect(
            lambda: self.sp_rc_orig_vol.setEnabled(
                (self.cb_rc_orig_mode.currentData() or "") != "mute"
                and (self.cb_rc_shield.currentData() or "") != "hollywood_max"
            )
        )

        self.sp_rc_orig_vol = QSpinBox()
        self.sp_rc_orig_vol.setMinimumHeight(33)
        self.sp_rc_orig_vol.setRange(0, 65)
        self.sp_rc_orig_vol.setValue(10)
        self.sp_rc_orig_vol.setSuffix("%")

        r_aud.addWidget(QLabel("🎵 Nhạc nền:"))
        r_aud.addWidget(self.cb_rc_bgm, 3)
        r_aud.addWidget(self.btn_rc_bgm_prev)
        r_aud.addWidget(self.sp_rc_bgm_vol)
        r_aud.addSpacing(8)
        r_aud.addWidget(QLabel("🎬 Tiếng gốc:"))
        r_aud.addWidget(self.cb_rc_orig_mode, 2)
        r_aud.addWidget(self.sp_rc_orig_vol)
        pac_v.addLayout(r_aud)

        r_clean = QHBoxLayout()
        r_clean.setSpacing(8)
        self.chk_rc_clean_sub = QCheckBox("🟦 Xóa phụ đề cứng cũ")
        self.chk_rc_clean_logo = QCheckBox("🟧 Xóa Logo góc / Watermark")
        self.cb_rc_clean_method = QComboBox()
        self.cb_rc_clean_method.setMinimumHeight(32)
        for wm_c, wm_l in watermark.WM_METHODS:
            self.cb_rc_clean_method.addItem(wm_l, wm_c)
        self.btn_rc_pick_roi = QPushButton("🎯 Khoanh vùng xóa trên phim...")
        self.btn_rc_pick_roi.setMinimumHeight(32)
        self.btn_rc_pick_roi.setCursor(Qt.PointingHandCursor)
        self.btn_rc_pick_roi.clicked.connect(self._open_rc_clean_roi_picker)

        r_clean.addWidget(self.chk_rc_clean_sub)
        r_clean.addWidget(self.chk_rc_clean_logo)
        r_clean.addWidget(QLabel("Thuật toán:"))
        r_clean.addWidget(self.cb_rc_clean_method, 1)
        r_clean.addWidget(self.btn_rc_pick_roi)
        pac_v.addLayout(r_clean)
        self.rc_drawer_stack.addWidget(pg_aud_clean)

        dh_lay.addWidget(self.rc_drawer_stack)
        v.addWidget(self.w_rc_drawer_host)

        self.lbl_rc_plan = QLabel(
            "💡 Chọn tệp phim để xem dự tính chia tập tự động. Để trống 2 ô Tiêu đề khung để AI tự điền tên phim riêng cho từng tập / từng bộ phim trong Hàng Chờ!"
        )
        self.lbl_rc_plan.setWordWrap(True)
        v.addWidget(self.lbl_rc_plan)

        self.txt_rc_story = QPlainTextEdit()
        self.txt_rc_story.setReadOnly(True)
        self.txt_rc_story.setPlaceholderText(
            "Lịch chia tập Series & kịch bản tóm tắt từng phân đoạn kèm mốc cảnh sẽ hiển thị tại đây..."
        )
        v.addWidget(self.txt_rc_story, 1)

        self._rc_probed_cache: Dict[str, float] = {}
        self._switch_rc_drawer_page(0)
        self._on_rc_shield_changed()
        self._on_recap_split_mode_changed()
        return w

    def _switch_rc_drawer_page(self, idx: int, mode: str | None = None):
        self._rc_drawer_idx = idx
        if hasattr(self, "rc_drawer_stack"):
            self.rc_drawer_stack.setCurrentIndex(idx)
        if hasattr(self, "btn_rc_fold_drawer") and self.btn_rc_fold_drawer.isChecked():
            self.btn_rc_fold_drawer.setChecked(False)
        t = ui_theme.get_tokens(mode)
        for i, b in enumerate(getattr(self, "_rc_drawer_btns", [])):
            if i == idx:
                b.setStyleSheet(
                    f"QPushButton {{ background:{t['bg_surface']}; color:{t['accent_tint_text']}; font-weight:700; "
                    f"border:1px solid {t['border_subtle']}; border-radius:7px; padding:4px 12px; font-size:12px; }}"
                )
            else:
                b.setStyleSheet(
                    f"QPushButton {{ background:transparent; color:{t['text_secondary']}; font-weight:600; "
                    f"border:none; border-radius:7px; padding:4px 12px; font-size:12px; }}"
                    f"QPushButton:hover {{ color:{t['text_primary']}; }}"
                )

    def _on_rc_shield_changed(self):
        sh_m = str(self.cb_rc_shield.currentData() or "off")
        bs_m = str(self.cb_rc_banner_style.currentData() or "starry_gold")
        can_style = sh_m in ("hollywood_max", "mirror_frame")
        can_text = can_style and bs_m != "none"
        self.cb_rc_banner_style.setEnabled(can_style)
        self.ed_rc_top_title.setEnabled(can_text)
        self.ed_rc_bot_title.setEnabled(can_text)
        if hasattr(self, "cb_rc_vspeed"):
            uses_wave = sh_m in ("hollywood_max", "wave_cut_only")
            self.cb_rc_vspeed.setEnabled(not uses_wave)
            if uses_wave:
                self.cb_rc_vspeed.setToolTip("Đang điều phối tự động bởi Sóng tốc độ 3 pha (1.03x ➔ 1.85x ➔ 0.66x) của Khiên Bản Quyền")
        if hasattr(self, "cb_rc_orig_mode") and hasattr(self, "sp_rc_orig_vol"):
            is_hm = sh_m == "hollywood_max"
            self.cb_rc_orig_mode.setEnabled(not is_hm)
            self.sp_rc_orig_vol.setEnabled((not is_hm) and (self.cb_rc_orig_mode.currentData() or "") != "mute")

    def _on_recap_split_mode_changed(self):
        mode = self.cb_rc_split_mode.currentData() or "single"
        is_cnt = mode == "by_count"
        is_srcm = mode == "by_src_mins"
        self.lbl_rc_ep_cnt.setVisible(is_cnt)
        self.sp_rc_ep_count.setVisible(is_cnt)
        self.lbl_rc_src_m.setVisible(is_srcm)
        self.sp_rc_src_mins.setVisible(is_srcm)

        # Smart recommended output minutes per episode when switching presets
        self.sp_rc_min.blockSignals(True)
        if mode == "auto_yt":
            self.sp_rc_min.setValue(14.0)
        elif mode == "auto_short":
            self.sp_rc_min.setValue(3.8)
        elif mode == "by_count" and self.sp_rc_min.value() < 6.0:
            self.sp_rc_min.setValue(12.0)
        elif mode == "by_src_mins" and self.sp_rc_min.value() < 6.0:
            self.sp_rc_min.setValue(12.0)
        elif mode == "single" and self.sp_rc_min.value() >= 13.5:
            self.sp_rc_min.setValue(4.5)
        self.sp_rc_min.blockSignals(False)
        self._update_recap_plan_preview()

    def _probe_recap_duration_fast(self, src: str) -> Optional[float]:
        if not src or src.startswith(("http://", "https://")) or not os.path.isfile(src):
            return None
        if src in self._rc_probed_cache:
            return self._rc_probed_cache[src]
        try:
            info = media.probe(src)
            d = float(info.get("duration") or 0.0)
            if d > 1.0:
                self._rc_probed_cache[src] = d
                return d
        except Exception:
            pass
        return None

    def _update_recap_plan_preview(self):
        if not hasattr(self, "lbl_rc_plan"):
            return
        src = self.ed_rc_src.text().strip()
        mode = self.cb_rc_split_mode.currentData() or "single"
        dur = self._probe_recap_duration_fast(src)
        if dur is None:
            if mode == "single":
                self.lbl_rc_plan.setText("🎬 Chế độ 1 Video Tóm Tắt Gọn: Phù hợp phim lẻ dưới 2.5 tiếng.")
            else:
                self.lbl_rc_plan.setText(
                    "📚 Chế độ Chia Tập Series: Tự động cắt phim dài thành từng Tập đẩy vào 🎞 Hàng Chờ, khóa Sổ tay nhân vật & nối mạch Cliffhanger liên tập."
                )
            return

        plans = content_tools.plan_movie_recap_episodes(
            duration_sec=dur,
            split_mode=mode,
            num_episodes=int(self.sp_rc_ep_count.value()),
            src_minutes_per_ep=float(self.sp_rc_src_mins.value()),
            target_recap_minutes=float(self.sp_rc_min.value()),
        )
        n_eps = len(plans)
        tot_str = content_tools._format_hhmm(dur)
        if n_eps <= 1:
            tip = " (💡 Phim khá dài — khuyên chọn '📚 Tự động Series YouTube / FB' để chia nhiều tập chi tiết hơn!)" if dur >= 7200 else ""
            self.lbl_rc_plan.setText(
                f"📊 Phim gốc dài {tot_str} ➔ Xuất 1 video tóm tắt (~{plans[0]['target_minutes']:.1f} phút){tip}"
            )
        else:
            avg_src = content_tools._format_hhmm(plans[0]["src_duration"])
            tot_out = sum(p["target_minutes"] for p in plans)
            self.lbl_rc_plan.setText(
                f"📊 Phim gốc dài {tot_str} ➔ Tự chia thành {n_eps} Tập (~{avg_src} gốc/tập ➔ xuất ~{plans[0]['target_minutes']:.1f} phút/tập · "
                f"tổng ~{tot_out:.0f} phút thành phẩm) · Tự lưu Sổ tay nhân vật & đẩy {n_eps} tác vụ vào 🎞 Hàng Chờ!"
            )

    def _on_recap_lang_changed(self):
        lang_code = str(self.cb_rc_lang.currentData() or "vi")
        prev_v = str(self.cb_rc_voice.currentData() or "")
        self._populate_recap_voices(lang_code, preserve_voice=prev_v)

    @staticmethod
    def _is_recap_voice_compatible(voice_id: str, lang_code: str) -> bool:
        low = (voice_id or "").lower().strip()
        if not low:
            return False
        if low.startswith(("gemini_live:", "myvoice:")) or low in ("male_deep", "female_young"):
            return True
        if low.startswith("vn:"):
            return lang_code == "vi"
        if low.startswith("vv:"):
            return lang_code == "ja"
        if low.startswith("st2:"):
            return lang_code == "ko"
        if "multilingual" in low:
            return True
        raw_ev = low.split("edge:", 1)[1] if low.startswith("edge:") else low
        lobj = config.LANGUAGES.get(lang_code, config.LANGUAGES["vi"])
        return raw_ev.startswith(lobj.whisper_code.lower() + "-")

    def _populate_recap_voices(self, lang_code: str = "vi", preserve_voice: str = ""):
        lang_code = lang_code if lang_code in config.LANGUAGES else "vi"
        self.cb_rc_voice.blockSignals(True)
        self.cb_rc_voice.clear()

        if lang_code == "vi":
            self.cb_rc_voice.addItem("🇻🇳 VieNeu v3.8 (48kHz): Thiện Minh — Nam Miền Bắc Review Điện Ảnh Cảm Xúc", "vn:Thiện Minh")
            self.cb_rc_voice.addItem("🇻🇳 VieNeu v3.8 (48kHz): Thái Sơn — Nam Miền Nam Kể Chuyện Tự Nhiên", "vn:Thái Sơn")
            self.cb_rc_voice.addItem("🇻🇳 VieNeu v3.8 (48kHz): Ngọc Linh — Nữ Miền Bắc Truyền Cảm Sâu Lắng", "vn:Ngọc Linh")
            self.cb_rc_voice.addItem("🇻🇳 VieNeu v3.8 (48kHz): Thục Đoan — Nữ Miền Nam Mềm Mại Cuốn Hút", "vn:Thục Đoan")
            self.cb_rc_voice.addItem("☁️ Nam Minh — Thuyết minh siêu nhanh (Edge TTS - Nhẹ VRAM)", "edge:vi-VN-NamMinhNeural|-5Hz")
            self.cb_rc_voice.addItem("☁️ Hoài My — Nữ tự nhiên siêu nhanh (Edge TTS - Nhẹ VRAM)", "edge:vi-VN-HoaiMyNeural")
        elif lang_code == "ja":
            self.cb_rc_voice.addItem("🇯🇵 VOICEVOX: 青山龍星 (Aoyama Ryusei) — Nam Trầm #1 Review Phim Nhật", "vv:13")
            self.cb_rc_voice.addItem("🇯🇵 VOICEVOX: 四国めたん (Shikoku Metan) — Nữ Bình Luận Sắc Sảo Nhật", "vv:2")
            self.cb_rc_voice.addItem("🇯🇵 VOICEVOX: No.7 (アナウンス) — Nữ Phát Thanh Viên Nhật Bản", "vv:30")
            self.cb_rc_voice.addItem("☁️ Keita — Nam Nhật tự nhiên (Edge Neural)", "edge:ja-JP-KeitaNeural")
            self.cb_rc_voice.addItem("☁️ Nanami — Nữ Nhật truyền cảm (Edge Neural)", "edge:ja-JP-NanamiNeural")
        elif lang_code == "ko":
            self.cb_rc_voice.addItem("🇰🇷 Supertone M1 — Nam Hàn Trầm Điện Ảnh #1 영화 리뷰 (Supertonic ONNX)", "st2:M1")
            self.cb_rc_voice.addItem("🇰🇷 Supertone F1 — Nữ Hàn Chuẩn Seoul Sắc Nét (Supertonic ONNX)", "st2:F1")
            self.cb_rc_voice.addItem("🇰🇷 Supertone M3 — Nam Hàn Phân Tích Chuyên Sâu (Supertonic ONNX)", "st2:M3")
            self.cb_rc_voice.addItem("☁️ In-Joon — Nam Hàn ấm áp (Edge Neural)", "edge:ko-KR-InJoonNeural")
            self.cb_rc_voice.addItem("☁️ Sun-Hi — Nữ Hàn trong trẻo (Edge Neural)", "edge:ko-KR-SunHiNeural")
        else:
            # Populate top native narrator voices for English (US/UK), Chinese, French, German, Spanish, etc.!
            seen_specs = set()
            for vopt in config.get_voices_for_lang(lang_code)[:8]:
                spec = f"edge:{config.encode_voice_spec(vopt)}"
                if spec in seen_specs:
                    continue
                seen_specs.add(spec)
                self.cb_rc_voice.addItem(f"☁️ {vopt.name}", spec)

        # Universal multilingual narrator engines (work natively across all 15 languages!)
        self.cb_rc_voice.addItem("✨ Gemini 4 Live — Nam Trầm Review Phim (Charon · Đa ngôn ngữ · 0% CPU/GPU)", "gemini_live:Charon")
        self.cb_rc_voice.addItem("✨ Gemini 4 Live — Nữ Trẻ Kể Chuyện (Kore · Đa ngôn ngữ · 0% CPU/GPU)", "gemini_live:Kore")
        self.cb_rc_voice.addItem("✨ Gemini 4 Live — Nam Sáng Thuyết Minh (Puck · Đa ngôn ngữ · 0% CPU/GPU)", "gemini_live:Puck")
        self.cb_rc_voice.addItem("👨 Giọng Nam Trầm Review Phim (OmniVoice AI · Đa ngôn ngữ)", "male_deep")
        self.cb_rc_voice.addItem("👩 Giọng Nữ Truyền Cảm (OmniVoice AI · Đa ngôn ngữ)", "female_young")
        for sv in voice_recorder.list_saved_voices():
            self.cb_rc_voice.addItem(f"🎙 Giọng của tôi: {sv['name']}", f"myvoice:{sv['id']}")

        if preserve_voice and self._is_recap_voice_compatible(preserve_voice, lang_code):
            idx_keep = self.cb_rc_voice.findData(preserve_voice)
            if idx_keep >= 0:
                self.cb_rc_voice.setCurrentIndex(idx_keep)
            else:
                self.cb_rc_voice.setCurrentIndex(0)
        else:
            self.cb_rc_voice.setCurrentIndex(0)
        self.cb_rc_voice.blockSignals(False)

    def _on_rc_bgm_activated(self, idx: int):
        code = str(self.cb_rc_bgm.itemData(idx) or "none")
        self.sp_rc_bgm_vol.setEnabled(code != "none")
        if code == "custom_file":
            p, _ = QFileDialog.getOpenFileName(
                self, "Chọn tệp nhạc nền Review Phim", "", "Âm thanh (*.mp3 *.wav *.m4a *.flac *.aac *.ogg)"
            )
            if p and os.path.isfile(p):
                self._rc_custom_bgm_path = p
                self.cb_rc_bgm.setItemText(idx, f"📂 Nhạc riêng: {Path(p).name[:38]}")
            elif not self._rc_custom_bgm_path:
                self.cb_rc_bgm.setCurrentIndex(1)

    def _toggle_rc_bgm_preview(self):
        if sys.platform == "win32":
            import winsound
            if getattr(self, "_rc_bgm_playing", False):
                winsound.PlaySound(None, winsound.SND_PURGE)
                self._rc_bgm_playing = False
                self.btn_rc_bgm_prev.setText("🔊 Nghe thử")
                return
        code = str(self.cb_rc_bgm.currentData() or "none")
        if code == "none":
            QMessageBox.information(self, "Nhạc nền đang tắt", "Hãy chọn một thể loại nhạc nền trong danh sách để nghe thử!")
            return
        try:
            wav_p = bgm_studio.synthesize_bgm_preview_wav(code, custom_bgm_path=self._rc_custom_bgm_path, preview_sec=10.0)
            if sys.platform == "win32":
                import winsound
                winsound.PlaySound(wav_p, winsound.SND_FILENAME | winsound.SND_ASYNC)
                self._rc_bgm_playing = True
                self.btn_rc_bgm_prev.setText("⏹ Dừng nghe")
                QTimer.singleShot(10200, lambda: (
                    setattr(self, "_rc_bgm_playing", False),
                    self.btn_rc_bgm_prev.setText("🔊 Nghe thử"),
                ))
            else:
                _play_media_default(wav_p)
        except Exception as e:
            QMessageBox.warning(self, "Nghe thử nhạc nền", str(e))

    def _open_rc_clean_roi_picker(self):
        src = self.ed_rc_src.text().strip()
        if not src or not os.path.isfile(src):
            QMessageBox.information(
                self,
                "Chọn tệp phim trên máy",
                "Hãy chọn tệp video bộ phim trên máy tính trước để mở khung hình khoanh vùng Phụ đề & Logo góc.\n"
                "(Nếu bạn dùng liên kết trực tuyến, bạn vẫn có thể tích thẳng ô '🟦 Xóa phụ đề cứng cũ' và '🟧 Xóa Logo góc' để AI tự dò tự động!).",
            )
            return
        dlg = recap_roi_dialog.RecapCleanRoiDialog(
            video_path=src,
            clean_subs=self.chk_rc_clean_sub.isChecked(),
            sub_roi=self._rc_sub_roi,
            clean_logos=self.chk_rc_clean_logo.isChecked(),
            wm_boxes=self._rc_wm_boxes,
            wm_auto_moving=self._rc_wm_moving,
            clean_method=str(self.cb_rc_clean_method.currentData() or "telea"),
            parent=self,
        )
        if dlg.exec() == QDialog.Accepted:
            spec = dlg.result_spec()
            self.chk_rc_clean_sub.setChecked(bool(spec["clean_old_subs"]))
            self._rc_sub_roi = tuple(spec["sub_roi"])
            self.chk_rc_clean_logo.setChecked(bool(spec["clean_logos"]))
            self._rc_wm_boxes = list(spec["wm_boxes"])
            self._rc_wm_moving = bool(spec["wm_auto_moving"])
            idx_m = self.cb_rc_clean_method.findData(spec["clean_method"])
            if idx_m >= 0:
                self.cb_rc_clean_method.setCurrentIndex(idx_m)
            tags = []
            if spec["clean_old_subs"]:
                tags.append("1 vùng Sub")
            if self._rc_wm_boxes:
                tags.append(f"{len(self._rc_wm_boxes)} Logo")
            elif spec["clean_logos"]:
                tags.append("Logo tự dò")
            self.btn_rc_pick_roi.setText(f"🎯 Đã khoanh ({' + '.join(tags)})" if tags else "🎯 Khoanh vùng xóa trên phim...")

    def _recap_run(self):
        src = self.ed_rc_src.text().strip()
        if not src:
            return
        ai_m, off_k = self.get_ai_prefs()
        mins = float(self.sp_rc_min.value())
        lang = self.cb_rc_lang.currentData() or "vi"
        v_id = self.cb_rc_voice.currentData() or "male_deep"
        sp_val = float(self.sp_rc_speed.value())
        vs_mode = self.cb_rc_vspeed.currentData() or "auto_smart"
        vs_short = {
            "auto_smart": "Hình Auto 1.05–1.35x",
            "cinema_125": "Hình 1.25x",
            "action_145": "Hình 1.45x",
            "orig_100": "Hình 1.0x",
        }.get(vs_mode, vs_mode)
        s_mode = self.cb_rc_split_mode.currentData() or "single"
        ep_cnt = int(self.sp_rc_ep_count.value())
        src_m = float(self.sp_rc_src_mins.value())
        want_burn = bool(self.chk_rc_burn.isChecked())
        want_seo = bool(self.chk_rc_seo.isChecked())
        bgm_m = str(self.cb_rc_bgm.currentData() or "none")
        bgm_v = float(self.sp_rc_bgm_vol.value()) / 100.0
        bgm_custom = str(self._rc_custom_bgm_path or "")
        orig_m = str(self.cb_rc_orig_mode.currentData() or "smart_duck")
        orig_v = float(self.sp_rc_orig_vol.value()) / 100.0
        cl_sub = bool(self.chk_rc_clean_sub.isChecked())
        cl_roi = tuple(self._rc_sub_roi)
        cl_logo = bool(self.chk_rc_clean_logo.isChecked())
        cl_boxes = copy.deepcopy(self._rc_wm_boxes)
        cl_mov = bool(self._rc_wm_moving)
        cl_meth = str(self.cb_rc_clean_method.currentData() or "telea")
        hook_m = str(self.cb_rc_hook.currentData() or "climax_combo")
        sh_m = str(self.cb_rc_shield.currentData() or "hollywood_max")
        bs_m = str(self.cb_rc_banner_style.currentData() or "starry_gold")
        b_top_u = self.ed_rc_top_title.text().strip()
        b_bot_u = self.ed_rc_bot_title.text().strip()
        sh_badge = {
            "hollywood_max": "🛡Khiên6Lớp",
            "wave_cut_only": "⚡KhiênSóng<3s",
            "mirror_frame": "🪞KhiênGương+Khung",
            "off": vs_short,
        }.get(sh_m, vs_short)
        extra_opts = dict(
            bgm_mode=bgm_m,
            bgm_vol=bgm_v,
            custom_bgm_path=bgm_custom,
            orig_audio_mode=orig_m,
            orig_audio_vol=orig_v,
            clean_old_subs=cl_sub,
            sub_roi=cl_roi,
            clean_logos=cl_logo,
            wm_boxes=cl_boxes,
            wm_auto_moving=cl_mov,
            clean_method=cl_meth,
            hook_mode=hook_m,
            shield_mode=sh_m,
            banner_style=bs_m,
            banner_top_text=b_top_u,
            banner_bottom_text=b_bot_u,
        )
        eng = "omnivoice" if omnivoice_tts.is_omnivoice_available() else "edge"

        dur = self._probe_recap_duration_fast(src)
        plans = (
            content_tools.plan_movie_recap_episodes(
                duration_sec=dur,
                split_mode=s_mode,
                num_episodes=ep_cnt,
                src_minutes_per_ep=src_m,
                target_recap_minutes=mins,
            )
            if dur is not None
            else None
        )

        # Case A: Local Multi-Episode Series -> Enqueue each Episode 1..N into Central Encoder Queue!
        if plans is not None and len(plans) > 1:
            src_p = Path(src).resolve()
            series_folder = str(src_p.parent / f"{src_p.stem}_RecapSeries")
            n_eps = len(plans)

            plan_lines = [
                f"📚 ĐÃ LÊN LỊCH SERIES REVIEW PHIM DÀI ({n_eps} TẬP) VÀO TAB '🎞 HÀNG CHỜ':",
                f"📂 Thư mục xuất Series & Sổ tay nhân vật: {series_folder}",
                "",
            ]
            batch_specs: List[dict] = []
            qm = encoder_queue.get_queue_manager()
            for ep in plans:
                ep_i = int(ep["ep_index"])
                s0 = float(ep["src_start"])
                s1 = float(ep["src_end"])
                t_m = float(ep["target_minutes"])
                rng_lbl = f"{content_tools._format_hhmm(s0)} → {content_tools._format_hhmm(s1)}"
                plan_lines.append(f"  • Tập {ep_i:02d}/{n_eps:02d}: Khung phim gốc [{rng_lbl}] ➔ Xuất ~{t_m:.1f} phút")

                def _make_ep_runner(_ep_i=ep_i, _s0=s0, _s1=s1, _tm=t_m):
                    return lambda log, progress, cancelled: content_tools.create_movie_recap_episode(
                        src,
                        target_minutes=_tm,
                        narrate_lang=lang,
                        tts_engine_name=eng,
                        voice_preset_or_id=v_id,
                        speech_speed=sp_val,
                        visual_speed_mode=vs_mode,
                        ai_mode=ai_m,
                        offline_model_key=off_k,
                        burn_subs=want_burn,
                        ep_index=_ep_i,
                        ep_total=n_eps,
                        src_start=_s0,
                        src_end=_s1,
                        series_dir=series_folder,
                        gen_seo_post=want_seo,
                        **extra_opts,
                        log=log,
                        progress=progress,
                        cancelled=cancelled,
                    )

                def _make_ep_done(_ep_i=ep_i):
                    def _cb(res):
                        out_p, chs = res
                        ep_txt = f"\n\n━━━ ✅ HOÀN TẤT TẬP {_ep_i:02d}/{n_eps:02d}: {Path(out_p).name} ━━━\n" + "\n".join(
                            f"[{c['scene_start']:.1f}s → {c['scene_end']:.1f}s · {c.get('spoken_duration', 0):.1f}s]  {c['narration']}"
                            for c in chs
                        )
                        self.txt_rc_story.appendPlainText(ep_txt)
                        if _ep_i == n_eps:
                            _open_file_or_folder(out_p)
                    return _cb

                ep_title = f"[Tập {ep_i:02d}/{n_eps:02d}] Review: {src_p.name}"
                ep_preset = f"Gốc {rng_lbl} ➔ ~{t_m:.1f}p · {lang.upper()} · Đọc {sp_val:.2f}x · {sh_badge}"
                if qm is not None:
                    batch_specs.append({
                        "category": "📚 Review Phim Dài (Series)",
                        "title": ep_title,
                        "source_label": src,
                        "preset_summary": ep_preset,
                        "runner_fn": _make_ep_runner(),
                        "is_gpu_heavy": True,
                        "on_complete_ui": _make_ep_done(),
                    })
                else:
                    self._run_bg(
                        _make_ep_runner(),
                        _make_ep_done(),
                        title=ep_title,
                        category="📚 Review Phim Dài (Series)",
                        source=src,
                        preset=ep_preset,
                    )

            if batch_specs:
                encoder_queue.enqueue_tasks_batch(batch_specs)

            plan_lines.append("")
            plan_lines.append("💡 Bạn có thể chuyển sang tab '🎞 Hàng Chờ' để theo dõi, Tạm dừng (0% CPU/GPU) hoặc Tiếp tục từng tập bất cứ lúc nào!")
            self.txt_rc_story.setPlainText("\n".join(plan_lines))
            self.lbl_status.setText(f"📚 Đã đẩy trọn bộ {n_eps} Tập Review Phim vào 🎞 Hàng Chờ!")
            return

        # Case B: Single-Movie Recap (or Online Link that resolves at runtime)
        def _single_or_url_runner(log, progress, cancelled):
            local_v, _t = content_tools.resolve_input_media(src, log=log, cancelled=cancelled)
            if s_mode != "single":
                d_info = media.probe(local_v)
                url_plans = content_tools.plan_movie_recap_episodes(
                    duration_sec=float(d_info["duration"]),
                    split_mode=s_mode,
                    num_episodes=ep_cnt,
                    src_minutes_per_ep=src_m,
                    target_recap_minutes=mins,
                )
                if len(url_plans) > 1:
                    s_dir = str(Path(local_v).resolve().parent / f"{Path(local_v).stem}_RecapSeries")
                    last_out, all_chs = "", []
                    for idx_u, ep_u in enumerate(url_plans):
                        p_base = idx_u / float(len(url_plans))
                        p_span = 1.0 / float(len(url_plans))
                        last_out, chs_u = content_tools.create_movie_recap_episode(
                            local_v,
                            target_minutes=float(ep_u["target_minutes"]),
                            narrate_lang=lang,
                            tts_engine_name=eng,
                            voice_preset_or_id=v_id,
                            speech_speed=sp_val,
                            visual_speed_mode=vs_mode,
                            ai_mode=ai_m,
                            offline_model_key=off_k,
                            burn_subs=want_burn,
                            ep_index=int(ep_u["ep_index"]),
                            ep_total=len(url_plans),
                            src_start=float(ep_u["src_start"]),
                            src_end=float(ep_u["src_end"]),
                            series_dir=s_dir,
                            gen_seo_post=want_seo,
                            **extra_opts,
                            log=log,
                            progress=(lambda f, _b=p_base, _s=p_span: progress(_b + _s * f)) if progress else None,
                            cancelled=cancelled,
                        )
                        all_chs.extend(chs_u)
                    return last_out, all_chs

            return content_tools.create_movie_recap_episode(
                local_v,
                target_minutes=mins,
                narrate_lang=lang,
                tts_engine_name=eng,
                voice_preset_or_id=v_id,
                speech_speed=sp_val,
                visual_speed_mode=vs_mode,
                ai_mode=ai_m,
                offline_model_key=off_k,
                burn_subs=want_burn,
                ep_index=1,
                ep_total=1,
                gen_seo_post=want_seo,
                **extra_opts,
                log=log,
                progress=progress,
                cancelled=cancelled,
            )

        def _done(res):
            out_p, chs = res
            story = "\n\n".join(
                f"[{c['scene_start']:.1f}s → {c['scene_end']:.1f}s · Đọc {c.get('spoken_duration', 0):.1f}s · Hình {c.get('visual_speed', 1.0):.2f}x]  {c['narration']}"
                for c in chs
            )
            self.txt_rc_story.setPlainText(story)
            _open_file_or_folder(out_p)

        src_nm = Path(src).name if os.path.exists(src) else src[:46]
        self._run_bg(
            _single_or_url_runner,
            _done,
            title=f"Tóm tắt phim {mins:.1f}p: {src_nm}",
            category="🎬 Tóm Tắt Phim AI",
            source=src,
            preset=f"{lang.upper()} · Đọc {sp_val:.2f}x · {sh_badge}",
        )

    # ---- 3C: Text-Based Video Editor ----
    def _build_text_edit_ui(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        r1 = QHBoxLayout()
        self.ed_te_src = QLineEdit()
        self.ed_te_src.setPlaceholderText("Chọn video bài giảng, podcast, phỏng vấn hoặc dán liên kết...")
        b_pick = QPushButton("📂 Chọn video...")
        b_pick.clicked.connect(lambda: self._pick_file_into(self.ed_te_src))
        b_read = QPushButton("📖 Đọc lời nói trong video")
        self.btn_te_read = b_read
        b_read.setCursor(Qt.PointingHandCursor)
        b_read.clicked.connect(self._te_load)
        r1.addWidget(self.ed_te_src, 1)
        r1.addWidget(b_pick)
        r1.addWidget(b_read)
        v.addLayout(r1)

        self.tbl_te = QTableWidget(0, 4)
        self.tbl_te.setHorizontalHeaderLabels(["Giữ lại", "Bắt đầu (s)", "Độ dài (s)", "Nội dung lời nói (Bỏ tích để cắt bỏ câu đó)"])
        self.tbl_te.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.tbl_te.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.tbl_te.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.tbl_te.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        self.tbl_te.itemChanged.connect(self._te_recalc_summary)
        v.addWidget(self.tbl_te, 1)

        r2 = QHBoxLayout()
        self.chk_te_sil = QCheckBox("Cắt khoảng lặng dài hơn:")
        self.chk_te_sil.setChecked(True)
        self.sp_te_sil = QDoubleSpinBox()
        self.sp_te_sil.setRange(0.5, 5.0)
        self.sp_te_sil.setSingleStep(0.2)
        self.sp_te_sil.setSuffix(" giây")
        self.sp_te_sil.setValue(1.2)
        self.chk_te_filler = QCheckBox("🧹 Tự cắt từ đệm (ờ, ừm, uh, um)")
        self.chk_te_filler.setChecked(True)
        self.cb_te_sub = QComboBox()
        self.cb_te_sub.addItem("Không in phụ đề", "none")
        self.cb_te_sub.addItem("🎤 In phụ đề Karaoke", "karaoke")
        self.cb_te_sub.addItem("📝 In phụ đề dòng chuẩn", "line")
        self.chk_te_srt = QCheckBox("Lưu kèm file .srt")
        self.lbl_te_sum = QLabel("Chưa nạp video.")
        b_render = QPushButton("🎬 Làm Video Mới Đã Cắt Gọn")
        self.btn_te_render = b_render
        b_render.setCursor(Qt.PointingHandCursor)
        b_render.clicked.connect(self._te_render)

        r2.addWidget(self.chk_te_sil)
        r2.addWidget(self.sp_te_sil)
        r2.addWidget(self.chk_te_filler)
        r2.addWidget(self.cb_te_sub)
        r2.addWidget(self.chk_te_srt)
        r2.addWidget(self.lbl_te_sum, 1)
        r2.addWidget(b_render)
        v.addLayout(r2)
        return w

    def _te_load(self):
        src = self.ed_te_src.text().strip()
        if not src:
            return
        src_nm = Path(src).name if os.path.exists(src) else src[:46]
        self._run_bg(
            lambda log, progress, cancelled: content_tools.transcribe_for_text_edit(src, log=log, progress=progress, cancelled=cancelled),
            self._on_te_loaded,
            title=f"Đọc lời nói video: {src_nm}",
            category="📖 Sửa Video Bằng Chữ",
            source=src,
            preset="Tách câu & phát hiện từ đệm",
        )

    def _on_te_loaded(self, res):
        self._edit_video, self._edit_rows = res
        self.tbl_te.blockSignals(True)
        self.tbl_te.setRowCount(len(self._edit_rows))
        for r, row in enumerate(self._edit_rows):
            chk = QTableWidgetItem()
            chk.setCheckState(Qt.Checked if row.get("keep", True) else Qt.Unchecked)
            self.tbl_te.setItem(r, 0, chk)
            self.tbl_te.setItem(r, 1, QTableWidgetItem(f"{row['start']:.2f}"))
            self.tbl_te.setItem(r, 2, QTableWidgetItem(f"{row['end'] - row['start']:.2f}"))
            tag = " [Từ đệm]" if row.get("is_filler") else ""
            self.tbl_te.setItem(r, 3, QTableWidgetItem(row["text"] + tag))
        self.tbl_te.blockSignals(False)
        self._te_recalc_summary()

    def _te_recalc_summary(self):
        if not self._edit_rows:
            return
        kept_n = 0
        kept_sec = 0.0
        for r in range(self.tbl_te.rowCount()):
            keep = self.tbl_te.item(r, 0).checkState() == Qt.Checked
            self._edit_rows[r]["keep"] = keep
            if keep:
                kept_n += 1
                kept_sec += max(0.0, self._edit_rows[r]["end"] - self._edit_rows[r]["start"])
        self.lbl_te_sum.setText(f"Giữ {kept_n}/{len(self._edit_rows)} câu (~{kept_sec:.1f}s)")

    def _te_render(self):
        if not self._edit_video or not self._edit_rows:
            return
        sil = float(self.sp_te_sil.value()) if self.chk_te_sil.isChecked() else 0.0
        fil = self.chk_te_filler.isChecked()
        sub_m = self.cb_te_sub.currentData()
        sv_srt = self.chk_te_srt.isChecked()
        vid_snap = self._edit_video
        rows_snap = copy.deepcopy(self._edit_rows)
        self._run_bg(
            lambda log, progress, cancelled: content_tools.render_text_edited_video(
                vid_snap, rows_snap, cut_silence_over_sec=sil,
                remove_fillers=fil, burn_sub_mode=sub_m, save_srt=sv_srt,
                log=log, progress=progress, cancelled=cancelled
            ),
            lambda out_p: _open_file_or_folder(out_p) if out_p else None,
            title=f"Xuất video cắt gọn: {Path(vid_snap).name}",
            category="✂️ Sửa Video Bằng Chữ",
            source=vid_snap,
            preset=f"Cắt lặng >{sil:.1f}s · Sub: {sub_m}",
        )

    # ---- 3D, 3E, 3F: Spacious Dedicated Pages for 3-Stem, GPU Frames & Subtitles/Hashtags ----
    def _build_3stem_ui(self) -> QWidget:
        w = QFrame()
        w.setObjectName("StudioCard")
        v = QVBoxLayout(w)
        v.setContentsMargins(20, 18, 20, 18)
        v.setSpacing(12)
        lbl = QLabel("Tách riêng âm thanh của video thành 3 tệp sạch: 1. Lời nói (Speech) · 2. Nhạc nền (Music) · 3. Tiếng động hiệu ứng (SFX).")
        self.lbl_st_desc = lbl
        lbl.setWordWrap(True)
        v.addWidget(lbl)

        f1 = QHBoxLayout()
        self.ed_st_src = QLineEdit()
        self.ed_st_src.setMinimumHeight(40)
        self.ed_st_src.setPlaceholderText("Chọn tệp video/nhạc trong máy hoặc dán liên kết trực tuyến...")
        bp1 = QPushButton("📂 Chọn tệp...")
        bp1.setMinimumHeight(40)
        bp1.clicked.connect(lambda: self._pick_file_into(self.ed_st_src))
        self.cb_st_fmt = QComboBox()
        self.cb_st_fmt.setMinimumHeight(40)
        for fmt in ("wav", "mp3", "m4a", "flac"):
            self.cb_st_fmt.addItem(f"Định dạng xuất: {fmt.upper()}", fmt)
        b_run1 = QPushButton("🎵 Bắt đầu Tách thành 3 Tệp")
        self.btn_st_run = b_run1
        b_run1.setMinimumHeight(40)
        b_run1.setCursor(Qt.PointingHandCursor)
        b_run1.clicked.connect(self._run_3stems)
        f1.addWidget(self.ed_st_src, 1)
        f1.addWidget(bp1)
        f1.addWidget(self.cb_st_fmt)
        f1.addWidget(b_run1)
        v.addLayout(f1)
        v.addStretch(1)
        return w

    def _build_frames_ui(self) -> QWidget:
        w = QFrame()
        w.setObjectName("StudioCard")
        v = QVBoxLayout(w)
        v.setContentsMargins(20, 18, 20, 18)
        v.setSpacing(12)
        lbl = QLabel("Xuất ảnh chất lượng cao từ video bằng GPU (mỗi vài giây 1 ảnh, tự động ở khoảnh khắc chuyển cảnh, hoặc tạo 1 ảnh lưới tổng hợp).")
        self.lbl_fr_desc = lbl
        lbl.setWordWrap(True)
        v.addWidget(lbl)

        f2 = QHBoxLayout()
        self.ed_fr_src = QLineEdit()
        self.ed_fr_src.setMinimumHeight(40)
        self.ed_fr_src.setPlaceholderText("Chọn tệp video trong máy hoặc dán liên kết...")
        bp2 = QPushButton("📂 Chọn video...")
        bp2.setMinimumHeight(40)
        bp2.clicked.connect(lambda: self._pick_file_into(self.ed_fr_src))
        f2.addWidget(self.ed_fr_src, 1)
        f2.addWidget(bp2)
        v.addLayout(f2)

        f2b = QHBoxLayout()
        self.cb_fr_mode = QComboBox()
        self.cb_fr_mode.addItem("Lấy ảnh sau mỗi N giây", "every_n_sec")
        self.cb_fr_mode.addItem("Tự động mỗi khi Chuyển cảnh", "scene_change")
        self.cb_fr_mode.addItem("Chia đều đúng N ảnh", "even_count")
        self.sp_fr_val = QSpinBox()
        self.sp_fr_val.setRange(1, 300)
        self.sp_fr_val.setValue(5)
        self.cb_fr_fmt = QComboBox()
        for ext in ("jpg", "png", "webp"):
            self.cb_fr_fmt.addItem(ext.upper(), ext)
        self.chk_fr_grid = QCheckBox("Tạo kèm 1 ảnh lưới tổng hợp (Grid)")
        self.chk_fr_grid.setChecked(True)
        b_run2 = QPushButton("🖼 Xuất Bộ Khung Hình")
        self.btn_fr_run = b_run2
        b_run2.setMinimumHeight(40)
        b_run2.setCursor(Qt.PointingHandCursor)
        b_run2.clicked.connect(self._run_frames)
        f2b.addWidget(QLabel("Cách tách:"))
        f2b.addWidget(self.cb_fr_mode)
        f2b.addWidget(QLabel("Giá trị N:"))
        f2b.addWidget(self.sp_fr_val)
        f2b.addWidget(QLabel("Đuôi ảnh:"))
        f2b.addWidget(self.cb_fr_fmt)
        f2b.addWidget(self.chk_fr_grid)
        f2b.addStretch(1)
        f2b.addWidget(b_run2)
        v.addLayout(f2b)
        v.addStretch(1)
        return w

    def _build_sub_hash_ui(self) -> QWidget:
        w = QFrame()
        w.setObjectName("StudioCard")
        v3 = QVBoxLayout(w)
        v3.setContentsMargins(20, 18, 20, 18)
        v3.setSpacing(10)

        f3 = QHBoxLayout()
        self.ed_sb_src = QLineEdit()
        self.ed_sb_src.setMinimumHeight(38)
        self.ed_sb_src.setPlaceholderText("Chọn tệp video/âm thanh hoặc dán liên kết trực tuyến...")
        bp3 = QPushButton("📂 Chọn tệp...")
        bp3.clicked.connect(lambda: self._pick_file_into(self.ed_sb_src))
        f3.addWidget(self.ed_sb_src, 1)
        f3.addWidget(bp3)
        v3.addLayout(f3)

        f3b = QHBoxLayout()
        self.cb_sb_fmt = QComboBox()
        for lbl, code in [
            ("Phụ đề SRT (.srt)", "srt"),
            ("Phụ đề WebVTT (.vtt)", "vtt"),
            ("Phụ đề ASS (.ass)", "ass"),
            ("Lời nhạc LRC (.lrc)", "lrc"),
            ("🎤 Video Phụ Đề Karaoke (.karaoke.mp4)", "karaoke_mp4"),
        ]:
            self.cb_sb_fmt.addItem(lbl, code)
        self.cb_sb_lang = QComboBox()
        self.cb_sb_lang.addItem("Giữ nguyên ngôn ngữ nói gốc", "")
        for code, lobj in config.LANGUAGES.items():
            self.cb_sb_lang.addItem(f"Dịch sang {lobj.name}", code)
        self.chk_sb_bi = QCheckBox("🌐 Song ngữ 2 dòng")

        b_run_sub = QPushButton("📄 Xuất Phụ Đề")
        self.btn_sb_sub = b_run_sub
        b_run_sub.setCursor(Qt.PointingHandCursor)
        b_run_sub.clicked.connect(self._run_sub_extract)
        b_run_sum = QPushButton("#️⃣ Tạo Tiêu Đề, Mô Tả, Tóm Tắt & Hashtag")
        self.btn_sb_sum = b_run_sum
        b_run_sum.setCursor(Qt.PointingHandCursor)
        b_run_sum.clicked.connect(self._run_summary_hashtag)

        f3b.addWidget(self.cb_sb_fmt)
        f3b.addWidget(self.cb_sb_lang)
        f3b.addWidget(self.chk_sb_bi)
        f3b.addStretch(1)
        f3b.addWidget(b_run_sub)
        f3b.addWidget(b_run_sum)
        v3.addLayout(f3b)

        self.txt_sum_out = QPlainTextEdit()
        self.txt_sum_out.setPlaceholderText("Kết quả Tóm tắt ý chính, Mô tả đăng bài và bộ Hashtag sẽ hiện tại đây để bạn sao chép 1 chạm...")
        v3.addWidget(self.txt_sum_out, 1)
        return w

    def _run_3stems(self):
        src = self.ed_st_src.text().strip()
        if not src:
            return
        fmt = self.cb_st_fmt.currentData()
        src_nm = Path(src).name if os.path.exists(src) else src[:46]

        def _job(log, progress, cancelled):
            local_v, _ = content_tools.resolve_input_media(src, log=log, cancelled=cancelled)
            out_dir = str(Path(local_v).parent / f"{Path(local_v).stem}_3Stems")
            return bandit_sep.export_3stems_files(local_v, out_dir, fmt=fmt, log=log, progress=progress, cancelled=cancelled)

        self._run_bg(
            _job,
            lambda paths: _open_file_or_folder(paths["speech"]) if isinstance(paths, dict) and paths.get("speech") else None,
            title=f"Tách 3 kênh Lời/Nhạc/SFX: {src_nm}",
            category="🎵 Tách 3 Kênh Âm",
            source=src,
            preset=f"BandIt v2 · Định dạng .{fmt}",
        )

    def _run_frames(self):
        src = self.ed_fr_src.text().strip()
        if not src:
            return
        md = self.cb_fr_mode.currentData()
        val = int(self.sp_fr_val.value())
        ext = self.cb_fr_fmt.currentData()
        grd = self.chk_fr_grid.isChecked()
        src_nm = Path(src).name if os.path.exists(src) else src[:46]
        self._run_bg(
            lambda log, progress, cancelled: content_tools.extract_video_frames(
                src, mode=md, interval_sec=float(val), even_count=val,
                img_format=ext, make_contact_grid=grd, log=log, cancelled=cancelled
            ),
            lambda res: _open_file_or_folder(res[0]) if res else None,
            title=f"Tách khung hình .{ext}: {src_nm}",
            category="🖼 Tách Ảnh GPU",
            source=src,
            preset=f"{md} ({val}) · {'Có lưới Grid' if grd else 'Ảnh lẻ'}",
        )

    def _run_sub_extract(self):
        src = self.ed_sb_src.text().strip()
        if not src:
            return
        ai_m, off_k = self.get_ai_prefs()
        fmt = self.cb_sb_fmt.currentData()
        tr = self.cb_sb_lang.currentData() or ""
        bi = self.chk_sb_bi.isChecked()
        src_nm = Path(src).name if os.path.exists(src) else src[:46]
        self._run_bg(
            lambda log, progress, cancelled: content_tools.extract_subtitles_tool(
                src, out_format=fmt, translate_to=tr, bilingual=bi,
                ai_mode=ai_m, offline_model_key=off_k, log=log, progress=progress, cancelled=cancelled
            ),
            lambda out_f: _open_file_or_folder(out_f) if out_f else None,
            title=f"Xuất phụ đề .{fmt}: {src_nm}",
            category="📄 Xuất Phụ Đề",
            source=src,
            preset=f"Định dạng .{fmt}" + (f" · Dịch {tr.upper()}" if tr else ""),
        )

    def _run_summary_hashtag(self):
        src = self.ed_sb_src.text().strip()
        if not src:
            return
        ai_m, off_k = self.get_ai_prefs()
        tgt = self.cb_sb_lang.currentData() or "vi"
        src_nm = Path(src).name if os.path.exists(src) else src[:46]

        def _job(log, progress, cancelled):
            local_v, title = content_tools.resolve_input_media(src, log=log, cancelled=cancelled)
            segs, _ = content_tools._transcribe_cached(local_v, log=log, progress=progress)
            txt = " ".join(s["text"] for s in segs)
            meta = llm_engine.generate_post_metadata(title, txt, target_lang=tgt, ai_mode=ai_m, offline_model_key=off_k, log=log)
            out_txt = Path(local_v).with_suffix(".summary.txt")
            formatted = (
                f"📌 TIÊU ĐỀ ĐỀ XUẤT:\n{meta['title']}\n\n"
                f"#️⃣ HASHTAG:\n{meta['hashtags']}\n\n"
                f"📝 MÔ TẢ BÀI ĐĂNG:\n{meta['description']}\n\n"
                f"📖 TÓM TẮT NỘI DUNG CHÍNH:\n{meta['summary']}\n"
            )
            out_txt.write_text(formatted, encoding="utf-8")
            return formatted, str(out_txt)

        self._run_bg(
            _job,
            lambda res: self.txt_sum_out.setPlainText(res[0] + f"\n(Đã lưu tệp: {res[1]})"),
            title=f"Tóm tắt & Hashtag SEO: {src_nm}",
            category="#️⃣ Tóm Tắt & Hashtag",
            source=src,
            preset=f"Ngôn ngữ {tgt.upper()} · {ai_m}",
        )

    def _pick_file_into(self, line_edit: QLineEdit):
        p, _ = QFileDialog.getOpenFileName(self, "Chọn tệp Media", "", "Media (*.mp4 *.mkv *.mov *.avi *.webm *.mp3 *.wav *.m4a *.flac);;All (*.*)")
        if p:
            line_edit.setText(p)

    def _pick_img_into(self, line_edit: QLineEdit):
        p, _ = QFileDialog.getOpenFileName(self, "Chọn ảnh Logo", "", "Images (*.png *.jpg *.jpeg *.webp)")
        if p:
            line_edit.setText(p)


# =============================================================================
# 4. MULTI-CHANNEL SOCIAL ECOSYSTEM TAB (`🌐 Đa Kênh & Săn Trend` — Stage 4)
# =============================================================================
class SocialEcosystemTab(QWidget):
    """Sleek Pill-Switched Multi-Channel Workspace (Trending, Accounts, Upload, Library & Stats)."""
    enqueue_download_urls = Signal(list, str)  # (urls, auto_action_after)
    send_to_dubber = Signal(str, bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._worker: Optional[GenericTaskWorker] = None
        self._trending_items: List[dict] = []
        self._pill_btns: List[QPushButton] = []

        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(12)

        # Sleek Segmented Pill Bar (Zero ugly nested classic tabs!)
        pill_bar = QFrame()
        pill_bar.setObjectName("PillRail")
        ph = QHBoxLayout(pill_bar)
        ph.setContentsMargins(4, 4, 4, 4)
        ph.setSpacing(4)

        self.stack = QStackedWidget()
        sections = [
            ("🔥 Săn Video Thịnh Hành", self._build_trending_ui()),
            ("📤 Đăng Video Lên Kênh", self._build_upload_ui()),
            ("🔐 Tài Khoản Các Trang", self._build_accounts_ui()),
            ("📚 Thư Viện && Thống Kê", self._build_library_stats_ui()),
        ]
        for idx, (lbl, page_w) in enumerate(sections):
            b = QPushButton(lbl)
            b.setCursor(Qt.PointingHandCursor)
            b.setMinimumHeight(36)
            b.clicked.connect(lambda _=False, i=idx: self._switch_pill(i))
            ph.addWidget(b, 1)
            self._pill_btns.append(b)
            self.stack.addWidget(page_w)

        lay.addWidget(pill_bar)
        lay.addWidget(self.stack, 1)

        self.lbl_info = QLabel("✨ Sẵn sàng.")
        lay.addWidget(self.lbl_info)
        self._active_pill_idx = 0
        self.apply_theme()

    def apply_theme(self, mode: str | None = None):
        t = ui_theme.get_tokens(mode)
        self.lbl_info.setStyleSheet(f"color:{t['text_secondary']}; font-weight:600; border:none; background:transparent;")
        if hasattr(self, "btn_tr_search"):
            self.btn_tr_search.setStyleSheet(ui_theme.btn_primary_css(mode, font_px=12.5, pad="7px 18px"))
        if hasattr(self, "btn_tr_dl"):
            self.btn_tr_dl.setStyleSheet(ui_theme.btn_primary_css(mode, font_px=12.5, pad="7px 16px"))
        if hasattr(self, "btn_tr_dl_dub"):
            self.btn_tr_dl_dub.setStyleSheet(ui_theme.btn_tonal_css(mode, font_px=12, pad="7px 14px"))
        if hasattr(self, "lbl_acc_tip"):
            self.lbl_acc_tip.setStyleSheet(ui_theme.info_banner_css(mode, font_px=12.0, pad="8px 12px"))
        if hasattr(self, "btn_acc_login"):
            self.btn_acc_login.setStyleSheet(ui_theme.btn_primary_css(mode, font_px=12.5, pad="7px 14px"))
        if hasattr(self, "btn_up_post"):
            self.btn_up_post.setStyleSheet(ui_theme.btn_primary_css(mode, font_px=12.5, pad="8px 16px"))
        if hasattr(self, "btn_lib_del"):
            self.btn_lib_del.setStyleSheet(ui_theme.btn_danger_css(mode, font_px=12, pad="6px 12px"))
        if hasattr(self, "btn_upd_stat"):
            self.btn_upd_stat.setStyleSheet(ui_theme.btn_tonal_css(mode, font_px=12, pad="6px 14px"))
        if hasattr(self, "lbl_stats_cards"):
            self.lbl_stats_cards.setStyleSheet(ui_theme.subtle_card_css(mode, pad="14px") + " font-size:13px; font-weight:600;")
        self._switch_pill(getattr(self, "_active_pill_idx", 0), mode=mode)

    def _switch_pill(self, idx: int, mode: str | None = None):
        self._active_pill_idx = idx
        self.stack.setCurrentIndex(idx)
        t = ui_theme.get_tokens(mode)
        for i, b in enumerate(self._pill_btns):
            if i == idx:
                b.setStyleSheet(
                    f"QPushButton {{ background:{t['bg_surface']}; color:{t['accent_tint_text']}; font-weight:700; "
                    f"border:1px solid {t['border_subtle']}; border-radius:7px; }}"
                )
            else:
                b.setStyleSheet(
                    f"QPushButton {{ background:transparent; color:{t['text_secondary']}; font-weight:600; border:none; border-radius:7px; }}"
                    f"QPushButton:hover {{ color:{t['text_primary']}; }}"
                )

    def _run_bg(self, fn: Callable, on_done: Callable):
        if self._worker and self._worker.isRunning():
            return
        self.lbl_info.setText("⏳ Đang thực hiện...")
        w = GenericTaskWorker(fn)
        w.log_sig.connect(lambda s: self.lbl_info.setText(s))
        w.done_sig.connect(lambda r: (self.lbl_info.setText("✅ Hoàn tất!"), on_done(r)))
        w.err_sig.connect(lambda e: (self.lbl_info.setText(f"⚠ {e}"), QMessageBox.warning(self, "Đa Kênh", e)))
        self._worker = w
        w.start()

    # ---- 4A: Trending Hunter (Spacious 2-Row Filter Card — Zero Squished Inputs!) ----
    def _build_trending_ui(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(10)

        flt_card = QFrame()
        flt_card.setObjectName("StudioCard")
        fv = QVBoxLayout(flt_card)
        fv.setContentsMargins(14, 12, 14, 12)
        fv.setSpacing(8)

        r1 = QHBoxLayout()
        r1.setSpacing(8)
        self.cb_tr_plat = QComboBox()
        self.cb_tr_plat.setMinimumWidth(165)
        for k in ("youtube", "tiktok", "bilibili", "douyin", "facebook", "instagram"):
            self.cb_tr_plat.addItem(social_hub.PLATFORMS[k]["label"], k)
        self.ed_tr_q = QLineEdit()
        self.ed_tr_q.setMinimumWidth(260)
        self.ed_tr_q.setPlaceholderText("Từ khóa / Mã quốc gia (VN, US, JP, KR) / Hashtag / Link Fanpage Facebook...")

        self.btn_tr_search = QPushButton("🔍 Quét Video Thịnh Hành")
        self.btn_tr_search.setCursor(Qt.PointingHandCursor)
        self.btn_tr_search.clicked.connect(lambda: self._scan_trending(False))

        r1.addWidget(self.cb_tr_plat)
        r1.addWidget(self.ed_tr_q, 1)
        r1.addWidget(self.btn_tr_search)
        fv.addLayout(r1)

        r1b = QHBoxLayout()
        r1b.setSpacing(8)
        self.sp_tr_views = QSpinBox()
        self.sp_tr_views.setRange(0, 50_000_000)
        self.sp_tr_views.setSingleStep(10_000)
        self.sp_tr_views.setPrefix("View >= ")
        self.sp_tr_likes = QSpinBox()
        self.sp_tr_likes.setRange(0, 5_000_000)
        self.sp_tr_likes.setSingleStep(1_000)
        self.sp_tr_likes.setPrefix("Like >= ")

        self.cb_tr_sort = QComboBox()
        self.cb_tr_sort.addItem("Xem nhiều nhất", "views")
        self.cb_tr_sort.addItem("Thích nhiều nhất", "likes")
        self.cb_tr_sort.addItem("Mới nhất", "newest")

        b_fb_add = QPushButton("+ Lưu Fanpage FB")
        b_fb_add.clicked.connect(self._add_fb_page)

        r1b.addWidget(self.sp_tr_views)
        r1b.addWidget(self.sp_tr_likes)
        r1b.addWidget(self.cb_tr_sort)
        r1b.addStretch(1)
        r1b.addWidget(b_fb_add)
        fv.addLayout(r1b)
        v.addWidget(flt_card)

        self.tbl_tr = QTableWidget(0, 7)
        self.tbl_tr.setHorizontalHeaderLabels(["Tick", "Nền tảng", "Tiêu đề video / Xu hướng", "Kênh / Nguồn", "👁 Xem / Độ nóng", "❤️ Lượt thích", "⏱ Độ dài"])
        self.tbl_tr.verticalHeader().setVisible(False)
        self.tbl_tr.setAlternatingRowColors(True)
        self.tbl_tr.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.tbl_tr.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.tbl_tr.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.tbl_tr.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeToContents)
        self.tbl_tr.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeToContents)
        self.tbl_tr.horizontalHeader().setSectionResizeMode(5, QHeaderView.ResizeToContents)
        self.tbl_tr.horizontalHeader().setSectionResizeMode(6, QHeaderView.ResizeToContents)
        self.tbl_tr.cellDoubleClicked.connect(lambda r, _c: webbrowser.open(self._trending_items[r]["url"]) if 0 <= r < len(self._trending_items) else None)
        v.addWidget(self.tbl_tr, 1)

        r2 = QHBoxLayout()
        r2.setSpacing(8)
        self.btn_tr_dl = QPushButton("⬇ Tải các video đã tích")
        self.btn_tr_dl.setCursor(Qt.PointingHandCursor)
        self.btn_tr_dl.clicked.connect(lambda: self._queue_trending("none"))
        self.btn_tr_dl_dub = QPushButton("🎙 Tải && Tự động Dịch + Lồng tiếng")
        self.btn_tr_dl_dub.setCursor(Qt.PointingHandCursor)
        self.btn_tr_dl_dub.clicked.connect(lambda: self._queue_trending("dub"))
        b_dl_reup = QPushButton("📱 Tải && Làm Re-up 9:16")
        b_dl_reup.clicked.connect(lambda: self._queue_trending("reup"))
        b_browser_scan = QPushButton("🌐 Quét Video Thật Qua Trình Duyệt (Douyin / TikTok)")
        b_browser_scan.setToolTip(
            "Mở cửa sổ trình duyệt cô lập để lấy trực tiếp các thẻ video thật đang phát trên Douyin / TikTok và làm mới Cookie tải video."
        )
        b_browser_scan.clicked.connect(lambda: self._scan_trending(True))
        r2.addWidget(self.btn_tr_dl)
        r2.addWidget(self.btn_tr_dl_dub)
        r2.addWidget(b_dl_reup)
        r2.addStretch(1)
        r2.addWidget(b_browser_scan)
        v.addLayout(r2)
        return w

    def _add_fb_page(self):
        u = self.ed_tr_q.text().strip()
        if not u:
            return
        pages = social_hub.list_tracked_fb_pages()
        if u not in pages:
            pages.append(u)
            social_hub.save_tracked_fb_pages(pages)
            QMessageBox.information(self, "Đã thêm Fanpage", f"Đã lưu Trang Facebook vào danh sách theo dõi ({len(pages)} trang).")

    def _scan_trending(self, use_browser: bool = False):
        plat = self.cb_tr_plat.currentData()
        q = self.ed_tr_q.text().strip()
        mv = int(self.sp_tr_views.value())
        ml = int(self.sp_tr_likes.value())
        sb = self.cb_tr_sort.currentData()
        self._run_bg(
            lambda log, progress, cancelled: social_hub.discover_trending_videos(
                platform=plat, query_or_category=q, min_views=mv, min_likes=ml,
                sort_by=sb, use_browser_scan=use_browser, log=log, cancelled=cancelled,
            ),
            self._populate_trending,
        )

    def _populate_trending(self, items: List[dict]):
        self._trending_items = items
        self.tbl_tr.setRowCount(len(items))
        for r, it in enumerate(items):
            chk = QTableWidgetItem()
            chk.setCheckState(Qt.Unchecked)
            self.tbl_tr.setItem(r, 0, chk)
            self.tbl_tr.setItem(r, 1, QTableWidgetItem(it["platform"]))
            self.tbl_tr.setItem(r, 2, QTableWidgetItem(it["title"]))
            self.tbl_tr.setItem(r, 3, QTableWidgetItem(it["uploader"]))
            self.tbl_tr.setItem(r, 4, QTableWidgetItem(f"{it['views']:,}"))
            self.tbl_tr.setItem(r, 5, QTableWidgetItem(f"{it['likes']:,}"))
            d = int(it.get("duration") or 0)
            self.tbl_tr.setItem(r, 6, QTableWidgetItem(f"{d//60}:{d%60:02d}" if d > 0 else "Xu hướng"))
        if items:
            self.lbl_info.setText(
                f"✅ Đã quét được {len(items)} mục thịnh hành! Tích chọn để Tải / Dịch lồng tiếng, hoặc bấm đúp chuột vào dòng để mở xem."
            )
        else:
            self.lbl_info.setText(
                "⚠ Không tìm thấy video khớp bộ lọc (Hãy hạ mức lọc View/Like về 0, hoặc thêm phiên đăng nhập trong '🔐 Tài Khoản Các Trang')."
            )

    def _queue_trending(self, action: str):
        picked = [
            {"url": self._trending_items[r]["url"], "title": self._trending_items[r].get("title", "")}
            for r in range(self.tbl_tr.rowCount())
            if self.tbl_tr.item(r, 0) and self.tbl_tr.item(r, 0).checkState() == Qt.Checked
        ]
        if not picked and self.tbl_tr.currentRow() >= 0:
            it = self._trending_items[self.tbl_tr.currentRow()]
            picked = [{"url": it["url"], "title": it.get("title", "")}]
        if not picked:
            QMessageBox.information(self, "Chọn video", "Hãy tích chọn ít nhất 1 video nổi bật trong bảng.")
            return
        self.enqueue_download_urls.emit(picked, action)

    # ---- 4B: Multi-Account Browser Sign-In ----
    def _build_accounts_ui(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        tip = QLabel(
            "🔐 Đăng nhập vào YouTube, TikTok, Facebook, Instagram, Douyin, Bilibili trong cửa sổ trình duyệt cô lập riêng "
            "(KHÔNG đụng chạm tới trình duyệt cá nhân của bạn). Hỗ trợ đăng nhập NHIỀU tài khoản trên cùng 1 trang để tải bài riêng tư, vượt xác minh bot và đăng bài!"
        )
        self.lbl_acc_tip = tip
        tip.setWordWrap(True)
        v.addWidget(tip)

        r1 = QHBoxLayout()
        self.cb_acc_plat = QComboBox()
        for k, pinfo in social_hub.PLATFORMS.items():
            self.cb_acc_plat.addItem(pinfo["label"], k)
        self.ed_acc_name = QLineEdit()
        self.ed_acc_name.setPlaceholderText("Ghi chú tên kênh/tài khoản (VD: Kênh Phim Chính, @tiktok_2)...")
        b_login = QPushButton("🌐 Thêm tài khoản (Mở trình duyệt riêng)...")
        self.btn_acc_login = b_login
        b_login.setCursor(Qt.PointingHandCursor)
        b_login.clicked.connect(self._signin_new_account)

        b_cookie = QPushButton("📄 Nhập từ file cookies.txt...")
        b_cookie.clicked.connect(self._import_cookie_account)

        r1.addWidget(QLabel("Nền tảng:"))
        r1.addWidget(self.cb_acc_plat)
        r1.addWidget(self.ed_acc_name, 1)
        r1.addWidget(b_login)
        r1.addWidget(b_cookie)
        v.addLayout(r1)

        self.tbl_acc = QTableWidget(0, 4)
        self.tbl_acc.setHorizontalHeaderLabels(["Tài khoản đã đăng nhập", "Mặc định", "Trạng thái phiên", "Tệp Cookie"])
        self.tbl_acc.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.tbl_acc.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.tbl_acc.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.tbl_acc.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        v.addWidget(self.tbl_acc, 1)

        r2 = QHBoxLayout()
        b_def = QPushButton("⭐ Đặt làm mặc định cho trang này")
        b_def.clicked.connect(self._set_acc_default)
        b_relogin = QPushButton("🔄 Đăng nhập lại (Làm mới phiên)")
        b_relogin.clicked.connect(self._relogin_acc)
        b_rm = QPushButton("🗑 Xóa tài khoản chọn")
        b_rm.clicked.connect(self._remove_acc)
        r2.addWidget(b_def)
        r2.addWidget(b_relogin)
        r2.addWidget(b_rm)
        r2.addStretch(1)
        v.addLayout(r2)
        self._refresh_accounts_ui()
        return w

    def _signin_new_account(self):
        plat = self.cb_acc_plat.currentData()
        lbl = self.ed_acc_name.text().strip()
        self._run_bg(
            lambda log, progress, cancelled: social_hub.interactive_browser_signin(plat, lbl, log=log),
            lambda _e: (self.ed_acc_name.clear(), self._refresh_accounts_ui()),
        )

    def _import_cookie_account(self):
        p, _ = QFileDialog.getOpenFileName(self, "Chọn tệp Netscape cookies.txt", "", "Cookies (*.txt);;All (*.*)")
        if not p:
            return
        social_hub.import_cookie_txt_account(self.cb_acc_plat.currentData(), self.ed_acc_name.text().strip(), p)
        self._refresh_accounts_ui()

    def _set_acc_default(self):
        r = self.tbl_acc.currentRow()
        accs = social_hub.list_accounts()
        if 0 <= r < len(accs):
            social_hub.set_default_account(accs[r]["id"])
            self._refresh_accounts_ui()

    def _relogin_acc(self):
        r = self.tbl_acc.currentRow()
        accs = social_hub.list_accounts()
        if 0 <= r < len(accs):
            a = accs[r]
            self._run_bg(
                lambda log, progress, cancelled: social_hub.interactive_browser_signin(a["platform"], "", existing_acc_id=a["id"], log=log),
                lambda _e: self._refresh_accounts_ui(),
            )

    def _remove_acc(self):
        r = self.tbl_acc.currentRow()
        accs = social_hub.list_accounts()
        if 0 <= r < len(accs):
            if QMessageBox.question(self, "Xóa tài khoản", f"Xóa phiên đăng nhập '{accs[r]['display_name']}'?") == QMessageBox.Yes:
                social_hub.remove_account(accs[r]["id"])
                self._refresh_accounts_ui()

    def _refresh_accounts_ui(self):
        accs = social_hub.list_accounts()
        self.tbl_acc.setRowCount(len(accs))
        for r, a in enumerate(accs):
            it_n = QTableWidgetItem(a["display_name"])
            if a.get("needs_relogin"):
                it_n.setForeground(QColor("#dc2626"))
            self.tbl_acc.setItem(r, 0, it_n)
            self.tbl_acc.setItem(r, 1, QTableWidgetItem("⭐ Mặc định" if a.get("is_default") else ""))
            self.tbl_acc.setItem(r, 2, QTableWidgetItem("⚠ Cần đăng nhập lại" if a.get("needs_relogin") else "✅ Đang hoạt động"))
            self.tbl_acc.setItem(r, 3, QTableWidgetItem(a.get("cookie_file", "")))
        if hasattr(self, "cb_up_acc"):
            self._refresh_upload_accounts()

    # ---- 4C: Upload & Posted Videos ----
    def _build_upload_ui(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)

        up_box = QGroupBox("📤 Đăng Video Lên YouTube / Facebook Reels / TikTok")
        uf = QFormLayout(up_box)
        r_f = QHBoxLayout()
        self.ed_up_file = QLineEdit()
        self.ed_up_file.setPlaceholderText("Chọn tệp video (.mp4) cần đăng lên kênh...")
        b_pf = QPushButton("📂 Chọn video...")
        b_pf.clicked.connect(self._pick_upload_video)
        r_f.addWidget(self.ed_up_file, 1)
        r_f.addWidget(b_pf)
        uf.addRow("Tệp video:", r_f)

        r_a = QHBoxLayout()
        self.cb_up_acc = QComboBox()
        self._refresh_upload_accounts()
        self.ed_up_title = QLineEdit()
        self.ed_up_title.setPlaceholderText("Tiêu đề bài đăng...")
        r_a.addWidget(QLabel("Tài khoản nhận:"))
        r_a.addWidget(self.cb_up_acc, 1)
        r_a.addWidget(QLabel("Tiêu đề:"))
        r_a.addWidget(self.ed_up_title, 2)
        uf.addRow("Nơi đăng:", r_a)

        r_d = QHBoxLayout()
        self.ed_up_desc = QLineEdit()
        self.ed_up_desc.setPlaceholderText("Mô tả & #hashtag (tự động điền nếu cạnh video có file .post.txt)...")
        b_post = QPushButton("🚀 Mở Trình Đăng & Tự Nạp Tệp Video")
        self.btn_up_post = b_post
        b_post.setCursor(Qt.PointingHandCursor)
        b_post.clicked.connect(self._start_upload_job)
        r_d.addWidget(self.ed_up_desc, 1)
        r_d.addWidget(b_post)
        uf.addRow("Mô tả / Tag:", r_d)
        v.addWidget(up_box)

        hist_box = QGroupBox("📜 Danh sách Video Đã Đăng Từ Ứng Dụng")
        hv = QVBoxLayout(hist_box)
        flt_r = QHBoxLayout()
        self.ed_post_search = QLineEdit()
        self.ed_post_search.setPlaceholderText("🔍 Tìm theo tiêu đề, tài khoản hoặc tên tệp...")
        self.ed_post_search.textChanged.connect(self._refresh_posted_table)
        self.chk_hide_missing = QCheckBox("Ẩn bài có tệp gốc đã xóa khỏi máy")
        self.chk_hide_missing.stateChanged.connect(self._refresh_posted_table)
        flt_r.addWidget(self.ed_post_search, 1)
        flt_r.addWidget(self.chk_hide_missing)
        hv.addLayout(flt_r)

        self.tbl_posted = QTableWidget(0, 4)
        self.tbl_posted.setHorizontalHeaderLabels(["Tài khoản / Trang", "Tiêu đề bài đăng", "Liên kết bài đăng", "Tệp trên máy"])
        self.tbl_posted.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        hv.addWidget(self.tbl_posted, 1)

        pb_r = QHBoxLayout()
        b_open_post = QPushButton("🌐 Mở bài đăng")
        b_open_post.clicked.connect(self._open_posted_url)
        b_copy_post = QPushButton("📋 Sao chép liên kết")
        b_copy_post.clicked.connect(self._copy_posted_url)
        b_cross = QPushButton("🔁 Đăng tiếp lên tài khoản khác...")
        b_cross.clicked.connect(self._crosspost_selected)
        pb_r.addWidget(b_open_post)
        pb_r.addWidget(b_copy_post)
        pb_r.addWidget(b_cross)
        pb_r.addStretch(1)
        hv.addLayout(pb_r)
        v.addWidget(hist_box, 1)
        self._refresh_posted_table()
        return w

    def _refresh_upload_accounts(self):
        if not hasattr(self, "cb_up_acc"):
            return
        self.cb_up_acc.clear()
        for a in social_hub.list_accounts():
            self.cb_up_acc.addItem(a["display_name"], a)

    def _pick_upload_video(self):
        p, _ = QFileDialog.getOpenFileName(self, "Chọn video đăng kênh", "", "Video (*.mp4 *.mov *.mkv)")
        if not p:
            return
        self.ed_up_file.setText(p)
        vp = Path(p)
        if not self.ed_up_title.text().strip():
            self.ed_up_title.setText(vp.stem)
        post_txt = vp.with_suffix(".post.txt")
        if post_txt.is_file():
            self.ed_up_desc.setText(post_txt.read_text(encoding="utf-8", errors="ignore")[:400].replace("\n", " "))

    def _start_upload_job(self):
        fp = self.ed_up_file.text().strip()
        acc = self.cb_up_acc.currentData()
        if not fp or not os.path.isfile(fp):
            QMessageBox.information(self, "Chọn video", "Hãy chọn tệp video hợp lệ trước.")
            return
        if not acc:
            QMessageBox.information(self, "Chưa có tài khoản", "Hãy thêm ít nhất 1 tài khoản trong thẻ '🔐 Đăng Nhập Đa Tài Khoản' trước.")
            return
        job = social_hub.UploadJob(
            job_id=f"up_{int(time.time()*1000)}",
            file_path=fp,
            account_id=acc["id"],
            account_display=acc["display_name"],
            platform=acc["platform"],
            title=self.ed_up_title.text().strip() or Path(fp).stem,
            description=self.ed_up_desc.text().strip(),
        )
        if encoder_queue.get_queue_manager() is not None:
            self.lbl_info.setText(f"🎞 Đã đẩy bài đăng '{job.title}' vào Hàng Chờ Trung Tâm.")
            encoder_queue.enqueue_task(
                category="🚀 Đăng Đa Kênh",
                title=f"{job.title} ➔ {job.account_display}",
                source_label=fp,
                preset_summary=f"Đăng lên {job.platform.upper()} ({job.account_display})",
                runner_fn=lambda log, progress, cancelled, j=job: social_hub.execute_browser_upload(j, log=log),
                output_target=fp,
                is_gpu_heavy=False,
                on_complete_ui=lambda url: (
                    self._refresh_posted_table(),
                    self.lbl_info.setText(f"✅ Đã đăng hoàn tất: {url}"),
                ),
                on_error_ui=lambda e: self.lbl_info.setText(f"⚠ {e}"),
            )
            return
        self._run_bg(
            lambda log, progress, cancelled: social_hub.execute_browser_upload(job, log=log),
            lambda url: (self._refresh_posted_table(), QMessageBox.information(self, "Đã hoàn tất phiên đăng", f"Đã ghi nhận bài đăng vào lịch sử!\nLiên kết: {url}")),
        )

    def _refresh_posted_table(self):
        q = (self.ed_post_search.text() if hasattr(self, "ed_post_search") else "").strip().lower()
        hide_m = self.chk_hide_missing.isChecked() if hasattr(self, "chk_hide_missing") else False
        rows = social_hub.list_posted_videos(hide_missing_files=hide_m)
        if q:
            rows = [x for x in rows if q in x.get("title", "").lower() or q in x.get("account_display", "").lower() or q in x.get("file_path", "").lower()]
        self._posted_cache = rows
        self.tbl_posted.setRowCount(len(rows))
        for r, it in enumerate(rows):
            self.tbl_posted.setItem(r, 0, QTableWidgetItem(it.get("account_display", "")))
            self.tbl_posted.setItem(r, 1, QTableWidgetItem(it.get("title", "")))
            self.tbl_posted.setItem(r, 2, QTableWidgetItem(it.get("post_url", "")))
            fp_it = QTableWidgetItem(it.get("file_path", ""))
            if not it.get("file_exists", True):
                fp_it.setForeground(QColor("#9ca3af"))
            self.tbl_posted.setItem(r, 3, fp_it)

    def _open_posted_url(self):
        r = self.tbl_posted.currentRow()
        if 0 <= r < len(getattr(self, "_posted_cache", [])):
            u = self._posted_cache[r].get("post_url", "")
            if u.startswith("http"):
                webbrowser.open(u)

    def _copy_posted_url(self):
        r = self.tbl_posted.currentRow()
        if 0 <= r < len(getattr(self, "_posted_cache", [])):
            QApplication.clipboard().setText(self._posted_cache[r].get("post_url", ""))

    def _crosspost_selected(self):
        r = self.tbl_posted.currentRow()
        if 0 <= r < len(getattr(self, "_posted_cache", [])):
            it = self._posted_cache[r]
            if os.path.isfile(it.get("file_path", "")):
                self.ed_up_file.setText(it["file_path"])
                self.ed_up_title.setText(it.get("title", ""))
                self.ed_up_desc.setText(it.get("description", ""))

    # ---- 4D: Unified Media Library & 7/28/90-Day Analytics ----
    def _build_library_stats_ui(self) -> QWidget:
        w = QWidget()
        split = QSplitter(Qt.Vertical, w)
        lay = QVBoxLayout(w)
        lay.addWidget(split, 1)

        # Top: Media Library
        lib_box = QGroupBox("📚 Thư Viện Video Trên Máy (Tự động cập nhật tên phụ đề & bản Re-up khi đổi tên)")
        lv = QVBoxLayout(lib_box)
        lr1 = QHBoxLayout()
        self.ed_lib_q = QLineEdit()
        self.ed_lib_q.setPlaceholderText("🔍 Tìm kiếm video trong Thư viện...")
        self.ed_lib_q.textChanged.connect(self._refresh_library)
        self.chk_lib_reup = QCheckBox("Chỉ hiện các video Re-up")
        self.chk_lib_reup.stateChanged.connect(self._refresh_library)
        b_ref_lib = QPushButton("🔄 Làm mới")
        b_ref_lib.clicked.connect(self._refresh_library)
        lr1.addWidget(self.ed_lib_q, 1)
        lr1.addWidget(self.chk_lib_reup)
        lr1.addWidget(b_ref_lib)
        lv.addLayout(lr1)

        self.tbl_lib = QTableWidget(0, 4)
        self.tbl_lib.setHorizontalHeaderLabels(["Tiêu đề", "Phân loại", "Bản Re-up đi kèm", "Đường dẫn tệp"])
        self.tbl_lib.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.tbl_lib.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.tbl_lib.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.tbl_lib.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        self.tbl_lib.cellDoubleClicked.connect(lambda r, _c: _play_media_default(self._lib_cache[r]["file_path"]) if 0 <= r < len(self._lib_cache) else None)
        lv.addWidget(self.tbl_lib, 1)

        lr2 = QHBoxLayout()
        b_play = QPushButton("▶ Phát video")
        b_play.clicked.connect(lambda: _play_media_default(self._lib_cache[self.tbl_lib.currentRow()]["file_path"]) if self.tbl_lib.currentRow() >= 0 else None)
        b_ren = QPushButton("✏️ Đổi tên đồng bộ (F2)")
        b_ren.clicked.connect(self._rename_lib_item)
        b_dub = QPushButton("🎙 Đẩy sang Lồng tiếng")
        b_dub.clicked.connect(lambda: self.send_to_dubber.emit(self._lib_cache[self.tbl_lib.currentRow()]["file_path"], False) if self.tbl_lib.currentRow() >= 0 else None)
        b_loc = QPushButton("📂 Mở thư mục chứa")
        b_loc.clicked.connect(lambda: _open_file_or_folder(self._lib_cache[self.tbl_lib.currentRow()]["file_path"]) if self.tbl_lib.currentRow() >= 0 else None)
        b_del = QPushButton("🗑 Mở khóa & Xóa video (Del)")
        self.btn_lib_del = b_del
        b_del.setCursor(Qt.PointingHandCursor)
        b_del.setToolTip("Tự động gỡ khóa Windows Thumbnail / trình phát và xóa tệp video khỏi máy (hoặc chỉ gỡ khỏi danh sách)")
        b_del.clicked.connect(self._delete_lib_item)
        b_prune = QPushButton("🧹 Dọn mục đã mất tệp")
        b_prune.setToolTip("Dọn sạch các dòng trong Thư viện mà tệp gốc trên ổ đĩa đã bị xóa")
        b_prune.clicked.connect(self._prune_missing_lib_items)
        QShortcut(QKeySequence(Qt.Key_Delete), self.tbl_lib, self._delete_lib_item)
        lr2.addWidget(b_play)
        lr2.addWidget(b_ren)
        lr2.addWidget(b_dub)
        lr2.addWidget(b_loc)
        lr2.addWidget(b_del)
        lr2.addWidget(b_prune)
        lr2.addStretch(1)
        lv.addLayout(lr2)
        split.addWidget(lib_box)

        # Bottom: Channel Statistics (7 / 28 / 90 days)
        st_box = QGroupBox("📊 Thống Kê Đa Kênh (YouTube · Facebook · TikTok)")
        sv = QVBoxLayout(st_box)
        sr1 = QHBoxLayout()
        self.cb_st_days = QComboBox()
        self.cb_st_days.addItem("7 ngày qua", 7)
        self.cb_st_days.addItem("28 ngày qua", 28)
        self.cb_st_days.addItem("90 ngày qua", 90)
        self.cb_st_days.setCurrentIndex(1)
        self.chk_st_app_only = QCheckBox("Chỉ tính các video đăng từ ứng dụng này")
        b_upd_stat = QPushButton("🔄 Cập nhật số liệu mới nhất")
        self.btn_upd_stat = b_upd_stat
        b_upd_stat.setCursor(Qt.PointingHandCursor)
        b_upd_stat.clicked.connect(self._update_analytics)
        sr1.addWidget(QLabel("Khoảng thời gian:"))
        sr1.addWidget(self.cb_st_days)
        sr1.addWidget(self.chk_st_app_only)
        sr1.addWidget(b_upd_stat)
        sr1.addStretch(1)
        sv.addLayout(sr1)

        self.lbl_stats_cards = QLabel()
        sv.addWidget(self.lbl_stats_cards)
        split.addWidget(st_box)

        self._refresh_library()
        self._render_stats_label(social_hub.load_cached_analytics(), cached=True)
        return w

    def _refresh_library(self):
        items = social_hub.list_library_items(only_reup=self.chk_lib_reup.isChecked())
        q = self.ed_lib_q.text().strip().lower()
        if q:
            items = [x for x in items if q in x.get("title", "").lower() or q in x.get("file_path", "").lower()]
        self._lib_cache = items
        self.tbl_lib.setRowCount(len(items))
        for r, it in enumerate(items):
            self.tbl_lib.setItem(r, 0, QTableWidgetItem(it.get("title", "")))
            self.tbl_lib.setItem(r, 1, QTableWidgetItem(it.get("kind", "")))
            self.tbl_lib.setItem(r, 2, QTableWidgetItem("✔ Đã có _reup" if it.get("reup_companion") else "—"))
            fp = QTableWidgetItem(it.get("file_path", ""))
            if not it.get("exists", True):
                fp.setForeground(QColor("#9ca3af"))
            self.tbl_lib.setItem(r, 3, fp)

    def _rename_lib_item(self):
        r = self.tbl_lib.currentRow()
        if not (0 <= r < len(getattr(self, "_lib_cache", []))):
            return
        old_p = self._lib_cache[r]["file_path"]
        new_nm, ok = QInputDialog.getText(self, "Đổi tên đồng bộ", "Nhập tên mới (phụ đề & bản Re-up sẽ tự đổi theo):", text=Path(old_p).stem)
        if ok and new_nm.strip():
            try:
                social_hub.rename_library_item(old_p, new_nm.strip())
                self._refresh_library()
                self._refresh_posted_table()
            except Exception as e:
                QMessageBox.warning(self, "Đổi tên", str(e))

    def _delete_lib_item(self):
        r = self.tbl_lib.currentRow()
        if not (0 <= r < len(getattr(self, "_lib_cache", []))):
            return
        it = self._lib_cache[r]
        fp = str(it.get("file_path", "") or "")
        title = str(it.get("title", "") or Path(fp).name)
        if not os.path.isfile(fp):
            social_hub.delete_library_item(fp, delete_on_disk=False)
            self._refresh_library()
            self._refresh_posted_table()
            return

        box = QMessageBox(self)
        box.setWindowTitle("Mở khóa & Xóa video")
        box.setIcon(QMessageBox.Question)
        box.setText(f"Bạn muốn xóa video '{title}' theo cách nào?")
        box.setInformativeText(f"Đường dẫn: {fp}\n\n• Nếu tệp bị kẹt khóa Thumbnail của Windows Explorer, ứng dụng sẽ tự động gỡ khóa và xóa sạch.")
        btn_disk = box.addButton("🗑 Xóa hẳn tệp trên máy (kèm phụ đề/.post.txt)", QMessageBox.DestructiveRole)
        btn_list = box.addButton("📋 Chỉ gỡ khỏi danh sách Thư viện", QMessageBox.ActionRole)
        btn_cancel = box.addButton("Hủy", QMessageBox.RejectRole)
        box.setDefaultButton(btn_disk)
        box.exec()

        clicked = box.clickedButton()
        if clicked == btn_cancel or clicked is None:
            return
        del_disk = (clicked == btn_disk)
        ok, msg = social_hub.delete_library_item(fp, delete_on_disk=del_disk, delete_companions=del_disk)
        self._refresh_library()
        self._refresh_posted_table()
        if not ok:
            QMessageBox.warning(self, "Không thể xóa tệp", msg)

    def _prune_missing_lib_items(self):
        n = social_hub.prune_missing_library_items()
        self._refresh_library()
        QMessageBox.information(self, "Dọn danh sách Thư viện", f"Đã dọn sạch {n} mục không còn tệp trên ổ đĩa.")

    def _update_analytics(self):
        days = int(self.cb_st_days.currentData() or 28)
        only_app = self.chk_st_app_only.isChecked()
        self._run_bg(
            lambda log, progress, cancelled: social_hub.refresh_channel_analytics(days=days, only_app_posted=only_app, log=log, cancelled=cancelled),
            lambda data: self._render_stats_label(data, cached=False),
        )

    def _render_stats_label(self, d: dict, cached: bool = False):
        if not d:
            self.lbl_stats_cards.setText("Chưa có dữ liệu thống kê. Hãy bấm '🔄 Cập nhật số liệu mới nhất'.")
            return
        note = " (Số liệu lưu lần trước — bấm Cập nhật để làm mới)" if cached else ""
        self.lbl_stats_cards.setText(
            f"🎬 Video đã đăng: {d.get('videos', 0)}    |    "
            f"👁 Tổng lượt xem: {d.get('views', 0):,}    |    "
            f"⏱ Độ dài TB: {d.get('avg_duration_sec', 0):.0f}s    |    "
            f"❤️ Thích: {d.get('likes', 0):,} · 💬 Bình luận: {d.get('comments', 0):,} · 🔁 Chia sẻ: {d.get('shares', 0):,}    |    "
            f"👥 Người theo dõi: {d.get('followers', 0) or '—'}{note}"
        )
