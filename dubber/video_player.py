"""Integrated Video Preview Player & System Activity Logs Dialog (Zinc + Studio Teal Dual-Mode)."""
from __future__ import annotations

import os
import subprocess
import sys
import weakref
from pathlib import Path

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSlider,
    QVBoxLayout,
)

from . import media, ui_theme


_ACTIVE_PLAYERS: "weakref.WeakSet[VideoPlayerDialog]" = weakref.WeakSet()


def release_file_locks(target_path: str | None = None) -> int:
    """Force-release Windows Media Foundation `QMediaPlayer` file locks held by open/hidden in-app players."""
    norm_t = os.path.normcase(os.path.abspath(target_path)) if target_path else None
    released = 0
    for dlg in list(_ACTIVE_PLAYERS):
        try:
            vp = getattr(dlg, "_video_path", "") or ""
            if norm_t is None or (vp and os.path.normcase(os.path.abspath(vp)) == norm_t):
                dlg._release_media_handle()
                dlg.close()
                released += 1
        except Exception:
            pass
    try:
        app = QApplication.instance()
        if app is not None:
            app.processEvents()
    except Exception:
        pass
    return released


def _fmt_ms(ms: int) -> str:
    sec = max(0, int(ms // 1000))
    if sec >= 3600:
        return f"{sec // 3600:d}:{(sec % 3600) // 60:02d}:{sec % 60:02d}"
    return f"{sec // 60:02d}:{sec % 60:02d}"


def open_in_folder(path: str):
    """Open Windows Explorer highlighting the exact target file (or folder)."""
    p = str(path or "").strip()
    if not p:
        return
    try:
        if sys.platform == "win32":
            if os.path.isfile(p):
                subprocess.Popen(["explorer", "/select,", os.path.normpath(p)])
            elif os.path.isdir(p):
                os.startfile(p)
            else:
                parent = str(Path(p).parent)
                if os.path.isdir(parent):
                    os.startfile(parent)
        else:
            target = str(Path(p).parent) if os.path.isfile(p) else p
            subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", target])
    except Exception:
        pass


def open_external_player(path: str):
    p = str(path or "").strip()
    if not p or not os.path.exists(p):
        return
    try:
        if sys.platform == "win32":
            os.startfile(p)
        else:
            subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", p])
    except Exception:
        pass


class VideoPlayerDialog(QDialog):
    """Embedded in-app video player with scrub bar, volume/mute, open folder, and external player."""

    def __init__(self, video_path: str, parent=None, theme_mode: str | None = None):
        super().__init__(parent)
        self._video_path = str(video_path or "")
        self._mode = theme_mode or ui_theme.load_theme_mode()
        self._user_seeking = False
        self._duration_ms = 0
        self._player = None
        self._audio_out = None

        fname = Path(self._video_path).name if self._video_path else "Video"
        self.setWindowTitle(f"Xem video: {fname}")
        self.resize(940, 620)
        self.setMinimumSize(680, 440)
        self.setModal(False)
        self.setAttribute(Qt.WA_DeleteOnClose, True)
        _ACTIVE_PLAYERS.add(self)

        t = ui_theme.get_tokens(self._mode)
        self.setStyleSheet(
            f"QDialog {{ background: {t['bg_canvas']}; color: {t['text_primary']}; }}"
        )

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)

        # ── Top File Header Bar ─────────────────────────────────────────
        hdr = QFrame()
        hdr.setObjectName("HeaderBar")
        hdr.setStyleSheet(
            f"QFrame#HeaderBar {{ background: {t['bg_surface']}; border: 1px solid {t['border_subtle']}; border-radius: 10px; }}"
        )
        hl = QHBoxLayout(hdr)
        hl.setContentsMargins(12, 8, 12, 8)
        hl.setSpacing(10)

        lbl_name = QLabel(f"🎬 {fname}")
        lbl_name.setStyleSheet(
            f"font-weight: 700; font-size: 13px; color: {t['text_primary']}; border: none; background: transparent;"
        )
        lbl_name.setToolTip(self._video_path)

        size_str = ""
        try:
            if os.path.isfile(self._video_path):
                mb = os.path.getsize(self._video_path) / (1024 * 1024)
                size_str = f"{mb:.1f} MB"
        except Exception:
            pass
        lbl_size = QLabel(size_str)
        lbl_size.setStyleSheet(
            f"color: {t['text_muted']}; font-family: 'Cascadia Mono', Consolas; font-size: 12px; border: none; background: transparent;"
        )

        btn_close = QPushButton("× Đóng")
        btn_close.setCursor(Qt.PointingHandCursor)
        btn_close.setStyleSheet(ui_theme.btn_subtle_css(self._mode, font_px=12, pad="5px 12px"))
        btn_close.clicked.connect(self.close)

        hl.addWidget(lbl_name, 1)
        hl.addWidget(lbl_size)
        hl.addWidget(btn_close)
        root.addWidget(hdr)

        # ── Video Canvas (QtMultimedia with graceful fallback) ──────────
        video_frame = QFrame()
        video_frame.setStyleSheet(
            "QFrame { background: #09090b; border: 1px solid #27272a; border-radius: 10px; }"
        )
        vf_lay = QVBoxLayout(video_frame)
        vf_lay.setContentsMargins(2, 2, 2, 2)

        try:
            from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
            from PySide6.QtMultimediaWidgets import QVideoWidget

            self._video_widget = QVideoWidget()
            self._player = QMediaPlayer(self)
            self._audio_out = QAudioOutput(self)
            self._audio_out.setVolume(0.9)
            self._player.setAudioOutput(self._audio_out)
            self._player.setVideoOutput(self._video_widget)
            vf_lay.addWidget(self._video_widget, 1)

            self._player.positionChanged.connect(self._on_pos_changed)
            self._player.durationChanged.connect(self._on_dur_changed)
            self._player.playbackStateChanged.connect(self._on_state_changed)
            self._player.errorOccurred.connect(self._on_media_error)
        except Exception as e:
            self._video_widget = QLabel(
                f"Không thể khởi tạo trình phát tích hợp ({e}).\n"
                "Hãy bấm '↗ Trình phát ngoài' bên dưới để mở ngay bằng trình phát của Windows."
            )
            self._video_widget.setAlignment(Qt.AlignCenter)
            self._video_widget.setStyleSheet("color: #a1a1aa; font-size: 13px; border: none;")
            vf_lay.addWidget(self._video_widget, 1)

        root.addWidget(video_frame, 1)

        # ── Bottom Transport Controls ───────────────────────────────────
        bar = QFrame()
        bar.setStyleSheet(
            f"QFrame {{ background: {t['bg_surface']}; border: 1px solid {t['border_subtle']}; border-radius: 10px; }}"
        )
        bl = QHBoxLayout(bar)
        bl.setContentsMargins(12, 8, 12, 8)
        bl.setSpacing(10)

        self.btn_play = QPushButton("⏸")
        self.btn_play.setFixedSize(36, 34)
        self.btn_play.setCursor(Qt.PointingHandCursor)
        self.btn_play.setStyleSheet(ui_theme.btn_primary_css(self._mode, font_px=13, pad="4px 8px"))
        self.btn_play.clicked.connect(self._toggle_play)

        self.slider_seek = QSlider(Qt.Horizontal)
        self.slider_seek.setRange(0, 1000)
        self.slider_seek.setFixedHeight(22)
        self.slider_seek.sliderPressed.connect(self._on_seek_start)
        self.slider_seek.sliderReleased.connect(self._on_seek_end)
        self.slider_seek.sliderMoved.connect(self._on_seek_move)

        self.lbl_time = QLabel("00:00 / 00:00")
        self.lbl_time.setStyleSheet(
            f"color: {t['text_secondary']}; font-family: 'Cascadia Mono', Consolas; font-size: 12px; font-weight: 600; border: none; background: transparent;"
        )

        self.btn_mute = QPushButton("🔊")
        self.btn_mute.setFixedSize(34, 34)
        self.btn_mute.setCursor(Qt.PointingHandCursor)
        self.btn_mute.setStyleSheet(ui_theme.btn_subtle_css(self._mode, font_px=13, pad="4px 6px"))
        self.btn_mute.clicked.connect(self._toggle_mute)

        self.slider_vol = QSlider(Qt.Horizontal)
        self.slider_vol.setRange(0, 100)
        self.slider_vol.setValue(90)
        self.slider_vol.setFixedWidth(78)
        self.slider_vol.valueChanged.connect(self._on_vol_changed)

        btn_folder = QPushButton("📂 Thư mục")
        btn_folder.setCursor(Qt.PointingHandCursor)
        btn_folder.setStyleSheet(ui_theme.btn_subtle_css(self._mode, font_px=12, pad="6px 12px"))
        btn_folder.clicked.connect(lambda: open_in_folder(self._video_path))

        btn_ext = QPushButton("↗ Trình phát ngoài")
        btn_ext.setCursor(Qt.PointingHandCursor)
        btn_ext.setStyleSheet(ui_theme.btn_tonal_css(self._mode, font_px=12, pad="6px 12px"))
        btn_ext.clicked.connect(self._open_external_and_release)

        btn_del = QPushButton("🗑 Xóa tệp")
        btn_del.setCursor(Qt.PointingHandCursor)
        btn_del.setToolTip("Nhả khóa trình phát và xóa hẳn tệp video này khỏi ổ đĩa")
        btn_del.setStyleSheet(
            "QPushButton { background: #dc2626; color: white; font-weight: 700; font-size: 12px; padding: 6px 12px; border-radius: 7px; border: none; }"
            "QPushButton:hover { background: #b91c1c; }"
        )
        btn_del.clicked.connect(self._delete_current_file)

        bl.addWidget(self.btn_play)
        bl.addWidget(self.slider_seek, 1)
        bl.addWidget(self.lbl_time)
        bl.addWidget(self.btn_mute)
        bl.addWidget(self.slider_vol)
        bl.addWidget(btn_folder)
        bl.addWidget(btn_ext)
        bl.addWidget(btn_del)
        root.addWidget(bar)

        self.lbl_err = QLabel("")
        self.lbl_err.setVisible(False)
        self.lbl_err.setStyleSheet("color: #f59e0b; font-size: 11.5px; border: none; background: transparent;")
        root.addWidget(self.lbl_err)

        if self._player is not None and os.path.isfile(self._video_path):
            self._player.setSource(QUrl.fromLocalFile(os.path.abspath(self._video_path)))
            self._player.play()

    def _toggle_play(self):
        if self._player is None:
            open_external_player(self._video_path)
            return
        from PySide6.QtMultimedia import QMediaPlayer
        if self._player.playbackState() == QMediaPlayer.PlayingState:
            self._player.pause()
        else:
            self._player.play()

    def _on_state_changed(self, state):
        from PySide6.QtMultimedia import QMediaPlayer
        self.btn_play.setText("⏸" if state == QMediaPlayer.PlayingState else "▶")

    def _on_dur_changed(self, dur_ms: int):
        self._duration_ms = max(0, int(dur_ms))
        self.lbl_time.setText(f"{_fmt_ms(self._player.position() if self._player else 0)} / {_fmt_ms(self._duration_ms)}")

    def _on_pos_changed(self, pos_ms: int):
        if self._user_seeking:
            return
        if self._duration_ms > 0:
            self.slider_seek.blockSignals(True)
            self.slider_seek.setValue(int(round(1000 * pos_ms / float(self._duration_ms))))
            self.slider_seek.blockSignals(False)
        self.lbl_time.setText(f"{_fmt_ms(pos_ms)} / {_fmt_ms(self._duration_ms)}")

    def _on_seek_start(self):
        self._user_seeking = True

    def _on_seek_move(self, val: int):
        if self._duration_ms > 0:
            ms = int(round(self._duration_ms * (val / 1000.0)))
            self.lbl_time.setText(f"{_fmt_ms(ms)} / {_fmt_ms(self._duration_ms)}")

    def _on_seek_end(self):
        self._user_seeking = False
        if self._player is not None and self._duration_ms > 0:
            ms = int(round(self._duration_ms * (self.slider_seek.value() / 1000.0)))
            self._player.setPosition(ms)

    def _toggle_mute(self):
        if self._audio_out is None:
            return
        muted = not self._audio_out.isMuted()
        self._audio_out.setMuted(muted)
        self.btn_mute.setText("🔇" if muted else "🔊")

    def _on_vol_changed(self, v: int):
        if self._audio_out is not None:
            self._audio_out.setVolume(max(0.0, min(1.0, v / 100.0)))
            if v > 0 and self._audio_out.isMuted():
                self._audio_out.setMuted(False)
                self.btn_mute.setText("🔊")

    def _on_media_error(self, _err, err_str: str):
        self.lbl_err.setText(f"⚠ Trình phát tích hợp không giải mã được codec ({err_str}). Bấm '↗ Trình phát ngoài' để mở ngay.")
        self.lbl_err.setVisible(True)

    def _open_external_and_release(self):
        vp = self._video_path
        self._release_media_handle()
        open_external_player(vp)

    def _delete_current_file(self):
        vp = self._video_path
        if not vp:
            return
        ans = QMessageBox.question(
            self,
            "Xác nhận xóa tệp video",
            f"Bạn có chắc muốn xóa vĩnh viễn tệp video này khỏi máy không?\n\n{vp}",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if ans != QMessageBox.Yes:
            return
        self._release_media_handle()
        try:
            from . import social_hub
            ok, msg = social_hub.delete_library_item(vp, delete_on_disk=True, delete_companions=True)
        except Exception:
            ok, msg = media.force_unlock_and_delete_file(vp, delete_companions=True)
        if ok:
            self.close()
        else:
            QMessageBox.warning(self, "Không thể xóa tệp", msg)

    def _release_media_handle(self):
        if self._player is not None:
            try:
                self._player.stop()
                self._player.setSource(QUrl())
                self._player.setVideoOutput(None)
                self._player.setAudioOutput(None)
            except Exception:
                pass
            self._player = None
            self._audio_out = None

    def done(self, r: int):
        self._release_media_handle()
        super().done(r)

    def hideEvent(self, event):
        if not self.isMinimized():
            self._release_media_handle()
        super().hideEvent(event)

    def closeEvent(self, event):
        self._release_media_handle()
        super().closeEvent(event)


class SystemLogsDialog(QDialog):
    """Unified System Activity Logs modal with Copy & Clear buttons."""

    def __init__(self, get_logs_fn, clear_logs_fn, parent=None, theme_mode: str | None = None):
        super().__init__(parent)
        self._get_logs = get_logs_fn
        self._clear_logs = clear_logs_fn
        self._mode = theme_mode or ui_theme.load_theme_mode()
        self.setWindowTitle("Nhật ký hoạt động hệ thống (Logs)")
        self.resize(820, 520)

        t = ui_theme.get_tokens(self._mode)
        self.setStyleSheet(
            f"QDialog {{ background: {t['bg_canvas']}; color: {t['text_primary']}; }}"
        )

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        top = QHBoxLayout()
        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        lbl_t = QLabel("📜 Nhật ký hoạt động (Logs)")
        lbl_t.setStyleSheet(f"font-size: 14px; font-weight: 700; color: {t['text_primary']}; border: none; background: transparent;")
        lbl_s = QLabel("Theo dõi chi tiết các bước quét kênh, tải video, bóc tách thoại, dịch thuật, lồng tiếng & xuất MP4.")
        lbl_s.setStyleSheet(f"font-size: 11.5px; color: {t['text_muted']}; border: none; background: transparent;")
        title_col.addWidget(lbl_t)
        title_col.addWidget(lbl_s)

        self.btn_copy = QPushButton("📋 Sao chép log")
        self.btn_copy.setCursor(Qt.PointingHandCursor)
        self.btn_copy.setStyleSheet(ui_theme.btn_tonal_css(self._mode, font_px=12, pad="6px 12px"))
        self.btn_copy.clicked.connect(self._copy_all)

        btn_clear = QPushButton("🗑 Xoá log")
        btn_clear.setCursor(Qt.PointingHandCursor)
        btn_clear.setStyleSheet(ui_theme.btn_subtle_css(self._mode, font_px=12, pad="6px 12px"))
        btn_clear.clicked.connect(self._clear_all)

        btn_close = QPushButton("× Đóng")
        btn_close.setCursor(Qt.PointingHandCursor)
        btn_close.setStyleSheet(ui_theme.btn_subtle_css(self._mode, font_px=12, pad="6px 12px"))
        btn_close.clicked.connect(self.close)

        top.addLayout(title_col, 1)
        top.addWidget(self.btn_copy)
        top.addWidget(btn_clear)
        top.addWidget(btn_close)
        root.addLayout(top)

        self.txt = QPlainTextEdit()
        self.txt.setReadOnly(True)
        self.txt.setFont(QFont("Consolas", 9.5))
        self.txt.setStyleSheet(
            f"QPlainTextEdit {{ background: {t['console_bg']}; color: {t['console_fg']}; "
            f"border: 1px solid {t['console_border']}; border-radius: 10px; padding: 10px; }}"
        )
        self.refresh_text()
        root.addWidget(self.txt, 1)

    def refresh_text(self):
        self.txt.setPlainText(self._get_logs() or "(Chưa có nhật ký hoạt động nào)")
        sb = self.txt.verticalScrollBar()
        sb.setValue(sb.maximum())

    def append_line(self, line: str):
        self.txt.appendPlainText(line)

    def _copy_all(self):
        QApplication.clipboard().setText(self.txt.toPlainText())
        self.btn_copy.setText("✅ Đã sao chép!")

    def _clear_all(self):
        self._clear_logs()
        self.txt.clear()
