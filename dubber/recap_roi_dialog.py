"""Interactive Visual Frame Picker for Movie Recap De-Subtitle & Corner De-Logo (`dubber/recap_roi_dialog.py`).

Lets the user scrub any frame of the source movie (`0%..100%`), drag:
- Cyan box (`sub_roi`: `[left, top, right, bottom]` in `0..1`) covering hard-coded old subtitles
- Up to 10 Orange boxes (`wm_boxes`: `[[x1, y1, x2, y2], ...]`) covering corner logos / channel watermarks
  (right-click an orange box to remove it, or click '🔍 Tự động dò Logo góc')
And toggle '👁 Xem thử sau khi xóa' right on the live movie frame before queuing the Recap job!
"""
from __future__ import annotations

import os
import subprocess
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PySide6.QtCore import QPoint, QRect, Qt, Signal
from PySide6.QtGui import QColor, QImage, QMouseEvent, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from . import media, ui_theme, watermark


def grab_movie_frame_bgr(video_path: str, time_sec: float, max_w: int = 960) -> Optional[np.ndarray]:
    """Decode a single BGR frame at `time_sec` in <120ms using fast keyframe seek."""
    if not video_path or not os.path.isfile(video_path):
        return None
    try:
        info = media.probe(video_path)
        W, H = int(info["width"]), int(info["height"])
        out_w = min(W, max_w)
        out_w -= (out_w % 2)
        out_h = int(round(H * out_w / float(max(1, W))))
        out_h -= (out_h % 2)
        cmd = [
            "ffmpeg", "-v", "error",
            "-ss", f"{max(0.0, float(time_sec)):.3f}",
            "-i", str(video_path),
            "-frames:v", "1",
            "-vf", f"scale={out_w}:{out_h}",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-",
        ]
        p = subprocess.run(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            timeout=6, creationflags=media._worker_creationflags(),
        )
        need = out_w * out_h * 3
        if len(p.stdout) >= need:
            return np.frombuffer(p.stdout[:need], dtype=np.uint8).reshape(out_h, out_w, 3).copy()
    except Exception:
        pass
    return None


class _DualZoneFrameCanvas(QWidget):
    changed = Signal()

    def __init__(
        self,
        sub_roi: Tuple[float, float, float, float] = (0.04, 0.78, 0.96, 0.96),
        wm_boxes: Optional[List[List[float]]] = None,
        parent=None,
    ):
        super().__init__(parent)
        self.setMinimumSize(680, 382)
        self._frame_bgr: Optional[np.ndarray] = None
        self._preview_clean_bgr: Optional[np.ndarray] = None
        self._show_clean_preview: bool = False
        self.draw_mode: str = "logo"  # "logo" (orange multi-box) | "sub" (cyan single ROI)
        self.enable_sub_roi: bool = True
        self.sub_roi: List[float] = list(sub_roi)
        self.wm_boxes: List[List[float]] = [list(b) for b in (wm_boxes or []) if len(b) == 4]
        self._drag_start: Optional[QPoint] = None
        self._drag_cur: Optional[QPoint] = None
        self.setCursor(Qt.CrossCursor)

    def set_frame(self, bgr: Optional[np.ndarray], clean_bgr: Optional[np.ndarray] = None):
        self._frame_bgr = bgr
        self._preview_clean_bgr = clean_bgr
        self.update()

    def set_clean_preview(self, enabled: bool, clean_bgr: Optional[np.ndarray] = None):
        self._show_clean_preview = enabled
        self._preview_clean_bgr = clean_bgr
        self.update()

    def _image_rect(self) -> QRect:
        if self._frame_bgr is None:
            return QRect(10, 10, max(10, self.width() - 20), max(10, self.height() - 20))
        fh, fw = self._frame_bgr.shape[:2]
        cw, ch = max(1, self.width() - 8), max(1, self.height() - 8)
        scale = min(cw / float(fw), ch / float(fh))
        rw, rh = int(round(fw * scale)), int(round(fh * scale))
        rx = (self.width() - rw) // 2
        ry = (self.height() - rh) // 2
        return QRect(rx, ry, rw, rh)

    def _pt_to_norm(self, pt: QPoint) -> Tuple[float, float]:
        ir = self._image_rect()
        nx = (pt.x() - ir.left()) / float(max(1, ir.width()))
        ny = (pt.y() - ir.top()) / float(max(1, ir.height()))
        return (float(np.clip(nx, 0.0, 1.0)), float(np.clip(ny, 0.0, 1.0)))

    def _norm_to_qrect(self, box: List[float]) -> QRect:
        ir = self._image_rect()
        x1 = ir.left() + int(round(box[0] * ir.width()))
        y1 = ir.top() + int(round(box[1] * ir.height()))
        x2 = ir.left() + int(round(box[2] * ir.width()))
        y2 = ir.top() + int(round(box[3] * ir.height()))
        return QRect(min(x1, x2), min(y1, y2), max(4, abs(x2 - x1)), max(4, abs(y2 - y1)))

    def mousePressEvent(self, ev: QMouseEvent):
        if ev.button() == Qt.RightButton and self.wm_boxes:
            nx, ny = self._pt_to_norm(ev.position().toPoint())
            for i in range(len(self.wm_boxes) - 1, -1, -1):
                b = self.wm_boxes[i]
                if b[0] <= nx <= b[2] and b[1] <= ny <= b[3]:
                    self.wm_boxes.pop(i)
                    self.changed.emit()
                    self.update()
                    return
        if ev.button() == Qt.LeftButton:
            self._drag_start = ev.position().toPoint()
            self._drag_cur = self._drag_start
            self.update()

    def mouseMoveEvent(self, ev: QMouseEvent):
        if self._drag_start is not None:
            self._drag_cur = ev.position().toPoint()
            self.update()

    def mouseReleaseEvent(self, ev: QMouseEvent):
        if ev.button() == Qt.LeftButton and self._drag_start is not None and self._drag_cur is not None:
            x0, y0 = self._pt_to_norm(self._drag_start)
            x1, y1 = self._pt_to_norm(self._drag_cur)
            bx = [round(min(x0, x1), 4), round(min(y0, y1), 4), round(max(x0, x1), 4), round(max(y0, y1), 4)]
            self._drag_start = None
            self._drag_cur = None
            if (bx[2] - bx[0]) >= 0.015 and (bx[3] - bx[1]) >= 0.015:
                if self.draw_mode == "sub":
                    self.sub_roi = bx
                    self.enable_sub_roi = True
                else:
                    self.wm_boxes.append(bx)
                    self.wm_boxes = self.wm_boxes[:10]
                self.changed.emit()
            self.update()

    def paintEvent(self, _ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#09090b"))
        ir = self._image_rect()

        src_bgr = self._preview_clean_bgr if (self._show_clean_preview and self._preview_clean_bgr is not None) else self._frame_bgr
        if src_bgr is not None:
            rgb = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2RGB)
            h, w, _ = rgb.shape
            qimg = QImage(rgb.data, w, h, w * 3, QImage.Format_RGB888)
            p.drawPixmap(ir, QPixmap.fromImage(qimg))
        else:
            p.setPen(QColor("#a1a1aa"))
            p.drawText(ir, Qt.AlignCenter, "Chọn tệp video phim trên máy để xem khung hình & vẽ vùng xóa Phụ đề / Logo góc")
            p.end()
            return

        if self._show_clean_preview:
            p.setPen(QPen(QColor("#22c55e"), 2))
            p.drawRect(ir)
            p.fillRect(QRect(ir.left() + 8, ir.top() + 8, 220, 26), QColor(9, 9, 11, 200))
            p.setPen(QColor("#4ade80"))
            p.drawText(QRect(ir.left() + 14, ir.top() + 8, 210, 26), Qt.AlignVCenter, "👁 ĐANG XEM THỬ SAU KHI XÓA")
            p.end()
            return

        # 1. Draw Cyan Subtitle ROI
        if self.enable_sub_roi and len(self.sub_roi) == 4:
            sr = self._norm_to_qrect(self.sub_roi)
            p.fillRect(sr, QColor(6, 182, 212, 42))
            p.setPen(QPen(QColor("#06b6d4"), 2, Qt.SolidLine))
            p.drawRect(sr)
            p.fillRect(QRect(sr.left(), max(ir.top(), sr.top() - 20), 175, 20), QColor(6, 182, 212, 220))
            p.setPen(QColor("#ffffff"))
            p.drawText(QRect(sr.left() + 5, max(ir.top(), sr.top() - 20), 168, 20), Qt.AlignVCenter, "🟦 Vùng xóa Phụ đề cũ")

        # 2. Draw Orange Logo Boxes
        for idx, b in enumerate(self.wm_boxes, 1):
            lr = self._norm_to_qrect(b)
            p.fillRect(lr, QColor(249, 115, 22, 55))
            p.setPen(QPen(QColor("#f97316"), 2, Qt.SolidLine))
            p.drawRect(lr)
            p.fillRect(QRect(lr.left(), max(ir.top(), lr.top() - 19), 74, 19), QColor(249, 115, 22, 225))
            p.setPen(QColor("#ffffff"))
            p.drawText(QRect(lr.left() + 4, max(ir.top(), lr.top() - 19), 68, 19), Qt.AlignVCenter, f"🟧 Logo #{idx}")

        # 3. Active rubberband drag preview
        if self._drag_start is not None and self._drag_cur is not None:
            dr = QRect(self._drag_start, self._drag_cur).normalized()
            col = QColor("#06b6d4") if self.draw_mode == "sub" else QColor("#f97316")
            p.fillRect(dr, QColor(col.red(), col.green(), col.blue(), 48))
            p.setPen(QPen(col, 2, Qt.DashLine))
            p.drawRect(dr)

        p.end()


class RecapCleanRoiDialog(QDialog):
    """Visual picker modal for configuring Movie Recap Subtitle & Corner Logo removal."""

    def __init__(
        self,
        video_path: str,
        clean_subs: bool = False,
        sub_roi: Tuple[float, float, float, float] = (0.04, 0.78, 0.96, 0.96),
        clean_logos: bool = False,
        wm_boxes: Optional[List[List[float]]] = None,
        wm_auto_moving: bool = False,
        clean_method: str = "telea",
        parent=None,
    ):
        super().__init__(parent)
        self._video_path = str(video_path or "").strip()
        self._duration = 120.0
        if self._video_path and os.path.isfile(self._video_path):
            try:
                self._duration = max(1.0, float(media.probe(self._video_path).get("duration") or 120.0))
            except Exception:
                self._duration = 120.0

        self.setWindowTitle("🎯 Khoanh vùng Xóa Phụ đề cũ & Logo góc cho Review Phim")
        self.resize(940, 650)
        mode = ui_theme.load_theme_mode()
        t = ui_theme.get_tokens(mode)
        self.setStyleSheet(f"QDialog {{ background: {t['bg_canvas']}; color: {t['text_primary']}; }}")

        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(9)

        # Top mode toolbar
        top = QHBoxLayout()
        top.setSpacing(8)
        self.btn_mode_logo = QPushButton("🟧 Công cụ: Vẽ khung xóa Logo góc (Chuột phải để xóa khung)")
        self.btn_mode_logo.setCheckable(True)
        self.btn_mode_logo.setChecked(True)
        self.btn_mode_logo.clicked.connect(lambda: self._set_tool_mode("logo"))

        self.btn_mode_sub = QPushButton("🟦 Công cụ: Kéo khung dải Phụ đề cũ")
        self.btn_mode_sub.setCheckable(True)
        self.btn_mode_sub.clicked.connect(lambda: self._set_tool_mode("sub"))

        btn_auto_logo = QPushButton("🔍 Tự động dò Logo góc")
        btn_auto_logo.setCursor(Qt.PointingHandCursor)
        btn_auto_logo.setStyleSheet(ui_theme.btn_tonal_css(mode, font_px=12, pad="6px 12px"))
        btn_auto_logo.clicked.connect(self._auto_detect_logos)

        btn_clear_logos = QPushButton("🧹 Xóa hết khung Logo")
        btn_clear_logos.setCursor(Qt.PointingHandCursor)
        btn_clear_logos.setStyleSheet(ui_theme.btn_subtle_css(mode, font_px=12, pad="6px 10px"))
        btn_clear_logos.clicked.connect(self._clear_logos)

        top.addWidget(self.btn_mode_logo)
        top.addWidget(self.btn_mode_sub)
        top.addStretch(1)
        top.addWidget(btn_auto_logo)
        top.addWidget(btn_clear_logos)
        lay.addLayout(top)

        # Frame canvas
        self.canvas = _DualZoneFrameCanvas(sub_roi=sub_roi, wm_boxes=wm_boxes, parent=self)
        self.canvas.enable_sub_roi = bool(clean_subs)
        self.canvas.changed.connect(self._on_regions_changed)
        lay.addWidget(self.canvas, 1)

        # Timeline scrub slider
        scrub_r = QHBoxLayout()
        scrub_r.addWidget(QLabel("🎞 Tua kiểm tra cảnh trong phim:"))
        self.slider_t = QSlider(Qt.Horizontal)
        self.slider_t.setRange(0, 1000)
        self.slider_t.setValue(180)
        self.slider_t.sliderReleased.connect(self._reload_frame)
        self.lbl_t = QLabel("00:00")
        self.chk_preview = QCheckBox("👁 Xem thử kết quả sau khi xóa ngay trên khung hình này")
        self.chk_preview.toggled.connect(self._refresh_clean_preview)
        scrub_r.addWidget(self.slider_t, 1)
        scrub_r.addWidget(self.lbl_t)
        scrub_r.addSpacing(10)
        scrub_r.addWidget(self.chk_preview)
        lay.addLayout(scrub_r)

        # Options bar
        opt_f = QFrame()
        opt_f.setStyleSheet(f"QFrame {{ background: {t['bg_surface']}; border: 1px solid {t['border_subtle']}; border-radius: 9px; }}")
        opt_r = QHBoxLayout(opt_f)
        opt_r.setContentsMargins(12, 8, 12, 8)
        opt_r.setSpacing(10)

        self.chk_clean_subs = QCheckBox("🟦 Xóa phụ đề cứng cũ trong vùng Xanh Ngọc")
        self.chk_clean_subs.setChecked(bool(clean_subs))
        self.chk_clean_subs.toggled.connect(self._on_sub_toggle)

        self.chk_clean_logos = QCheckBox("🟧 Xóa Logo góc (vùng Cam / tự dò)")
        self.chk_clean_logos.setChecked(bool(clean_logos or wm_boxes))

        self.chk_moving_wm = QCheckBox("🏃 Quét cả Watermark chữ chạy nhảy")
        self.chk_moving_wm.setChecked(bool(wm_auto_moving))

        self.cb_method = QComboBox()
        for m_code, m_lbl in watermark.WM_METHODS:
            self.cb_method.addItem(m_lbl, m_code)
        idx_m = self.cb_method.findData(clean_method)
        if idx_m >= 0:
            self.cb_method.setCurrentIndex(idx_m)
        self.cb_method.currentIndexChanged.connect(lambda: self._refresh_clean_preview(self.chk_preview.isChecked()))

        opt_r.addWidget(self.chk_clean_subs)
        opt_r.addWidget(self.chk_clean_logos)
        opt_r.addWidget(self.chk_moving_wm)
        opt_r.addStretch(1)
        opt_r.addWidget(QLabel("Thuật toán:"))
        opt_r.addWidget(self.cb_method)
        lay.addWidget(opt_f)

        # Footer buttons
        bot = QHBoxLayout()
        lbl_note = QLabel("⚡ Tối ưu tốc độ: Hệ thống chỉ chạy xóa trên đúng các cảnh đã cắt vào bản Review (nhanh gấp 8–10 lần quét cả phim 2h)!")
        lbl_note.setStyleSheet(f"color: {t['text_muted']}; font-size: 11.5px;")
        btn_cancel = QPushButton("Hủy")
        btn_cancel.setStyleSheet(ui_theme.btn_subtle_css(mode, font_px=12.5, pad="7px 16px"))
        btn_cancel.clicked.connect(self.reject)
        btn_ok = QPushButton("✅ Áp dụng vùng xóa cho Review Phim")
        btn_ok.setStyleSheet(ui_theme.btn_primary_css(mode, font_px=12.5, pad="7px 20px"))
        btn_ok.clicked.connect(self.accept)
        bot.addWidget(lbl_note, 1)
        bot.addWidget(btn_cancel)
        bot.addWidget(btn_ok)
        lay.addLayout(bot)

        self._set_tool_mode("logo")
        self._reload_frame()

    def _set_tool_mode(self, tool: str):
        self.canvas.draw_mode = tool
        is_logo = (tool == "logo")
        self.btn_mode_logo.setChecked(is_logo)
        self.btn_mode_sub.setChecked(not is_logo)
        self.btn_mode_logo.setStyleSheet(
            "QPushButton { background: #ea580c; color: white; font-weight: 700; padding: 6px 12px; border-radius: 7px; border: none; }"
            if is_logo else "QPushButton { padding: 6px 12px; border-radius: 7px; }"
        )
        self.btn_mode_sub.setStyleSheet(
            "QPushButton { background: #0891b2; color: white; font-weight: 700; padding: 6px 12px; border-radius: 7px; border: none; }"
            if not is_logo else "QPushButton { padding: 6px 12px; border-radius: 7px; }"
        )

    def _on_sub_toggle(self, checked: bool):
        self.canvas.enable_sub_roi = checked
        self.canvas.update()
        if self.chk_preview.isChecked():
            self._refresh_clean_preview(True)

    def _on_regions_changed(self):
        if self.canvas.wm_boxes:
            self.chk_clean_logos.setChecked(True)
        if self.canvas.draw_mode == "sub":
            self.chk_clean_subs.setChecked(True)
        if self.chk_preview.isChecked():
            self._refresh_clean_preview(True)

    def _clear_logos(self):
        self.canvas.wm_boxes.clear()
        self.canvas.update()
        if self.chk_preview.isChecked():
            self._refresh_clean_preview(True)

    def _auto_detect_logos(self):
        if not self._video_path or not os.path.isfile(self._video_path):
            return
        found = watermark.detect_static_corner_logos(self._video_path, sub_roi=tuple(self.canvas.sub_roi), log=lambda _m: None)
        if found:
            self.canvas.wm_boxes = [list(b) for b in found[:10]]
            self.chk_clean_logos.setChecked(True)
            self.canvas.update()
            if self.chk_preview.isChecked():
                self._refresh_clean_preview(True)

    def _reload_frame(self):
        t_sec = (self.slider_t.value() / 1000.0) * self._duration
        m, s = int(t_sec // 60), int(t_sec % 60)
        self.lbl_t.setText(f"{m:02d}:{s:02d}")
        frm = grab_movie_frame_bgr(self._video_path, t_sec)
        self.canvas.set_frame(frm, None)
        if self.chk_preview.isChecked():
            self._refresh_clean_preview(True)

    def _refresh_clean_preview(self, enabled: bool):
        if not enabled or self.canvas._frame_bgr is None:
            self.canvas.set_clean_preview(False, None)
            return
        out = self.canvas._frame_bgr.copy()
        method = str(self.cb_method.currentData() or "telea")
        boxes = []
        if self.chk_clean_logos.isChecked() and self.canvas.wm_boxes:
            boxes.extend(self.canvas.wm_boxes)
        if self.chk_clean_subs.isChecked() and len(self.canvas.sub_roi) == 4:
            boxes.append(list(self.canvas.sub_roi))
        if boxes:
            out = watermark.preview_frame_erasure(out, boxes, method=method, use_gpu=True, log=lambda _m: None)
        self.canvas.set_clean_preview(True, out)

    def result_spec(self) -> dict:
        return {
            "clean_old_subs": self.chk_clean_subs.isChecked(),
            "sub_roi": tuple(round(float(x), 4) for x in self.canvas.sub_roi),
            "clean_logos": self.chk_clean_logos.isChecked(),
            "wm_boxes": [list(b) for b in self.canvas.wm_boxes],
            "wm_auto_moving": self.chk_moving_wm.isChecked(),
            "clean_method": str(self.cb_method.currentData() or "telea"),
        }
