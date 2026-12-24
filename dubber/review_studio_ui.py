"""Simplified Single-Screen PySide6 Studio UI for AI Movie Review & Critique (`dubber/review_studio_ui.py`).

v4.5.0 UX Redesign — Effortless 1-Screen Guided Flow + Full Hardware GPU Acceleration:
  • 1-Click Auto-Pilot (`🚀 Làm Tự Động A → Z`): Pick movie ➔ 1 click runs GPU SRT + Plot Dossier + Script + GPU Voice + GPU NVENC/AMF Master Video!
  • 2-Step Creator Flow (on a single screen, zero maze):
      1. `🪄 Bước 1: AI Soạn Kịch Bản` (auto-loads movie, extracts SRT, analyzes characters/plot, writes review cards & thumbnails in 1 click)
      2. Edit narration / emotion inline & click `🎬 Bước 2: Xuất Video Review (GPU)` right at the bottom of the same screen!
  • Optional Secondary Tabs for power users (`🖼 Đổi Cảnh Minh Họa` and `🔍 Xem Phim Gốc, Nhân Vật & Kiểm Định`).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Callable, List, Optional

import cv2
from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QImage, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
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
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSlider,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from . import (
    bgm_studio,
    config,
    copyright_shield,
    emotion_director,
    hook_director,
    hw_profile,
    pipeline,
    recap_roi_dialog,
    review_studio,
    ui_theme,
    video_player,
    voice_recorder,
)


def _cv_bgr_to_pixmap(frame, max_w: int = 560, max_h: int = 315) -> QPixmap:
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888).copy()
    pm = QPixmap.fromImage(qimg)
    return pm.scaled(max_w, max_h, Qt.KeepAspectRatio, Qt.SmoothTransformation)


def _detect_gpu_pill_text() -> str:
    try:
        hw = hw_profile.get_fast_ui_profile()
        enc = pipeline._pick_encoder(use_gpu=True, W=1920, H=1080)
        enc_short = {
            "h264_nvenc": "NVENC GPU",
            "h264_amf": "AMD AMF GPU",
            "h264_qsv": "Intel QSV GPU",
            "h264_mf_hq": "DirectX12 GPU",
        }.get(enc, "CPU")
        if hw.gpu_name and enc != "libx264":
            short_gpu = (
                hw.gpu_name.replace("NVIDIA GeForce ", "")
                .replace("AMD Radeon ", "Radeon ")
                .replace("Intel(R) ", "Intel ")
            )
            return f"⚡ {short_gpu} · {enc_short}"
        if enc != "libx264":
            return f"⚡ Tăng tốc {enc_short}"
    except Exception:
        pass
    return "🖥 Chế độ CPU đa luồng"


class _ReviewVoiceSampleWorker(QThread):
    done_sig = Signal(bool, str)

    def __init__(self, voice_choice: str, target_lang: str, speech_speed: float):
        super().__init__()
        self.voice_choice = voice_choice
        self.target_lang = target_lang
        self.speech_speed = speech_speed

    def run(self):
        try:
            if sys.platform == "win32":
                import winsound
                try:
                    winsound.PlaySound(None, winsound.SND_PURGE)
                except Exception:
                    pass
            wav_p = review_studio.preview_review_voice_sample(
                voice_choice=self.voice_choice,
                target_lang=self.target_lang,
                speech_speed=self.speech_speed,
                use_gpu=True,
            )
            if sys.platform == "win32" and os.path.isfile(wav_p):
                import soundfile as sf
                import winsound
                data_p, sr_p = sf.read(wav_p, dtype="float32")
                sf.write(wav_p, data_p, sr_p, subtype="PCM_16")
                winsound.PlaySound(wav_p, winsound.SND_FILENAME | winsound.SND_ASYNC)
            self.done_sig.emit(True, wav_p)
        except Exception as e:
            self.done_sig.emit(False, str(e))


class ShieldBannerConfigDialog(QDialog):
    """Compact dual-theme Studio dialog for 2-Line Copyright Shield Title Banner customization
    (Hybrid Smart Mode: leave blank = 100% AI Auto per movie; type text = manual override per box)."""

    def __init__(self, banner_style: str, top_text: str, bottom_text: str, mode: str = "light", parent=None):
        super().__init__(parent)
        self.setWindowTitle("🏷️ Cấu Hình Khung Tiêu Đề 2 Dòng — Khiên Chống Bản Quyền")
        self.setMinimumWidth(540)
        self.setStyleSheet(ui_theme.build_app_stylesheet(mode))
        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 16, 18, 16)
        lay.setSpacing(10)

        tip = QLabel(
            "💡 Chế độ Thông minh Lai (Hybrid AI + Thủ công):\n"
            "• Để trống (Khuyên dùng khi chạy hàng loạt nhiều phim): AI tự động lọc sạch tên rác (4K, Full HD, Vietsub...) "
            "và điền Tên phim Quốc tế ở thanh TRÊN + Tên phim theo Ngôn ngữ đích ở thanh DƯỚI (chữ xuôi chiều sắc nét).\n"
            "• Tự gõ chữ vào ô nào: Ứng dụng sẽ khóa cứng chính xác nội dung bạn gõ ở ô đó (VD: ghim tên Kênh ở thanh trên, để trống thanh dưới cho AI tự điền tên từng phim)."
        )
        tip.setWordWrap(True)
        tip.setStyleSheet(ui_theme.info_banner_css(mode, font_px=11.5, pad="8px 12px"))
        lay.addWidget(tip)

        lay.addWidget(QLabel("Kiểu khung điện ảnh Full HD 16:9 trên / dưới (23.0% vùng che tĩnh chống quét Spatial Hash):"))
        self.cb_style = QComboBox()
        self.cb_style.setMinimumHeight(36)
        for st_code, st_lbl in copyright_shield.BANNER_STYLES:
            self.cb_style.addItem(st_lbl, st_code)
        idx_s = self.cb_style.findData(banner_style or "starry_gold")
        if idx_s >= 0:
            self.cb_style.setCurrentIndex(idx_s)
        lay.addWidget(self.cb_style)

        lay.addWidget(QLabel("Tiêu đề thanh TRÊN (căn phải — Để trống = AI tự điền tên phim Quốc tế / Gốc):"))
        self.ed_top = QLineEdit(top_text or "")
        self.ed_top.setMinimumHeight(36)
        self.ed_top.setPlaceholderText("Để trống = AI tự động trích tên phim (VD: Avengers: Doomsday)...")
        lay.addWidget(self.ed_top)

        lay.addWidget(QLabel("Tiêu đề thanh DƯỚI (căn trái — Để trống = AI tự dịch tên phim theo Ngôn ngữ đích):"))
        self.ed_bot = QLineEdit(bottom_text or "")
        self.ed_bot.setMinimumHeight(36)
        self.ed_bot.setPlaceholderText("Để trống = AI tự động dịch tên phim (VD: Avengers: Ngày Tận Thế)...")
        lay.addWidget(self.ed_bot)

        b_row = QHBoxLayout()
        btn_reset = QPushButton("↺ Để trống cho AI tự động 100%")
        btn_reset.setCursor(Qt.PointingHandCursor)
        btn_reset.setStyleSheet(ui_theme.btn_subtle_css(mode, font_px=12, pad="6px 12px"))
        btn_reset.clicked.connect(lambda: (self.ed_top.clear(), self.ed_bot.clear()))
        btn_cancel = QPushButton("Hủy")
        btn_cancel.clicked.connect(self.reject)
        btn_ok = QPushButton("✅ Áp dụng")
        btn_ok.setCursor(Qt.PointingHandCursor)
        btn_ok.setStyleSheet(ui_theme.btn_primary_css(mode, font_px=12.5, pad="7px 18px"))
        btn_ok.clicked.connect(self.accept)
        b_row.addWidget(btn_reset)
        b_row.addStretch(1)
        b_row.addWidget(btn_cancel)
        b_row.addWidget(btn_ok)
        lay.addLayout(b_row)

    def values(self) -> tuple[str, str, str]:
        return (
            str(self.cb_style.currentData() or "starry_gold"),
            self.ed_top.text().strip(),
            self.ed_bot.text().strip(),
        )


class ReviewStudioWidget(QWidget):
    """Simplified Single-Screen AI Movie Review Studio (1-Click A→Z or 2-Step Write ➔ Export)."""

    send_to_uploader = Signal(str)

    def __init__(
        self,
        run_bg_fn: Callable,
        get_ai_prefs_fn: Callable[[], tuple[str, str]],
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self._run_bg = run_bg_fn
        self._get_ai_prefs = get_ai_prefs_fn
        self._theme_mode = ui_theme.load_theme_mode()
        self.proj: Optional[dict] = None
        self._cap: Optional[cv2.VideoCapture] = None
        self._cur_sec: float = 0.0
        self._play_timer = QTimer(self)
        self._play_timer.setInterval(120)
        self._play_timer.timeout.connect(self._tick_fast_screening)
        self._play_speed: float = 1.5
        self._selected_block_idx: int = -1
        self._updating_block_editor: bool = False
        self._sample_worker: Optional[_ReviewVoiceSampleWorker] = None
        self._cand_cards: List[QFrame] = []
        self._cand_thumbs: List[QLabel] = []
        self._cand_radios: List[QPushButton] = []
        self._qc_frame_lbls: List[QLabel] = []
        self._open_players: List[video_player.VideoPlayerDialog] = []
        self._rv_banner_style: str = "starry_gold"
        self._rv_banner_top: str = ""
        self._rv_banner_bot: str = ""
        self._pending_scr_val: int = 0

        self._scr_scrub_timer = QTimer(self)
        self._scr_scrub_timer.setSingleShot(True)
        self._scr_scrub_timer.setInterval(20)
        self._scr_scrub_timer.timeout.connect(self._flush_scr_slider_seek)

        self._autosave_timer = QTimer(self)
        self._autosave_timer.setSingleShot(True)
        self._autosave_timer.setInterval(350)
        self._autosave_timer.timeout.connect(self._flush_autosave_now)

        self._build_ui()
        self._update_vi_meaning_visibility()
        self.apply_theme(self._theme_mode)

        sc_pin = QShortcut(QKeySequence("Ctrl+M"), self)
        sc_pin.activated.connect(self._pin_current_bookmark)

    # =========================================================================
    # UI CONSTRUCTION (CLEAN SINGLE-SCREEN WORKFLOW)
    # =========================================================================
    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(4, 2, 4, 4)
        root.setSpacing(8)

        # ── Top Command Center Card (Everything needed to start in 1 place) ─
        top_card = QFrame()
        top_card.setObjectName("StudioCard")
        tv = QVBoxLayout(top_card)
        tv.setContentsMargins(14, 10, 14, 10)
        tv.setSpacing(8)

        # Row 1: Pick Movie (Auto-Loads!) + GPU Hardware Badge + Project Status
        r_src = QHBoxLayout()
        r_src.setSpacing(8)

        self.btn_pick_movie = QPushButton("📂 Chọn Phim...")
        self.btn_pick_movie.setMinimumHeight(36)
        self.btn_pick_movie.setCursor(Qt.PointingHandCursor)
        self.btn_pick_movie.clicked.connect(self._browse_movie_file)

        self.ed_movie_src = QLineEdit()
        self.ed_movie_src.setMinimumHeight(36)
        self.ed_movie_src.setPlaceholderText(
            "Chọn tệp bộ phim (.mp4, .mkv) trên máy hoặc dán link YouTube / Bilibili / TikTok..."
        )
        self.ed_movie_src.returnPressed.connect(self._load_movie_project)

        self.lbl_gpu_badge = QLabel(_detect_gpu_pill_text())
        self.lbl_gpu_badge.setToolTip("Ứng dụng tự động sử dụng nhân cứng GPU cho Giải mã, Giọng đọc AI & Xuất Video MP4")

        self.lbl_proj_badge = QLabel("Chưa chọn phim")

        r_src.addWidget(self.btn_pick_movie)
        r_src.addWidget(self.ed_movie_src, 1)
        r_src.addWidget(self.lbl_gpu_badge)
        r_src.addWidget(self.lbl_proj_badge)
        tv.addLayout(r_src)

        # Row 2: Style · Market Language · Target Duration · Narrator Voice · Preview
        r_cfg = QHBoxLayout()
        r_cfg.setSpacing(6)

        self.cb_rv_style = QComboBox()
        self.cb_rv_style.setMinimumHeight(35)
        self.cb_rv_style.setToolTip("Chọn phong cách bình luận & cảm xúc chủ đạo cho bài Review")
        short_styles = {
            "critique_deep": "🎙 Phê bình Điện ảnh Chuyên sâu",
            "ending_explained": "🔍 Giải mã Cái kết & Ý nghĩa Ẩn",
            "humorous_roast": "😂 Review Hài hước & Bắt sạn",
            "emotional_healing": "💔 Góc nhìn Tâm lý & Chữa lành",
        }
        for s_code, s_lbl, _s_d in review_studio.REVIEW_STYLES:
            self.cb_rv_style.addItem(short_styles.get(s_code, s_lbl), s_code)

        self.cb_rv_hook = QComboBox()
        self.cb_rv_hook.setMinimumHeight(35)
        self.cb_rv_hook.setToolTip(
            "Đạo diễn Hook Mở Màn: Tự trích cảnh cao trào đắt giá nhất (30%–82% phim, chống lộ kết) + lời dẫn gài nút thắt đưa lên đầu video để giữ chân người xem"
        )
        short_hooks = {
            "climax_combo": "🔥 Hook Kép (Cảnh gốc + Lời dẫn)",
            "flash_narrator": "⚡ Hook Thuyết minh nhanh",
            "paradox_question": "🎙 Hook Câu hỏi nghịch lý",
            "off": "⏭ Tắt Hook mở đầu",
        }
        for hk_code, hk_lbl in hook_director.HOOK_MODES:
            self.cb_rv_hook.addItem(short_hooks.get(hk_code, hk_lbl), hk_code)

        self.cb_rv_lang = QComboBox()
        self.cb_rv_lang.setMinimumHeight(35)
        for l_code, l_obj in config.LANGUAGES.items():
            self.cb_rv_lang.addItem(f"🌐 {l_obj.name}", l_code)

        self.sp_rv_mins = QDoubleSpinBox()
        self.sp_rv_mins.setMinimumHeight(35)
        self.sp_rv_mins.setRange(2.0, 30.0)
        self.sp_rv_mins.setSingleStep(1.0)
        self.sp_rv_mins.setValue(6.0)
        self.sp_rv_mins.setPrefix("⏱ ")
        self.sp_rv_mins.setSuffix(" phút")
        self.sp_rv_mins.setToolTip("Thời lượng video Review mục tiêu")

        self.cb_rv_voice = QComboBox()
        self.cb_rv_voice.setMinimumHeight(35)
        self._populate_review_voices()

        self.cb_rv_lang.currentIndexChanged.connect(self._on_review_market_lang_changed)

        self.sp_rv_speed = QDoubleSpinBox()
        self.sp_rv_speed.setMinimumHeight(35)
        self.sp_rv_speed.setRange(0.75, 1.45)
        self.sp_rv_speed.setSingleStep(0.05)
        self.sp_rv_speed.setValue(1.00)
        self.sp_rv_speed.setPrefix("⏩ ")
        self.sp_rv_speed.setSuffix("x")

        self.btn_preview_voice = QPushButton("🔊 Nghe mẫu")
        self.btn_preview_voice.setMinimumHeight(35)
        self.btn_preview_voice.setCursor(Qt.PointingHandCursor)
        self.btn_preview_voice.setToolTip("Nghe thử câu mẫu bằng giọng đọc Review đang chọn")
        self.btn_preview_voice.clicked.connect(self._preview_narrator_voice_clicked)

        self.btn_rec_personal = QPushButton("🎙 Thu giọng")
        self.btn_rec_personal.setMinimumHeight(35)
        self.btn_rec_personal.setCursor(Qt.PointingHandCursor)
        self.btn_rec_personal.setToolTip("Thu giọng thật của bạn qua Micro để nhân bản thành giọng chủ kênh")
        self.btn_rec_personal.clicked.connect(self._open_personal_voice_recorder)

        r_cfg.addWidget(self.cb_rv_style, 2)
        r_cfg.addWidget(self.cb_rv_hook, 2)
        r_cfg.addWidget(self.cb_rv_lang, 1)
        r_cfg.addWidget(self.sp_rv_mins)
        r_cfg.addWidget(self.cb_rv_voice, 3)
        r_cfg.addWidget(self.sp_rv_speed)
        r_cfg.addWidget(self.btn_preview_voice)
        r_cfg.addWidget(self.btn_rec_personal)
        tv.addLayout(r_cfg)

        # Row 3: Prominent Gen-2 Anti-Content-ID Mode + 1-Click Auto-Pilot & 2-Step Guided Action Bar
        r_act = QHBoxLayout()
        r_act.setSpacing(8)

        self.cb_rv_shield = QComboBox()
        self.cb_rv_shield.setMinimumHeight(38)
        for sh_c, sh_l in copyright_shield.SHIELD_MODES_COMPACT:
            self.cb_rv_shield.addItem(sh_l, sh_c)
        idx_sh_def = self.cb_rv_shield.findData("hollywood_max")
        if idx_sh_def >= 0:
            self.cb_rv_shield.setCurrentIndex(idx_sh_def)
        self.cb_rv_shield.setToolTip(
            "Khiên Chống Bản Quyền Bom Tấn Gen-2 (công thức thực chứng từ kênh Review Marvel triệu view):\n"
            "• 🛡 Khiên Gen-2 (Marvel/Bom tấn): Nhặt lát mỏng 0.8–1.5s @ 0.60x–1.00x êm mắt (0% tua nhanh) + Nhảy cóc & Đảo lùi vào khoảng trống chưa phát ngay trong cùng phân cảnh + Hòa tan quang học xfade 0.18s & tmix 180° + Lật gương + Chuẩn hóa 16:9 (1920×1080) 2 tiêu đề AI + Khóa 0% âm gốc.\n"
            "• ⚡ Khiên Lát Mỏng + Quang Học: Giữ nhịp cắt lát mỏng 0.6x–1.0x, đảo lùi nội cảnh & hòa quang học nhưng KHÔNG lật gương & KHÔNG đóng khung chữ.\n"
            "• 🪞 Khiên Lật Gương + Khung 16:9: Lật gương + khung 16:9 2 tiêu đề + nhảy cóc nội cảnh ở tốc độ thực ~1.0x."
        )
        self.cb_rv_shield.currentIndexChanged.connect(self._on_rv_shield_mode_changed)

        self.btn_rv_shield_titles = QPushButton("🏷️ Khung chữ (AI)")
        self.btn_rv_shield_titles.setMinimumHeight(38)
        self.btn_rv_shield_titles.setCursor(Qt.PointingHandCursor)
        self.btn_rv_shield_titles.setToolTip(
            "Cấu hình Khung Tiêu Đề Phim 16:9 Trên/Dưới (Để trống = AI tự động trích & dịch tên phim sắc nét; hoặc tự gõ tiêu đề riêng)"
        )
        self.btn_rv_shield_titles.clicked.connect(self._open_shield_banner_dialog)

        self.lbl_flow_hint = QLabel(
            "💡 [🛡 Lát mỏng 0.6x–1.0x & Đảo lùi nội cảnh] đang bật  ·  Bấm [🚀 Làm Tự Động A → Z] hoặc [🪄 Bước 1: Soạn Kịch Bản]."
        )
        self.lbl_flow_hint.setWordWrap(True)

        self.btn_one_click_script = QPushButton("🪄 Bước 1: AI Soạn Kịch Bản")
        self.btn_one_click_script.setMinimumHeight(38)
        self.btn_one_click_script.setCursor(Qt.PointingHandCursor)
        self.btn_one_click_script.setToolTip(
            "Tự động trích phụ đề, phân tích nhân vật/cốt truyện, viết kịch bản Review & trích ảnh cảnh phim chỉ trong 1 cú nhấp"
        )
        self.btn_one_click_script.clicked.connect(self._one_click_prepare_script_clicked)

        self.btn_auto_all = QPushButton("🚀 Làm Tự Động A → Z")
        self.btn_auto_all.setMinimumHeight(38)
        self.btn_auto_all.setCursor(Qt.PointingHandCursor)
        self.btn_auto_all.setToolTip(
            "Chạy trọn gói tự động từ phim gốc ➔ Kịch bản Review ➔ Giọng đọc AI ➔ Khiên Gen-2 Lát Mỏng Nội Cảnh & Dựng GPU ra thẳng MP4"
        )
        self.btn_auto_all.clicked.connect(lambda: self._one_click_auto_all_clicked(use_queue=False))

        self.btn_queue_auto_all = QPushButton("🎞 Đẩy Hàng Chờ A→Z")
        self.btn_queue_auto_all.setMinimumHeight(38)
        self.btn_queue_auto_all.setCursor(Qt.PointingHandCursor)
        self.btn_queue_auto_all.setToolTip(
            "Đẩy trọn gói quy trình Review A→Z của phim này vào tab Hàng Chờ để xếp hàng chạy nhiều bộ phim liên tiếp"
        )
        self.btn_queue_auto_all.clicked.connect(lambda: self._one_click_auto_all_clicked(use_queue=True))

        r_act.addWidget(self.cb_rv_shield)
        r_act.addWidget(self.btn_rv_shield_titles)
        r_act.addWidget(self.lbl_flow_hint, 1)
        r_act.addWidget(self.btn_one_click_script)
        r_act.addWidget(self.btn_auto_all)
        r_act.addWidget(self.btn_queue_auto_all)
        tv.addLayout(r_act)

        root.addWidget(top_card)

        # ── Clean 3-Tab Workspace (Tab 0 has 100% of edit + export!) ──────
        self.mode_tabs = QTabWidget()
        self.mode_tabs.addTab(self._build_main_script_and_export_tab(), "✍️ 1. Kịch Bản & Xuất Video (Chính)")
        self.mode_tabs.addTab(self._build_visual_storyboard_tab(), "🖼 2. Đổi Cảnh Minh Họa (Tùy chọn)")
        self.mode_tabs.addTab(self._build_advanced_inspect_tab(), "🔍 3. Xem Phim Gốc, Nhân Vật & Kiểm Định")
        self.mode_tabs.currentChanged.connect(self._on_mode_tab_changed)
        self.mode_tabs.currentChanged.connect(self._on_main_tab_changed)
        root.addWidget(self.mode_tabs, 1)

    # ----------------------------------------------------------------- TAB 0: MAIN SCRIPT & DIRECT EXPORT
    def _build_main_script_and_export_tab(self) -> QWidget:
        page = QFrame()
        page.setObjectName("StudioCard")
        v = QVBoxLayout(page)
        v.setContentsMargins(12, 10, 12, 10)
        v.setSpacing(8)

        sp = QSplitter(Qt.Horizontal)

        # Left: Clean Script Cards Table
        left_w = QWidget()
        lw = QVBoxLayout(left_w)
        lw.setContentsMargins(0, 0, 6, 0)
        lw.setSpacing(6)

        tb_hdr = QHBoxLayout()
        tb_hdr.setSpacing(5)
        self.lbl_script_stats = QLabel("📋 Kịch bản: 0 đoạn (Bấm '🪄 Bước 1: AI Soạn Kịch Bản' ở trên để tạo)")
        btn_add_comm = QPushButton("✍️ + Thêm lời bình")
        btn_add_comm.setCursor(Qt.PointingHandCursor)
        btn_add_comm.clicked.connect(self._insert_commentary_block_clicked)
        btn_add_orig = QPushButton("🎭 + Thoại gốc 1.0x")
        btn_add_orig.setCursor(Qt.PointingHandCursor)
        btn_add_orig.clicked.connect(self._insert_orig_dialogue_block_clicked)
        btn_up = QPushButton("⬆")
        btn_up.setFixedWidth(30)
        btn_up.setToolTip("Đẩy đoạn đang chọn lên trên")
        btn_up.clicked.connect(lambda: self._move_selected_block(-1))
        btn_dn = QPushButton("⬇")
        btn_dn.setFixedWidth(30)
        btn_dn.setToolTip("Đẩy đoạn đang chọn xuống dưới")
        btn_dn.clicked.connect(lambda: self._move_selected_block(1))
        btn_rm = QPushButton("🗑")
        btn_rm.setFixedWidth(30)
        btn_rm.setToolTip("Xóa đoạn đang chọn")
        btn_rm.clicked.connect(self._delete_selected_block)

        tb_hdr.addWidget(self.lbl_script_stats, 1)
        tb_hdr.addWidget(btn_add_comm)
        tb_hdr.addWidget(btn_add_orig)
        tb_hdr.addWidget(btn_up)
        tb_hdr.addWidget(btn_dn)
        tb_hdr.addWidget(btn_rm)
        lw.addLayout(tb_hdr)

        self.tbl_blocks = QTableWidget(0, 4)
        self.tbl_blocks.setHorizontalHeaderLabels(["#", "Phần & Cảm xúc", "Cảnh", "Nội dung lời bình / thoại"])
        self.tbl_blocks.verticalHeader().setVisible(False)
        self.tbl_blocks.setSelectionBehavior(QTableWidget.SelectRows)
        self.tbl_blocks.setSelectionMode(QTableWidget.SingleSelection)
        self.tbl_blocks.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.tbl_blocks.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.tbl_blocks.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.tbl_blocks.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        self.tbl_blocks.currentCellChanged.connect(lambda r, _c, _pr, _pc: self._select_block_for_edit(r))
        lw.addWidget(self.tbl_blocks, 1)

        # Right: Inline Card Editor (Auto-saves as you type!)
        right_w = QWidget()
        rw = QVBoxLayout(right_w)
        rw.setContentsMargins(6, 0, 0, 0)
        rw.setSpacing(6)

        ed_top = QHBoxLayout()
        ed_top.setSpacing(6)
        self.cb_blk_sec = QComboBox()
        for k_s, v_s in review_studio.BLOCK_SECTIONS.items():
            self.cb_blk_sec.addItem(v_s, k_s)
        self.cb_blk_sec.currentIndexChanged.connect(self._commit_active_block_edits)

        self.sp_blk_anchor = QDoubleSpinBox()
        self.sp_blk_anchor.setRange(0.0, 108000.0)
        self.sp_blk_anchor.setDecimals(1)
        self.sp_blk_anchor.setPrefix("Cảnh @ ")
        self.sp_blk_anchor.setSuffix("s")
        self.sp_blk_anchor.valueChanged.connect(self._commit_active_block_edits)

        self.cb_blk_emotion = QComboBox()
        self.cb_blk_emotion.setToolTip("Chọn sắc thái biểu cảm giọng đọc cho đoạn này")
        for emo_k, emo_lbl in emotion_director.EMOTION_MODES:
            self.cb_blk_emotion.addItem(emo_lbl, emo_k)
        self.cb_blk_emotion.currentIndexChanged.connect(self._commit_active_block_edits)

        ed_top.addWidget(self.cb_blk_sec)
        ed_top.addWidget(self.sp_blk_anchor)
        ed_top.addWidget(self.cb_blk_emotion, 1)
        rw.addLayout(ed_top)

        ed_tools = QHBoxLayout()
        ed_tools.setSpacing(5)
        ed_tools.addWidget(QLabel("✍️ Lời đọc đoạn đang chọn (tự lưu):"))
        ed_tools.addStretch(1)

        btn_tag_sigh = QPushButton("+[thở dài]")
        btn_tag_sigh.setCursor(Qt.PointingHandCursor)
        btn_tag_sigh.setToolTip("Chèn hơi thở dài tự nhiên (VieNeu Tiếng Việt)")
        btn_tag_sigh.clicked.connect(lambda: self._insert_emotion_tag("[thở dài]"))

        btn_tag_laugh = QPushButton("+[cười]")
        btn_tag_laugh.setCursor(Qt.PointingHandCursor)
        btn_tag_laugh.setToolTip("Chèn tiếng cười nhẹ tự nhiên (VieNeu Tiếng Việt)")
        btn_tag_laugh.clicked.connect(lambda: self._insert_emotion_tag("[cười]"))

        btn_polish = QPushButton("✨ AI Chuốt Câu")
        btn_polish.setCursor(Qt.PointingHandCursor)
        btn_polish.setToolTip("Chuốt lời bình mượt mà, sắc sảo hơn mà vẫn giữ nguyên ý của bạn")
        btn_polish.clicked.connect(self._polish_active_block_clicked)

        self.btn_play_active_blk = QPushButton("🔊 Đọc thử đoạn này")
        self.btn_play_active_blk.setCursor(Qt.PointingHandCursor)
        self.btn_play_active_blk.setToolTip("Tạo và phát ngay giọng đọc AI của đoạn kịch bản đang chọn")
        self.btn_play_active_blk.clicked.connect(self._synthesize_and_play_active_editor_block)

        ed_tools.addWidget(btn_tag_sigh)
        ed_tools.addWidget(btn_tag_laugh)
        ed_tools.addWidget(btn_polish)
        ed_tools.addWidget(self.btn_play_active_blk)
        rw.addLayout(ed_tools)

        self.txt_blk_nar = QPlainTextEdit()
        self.txt_blk_nar.setPlaceholderText("Nội dung lời bình của đoạn đang chọn sẽ hiện tại đây để bạn chỉnh sửa trực tiếp...")
        self.txt_blk_nar.textChanged.connect(self._commit_active_block_edits)
        rw.addWidget(self.txt_blk_nar, 2)

        # Auto-hidden when target_lang == "vi" so Vietnamese creators have a super clean editor!
        self.w_vi_meaning_box = QWidget()
        vim_lay = QVBoxLayout(self.w_vi_meaning_box)
        vim_lay.setContentsMargins(0, 0, 0, 0)
        vim_lay.setSpacing(4)
        vim_lay.addWidget(QLabel("🇻🇳 Nghĩa Tiếng Việt đối chiếu (chỉ hiện khi làm kênh Nhật / Hàn / Anh...):"))
        self.txt_blk_vi = QPlainTextEdit()
        self.txt_blk_vi.setMaximumHeight(82)
        self.txt_blk_vi.setPlaceholderText("Hiển thị nghĩa Tiếng Việt để kiểm soát chính xác nội dung kịch bản ngoại ngữ...")
        self.txt_blk_vi.textChanged.connect(self._commit_active_block_edits)
        vim_lay.addWidget(self.txt_blk_vi)
        rw.addWidget(self.w_vi_meaning_box, 1)

        sp.addWidget(left_w)
        sp.addWidget(right_w)
        sp.setSizes([560, 460])
        v.addWidget(sp, 1)

        # ── Bottom Quick-Export Bar right on the Main Tab! ────────────────
        exp_frame = QFrame()
        exp_frame.setObjectName("ExportStrip")
        r_exp = QHBoxLayout(exp_frame)
        r_exp.setContentsMargins(10, 8, 10, 8)
        r_exp.setSpacing(6)

        self.cb_rv_bgm = QComboBox()
        self.cb_rv_bgm.setMinimumHeight(36)
        self.cb_rv_bgm.setToolTip("Chọn thể loại nhạc nền tự động né giọng đọc (Auto-Ducking)")
        for b_code, b_lbl in bgm_studio.BGM_PRESETS:
            self.cb_rv_bgm.addItem(b_lbl, b_code)
        self.cb_rv_bgm.setCurrentIndex(1)

        self.sp_rv_bgm_vol = QSpinBox()
        self.sp_rv_bgm_vol.setMinimumHeight(36)
        self.sp_rv_bgm_vol.setRange(0, 50)
        self.sp_rv_bgm_vol.setValue(12)
        self.sp_rv_bgm_vol.setPrefix("Nhạc ")
        self.sp_rv_bgm_vol.setSuffix("%")

        self.sp_rv_orig_vol = QSpinBox()
        self.sp_rv_orig_vol.setMinimumHeight(36)
        self.sp_rv_orig_vol.setRange(0, 45)
        self.sp_rv_orig_vol.setValue(8)
        self.sp_rv_orig_vol.setPrefix("Âm phim ")
        self.sp_rv_orig_vol.setSuffix("%")

        self.chk_rv_subs = QCheckBox("📝 Phụ đề")
        self.chk_rv_subs.setChecked(True)

        self.chk_rv_sfx = QCheckBox("✨ Âm chuyển cảnh")
        self.chk_rv_sfx.setChecked(True)

        self.btn_clean_roi = QPushButton("🟦🟧 Xóa Sub/Logo...")
        self.btn_clean_roi.setMinimumHeight(36)
        self.btn_clean_roi.setCursor(Qt.PointingHandCursor)
        self.btn_clean_roi.setToolTip("Khoanh vùng xóa phụ đề cứng hoặc logo góc của phim gốc")
        self.btn_clean_roi.clicked.connect(self._open_clean_roi_dialog)

        self.btn_render_review = QPushButton("🎬 Bước 2: Xuất Video Review (GPU)")
        self.btn_render_review.setMinimumHeight(38)
        self.btn_render_review.setCursor(Qt.PointingHandCursor)
        self.btn_render_review.setToolTip("Tự động tạo giọng đọc các đoạn kịch bản & dựng video Review hoàn chỉnh bằng GPU")
        self.btn_render_review.clicked.connect(lambda: self._render_master_review_clicked(use_queue=False))

        self.btn_queue_review = QPushButton("🎞 Đẩy Hàng Chờ")
        self.btn_queue_review.setMinimumHeight(38)
        self.btn_queue_review.setCursor(Qt.PointingHandCursor)
        self.btn_queue_review.setToolTip("Đưa tác vụ dựng video Review vào tab Hàng Chờ để chạy nền")
        self.btn_queue_review.clicked.connect(lambda: self._render_master_review_clicked(use_queue=True))

        self.btn_play_final_quick = QPushButton("▶ Mở Video")
        self.btn_play_final_quick.setMinimumHeight(38)
        self.btn_play_final_quick.setCursor(Qt.PointingHandCursor)
        self.btn_play_final_quick.setEnabled(False)
        self.btn_play_final_quick.setToolTip("Xem ngay video Review MP4 vừa xuất")
        self.btn_play_final_quick.clicked.connect(self._play_final_review_mp4)

        self.btn_open_dir_quick = QPushButton("📂")
        self.btn_open_dir_quick.setMinimumHeight(38)
        self.btn_open_dir_quick.setFixedWidth(38)
        self.btn_open_dir_quick.setCursor(Qt.PointingHandCursor)
        self.btn_open_dir_quick.setEnabled(False)
        self.btn_open_dir_quick.setToolTip("Mở thư mục chứa tệp video MP4 đã xuất")
        self.btn_open_dir_quick.clicked.connect(self._open_final_folder)

        r_exp.addWidget(self.cb_rv_bgm, 1)
        r_exp.addWidget(self.sp_rv_bgm_vol)
        r_exp.addWidget(self.sp_rv_orig_vol)
        r_exp.addWidget(self.chk_rv_subs)
        r_exp.addWidget(self.chk_rv_sfx)
        r_exp.addWidget(self.btn_clean_roi)
        r_exp.addWidget(self.btn_render_review)
        r_exp.addWidget(self.btn_queue_review)
        r_exp.addWidget(self.btn_play_final_quick)
        r_exp.addWidget(self.btn_open_dir_quick)
        self._on_rv_shield_mode_changed()
        v.addWidget(exp_frame)
        return page

    # ----------------------------------------------------------------- TAB 1: OPTIONAL VISUAL PICKER
    def _build_visual_storyboard_tab(self) -> QWidget:
        page = QFrame()
        page.setObjectName("StudioCard")
        v = QVBoxLayout(page)
        v.setContentsMargins(14, 10, 14, 10)
        v.setSpacing(8)

        top_bar = QHBoxLayout()
        top_bar.setSpacing(6)
        top_bar.addWidget(
            QLabel("🖼 Tùy chọn nâng cao: Nhấp chọn từng đoạn để đổi góc cảnh phim hoặc chuyển sang Ảnh tĩnh Ken Burns chống bản quyền.")
        )
        top_bar.addStretch(1)

        self.btn_tts_all = QPushButton("🎙 Tạo trước giọng mọi đoạn")
        self.btn_tts_all.setMinimumHeight(34)
        self.btn_tts_all.setCursor(Qt.PointingHandCursor)
        self.btn_tts_all.clicked.connect(self._synthesize_all_voices_clicked)

        btn_tts_one = QPushButton("🔄 Tạo lại giọng đoạn chọn")
        btn_tts_one.setMinimumHeight(34)
        btn_tts_one.clicked.connect(self._synthesize_selected_voice_clicked)

        btn_play_one = QPushButton("🔊 Nghe đoạn chọn")
        btn_play_one.setMinimumHeight(34)
        btn_play_one.clicked.connect(self._play_selected_block_audio)

        btn_prep_vis = QPushButton("🖼 Quét lại 4 ảnh gợi ý")
        btn_prep_vis.setMinimumHeight(34)
        btn_prep_vis.setCursor(Qt.PointingHandCursor)
        btn_prep_vis.clicked.connect(self._prepare_visuals_clicked)

        top_bar.addWidget(self.btn_tts_all)
        top_bar.addWidget(btn_tts_one)
        top_bar.addWidget(btn_play_one)
        top_bar.addWidget(btn_prep_vis)
        v.addLayout(top_bar)

        sp8 = QSplitter(Qt.Horizontal)

        w_b8_left = QWidget()
        l8 = QVBoxLayout(w_b8_left)
        l8.setContentsMargins(0, 0, 4, 0)
        l8.setSpacing(6)

        self.tbl_storyboard = QTableWidget(0, 4)
        self.tbl_storyboard.setHorizontalHeaderLabels(["#", "Giọng đọc", "Chế độ hình", "Lời đọc tóm lược"])
        self.tbl_storyboard.verticalHeader().setVisible(False)
        self.tbl_storyboard.setSelectionBehavior(QTableWidget.SelectRows)
        self.tbl_storyboard.setSelectionMode(QTableWidget.SingleSelection)
        self.tbl_storyboard.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.tbl_storyboard.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.tbl_storyboard.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.tbl_storyboard.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        self.tbl_storyboard.currentCellChanged.connect(lambda r, _c, _pr, _pc: self._on_storyboard_row_selected(r))
        l8.addWidget(self.tbl_storyboard, 1)

        w_b8_right = QWidget()
        r8 = QVBoxLayout(w_b8_right)
        r8.setContentsMargins(6, 0, 0, 0)
        r8.setSpacing(6)

        top_c8 = QHBoxLayout()
        self.lbl_vis_pick_hdr = QLabel("4 Phương án Hình minh họa cho đoạn đang chọn:")
        btn_custom_img = QPushButton("🖼 Chèn ảnh ngoài (.jpg/.png)...")
        btn_custom_img.setCursor(Qt.PointingHandCursor)
        btn_custom_img.clicked.connect(self._pick_custom_image_for_block)
        top_c8.addWidget(self.lbl_vis_pick_hdr, 1)
        top_c8.addWidget(btn_custom_img)
        r8.addLayout(top_c8)

        grid_c = QGridLayout()
        grid_c.setSpacing(8)
        self._cand_cards.clear()
        self._cand_thumbs.clear()
        self._cand_radios.clear()
        default_titles = [
            "🎬 Ứng viên 1: Cảnh khớp chính",
            "🎥 Ứng viên 2: Góc cảnh trước (-8s)",
            "🎥 Ứng viên 3: Góc cảnh sau (+9s)",
            "🖼 Ứng viên 4: Ảnh tĩnh Ken Burns (Fair Use)",
        ]
        cand_modes = ["clip_0", "clip_1", "clip_2", "still_kb"]
        for ci in range(4):
            cf = QFrame()
            cf.setObjectName("CandidateCard")
            cv = QVBoxLayout(cf)
            cv.setContentsMargins(6, 6, 6, 6)
            cv.setSpacing(4)
            th = QLabel("Chưa có ảnh xem trước")
            th.setAlignment(Qt.AlignCenter)
            th.setMinimumSize(180, 108)
            th.setMaximumHeight(130)
            th.setStyleSheet("background:#09090b; color:#71717a; border-radius:6px;")
            rb = QPushButton(default_titles[ci])
            rb.setCursor(Qt.PointingHandCursor)
            m_code = cand_modes[ci]
            rb.clicked.connect(lambda _c=False, mk=m_code: self._set_selected_block_visual_mode(mk))
            cv.addWidget(th, 1)
            cv.addWidget(rb)
            self._cand_cards.append(cf)
            self._cand_thumbs.append(th)
            self._cand_radios.append(rb)
            grid_c.addWidget(cf, ci // 2, ci % 2)
        r8.addLayout(grid_c, 1)

        sp8.addWidget(w_b8_left)
        sp8.addWidget(w_b8_right)
        sp8.setSizes([470, 550])
        v.addWidget(sp8, 1)
        return page

    # ----------------------------------------------------------------- TAB 2: ADVANCED SCREENING, DOSSIER & QC
    def _build_advanced_inspect_tab(self) -> QWidget:
        page = QFrame()
        page.setObjectName("StudioCard")
        v = QVBoxLayout(page)
        v.setContentsMargins(10, 8, 10, 8)
        v.setSpacing(6)

        self.adv_tabs = QTabWidget()
        self.adv_tabs.addTab(self._build_screening_subtab(), "🎥 Xem lướt & Ghim tình tiết (Ctrl+M)")
        self.adv_tabs.addTab(self._build_dossier_srt_subtab(), "🧠 Hồ sơ Nhân vật & Phụ đề SRT (0)")
        self.adv_tabs.addTab(self._build_qc_subtab(), "🛡 Kiểm Định Chất Lượng & 4 Ảnh Xuất")
        v.addWidget(self.adv_tabs, 1)
        return page

    def _build_screening_subtab(self) -> QWidget:
        w = QWidget()
        lay = QHBoxLayout(w)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(10)

        lv = QVBoxLayout()
        lv.setSpacing(6)
        hdr_l = QHBoxLayout()
        lbl_s2 = QLabel("🎥 Xem lướt phim gốc & tự ghim mốc tình tiết hay (Phím tắt Ctrl+M)")
        lbl_s2.setStyleSheet("font-weight: 700; font-size: 12.5px; border:none; background:transparent;")
        btn_ext_audio = QPushButton("🔊 Mở trình xem có tiếng")
        btn_ext_audio.setCursor(Qt.PointingHandCursor)
        btn_ext_audio.clicked.connect(self._open_full_audio_player_at_current)
        hdr_l.addWidget(lbl_s2, 1)
        hdr_l.addWidget(btn_ext_audio)
        lv.addLayout(hdr_l)

        self.lbl_screen = QLabel("Chọn bộ phim ở thanh trên để xem lướt & ghim tình tiết")
        self.lbl_screen.setAlignment(Qt.AlignCenter)
        self.lbl_screen.setMinimumSize(400, 220)
        self.lbl_screen.setStyleSheet("background:#09090b; color:#a1a1aa; border-radius:8px; border:1px solid #27272a;")
        lv.addWidget(self.lbl_screen, 1)

        ctrl_r = QHBoxLayout()
        ctrl_r.setSpacing(5)
        self.btn_scr_play = QPushButton("▶ Lướt")
        self.btn_scr_play.setCursor(Qt.PointingHandCursor)
        self.btn_scr_play.clicked.connect(self._toggle_fast_screening)
        btn_back5 = QPushButton("⏪ -5s")
        btn_back5.clicked.connect(lambda: self._seek_to_sec(self._cur_sec - 5.0))
        btn_fwd15 = QPushButton("+15s ⏩")
        btn_fwd15.clicked.connect(lambda: self._seek_to_sec(self._cur_sec + 15.0))
        self.cb_scr_spd = QComboBox()
        for sp_v in (1.0, 1.5, 2.5, 4.0):
            self.cb_scr_spd.addItem(f"{sp_v:.1f}x", sp_v)
        self.cb_scr_spd.setCurrentIndex(1)
        self.cb_scr_spd.currentIndexChanged.connect(
            lambda: setattr(self, "_play_speed", float(self.cb_scr_spd.currentData() or 1.5))
        )
        self.lbl_scr_time = QLabel("00:00 / 00:00")
        self.sl_scr = QSlider(Qt.Horizontal)
        self.sl_scr.setRange(0, 1000)
        self.sl_scr.sliderMoved.connect(self._on_scr_slider_moved)

        ctrl_r.addWidget(self.btn_scr_play)
        ctrl_r.addWidget(btn_back5)
        ctrl_r.addWidget(btn_fwd15)
        ctrl_r.addWidget(self.cb_scr_spd)
        ctrl_r.addWidget(self.sl_scr, 1)
        ctrl_r.addWidget(self.lbl_scr_time)
        lv.addLayout(ctrl_r)

        rv = QVBoxLayout()
        rv.setSpacing(6)
        bm_hdr = QHBoxLayout()
        self.lbl_bm_cnt = QLabel("📌 Tình tiết đã ghim (0)")
        btn_hotspots = QPushButton("⚡ AI Dò 10 Đỉnh Cao Trào")
        btn_hotspots.setCursor(Qt.PointingHandCursor)
        btn_hotspots.clicked.connect(self._auto_scan_hotspots)
        btn_del_bm = QPushButton("✕ Xóa mốc")
        btn_del_bm.clicked.connect(self._delete_selected_bookmark)
        bm_hdr.addWidget(self.lbl_bm_cnt, 1)
        bm_hdr.addWidget(btn_hotspots)
        bm_hdr.addWidget(btn_del_bm)
        rv.addLayout(bm_hdr)

        pin_r = QHBoxLayout()
        pin_r.setSpacing(5)
        self.cb_bm_tag = QComboBox()
        for t_code, t_lbl in review_studio.BOOKMARK_TAGS:
            self.cb_bm_tag.addItem(t_lbl, t_code)
        self.ed_bm_note = QLineEdit()
        self.ed_bm_note.setPlaceholderText("Nhập ghi chú tại cảnh này rồi nhấn Enter...")
        self.ed_bm_note.returnPressed.connect(self._pin_current_bookmark)
        self.btn_pin_bm = QPushButton("📌 Ghim mốc")
        self.btn_pin_bm.setCursor(Qt.PointingHandCursor)
        self.btn_pin_bm.clicked.connect(self._pin_current_bookmark)
        pin_r.addWidget(self.cb_bm_tag)
        pin_r.addWidget(self.ed_bm_note, 1)
        pin_r.addWidget(self.btn_pin_bm)
        rv.addLayout(pin_r)

        self.list_bookmarks = QListWidget()
        self.list_bookmarks.itemClicked.connect(self._on_bookmark_clicked)
        rv.addWidget(self.list_bookmarks, 1)

        lay.addLayout(lv, 56)
        lay.addLayout(rv, 44)
        return w

    def _build_dossier_srt_subtab(self) -> QWidget:
        w = QWidget()
        lay = QHBoxLayout(w)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(10)

        # Left: Character & 3-Act Dossier
        dv = QVBoxLayout()
        dv.setSpacing(6)
        dos_top = QHBoxLayout()
        self.btn_analyze_plot = QPushButton("🧠 AI Phân Tích Nhân Vật & Cốt Truyện")
        self.btn_analyze_plot.setMinimumHeight(33)
        self.btn_analyze_plot.setCursor(Qt.PointingHandCursor)
        self.btn_analyze_plot.clicked.connect(self._analyze_dossier_clicked)
        self.ed_rating = QLineEdit("8.5/10")
        self.ed_rating.setFixedWidth(70)
        btn_add_ch = QPushButton("➕ Nhân vật")
        btn_add_ch.clicked.connect(self._add_char_row)
        btn_save_dos = QPushButton("💾 Lưu")
        btn_save_dos.clicked.connect(self._save_dossier_from_ui)
        dos_top.addWidget(self.btn_analyze_plot, 1)
        dos_top.addWidget(QLabel("Điểm:"))
        dos_top.addWidget(self.ed_rating)
        dos_top.addWidget(btn_add_ch)
        dos_top.addWidget(btn_save_dos)
        dv.addLayout(dos_top)

        self.tbl_chars = QTableWidget(0, 4)
        self.tbl_chars.setHorizontalHeaderLabels(["Tên nhân vật (Khóa cứng)", "Xưng hô", "Vai trò", "Tính cách & Động cơ"])
        self.tbl_chars.verticalHeader().setVisible(False)
        self.tbl_chars.setMaximumHeight(130)
        self.tbl_chars.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.tbl_chars.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.tbl_chars.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.tbl_chars.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        dv.addWidget(self.tbl_chars)

        self.txt_three_acts = QPlainTextEdit()
        self.txt_three_acts.setPlaceholderText("Tóm tắt cốt truyện 3 Hồi (Khởi đầu · Biến cố · Cao trào & Kết)...")
        dv.addWidget(self.txt_three_acts, 1)

        self.txt_themes = QPlainTextEdit()
        self.txt_themes.setPlaceholderText("Thông điệp nghệ thuật, điểm khen & điểm hạn chế...")
        self.txt_themes.setMaximumHeight(78)
        dv.addWidget(self.txt_themes)

        # Right: Extracted SRT Table + Import / Find-Replace
        sv = QVBoxLayout()
        sv.setSpacing(6)
        srt_bar = QHBoxLayout()
        self.btn_extract_srt = QPushButton("⚡ Trích Xuất Phụ Đề SRT (GPU)")
        self.btn_extract_srt.setMinimumHeight(33)
        self.btn_extract_srt.setCursor(Qt.PointingHandCursor)
        self.btn_extract_srt.clicked.connect(self._extract_srt_clicked)
        btn_imp_srt = QPushButton("📂 Nạp .srt rời...")
        btn_imp_srt.setMinimumHeight(33)
        btn_imp_srt.clicked.connect(self._import_external_srt_clicked)
        btn_rep_srt = QPushButton("🔤 Đổi tên trong SRT...")
        btn_rep_srt.setMinimumHeight(33)
        btn_rep_srt.clicked.connect(self._replace_srt_term_clicked)
        srt_bar.addWidget(self.btn_extract_srt, 1)
        srt_bar.addWidget(btn_imp_srt)
        srt_bar.addWidget(btn_rep_srt)
        sv.addLayout(srt_bar)

        self.tbl_srt = QTableWidget(0, 3)
        self.tbl_srt.setHorizontalHeaderLabels(["Bắt đầu", "Kết thúc", "Lời thoại gốc (Nhấp để xem cảnh đó)"])
        self.tbl_srt.verticalHeader().setVisible(False)
        self.tbl_srt.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.tbl_srt.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.tbl_srt.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.tbl_srt.cellClicked.connect(self._on_srt_row_clicked)
        sv.addWidget(self.tbl_srt, 1)

        lay.addLayout(dv, 52)
        lay.addLayout(sv, 48)
        return w

    def _build_qc_subtab(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(6, 6, 6, 6)
        v.setSpacing(8)

        top_r = QHBoxLayout()
        self.lbl_qc_banner = QLabel("🛡 Bảng Kiểm Định Chất Lượng, Âm Lượng & An Toàn Bản Quyền")
        self.lbl_qc_banner.setFont(QFont("Segoe UI", 12, QFont.Bold))

        btn_play_final = QPushButton("▶ Xem Duyệt Video Hoàn Chỉnh")
        btn_play_final.setMinimumHeight(34)
        btn_play_final.setCursor(Qt.PointingHandCursor)
        btn_play_final.clicked.connect(self._play_final_review_mp4)

        btn_open_dir = QPushButton("📂 Mở Thư Mục Tệp Xuất")
        btn_open_dir.setMinimumHeight(34)
        btn_open_dir.setCursor(Qt.PointingHandCursor)
        btn_open_dir.clicked.connect(self._open_final_folder)

        btn_rerun_qc = QPushButton("🔄 Kiểm Định Lại")
        btn_rerun_qc.setMinimumHeight(34)
        btn_rerun_qc.clicked.connect(self._rerun_qc_clicked)

        top_r.addWidget(self.lbl_qc_banner, 1)
        top_r.addWidget(btn_rerun_qc)
        top_r.addWidget(btn_play_final)
        top_r.addWidget(btn_open_dir)
        v.addLayout(top_r)

        self.tbl_qc = QTableWidget(0, 3)
        self.tbl_qc.setHorizontalHeaderLabels(["Trạng thái", "Hạng mục kiểm định", "Kết quả đo lường chi tiết"])
        self.tbl_qc.verticalHeader().setVisible(False)
        self.tbl_qc.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.tbl_qc.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.tbl_qc.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        v.addWidget(self.tbl_qc, 1)

        v.addWidget(QLabel("🖼 4 Khung hình nghiệm thu thực tế từ bản MP4 xuất ra (15% · 40% · 65% · 88%):"))
        fr_row = QHBoxLayout()
        fr_row.setSpacing(8)
        self._qc_frame_lbls.clear()
        for i in range(4):
            fl = QLabel(f"Khung nghiệm thu #{i + 1}")
            fl.setAlignment(Qt.AlignCenter)
            fl.setMinimumSize(190, 112)
            fl.setStyleSheet("background:#09090b; color:#71717a; border-radius:8px; border:1px solid #27272a;")
            self._qc_frame_lbls.append(fl)
            fr_row.addWidget(fl, 1)
        v.addLayout(fr_row)
        return w

    # =========================================================================
    # THEME & NAVIGATION
    # =========================================================================
    def apply_theme(self, mode: str):
        self._theme_mode = mode
        t = ui_theme.get_tokens(mode)
        self.btn_pick_movie.setStyleSheet(ui_theme.btn_tonal_css(mode, font_px=12.5, pad="6px 12px"))
        self.btn_one_click_script.setStyleSheet(ui_theme.btn_tonal_css(mode, font_px=12.5, pad="7px 15px"))
        self.btn_auto_all.setStyleSheet(ui_theme.btn_primary_css(mode, font_px=12.5, pad="7px 16px"))
        if hasattr(self, "btn_queue_auto_all"):
            self.btn_queue_auto_all.setStyleSheet(ui_theme.btn_tonal_css(mode, font_px=12, pad="7px 12px"))
        if hasattr(self, "btn_rv_shield_titles"):
            self.btn_rv_shield_titles.setStyleSheet(ui_theme.btn_subtle_css(mode, font_px=11.5, pad="6px 10px"))
        self.btn_render_review.setStyleSheet(ui_theme.btn_primary_css(mode, font_px=12.5, pad="7px 16px"))
        self.btn_queue_review.setStyleSheet(ui_theme.btn_tonal_css(mode, font_px=12, pad="7px 12px"))
        self.btn_preview_voice.setStyleSheet(ui_theme.btn_tonal_css(mode, font_px=12, pad="6px 10px"))
        self.btn_extract_srt.setStyleSheet(ui_theme.btn_tonal_css(mode, font_px=12, pad="6px 12px"))
        self.btn_analyze_plot.setStyleSheet(ui_theme.btn_primary_css(mode, font_px=12, pad="6px 12px"))
        self.btn_tts_all.setStyleSheet(ui_theme.btn_tonal_css(mode, font_px=12, pad="6px 12px"))

        self.lbl_gpu_badge.setStyleSheet(
            "background: rgba(16, 185, 129, 0.14); color: #10b981; border: 1px solid rgba(16, 185, 129, 0.35); "
            "border-radius: 7px; font-weight: 700; font-size: 11.5px; padding: 5px 10px;"
        )
        self.lbl_proj_badge.setStyleSheet(
            f"color:{t['accent_tint_text']}; font-weight:700; font-size:11.5px; padding:0 6px; border:none; background:transparent;"
        )
        self.lbl_flow_hint.setStyleSheet(
            f"color:{t['text_secondary']}; font-size:11.8px; font-weight:600; border:none; background:transparent;"
        )
        for cf in self._cand_cards:
            cf.setStyleSheet(
                f"QFrame#CandidateCard {{ background:{t['bg_surface']}; border:1px solid {t['border_subtle']}; border-radius:8px; }}"
            )
        self._refresh_final_buttons_state()

    def _on_main_tab_changed(self, idx: int):
        self._play_timer.stop()
        if hasattr(self, "btn_scr_play"):
            self.btn_scr_play.setText("▶ Lướt")
        if idx == 1:
            self._refresh_storyboard_table()

    def _switch_station(self, idx: int):
        """Backward-compatible navigation helper."""
        if idx in (0, 3):
            self.mode_tabs.setCurrentIndex(2)
            self.adv_tabs.setCurrentIndex(0 if idx == 0 else 2)
        elif idx == 1:
            self.mode_tabs.setCurrentIndex(0)
        elif idx == 2:
            self.mode_tabs.setCurrentIndex(1)

    # =========================================================================
    # MOVIE LOADING & 1-CLICK FLOWS
    # =========================================================================
    def load_external_source(self, path_or_url: str):
        self.ed_movie_src.setText(path_or_url)
        self._load_movie_project()

    def _browse_movie_file(self):
        start_dir = ""
        cur_txt = self.ed_movie_src.text().strip()
        if cur_txt and os.path.exists(cur_txt):
            start_dir = str(Path(cur_txt).parent if os.path.isfile(cur_txt) else Path(cur_txt))
        elif self.proj and os.path.exists(str(self.proj.get("video_path") or "")):
            start_dir = str(Path(self.proj["video_path"]).parent)
        p, _ = QFileDialog.getOpenFileName(
            self, "Chọn bộ phim cần Review", start_dir, "Video (*.mp4 *.mkv *.mov *.avi *.webm *.ts);;Tất cả (*.*)"
        )
        if p:
            self.ed_movie_src.setText(p)
            self._load_movie_project()

    def _current_source_or_warn(self) -> str:
        src = self.ed_movie_src.text().strip()
        if not src and self.proj:
            src = str(self.proj.get("video_path") or "")
        if not src:
            QMessageBox.information(self, "Chọn bộ phim", "Hãy bấm '📂 Chọn Phim...' hoặc dán liên kết video ở thanh trên cùng.")
            return ""
        return src

    def _project_matches_input(self, src: str) -> bool:
        if not self.proj:
            return False
        cur_vp = str(self.proj.get("video_path") or "")
        cur_in = str(self.proj.get("source_input") or "")
        try:
            if os.path.exists(src) and os.path.exists(cur_vp):
                return os.path.samefile(src, cur_vp)
        except Exception:
            pass
        return src == cur_vp or src == cur_in

    def _load_movie_project(self):
        src = self._current_source_or_warn()
        if not src:
            return
        self._run_bg(
            lambda log, progress, cancelled: review_studio.init_or_load_review_project(src, log=log, cancelled=cancelled),
            self._on_project_loaded,
            title=f"Mở phim: {Path(src).name if os.path.exists(src) else src[:42]}",
            category="🎬 Xưởng Review Phim",
            source=src,
            preset="Khởi tạo & Khôi phục nháp tự động",
            is_gpu_heavy=False,
            use_queue=False,
        )

    def _on_mode_tab_changed(self, tab_idx: int):
        # Lazy-open heavy 3GB+ cv2.VideoCapture ONLY when user enters Tab 2 (`Xem Phim Gốc`)
        if tab_idx == 2 and self.proj and self._cap is None:
            self._ensure_screening_capture()
            dur = float((self.proj.get("video_info") or {}).get("duration") or 0.0)
            self._seek_to_sec(self._cur_sec if self._cur_sec > 0 else min(5.0, dur * 0.05))

    def _ensure_screening_capture(self) -> bool:
        if self._cap is not None:
            return True
        if not self.proj:
            return False
        vp = str(self.proj.get("video_path") or "")
        if not vp or not os.path.isfile(vp):
            return False
        self._cap = cv2.VideoCapture(vp)
        return True

    def _on_project_loaded(self, proj: dict):
        self.proj = proj
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        dur = float((proj.get("video_info") or {}).get("duration") or 0.0)
        self._cur_sec = min(5.0, dur * 0.05)
        n_blks = len(proj.get("blocks") or [])
        self.lbl_proj_badge.setText(
            f"✔ {review_studio.fmt_ts(dur)} · {n_blks} đoạn nháp" if n_blks else f"✔ Đã nạp phim ({review_studio.fmt_ts(dur)})"
        )
        # Restore saved voice/lang/bgm ONLY if this project already has saved draft script blocks!
        # When loading a brand-new movie (0 blocks), keep the user's current UI language & voice selection (e.g. English)
        # so batch-reviewing 4 movies in English NEVER resets back to Vietnamese!
        has_saved_draft = bool(proj.get("blocks"))
        if has_saved_draft:
            saved_lang = str(proj.get("target_lang") or "")
            if saved_lang:
                idx_l = self.cb_rv_lang.findData(saved_lang)
                if idx_l >= 0:
                    self.cb_rv_lang.blockSignals(True)
                    self.cb_rv_lang.setCurrentIndex(idx_l)
                    self.cb_rv_lang.blockSignals(False)
                    self._update_vi_meaning_visibility()
            saved_v = str(proj.get("voice_choice") or "")
            if saved_v:
                idx_v = self.cb_rv_voice.findData(saved_v)
                if idx_v >= 0:
                    self.cb_rv_voice.setCurrentIndex(idx_v)
            saved_hk = str(proj.get("hook_mode") or "")
            if saved_hk:
                idx_hk = self.cb_rv_hook.findData(saved_hk)
                if idx_hk >= 0:
                    self.cb_rv_hook.setCurrentIndex(idx_hk)
            saved_sh = str(proj.get("shield_mode") or "")
            if saved_sh:
                idx_sh = self.cb_rv_shield.findData(saved_sh)
                if idx_sh >= 0:
                    self.cb_rv_shield.setCurrentIndex(idx_sh)
            self._rv_banner_style = str(proj.get("banner_style") or "starry_gold")
            self._rv_banner_top = str(proj.get("banner_top_text") or "")
            self._rv_banner_bot = str(proj.get("banner_bottom_text") or "")
            self._refresh_rv_shield_title_btn_label()
        else:
            # Reset custom per-movie title overrides ONLY if user hasn't explicitly typed a channel header;
            # keep `_rv_banner_top`/`_rv_banner_bot` as-is so pinned channel names persist, while blank boxes stay 100% AI Auto!
            self._sync_voice_settings_to_proj()
            self._update_vi_meaning_visibility()

        self.setUpdatesEnabled(False)
        try:
            if self.mode_tabs.currentIndex() == 2:
                self._ensure_screening_capture()
                self._seek_to_sec(self._cur_sec)
            self._refresh_bookmarks_ui()
            self._refresh_srt_table()
            self._refresh_dossier_ui()
            self._refresh_blocks_table()
            self._refresh_storyboard_table()
            self._refresh_final_buttons_state()
            if proj.get("qc_report"):
                self._refresh_qc_ui(proj["qc_report"])
        finally:
            self.setUpdatesEnabled(True)

    def _one_click_prepare_script_clicked(self):
        """1-Click Step 1: Movie -> GPU SRT -> Hotspots -> Character Dossier -> Review Script -> Thumbnails."""
        src = self._current_source_or_warn()
        if not src:
            return
        if self._project_matches_input(src):
            self._save_dossier_from_ui()
            target_arg = self.proj
        else:
            target_arg = src

        ai_m, off_k = self._get_ai_prefs()
        st = str(self.cb_rv_style.currentData() or "critique_deep")
        hk = str(self.cb_rv_hook.currentData() or "climax_combo")
        lg = str(self.cb_rv_lang.currentData() or "vi")
        mins = float(self.sp_rv_mins.value())

        self._run_bg(
            lambda log, progress, cancelled: review_studio.auto_prepare_and_write_review_script(
                target_arg,
                review_style=st,
                target_lang=lg,
                target_minutes=mins,
                hook_mode=hk,
                ai_mode=ai_m,
                offline_model_key=off_k,
                use_gpu=True,
                log=log,
                progress=progress,
                cancelled=cancelled,
            ),
            lambda loaded_proj: (
                self._on_project_loaded(loaded_proj),
                self.mode_tabs.setCurrentIndex(0),
            ),
            title=f"AI Soạn Kịch Bản Review ({lg.upper()} · {mins:.0f} phút)",
            category="🎬 Xưởng Review Phim",
            source=src,
            preset=f"Tự động giải mã phim & viết kịch bản ({st})",
            is_gpu_heavy=True,
            use_queue=False,
        )

    def _one_click_auto_all_clicked(self, use_queue: bool = False):
        """1-Click Auto-Pilot A→Z: Movie -> Script -> GPU Voice -> GPU NVENC/AMF Video -> Finished MP4!"""
        src = self._current_source_or_warn()
        if not src:
            return
        target_arg = self.proj if self._project_matches_input(src) else src
        if isinstance(target_arg, dict):
            self._sync_voice_settings_to_proj()

        ai_m, off_k = self._get_ai_prefs()
        st = str(self.cb_rv_style.currentData() or "critique_deep")
        hk = str(self.cb_rv_hook.currentData() or "climax_combo")
        lg = str(self.cb_rv_lang.currentData() or "vi")
        mins = float(self.sp_rv_mins.value())
        v_ch = str(self.cb_rv_voice.currentData() or "vn:Thiện Minh")
        spd = float(self.sp_rv_speed.value())
        bgm_m = str(self.cb_rv_bgm.currentData() or "auto_story")
        bgm_v = round(float(self.sp_rv_bgm_vol.value()) / 100.0, 3)
        orig_v = round(float(self.sp_rv_orig_vol.value()) / 100.0, 3)
        b_subs = self.chk_rv_subs.isChecked()
        t_sfx = self.chk_rv_sfx.isChecked()
        c_subs = bool((self.proj or {}).get("clean_old_subs", False))
        s_roi = list((self.proj or {}).get("sub_roi") or [0.04, 0.78, 0.96, 0.96])
        c_logo = bool((self.proj or {}).get("clean_logos", False))
        w_boxes = list((self.proj or {}).get("wm_boxes") or [])
        c_meth = str((self.proj or {}).get("clean_method") or "telea")
        sh_mode = str(self.cb_rv_shield.currentData() or "hollywood_max")
        b_style = str(self._rv_banner_style or "starry_gold")
        b_top = str(self._rv_banner_top or "")
        b_bot = str(self._rv_banner_bot or "")

        def _after_auto_all(res_tuple):
            loaded_proj, _out_mp4 = res_tuple
            # Only overwrite current editor UI if the user hasn't already switched to another movie!
            if not self.ed_movie_src.text().strip() or self._project_matches_input(self.ed_movie_src.text().strip()):
                if str(loaded_proj.get("video_path") or "") == str((self.proj or {}).get("video_path") or "") or not self.proj:
                    self._on_project_loaded(loaded_proj)
                    self._refresh_final_buttons_state()
                    self.mode_tabs.setCurrentIndex(0)

        sh_tag = " · 🛡KhiênGen2-LátMỏng" if sh_mode == "hollywood_max" else (f" · 🛡{sh_mode}" if sh_mode != "off" else "")
        self._run_bg(
            lambda log, progress, cancelled: review_studio.run_full_one_click_review_pipeline(
                target_arg,
                review_style=st,
                target_lang=lg,
                target_minutes=mins,
                hook_mode=hk,
                voice_choice=v_ch,
                speech_speed=spd,
                bgm_mode=bgm_m,
                bgm_vol=bgm_v,
                orig_audio_vol=orig_v,
                burn_subs=b_subs,
                transition_sfx=t_sfx,
                clean_old_subs=c_subs,
                sub_roi=s_roi,
                clean_logos=c_logo,
                wm_boxes=w_boxes,
                clean_method=c_meth,
                shield_mode=sh_mode,
                banner_style=b_style,
                banner_top_text=b_top,
                banner_bottom_text=b_bot,
                ai_mode=ai_m,
                offline_model_key=off_k,
                use_gpu=True,
                log=log,
                progress=progress,
                cancelled=cancelled,
            ),
            _after_auto_all,
            title=f"Review Tự Động A→Z: {Path(src).name if os.path.exists(src) else src[:38]}",
            category="🎬 Review Phim Tự Động (GPU)",
            source=src,
            preset=f"{lg.upper()} · {v_ch} · {mins:.0f}p{sh_tag} · GPU",
            is_gpu_heavy=True,
            use_queue=use_queue,
        )

    def _refresh_final_buttons_state(self):
        mp4 = str((self.proj or {}).get("rendered_mp4") or "")
        ready = bool(mp4 and os.path.isfile(mp4))
        self.btn_play_final_quick.setEnabled(ready)
        self.btn_open_dir_quick.setEnabled(ready)
        if ready:
            self.btn_play_final_quick.setStyleSheet(
                "QPushButton { background: #10b981; color: #ffffff; border: none; border-radius: 8px; "
                "font-weight: 800; font-size: 12px; padding: 7px 12px; }"
                "QPushButton:hover { background: #059669; }"
            )
        else:
            self.btn_play_final_quick.setStyleSheet(ui_theme.btn_tonal_css(self._theme_mode, font_px=12, pad="7px 10px"))

    # =========================================================================
    # VOICE PREVIEW & LANGUAGE AUTO-ROUTING
    # =========================================================================
    def _update_vi_meaning_visibility(self):
        lang = str(self.cb_rv_lang.currentData() or "vi")
        if hasattr(self, "w_vi_meaning_box"):
            self.w_vi_meaning_box.setVisible(lang != "vi")

    def _on_review_market_lang_changed(self):
        lang = str(self.cb_rv_lang.currentData() or "vi")
        self._update_vi_meaning_visibility()
        cur_v = str(self.cb_rv_voice.currentData() or "")
        low_v = cur_v.lower()
        # Preserve universal multilingual narrator voices if explicitly chosen by user
        if low_v.startswith(("gemini_live:", "omni:", "myvoice:")):
            return
        lobj = config.LANGUAGES.get(lang, config.LANGUAGES["vi"])
        default_map = {
            "vi": "vn:Thiện Minh",
            "en": "edge:en-US-AndrewMultilingualNeural",
            "en-GB": "edge:en-GB-RyanNeural",
            "ja": "vv:13",
            "ko": "st2:M1",
            "zh": "edge:zh-CN-YunxiNeural",
        }
        target_v = default_map.get(lang, f"edge:{lobj.voice_male}")
        idx = self.cb_rv_voice.findData(target_v)
        if idx < 0:
            self.cb_rv_voice.addItem(f"☁️ Edge Neural — {lobj.voice_male} ({lobj.name})", target_v)
            idx = self.cb_rv_voice.findData(target_v)
        if idx >= 0:
            self.cb_rv_voice.setCurrentIndex(idx)

    def _preview_narrator_voice_clicked(self):
        if self._sample_worker and self._sample_worker.isRunning():
            return
        v_ch = str(self.cb_rv_voice.currentData() or "vn:Thiện Minh")
        lg = str(self.cb_rv_lang.currentData() or "vi")
        spd = float(self.sp_rv_speed.value())
        self.btn_preview_voice.setEnabled(False)
        self.btn_preview_voice.setText("⏳ Đang tạo...")
        w = _ReviewVoiceSampleWorker(v_ch, lg, spd)

        def _done(ok: bool, msg: str):
            self.btn_preview_voice.setEnabled(True)
            self.btn_preview_voice.setText("🔊 Nghe mẫu")
            if not ok:
                QMessageBox.warning(self, "Nghe thử giọng Review", f"Không phát được mẫu giọng:\n{msg}")

        w.done_sig.connect(_done)
        self._sample_worker = w
        w.start()

    def _synthesize_and_play_active_editor_block(self):
        if not self.proj or not (self.proj.get("blocks") or []):
            return
        r = max(0, self._selected_block_idx)
        self._commit_active_block_edits()
        self._sync_voice_settings_to_proj()
        p_ref = self.proj
        self._run_bg(
            lambda log, progress, cancelled: review_studio.synthesize_single_block_voice(
                p_ref, r, force_regen=True, use_gpu=True, log=log
            ),
            lambda blk: (
                self._refresh_storyboard_table(),
                self._play_wav_file(str((blk or {}).get("audio_wav") or "")),
            ),
            title=f"Đọc thử Đoạn #{r + 1}",
            category="🎬 Xưởng Review Phim",
            preset=f"Giọng GPU: {p_ref['voice_choice']}",
            is_gpu_heavy=True,
            use_queue=False,
        )

    @staticmethod
    def _play_wav_file(wp: str):
        if wp and os.path.isfile(wp) and sys.platform == "win32":
            import winsound
            winsound.PlaySound(wp, winsound.SND_FILENAME | winsound.SND_ASYNC)

    # =========================================================================
    # ADVANCED TAB HANDLERS (SCREENING, BOOKMARKS, SRT, DOSSIER)
    # =========================================================================
    def _seek_to_sec(self, sec: float):
        if not self.proj or not self._ensure_screening_capture():
            return
        dur = max(0.1, float((self.proj.get("video_info") or {}).get("duration") or 1.0))
        self._cur_sec = float(max(0.0, min(dur - 0.1, sec)))
        self._cap.set(cv2.CAP_PROP_POS_MSEC, self._cur_sec * 1000.0)
        ok, frame = self._cap.read()
        if ok and frame is not None:
            self.lbl_screen.setPixmap(
                _cv_bgr_to_pixmap(frame, max_w=max(380, self.lbl_screen.width() - 8), max_h=max(200, self.lbl_screen.height() - 8))
            )
        self.lbl_scr_time.setText(f"{review_studio.fmt_ts(self._cur_sec)} / {review_studio.fmt_ts(dur)}")
        self.sl_scr.blockSignals(True)
        self.sl_scr.setValue(int(round((self._cur_sec / dur) * 1000)))
        self.sl_scr.blockSignals(False)

    def _on_scr_slider_moved(self, val: int):
        if not self.proj:
            return
        dur = max(0.1, float((self.proj.get("video_info") or {}).get("duration") or 1.0))
        est_s = (val / 1000.0) * dur
        self.lbl_scr_time.setText(f"{review_studio.fmt_ts(est_s)} / {review_studio.fmt_ts(dur)}")
        self._pending_scr_val = int(val)
        self._scr_scrub_timer.start(20)

    def _flush_scr_slider_seek(self):
        if not self.proj:
            return
        dur = max(0.1, float((self.proj.get("video_info") or {}).get("duration") or 1.0))
        self._seek_to_sec((self._pending_scr_val / 1000.0) * dur)

    def _toggle_fast_screening(self):
        if not self.proj:
            return
        if self._play_timer.isActive():
            self._play_timer.stop()
            self.btn_scr_play.setText("▶ Lướt")
        else:
            self._play_timer.start()
            self.btn_scr_play.setText("⏸ Dừng")

    def _tick_fast_screening(self):
        if not self.proj:
            self._play_timer.stop()
            return
        dur = float((self.proj.get("video_info") or {}).get("duration") or 0.0)
        nxt = self._cur_sec + 0.35 * self._play_speed
        if nxt >= dur - 0.2:
            self._play_timer.stop()
            self.btn_scr_play.setText("▶ Lướt")
            return
        self._seek_to_sec(nxt)

    def _open_full_audio_player_at_current(self):
        if not self.proj or not os.path.isfile(self.proj["video_path"]):
            return
        dlg = video_player.VideoPlayerDialog(self.proj["video_path"], parent=self, theme_mode=self._theme_mode)
        self._open_players.append(dlg)
        dlg.show()

    def _pin_current_bookmark(self):
        if not self.proj:
            return
        tag = str(self.cb_bm_tag.currentData() or "twist")
        note = self.ed_bm_note.text().strip()
        review_studio.add_screening_bookmark(self.proj, self._cur_sec, tag=tag, note=note)
        self.ed_bm_note.clear()
        self._refresh_bookmarks_ui()

    def _auto_scan_hotspots(self):
        if not self.proj:
            return
        p_ref = self.proj
        self._run_bg(
            lambda log, progress, cancelled: review_studio.auto_detect_movie_hotspots(
                p_ref, max_points=10, log=log, progress=progress, cancelled=cancelled
            ),
            lambda _added: self._refresh_bookmarks_ui(),
            title="AI Dò 10 Đỉnh Cao Trào Trong Phim",
            category="🎬 Xưởng Review Phim",
            source=p_ref["video_path"],
            preset="Quét đỉnh âm thanh & thoại",
            is_gpu_heavy=False,
            use_queue=False,
        )

    def _refresh_bookmarks_ui(self):
        self.list_bookmarks.clear()
        if not self.proj:
            return
        bms = self.proj.get("bookmarks") or []
        tag_map = dict(review_studio.BOOKMARK_TAGS)
        self.lbl_bm_cnt.setText(f"📌 Tình tiết đã ghim ({len(bms)})")
        for b in bms:
            t_lbl = tag_map.get(b.get("tag", ""), "📌")
            it = QListWidgetItem(f"[{review_studio.fmt_ts(b['timestamp_sec'])}] {t_lbl} — {b.get('note', '')}")
            it.setData(Qt.UserRole, b)
            self.list_bookmarks.addItem(it)

    def _on_bookmark_clicked(self, item: QListWidgetItem):
        b = item.data(Qt.UserRole)
        if isinstance(b, dict):
            self._seek_to_sec(float(b.get("timestamp_sec", 0.0)))

    def _delete_selected_bookmark(self):
        if not self.proj:
            return
        row = self.list_bookmarks.currentRow()
        bms = self.proj.get("bookmarks") or []
        if 0 <= row < len(bms):
            bms.pop(row)
            review_studio.save_review_project(self.proj)
            self._refresh_bookmarks_ui()

    def _extract_srt_clicked(self):
        if not self.proj:
            return
        p_ref = self.proj
        self._run_bg(
            lambda log, progress, cancelled: review_studio.extract_project_srt(
                p_ref, use_gpu=True, log=log, progress=progress, cancelled=cancelled
            ),
            lambda _segs: (self._refresh_srt_table(), self._refresh_bookmarks_ui()),
            title=f"Trích xuất SRT (GPU): {p_ref.get('movie_title', '')}",
            category="🎬 Xưởng Review Phim",
            source=p_ref["video_path"],
            preset="Phụ đề SRT chuẩn GPU",
            is_gpu_heavy=True,
            use_queue=False,
        )

    def _import_external_srt_clicked(self):
        if not self.proj:
            return
        p, _ = QFileDialog.getOpenFileName(self, "Chọn tệp phụ đề .srt", "", "SubRip (*.srt);;Tất cả (*.*)")
        if p:
            try:
                review_studio.import_external_srt_into_project(self.proj, p)
                self._refresh_srt_table()
            except Exception as e:
                QMessageBox.warning(self, "Lỗi nạp SRT", str(e))

    def _replace_srt_term_clicked(self):
        if not self.proj or not (self.proj.get("srt_segments") or []):
            return
        old_t, ok1 = QInputDialog.getText(self, "Chuẩn hóa tên nhân vật trong SRT", "Từ/Tên cũ cần tìm:")
        if not ok1 or not old_t.strip():
            return
        new_t, ok2 = QInputDialog.getText(self, "Chuẩn hóa tên nhân vật trong SRT", f"Đổi '{old_t}' thành:")
        if not ok2:
            return
        n = review_studio.replace_term_in_project_srt(self.proj, old_t.strip(), new_t.strip())
        self._refresh_srt_table()
        QMessageBox.information(self, "Hoàn tất", f"Đã cập nhật {n} dòng phụ đề.")

    def _refresh_srt_table(self):
        segs = (self.proj or {}).get("srt_segments") or []
        if hasattr(self, "adv_tabs"):
            self.adv_tabs.setTabText(1, f"🧠 Hồ sơ Nhân vật & Phụ đề SRT ({len(segs)})")
        # Cap synchronous widget creation to 500 rows for instant <15ms UI responsiveness on 2-hour movies
        vis_segs = segs[:500]
        self.tbl_srt.setUpdatesEnabled(False)
        self.tbl_srt.blockSignals(True)
        try:
            self.tbl_srt.setRowCount(len(vis_segs))
            for r, s in enumerate(vis_segs):
                self.tbl_srt.setItem(r, 0, QTableWidgetItem(review_studio.fmt_ts(s["start"])))
                self.tbl_srt.setItem(r, 1, QTableWidgetItem(review_studio.fmt_ts(s["end"])))
                self.tbl_srt.setItem(r, 2, QTableWidgetItem(str(s.get("text") or "")))
        finally:
            self.tbl_srt.blockSignals(False)
            self.tbl_srt.setUpdatesEnabled(True)

    def _on_srt_row_clicked(self, row: int, _col: int):
        segs = (self.proj or {}).get("srt_segments") or []
        if 0 <= row < len(segs):
            self._seek_to_sec(float(segs[row]["start"]))
            self.adv_tabs.setCurrentIndex(0)

    def _analyze_dossier_clicked(self):
        if not self.proj:
            return
        ai_m, off_k = self._get_ai_prefs()
        p_ref = self.proj
        self._run_bg(
            lambda log, progress, cancelled: review_studio.analyze_characters_and_plot(
                p_ref, ai_mode=ai_m, offline_model_key=off_k, log=log, progress=progress, cancelled=cancelled
            ),
            lambda _dos: self._refresh_dossier_ui(),
            title=f"Giải mã Nhân vật & Cốt truyện: {p_ref.get('movie_title', '')}",
            category="🎬 Xưởng Review Phim",
            source=p_ref["video_path"],
            preset="Hồ sơ nhân vật & 3 Hồi",
            is_gpu_heavy=False,
            use_queue=False,
        )

    def _refresh_dossier_ui(self):
        if not self.proj:
            return
        dos = self.proj.get("dossier") or {}
        chars = dos.get("characters") or []
        self.tbl_chars.setRowCount(len(chars))
        for r, c in enumerate(chars):
            self.tbl_chars.setItem(r, 0, QTableWidgetItem(str(c.get("name") or "")))
            self.tbl_chars.setItem(r, 1, QTableWidgetItem(str(c.get("pronoun") or "anh/cô")))
            self.tbl_chars.setItem(r, 2, QTableWidgetItem(str(c.get("role") or "")))
            self.tbl_chars.setItem(r, 3, QTableWidgetItem(str(c.get("arc") or "")))
        self.txt_three_acts.setPlainText(str(dos.get("three_act_summary") or ""))
        self.txt_themes.setPlainText(str(dos.get("themes_and_critique") or ""))
        self.ed_rating.setText(str(dos.get("rating_score") or "8.5/10"))
        rec_bgm = str(dos.get("recommended_bgm") or "auto_story")
        idx_b = self.cb_rv_bgm.findData(rec_bgm)
        if idx_b >= 0:
            self.cb_rv_bgm.setCurrentIndex(idx_b)

    def _add_char_row(self):
        r = self.tbl_chars.rowCount()
        self.tbl_chars.insertRow(r)
        for c, txt in enumerate(("Nhân vật mới", "anh", "Chính diện", "Động cơ & tính cách...")):
            self.tbl_chars.setItem(r, c, QTableWidgetItem(txt))

    def _save_dossier_from_ui(self):
        if not self.proj:
            return
        chars = []
        for r in range(self.tbl_chars.rowCount()):
            nm = self.tbl_chars.item(r, 0).text().strip() if self.tbl_chars.item(r, 0) else ""
            if nm:
                chars.append({
                    "name": nm,
                    "pronoun": self.tbl_chars.item(r, 1).text().strip() if self.tbl_chars.item(r, 1) else "",
                    "role": self.tbl_chars.item(r, 2).text().strip() if self.tbl_chars.item(r, 2) else "",
                    "arc": self.tbl_chars.item(r, 3).text().strip() if self.tbl_chars.item(r, 3) else "",
                })
        dos = self.proj.setdefault("dossier", {})
        dos["characters"] = chars
        dos["three_act_summary"] = self.txt_three_acts.toPlainText().strip()
        dos["themes_and_critique"] = self.txt_themes.toPlainText().strip()
        dos["rating_score"] = self.ed_rating.text().strip() or "8.5/10"
        review_studio.save_review_project(self.proj)

    # =========================================================================
    # SCRIPT EDITOR HANDLERS
    # =========================================================================
    def _refresh_blocks_table(self):
        blks = (self.proj or {}).get("blocks") or []
        tot_chars = sum(len(str(b.get("narration") or "")) for b in blks)
        est_sec = tot_chars / 14.5
        if blks:
            self.lbl_script_stats.setText(
                f"📋 Kịch bản: {len(blks)} đoạn (~{review_studio.fmt_ts(est_sec)} đọc)"
            )
        else:
            self.lbl_script_stats.setText("📋 Kịch bản: 0 đoạn (Bấm '🪄 Bước 1: AI Soạn Kịch Bản' ở trên để tạo)")
        emo_icons = {
            "auto": "🎭",
            "neutral": "🎙",
            "mysterious": "🕵️",
            "climax": "🔥",
            "sad": "💔",
            "humorous": "😄",
            "whisper": "🤫",
        }
        self.tbl_blocks.blockSignals(True)
        self.tbl_blocks.setRowCount(len(blks))
        for r, b in enumerate(blks):
            self.tbl_blocks.setItem(r, 0, QTableWidgetItem(f"{r + 1}"))
            sec_lbl = review_studio.BLOCK_SECTIONS.get(b.get("section", "analysis"), "🔍 Phân tích")
            emo_ic = emo_icons.get(str(b.get("emotion") or "auto"), "🎭")
            self.tbl_blocks.setItem(r, 1, QTableWidgetItem(f"{sec_lbl} {emo_ic}"))
            self.tbl_blocks.setItem(r, 2, QTableWidgetItem(review_studio.fmt_ts(b.get("anchor_sec", 0.0))))
            self.tbl_blocks.setItem(r, 3, QTableWidgetItem(str(b.get("narration") or "")[:98]))
        self.tbl_blocks.blockSignals(False)
        if blks:
            sel = min(max(0, self._selected_block_idx), len(blks) - 1)
            self.tbl_blocks.selectRow(sel)
            self._select_block_for_edit(sel)

    def _select_block_for_edit(self, row: int):
        blks = (self.proj or {}).get("blocks") or []
        if row < 0 or row >= len(blks):
            self._selected_block_idx = -1
            return
        self._selected_block_idx = row
        b = blks[row]
        self._updating_block_editor = True
        idx_s = self.cb_blk_sec.findData(b.get("section", "analysis"))
        if idx_s >= 0:
            self.cb_blk_sec.setCurrentIndex(idx_s)
        idx_e = self.cb_blk_emotion.findData(b.get("emotion", "auto") or "auto")
        self.cb_blk_emotion.setCurrentIndex(idx_e if idx_e >= 0 else 0)
        self.sp_blk_anchor.setValue(float(b.get("anchor_sec", 0.0)))
        self.txt_blk_nar.setPlainText(str(b.get("narration") or ""))
        self.txt_blk_vi.setPlainText(str(b.get("vi_meaning") or ""))
        self._updating_block_editor = False

    def _insert_emotion_tag(self, tag_str: str):
        cur = self.txt_blk_nar.textCursor()
        cur.insertText(f" {tag_str} ")
        self.txt_blk_nar.setFocus()

    def _commit_active_block_edits(self):
        if self._updating_block_editor or not self.proj:
            return
        blks = self.proj.get("blocks") or []
        r = self._selected_block_idx
        if r < 0 or r >= len(blks):
            return
        b = blks[r]
        b["section"] = str(self.cb_blk_sec.currentData() or "analysis")
        b["emotion"] = str(self.cb_blk_emotion.currentData() or "auto")
        b["anchor_sec"] = round(float(self.sp_blk_anchor.value()), 2)
        b["narration"] = self.txt_blk_nar.toPlainText().strip()
        b["vi_meaning"] = self.txt_blk_vi.toPlainText().strip()
        emo_ic = {
            "auto": "🎭",
            "neutral": "🎙",
            "mysterious": "🕵️",
            "climax": "🔥",
            "sad": "💔",
            "humorous": "😄",
            "whisper": "🤫",
        }.get(b.get("emotion", "auto"), "🎭")
        if self.tbl_blocks.item(r, 1):
            self.tbl_blocks.item(r, 1).setText(f"{review_studio.BLOCK_SECTIONS.get(b['section'], '')} {emo_ic}")
        if self.tbl_blocks.item(r, 2):
            self.tbl_blocks.item(r, 2).setText(review_studio.fmt_ts(b["anchor_sec"]))
        if self.tbl_blocks.item(r, 3):
            self.tbl_blocks.item(r, 3).setText(b["narration"][:98])
        self._autosave_timer.start(350)

    def _flush_autosave_now(self):
        if self._autosave_timer.isActive():
            self._autosave_timer.stop()
        if self.proj:
            review_studio.save_review_project(self.proj)

    def _insert_commentary_block_clicked(self):
        if not self.proj:
            return
        txt, ok = QInputDialog.getMultiLineText(
            self,
            "✍️ Thêm Lời Bình Cá Nhân",
            "Nhập cảm nhận / nhận xét riêng của bạn:",
        )
        if not ok or not txt.strip():
            return
        blk = review_studio.make_personal_commentary_block(self.proj, txt.strip(), anchor_sec=self._cur_sec)
        blks = self.proj.setdefault("blocks", [])
        ins_at = min(len(blks), max(0, self._selected_block_idx + 1))
        blks.insert(ins_at, blk)
        self._selected_block_idx = ins_at
        review_studio.save_review_project(self.proj)
        self._refresh_blocks_table()

    def _insert_orig_dialogue_block_clicked(self):
        if not self.proj:
            return
        cs, ok = QInputDialog.getDouble(
            self,
            "🎭 Chèn Trích Đoạn Thoại Gốc Phim (1.0x)",
            "Nhập giây bắt đầu đoạn thoại đắt giá trong phim (~4.5 giây ở tốc độ gốc 1.0x):",
            self._cur_sec,
            0.0,
            108000.0,
            1,
        )
        if not ok:
            return
        blk = review_studio.make_original_dialogue_clip_block(self.proj, cs, cs + 4.5)
        blks = self.proj.setdefault("blocks", [])
        ins_at = min(len(blks), max(0, self._selected_block_idx + 1))
        blks.insert(ins_at, blk)
        self._selected_block_idx = ins_at
        review_studio.save_review_project(self.proj)
        self._refresh_blocks_table()

    def _polish_active_block_clicked(self):
        if not self.proj:
            return
        raw = self.txt_blk_nar.toPlainText().strip()
        if not raw:
            return
        ai_m, off_k = self._get_ai_prefs()
        lg = str(self.cb_rv_lang.currentData() or "vi")
        st = str(self.cb_rv_style.currentData() or "critique_deep")
        self._run_bg(
            lambda log, progress, cancelled: review_studio.polish_commentary_with_ai(
                raw, target_lang=lg, review_style=st, ai_mode=ai_m, offline_model_key=off_k
            ),
            self._on_polished_block,
            title="AI Chuốt Lời Bình",
            category="🎬 Xưởng Review Phim",
            preset=f"Chuốt văn ({lg.upper()})",
            is_gpu_heavy=False,
            use_queue=False,
        )

    def _on_polished_block(self, res: tuple):
        nar, vi_m = res
        if nar:
            self.txt_blk_nar.setPlainText(nar)
        if vi_m:
            self.txt_blk_vi.setPlainText(vi_m)

    def _move_selected_block(self, delta: int):
        if not self.proj:
            return
        blks = self.proj.get("blocks") or []
        r = self._selected_block_idx
        nr = r + delta
        if 0 <= r < len(blks) and 0 <= nr < len(blks):
            blks[r], blks[nr] = blks[nr], blks[r]
            self._selected_block_idx = nr
            review_studio.save_review_project(self.proj)
            self._refresh_blocks_table()

    def _delete_selected_block(self):
        if not self.proj:
            return
        blks = self.proj.get("blocks") or []
        r = self._selected_block_idx
        if 0 <= r < len(blks):
            blks.pop(r)
            self._selected_block_idx = max(0, r - 1)
            review_studio.save_review_project(self.proj)
            self._refresh_blocks_table()

    # =========================================================================
    # VOICE, STORYBOARD & GPU MASTER EXPORT HANDLERS
    # =========================================================================
    def _populate_review_voices(self):
        cur = self.cb_rv_voice.currentData() if self.cb_rv_voice.count() else "vn:Thiện Minh"
        self.cb_rv_voice.clear()
        for v_id, v_lbl in review_studio.REVIEW_VOICE_ENGINES:
            self.cb_rv_voice.addItem(v_lbl, v_id)
        for sv in voice_recorder.list_saved_voices():
            self.cb_rv_voice.addItem(f"🎙 Giọng chủ kênh của tôi: {sv['name']}", f"myvoice:{sv['id']}")
        idx = self.cb_rv_voice.findData(cur)
        if idx >= 0:
            self.cb_rv_voice.setCurrentIndex(idx)

    def _open_personal_voice_recorder(self):
        from . import studio_tabs
        dlg = studio_tabs.VoiceRecorderDialog(self)
        dlg.voices_changed.connect(self._populate_review_voices)
        dlg.exec()

    def _on_rv_shield_mode_changed(self):
        sh_m = str(self.cb_rv_shield.currentData() or "off")
        uses_frame = sh_m in ("hollywood_max", "mirror_frame")
        if hasattr(self, "btn_rv_shield_titles"):
            self.btn_rv_shield_titles.setEnabled(uses_frame)
            self._refresh_rv_shield_title_btn_label()
        if hasattr(self, "sp_rv_orig_vol"):
            self.sp_rv_orig_vol.setEnabled(sh_m != "hollywood_max")
            if sh_m == "hollywood_max":
                self.sp_rv_orig_vol.setToolTip("Khiên Bom Tấn Gen-2 tự động khóa 0% âm thanh phim gốc để chống Audio Content ID")
            else:
                self.sp_rv_orig_vol.setToolTip("Âm lượng tiếng động phim gốc dưới giọng đọc")
        if hasattr(self, "lbl_flow_hint"):
            hint_by_mode = {
                "hollywood_max": "🛡 Đang bật: Lát mỏng 0.6x–1.0x + Nhảy cóc & Đảo lùi nội cảnh + Hòa quang học + Khung 16:9 2 tiêu đề AI",
                "wave_cut_only": "⚡ Đang bật: Lát mỏng 0.6x–1.0x + Nhảy cóc & Đảo lùi nội cảnh + Hòa quang học (Không lật · Không khung)",
                "mirror_frame": "🪞 Đang bật: Lật gương + Khung 16:9 2 tiêu đề AI + Nhảy cóc nội cảnh ~1.0x",
                "off": "💡 Khiên đang tắt (Dựng tiêu chuẩn)  ·  Bấm [🚀 Làm Tự Động A → Z] hoặc [🪄 Bước 1] để bắt đầu.",
            }
            self.lbl_flow_hint.setText(hint_by_mode.get(sh_m, hint_by_mode["hollywood_max"]))
        if hasattr(self, "tbl_storyboard") and self.proj:
            self._refresh_storyboard_table()

    def _refresh_rv_shield_title_btn_label(self):
        if not hasattr(self, "btn_rv_shield_titles"):
            return
        if self._rv_banner_style == "none":
            self.btn_rv_shield_titles.setText("🏷️ Khung: Tắt")
        elif self._rv_banner_top or self._rv_banner_bot:
            self.btn_rv_shield_titles.setText("🏷️ Khung: Đã nhập")
        else:
            self.btn_rv_shield_titles.setText("🏷️ Khung chữ (AI)")

    def _open_shield_banner_dialog(self):
        dlg = ShieldBannerConfigDialog(
            banner_style=self._rv_banner_style,
            top_text=self._rv_banner_top,
            bottom_text=self._rv_banner_bot,
            mode=self._theme_mode,
            parent=self,
        )
        if dlg.exec() == QDialog.Accepted:
            st, tp, bt = dlg.values()
            self._rv_banner_style = st
            self._rv_banner_top = tp
            self._rv_banner_bot = bt
            self._refresh_rv_shield_title_btn_label()
            self._sync_voice_settings_to_proj()

    def _sync_voice_settings_to_proj(self):
        if not self.proj:
            return
        if self._autosave_timer.isActive():
            self._autosave_timer.stop()
        self.proj["voice_choice"] = str(self.cb_rv_voice.currentData() or "vn:Thiện Minh")
        self.proj["hook_mode"] = str(self.cb_rv_hook.currentData() or "climax_combo")
        self.proj["speech_speed"] = float(self.sp_rv_speed.value())
        self.proj["target_lang"] = str(self.cb_rv_lang.currentData() or self.proj.get("target_lang") or "vi")
        self.proj["bgm_mode"] = str(self.cb_rv_bgm.currentData() or "auto_story")
        self.proj["bgm_vol"] = round(float(self.sp_rv_bgm_vol.value()) / 100.0, 3)
        self.proj["orig_audio_vol"] = round(float(self.sp_rv_orig_vol.value()) / 100.0, 3)
        self.proj["transition_sfx"] = self.chk_rv_sfx.isChecked()
        self.proj["burn_subs"] = self.chk_rv_subs.isChecked()
        self.proj["shield_mode"] = str(self.cb_rv_shield.currentData() or "hollywood_max")
        self.proj["banner_style"] = str(self._rv_banner_style or "starry_gold")
        self.proj["banner_top_text"] = str(self._rv_banner_top or "")
        self.proj["banner_bottom_text"] = str(self._rv_banner_bot or "")
        review_studio.save_review_project(self.proj)

    def _synthesize_all_voices_clicked(self):
        if not self.proj:
            return
        self._sync_voice_settings_to_proj()
        p_ref = self.proj
        self._run_bg(
            lambda log, progress, cancelled: review_studio.synthesize_all_blocks_voice(
                p_ref, force_regen=False, use_gpu=True, log=log, progress=progress, cancelled=cancelled
            ),
            lambda _b: self._refresh_storyboard_table(),
            title=f"Tạo giọng đọc Review ({p_ref['voice_choice']})",
            category="🎬 Xưởng Review Phim",
            source=p_ref["video_path"],
            preset=f"{p_ref['voice_choice']} · {p_ref['speech_speed']:.2f}x (GPU)",
            is_gpu_heavy=True,
            use_queue=False,
        )

    def _synthesize_selected_voice_clicked(self):
        if not self.proj:
            return
        r = self.tbl_storyboard.currentRow()
        if r < 0:
            r = 0
        self._sync_voice_settings_to_proj()
        p_ref = self.proj
        self._run_bg(
            lambda log, progress, cancelled: review_studio.synthesize_single_block_voice(
                p_ref, r, force_regen=True, use_gpu=True, log=log
            ),
            lambda _b: (self._refresh_storyboard_table(), self._play_selected_block_audio()),
            title=f"Tạo lại giọng Đoạn #{r + 1}",
            category="🎬 Xưởng Review Phim",
            preset=f"Thu lại đoạn #{r + 1} (GPU)",
            is_gpu_heavy=True,
            use_queue=False,
        )

    def _play_selected_block_audio(self):
        if not self.proj:
            return
        r = self.tbl_storyboard.currentRow()
        blks = self.proj.get("blocks") or []
        if 0 <= r < len(blks):
            self._play_wav_file(str(blks[r].get("audio_wav") or ""))

    def _prepare_visuals_clicked(self):
        if not self.proj:
            return
        p_ref = self.proj
        self._run_bg(
            lambda log, progress, cancelled: review_studio.prepare_visual_candidates_for_blocks(
                p_ref, log=log, progress=progress, cancelled=cancelled
            ),
            lambda _b: self._refresh_storyboard_table(),
            title="Quét 4 ảnh gợi ý cho mọi đoạn",
            category="🎬 Xưởng Review Phim",
            source=p_ref["video_path"],
            preset="Storyboard & Ảnh Ken Burns",
            is_gpu_heavy=False,
            use_queue=False,
        )

    def _refresh_storyboard_table(self):
        blks = (self.proj or {}).get("blocks") or []
        sh_on = copyright_shield.is_shield_active(str(self.cb_rv_shield.currentData() or "hollywood_max"))
        v_labels = {
            "clip_0": "🛡 Lát mỏng & Đảo lùi nội cảnh (0.6x–1.0x)" if sh_on else "🎬 Cảnh chính (<4.2s)",
            "clip_1": "🛡 Lát mỏng góc trước (-8s)" if sh_on else "🎥 Góc trước (-8s)",
            "clip_2": "🛡 Lát mỏng góc sau (+9s)" if sh_on else "🎥 Góc sau (+9s)",
            "still_kb": "🖼 Ảnh Ken Burns",
            "custom_img": "🖼 Ảnh ngoài",
            "orig_1x": "🎭 Thoại gốc (<2.1s)" if sh_on else "🎭 Thoại gốc 1.0x",
        }
        self.tbl_storyboard.blockSignals(True)
        self.tbl_storyboard.setRowCount(len(blks))
        for r, b in enumerate(blks):
            self.tbl_storyboard.setItem(r, 0, QTableWidgetItem(f"{r + 1}"))
            dur_a = float(b.get("audio_dur_sec") or 0.0)
            a_str = (
                f"✓ {dur_a:.1f}s"
                if (b.get("audio_wav") and os.path.isfile(str(b.get("audio_wav")))) or b.get("section") == "orig_clip"
                else "⚡ Tự tạo khi xuất"
            )
            self.tbl_storyboard.setItem(r, 1, QTableWidgetItem(a_str))
            self.tbl_storyboard.setItem(r, 2, QTableWidgetItem(v_labels.get(b.get("visual_mode", "clip_0"), "🎬 Clip")))
            self.tbl_storyboard.setItem(r, 3, QTableWidgetItem(str(b.get("narration") or "")[:80]))
        self.tbl_storyboard.blockSignals(False)
        if blks:
            cur_r = self.tbl_storyboard.currentRow()
            if cur_r < 0 or cur_r >= len(blks):
                cur_r = 0
            self.tbl_storyboard.selectRow(cur_r)
            self._on_storyboard_row_selected(cur_r)

    def _on_storyboard_row_selected(self, row: int):
        blks = (self.proj or {}).get("blocks") or []
        if row < 0 or row >= len(blks):
            return
        b = blks[row]
        cands = b.get("candidates") or []
        cur_mode = str(b.get("visual_mode") or "clip_0")
        t = ui_theme.get_tokens(self._theme_mode)

        for ci in range(4):
            c_info = cands[ci] if ci < len(cands) else None
            m_k = c_info["mode"] if c_info else ("still_kb" if ci == 3 else f"clip_{ci}")
            is_sel = cur_mode == m_k
            if c_info and c_info.get("thumb_jpg") and os.path.isfile(c_info["thumb_jpg"]):
                pm = QPixmap(c_info["thumb_jpg"]).scaled(220, 122, Qt.KeepAspectRatio, Qt.SmoothTransformation)
                self._cand_thumbs[ci].setPixmap(pm)
            else:
                self._cand_thumbs[ci].setPixmap(QPixmap())
                self._cand_thumbs[ci].setText("Bấm '🖼 Quét lại 4 ảnh gợi ý'")
            lbl_txt = c_info["label"] if c_info else self._cand_radios[ci].text()
            self._cand_radios[ci].setText(("✓ " if is_sel else "") + lbl_txt.lstrip("✓ "))
            self._cand_cards[ci].setStyleSheet(
                f"QFrame#CandidateCard {{ background:{t['bg_surface']}; border: {'2px solid #0d9488' if is_sel else ('1px solid ' + t['border_subtle'])}; border-radius:8px; }}"
            )

    def _set_selected_block_visual_mode(self, mode_key: str):
        if not self.proj:
            return
        r = self.tbl_storyboard.currentRow()
        blks = self.proj.get("blocks") or []
        if 0 <= r < len(blks):
            blks[r]["visual_mode"] = mode_key
            review_studio.save_review_project(self.proj)
            self._refresh_storyboard_table()
            self.tbl_storyboard.selectRow(r)

    def _pick_custom_image_for_block(self):
        if not self.proj:
            return
        r = self.tbl_storyboard.currentRow()
        blks = self.proj.get("blocks") or []
        if r < 0 or r >= len(blks):
            return
        p, _ = QFileDialog.getOpenFileName(self, "Chọn ảnh minh họa ngoài (Ken Burns)", "", "Ảnh (*.jpg *.jpeg *.png *.webp)")
        if p and os.path.isfile(p):
            blks[r]["custom_image_path"] = p
            blks[r]["visual_mode"] = "custom_img"
            review_studio.save_review_project(self.proj)
            self._refresh_storyboard_table()
            self.tbl_storyboard.selectRow(r)

    def _open_clean_roi_dialog(self):
        if not self.proj or not os.path.isfile(self.proj["video_path"]):
            QMessageBox.information(self, "Chọn bộ phim", "Hãy chọn bộ phim ở thanh trên cùng trước khi khoanh vùng xóa Sub/Logo.")
            return
        dlg = recap_roi_dialog.RecapCleanRoiDialog(
            video_path=self.proj["video_path"],
            clean_subs=bool(self.proj.get("clean_old_subs")),
            sub_roi=tuple(self.proj.get("sub_roi") or [0.04, 0.78, 0.96, 0.96]),
            clean_logos=bool(self.proj.get("clean_logos")),
            wm_boxes=list(self.proj.get("wm_boxes") or []),
            wm_auto_moving=False,
            clean_method=str(self.proj.get("clean_method") or "telea"),
            parent=self,
        )
        if dlg.exec() == QDialog.Accepted:
            sp = dlg.result_spec()
            self.proj["clean_old_subs"] = bool(sp["clean_old_subs"])
            self.proj["sub_roi"] = list(sp["sub_roi"])
            self.proj["clean_logos"] = bool(sp["clean_logos"])
            self.proj["wm_boxes"] = list(sp["wm_boxes"])
            self.proj["clean_method"] = str(sp["clean_method"])
            review_studio.save_review_project(self.proj)

    def _render_master_review_clicked(self, use_queue: bool = False):
        if not self.proj or not (self.proj.get("blocks") or []):
            # If user has not generated script yet, seamlessly run the 1-Click Auto-Pilot A→Z!
            src = self._current_source_or_warn()
            if not src:
                return
            ans = QMessageBox.question(
                self,
                "Tự động soạn kịch bản & xuất video?",
                "Dự án chưa có kịch bản. Bạn có muốn AI tự động Soạn Kịch Bản rồi Xuất Video Review luôn không?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.Yes,
            )
            if ans == QMessageBox.Yes:
                self._one_click_auto_all_clicked(use_queue=use_queue)
            return

        self._commit_active_block_edits()
        self._sync_voice_settings_to_proj()
        p_ref = self.proj
        sh_cur = str(p_ref.get("shield_mode") or "hollywood_max")
        sh_lbl = " · 🛡KhiênGen2-LátMỏng" if sh_cur == "hollywood_max" else (f" · 🛡{sh_cur}" if sh_cur != "off" else "")
        self._run_bg(
            lambda log, progress, cancelled: review_studio.render_review_master_video(
                p_ref, use_gpu=True, log=log, progress=progress, cancelled=cancelled
            ),
            lambda _out_p: (
                self._refresh_storyboard_table(),
                self._refresh_qc_ui(p_ref.get("qc_report") or {}),
                self._refresh_final_buttons_state(),
            ),
            title=f"Xuất Video Review (GPU): {p_ref.get('movie_title', '')}",
            category="🎬 Xuất Review Phim (GPU)",
            source=p_ref["video_path"],
            preset=f"Giọng: {p_ref['voice_choice']} · Nhạc: {p_ref['bgm_mode']}{sh_lbl}",
            is_gpu_heavy=True,
            use_queue=use_queue,
        )

    # =========================================================================
    # PRE-PUBLISH QC & DELIVERY HANDLERS
    # =========================================================================
    def _rerun_qc_clicked(self):
        if not self.proj:
            return
        try:
            rep = review_studio.run_pre_publish_qc(self.proj)
            self._refresh_qc_ui(rep)
        except Exception as e:
            QMessageBox.warning(self, "Kiểm định video", str(e))

    def _refresh_qc_ui(self, rep: dict):
        if not rep:
            return
        passed = bool(rep.get("all_passed"))
        self.lbl_qc_banner.setText(
            "✅ ĐẠT CHUẨN ĐĂNG KÊNH (5/5 HẠNG MỤC AN TOÀN)"
            if passed
            else "⚠️ KIỂM ĐỊNH HOÀN TẤT — CÓ HẠNG MỤC CẦN LƯU Ý"
        )
        checks = rep.get("checks") or []
        self.tbl_qc.setRowCount(len(checks))
        for r, c in enumerate(checks):
            ok = bool(c.get("ok"))
            st_it = QTableWidgetItem("✅ ĐẠT" if ok else "⚠️ LƯU Ý")
            st_it.setForeground(QColor("#10b981" if ok else "#f59e0b"))
            self.tbl_qc.setItem(r, 0, st_it)
            self.tbl_qc.setItem(r, 1, QTableWidgetItem(str(c.get("title") or "")))
            self.tbl_qc.setItem(r, 2, QTableWidgetItem(str(c.get("detail") or "")))

        frames = rep.get("proof_frames") or []
        for i, lbl in enumerate(self._qc_frame_lbls):
            if i < len(frames) and os.path.isfile(frames[i]):
                pm = QPixmap(frames[i]).scaled(260, 145, Qt.KeepAspectRatio, Qt.SmoothTransformation)
                lbl.setPixmap(pm)
            else:
                lbl.setPixmap(QPixmap())
                lbl.setText(f"Khung nghiệm thu #{i + 1}")

    def _play_final_review_mp4(self):
        mp4 = str((self.proj or {}).get("rendered_mp4") or "")
        if not mp4 or not os.path.isfile(mp4):
            QMessageBox.information(self, "Chưa có video thành phẩm", "Hãy bấm '🎬 Bước 2: Xuất Video Review (GPU)' trước.")
            return
        dlg = video_player.VideoPlayerDialog(mp4, parent=self, theme_mode=self._theme_mode)
        self._open_players.append(dlg)
        dlg.show()

    def _open_final_folder(self):
        mp4 = str((self.proj or {}).get("rendered_mp4") or "")
        if mp4 and os.path.isfile(mp4):
            video_player.open_in_folder(mp4)
