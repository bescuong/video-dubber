"""Desktop GUI application (PySide6) for AI Video Dubbing & Smart Subtitle Replacement.

Version 2.0 Highlights:
- Anti-slur TTS engine with natural breath pauses & 1:1 subtitle synchronization.
- Smart Telea stroke-inpainting + feathered cover for 100% clean old-subtitle removal & steady ASS placement.
- Rich multi-country Neural Voice catalog (VN, US, UK, Korea, Japan, China...) + live voice preview.
- Multi-Character Speaker Diarization (Male / Female / Deep / Child + Character 1, 2, 3).
- GitHub Auto-Updater + 1-Click Admin Release Publisher.
- Real-time Firebase Account Status & 1-Machine Lock enforcement (instant revocation on disable/logout).
- Modern, uncluttered Studio UI with monotonic weighted Step-by-Step Progress & ETA tracker.
"""
from __future__ import annotations

import copy
import os
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path

# Ensure GUI processes with no console (pythonw / PyInstaller) never crash on sys.stdout.write
class _SafeStream:
    def write(self, s): pass
    def flush(self): pass
    def isatty(self): return False

if sys.stdout is None:
    sys.stdout = _SafeStream()
if sys.stderr is None:
    sys.stderr = _SafeStream()

EMBEDDED_APP_VERSION = "4.8.6"


def _boot_hotpatch_if_newer():
    """If a verified newer HotPatch exists in %APPDATA%/VideoDubber/hotpatch, boot into it seamlessly."""
    if os.environ.get("VD_HOTPATCH_BOOTED") == "1":
        return
    try:
        import json as _json
        import re as _re
        import importlib.machinery as _mach

        hp_dir = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming")) / "VideoDubber" / "hotpatch"
        manifest_p = hp_dir / "patch_manifest.json"
        hp_app_p = hp_dir / "app.py"
        if not (manifest_p.is_file() and hp_app_p.is_file()):
            return
        mdata = _json.loads(manifest_p.read_text(encoding="utf-8-sig"))
        v_hp = tuple(int(x) for x in _re.findall(r"\d+", str(mdata.get("version", "0")))[:4])
        v_em = tuple(int(x) for x in _re.findall(r"\d+", EMBEDDED_APP_VERSION)[:4])
        if v_hp <= v_em:
            return

        class _HotPatchFinder:
            def __init__(self, root_path: str):
                self.root_path = root_path

            def find_spec(self, fullname, path, target=None):
                if fullname == "dubber" or fullname.startswith("dubber."):
                    search_paths = [self.root_path] if path is None else path
                    return _mach.PathFinder.find_spec(fullname, search_paths, target)
                return None

        os.environ["VD_HOTPATCH_BOOTED"] = "1"
        sys.meta_path.insert(0, _HotPatchFinder(str(hp_dir)))
        sys.path.insert(0, str(hp_dir))
        import runpy
        runpy.run_path(str(hp_app_p), run_name="__main__")
        sys.exit(0)
    except SystemExit:
        raise
    except Exception:
        os.environ.pop("VD_HOTPATCH_BOOTED", None)


_boot_hotpatch_if_newer()

import dubber  # noqa: F401 - initializes Windows DLL directories first
from dubber import (
    auth,
    downloader,
    encoder_queue,
    ext_tools,
    gemini_hub,
    gemini_translate,
    hw_profile,
    llm_engine,
    media,
    native_jk_tts,
    omnivoice_tts,
    pipeline,
    reup,
    studio_tabs,
    ui_theme,
    updater,
    video_player,
    vieneu_tts,
    voice_recorder,
)
from dubber.config import (
    LANGUAGES,
    NLLB_MODELS,
    SAMPLE_PREVIEW_TEXT,
    WHISPER_MODELS,
    Settings,
    encode_voice_spec,
    get_voices_for_lang,
)
from dubber.login_dialog import LoginDialog

import cv2
import numpy as np
from PySide6.QtCore import QRect, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QDragEnterEvent, QDropEvent, QFont, QIcon, QImage, QKeySequence, QPainter, QPen, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSlider,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QStatusBar,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".flv", ".m4v", ".ts"}
APP_VERSION = EMBEDDED_APP_VERSION


def _app_icon() -> QIcon:
    here = Path(__file__).parent
    for name in ("icon.ico", "icon.png"):
        p = here / name
        if p.exists():
            return QIcon(str(p))
    return QIcon()


def _fmt_mmss(sec: float) -> str:
    s = int(max(0, round(sec)))
    if s >= 3600:
        return f"{s // 3600}:{(s % 3600) // 60:02d}:{s % 60:02d}"
    return f"{s // 60:02d}:{s % 60:02d}"


# =============================================================================
# BACKGROUND WORKERS
# =============================================================================
class SessionVerifyWorker(QThread):
    """Non-blocking live account status check against Firebase Auth & Firestore."""
    result_sig = Signal(bool, str, bool)  # (ok, msg, startup_strict)

    def __init__(self, startup_strict: bool = False):
        super().__init__()
        self.startup_strict = bool(startup_strict)
        studio_tabs.keep_qthread_alive(self)

    def run(self):
        try:
            ok, msg = auth.verify_session_online()
            self.result_sig.emit(ok, msg, self.startup_strict)
        except Exception as e:
            self.result_sig.emit(False, str(e), self.startup_strict)


class VoicePreviewWorker(QThread):
    """Synthesizes and plays a short voice sample via Windows native audio (OmniVoice or Edge TTS)."""
    done_sig = Signal(bool, str)

    def __init__(
        self,
        engine: str,
        voice_or_preset: str,
        text: str,
        target_lang: str = "vi",
        ref_audio_path: str = "",
        use_gpu: bool = True,
        omni_steps: int = 16,
        speech_speed: float = 1.0,
        pitch_hz: int = 0,
    ):
        super().__init__()
        studio_tabs.keep_qthread_alive(self)
        self.engine = engine
        self.voice_or_preset = voice_or_preset
        self.text = text
        self.target_lang = target_lang
        self.ref_audio_path = ref_audio_path
        self.use_gpu = use_gpu
        self.omni_steps = omni_steps
        self.speech_speed = float(speech_speed)
        self.pitch_hz = int(pitch_hz or 0)

    def run(self):
        try:
            if sys.platform == "win32":
                import winsound
                try:
                    winsound.PlaySound(None, winsound.SND_PURGE)
                except Exception:
                    pass
            out_wav = os.path.join(tempfile.gettempdir(), "videodubber_voice_preview.wav")
            if self.engine == "omnivoice":
                omnivoice_tts.synthesize_preview_wav_omnivoice(
                    preset=self.voice_or_preset,
                    target_lang=self.target_lang,
                    text=self.text,
                    out_wav=out_wav,
                    ref_audio_path=self.ref_audio_path,
                    use_gpu=self.use_gpu,
                    num_step=self.omni_steps,
                    speech_speed=self.speech_speed,
                    pitch_hz=self.pitch_hz,
                )
            elif self.engine == "gemini_live":
                gemini_hub.synthesize_gemini_voice_sample(
                    text=self.text,
                    raw_api_keys=auth.get_account_gemini_key(),
                    voice_preset=self.voice_or_preset,
                    speech_speed=self.speech_speed,
                    pitch_hz=self.pitch_hz,
                    out_wav_path=out_wav,
                )
            elif self.engine == "vieneu_vi":
                spec = self.voice_or_preset or "vn:Thiện Minh"
                if spec.lower() == "vn:auto_roles":
                    spec = "vn:Thiện Minh"
                vieneu_tts.synthesize_vieneu_wav(
                    voice_spec=spec,
                    text=self.text,
                    out_wav=out_wav,
                    ref_audio_path=self.ref_audio_path,
                    speech_speed=self.speech_speed,
                    pitch_hz=self.pitch_hz,
                    emotion="auto",
                    use_gpu=self.use_gpu,
                )
            elif self.engine in ("voicevox", "supertonic_ko"):
                spec = self.voice_or_preset
                if spec.lower() == "vv:auto_roles":
                    spec = "vv:13"
                elif spec.lower() == "st2:auto_roles":
                    spec = "st2:M1"
                native_jk_tts.synthesize_native_jk_wav(
                    voice_spec=spec,
                    text=self.text,
                    out_wav=out_wav,
                    speech_speed=self.speech_speed,
                    pitch_hz=self.pitch_hz,
                    use_gpu=self.use_gpu,
                )
            else:
                from dubber.tts import synthesize_preview_wav
                synthesize_preview_wav(
                    self.voice_or_preset, self.text, out_wav,
                    speech_speed=self.speech_speed, pitch_hz=self.pitch_hz,
                )
            if sys.platform == "win32":
                import soundfile as sf
                import winsound
                # Ensure PCM_16 WAV format so Windows winsound.PlaySound plays reliably on all drivers
                data_p, sr_p = sf.read(out_wav, dtype="float32")
                sf.write(out_wav, data_p, sr_p, subtype="PCM_16")
                winsound.PlaySound(out_wav, winsound.SND_FILENAME | winsound.SND_ASYNC)
            self.done_sig.emit(True, "")
        except Exception as e:
            self.done_sig.emit(False, str(e))


class _GeminiTestWorker(QThread):
    done_sig = Signal(bool, str, list)

    def __init__(self, raw_keys: str):
        super().__init__()
        studio_tabs.keep_qthread_alive(self)
        self.raw_keys = raw_keys

    def run(self):
        ok, msg, models = gemini_translate.test_gemini_api_key(self.raw_keys)
        self.done_sig.emit(ok, msg, models)


class _GeminiSaveWorker(QThread):
    done_sig = Signal(bool, str)

    def __init__(self, raw_keys: str):
        super().__init__()
        studio_tabs.keep_qthread_alive(self)
        self.raw_keys = raw_keys

    def run(self):
        try:
            ok, msg = auth.save_account_gemini_key(self.raw_keys)
            self.done_sig.emit(bool(ok), str(msg))
        except Exception as e:
            self.done_sig.emit(False, str(e))


class GeminiKeyDialog(QDialog):
    """Per-account Gemini API Key manager with High-to-Low 8-Model Cascade inspector."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._test_worker: _GeminiTestWorker | None = None
        self._save_worker: _GeminiSaveWorker | None = None
        self._mode = getattr(parent, "_theme_mode", None) or ui_theme.load_theme_mode()
        self.setWindowTitle("Cấu hình khóa Gemini API (Lưu theo Tài khoản)")
        self.setFixedSize(570, 480)
        self.setWindowFlags(self.windowFlags() & ~Qt.WindowContextHelpButtonHint)
        self.setStyleSheet(ui_theme.build_app_stylesheet(self._mode))
        self._build_ui()

    def _build_ui(self):
        t = ui_theme.get_tokens(self._mode)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(22, 18, 22, 18)
        lay.setSpacing(10)

        u = auth.get_current_user()
        email_str = u.get("email", "Chưa xác thực") if u else "Chưa xác thực"

        hdr = QLabel("🔑 Khóa Google Gemini API — Dịch Kịch Bản Chuẩn Văn Phong")
        hdr.setFont(QFont("Segoe UI", 13, QFont.Bold))
        hdr.setStyleSheet(f"color: {t['text_primary']}; background: transparent;")
        lay.addWidget(hdr)

        acc_lbl = QLabel(f"👤 Đang lưu riêng cho tài khoản: {email_str} (tự đồng bộ theo tài khoản của bạn)")
        acc_lbl.setStyleSheet(f"color: {t['accent_tint_text']}; font-weight: 700; font-size: 12px; background: transparent;")
        lay.addWidget(acc_lbl)

        cascade_info = QLabel(
            "Hệ thống Khai thác Đa Tầng Gemini Omni-Harness (>42.000 lượt cố định/ngày + Live Không giới hạn!):\n"
            "• Kịch bản chính: Gemini 4 Hydrogen ➜ 3.8 / 3.6 / 3 Flash (80 RPD) ➜ 3.5 / 3.1 Flash Lite (1.000 RPD) ➜ Gemma 4 31B/26B (28.800 RPD)\n"
            "• Phân vai & Thể loại: Gemini Decision 1 (10.000 RPD · 0 output token) · Ghép cảnh Recap: Gemini Embedding 2/1 (2.000 RPD)\n"
            "• Giọng đọc & Nhận dạng Cloud: Gemini 4/3.8 Live TTS (Không giới hạn lượt!) + Gemini Transcribe 1 (300+ lượt)"
        )
        cascade_info.setWordWrap(True)
        cascade_info.setStyleSheet(ui_theme.info_banner_css(self._mode, font_px=11.2, pad="8px 10px"))
        lay.addWidget(cascade_info)

        lbl_input = QLabel("Nhập khóa Gemini API (có thể nhập nhiều khóa, mỗi khóa 1 dòng để tăng hạn mức):")
        lbl_input.setStyleSheet(f"color: {t['text_primary']}; font-weight: 700; font-size: 12px; background: transparent;")
        lay.addWidget(lbl_input)

        self.txt_keys = QPlainTextEdit()
        self.txt_keys.setPlaceholderText("AIzaSy...\n(Mỗi dòng 1 khóa Gemini API lấy từ aistudio.google.com/apikey)")
        self.txt_keys.setPlainText(auth.get_account_gemini_key())
        self.txt_keys.setMaximumHeight(95)
        self.txt_keys.setFont(QFont("Consolas", 10))
        lay.addWidget(self.txt_keys)

        self.txt_status = QPlainTextEdit()
        self.txt_status.setReadOnly(True)
        self.txt_status.setPlaceholderText("Bấm '🧪 Kiểm tra kết nối' để xác nhận khóa API và danh sách Model khả dụng...")
        self.txt_status.setStyleSheet(
            f"QPlainTextEdit {{ background-color: {t['bg_subtle']}; color: {t['text_primary']}; "
            f"border: 1px solid {t['border_subtle']}; border-radius: 8px; font-family: Consolas; font-size: 11px; }}"
        )
        lay.addWidget(self.txt_status, 1)

        btn_row = QHBoxLayout()
        btn_get_key = QPushButton("🌐 Lấy khóa API miễn phí")
        btn_get_key.setCursor(Qt.PointingHandCursor)
        btn_get_key.setStyleSheet(ui_theme.btn_subtle_css(self._mode, font_px=12, pad="7px 12px"))
        btn_get_key.clicked.connect(self._open_ai_studio)

        self.btn_test = QPushButton("🧪 Kiểm tra kết nối")
        self.btn_test.setCursor(Qt.PointingHandCursor)
        self.btn_test.setStyleSheet(ui_theme.btn_tonal_css(self._mode, font_px=12, pad="7px 12px"))
        self.btn_test.clicked.connect(self._run_test)

        self.btn_save = QPushButton("💾 Lưu khóa theo tài khoản")
        self.btn_save.setCursor(Qt.PointingHandCursor)
        self.btn_save.setStyleSheet(ui_theme.btn_primary_css(self._mode, font_px=12.5, pad="7px 16px"))
        self.btn_save.clicked.connect(self._save_key)

        btn_close = QPushButton("Đóng")
        btn_close.setCursor(Qt.PointingHandCursor)
        btn_close.clicked.connect(self.reject)

        btn_row.addWidget(btn_get_key)
        btn_row.addWidget(self.btn_test)
        btn_row.addStretch(1)
        btn_row.addWidget(btn_close)
        btn_row.addWidget(self.btn_save)
        lay.addLayout(btn_row)

    @staticmethod
    def _open_ai_studio():
        import webbrowser
        webbrowser.open("https://aistudio.google.com/apikey")

    def _run_test(self):
        raw = self.txt_keys.toPlainText().strip()
        if not raw:
            QMessageBox.information(self, "Chưa nhập khóa", "Vui lòng dán khóa Gemini API vào ô trước khi kiểm tra.")
            return
        self.btn_test.setEnabled(False)
        self.btn_test.setText("⏳ Đang kiểm tra...")
        self.txt_status.setPlainText("Đang kết nối tới Google AI Studio và kiểm tra thứ tự Model...")

        self._test_worker = _GeminiTestWorker(raw)
        self._test_worker.done_sig.connect(self._on_test_done)
        self._test_worker.start()

    def _on_test_done(self, ok: bool, msg: str, models: list):
        self.btn_test.setEnabled(True)
        self.btn_test.setText("🧪 Kiểm tra kết nối")
        lines = [msg]
        if models:
            lines.append("\nDanh sách Model có lượt sử dụng đã sẵn sàng (Cao ➜ Thấp):")
            lines.extend(f"  {m}" for m in models)
        self.txt_status.setPlainText("\n".join(lines))

    def _save_key(self):
        raw = self.txt_keys.toPlainText().strip()
        if raw and not gemini_translate.parse_api_keys(raw):
            QMessageBox.warning(self, "Khóa không hợp lệ", "Định dạng khóa API quá ngắn hoặc không hợp lệ.")
            return
        self.btn_save.setEnabled(False)
        self.btn_save.setText("⏳ Đang lưu...")
        self._save_worker = _GeminiSaveWorker(raw)
        self._save_worker.done_sig.connect(self._on_save_done)
        self._save_worker.start()

    def _on_save_done(self, ok: bool, msg: str):
        self.btn_save.setEnabled(True)
        self.btn_save.setText("💾 Lưu khóa theo tài khoản")
        if ok:
            QMessageBox.information(self, "Đã lưu khóa API", msg)
            self.accept()
        else:
            QMessageBox.warning(self, "Lỗi lưu khóa", msg)


class PipelineWorker(QThread):
    log_sig = Signal(str)
    progress_sig = Signal(str, float)
    analyzed_sig = Signal(list, str)
    finished_sig = Signal(str)
    error_sig = Signal(str)

    def __init__(self, mode: str, video: str, settings: Settings, segments=None, output: str = None):
        super().__init__()
        studio_tabs.keep_qthread_alive(self)
        self.mode = mode  # "analyze" | "render" | "both"
        self.video = video
        self.settings = settings
        self.segments = segments or []
        self.output = output
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def run(self):
        # Live account check right before executing AI pipeline
        ok, auth_err = auth.verify_session_online()
        if not ok:
            self.error_sig.emit(f"AUTH_REVOKED::{auth_err}")
            return

        cb = pipeline.Callbacks(
            log=lambda msg: self.log_sig.emit(str(msg)),
            progress=lambda stage, frac: self.progress_sig.emit(stage, frac),
            cancelled=lambda: self._cancel,
        )
        try:
            segs = self.segments
            if self.mode in ("analyze", "both"):
                segs, src_lang = pipeline.analyze(self.video, self.settings, cb)
                self.analyzed_sig.emit(segs, src_lang)
                if self.mode == "analyze":
                    self.finished_sig.emit("")
                    return
            if self.mode in ("render", "both"):
                out = pipeline.render(self.video, self.settings, segs, cb, output=self.output)
                self.finished_sig.emit(out)
        except InterruptedError:
            self.log_sig.emit("⏹ Đã hủy tác vụ theo yêu cầu.")
            self.finished_sig.emit("")
        except Exception as e:
            tb = traceback.format_exc()
            self.log_sig.emit(tb)
            self.error_sig.emit(str(e))


class BatchWorker(QThread):
    item_started = Signal(int, str)
    item_progress = Signal(int, str, float)
    item_finished = Signal(int, str)
    item_error = Signal(int, str)
    batch_finished = Signal(int, int)
    auth_revoked = Signal(str)
    log_sig = Signal(str)

    # Stage weights for accurate per-video 0..100% calculation in batch mode
    _WEIGHTS_AUDIO = {
        pipeline.STAGE_SEPARATE: (0.00, 0.18),
        pipeline.STAGE_ASR: (0.18, 0.18),
        pipeline.STAGE_DIARIZE: (0.36, 0.04),
        pipeline.STAGE_TRANSLATE: (0.40, 0.12),
        pipeline.STAGE_TTS: (0.52, 0.16),
        pipeline.STAGE_MIX: (0.68, 0.02),
        pipeline.STAGE_OCR: (0.70, 0.12),
        pipeline.STAGE_RENDER: (0.82, 0.18),
    }
    _WEIGHTS_OCR_ONLY = {
        pipeline.STAGE_OCR: (0.00, 0.42),
        pipeline.STAGE_TRANSLATE: (0.42, 0.18),
        pipeline.STAGE_RENDER: (0.60, 0.40),
    }
    _WEIGHTS_OCR_DUB = {
        pipeline.STAGE_OCR: (0.00, 0.30),
        pipeline.STAGE_TRANSLATE: (0.30, 0.14),
        pipeline.STAGE_TTS: (0.44, 0.24),
        pipeline.STAGE_MIX: (0.68, 0.03),
        pipeline.STAGE_RENDER: (0.71, 0.29),
    }

    def __init__(self, items: list[dict], settings: Settings, out_dir: str = ""):
        super().__init__()
        self.items = items
        self.settings = settings
        self.out_dir = out_dir
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def _map_frac(self, stage: str, frac: float) -> float:
        pmode = getattr(self.settings, "process_mode", "dub_audio")
        wmap = (
            self._WEIGHTS_OCR_ONLY if pmode == "ocr_sub_only"
            else (self._WEIGHTS_OCR_DUB if pmode == "ocr_sub_dub" else self._WEIGHTS_AUDIO)
        )
        base, span = wmap.get(stage, (0.0, 1.0))
        return min(0.99, base + span * float(np.clip(frac, 0.0, 1.0)))

    def run(self):
        success_count = 0
        fail_count = 0
        total = len(self.items)
        self.log_sig.emit(f"=== BẮT ĐẦU CHẠY DANH SÁCH: {total} VIDEO ===")

        for idx, item in enumerate(self.items):
            if self._cancel:
                self.log_sig.emit("⏹ Đã dừng xử lý danh sách.")
                break

            # Re-verify Firebase account status before each video in batch
            ok, auth_err = auth.verify_session_online()
            if not ok:
                self.auth_revoked.emit(auth_err)
                return

            video_path = item["path"]
            fname = Path(video_path).name
            self.item_started.emit(idx, fname)
            self.log_sig.emit(f"\n[{idx + 1}/{total}] Đang xử lý: {fname}")

            suffix = "sub" if getattr(self.settings, "process_mode", "dub_audio") == "ocr_sub_only" else "dub"
            if self.out_dir and os.path.isdir(self.out_dir):
                stem = Path(video_path).stem
                out_path = str(Path(self.out_dir) / f"{stem}_{self.settings.target_lang}_{suffix}.mp4")
            else:
                vp = Path(video_path)
                out_path = str(vp.with_name(f"{vp.stem}_{self.settings.target_lang}_{suffix}.mp4"))

            cb = pipeline.Callbacks(
                log=lambda msg: self.log_sig.emit(f"  {msg}"),
                progress=lambda stg, fr, i=idx: self.item_progress.emit(i, stg, self._map_frac(stg, fr)),
                cancelled=lambda: self._cancel,
            )

            try:
                segs, _src = pipeline.analyze(video_path, self.settings, cb)
                if self._cancel:
                    break
                final_out = pipeline.render(video_path, self.settings, segs, cb, output=out_path)
                self.item_finished.emit(idx, final_out)
                self.log_sig.emit(f"✅ [{idx + 1}/{total}] Hoàn tất: {final_out}")
                success_count += 1
            except InterruptedError:
                self.log_sig.emit(f"⏹ Đã hủy khi đang xử lý {fname}")
                break
            except Exception as e:
                err_str = str(e)
                self.log_sig.emit(f"❌ [{idx + 1}/{total}] Lỗi {fname}: {err_str}")
                self.item_error.emit(idx, err_str)
                fail_count += 1

        self.batch_finished.emit(success_count, fail_count)


# =============================================================================
# STEP-BY-STEP VISUAL PIPELINE TRACKER (ACCURATE MONOTONIC PROGRESS + ETA)
# =============================================================================
class PipelineProgressCard(QFrame):
    """Visual multi-step progress tracker with stage pills, monotonic overall %, and live ETA."""

    MODE_STEPS = {
        "analyze": [
            (pipeline.STAGE_SEPARATE, "1. Tách nhạc", 0.34),
            (pipeline.STAGE_ASR, "2. Nghe thoại", 0.34),
            (pipeline.STAGE_DIARIZE, "3. Phân vai", 0.08),
            (pipeline.STAGE_TRANSLATE, "4. Dịch kịch bản", 0.24),
        ],
        "analyze_ocr": [
            (pipeline.STAGE_OCR, "1. Quét chữ phụ đề (OCR)", 0.65),
            (pipeline.STAGE_TRANSLATE, "2. Dịch phụ đề AI", 0.35),
        ],
        "render": [
            (pipeline.STAGE_TTS, "1. Lồng tiếng", 0.32),
            (pipeline.STAGE_MIX, "2. Trộn nhạc", 0.04),
            (pipeline.STAGE_OCR, "3. Quét phụ đề", 0.26),
            (pipeline.STAGE_RENDER, "4. Xuất Video", 0.38),
        ],
        "render_ocr": [
            (pipeline.STAGE_OCR, "1. Vùng phụ đề cũ", 0.25),
            (pipeline.STAGE_RENDER, "2. Xóa sub cũ & Ghép sub mới", 0.75),
        ],
        "both": [
            (pipeline.STAGE_SEPARATE, "1. Tách nhạc", 0.18),
            (pipeline.STAGE_ASR, "2. Nghe thoại", 0.18),
            (pipeline.STAGE_DIARIZE, "3. Phân vai", 0.04),
            (pipeline.STAGE_TRANSLATE, "4. Dịch kịch bản", 0.12),
            (pipeline.STAGE_TTS, "5. Lồng tiếng", 0.16),
            (pipeline.STAGE_OCR, "6. Phụ đề OCR", 0.12),
            (pipeline.STAGE_RENDER, "7. Xuất Video", 0.20),
        ],
        "both_ocr": [
            (pipeline.STAGE_OCR, "1. Quét chữ sub (OCR)", 0.42),
            (pipeline.STAGE_TRANSLATE, "2. Dịch phụ đề", 0.20),
            (pipeline.STAGE_RENDER, "3. Xóa sub cũ & Ghép sub mới", 0.38),
        ],
        "both_ocr_dub": [
            (pipeline.STAGE_OCR, "1. Quét chữ sub (OCR)", 0.30),
            (pipeline.STAGE_TRANSLATE, "2. Dịch phụ đề", 0.14),
            (pipeline.STAGE_TTS, "3. Lồng tiếng AI", 0.26),
            (pipeline.STAGE_RENDER, "4. Xóa sub cũ & Xuất Video", 0.30),
        ],
    }

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("ProgressCard")
        self._mode = "both"
        self._steps = self.MODE_STEPS["both"]
        self._pill_labels: list[QLabel] = []
        self._start_ts: float = 0.0
        self._overall_pct: float = 0.0
        self._active: bool = False
        self._cur_stage_name: str = "Sẵn sàng"
        self._cur_stage_pct: int = 0

        self._timer = QTimer(self)
        self._timer.setInterval(1000)
        self._timer.timeout.connect(self._tick_clock)

        self._build_ui()
        self._rebuild_pills("both")

    def _build_ui(self):
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 10, 14, 10)
        lay.setSpacing(6)

        # Top row: Stage title + Overall % + Elapsed/ETA
        top = QHBoxLayout()
        self.lbl_title = QLabel("🟢 Sẵn sàng xử lý")
        self.lbl_title.setStyleSheet("font-weight: bold; font-size: 13px; color: #111827;")

        self.lbl_timer = QLabel("")
        self.lbl_timer.setStyleSheet("color: #4b5563; font-size: 12px; font-weight: 500;")

        self.lbl_pct = QLabel("0%")
        self.lbl_pct.setStyleSheet("font-weight: bold; font-size: 15px; color: #2563eb;")

        top.addWidget(self.lbl_title)
        top.addStretch(1)
        top.addWidget(self.lbl_timer)
        top.addSpacing(14)
        top.addWidget(self.lbl_pct)
        lay.addLayout(top)

        # Main progress bar (0..1000 for smooth 0.1% increments)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setValue(0)
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(8)
        lay.addWidget(self.bar)

        # Step pills row
        self.pills_layout = QHBoxLayout()
        self.pills_layout.setSpacing(6)
        lay.addLayout(self.pills_layout)

    def refresh_theme(self, mode: str | None = None):
        t = ui_theme.get_tokens(mode)
        self.lbl_title.setStyleSheet(f"font-weight: 700; color: {t['text_primary']}; font-size: 12.5px; border: none; background: transparent;")
        self.lbl_timer.setStyleSheet(f"color: {t['text_muted']}; font-size: 11.5px; font-family: 'Cascadia Mono', Consolas; border: none; background: transparent;")
        self.lbl_pct.setStyleSheet(f"font-weight: 700; font-size: 14px; color: {t['accent_tint_text']}; font-family: 'Cascadia Mono', Consolas; border: none; background: transparent;")
        for lbl in self._pill_labels:
            st = lbl.property("pill_state") or "pending"
            lbl.setStyleSheet(self._pill_style(st, mode=mode))

    def _rebuild_pills(self, mode: str):
        self._mode = mode if mode in self.MODE_STEPS else "both"
        self._steps = self.MODE_STEPS[self._mode]
        while self.pills_layout.count():
            item = self.pills_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self._pill_labels.clear()

        for _, short_label, _ in self._steps:
            lbl = QLabel(short_label)
            lbl.setAlignment(Qt.AlignCenter)
            lbl.setProperty("pill_state", "pending")
            lbl.setStyleSheet(self._pill_style("pending"))
            self.pills_layout.addWidget(lbl, 1)
            self._pill_labels.append(lbl)

    @staticmethod
    def _pill_style(state: str, mode: str | None = None) -> str:
        t = ui_theme.get_tokens(mode)
        if state == "done":
            return (
                f"background-color: {t['success_bg']}; color: {t['success_fg']}; border: 1px solid {t['success_border']}; "
                f"border-radius: 6px; padding: 3px 6px; font-size: 11px; font-weight: 700;"
            )
        if state == "active":
            return (
                f"background-color: {t['accent_tint']}; color: {t['accent_tint_text']}; border: 1px solid {t['accent_tint_border']}; "
                f"border-radius: 6px; padding: 3px 6px; font-size: 11px; font-weight: 700;"
            )
        return (
            f"background-color: {t['bg_subtle']}; color: {t['text_muted']}; border: 1px solid {t['border_subtle']}; "
            f"border-radius: 6px; padding: 3px 6px; font-size: 11px;"
        )

    def start(self, mode: str):
        self._rebuild_pills(mode)
        self._start_ts = time.time()
        self._overall_pct = 0.0
        self._active = True
        self._cur_stage_name = "Đang khởi tạo mô hình..."
        self._cur_stage_pct = 0
        self.bar.setValue(8)
        self.lbl_pct.setText("1%")
        self.lbl_title.setText("🔵 Đang khởi tạo tiến trình...")
        self.lbl_timer.setText("⏱ Đã chạy: 00:00")
        self._timer.start()

    def update_stage(self, stage: str, frac: float):
        if not self._active:
            return
        frac = float(np.clip(frac, 0.0, 1.0))
        self._cur_stage_name = stage
        self._cur_stage_pct = int(round(frac * 100))

        # Find matching step index (handle STAGE_MIX smoothly inside TTS/OCR transition)
        active_idx = -1
        cum_before = 0.0
        active_weight = 0.0
        for idx, (s_key, _, weight) in enumerate(self._steps):
            if s_key == stage:
                active_idx = idx
                active_weight = weight
                break
            cum_before += weight

        if stage == pipeline.STAGE_MIX and active_idx == -1:
            # Map quick mix step right after TTS
            for idx, (s_key, _, weight) in enumerate(self._steps):
                cum_before += weight
                if s_key == pipeline.STAGE_TTS:
                    active_idx = idx
                    active_weight = 0.0
                    break

        if active_idx >= 0:
            computed = (cum_before + active_weight * frac) * 100.0
            # Strictly monotonic so bar NEVER jumps backward!
            self._overall_pct = max(self._overall_pct, min(99.4, computed))
            for idx, lbl in enumerate(self._pill_labels):
                base_txt = self._steps[idx][1]
                if idx < active_idx:
                    lbl.setText(f"✓ {base_txt.split('. ', 1)[-1]}")
                    lbl.setProperty("pill_state", "done")
                    lbl.setStyleSheet(self._pill_style("done"))
                elif idx == active_idx:
                    lbl.setText(f"● {base_txt} ({self._cur_stage_pct}%)")
                    lbl.setProperty("pill_state", "active")
                    lbl.setStyleSheet(self._pill_style("active"))
                else:
                    lbl.setText(base_txt)
                    lbl.setProperty("pill_state", "pending")
                    lbl.setStyleSheet(self._pill_style("pending"))

        self.bar.setValue(int(round(self._overall_pct * 10)))
        self.lbl_pct.setText(f"{int(round(self._overall_pct))}%")
        self.lbl_title.setText(f"🔵 Đang thực hiện: {stage} ({self._cur_stage_pct}%)")
        self._tick_clock()

    def _tick_clock(self):
        if not self._active:
            return
        elapsed = max(0.0, time.time() - self._start_ts)
        if self._overall_pct >= 6.0 and elapsed >= 3.0:
            rem = elapsed * (100.0 - self._overall_pct) / max(1.0, self._overall_pct)
            self.lbl_timer.setText(f"⏱ Đã chạy: {_fmt_mmss(elapsed)}  ·  Ước tính còn: ~{_fmt_mmss(rem)}")
        else:
            self.lbl_timer.setText(f"⏱ Đã chạy: {_fmt_mmss(elapsed)}  ·  Đang tính thời gian...")

    def finish(self, cancelled: bool = False):
        self._active = False
        self._timer.stop()
        elapsed = max(0.0, time.time() - self._start_ts) if self._start_ts else 0.0
        if cancelled:
            self.lbl_title.setText("⏹ Đã dừng tác vụ")
            self.lbl_timer.setText(f"⏱ Thời gian: {_fmt_mmss(elapsed)}")
            return
        self._overall_pct = 100.0
        self.bar.setValue(1000)
        self.lbl_pct.setText("100%")
        self.lbl_title.setText("✅ Hoàn tất xử lý thành công!")
        self.lbl_timer.setText(f"⏱ Tổng thời gian: {_fmt_mmss(elapsed)}")
        for idx, lbl in enumerate(self._pill_labels):
            base_txt = self._steps[idx][1]
            lbl.setText(f"✓ {base_txt.split('. ', 1)[-1]}")
            lbl.setProperty("pill_state", "done")
            lbl.setStyleSheet(self._pill_style("done"))

    def fail(self):
        self._active = False
        self._timer.stop()
        self.lbl_title.setText("❌ Gặp lỗi trong quá trình xử lý (Xem nhật ký bên dưới)")


# =============================================================================
# PREVIEW & BATCH TABLE WIDGETS
# =============================================================================
class PreviewLabel(QLabel):
    """Interactive video frame preview with a draggable green Subtitle ROI box & multi-box orange Logo/Watermark boxes."""
    file_dropped = Signal(str)
    roi_changed = Signal(float, float, float, float)  # (left, top, right, bottom) in [0..1]
    wm_boxes_changed = Signal(list)                   # list of [x1, y1, x2, y2] in [0..1]

    _MIN_W = 0.08
    _MIN_H = 0.04
    _HANDLE_HIT = 11

    def __init__(self):
        super().__init__("🎬 Kéo thả video vào đây\nhoặc bấm '📂 Chọn Video' ở trên")
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(420, 200)
        self.setAcceptDrops(True)
        self.setMouseTracking(True)
        self.setStyleSheet(
            "QLabel { background-color: #111114; color: #a1a1aa; font-size: 13px; "
            "border: 1px solid #27272a; border-radius: 8px; }"
        )
        self._pixmap: QPixmap | None = None
        self._scaled_pixmap: QPixmap | None = None
        self._roi: list[float] = [0.02, 0.72, 0.98, 0.98]  # [left, top, right, bottom]
        self._show_roi: bool = True
        self._wm_boxes: list[list[float]] = []
        self._draw_wm_mode: bool = False
        self._wm_draft: list[float] | None = None
        self._drag_mode: str | None = None  # None | 'move' | 'draw' | 'wm_draw' | 'tl'|'tr'|'bl'|'br'|'t'|'b'|'l'|'r'
        self._drag_start_norm: tuple[float, float] = (0.0, 0.0)
        self._drag_orig_roi: list[float] = list(self._roi)

    def set_draw_wm_mode(self, enabled: bool):
        self._draw_wm_mode = bool(enabled)
        self._wm_draft = None
        self.setCursor(Qt.CrossCursor if self._draw_wm_mode else Qt.ArrowCursor)
        self.update()

    def set_wm_boxes(self, boxes: list[list[float]], emit: bool = False):
        cleaned = []
        for b in (boxes or []):
            if len(b) == 4:
                x1, y1 = float(np.clip(min(b[0], b[2]), 0.0, 0.99)), float(np.clip(min(b[1], b[3]), 0.0, 0.99))
                x2, y2 = float(np.clip(max(b[0], b[2]), x1 + 0.01, 1.0)), float(np.clip(max(b[1], b[3]), y1 + 0.01, 1.0))
                cleaned.append([round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)])
        self._wm_boxes = cleaned[:10]
        self.update()
        if emit:
            self.wm_boxes_changed.emit([list(b) for b in self._wm_boxes])

    def get_wm_boxes(self) -> list[list[float]]:
        return [list(b) for b in self._wm_boxes]

    def clear_wm_boxes(self, emit: bool = True):
        self._wm_boxes.clear()
        self._wm_draft = None
        self.update()
        if emit:
            self.wm_boxes_changed.emit([])

    def set_frame(self, bgr: np.ndarray):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888).copy()
        self._pixmap = QPixmap.fromImage(qimg)
        self._rescale()
        self.update()

    def set_roi(self, left: float, top: float, right: float, bottom: float, emit: bool = False):
        l = float(np.clip(left, 0.0, 1.0 - self._MIN_W))
        r = float(np.clip(right, l + self._MIN_W, 1.0))
        t = float(np.clip(top, 0.0, 1.0 - self._MIN_H))
        b = float(np.clip(bottom, t + self._MIN_H, 1.0))
        self._roi = [l, t, r, b]
        self.update()
        if emit:
            self.roi_changed.emit(l, t, r, b)

    def get_roi(self) -> tuple[float, float, float, float]:
        return tuple(self._roi)  # type: ignore[return-value]

    def set_show_roi(self, visible: bool):
        self._show_roi = bool(visible)
        self.update()

    def _rescale(self):
        if self._pixmap is not None:
            self._scaled_pixmap = self._pixmap.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        else:
            self._scaled_pixmap = None

    def _image_rect(self) -> QRect:
        if self._scaled_pixmap is None:
            return QRect()
        pw = self._scaled_pixmap.width()
        ph = self._scaled_pixmap.height()
        ox = (self.width() - pw) // 2
        oy = (self.height() - ph) // 2
        return QRect(ox, oy, pw, ph)

    def _roi_widget_rect(self) -> QRect:
        ir = self._image_rect()
        if ir.isNull() or ir.width() < 2 or ir.height() < 2:
            return QRect()
        l, t, r, b = self._roi
        x1 = int(round(ir.left() + l * ir.width()))
        y1 = int(round(ir.top() + t * ir.height()))
        x2 = int(round(ir.left() + r * ir.width()))
        y2 = int(round(ir.top() + b * ir.height()))
        return QRect(x1, y1, max(4, x2 - x1), max(4, y2 - y1))

    def _pos_to_norm(self, px: float, py: float) -> tuple[float, float]:
        ir = self._image_rect()
        if ir.isNull() or ir.width() <= 0 or ir.height() <= 0:
            return 0.0, 0.0
        nx = float(np.clip((px - ir.left()) / ir.width(), 0.0, 1.0))
        ny = float(np.clip((py - ir.top()) / ir.height(), 0.0, 1.0))
        return nx, ny

    def _hit_test(self, px: float, py: float) -> str | None:
        if self._scaled_pixmap is None or not self._show_roi:
            return None
        ir = self._image_rect()
        if not ir.adjusted(-12, -12, 12, 12).contains(int(px), int(py)):
            return None
        rr = self._roi_widget_rect()
        if rr.isNull():
            return None

        ht = self._HANDLE_HIT
        cx = rr.center().x()
        cy = rr.center().y()
        handles = [
            ("tl", rr.left(), rr.top()),
            ("tr", rr.right(), rr.top()),
            ("bl", rr.left(), rr.bottom()),
            ("br", rr.right(), rr.bottom()),
            ("t", cx, rr.top()),
            ("b", cx, rr.bottom()),
            ("l", rr.left(), cy),
            ("r", rr.right(), cy),
        ]
        for name, hx, hy in handles:
            if abs(px - hx) <= ht and abs(py - hy) <= ht:
                return name
        # Also allow grabbing anywhere along the 4 edges cleanly
        if rr.left() <= px <= rr.right():
            if abs(py - rr.top()) <= 7:
                return "t"
            if abs(py - rr.bottom()) <= 7:
                return "b"
        if rr.top() <= py <= rr.bottom():
            if abs(px - rr.left()) <= 7:
                return "l"
            if abs(px - rr.right()) <= 7:
                return "r"
        if rr.contains(int(px), int(py)):
            return "move"
        return "draw"

    def _cursor_for_hit(self, hit: str | None):
        if hit in ("tl", "br"):
            return Qt.SizeFDiagCursor
        if hit in ("tr", "bl"):
            return Qt.SizeBDiagCursor
        if hit in ("t", "b"):
            return Qt.SizeVerCursor
        if hit in ("l", "r"):
            return Qt.SizeHorCursor
        if hit == "move":
            return Qt.OpenHandCursor
        if hit == "draw":
            return Qt.CrossCursor
        return Qt.ArrowCursor

    def paintEvent(self, ev):
        if self._scaled_pixmap is None:
            super().paintEvent(ev)
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.fillRect(self.rect(), QColor("#111827"))

        ir = self._image_rect()
        painter.drawPixmap(ir.topLeft(), self._scaled_pixmap)

        if self._show_roi and not ir.isNull():
            rr = self._roi_widget_rect()
            # Translucent green highlight inside movable subtitle ROI
            painter.fillRect(rr, QColor(34, 197, 94, 34))

            # Crisp bright green border
            pen = QPen(QColor("#22c55e"), 2)
            painter.setPen(pen)
            painter.drawRect(rr)

            # 8 interactive white-filled resize handles (corners + edge midpoints)
            hs = 4
            cx = rr.center().x()
            cy = rr.center().y()
            pts = [
                (rr.left(), rr.top()), (rr.right(), rr.top()),
                (rr.left(), rr.bottom()), (rr.right(), rr.bottom()),
                (cx, rr.top()), (cx, rr.bottom()),
                (rr.left(), cy), (rr.right(), cy),
            ]
            painter.setBrush(QColor("#ffffff"))
            painter.setPen(QPen(QColor("#15803d"), 1.5))
            for hx, hy in pts:
                painter.drawRect(int(hx - hs), int(hy - hs), hs * 2, hs * 2)

            # Floating hint badge above (or inside top of) the ROI box
            badge_txt = "🎯 Khung quét phụ đề (Kéo di chuyển · Kéo góc co giãn)"
            painter.setFont(QFont("Segoe UI", 8, QFont.Bold))
            fm = painter.fontMetrics()
            tw = fm.horizontalAdvance(badge_txt) + 12
            th = fm.height() + 4
            bx = max(ir.left() + 4, min(rr.left(), ir.right() - tw - 4))
            by = rr.top() - th - 3 if (rr.top() - th - 3 >= ir.top() + 2) else (rr.top() + 4)
            badge_rect = QRect(bx, by, tw, th)
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(17, 24, 39, 200))
            painter.drawRoundedRect(badge_rect, 4, 4)
            painter.setPen(QColor("#86efac"))
            painter.drawText(badge_rect, Qt.AlignCenter, badge_txt)

        # Orange Multi-Box Static Logo / Watermark Removal Overlays
        if not ir.isNull() and (self._wm_boxes or self._wm_draft):
            draw_list = [(i + 1, b, False) for i, b in enumerate(self._wm_boxes)]
            if self._wm_draft is not None:
                draw_list.append((len(self._wm_boxes) + 1, self._wm_draft, True))
            for idx_wm, wb, is_draft in draw_list:
                wx1 = int(round(ir.left() + wb[0] * ir.width()))
                wy1 = int(round(ir.top() + wb[1] * ir.height()))
                wx2 = int(round(ir.left() + wb[2] * ir.width()))
                wy2 = int(round(ir.top() + wb[3] * ir.height()))
                wr = QRect(wx1, wy1, max(4, wx2 - wx1), max(4, wy2 - wy1))
                painter.fillRect(wr, QColor(249, 115, 22, 62 if is_draft else 48))
                pen_wm = QPen(QColor("#fb923c" if is_draft else "#f97316"), 2, Qt.DashLine if is_draft else Qt.SolidLine)
                painter.setPen(pen_wm)
                painter.drawRect(wr)
                lbl_wm = f"🚫 Logo #{idx_wm}"
                painter.setFont(QFont("Segoe UI", 7.5, QFont.Bold))
                fm2 = painter.fontMetrics()
                tw2 = fm2.horizontalAdvance(lbl_wm) + 8
                th2 = fm2.height() + 2
                bx2 = max(ir.left() + 2, min(wr.left(), ir.right() - tw2 - 2))
                by2 = wr.top() - th2 - 2 if (wr.top() - th2 - 2 >= ir.top() + 2) else (wr.top() + 2)
                br2 = QRect(bx2, by2, tw2, th2)
                painter.setPen(Qt.NoPen)
                painter.setBrush(QColor(154, 52, 18, 220))
                painter.drawRoundedRect(br2, 3, 3)
                painter.setPen(QColor("#ffedd5"))
                painter.drawText(br2, Qt.AlignCenter, lbl_wm)

        painter.end()

    def mousePressEvent(self, ev):
        if self._scaled_pixmap is not None:
            pos = ev.position()
            # Right-click inside any orange Logo box removes that exact box
            if ev.button() == Qt.RightButton and self._wm_boxes:
                nx, ny = self._pos_to_norm(pos.x(), pos.y())
                for i in range(len(self._wm_boxes) - 1, -1, -1):
                    b = self._wm_boxes[i]
                    if b[0] <= nx <= b[2] and b[1] <= ny <= b[3]:
                        self._wm_boxes.pop(i)
                        self.update()
                        self.wm_boxes_changed.emit([list(x) for x in self._wm_boxes])
                        ev.accept()
                        return
            if ev.button() == Qt.LeftButton and self._draw_wm_mode:
                ir = self._image_rect()
                if ir.contains(int(pos.x()), int(pos.y())):
                    self._drag_mode = "wm_draw"
                    self._drag_start_norm = self._pos_to_norm(pos.x(), pos.y())
                    sx, sy = self._drag_start_norm
                    self._wm_draft = [sx, sy, sx + 0.02, sy + 0.02]
                    ev.accept()
                    return
            if ev.button() == Qt.LeftButton and self._show_roi:
                hit = self._hit_test(pos.x(), pos.y())
                if hit is not None:
                    self._drag_mode = hit
                    self._drag_start_norm = self._pos_to_norm(pos.x(), pos.y())
                    self._drag_orig_roi = list(self._roi)
                    if hit == "move":
                        self.setCursor(Qt.ClosedHandCursor)
                    ev.accept()
                    return
        super().mousePressEvent(ev)

    def mouseMoveEvent(self, ev):
        pos = ev.position()
        if self._drag_mode is None:
            if self._draw_wm_mode:
                self.setCursor(Qt.CrossCursor)
            else:
                hit = self._hit_test(pos.x(), pos.y())
                self.setCursor(self._cursor_for_hit(hit))
            super().mouseMoveEvent(ev)
            return

        nx, ny = self._pos_to_norm(pos.x(), pos.y())
        sx, sy = self._drag_start_norm
        if self._drag_mode == "wm_draw":
            self._wm_draft = [min(sx, nx), min(sy, ny), max(sx, nx), max(sy, ny)]
            self.update()
            ev.accept()
            return

        ol, ot, or_, ob = self._drag_orig_roi
        l, t, r, b = ol, ot, or_, ob
        mode = self._drag_mode

        if mode == "move":
            dx = nx - sx
            dy = ny - sy
            bw = or_ - ol
            bh = ob - ot
            l = float(np.clip(ol + dx, 0.0, 1.0 - bw))
            t = float(np.clip(ot + dy, 0.0, 1.0 - bh))
            r = l + bw
            b = t + bh
        elif mode == "draw":
            l = min(sx, nx)
            r = max(sx, nx)
            t = min(sy, ny)
            b = max(sy, ny)
            if r - l < self._MIN_W:
                r = min(1.0, l + self._MIN_W)
                l = max(0.0, r - self._MIN_W)
            if b - t < self._MIN_H:
                b = min(1.0, t + self._MIN_H)
                t = max(0.0, b - self._MIN_H)
        else:
            if "l" in mode:
                l = float(np.clip(nx, 0.0, r - self._MIN_W))
            if "r" in mode:
                r = float(np.clip(nx, l + self._MIN_W, 1.0))
            if "t" in mode:
                t = float(np.clip(ny, 0.0, b - self._MIN_H))
            if "b" in mode:
                b = float(np.clip(ny, t + self._MIN_H, 1.0))

        self._roi = [l, t, r, b]
        self.update()
        self.roi_changed.emit(l, t, r, b)
        ev.accept()

    def mouseReleaseEvent(self, ev):
        if self._drag_mode == "wm_draw":
            if self._wm_draft is not None:
                x1, y1, x2, y2 = self._wm_draft
                if (x2 - x1) >= 0.015 and (y2 - y1) >= 0.012:
                    self._wm_boxes.append([round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)])
                    self._wm_boxes = self._wm_boxes[:10]
                    self.wm_boxes_changed.emit([list(b) for b in self._wm_boxes])
            self._wm_draft = None
            self._drag_mode = None
            self.update()
            ev.accept()
            return
        if self._drag_mode is not None:
            self._drag_mode = None
            pos = ev.position()
            self.setCursor(self._cursor_for_hit(self._hit_test(pos.x(), pos.y())))
            ev.accept()
            return
        super().mouseReleaseEvent(ev)

    def mouseDoubleClickEvent(self, ev):
        if self._scaled_pixmap is not None and self._show_roi:
            # Double-click resets ROI box smoothly to standard bottom subtitle zone
            self.set_roi(0.02, 0.72, 0.98, 0.98, emit=True)
            ev.accept()
            return
        super().mouseDoubleClickEvent(ev)

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self._rescale()
        self.update()

    def dragEnterEvent(self, ev: QDragEnterEvent):
        if ev.mimeData().hasUrls():
            for u in ev.mimeData().urls():
                if Path(u.toLocalFile()).suffix.lower() in VIDEO_EXTS:
                    ev.acceptProposedAction()
                    return

    def dropEvent(self, ev: QDropEvent):
        for u in ev.mimeData().urls():
            p = u.toLocalFile()
            if Path(p).suffix.lower() in VIDEO_EXTS:
                self.file_dropped.emit(p)
                return


class BatchTableWidget(QTableWidget):
    files_dropped = Signal(list)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setAcceptDrops(True)

    def dragEnterEvent(self, ev: QDragEnterEvent):
        if ev.mimeData().hasUrls():
            ev.acceptProposedAction()

    def dragMoveEvent(self, ev):
        if ev.mimeData().hasUrls():
            ev.acceptProposedAction()

    def dropEvent(self, ev: QDropEvent):
        from dubber import storage_optimizer
        paths = []
        for u in ev.mimeData().urls():
            p = u.toLocalFile()
            if os.path.isfile(p) and storage_optimizer.is_valid_scannable_video(p):
                paths.append(p)
            elif os.path.isdir(p):
                for root, dirs, files in os.walk(p):
                    dirs[:] = [d for d in dirs if not storage_optimizer.is_ignored_walk_dir(d)]
                    for f in files:
                        fp = str(Path(root) / f)
                        if storage_optimizer.is_valid_scannable_video(fp):
                            paths.append(fp)
        if paths:
            self.files_dropped.emit(paths)


# =============================================================================
# MAIN STUDIO WINDOW
# =============================================================================
class MainWindow(QMainWindow):
    logout_requested = Signal(str)
    ext_url_sig = Signal(str, str)  # emits optional reason message for LoginDialog
    hw_warmup_sig = Signal(object)

    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"Video Dubber Studio v{APP_VERSION} — Dịch & Lồng tiếng Video AI")
        self.setWindowIcon(_app_icon())
        saved_prefs = ui_theme.load_ui_prefs()
        init_w = max(1080, int(saved_prefs.get("win_w", 1420) or 1420))
        init_h = max(730, int(saved_prefs.get("win_h", 900) or 900))
        self.resize(init_w, init_h)
        self.setMinimumSize(1060, 720)
        if bool(saved_prefs.get("win_max", False)):
            self.setWindowState(self.windowState() | Qt.WindowMaximized)

        self.video_path: str = ""
        self.video_info: dict = {}
        self.last_output: str = ""
        self.worker: PipelineWorker | None = None
        self.batch_worker: BatchWorker | None = None
        self._global_logs: list[str] = []
        self._pending_log_lines: list[str] = []
        self._logs_dialog: video_player.SystemLogsDialog | None = None
        self._open_players: list[video_player.VideoPlayerDialog] = []
        self._sidebar_collapsed: bool = bool(saved_prefs.get("sidebar_collapsed", False))
        self._preview_worker: VoicePreviewWorker | None = None
        self._upd_worker: updater.UpdateCheckWorker | None = None
        self._verify_worker: SessionVerifyWorker | None = None
        self._pending_update_info: dict | None = None
        self._ocr_detector = None
        self._cap = None
        self._tray = None
        self._signing_out = False
        self._theme_mode = ui_theme.load_theme_mode()
        self._active_ws_idx = 0
        self._active_right_idx = 0

        self._log_flush_timer = QTimer(self)
        self._log_flush_timer.setSingleShot(True)
        self._log_flush_timer.setInterval(45)
        self._log_flush_timer.timeout.connect(self._flush_pending_logs)

        self._scrub_timer = QTimer(self)
        self._scrub_timer.setSingleShot(True)
        self._scrub_timer.setInterval(20)
        self._scrub_timer.timeout.connect(self._flush_scrub_frame)

        self._build_ui()
        if hasattr(self, "txt_log"):
            self.txt_log.setMaximumBlockCount(2500)
        if self._sidebar_collapsed:
            self._sidebar_collapsed = False
            self._toggle_sidebar_collapsed()
        self._apply_theme()
        self._setup_tray()
        self._refresh_voice_combo()
        self._sync_tts_engine_ui()
        self._sync_audio_mix_ui()
        self._sync_process_mode_ui()
        self._refresh_gemini_badge()
        prof_init = hw_profile.get_fast_ui_profile()
        self._log(f"🖥 Cấu hình tăng tốc: {prof_init.badge_text}")

        for ws_i in range(6):
            sc_ws = QShortcut(QKeySequence(f"Alt+{ws_i + 1}"), self)
            sc_ws.activated.connect(lambda idx=ws_i: self._switch_workspace(idx))

        # Warm up full PyTorch CUDA / DirectML / NVIDIA Driver verification in daemon thread AFTER window shows!
        self.hw_warmup_sig.connect(self._on_hw_warmup_done)
        QTimer.singleShot(400, self._start_hw_warmup)

        # Live Firebase account heartbeat (every 2.5 minutes) — kicks immediately if disabled on Firebase
        self._auth_timer = QTimer(self)
        self._auth_timer.setInterval(150_000)
        self._auth_timer.timeout.connect(self._run_heartbeat_check)
        self._auth_timer.start()

        # Silent startup update check + silent yt-dlp auto-update + non-destructive disk hygiene
        QTimer.singleShot(2200, lambda: self._check_updates(silent=True))
        self._ytdlp_upd_w = studio_tabs.GenericTaskWorker(
            lambda log, progress, cancelled: ext_tools.update_ytdlp_async_safe(log=log)
        )
        self._ytdlp_upd_w.log_sig.connect(self._log)
        QTimer.singleShot(4500, self._ytdlp_upd_w.start)
        QTimer.singleShot(6000, self._start_silent_storage_hygiene)

        # Gentle staggered idle pre-warming so clicking ANY of the 6 workspaces switches in <2ms!
        for delay_ms, tab_idx in ((1300, 1), (2100, 2), (2900, 4), (3700, 3)):
            QTimer.singleShot(delay_ms, lambda i=tab_idx: (not self._signing_out) and self._ensure_workspace_tab(i))

        self.ext_url_sig.connect(self._on_extension_url_received)
        self._ext_bridge = downloader.ExtensionBridgeServer(
            lambda url, cpath: self.ext_url_sig.emit(url, cpath)
        )
        self._ext_bridge.start()

    def _start_hw_warmup(self):
        if self._signing_out:
            return

        def _bg_probe():
            try:
                prof = hw_profile.get_hw_profile(force_refresh=True)
                if not self._signing_out:
                    self.hw_warmup_sig.emit(prof)
            except Exception:
                pass

        threading.Thread(target=_bg_probe, name="VD-HwWarmup", daemon=True).start()

    def _on_hw_warmup_done(self, prof):
        if self._signing_out or prof is None:
            return
        if hasattr(self, "_lbl_gpu"):
            self._lbl_gpu.setText(prof.badge_text)
        if prof.driver_outdated and prof.driver_warning:
            self._log(prof.driver_warning)
            if hasattr(self, "_drv_bar") and hasattr(self, "_lbl_drv_warn"):
                self._lbl_drv_warn.setText(prof.driver_warning)
                self._drv_bar.setVisible(True)

    # ------------------------------------------------------------------ UI Construction (Modern Left Sidebar Studio)
    def _build_ui(self):
        root = QWidget()
        self.setCentralWidget(root)
        outer = QHBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # ── 1. Sleek Dark-Slate Left Navigation Rail (232px, Collapsible to 62px!) ──
        sidebar = QFrame()
        sidebar.setObjectName("SidebarRail")
        sidebar.setFixedWidth(232)
        self._sidebar = sidebar
        sb = QVBoxLayout(sidebar)
        sb.setContentsMargins(14, 16, 14, 14)
        sb.setSpacing(6)
        self._sb_layout = sb

        brand_row = QHBoxLayout()
        brand_row.setSpacing(6)
        self._lbl_brand = QLabel("🎬 Video Dubber")
        self._lbl_brand.setFont(QFont("Segoe UI", 13, QFont.Bold))
        self._lbl_brand.setStyleSheet("color: #f8fafc; background: transparent;")
        self._lbl_ver = QLabel(f"v{APP_VERSION}")
        self._lbl_ver.setStyleSheet(
            "background: #0c2726; color: #5eead4; border: 1px solid #115e59; font-size: 10px; font-weight: bold; "
            "padding: 2px 6px; border-radius: 6px;"
        )
        self.btn_toggle_sidebar = QPushButton("◧")
        self.btn_toggle_sidebar.setFixedSize(26, 26)
        self.btn_toggle_sidebar.setCursor(Qt.PointingHandCursor)
        self.btn_toggle_sidebar.setToolTip("Thu gọn / Mở rộng thanh điều hướng trái để mở rộng 100% không gian làm việc")
        self.btn_toggle_sidebar.setStyleSheet(
            "QPushButton { background: #18181b; color: #a1a1aa; border: 1px solid #27272a; border-radius: 6px; font-size: 13px; padding: 0; }"
            "QPushButton:hover { background: #27272a; color: #ffffff; }"
        )
        self.btn_toggle_sidebar.clicked.connect(self._toggle_sidebar_collapsed)
        brand_row.addWidget(self._lbl_brand)
        brand_row.addStretch(1)
        brand_row.addWidget(self._lbl_ver)
        brand_row.addWidget(self.btn_toggle_sidebar)
        sb.addLayout(brand_row)

        self._lbl_tag = QLabel("Studio Dịch · Lồng Tiếng · Sáng Tạo AI")
        self._lbl_tag.setStyleSheet("color: #94a3b8; font-size: 11px; margin-bottom: 10px; background: transparent;")
        sb.addWidget(self._lbl_tag)

        self.workspace_stack = QStackedWidget()
        self.tab_single = QWidget()
        self.tab_downloader = None
        self.tab_content = None
        self.tab_social = None
        self.tab_batch = None
        self.batch_studio = None
        self.ed_batch_out = QLineEdit()

        self._lazy_tab_hosts: dict[int, QWidget] = {}
        for lazy_idx in (1, 2, 3, 4):
            host_w = QWidget()
            host_lay = QVBoxLayout(host_w)
            host_lay.setContentsMargins(0, 0, 0, 0)
            host_lay.setSpacing(0)
            self._lazy_tab_hosts[lazy_idx] = host_w

        self.tab_queue = encoder_queue.EncoderQueueTab(append_global_log_fn=self._log, parent=self)
        encoder_queue.register_queue_manager(self.tab_queue)
        self._queue_ws_idx = 5

        self._build_single_tab(self.tab_single)

        self.tab_queue.send_to_dubber.connect(self._receive_video_from_other_tab)
        self.tab_queue.queue_stats_changed.connect(self._on_queue_stats_changed)
        self.tab_queue.job_enqueued_toast.connect(self._on_job_enqueued_toast)

        self._nav_specs = [
            ("🎬", "🎬   Dịch && Lồng Tiếng", "Dịch & Lồng Tiếng (Alt+1)", self.tab_single),
            ("⬇", "⬇   Tải Video && Nhạc", "Tải Video & Nhạc Đa Nền Tảng (Alt+2)", self._lazy_tab_hosts[1]),
            ("✨", "✨   Kho Công Cụ AI", "Kho Công Cụ AI — Tóm Tắt Phim, Xưởng Review, Shorts (Alt+3)", self._lazy_tab_hosts[2]),
            ("🌐", "🌐   Đa Kênh && Xu Hướng", "Đa Kênh & Xu Hướng (Alt+4)", self._lazy_tab_hosts[3]),
            ("📺", "📺   Quét Kênh && Hàng Loạt", "Quét Kênh Theo Dõi & Xử Lý Hàng Loạt (Alt+5)", self._lazy_tab_hosts[4]),
            ("🎞", "🎞   Hàng Chờ (0)", "Hàng Chờ Xử Lý Trung Tâm — Tạm dừng / Tiếp tục / Quản lý tác vụ (Alt+6)", self.tab_queue),
        ]
        self._nav_buttons: list[QPushButton] = []
        self._nav_sec_lbls: list[QLabel] = []
        section_headers = {0: "SẢN XUẤT & AI", 3: "KÊNH & HÀNG CHỜ"}
        for idx, (_icon, nav_title, nav_tip, page_w) in enumerate(self._nav_specs):
            if idx in section_headers:
                if idx > 0:
                    sb.addSpacing(4)
                sec_l = QLabel(section_headers[idx])
                sec_l.setStyleSheet(
                    "color: #52525b; font-size: 10px; font-weight: 800; letter-spacing: 0.8px; "
                    "padding: 2px 6px 1px 6px; background: transparent; border: none;"
                )
                sb.addWidget(sec_l)
                self._nav_sec_lbls.append(sec_l)
            self.workspace_stack.addWidget(page_w)
            btn = QPushButton(nav_title)
            btn.setToolTip(nav_tip)
            btn.setCursor(Qt.PointingHandCursor)
            btn.setMinimumHeight(40)
            btn.clicked.connect(lambda _=False, i=idx: self._switch_workspace(i))
            sb.addWidget(btn)
            self._nav_buttons.append(btn)

        sb.addStretch(1)

        # Sidebar Footer: GPU Badge + Theme Toggle + Logs + Gemini Key + Update + Account
        prof = hw_profile.get_fast_ui_profile()
        self._lbl_gpu = QLabel(prof.badge_text)
        self._lbl_gpu.setWordWrap(True)
        self._lbl_gpu.setStyleSheet(
            "background: #18181b; color: #5eead4; border: 1px solid #27272a; "
            "border-radius: 8px; padding: 7px 9px; font-size: 11px; font-weight: 600;"
        )
        sb.addWidget(self._lbl_gpu)

        theme_log_row = QHBoxLayout()
        theme_log_row.setSpacing(6)
        self.btn_theme_toggle = QPushButton("🌙 Tối")
        self.btn_theme_toggle.setCursor(Qt.PointingHandCursor)
        self.btn_theme_toggle.setMinimumHeight(34)
        self.btn_theme_toggle.setToolTip("Chuyển đổi nhanh giữa Giao diện Sáng và Giao diện Tối Studio (tự động lưu)")
        self.btn_theme_toggle.setStyleSheet(
            "QPushButton { background: #18181b; color: #e4e4e7; border: 1px solid #27272a; padding: 5px 8px; border-radius: 7px; font-weight: 600; font-size: 12px; }"
            "QPushButton:hover { background: #27272a; color: #ffffff; }"
        )
        self.btn_theme_toggle.clicked.connect(self._toggle_theme_mode)

        self.btn_sys_logs = QPushButton("📜 Logs")
        self.btn_sys_logs.setCursor(Qt.PointingHandCursor)
        self.btn_sys_logs.setMinimumHeight(34)
        self.btn_sys_logs.setToolTip("Mở hộp thoại Nhật ký hoạt động hệ thống (có nút Sao chép & Xóa log)")
        self.btn_sys_logs.setStyleSheet(
            "QPushButton { background: #18181b; color: #d4d4d8; border: 1px solid #27272a; padding: 5px 8px; border-radius: 7px; font-weight: 600; font-size: 12px; }"
            "QPushButton:hover { background: #27272a; color: #ffffff; }"
        )
        self.btn_sys_logs.clicked.connect(self._open_system_logs_dialog)

        theme_log_row.addWidget(self.btn_theme_toggle, 1)
        theme_log_row.addWidget(self.btn_sys_logs)
        sb.addLayout(theme_log_row)

        self.btn_gemini_key = QPushButton("🔑 Gemini API")
        self.btn_gemini_key.setCursor(Qt.PointingHandCursor)
        self.btn_gemini_key.setMinimumHeight(34)
        self.btn_gemini_key.setToolTip("Nhập hoặc quản lý khóa Gemini API lưu riêng theo tài khoản")
        self.btn_gemini_key.clicked.connect(self._open_gemini_key_dialog)
        sb.addWidget(self.btn_gemini_key)

        self.btn_clean_disk = QPushButton("🧹 Dọn rác & Tối ưu ổ")
        self.btn_clean_disk.setCursor(Qt.PointingHandCursor)
        self.btn_clean_disk.setMinimumHeight(34)
        self.btn_clean_disk.setToolTip(
            "Dọn sạch tệp rác tạm, tệp tải dở (.part), thư mục rỗng, bản tải trùng và cô lập thư mục nháp giúp ổ đĩa nhẹ & mở siêu mượt"
        )
        self.btn_clean_disk.setStyleSheet(
            "QPushButton { background: #18181b; color: #5eead4; border: 1px solid #115e59; padding: 5px 10px; border-radius: 7px; font-weight: 700; font-size: 12px; }"
            "QPushButton:hover { background: #134e4a; color: #ffffff; }"
        )
        self.btn_clean_disk.clicked.connect(self._open_storage_optimizer_dialog)
        sb.addWidget(self.btn_clean_disk)

        self.btn_check_upd = QPushButton("🔄 Kiểm tra cập nhật")
        self.btn_check_upd.setCursor(Qt.PointingHandCursor)
        self.btn_check_upd.setMinimumHeight(34)
        self.btn_check_upd.setStyleSheet(
            "QPushButton { background: #18181b; color: #d4d4d8; border: 1px solid #27272a; padding: 5px 10px; border-radius: 7px; font-weight: 600; font-size: 12px; }"
            "QPushButton:hover { background: #27272a; color: #ffffff; }"
        )
        self.btn_check_upd.clicked.connect(lambda: self._check_updates(silent=False))
        sb.addWidget(self.btn_check_upd)

        acc_card = QFrame()
        self._acc_card = acc_card
        acc_card.setStyleSheet("QFrame { background: #18181b; border: 1px solid #27272a; border-radius: 8px; }")
        ac_v = QVBoxLayout(acc_card)
        ac_v.setContentsMargins(10, 8, 10, 8)
        ac_v.setSpacing(5)
        u = auth.get_current_user()
        email_txt = u.get("email", "Chưa xác thực") if u else "Chưa xác thực"
        self.lbl_user_badge = QLabel(f"👤 {email_txt}")
        self.lbl_user_badge.setWordWrap(True)
        self.lbl_user_badge.setStyleSheet("color: #e2e8f0; font-size: 11px; font-weight: 600; border: none;")
        btn_logout = QPushButton("🚪 Đăng xuất tài khoản")
        btn_logout.setCursor(Qt.PointingHandCursor)
        btn_logout.setStyleSheet(
            "QPushButton { background: #450a0a; color: #fca5a5; border: 1px solid #7f1d1d; padding: 4px 8px; border-radius: 6px; font-weight: 600; font-size: 11px; }"
            "QPushButton:hover { background: #7f1d1d; color: #ffffff; }"
        )
        btn_logout.clicked.connect(self._logout_clicked)
        ac_v.addWidget(self.lbl_user_badge)
        ac_v.addWidget(btn_logout)
        sb.addWidget(acc_card)

        outer.addWidget(sidebar)

        # ── 2. Right Main Content Container ─────────────────────────────
        right_panel = QWidget()
        main_layout = QVBoxLayout(right_panel)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        self._drv_bar = QFrame()
        self._drv_bar.setStyleSheet("QFrame { background-color: #fff7ed; border-bottom: 1.5px solid #fb923c; }")
        d_lay = QHBoxLayout(self._drv_bar)
        d_lay.setContentsMargins(16, 8, 16, 8)
        self._lbl_drv_warn = QLabel(prof.driver_warning or "")
        self._lbl_drv_warn.setWordWrap(True)
        self._lbl_drv_warn.setStyleSheet("color: #9a3412; font-weight: bold; font-size: 12px; border: none;")
        btn_dl_drv = QPushButton("🌐 Tải NVIDIA Driver mới nhất")
        btn_dl_drv.setCursor(Qt.PointingHandCursor)
        btn_dl_drv.setStyleSheet(
            "QPushButton { background: #ea580c; color: white; font-weight: bold; padding: 6px 12px; border-radius: 6px; border: none; }"
        )
        btn_dl_drv.clicked.connect(self._open_nvidia_driver_page)
        d_lay.addWidget(self._lbl_drv_warn, 1)
        d_lay.addWidget(btn_dl_drv)
        self._drv_bar.setVisible(bool(prof.driver_outdated and prof.driver_warning))
        main_layout.addWidget(self._drv_bar)

        # Non-blocking Adobe Media Encoder Queue Toast Strip (appears when tasks are pushed to Queue)
        self._queue_banner = QFrame()
        self._queue_banner.setVisible(False)
        self._queue_banner.setStyleSheet(
            "QFrame { background-color: #0f172a; border-bottom: 1.5px solid #0d9488; }"
        )
        qb_lay = QHBoxLayout(self._queue_banner)
        qb_lay.setContentsMargins(16, 7, 16, 7)
        qb_lay.setSpacing(10)
        self._lbl_queue_banner = QLabel("🎞 Đã đẩy tác vụ vào Hàng Chờ Trung Tâm.")
        self._lbl_queue_banner.setWordWrap(True)
        self._lbl_queue_banner.setStyleSheet("color: #f1f5f9; font-weight: 600; font-size: 12px; border: none; background: transparent;")
        self.btn_banner_run = QPushButton("▶ Bắt đầu Hàng Chờ ngay")
        self.btn_banner_run.setCursor(Qt.PointingHandCursor)
        self.btn_banner_run.setStyleSheet(
            "QPushButton { background: #059669; color: #ffffff; font-weight: 700; font-size: 12px; "
            "padding: 5px 14px; border-radius: 6px; border: none; }"
            "QPushButton:hover { background: #047857; }"
        )
        self.btn_banner_run.clicked.connect(self._start_queue_from_banner)
        self.btn_banner_open = QPushButton("🎞 Mở tab Hàng Chờ")
        self.btn_banner_open.setCursor(Qt.PointingHandCursor)
        self.btn_banner_open.setStyleSheet(
            "QPushButton { background: #0d9488; color: #ffffff; font-weight: 700; font-size: 12px; "
            "padding: 5px 14px; border-radius: 6px; border: none; }"
            "QPushButton:hover { background: #0f766e; }"
        )
        self.btn_banner_open.clicked.connect(lambda: self._switch_workspace(self._queue_ws_idx))
        btn_banner_close = QPushButton("✕")
        btn_banner_close.setFixedSize(26, 26)
        btn_banner_close.setCursor(Qt.PointingHandCursor)
        btn_banner_close.setStyleSheet(
            "QPushButton { background: transparent; color: #94a3b8; font-weight: bold; border: none; }"
            "QPushButton:hover { color: #ffffff; }"
        )
        btn_banner_close.clicked.connect(lambda: self._queue_banner.setVisible(False))
        qb_lay.addWidget(self._lbl_queue_banner, 1)
        qb_lay.addWidget(self.btn_banner_run)
        qb_lay.addWidget(self.btn_banner_open)
        qb_lay.addWidget(btn_banner_close)
        main_layout.addWidget(self._queue_banner)

        main_layout.addWidget(self.workspace_stack, 1)
        outer.addWidget(right_panel, 1)

        self._status_bar = QStatusBar()
        self.setStatusBar(self._status_bar)
        self._status_bar.showMessage(
            f"Video Dubber Studio v{APP_VERSION}  ·  Mã máy: {auth.get_short_machine_id()}  ·  Bảo mật phiên: Windows DPAPI"
        )
        self._build_menu()
        self._switch_workspace(0)

    def _ensure_workspace_tab(self, idx: int):
        """Mount secondary Studio tabs cleanly with suppressed intermediate repaints so tab switching is instant!"""
        mode = getattr(self, "_theme_mode", "light")
        if idx == 1 and self.tab_downloader is None:
            host = self._lazy_tab_hosts[1]
            host.setUpdatesEnabled(False)
            try:
                self.tab_downloader = studio_tabs.DownloaderTab(self)
                self.tab_downloader.send_to_dubber.connect(self._receive_video_from_other_tab)
                self.tab_downloader.apply_theme(mode)
                host.layout().addWidget(self.tab_downloader)
            finally:
                host.setUpdatesEnabled(True)
        elif idx == 2 and self.tab_content is None:
            host = self._lazy_tab_hosts[2]
            host.setUpdatesEnabled(False)
            try:
                self.tab_content = studio_tabs.ContentStudioTab(self._get_current_ai_prefs, self)
                self.tab_content.apply_theme(mode)
                host.layout().addWidget(self.tab_content)
            finally:
                host.setUpdatesEnabled(True)
        elif idx == 3 and self.tab_social is None:
            host = self._lazy_tab_hosts[3]
            host.setUpdatesEnabled(False)
            try:
                self.tab_social = studio_tabs.SocialEcosystemTab(self)
                self.tab_social.send_to_dubber.connect(self._receive_video_from_other_tab)
                self.tab_social.enqueue_download_urls.connect(self._enqueue_urls_from_trending)
                self.tab_social.apply_theme(mode)
                host.layout().addWidget(self.tab_social)
            finally:
                host.setUpdatesEnabled(True)
        elif idx == 4 and self.tab_batch is None:
            from dubber import batch_studio
            host = self._lazy_tab_hosts[4]
            host.setUpdatesEnabled(False)
            try:
                self.tab_batch = batch_studio.BatchStudioTab(
                    get_settings_fn=self._collect_settings,
                    append_global_log_fn=self._log,
                    open_logs_dialog_fn=self._open_system_logs_dialog,
                    parent=self,
                )
                self.batch_studio = self.tab_batch
                self.ed_batch_out = self.batch_studio.ed_batch_out
                self.tab_batch.send_to_dubber.connect(self._receive_video_from_other_tab)
                if hasattr(self.tab_batch, "send_to_recap"):
                    self.tab_batch.send_to_recap.connect(self._receive_video_for_recap)
                self.batch_studio.apply_theme(mode)
                host.layout().addWidget(self.tab_batch)
            finally:
                host.setUpdatesEnabled(True)

    def _receive_video_for_recap(self, path_or_url: str):
        self._switch_workspace(2)
        if self.tab_content is not None:
            self.tab_content._open_tool_page(2, "🎞  Tóm Tắt Phim & Chia Tập AI")
            self.tab_content.ed_rc_src.setText(str(path_or_url))

    def _switch_workspace(self, idx: int):
        self._ensure_workspace_tab(idx)
        self._active_ws_idx = idx
        self.workspace_stack.setCurrentIndex(idx)
        if idx == getattr(self, "_queue_ws_idx", 5) and hasattr(self, "_queue_banner"):
            self._queue_banner.setVisible(False)
        collapsed = getattr(self, "_sidebar_collapsed", False)
        align_css = "text-align: center; padding: 0px;" if collapsed else "text-align: left; padding-left: 14px;"
        for i, b in enumerate(self._nav_buttons):
            if i == idx:
                b.setStyleSheet(
                    f"QPushButton {{ background: #0d9488; color: #ffffff; border: none; border-radius: 8px; "
                    f"{align_css} font-weight: 700; font-size: 13px; }}"
                )
            else:
                b.setStyleSheet(
                    f"QPushButton {{ background: transparent; color: #a1a1aa; border: none; border-radius: 8px; "
                    f"{align_css} font-weight: 600; font-size: 13px; }}"
                    "QPushButton:hover { background: #18181b; color: #f4f4f5; }"
                )

    def _toggle_sidebar_collapsed(self):
        self._sidebar_collapsed = not getattr(self, "_sidebar_collapsed", False)
        c = self._sidebar_collapsed
        self._sidebar.setFixedWidth(60 if c else 232)
        self._sb_layout.setContentsMargins(8 if c else 14, 16, 8 if c else 14, 14)
        self._lbl_brand.setVisible(not c)
        self._lbl_ver.setVisible(not c)
        self._lbl_tag.setVisible(not c)
        for sec_l in getattr(self, "_nav_sec_lbls", []):
            sec_l.setVisible(not c)
        self._lbl_gpu.setVisible(not c)
        self.btn_sys_logs.setVisible(not c)
        self.btn_gemini_key.setVisible(not c)
        if hasattr(self, "btn_clean_disk"):
            self.btn_clean_disk.setVisible(not c)
        self.btn_check_upd.setVisible(not c)
        self._acc_card.setVisible(not c)
        self.btn_toggle_sidebar.setText("◨" if c else "◧")
        mode = getattr(self, "_theme_mode", "light")
        self.btn_theme_toggle.setText(
            ("☀" if mode == "dark" else "🌙") if c else ("☀ Sáng" if mode == "dark" else "🌙 Tối")
        )
        for btn, (icon, full_title, _tip, _pg) in zip(self._nav_buttons, self._nav_specs):
            btn.setText(icon if c else full_title)
        self._switch_workspace(getattr(self, "_active_ws_idx", 0))

    def _start_queue_from_banner(self):
        self.tab_queue.start_or_resume_queue()
        self._queue_banner.setVisible(False)

    def _on_queue_stats_changed(self, active_plus_wait: int, running_n: int, q_state: str):
        q_idx = getattr(self, "_queue_ws_idx", 5)
        if q_idx >= len(self._nav_buttons):
            return
        icon = "⏸" if q_state == "paused" else ("▶" if running_n > 0 else "🎞")
        full_lbl = f"{icon}   Hàng Chờ ({active_plus_wait})"
        short_lbl = f"{icon}{active_plus_wait}" if active_plus_wait > 0 else icon
        old_spec = self._nav_specs[q_idx]
        self._nav_specs[q_idx] = (short_lbl, full_lbl, old_spec[2], old_spec[3])
        c = getattr(self, "_sidebar_collapsed", False)
        self._nav_buttons[q_idx].setText(short_lbl if c else full_lbl)
        if hasattr(self, "btn_cancel"):
            self.btn_cancel.setText(f"{icon} Hàng Chờ ({active_plus_wait})")

    def _on_job_enqueued_toast(self, job_title: str, waiting_n: int, is_running_now: bool):
        if is_running_now:
            self._lbl_queue_banner.setText(
                f"▶ Đã thêm '{job_title[:68]}' vào Hàng Chờ đang chạy (Tổng chờ & chạy: {waiting_n} mục)."
            )
            self.btn_banner_run.setVisible(False)
        else:
            self._lbl_queue_banner.setText(
                f"🎞 Đã đẩy '{job_title[:65]}' vào Hàng Chờ ({waiting_n} mục chờ) — Bấm Bắt đầu hoặc mở tab Hàng Chờ để quản lý!"
            )
            self.btn_banner_run.setVisible(True)
        if getattr(self, "_active_ws_idx", 0) != getattr(self, "_queue_ws_idx", 5):
            self._queue_banner.setVisible(True)

    def _open_system_logs_dialog(self):
        if self._logs_dialog is None or not self._logs_dialog.isVisible():
            self._logs_dialog = video_player.SystemLogsDialog(
                get_logs_fn=lambda: "\n".join(self._global_logs[-2000:]),
                clear_logs_fn=self._clear_global_logs,
                parent=self,
                theme_mode=getattr(self, "_theme_mode", "light"),
            )
            self._logs_dialog.show()
        else:
            self._logs_dialog.refresh_text()
            self._logs_dialog.raise_()
            self._logs_dialog.activateWindow()

    def _clear_global_logs(self):
        self._global_logs.clear()
        self.txt_log.clear()

    def _play_output_video(self):
        target = self.last_output or self.ed_output.text().strip()
        if not target or not os.path.isfile(target):
            QMessageBox.information(self, "Chưa có video thành phẩm", "Chưa tìm thấy tệp video kết quả để phát xem trước.")
            return
        dlg = video_player.VideoPlayerDialog(target, parent=self, theme_mode=getattr(self, "_theme_mode", "light"))
        self._open_players = [p for p in self._open_players if p.isVisible()]
        self._open_players.append(dlg)
        dlg.show()

    def _build_menu(self):
        mb = self.menuBar()

        m_file = mb.addMenu("&Tệp")
        a_open = m_file.addAction("📂 Mở video...")
        a_open.setShortcut("Ctrl+O")
        a_open.triggered.connect(self._browse_video)

        a_batch = m_file.addAction("➕ Thêm nhiều video vào danh sách Batch...")
        a_batch.triggered.connect(self._batch_add_files)

        a_save = m_file.addAction("💾 Lưu bản dịch hiện tại")
        a_save.setShortcut("Ctrl+S")
        a_save.triggered.connect(self._save_edits)

        a_clean = m_file.addAction("🧹 Dọn Rác Hệ Thống & Tối Ưu Thư Mục Dự Án...")
        a_clean.setShortcut("Ctrl+Shift+D")
        a_clean.triggered.connect(self._open_storage_optimizer_dialog)

        m_file.addSeparator()
        a_quit = m_file.addAction("Thoát ứng dụng")
        a_quit.setShortcut("Ctrl+Q")
        a_quit.triggered.connect(self.close)

        m_acc = mb.addMenu("Tài khoản && Cập nhật")
        a_gem = m_acc.addAction("🔑 Cấu hình khóa Gemini API (Lưu theo tài khoản)...")
        a_gem.triggered.connect(self._open_gemini_key_dialog)

        a_mid = m_acc.addAction(f"📋 Sao chép Mã máy ({auth.get_short_machine_id()})")
        a_mid.triggered.connect(self._copy_machine_id)

        a_upd = m_acc.addAction("🔄 Kiểm tra bản cập nhật mới...")
        a_upd.triggered.connect(lambda: self._check_updates(silent=False))

        m_acc.addSeparator()
        a_out = m_acc.addAction("🚪 Đăng xuất tài khoản")
        a_out.triggered.connect(self._logout_clicked)

        m_help = mb.addMenu("&Trợ giúp")
        a_about = m_help.addAction(f"ℹ️ Giới thiệu Video Dubber Studio v{APP_VERSION}")
        a_about.triggered.connect(self._show_about)

    # ------------------------------------------------------------------ Tab 1: Single Video Studio (v3.3 Clean UX)
    def _build_single_tab(self, parent: QWidget):
        layout = QVBoxLayout(parent)
        layout.setContentsMargins(14, 12, 14, 10)
        layout.setSpacing(10)

        # ── 1. Sleek Single-Focus Input Header Card ─────────────────────
        hdr_card = QFrame()
        hdr_card.setObjectName("HeaderBar")
        file_bar = QHBoxLayout(hdr_card)
        file_bar.setContentsMargins(12, 9, 12, 9)
        file_bar.setSpacing(8)

        self.btn_browse_vid = QPushButton("📂 Chọn Video")
        self.btn_browse_vid.setCursor(Qt.PointingHandCursor)
        self.btn_browse_vid.setMinimumHeight(36)
        self.btn_browse_vid.clicked.connect(self._browse_video)
        btn_browse = self.btn_browse_vid

        self.ed_input = QLineEdit()
        self.ed_input.setMinimumHeight(36)
        self.ed_input.setPlaceholderText("Kéo thả tệp video vào đây (.mp4, .mkv...) hoặc dán trực tiếp Link YouTube / TikTok / Douyin / Bilibili rồi nhấn Enter...")
        self.ed_input.returnPressed.connect(self._on_input_url_entered)

        btn_load_link = QPushButton("🌐 Tải Link")
        btn_load_link.setMinimumHeight(36)
        btn_load_link.setCursor(Qt.PointingHandCursor)
        btn_load_link.setToolTip("Tải trực tiếp liên kết video đang dán ở ô bên cạnh vào bàn dựng")
        btn_load_link.clicked.connect(self._on_input_url_entered)

        self.btn_out_dir = QPushButton("📁 Nơi lưu")
        self.btn_out_dir.setMinimumHeight(36)
        self.btn_out_dir.setCursor(Qt.PointingHandCursor)
        self.btn_out_dir.setToolTip("Mặc định lưu ngay cạnh tệp video gốc. Bấm để đổi tên hoặc thư mục xuất ra.")
        self.btn_out_dir.clicked.connect(self._browse_output)

        file_bar.addWidget(btn_browse)
        file_bar.addWidget(self.ed_input, 1)
        file_bar.addWidget(btn_load_link)
        file_bar.addWidget(self.btn_out_dir)
        layout.addWidget(hdr_card)

        # ── 2. Balanced Two-Column Studio Workspace ─────────────────────
        splitter = QSplitter(Qt.Horizontal)
        splitter.setHandleWidth(10)
        layout.addWidget(splitter, 1)

        # ==================== LEFT COLUMN: Video Canvas + Essential Controls ====================
        left_w = QWidget()
        left_layout = QVBoxLayout(left_w)
        left_layout.setContentsMargins(0, 0, 4, 0)
        left_layout.setSpacing(10)

        prev_card = QFrame()
        prev_card.setObjectName("StudioCard")
        prev_v = QVBoxLayout(prev_card)
        prev_v.setContentsMargins(14, 10, 14, 10)
        prev_v.setSpacing(7)

        prev_hdr = QHBoxLayout()
        prev_hdr.setSpacing(6)
        self.lbl_prev_t = QLabel("🎬 Khung hình & Vùng phụ đề")
        self.lbl_roi_info = QLabel("🎯 X 2→98% · Y 72→98%")
        self.btn_reset_roi = QPushButton("↺ Khung chuẩn")
        self.btn_reset_roi.setToolTip("Đặt lại khung quét phụ đề về vùng mặc định bên dưới (hoặc nhấp đúp lên video)")
        self.btn_reset_roi.setMinimumHeight(26)
        self.btn_reset_roi.clicked.connect(self._reset_roi_box)

        self.btn_test_blur = QPushButton("🔍 Thử xóa sub")
        self.btn_test_blur.setEnabled(False)
        self.btn_test_blur.setMinimumHeight(26)
        self.btn_test_blur.setToolTip("Xem thử kết quả xóa phụ đề cũ ngay tại khung hình đang dừng")
        self.btn_test_blur.clicked.connect(self._preview_blur_frame)

        prev_hdr.addWidget(self.lbl_prev_t)
        prev_hdr.addStretch(1)
        prev_hdr.addWidget(self.lbl_roi_info)
        prev_hdr.addWidget(self.btn_reset_roi)
        prev_hdr.addWidget(self.btn_test_blur)
        prev_v.addLayout(prev_hdr)

        self.preview = PreviewLabel()
        self.preview.file_dropped.connect(self._load_video)
        self.preview.roi_changed.connect(self._on_preview_roi_changed)
        self.preview.wm_boxes_changed.connect(self._on_wm_boxes_changed)
        prev_v.addWidget(self.preview, 1)

        # Compact Logo / Watermark Removal Toolbar (Orange Multi-Box + Auto-Detect + Moving WM + 3-Tier Eraser)
        wm_bar = QHBoxLayout()
        wm_bar.setContentsMargins(0, 0, 0, 0)
        wm_bar.setSpacing(5)

        self.btn_draw_wm = QPushButton("🚫 Vẽ xóa Logo")
        self.btn_draw_wm.setCheckable(True)
        self.btn_draw_wm.setMinimumHeight(25)
        self.btn_draw_wm.setCursor(Qt.PointingHandCursor)
        self.btn_draw_wm.setToolTip("Bật để kéo vẽ nhiều khung màu cam xóa Logo góc (chuột phải lên khung cam để xóa riêng khung đó)")
        self.btn_draw_wm.toggled.connect(self._toggle_draw_wm_mode)

        self.btn_auto_wm = QPushButton("🔍 Tự dò Logo")
        self.btn_auto_wm.setMinimumHeight(25)
        self.btn_auto_wm.setCursor(Qt.PointingHandCursor)
        self.btn_auto_wm.setToolTip("Tự động quét video phát hiện các Logo tĩnh ở 4 góc và vẽ sẵn khung xóa")
        self.btn_auto_wm.clicked.connect(self._auto_detect_static_logos)

        self.btn_clear_wm = QPushButton("✕ Xoá (0)")
        self.btn_clear_wm.setMinimumHeight(25)
        self.btn_clear_wm.setVisible(False)
        self.btn_clear_wm.setToolTip("Xóa sạch toàn bộ các khung xóa Logo màu cam")
        self.btn_clear_wm.clicked.connect(lambda: self.preview.clear_wm_boxes(emit=True))

        self.chk_wm_moving = QCheckBox("🔄 Bám WM chạy")
        self.chk_wm_moving.setToolTip("Tự bám & xóa Watermark nhảy góc / chạy ngang (ID TikTok, Douyin, Kuaishou, Bilibili...)")

        self.cb_wm_method = QComboBox()
        self.cb_wm_method.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.cb_wm_method.setMinimumContentsLength(8)
        self.cb_wm_method.setMinimumHeight(25)
        self.cb_wm_method.addItem("✨ Telea (Sạch)", "telea")
        self.cb_wm_method.addItem("⚡ Delogo (Nhanh)", "delogo")
        self.cb_wm_method.addItem("🧠 AI LaMa (Siêu sạch)", "lama_ai")
        self.cb_wm_method.setToolTip(
            "Chọn thuật toán xóa Logo & Watermark:\n"
            "• Telea: Inpaint sạch chi tiết, nhanh, 0 MB VRAM\n"
            "• Delogo: Nội suy biên siêu tốc (tốt cho logo bán trong suốt ở góc)\n"
            "• AI LaMa Patch (ONNX): Tái tạo vân nền bằng AI siêu sạch (tự tải 198MB lần đầu, chạy mượt GTX 1060 3GB)"
        )

        wm_bar.addWidget(self.btn_draw_wm)
        wm_bar.addWidget(self.btn_auto_wm)
        wm_bar.addWidget(self.btn_clear_wm)
        wm_bar.addWidget(self.chk_wm_moving)
        wm_bar.addWidget(self.cb_wm_method, 1)
        prev_v.addLayout(wm_bar)

        # Full-Width Video Timeline Scrub Bar (Zero Squishing!)
        scrub_row = QHBoxLayout()
        scrub_row.setContentsMargins(0, 2, 0, 2)
        scrub_row.setSpacing(10)
        self.lbl_time = QLabel("00:00 / 00:00")
        self.lbl_time.setFixedHeight(22)
        self.slider_time = QSlider(Qt.Horizontal)
        self.slider_time.setFixedHeight(22)
        self.slider_time.setRange(0, 1000)
        self.slider_time.setEnabled(False)
        self.slider_time.valueChanged.connect(self._on_scrub)

        scrub_row.addWidget(self.lbl_time)
        scrub_row.addWidget(self.slider_time, 1)
        prev_v.addLayout(scrub_row)

        self.lbl_meta = QLabel("Chưa nạp video — Kéo thả video vào khung xem trước hoặc bấm '📂 Chọn Video'")
        prev_v.addWidget(self.lbl_meta)
        left_layout.addWidget(prev_card, 5)

        quick_card = QFrame()
        quick_card.setObjectName("StudioCard")
        self._build_quick_settings(quick_card)
        left_layout.addWidget(quick_card, 0)

        self._adv_dialog = QDialog(self)
        self._adv_dialog.setWindowTitle("🎛 Cài Đặt Chuyên Sâu, Bộ Não AI Offline & Đóng Khung Re-up")
        self._adv_dialog.resize(740, 480)
        adv_dlg_v = QVBoxLayout(self._adv_dialog)
        adv_inner = QWidget()
        self._build_advanced_settings(adv_inner)
        adv_dlg_v.addWidget(adv_inner, 1)
        adv_btn_r = QHBoxLayout()
        adv_btn_r.addStretch(1)
        self.btn_close_adv = QPushButton("✅ Xong — Áp dụng thiết lập")
        self.btn_close_adv.setCursor(Qt.PointingHandCursor)
        self.btn_close_adv.clicked.connect(self._adv_dialog.accept)
        adv_btn_r.addWidget(self.btn_close_adv)
        adv_dlg_v.addLayout(adv_btn_r)

        splitter.addWidget(left_w)

        # ==================== RIGHT COLUMN: Segmented Script Table | System Log ====================
        right_card = QFrame()
        right_card.setObjectName("StudioCard")
        right_layout = QVBoxLayout(right_card)
        right_layout.setContentsMargins(14, 10, 14, 12)
        right_layout.setSpacing(8)

        # Sleek Segmented Pill Switcher + Inline Table Quick-Tools
        right_top = QHBoxLayout()
        right_top.setSpacing(6)

        pill_wrap = QFrame()
        pill_wrap.setObjectName("PillRail")
        pill_lay = QHBoxLayout(pill_wrap)
        pill_lay.setContentsMargins(3, 3, 3, 3)
        pill_lay.setSpacing(3)

        self.btn_view_script = QPushButton("📝 Kịch bản && Phân vai")
        self.btn_view_script.setCursor(Qt.PointingHandCursor)
        self.btn_view_script.setMinimumHeight(30)
        self.btn_view_script.clicked.connect(lambda: self._switch_right_view(0))

        self.btn_view_log = QPushButton("📜 Nhật ký tiến trình")
        self.btn_view_log.setCursor(Qt.PointingHandCursor)
        self.btn_view_log.setMinimumHeight(30)
        self.btn_view_log.clicked.connect(lambda: self._switch_right_view(1))

        pill_lay.addWidget(self.btn_view_script)
        pill_lay.addWidget(self.btn_view_log)
        right_top.addWidget(pill_wrap)
        right_top.addStretch(1)
        right_layout.addLayout(right_top)

        self.w_tbl_tools = QWidget()
        tbl_btns = QHBoxLayout(self.w_tbl_tools)
        tbl_btns.setContentsMargins(0, 0, 0, 0)
        tbl_btns.setSpacing(6)

        btn_add_row = QPushButton("➕ Dòng")
        btn_add_row.setToolTip("Chèn thêm 1 câu thoại mới vào cuối bảng")
        btn_add_row.clicked.connect(self._add_segment_row)

        btn_del_row = QPushButton("➖ Xóa")
        btn_del_row.setToolTip("Xóa các câu thoại đang bôi đen")
        btn_del_row.clicked.connect(self._del_segment_row)

        btn_all_male = QPushButton("👨 Gộp Nam 1")
        btn_all_male.setToolTip("Đưa đồng loạt toàn bộ câu thoại trong bảng về 1 vai Nam 1 duy nhất")
        btn_all_male.clicked.connect(lambda: self._bulk_set_role("NAM_1"))

        btn_all_female = QPushButton("👩 Gộp Nữ 1")
        btn_all_female.setToolTip("Đưa đồng loạt toàn bộ câu thoại trong bảng về 1 vai Nữ 1 duy nhất")
        btn_all_female.clicked.connect(lambda: self._bulk_set_role("NU_1"))

        btn_save_proj = QPushButton("💾 Lưu kịch bản")
        btn_save_proj.setToolTip("Lưu lại nội dung lời dịch và vai nhân vật đã chỉnh sửa")
        btn_save_proj.clicked.connect(self._save_edits)

        self._tbl_tool_btns = [btn_add_row, btn_del_row, btn_all_male, btn_all_female, btn_save_proj]
        for b_t in self._tbl_tool_btns:
            b_t.setMinimumHeight(28)
        tbl_btns.addWidget(btn_add_row)
        tbl_btns.addWidget(btn_del_row)
        tbl_btns.addWidget(btn_all_male)
        tbl_btns.addWidget(btn_all_female)
        tbl_btns.addStretch(1)
        tbl_btns.addWidget(btn_save_proj)

        right_layout.addWidget(self.w_tbl_tools)

        self.right_stack = QStackedWidget()

        # Page 0: Clean Full-Height Script & Character Table (Balanced Column Widths!)
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels([
            "Bắt đầu", "Kết thúc", "Nhân vật / Giọng", "Lời gốc", "Bản dịch lồng tiếng"
        ])
        self.table.verticalHeader().setDefaultSectionSize(38)
        self.table.verticalHeader().setVisible(False)
        self.table.setWordWrap(True)
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.Fixed)
        hdr.setSectionResizeMode(1, QHeaderView.Fixed)
        self.table.setColumnWidth(0, 64)
        self.table.setColumnWidth(1, 64)
        hdr.setSectionResizeMode(2, QHeaderView.Interactive)
        self.table.setColumnWidth(2, 165)
        hdr.setSectionResizeMode(3, QHeaderView.Stretch)
        hdr.setSectionResizeMode(4, QHeaderView.Stretch)
        self.table.setAlternatingRowColors(True)
        self.table.cellClicked.connect(self._jump_to_segment)
        self.right_stack.addWidget(self.table)

        # Page 1: Clean Obsidian Console Log
        self.txt_log = QPlainTextEdit()
        self.txt_log.setReadOnly(True)
        self.txt_log.setFont(QFont("Consolas", 9))
        self.txt_log.setMaximumBlockCount(1500)
        self.right_stack.addWidget(self.txt_log)

        right_layout.addWidget(self.right_stack, 1)
        self._switch_right_view(0)

        splitter.addWidget(right_card)
        splitter.setStretchFactor(0, 45)
        splitter.setStretchFactor(1, 55)
        splitter.setSizes([510, 620])

        # ── 3. Step-by-Step Visual Progress Tracker ─────────────────────
        self.prog_card = PipelineProgressCard()
        layout.addWidget(self.prog_card)

        # ── 4. Clear, Unmistakable Action Hierarchy Bar ─────────────────
        act_row = QHBoxLayout()
        act_row.setSpacing(8)

        self.btn_analyze = QPushButton("🔍 1. Phân tích && Dịch kịch bản")
        self.btn_analyze.setMinimumHeight(40)
        self.btn_analyze.setCursor(Qt.PointingHandCursor)
        self.btn_analyze.setToolTip("Tách âm, nhận diện lời + phân vai và dịch ra bảng bên trên để bạn kiểm tra trước khi xuất")
        self.btn_analyze.clicked.connect(lambda: self._start_worker("analyze"))

        self.btn_render = QPushButton("🎬 2. Xuất video từ bảng lời thoại")
        self.btn_render.setMinimumHeight(40)
        self.btn_render.setCursor(Qt.PointingHandCursor)
        self.btn_render.setToolTip("Lồng tiếng và xuất video dựa theo nội dung bạn đã chỉnh sửa trên bảng kịch bản")
        self.btn_render.clicked.connect(lambda: self._start_worker("render"))

        act_row.addWidget(self.btn_analyze)
        act_row.addWidget(self.btn_render)
        act_row.addStretch(1)

        self.btn_play_out = QPushButton("▶ Xem video")
        self.btn_play_out.setMinimumHeight(40)
        self.btn_play_out.setEnabled(False)
        self.btn_play_out.setCursor(Qt.PointingHandCursor)
        self.btn_play_out.setToolTip("Mở trình phát xem trước tích hợp để xem ngay video đã lồng tiếng")
        self.btn_play_out.clicked.connect(self._play_output_video)

        self.btn_open_out = QPushButton("📂 Mở kết quả")
        self.btn_open_out.setMinimumHeight(40)
        self.btn_open_out.setEnabled(False)
        self.btn_open_out.clicked.connect(self._open_output_folder)

        self.btn_cancel = QPushButton("🎞 Hàng Chờ (0)")
        self.btn_cancel.setMinimumHeight(40)
        self.btn_cancel.setEnabled(True)
        self.btn_cancel.setCursor(Qt.PointingHandCursor)
        self.btn_cancel.setToolTip("Mở tab Hàng Chờ Xử Lý Trung Tâm để Bắt đầu, Tạm dừng (0% CPU/GPU), Tiếp tục hoặc Sắp xếp thứ tự tác vụ")
        self.btn_cancel.clicked.connect(self._cancel_worker)

        self.btn_both = QPushButton("🎞 ĐẨY VÀO HÀNG CHỜ DỊCH && LỒNG TIẾNG (A → Z)")
        self.btn_both.setMinimumHeight(42)
        self.btn_both.setCursor(Qt.PointingHandCursor)
        self.btn_both.setToolTip("Đưa video cùng toàn bộ cấu hình hiện tại vào Hàng Chờ Trung Tâm (giống Adobe Media Encoder)")
        self.btn_both.clicked.connect(lambda: self._start_worker("both"))

        act_row.addWidget(self.btn_play_out)
        act_row.addWidget(self.btn_open_out)
        act_row.addWidget(self.btn_cancel)
        act_row.addWidget(self.btn_both)
        layout.addLayout(act_row)

    def _switch_right_view(self, idx: int):
        self._active_right_idx = idx
        self.right_stack.setCurrentIndex(idx)
        self.w_tbl_tools.setVisible(idx == 0)
        t = ui_theme.get_tokens(getattr(self, "_theme_mode", "light"))
        active_css = (
            f"QPushButton {{ background: {t['bg_surface']}; color: {t['accent_tint_text']}; font-weight: 700; "
            f"border: 1px solid {t['border_subtle']}; border-radius: 6px; padding: 4px 12px; font-size: 12px; }}"
        )
        idle_css = (
            f"QPushButton {{ background: transparent; color: {t['text_secondary']}; font-weight: 600; "
            f"border: none; border-radius: 6px; padding: 4px 12px; font-size: 12px; }}"
            f"QPushButton:hover {{ color: {t['text_primary']}; }}"
        )
        self.btn_view_script.setStyleSheet(active_css if idx == 0 else idle_css)
        self.btn_view_log.setStyleSheet(active_css if idx == 1 else idle_css)

    def _build_quick_settings(self, parent: QWidget):
        lay = QVBoxLayout(parent)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(9)

        # Row 1: Language Pair + Processing Mode in one crisp scannable row
        r_lang = QHBoxLayout()
        r_lang.setSpacing(6)
        self.cb_src = QComboBox()
        self.cb_src.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.cb_src.setMinimumContentsLength(8)
        self.cb_src.addItem("🌐 Nguồn: Tự động", "auto")
        for code, lang in LANGUAGES.items():
            self.cb_src.addItem(f"Nguồn: {lang.name}", code)

        self.cb_tgt = QComboBox()
        self.cb_tgt.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.cb_tgt.setMinimumContentsLength(8)
        for code, lang in LANGUAGES.items():
            self.cb_tgt.addItem(f"Đích: {lang.name}", code)
        self.cb_tgt.setCurrentIndex(list(LANGUAGES.keys()).index("vi"))
        self.cb_tgt.currentIndexChanged.connect(self._on_target_lang_changed)

        self.cb_process_mode = QComboBox()
        self.cb_process_mode.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.cb_process_mode.setMinimumContentsLength(10)
        self.cb_process_mode.addItem("🎬 Lồng tiếng + Phụ đề", "dub_audio")
        self.cb_process_mode.addItem("📝 Chỉ dịch phụ đề chữ (OCR)", "ocr_sub_only")
        self.cb_process_mode.addItem("🎙 Quét chữ OCR ➜ Lồng tiếng", "ocr_sub_dub")
        self.cb_process_mode.currentIndexChanged.connect(self._sync_process_mode_ui)

        lbl_arr = QLabel("➔")
        lbl_arr.setStyleSheet("color: #0d9488; font-weight: bold; border: none; background: transparent;")
        r_lang.addWidget(self.cb_src, 3)
        r_lang.addWidget(lbl_arr)
        r_lang.addWidget(self.cb_tgt, 3)
        r_lang.addSpacing(4)
        r_lang.addWidget(self.cb_process_mode, 4)
        lay.addLayout(r_lang)

        self.lbl_ocr_mode_tip = QLabel(
            "💡 Kéo khung màu xanh trên màn hình xem trước bao quanh vùng chữ phụ đề gốc để AI quét & xóa sạch."
        )
        self.lbl_ocr_mode_tip.setWordWrap(True)
        self.lbl_ocr_mode_tip.setStyleSheet(
            "background: #eff6ff; color: #1e40af; border: 1px solid #bfdbfe; border-radius: 7px; padding: 5px 8px; font-size: 11px;"
        )
        self.lbl_ocr_mode_tip.setVisible(False)
        lay.addWidget(self.lbl_ocr_mode_tip)

        # TTS & Role Section (automatically hidden in pure OCR subtitle-only mode)
        self.w_tts_section = QWidget()
        tts_sec_v = QVBoxLayout(self.w_tts_section)
        tts_sec_v.setContentsMargins(0, 0, 0, 0)
        tts_sec_v.setSpacing(8)

        # Row 2: Voice Engine + Consistent Character Role Mode (Works on BOTH OmniVoice & Edge!)
        r_role = QHBoxLayout()
        r_role.setSpacing(6)
        self.cb_tts_engine = QComboBox()
        self.cb_tts_engine.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.cb_tts_engine.setMinimumContentsLength(10)
        self.cb_tts_engine.addItem("🔥 Giọng OmniVoice AI (Clone / Bản xứ)", "omnivoice")
        self.cb_tts_engine.addItem("🇻🇳 Giọng Việt VieNeu v3.8 (3 Miền Bắc/Trung/Nam · 48kHz Cảm xúc)", "vieneu_vi")
        self.cb_tts_engine.addItem("✨ Giọng Gemini 4 Live AI (0% CPU/GPU · Không giới hạn)", "gemini_live")
        self.cb_tts_engine.addItem("🇯🇵 Giọng Nhật VOICEVOX (Chuẩn Review Nhật · Tự đổi cảm xúc ONNX)", "voicevox")
        self.cb_tts_engine.addItem("🇰🇷 Giọng Hàn Supertonic-2 (Chuẩn Hàn Quốc · Đa cảm xúc ONNX)", "supertonic_ko")
        self.cb_tts_engine.addItem("☁️ Giọng Edge Neural (Online siêu nhanh)", "edge")
        _hw_p = hw_profile.get_fast_ui_profile()
        _has_any_gpu = _hw_p.cuda_available or (_hw_p.vendor in ("amd", "intel") and _hw_p.vram_gb >= 2.5)
        if not omnivoice_tts.is_omnivoice_available() or not _has_any_gpu:
            idx_ed = self.cb_tts_engine.findData("edge")
            if idx_ed >= 0:
                self.cb_tts_engine.setCurrentIndex(idx_ed)
        self.cb_tts_engine.currentIndexChanged.connect(self._sync_tts_engine_ui)

        self.cb_diarize_mode = QComboBox()
        self.cb_diarize_mode.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.cb_diarize_mode.setMinimumContentsLength(12)
        self.cb_diarize_mode.setToolTip(
            "Chọn chế độ nhận diện nhân vật Đa giác quan (ONNX CAM++ Vân tay giọng + SCRFD Khẩu hình mặt + Tuổi):\n"
            "• Đa nhân vật mượt mà: Tự tách Nam trẻ / Trung niên / Ông lão / Nữ trẻ / Bà lão / Trẻ em khớp hình & tiếng.\n"
            "• Khóa 1 người nói xuyên suốt: Tự nhận diện 1 lần và khóa cứng 100% cùng 1 giọng từ đầu tới cuối!\n"
            "• Cố định Nam / Nữ / Giọng đang chọn: Ép toàn bộ câu thoại dùng đúng 1 giọng chỉ định."
        )
        self.cb_diarize_mode.addItem("🎭 Phân vai AI: Đa độ tuổi & Nhân vật (Nam/Nữ/Trẻ/Già)", "auto_multi")
        self.cb_diarize_mode.addItem("🎙 Phân vai: Khóa 1 người nói xuyên suốt", "single_auto")
        self.cb_diarize_mode.addItem("👨 Phân vai: Cố định Nam chính", "force_male")
        self.cb_diarize_mode.addItem("👩 Phân vai: Cố định Nữ chính", "force_female")
        self.cb_diarize_mode.addItem("🎯 Phân vai: Dùng cố định giọng đang chọn", "custom_fixed")

        r_role.addWidget(self.cb_tts_engine, 5)
        r_role.addWidget(self.cb_diarize_mode, 5)
        tts_sec_v.addLayout(r_role)

        # Row 3: Full-Width Voice Picker + Voice Recorder (Zero Squishing!)
        r_voice_main = QHBoxLayout()
        r_voice_main.setSpacing(6)

        self.w_omni_box = QWidget()
        omni_h = QHBoxLayout(self.w_omni_box)
        omni_h.setContentsMargins(0, 0, 0, 0)
        omni_h.setSpacing(6)
        self.cb_omni_preset = QComboBox()
        self.cb_omni_preset.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.cb_omni_preset.setMinimumContentsLength(14)
        self.cb_omni_preset.setMinimumWidth(200)
        self._refresh_omni_presets_combo()
        self.cb_omni_preset.currentIndexChanged.connect(self._sync_tts_engine_ui)

        self.btn_rec_my_voice = QPushButton("🎙 Thu giọng")
        self.btn_rec_my_voice.setCursor(Qt.PointingHandCursor)
        self.btn_rec_my_voice.setToolTip("Thu giọng cá nhân 10 giây qua Micro để lồng tiếng sang Tiếng Việt & 600+ ngoại ngữ")
        self.btn_rec_my_voice.clicked.connect(self._open_voice_recorder_dialog)
        omni_h.addWidget(self.cb_omni_preset, 1)
        omni_h.addWidget(self.btn_rec_my_voice)

        self.w_edge_box = QWidget()
        edge_h = QHBoxLayout(self.w_edge_box)
        edge_h.setContentsMargins(0, 0, 0, 0)
        edge_h.setSpacing(6)
        self.cb_voice_pick = QComboBox()
        self.cb_voice_pick.setMinimumWidth(260)
        self.cb_voice_pick.setToolTip(
            "Chọn giọng mẫu để Nghe thử hoặc khóa cố định toàn video khi chọn '🎯 Dùng cố định giọng đang chọn'"
        )
        edge_h.addWidget(self.cb_voice_pick, 1)

        # Keep legacy cb_voice_mode synced behind the scenes
        self.cb_voice_mode = QComboBox()
        self.cb_voice_mode.addItem("Auto Character", "auto_character")
        self.cb_voice_mode.addItem("Custom", "custom")
        self.cb_voice_mode.setVisible(False)

        self.w_gemini_box = QWidget()
        gem_v_h = QHBoxLayout(self.w_gemini_box)
        gem_v_h.setContentsMargins(0, 0, 0, 0)
        gem_v_h.setSpacing(6)
        self.cb_gemini_voice = QComboBox()
        self.cb_gemini_voice.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.cb_gemini_voice.setMinimumContentsLength(14)
        self.cb_gemini_voice.setMinimumWidth(240)
        for gv_id, gv_lbl in gemini_hub.GEMINI_VOICE_PRESETS:
            self.cb_gemini_voice.addItem(gv_lbl, gv_id)
        self.cb_gemini_voice.currentIndexChanged.connect(self._sync_tts_engine_ui)
        gem_v_h.addWidget(self.cb_gemini_voice, 1)

        self.w_voicevox_box = QWidget()
        vv_v_h = QHBoxLayout(self.w_voicevox_box)
        vv_v_h.setContentsMargins(0, 0, 0, 0)
        vv_v_h.setSpacing(6)
        self.cb_voicevox_voice = QComboBox()
        self.cb_voicevox_voice.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.cb_voicevox_voice.setMinimumContentsLength(14)
        self.cb_voicevox_voice.setMinimumWidth(240)
        for vv_id, vv_lbl, _vv_g in native_jk_tts.VOICEVOX_PRESETS:
            self.cb_voicevox_voice.addItem(vv_lbl, vv_id)
        self.cb_voicevox_voice.currentIndexChanged.connect(self._sync_tts_engine_ui)
        vv_v_h.addWidget(self.cb_voicevox_voice, 1)

        self.w_supertonic_box = QWidget()
        st_v_h = QHBoxLayout(self.w_supertonic_box)
        st_v_h.setContentsMargins(0, 0, 0, 0)
        st_v_h.setSpacing(6)
        self.cb_supertonic_voice = QComboBox()
        self.cb_supertonic_voice.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.cb_supertonic_voice.setMinimumContentsLength(14)
        self.cb_supertonic_voice.setMinimumWidth(240)
        for st_id, st_lbl, _st_g in native_jk_tts.SUPERTONIC_KO_PRESETS:
            self.cb_supertonic_voice.addItem(st_lbl, st_id)
        self.cb_supertonic_voice.currentIndexChanged.connect(self._sync_tts_engine_ui)
        st_v_h.addWidget(self.cb_supertonic_voice, 1)

        self.w_vieneu_box = QWidget()
        vn_v_h = QHBoxLayout(self.w_vieneu_box)
        vn_v_h.setContentsMargins(0, 0, 0, 0)
        vn_v_h.setSpacing(6)
        self.cb_vieneu_voice = QComboBox()
        self.cb_vieneu_voice.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.cb_vieneu_voice.setMinimumContentsLength(14)
        self.cb_vieneu_voice.setMinimumWidth(230)
        self._refresh_vieneu_presets_combo()
        self.cb_vieneu_voice.currentIndexChanged.connect(self._sync_tts_engine_ui)
        btn_rec_vn = QPushButton("🎙 Thu giọng")
        btn_rec_vn.setCursor(Qt.PointingHandCursor)
        btn_rec_vn.setToolTip("Thu giọng thật của bạn qua Micro để VieNeu-TTS v3.8 nhân bản giọng Tiếng Việt chuẩn 48kHz")
        btn_rec_vn.clicked.connect(self._open_voice_recorder_dialog)
        vn_v_h.addWidget(self.cb_vieneu_voice, 1)
        vn_v_h.addWidget(btn_rec_vn)

        r_voice_main.addWidget(self.w_omni_box, 1)
        r_voice_main.addWidget(self.w_vieneu_box, 1)
        r_voice_main.addWidget(self.w_gemini_box, 1)
        r_voice_main.addWidget(self.w_voicevox_box, 1)
        r_voice_main.addWidget(self.w_supertonic_box, 1)
        r_voice_main.addWidget(self.w_edge_box, 1)
        tts_sec_v.addLayout(r_voice_main)

        self.w_omni_ref_row = QWidget()
        ref_h = QHBoxLayout(self.w_omni_ref_row)
        ref_h.setContentsMargins(0, 0, 0, 0)
        ref_h.setSpacing(6)
        self.ed_omni_ref = QLineEdit()
        self.ed_omni_ref.setPlaceholderText("Chọn file giọng mẫu rõ ràng dài 3–10 giây (.wav, .mp3, .m4a)...")
        btn_pick_ref = QPushButton("📂 Chọn mẫu...")
        btn_pick_ref.clicked.connect(self._browse_omni_ref)
        ref_h.addWidget(self.ed_omni_ref, 1)
        ref_h.addWidget(btn_pick_ref)
        tts_sec_v.addWidget(self.w_omni_ref_row)

        # Row 4: Original Audio Mix + Ducking % + Reading Speed (0.70x..1.50x) + Live Preview
        r_audio_mix = QHBoxLayout()
        r_audio_mix.setSpacing(6)
        self.cb_audio_mix = QComboBox()
        self.cb_audio_mix.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.cb_audio_mix.setMinimumContentsLength(12)
        self.cb_audio_mix.setMinimumWidth(170)
        self.cb_audio_mix.setToolTip(
            "Chọn cách xử lý tiếng gốc của phim khi lồng tiếng:\n"
            "• Tách giọng (Mặc định): AI chỉ tách bỏ giọng nói gốc, GIỮ NGUYÊN 100% nhạc nền & tiếng động hiệu ứng.\n"
            "• Thuyết minh (Giữ cả thoại & âm gốc nhỏ): Giữ nguyên cả tiếng diễn viên nói lẫn âm thanh phim gốc nhưng tự động hạ nhỏ xuống dưới giọng lồng mới (và tự nâng lại ở đoạn không lời).\n"
            "• Nhạc & tiếng động 100% + Thoại gốc nhỏ: Vừa tách giữ nguyên nhạc/tiếng động 100%, vừa giữ thêm tiếng thoại gốc nhỏ lót nền.\n"
            "• Tắt toàn bộ tiếng gốc: Xóa 100% âm thanh gốc, chỉ phát giọng lồng tiếng mới."
        )
        self.cb_audio_mix.addItem("🎵 Âm gốc: Tách giọng — Giữ nhạc & SFX", "clean_bgm")
        self.cb_audio_mix.addItem("🎙 Âm gốc: Giữ thoại & âm phim nhỏ (Thuyết minh)", "voiceover_duck")
        self.cb_audio_mix.addItem("🎭 Âm gốc: Nhạc/SFX 100% + Thoại gốc nhỏ", "sep_blend")
        self.cb_audio_mix.addItem("🔇 Âm gốc: Tắt toàn bộ tiếng gốc", "dub_only")
        self.cb_audio_mix.currentIndexChanged.connect(self._sync_audio_mix_ui)

        self.sp_orig_duck_pct = QSpinBox()
        self.sp_orig_duck_pct.setRange(5, 75)
        self.sp_orig_duck_pct.setSingleStep(5)
        self.sp_orig_duck_pct.setPrefix("Gốc ")
        self.sp_orig_duck_pct.setSuffix("%")
        self.sp_orig_duck_pct.setValue(22)
        self.sp_orig_duck_pct.setToolTip(
            "Mức âm lượng của tiếng thoại & âm phim gốc lót nhỏ bên dưới giọng lồng tiếng (khuyên dùng 18% – 28%)"
        )
        self.sp_orig_duck_pct.valueChanged.connect(self._on_quick_duck_pct_changed)

        self.sp_speech_speed = QDoubleSpinBox()
        self.sp_speech_speed.setRange(0.70, 1.50)
        self.sp_speech_speed.setSingleStep(0.05)
        self.sp_speech_speed.setDecimals(2)
        self.sp_speech_speed.setPrefix("⏩ ")
        self.sp_speech_speed.setSuffix("x")
        self.sp_speech_speed.setValue(1.00)
        self.sp_speech_speed.setToolTip(
            "Tăng / giảm tốc độ đọc của giọng lồng tiếng:\n"
            "• 0.80x – 0.90x: Đọc chậm rãi, truyền cảm\n"
            "• 1.00x: Nhịp tự nhiên chuẩn\n"
            "• 1.10x – 1.30x: Đọc nhanh gọn kiểu Review / Shorts"
        )

        self.sp_voice_pitch = QSpinBox()
        self.sp_voice_pitch.setRange(-20, 20)
        self.sp_voice_pitch.setSingleStep(2)
        self.sp_voice_pitch.setPrefix("🎚 ")
        self.sp_voice_pitch.setSuffix("Hz")
        self.sp_voice_pitch.setValue(0)
        self.sp_voice_pitch.setToolTip(
            "Tinh chỉnh Tông giọng (Pitch) không làm đổi tốc độ nói:\n"
            "• Âm (-4Hz .. -16Hz): Giọng trầm ấm, dày hơn\n"
            "• 0Hz: Tông tự nhiên chuẩn\n"
            "• Dương (+4Hz .. +16Hz): Giọng sáng, trẻ trung hơn"
        )

        self.btn_preview_omni = QPushButton("🔊 Nghe thử")
        self.btn_preview_omni.setCursor(Qt.PointingHandCursor)
        self.btn_preview_omni.clicked.connect(self._play_voice_preview)
        self.btn_preview_voice = self.btn_preview_omni

        r_audio_mix.addWidget(self.cb_audio_mix, 1)
        r_audio_mix.addWidget(self.sp_orig_duck_pct)
        r_audio_mix.addWidget(self.sp_speech_speed)
        r_audio_mix.addWidget(self.sp_voice_pitch)
        r_audio_mix.addWidget(self.btn_preview_omni)
        tts_sec_v.addLayout(r_audio_mix)

        # Keep hidden chk_demucs synced for backward compatibility
        self.chk_demucs = QCheckBox("🎵 Nhạc nền")
        self.chk_demucs.setChecked(True)
        self.chk_demucs.setVisible(False)

        lay.addWidget(self.w_tts_section)

        # Row 5: Clean Footer Bar (Old Sub Erase + New Sub Style + Pro Settings Button)
        sub_quick = QHBoxLayout()
        sub_quick.setSpacing(8)

        self.chk_blur = QCheckBox("🧹 Xóa sub cũ")
        self.chk_blur.setChecked(True)

        self.chk_burn = QCheckBox("📝 Sub mới:")
        self.chk_burn.setChecked(True)

        self.cb_sub_style_mode = QComboBox()
        self.cb_sub_style_mode.addItem("Chuẩn", "standard")
        self.cb_sub_style_mode.addItem("🎤 Karaoke", "karaoke")
        self.cb_sub_style_mode.addItem("🌐 Song ngữ", "bilingual")

        self.btn_open_adv = QPushButton("⚙ Nâng cao && Re-up")
        self.btn_open_adv.setCursor(Qt.PointingHandCursor)
        self.btn_open_adv.setToolTip("Mở cài đặt Văn phong dịch, Khung Re-up 9:16 + Logo, AI Offline Qwen/Ollama & Đường dẫn lưu")
        self.btn_open_adv.clicked.connect(self._adv_dialog_open)

        sub_quick.addWidget(self.chk_blur)
        sub_quick.addWidget(self.chk_burn)
        sub_quick.addWidget(self.cb_sub_style_mode, 1)
        sub_quick.addWidget(self.btn_open_adv)
        lay.addLayout(sub_quick)

    def _build_advanced_settings(self, parent: QWidget):
        form = QFormLayout(parent)
        form.setContentsMargins(10, 8, 10, 8)
        form.setSpacing(10)

        out_row = QHBoxLayout()
        self.ed_output = QLineEdit()
        self.ed_output.setPlaceholderText("Tự động đặt cạnh tệp video gốc...")
        btn_out_adv = QPushButton("Đổi nơi lưu...")
        btn_out_adv.clicked.connect(self._browse_output)
        out_row.addWidget(self.ed_output, 1)
        out_row.addWidget(btn_out_adv)
        form.addRow("Đường dẫn xuất:", out_row)

        style_adv_r = QHBoxLayout()
        self.cb_trans_style = QComboBox()
        for scode, (stitle, _sdesc) in gemini_translate.TRANSLATION_STYLES.items():
            self.cb_trans_style.addItem(stitle, scode)
        self.ed_trans_notes = QLineEdit()
        self.ed_trans_notes.setPlaceholderText("Ghi chú riêng (VD: Xưng hô Anh - Em, giữ tên riêng)...")
        style_adv_r.addWidget(self.cb_trans_style, 1)
        style_adv_r.addWidget(self.ed_trans_notes, 1)
        form.addRow("Văn phong dịch:", style_adv_r)

        self.cb_sep_mode = QComboBox()
        self.cb_sep_mode.addItem("⚡ Demucs AI — Giữ chung Nhạc nền + Tiếng động (Nhanh - Mặc định)", "demucs")
        self.cb_sep_mode.addItem("🎼 BandIt v2 (3 Kênh) — Tách sâu Giữ cả Nhạc nền + Tiếng động SFX", "bandit_keep_both")
        self.cb_sep_mode.addItem("🔊 BandIt v2 (Chống bản quyền nhạc) — Xóa Nhạc gốc, CHỈ GIỮ Tiếng động SFX!", "bandit_sfx_only")
        form.addRow("Chế độ tách âm nền:", self.cb_sep_mode)

        # Subtitle Cover & Styling
        cover_row = QHBoxLayout()
        self.cb_blur_style = QComboBox()
        self.cb_blur_style.addItem("✨ Xóa nét chữ thông minh + Làm mờ mịn (Đề xuất)", "inpaint_blur")
        self.cb_blur_style.addItem("⚡ Xóa mịn siêu tốc 1 luồng GPU/FFmpeg (Delogo — Nhanh gấp 3x)", "delogo_fast")
        self.cb_blur_style.addItem("🎬 Dải nền tối điện ảnh (Che kín tuyệt đối 100%)", "box")
        self.cb_blur_style.addItem("💧 Làm mờ đa tầng (Heavy Blur)", "blur")
        self.cb_blur_style.addItem("🟦 Làm nhòe ô vuông (Pixelate)", "pixelate")

        self.chk_place_old = QCheckBox("Căn theo vùng sub cũ")
        self.chk_place_old.setChecked(True)
        self.chk_sub_bg = QCheckBox("Khung nền tối dưới chữ mới")
        self.chk_sub_bg.setChecked(False)

        cover_row.addWidget(self.cb_blur_style, 1)
        cover_row.addWidget(self.chk_place_old)
        cover_row.addWidget(self.chk_sub_bg)
        form.addRow("Kiểu che sub cũ:", cover_row)

        # Scan Region (4-sided synced with draggable ROI box) & Font Size
        reg_row = QHBoxLayout()
        self.sp_reg_left = QSpinBox()
        self.sp_reg_left.setRange(0, 90)
        self.sp_reg_left.setSuffix("%")
        self.sp_reg_left.setValue(2)
        self.sp_reg_left.valueChanged.connect(self._refresh_preview_overlay)

        self.sp_reg_right = QSpinBox()
        self.sp_reg_right.setRange(10, 100)
        self.sp_reg_right.setSuffix("%")
        self.sp_reg_right.setValue(98)
        self.sp_reg_right.valueChanged.connect(self._refresh_preview_overlay)

        self.sp_reg_top = QSpinBox()
        self.sp_reg_top.setRange(0, 95)
        self.sp_reg_top.setSuffix("%")
        self.sp_reg_top.setValue(72)
        self.sp_reg_top.valueChanged.connect(self._refresh_preview_overlay)

        self.sp_reg_bot = QSpinBox()
        self.sp_reg_bot.setRange(5, 100)
        self.sp_reg_bot.setSuffix("%")
        self.sp_reg_bot.setValue(98)
        self.sp_reg_bot.valueChanged.connect(self._refresh_preview_overlay)

        self.sp_fontsize = QSpinBox()
        self.sp_fontsize.setRange(0, 140)
        self.sp_fontsize.setValue(0)
        self.sp_fontsize.setSpecialValueText("Tự động")

        self.sp_ocr_fps = QDoubleSpinBox()
        self.sp_ocr_fps.setRange(2.0, 10.0)
        self.sp_ocr_fps.setSingleStep(1.0)
        self.sp_ocr_fps.setValue(4.0)

        reg_row.addWidget(QLabel("X:"))
        reg_row.addWidget(self.sp_reg_left)
        reg_row.addWidget(QLabel("→"))
        reg_row.addWidget(self.sp_reg_right)
        reg_row.addSpacing(4)
        reg_row.addWidget(QLabel("Y:"))
        reg_row.addWidget(self.sp_reg_top)
        reg_row.addWidget(QLabel("→"))
        reg_row.addWidget(self.sp_reg_bot)
        reg_row.addSpacing(6)
        reg_row.addWidget(QLabel("Cỡ chữ:"))
        reg_row.addWidget(self.sp_fontsize)
        reg_row.addSpacing(6)
        reg_row.addWidget(QLabel("OCR fps:"))
        reg_row.addWidget(self.sp_ocr_fps)
        form.addRow("Vùng quét sub:", reg_row)

        # Audio & Anti-Slur Timing
        aud_row = QHBoxLayout()
        self.sp_dub_vol = QDoubleSpinBox()
        self.sp_dub_vol.setRange(0.2, 3.0)
        self.sp_dub_vol.setSingleStep(0.1)
        self.sp_dub_vol.setValue(1.10)

        self.sp_orig_vol = QDoubleSpinBox()
        self.sp_orig_vol.setRange(0.0, 0.90)
        self.sp_orig_vol.setSingleStep(0.05)
        self.sp_orig_vol.setValue(0.22)
        self.sp_orig_vol.valueChanged.connect(self._on_adv_orig_vol_changed)

        self.sp_gap_ms = QSpinBox()
        self.sp_gap_ms.setRange(100, 600)
        self.sp_gap_ms.setSingleStep(20)
        self.sp_gap_ms.setSuffix(" ms")
        self.sp_gap_ms.setValue(240)
        self.sp_gap_ms.setToolTip("Khoảng nghỉ tự nhiên giữa 2 câu liên tiếp để chống dính chữ (khuyên dùng 240 ms)")

        self.sp_speed = QDoubleSpinBox()
        self.sp_speed.setRange(1.0, 1.8)
        self.sp_speed.setSingleStep(0.04)
        self.sp_speed.setValue(1.28)
        self.sp_speed.setToolTip("Trần tự động tăng tốc tối đa khi câu dịch dài hơn câu gốc")

        aud_row.addWidget(QLabel("Âm lồng:"))
        aud_row.addWidget(self.sp_dub_vol)
        aud_row.addWidget(QLabel("Giọng gốc:"))
        aud_row.addWidget(self.sp_orig_vol)
        aud_row.addWidget(QLabel("Nghỉ nối câu:"))
        aud_row.addWidget(self.sp_gap_ms)
        aud_row.addWidget(QLabel("Trần co nhịp:"))
        aud_row.addWidget(self.sp_speed)
        form.addRow("Nhịp & Âm lượng:", aud_row)

        # AI Models & Translation Engine (Gemini Online + Local Offline Qwen GGUF/Ollama + NLLB)
        eng_row = QHBoxLayout()
        self.cb_trans_engine = QComboBox()
        self.cb_trans_engine.addItem("✨ Gemini AI Online (Dịch kịch bản chuẩn văn phong - Đề xuất)", "gemini")
        self.cb_trans_engine.addItem("🌐 Google Dịch Miễn Phí 100% (Siêu nhanh, không cần API Key)", "google_free")
        self.cb_trans_engine.addItem("🖥 AI Offline trên máy (Qwen 2.5 GGUF / Ollama — Hỗ trợ cả Cắt Shorts & Tóm tắt)", "offline_llm")
        self.cb_trans_engine.addItem("💻 NLLB-200 Offline (Dịch máy không cần mạng)", "nllb")

        self.cb_offline_llm = QComboBox()
        self.cb_offline_llm.addItem("Qwen 2.5 3B (~1.9GB)", "qwen2.5-3b")
        self.cb_offline_llm.addItem("Qwen 2.5 7B (~4.7GB)", "qwen2.5-7b")
        self.cb_offline_llm.addItem("Ollama cục bộ", "ollama")

        self.chk_gem_fallback = QCheckBox("Dự phòng NLLB")
        self.chk_gem_fallback.setChecked(True)

        eng_row.addWidget(self.cb_trans_engine, 2)
        eng_row.addWidget(self.cb_offline_llm, 1)
        eng_row.addWidget(self.chk_gem_fallback)
        form.addRow("Bộ não AI:", eng_row)

        # Re-up Framing, Watermark Logo, Dual Audio & External SRT
        reup_row = QHBoxLayout()
        self.chk_reup_on = QCheckBox("📱 Đóng khung Re-up:")
        self.cb_reup_aspect = QComboBox()
        for acode, albl in reup.ASPECT_PRESETS:
            self.cb_reup_aspect.addItem(acode if acode != "original" else "Tỉ lệ gốc", acode)
        self.cb_reup_aspect.setCurrentIndex(1)  # default 9:16
        self.cb_reup_layout = QComboBox()
        self.cb_reup_layout.addItem("Nền mờ", "blur_pad")
        self.cb_reup_layout.addItem("Phóng đầy", "crop_fill")
        self.cb_reup_layout.addItem("Hình trong hình (PiP)", "pip")
        self.ed_reup_logo = QLineEdit()
        self.ed_reup_logo.setPlaceholderText("Logo góc (.png)...")
        btn_pick_logo = QPushButton("Logo...")
        btn_pick_logo.clicked.connect(self._browse_reup_logo)
        reup_row.addWidget(self.chk_reup_on)
        reup_row.addWidget(self.cb_reup_aspect)
        reup_row.addWidget(self.cb_reup_layout)
        reup_row.addWidget(self.ed_reup_logo, 1)
        reup_row.addWidget(btn_pick_logo)
        form.addRow("Khung Re-up:", reup_row)

        extra_out_row = QHBoxLayout()
        self.chk_keep_track2 = QCheckBox("🎧 Giữ âm thanh gốc ở Luồng tiếng 2")
        self.chk_save_ext_srt = QCheckBox("📝 Lưu kèm file phụ đề .srt rời")
        self.chk_gen_post_txt = QCheckBox("#️⃣ Tự tạo file Tiêu đề/Mô tả/Hashtag (.post.txt)")
        extra_out_row.addWidget(self.chk_keep_track2)
        extra_out_row.addWidget(self.chk_save_ext_srt)
        extra_out_row.addWidget(self.chk_gen_post_txt)
        extra_out_row.addStretch(1)
        form.addRow("Tiện ích xuất:", extra_out_row)

        mdl_row = QHBoxLayout()
        self.cb_whisper = QComboBox()
        for m in WHISPER_MODELS:
            if m == "gemini-transcribe":
                self.cb_whisper.addItem("☁️ Gemini Transcribe AI (0% CPU/GPU · 300+ lượt)", m)
            else:
                self.cb_whisper.addItem(m, m)
        idx_med = self.cb_whisper.findData("medium")
        if idx_med >= 0:
            self.cb_whisper.setCurrentIndex(idx_med)

        self.cb_omni_steps = QComboBox()
        self.cb_omni_steps.addItem("16 bước (Nhanh & rõ - Khuyên dùng)", 16)
        self.cb_omni_steps.addItem("24 bước (Chất lượng cao)", 24)
        self.cb_omni_steps.addItem("32 bước (Studio tối đa)", 32)
        self.cb_omni_steps.setToolTip("Số bước khuếch tán của OmniVoice AI (16 bước đã rất tự nhiên và nhanh)")

        self.cb_nllb = QComboBox()
        for label, model_id in NLLB_MODELS.items():
            self.cb_nllb.addItem(label, model_id)

        self.chk_gpu = QCheckBox("Tăng tốc GPU (NVIDIA / AMD / Intel)")
        self.chk_gpu.setChecked(True)

        mdl_row.addWidget(QLabel("Whisper:"))
        mdl_row.addWidget(self.cb_whisper)
        mdl_row.addWidget(QLabel("OmniVoice:"))
        mdl_row.addWidget(self.cb_omni_steps)
        mdl_row.addWidget(QLabel("NLLB:"))
        mdl_row.addWidget(self.cb_nllb, 1)
        mdl_row.addWidget(self.chk_gpu)
        form.addRow("Mô hình Offline:", mdl_row)

    # ------------------------------------------------------------------ Tab 2: Batch Queue (Clean 2-Row Header Card)
    def _build_batch_tab(self, parent: QWidget):
        layout = QVBoxLayout(parent)
        layout.setContentsMargins(14, 12, 14, 10)
        layout.setSpacing(10)

        top_card = QFrame()
        top_card.setObjectName("HeaderBar")
        tc_v = QVBoxLayout(top_card)
        tc_v.setContentsMargins(14, 10, 14, 10)
        tc_v.setSpacing(8)

        bar = QHBoxLayout()
        bar.setSpacing(8)
        self.btn_batch_add = QPushButton("➕ Thêm nhiều video...")
        self.btn_batch_add.setCursor(Qt.PointingHandCursor)
        self.btn_batch_add.clicked.connect(self._batch_add_files)

        btn_add_folder = QPushButton("📁 Quét cả thư mục...")
        btn_add_folder.clicked.connect(self._batch_add_folder)

        btn_del_item = QPushButton("➖ Xóa mục chọn")
        btn_del_item.clicked.connect(self._batch_remove_selected)

        btn_clear = QPushButton("🧹 Xóa danh sách")
        btn_clear.clicked.connect(self._batch_clear)

        bar.addWidget(self.btn_batch_add)
        bar.addWidget(btn_add_folder)
        bar.addWidget(btn_del_item)
        bar.addWidget(btn_clear)
        bar.addStretch(1)
        tc_v.addLayout(bar)

        bar2 = QHBoxLayout()
        bar2.setSpacing(8)
        bar2.addWidget(QLabel("Thư mục lưu kết quả:"))
        self.ed_batch_out = QLineEdit()
        self.ed_batch_out.setMinimumWidth(260)
        self.ed_batch_out.setPlaceholderText("Để trống = Tự động lưu ngay cạnh từng tệp video gốc")
        btn_browse_batch_out = QPushButton("📂 Chọn thư mục...")
        btn_browse_batch_out.clicked.connect(self._batch_browse_out_dir)
        bar2.addWidget(self.ed_batch_out, 1)
        bar2.addWidget(btn_browse_batch_out)
        tc_v.addLayout(bar2)
        layout.addWidget(top_card)

        self.batch_table = BatchTableWidget(0, 6)
        self.batch_table.setHorizontalHeaderLabels([
            "#", "Tên video", "Thời lượng", "Bước hiện tại", "Tiến trình file", "Đường dẫn gốc"
        ])
        self.batch_table.verticalHeader().setVisible(False)
        b_hdr = self.batch_table.horizontalHeader()
        b_hdr.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        b_hdr.setSectionResizeMode(1, QHeaderView.Interactive)
        self.batch_table.setColumnWidth(1, 270)
        b_hdr.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        b_hdr.setSectionResizeMode(3, QHeaderView.Interactive)
        self.batch_table.setColumnWidth(3, 190)
        b_hdr.setSectionResizeMode(4, QHeaderView.Stretch)
        b_hdr.setSectionResizeMode(5, QHeaderView.Stretch)
        self.batch_table.setAlternatingRowColors(True)
        self.batch_table.files_dropped.connect(self._batch_add_paths)
        layout.addWidget(self.batch_table, 3)

        b_log_box = QGroupBox("Nhật ký chạy hàng loạt")
        b_log_layout = QVBoxLayout(b_log_box)
        self.txt_batch_log = QPlainTextEdit()
        self.txt_batch_log.setReadOnly(True)
        self.txt_batch_log.setFont(QFont("Consolas", 9))
        b_log_layout.addWidget(self.txt_batch_log)
        layout.addWidget(b_log_box, 1)

        # Overall Batch Progress Card
        b_card = QFrame()
        b_card.setObjectName("ProgressCard")
        bc_lay = QVBoxLayout(b_card)
        bc_lay.setContentsMargins(14, 10, 14, 10)
        top_b = QHBoxLayout()
        self.lbl_batch_status = QLabel("Danh sách trống · Thêm hoặc kéo thả nhiều video vào bảng trên")
        self.lbl_batch_pct = QLabel("0%")
        top_b.addWidget(self.lbl_batch_status)
        top_b.addStretch(1)
        top_b.addWidget(self.lbl_batch_pct)
        bc_lay.addLayout(top_b)

        self.progress_batch = QProgressBar()
        self.progress_batch.setRange(0, 1000)
        self.progress_batch.setValue(0)
        self.progress_batch.setTextVisible(False)
        self.progress_batch.setFixedHeight(8)
        bc_lay.addWidget(self.progress_batch)
        layout.addWidget(b_card)

        b_act_layout = QHBoxLayout()
        self.btn_batch_start = QPushButton("▶ BẮT ĐẦU CHẠY TOÀN BỘ DANH SÁCH")
        self.btn_batch_start.setMinimumHeight(40)
        self.btn_batch_start.setCursor(Qt.PointingHandCursor)
        self.btn_batch_start.clicked.connect(self._batch_start)

        self.btn_batch_stop = QPushButton("⏹ Dừng danh sách")
        self.btn_batch_stop.setMinimumHeight(40)
        self.btn_batch_stop.setEnabled(False)
        self.btn_batch_stop.clicked.connect(self._batch_cancel)

        btn_open_batch_dir = QPushButton("📁 Mở thư mục kết quả")
        btn_open_batch_dir.setMinimumHeight(40)
        btn_open_batch_dir.clicked.connect(self._batch_open_output_dir)

        b_act_layout.addWidget(self.btn_batch_start)
        b_act_layout.addWidget(self.btn_batch_stop)
        b_act_layout.addStretch()
        b_act_layout.addWidget(btn_open_batch_dir)
        layout.addLayout(b_act_layout)

    # ------------------------------------------------------------------ Theme & Styling (Google Stitch Zinc + Teal Dual-Mode System)
    def _toggle_theme_mode(self):
        new_mode = "dark" if getattr(self, "_theme_mode", "light") == "light" else "light"
        self._theme_mode = new_mode
        ui_theme.save_theme_mode(new_mode)
        self._apply_theme()

    def _apply_theme(self):
        mode = getattr(self, "_theme_mode", "light")
        t = ui_theme.get_tokens(mode)
        self.setStyleSheet(ui_theme.build_app_stylesheet(mode))
        self._adv_dialog.setStyleSheet(ui_theme.build_app_stylesheet(mode))

        if hasattr(self, "btn_theme_toggle"):
            c = getattr(self, "_sidebar_collapsed", False)
            self.btn_theme_toggle.setText(
                ("☀" if mode == "dark" else "🌙") if c else ("☀ Sáng" if mode == "dark" else "🌙 Tối")
            )

        # Tab 1 Primary / Tonal / Subtle Hierarchy
        self.btn_browse_vid.setStyleSheet(ui_theme.btn_primary_css(mode, font_px=12.5, pad="0 16px"))
        self.lbl_prev_t.setStyleSheet(f"font-weight: 700; color: {t['text_primary']}; font-size: 13px; border: none; background: transparent;")
        self.lbl_roi_info.setStyleSheet(
            f"background: {t['accent_tint']}; color: {t['accent_tint_text']}; border: 1px solid {t['accent_tint_border']}; "
            f"border-radius: 6px; padding: 2px 8px; font-size: 11px; font-weight: 600;"
        )
        self.btn_reset_roi.setStyleSheet(ui_theme.btn_subtle_css(mode, font_px=11, pad="2px 9px"))
        self.btn_test_blur.setStyleSheet(ui_theme.btn_subtle_css(mode, font_px=11, pad="2px 9px"))
        self._style_wm_buttons(mode)
        self.lbl_time.setStyleSheet(f"font-family: 'Cascadia Mono', Consolas; font-size: 12px; font-weight: 700; color: {t['text_secondary']}; border: none; background: transparent;")
        self.lbl_meta.setStyleSheet(f"color: {t['text_muted']}; font-size: 11.5px; border: none; background: transparent;")

        self.btn_rec_my_voice.setStyleSheet(ui_theme.btn_danger_css(mode, font_px=12, pad="5px 10px"))
        self.btn_preview_omni.setStyleSheet(ui_theme.btn_tonal_css(mode, font_px=12, pad="5px 12px"))
        self.btn_open_adv.setStyleSheet(ui_theme.btn_tonal_css(mode, font_px=12, pad="5px 12px"))
        self.btn_close_adv.setStyleSheet(ui_theme.btn_primary_css(mode, font_px=12.5, pad="8px 22px"))

        for b_t in getattr(self, "_tbl_tool_btns", []):
            b_t.setStyleSheet(ui_theme.btn_subtle_css(mode, font_px=11.5, pad="2px 9px"))

        self.txt_log.setStyleSheet(
            f"QPlainTextEdit {{ background-color: {t['console_bg']}; color: {t['console_fg']}; "
            f"border: 1px solid {t['console_border']}; border-radius: 8px; padding: 10px; }}"
        )
        self.btn_analyze.setStyleSheet(ui_theme.btn_tonal_css(mode, font_px=12.5, pad="0 16px"))
        self.btn_cancel.setStyleSheet(ui_theme.btn_tonal_css(mode, font_px=12.5, pad="0 14px"))
        self.btn_both.setStyleSheet(ui_theme.btn_primary_css(mode, font_px=13.5, pad="0 22px"))
        self.lbl_ocr_mode_tip.setStyleSheet(
            f"background: {t['accent_tint']}; color: {t['accent_tint_text']}; border: 1px solid {t['accent_tint_border']}; "
            f"border-radius: 7px; padding: 5px 8px; font-size: 11.5px;"
        )

        # Tab 5 Batch Studio Theme Sync
        if self.batch_studio is not None:
            self.batch_studio.apply_theme(mode)

        # Sync child Studio tabs & active pills
        self.prog_card.refresh_theme(mode)
        self._switch_right_view(getattr(self, "_active_right_idx", 0))
        if self.tab_downloader is not None:
            self.tab_downloader.apply_theme(mode)
        if self.tab_content is not None:
            self.tab_content.apply_theme(mode)
        if self.tab_social is not None:
            self.tab_social.apply_theme(mode)
        if hasattr(self, "tab_queue"):
            self.tab_queue.apply_theme(mode)

    # ------------------------------------------------------------------ Voice Catalog & Live Preview
    def _on_target_lang_changed(self):
        self._refresh_voice_combo()
        self._update_default_output()
        # Refresh per-row voice dropdowns while preserving speaker tags
        segs = self._collect_segments()
        if segs:
            self._populate_table(segs)

    def _refresh_voice_combo(self):
        lang_code = self.cb_tgt.currentData() or "vi"
        voices = get_voices_for_lang(lang_code)
        self.cb_voice_pick.clear()
        for v in voices:
            nm_lo = v.name.lower()
            if "ông lão" in nm_lo:
                icon = "👴"
            elif "bà lão" in nm_lo:
                icon = "👵"
            elif "nam trung niên" in nm_lo:
                icon = "🧔"
            elif "nữ trung niên" in nm_lo:
                icon = "👩‍💼"
            elif v.gender == "child":
                icon = "🧒"
            elif v.gender == "female":
                icon = "👩"
            else:
                icon = "👨"
            self.cb_voice_pick.addItem(f"{icon} {v.name}", encode_voice_spec(v))

    def _sync_process_mode_ui(self):
        pmode = self.cb_process_mode.currentData() or "dub_audio"
        is_ocr_only = pmode == "ocr_sub_only"
        is_ocr_any = pmode in ("ocr_sub_only", "ocr_sub_dub")

        self.w_tts_section.setVisible(not is_ocr_only)
        self.lbl_ocr_mode_tip.setVisible(is_ocr_any)

        if is_ocr_only:
            self.chk_blur.setChecked(True)
            self.chk_burn.setChecked(True)
            self.btn_analyze.setText("🔍 1. Quét chữ phụ đề && Dịch")
            self.btn_render.setText("📝 2. Xóa sub cũ && Ghép phụ đề mới")
        elif pmode == "ocr_sub_dub":
            self.chk_blur.setChecked(True)
            self.chk_burn.setChecked(True)
            self.btn_analyze.setText("🔍 1. Quét chữ phụ đề && Dịch")
            self.btn_render.setText("🎬 2. Xuất video từ bảng lời thoại")
        else:
            self.btn_analyze.setText("🔍 1. Phân tích && Dịch kịch bản")
            self.btn_render.setText("🎬 2. Xuất video từ bảng lời thoại")

        self._update_default_output()

    def _sync_tts_engine_ui(self):
        eng = self.cb_tts_engine.currentData() or "omnivoice"
        is_omni = eng == "omnivoice"
        is_vn = eng == "vieneu_vi"
        is_gem_live = eng == "gemini_live"
        is_vv = eng == "voicevox"
        is_st = eng == "supertonic_ko"
        self.w_omni_box.setVisible(is_omni)
        if hasattr(self, "w_vieneu_box"):
            self.w_vieneu_box.setVisible(is_vn)
        if hasattr(self, "w_gemini_box"):
            self.w_gemini_box.setVisible(is_gem_live)
        if hasattr(self, "w_voicevox_box"):
            self.w_voicevox_box.setVisible(is_vv)
        if hasattr(self, "w_supertonic_box"):
            self.w_supertonic_box.setVisible(is_st)
        self.w_edge_box.setVisible(not (is_omni or is_vn or is_gem_live or is_vv or is_st))
        preset = self.cb_omni_preset.currentData() or "design_auto"
        self.w_omni_ref_row.setVisible(is_omni and preset == "clone_file")
        if is_vn:
            vn_p = self.cb_vieneu_voice.currentData() or "vn:auto_roles"
            self.cb_diarize_mode.setEnabled(vn_p == "vn:auto_roles")
        elif is_gem_live:
            gv = self.cb_gemini_voice.currentData() or "auto_roles"
            self.cb_diarize_mode.setEnabled(gv == "auto_roles")
        elif is_vv:
            vv_p = self.cb_voicevox_voice.currentData() or "vv:auto_roles"
            self.cb_diarize_mode.setEnabled(vv_p == "vv:auto_roles")
        elif is_st:
            st_p = self.cb_supertonic_voice.currentData() or "st2:auto_roles"
            self.cb_diarize_mode.setEnabled(st_p == "st2:auto_roles")
        else:
            self.cb_diarize_mode.setEnabled((not is_omni) or (preset in ("design_auto", "clone_auto")))

    def _sync_audio_mix_ui(self):
        amode = self.cb_audio_mix.currentData() or "clean_bgm"
        keep_orig_voice = amode in ("voiceover_duck", "sep_blend")
        self.sp_orig_duck_pct.setVisible(keep_orig_voice)
        self.chk_demucs.setChecked(amode in ("clean_bgm", "sep_blend"))
        if hasattr(self, "cb_sep_mode"):
            self.cb_sep_mode.setEnabled(amode in ("clean_bgm", "sep_blend"))

    def _on_quick_duck_pct_changed(self, pct_val: int):
        self.sp_orig_vol.blockSignals(True)
        self.sp_orig_vol.setValue(round(pct_val / 100.0, 2))
        self.sp_orig_vol.blockSignals(False)

    def _on_adv_orig_vol_changed(self, flt_val: float):
        if flt_val >= 0.05:
            self.sp_orig_duck_pct.blockSignals(True)
            self.sp_orig_duck_pct.setValue(int(np.clip(round(flt_val * 100), 5, 75)))
            self.sp_orig_duck_pct.blockSignals(False)

    def _browse_omni_ref(self):
        p, _ = QFileDialog.getOpenFileName(
            self,
            "Chọn file giọng nói mẫu (3–10 giây rõ lời)",
            "",
            "Âm thanh / Video (*.wav *.mp3 *.m4a *.ogg *.flac *.mp4);;Tất cả (*.*)",
        )
        if p:
            self.ed_omni_ref.setText(p)

    def _play_voice_preview(self):
        eng = self.cb_tts_engine.currentData() or "omnivoice"
        lang_code = self.cb_tgt.currentData() or "vi"
        sample_txt = SAMPLE_PREVIEW_TEXT.get(lang_code, SAMPLE_PREVIEW_TEXT["en"])
        sp_val = float(self.sp_speech_speed.value())
        pitch_val = int(self.sp_voice_pitch.value()) if hasattr(self, "sp_voice_pitch") else 0

        if eng == "omnivoice":
            preset = self.cb_omni_preset.currentData() or "design_auto"
            ref_path = self.ed_omni_ref.text().strip()
            if preset == "clone_file" and (not ref_path or not os.path.isfile(ref_path)):
                QMessageBox.information(
                    self,
                    "Chưa chọn file giọng mẫu",
                    "Vui lòng bấm '📂 Chọn mẫu...' trước khi nghe thử chế độ Clone từ file.",
                )
                return
            self.btn_preview_omni.setEnabled(False)
            self.btn_preview_omni.setText("⏳ Đang tạo...")
            self._preview_worker = VoicePreviewWorker(
                engine="omnivoice",
                voice_or_preset=preset,
                text=sample_txt,
                target_lang=lang_code,
                ref_audio_path=ref_path,
                use_gpu=self.chk_gpu.isChecked(),
                omni_steps=int(self.cb_omni_steps.currentData() or 16),
                speech_speed=sp_val,
                pitch_hz=pitch_val,
            )
        elif eng == "gemini_live":
            if not gemini_translate.parse_api_keys(auth.get_account_gemini_key()):
                if not self._open_gemini_key_dialog():
                    return
            gv_preset = self.cb_gemini_voice.currentData() or "Puck"
            self.btn_preview_omni.setEnabled(False)
            self.btn_preview_omni.setText("⏳ Đang tạo...")
            self._preview_worker = VoicePreviewWorker(
                engine="gemini_live",
                voice_or_preset=gv_preset,
                text=sample_txt,
                target_lang=lang_code,
                speech_speed=sp_val,
                pitch_hz=pitch_val,
            )
        elif eng == "vieneu_vi":
            vn_sample = SAMPLE_PREVIEW_TEXT["vi"]
            vn_preset = self.cb_vieneu_voice.currentData() or "vn:Thiện Minh"
            self.btn_preview_omni.setEnabled(False)
            self.btn_preview_omni.setText("⏳ Đang tải/tạo...")
            self._preview_worker = VoicePreviewWorker(
                engine="vieneu_vi",
                voice_or_preset=vn_preset,
                text=vn_sample,
                target_lang="vi",
                use_gpu=self.chk_gpu.isChecked(),
                speech_speed=sp_val,
                pitch_hz=pitch_val,
            )
        elif eng in ("voicevox", "supertonic_ko"):
            jk_lang = "ja" if eng == "voicevox" else "ko"
            jk_sample = SAMPLE_PREVIEW_TEXT.get(jk_lang, sample_txt)
            jk_preset = (
                (self.cb_voicevox_voice.currentData() or "vv:13")
                if eng == "voicevox"
                else (self.cb_supertonic_voice.currentData() or "st2:M1")
            )
            self.btn_preview_omni.setEnabled(False)
            self.btn_preview_omni.setText("⏳ Đang tải/tạo...")
            self._preview_worker = VoicePreviewWorker(
                engine=eng,
                voice_or_preset=jk_preset,
                text=jk_sample,
                target_lang=jk_lang,
                use_gpu=self.chk_gpu.isChecked(),
                speech_speed=sp_val,
                pitch_hz=pitch_val,
            )
        else:
            voice_spec = self.cb_voice_pick.currentData()
            if not voice_spec:
                return
            self.btn_preview_voice.setEnabled(False)
            self.btn_preview_voice.setText("⏳ Đang tạo...")
            self._preview_worker = VoicePreviewWorker(
                engine="edge",
                voice_or_preset=voice_spec,
                text=sample_txt,
                target_lang=lang_code,
                speech_speed=sp_val,
                pitch_hz=pitch_val,
            )

        self._preview_worker.done_sig.connect(self._on_voice_preview_done)
        self._preview_worker.start()

    def _on_voice_preview_done(self, ok: bool, err: str):
        self.btn_preview_voice.setEnabled(True)
        self.btn_preview_voice.setText("🔊 Nghe thử")
        self.btn_preview_omni.setEnabled(True)
        self.btn_preview_omni.setText("🔊 Nghe thử")
        if not ok:
            QMessageBox.warning(self, "Lỗi nghe thử giọng", f"Không tạo được giọng mẫu:\n{err}")

    # ------------------------------------------------------------------ Account Security & Auto-Updater
    def _run_heartbeat_check(self, startup_strict: bool = False):
        if self._signing_out:
            return
        if self._verify_worker and self._verify_worker.isRunning():
            return
        self._verify_worker = SessionVerifyWorker(startup_strict=bool(startup_strict))
        self._verify_worker.result_sig.connect(self._on_heartbeat_result)
        self._verify_worker.start()

    def _on_heartbeat_result(self, ok: bool, msg: str, startup_strict: bool = False):
        if self._signing_out:
            return
        if ok:
            self._refresh_gemini_badge()
            return
        # On startup_strict=True, ANY failure (disabled, deleted, machine lock, expired token, or offline) revokes immediately!
        if startup_strict or any(k in msg for k in ("khóa", "vô hiệu hóa", "tồn tại", "hết hiệu lực", "MÁY KHÁC", "Chưa đăng nhập")):
            self._force_kick_to_login(msg or "Phiên đăng nhập cần xác thực lại.")

    def _force_kick_to_login(self, reason_msg: str):
        if self._signing_out:
            return
        self._signing_out = True
        self._auth_timer.stop()
        if self.worker and self.worker.isRunning():
            self.worker.cancel()
            self.worker.wait(1500)
        if self.batch_worker and self.batch_worker.isRunning():
            self.batch_worker.cancel()
            self.batch_worker.wait(1500)
        auth.logout()
        if self._tray is not None:
            self._tray.dispose()
            self._tray = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self.hide()
        self.logout_requested.emit(reason_msg)

    def _logout_clicked(self):
        ret = QMessageBox.question(
            self,
            "Xác nhận đăng xuất",
            "Bạn có chắc chắn muốn đăng xuất khỏi tài khoản hiện tại?\n"
            "(Sau khi đăng xuất, bạn sẽ phải đăng nhập lại để sử dụng ứng dụng).",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if ret == QMessageBox.Yes:
            self._force_kick_to_login("Đã đăng xuất tài khoản thành công.")

    @staticmethod
    def _open_nvidia_driver_page():
        import webbrowser
        webbrowser.open("https://www.nvidia.com/Download/index.aspx")

    def _copy_machine_id(self):
        mid = auth.get_short_machine_id()
        QApplication.clipboard().setText(mid)
        QMessageBox.information(self, "Mã thiết bị", f"Đã sao chép Mã thiết bị vào bộ nhớ tạm:\n\n{mid}")

    def _refresh_gemini_badge(self):
        has_key = bool(gemini_translate.parse_api_keys(auth.get_account_gemini_key()))
        if has_key:
            self.btn_gemini_key.setText("🔑 Gemini API: Đã lưu")
            self.btn_gemini_key.setStyleSheet(
                "QPushButton { background: #064e3b; color: #6ee7b7; border: 1px solid #059669; "
                "padding: 5px 10px; border-radius: 7px; font-weight: bold; font-size: 12px; }"
                "QPushButton:hover { background: #065f46; color: #ffffff; }"
            )
        else:
            self.btn_gemini_key.setText("🔑 Nhập Gemini API")
            self.btn_gemini_key.setStyleSheet(
                "QPushButton { background: #78350f; color: #fde68a; border: 1px solid #d97706; "
                "padding: 5px 10px; border-radius: 7px; font-weight: bold; font-size: 12px; }"
                "QPushButton:hover { background: #92400e; color: #ffffff; }"
            )

    def _open_gemini_key_dialog(self) -> bool:
        dlg = GeminiKeyDialog(self)
        res = dlg.exec() == QDialog.Accepted
        self._refresh_gemini_badge()
        return res

    def _ensure_gemini_key_if_needed(self, settings: Settings, will_translate: bool) -> bool:
        need_gem = (
            (will_translate and settings.translation_engine == "gemini")
            or settings.tts_engine == "gemini_live"
            or settings.whisper_model == "gemini-transcribe"
        )
        if not need_gem:
            return True
        if gemini_translate.parse_api_keys(auth.get_account_gemini_key()):
            return True
        QMessageBox.information(
            self,
            "Cần nhập khóa Gemini API",
            "Bạn đang chọn tính năng sử dụng Gemini AI (Dịch kịch bản / Giọng Gemini 4 Live / Gemini Transcribe).\n"
            "Vui lòng nhập khóa Gemini API của bạn (khóa sẽ được tự động lưu theo tài khoản).",
        )
        self._open_gemini_key_dialog()
        return bool(gemini_translate.parse_api_keys(auth.get_account_gemini_key()))

    def _check_updates(self, silent: bool = False):
        if self._signing_out:
            return
        if self._pending_update_info and self._pending_update_info.get("has_update") and not silent:
            dlg = updater.UpdateDialog(APP_VERSION, self._pending_update_info, self)
            dlg.exec()
            return

        if not silent:
            self.btn_check_upd.setEnabled(False)
            self.btn_check_upd.setText("⏳ Đang kiểm tra...")

        self._upd_worker = updater.UpdateCheckWorker(APP_VERSION)
        self._upd_worker.finished_sig.connect(lambda res, s=silent: self._on_update_checked(res, s))
        self._upd_worker.start()

    def _on_update_checked(self, res: dict, silent: bool):
        self.btn_check_upd.setEnabled(True)
        err = res.get("error", "")

        if err == "NO_REPO_CONFIGURED":
            self.btn_check_upd.setText("🔄 Kiểm tra cập nhật")
            if not silent:
                QMessageBox.information(
                    self,
                    "Chưa cấu hình kho cập nhật",
                    "Chưa thiết lập kho GitHub nhận bản cập nhật.",
                )
            return

        if err:
            self.btn_check_upd.setText("🔄 Kiểm tra cập nhật")
            if not silent:
                QMessageBox.warning(self, "Kiểm tra cập nhật", err)
            return

        if res.get("has_update"):
            self._pending_update_info = res
            latest = res.get("latest_version", "")
            self.btn_check_upd.setText(f"🚀 Cập nhật v{latest}!")
            self.btn_check_upd.setStyleSheet(
                "QPushButton { background: #dcfce7; color: #15803d; border: 1px solid #86efac; "
                "padding: 5px 12px; border-radius: 6px; font-weight: bold; font-size: 12px; }"
                "QPushButton:hover { background: #bbf7d0; }"
            )
            dlg = updater.UpdateDialog(APP_VERSION, res, self)
            dlg.exec()
        else:
            self.btn_check_upd.setText("🔄 Kiểm tra cập nhật")
            if not silent:
                QMessageBox.information(
                    self,
                    "Đã là bản mới nhất",
                    f"✅ Bạn đang sử dụng phiên bản mới nhất (v{APP_VERSION})!",
                )

    # ------------------------------------------------------------------ Video & Preview
    def _collect_active_project_dirs(self) -> list[str]:
        dirs: list[str] = []
        if self.video_path:
            dirs.append(str(Path(self.video_path).parent))
        if hasattr(self, "ed_output") and self.ed_output.text().strip():
            dirs.append(str(Path(self.ed_output.text().strip()).parent))
        if getattr(self, "batch_studio", None) is not None:
            b_out = self.batch_studio.ed_batch_out.text().strip()
            if b_out:
                dirs.append(b_out)
        return dirs

    def _start_silent_storage_hygiene(self):
        if self._signing_out:
            return
        extra_d = self._collect_active_project_dirs()

        def _bg_clean():
            try:
                from dubber import storage_optimizer
                storage_optimizer.run_silent_startup_hygiene(extra_dirs=extra_d)
            except Exception:
                pass

        threading.Thread(target=_bg_clean, name="VD-DiskHygiene", daemon=True).start()

    def _open_storage_optimizer_dialog(self):
        from dubber import storage_optimizer
        storage_optimizer.open_storage_optimizer_dialog(
            parent=self,
            extra_dirs=self._collect_active_project_dirs(),
            log_fn=self._log,
            theme_mode=getattr(self, "_theme_mode", "light"),
        )

    def _browse_video(self):
        start_dir = str(Path(self.video_path).parent) if (self.video_path and os.path.exists(self.video_path)) else ""
        p, _ = QFileDialog.getOpenFileName(
            self, "Chọn video đầu vào", start_dir,
            "Video (*.mp4 *.mkv *.mov *.avi *.webm *.flv *.m4v *.ts);;Tất cả (*.*)"
        )
        if p:
            self._load_video(p)

    def _browse_output(self):
        p, _ = QFileDialog.getSaveFileName(self, "Lưu video đầu ra", self.ed_output.text(), "MP4 Video (*.mp4)")
        if p:
            self.ed_output.setText(p)
            self.btn_out_dir.setToolTip(f"Nơi lưu hiện tại:\n{p}\n(Bấm để đổi nơi lưu)")

    def _load_video(self, path: str):
        try:
            info = media.get_cached_probe(path) or media.probe(path)
        except Exception as e:
            QMessageBox.critical(self, "Lỗi đọc video", str(e))
            return
        self.video_path = str(Path(path).resolve())
        self.video_info = info
        self.ed_input.setText(self.video_path)

        dur = info["duration"]
        self.lbl_meta.setText(
            f"📐 {info['width']}×{info['height']}  ·  🎞 {info['fps']:.2f} fps  ·  "
            f"⏱ {_fmt_mmss(dur)} ({dur:.1f}s)  ·  🔊 {'Có âm thanh' if info['has_audio'] else 'Không có âm thanh (Chỉ hình)'}"
        )
        if not info["has_audio"] and (self.cb_process_mode.currentData() or "dub_audio") == "dub_audio":
            idx_ocr = self.cb_process_mode.findData("ocr_sub_only")
            if idx_ocr >= 0:
                self.cb_process_mode.setCurrentIndex(idx_ocr)
                self._log("ℹ Video không có âm thanh — đã tự động chuyển sang chế độ 'Chỉ dịch phụ đề chữ trên video (OCR)'.")
        self._update_default_output()

        if self._cap is not None:
            self._cap.release()
        self._cap = cv2.VideoCapture(self.video_path)
        self.slider_time.setEnabled(True)
        self.btn_test_blur.setEnabled(True)
        self.slider_time.setValue(min(200, 1000))
        self._on_scrub(self.slider_time.value())

        proj = pipeline.load_project(self.video_path)
        if proj:
            ps = proj.get("settings") or {}
            if "sub_region_top" in ps and "sub_region_bottom" in ps:
                self.preview.set_roi(
                    float(ps.get("sub_region_left", 0.02)),
                    float(ps.get("sub_region_top", 0.72)),
                    float(ps.get("sub_region_right", 0.98)),
                    float(ps.get("sub_region_bottom", 0.98)),
                    emit=True,
                )
            if "speech_speed" in ps:
                try:
                    self.sp_speech_speed.setValue(float(np.clip(float(ps["speech_speed"]), 0.70, 1.50)))
                except Exception:
                    pass
            if "diarization_mode" in ps:
                idx_dm = self.cb_diarize_mode.findData(str(ps["diarization_mode"]))
                if idx_dm >= 0:
                    self.cb_diarize_mode.setCurrentIndex(idx_dm)
            if "audio_mix_mode" in ps:
                idx_am = self.cb_audio_mix.findData(str(ps["audio_mix_mode"]))
                if idx_am >= 0:
                    self.cb_audio_mix.setCurrentIndex(idx_am)
            if "original_vocals_volume" in ps:
                try:
                    ov = float(ps["original_vocals_volume"])
                    if ov >= 0.05:
                        self.sp_orig_duck_pct.setValue(int(np.clip(round(ov * 100), 5, 75)))
                except Exception:
                    pass
            if proj.get("segments"):
                self._populate_table(proj["segments"])
                self._log(f"📂 Đã tải lại bản dịch lưu sẵn ({len(proj['segments'])} câu).")
            else:
                self.table.setRowCount(0)
                self._refresh_script_count_badge()
        else:
            self.table.setRowCount(0)
            self._refresh_script_count_badge()

    def _update_default_output(self):
        if not self.video_path:
            return
        tgt = self.cb_tgt.currentData() or "vi"
        pmode = self.cb_process_mode.currentData() or "dub_audio"
        suffix = "sub" if pmode == "ocr_sub_only" else "dub"
        vp = Path(self.video_path)
        out_str = str(vp.with_name(f"{vp.stem}_{tgt}_{suffix}.mp4"))
        self.ed_output.setText(out_str)
        self.btn_out_dir.setToolTip(f"Nơi lưu hiện tại:\n{out_str}\n(Bấm để đổi tên hoặc thư mục xuất ra)")

    def _read_current_frame(self):
        if self._cap is None or not self.video_info:
            return None, 0.0
        dur = max(0.01, self.video_info["duration"])
        t = (self.slider_time.value() / 1000.0) * dur
        self._cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return None, t
        return frame, t

    def _on_scrub(self, _val):
        dur = float((self.video_info or {}).get("duration", 0.0) or 0.0)
        t = (self.slider_time.value() / 1000.0) * max(0.01, dur)
        self.lbl_time.setText(f"{_fmt_mmss(t)} / {_fmt_mmss(dur)}")
        self._scrub_timer.start(20)

    def _flush_scrub_frame(self):
        frame, t = self._read_current_frame()
        dur = float((self.video_info or {}).get("duration", 0.0) or 0.0)
        self.lbl_time.setText(f"{_fmt_mmss(t)} / {_fmt_mmss(dur)}")
        if frame is not None:
            self._draw_scan_region_and_show(frame)

    def _on_preview_roi_changed(self, left: float, top: float, right: float, bottom: float):
        li = int(round(left * 100))
        ti = int(round(top * 100))
        ri = int(round(right * 100))
        bi = int(round(bottom * 100))
        for sp, val in (
            (self.sp_reg_left, li),
            (self.sp_reg_right, ri),
            (self.sp_reg_top, ti),
            (self.sp_reg_bot, bi),
        ):
            sp.blockSignals(True)
            sp.setValue(val)
            sp.blockSignals(False)
        self.lbl_roi_info.setText(f"🎯 Khung quét: X {li}%→{ri}% · Y {ti}%→{bi}%")

    def _style_wm_buttons(self, mode: str | None = None):
        m = mode or getattr(self, "_theme_mode", "light")
        if hasattr(self, "btn_draw_wm"):
            if self.btn_draw_wm.isChecked():
                self.btn_draw_wm.setStyleSheet(
                    "QPushButton { background: #ea580c; color: #ffffff; border: 1px solid #c2410c; "
                    "border-radius: 6px; padding: 2px 8px; font-size: 11px; font-weight: 700; }"
                )
            else:
                self.btn_draw_wm.setStyleSheet(ui_theme.btn_subtle_css(m, font_px=11, pad="2px 8px"))
        if hasattr(self, "btn_auto_wm"):
            self.btn_auto_wm.setStyleSheet(ui_theme.btn_subtle_css(m, font_px=11, pad="2px 8px"))
        if hasattr(self, "btn_clear_wm"):
            self.btn_clear_wm.setStyleSheet(ui_theme.btn_danger_css(m, font_px=11, pad="2px 7px"))

    def _toggle_draw_wm_mode(self, checked: bool):
        self.preview.set_draw_wm_mode(bool(checked))
        self._style_wm_buttons()
        if checked:
            self.lbl_meta.setText("🚫 Chế độ vẽ khung xóa Logo: Kéo chuột vẽ khung màu cam lên góc logo · Chuột phải vào khung cam để xóa.")

    def _on_wm_boxes_changed(self, boxes: list):
        n = len(boxes or [])
        self.btn_clear_wm.setVisible(n > 0)
        self.btn_clear_wm.setText(f"✕ Xoá ({n})")
        if n > 0:
            self._log(f"🚫 Đang đặt {n} vùng xóa Logo tĩnh (bấm '🔍 Thử xóa sub' để xem thử kết quả xóa Logo ngay).")

    def _auto_detect_static_logos(self):
        if not self.video_path or not os.path.isfile(self.video_path):
            QMessageBox.information(self, "Chưa nạp video", "Hãy chọn video trước khi dùng '🔍 Tự dò Logo'.")
            return
        try:
            from dubber import watermark
            sub_roi = self.preview.get_roi()
            boxes = watermark.detect_static_corner_logos(self.video_path, sub_roi=sub_roi, log=self._log)
            if not boxes:
                QMessageBox.information(
                    self,
                    "Chưa thấy Logo tĩnh rõ rệt",
                    "Không tự dò thấy logo cố định ở 4 góc.\n"
                    "👉 Bạn có thể bấm '🚫 Vẽ xóa Logo' để kéo vẽ khung màu cam trực tiếp lên vị trí logo, "
                    "hoặc tích '🔄 Bám WM chạy' nếu là watermark chạy/nhảy góc.",
                )
                return
            self.preview.set_wm_boxes(boxes, emit=True)
            self.lbl_meta.setText(f"🔍 Đã tự dò {len(boxes)} vùng Logo góc! Bấm '🔍 Thử xóa sub' để kiểm tra kết quả xóa.")
        except Exception as e:
            QMessageBox.warning(self, "Lỗi tự dò Logo", str(e))

    def _reset_roi_box(self):
        self.preview.set_roi(0.02, 0.72, 0.98, 0.98, emit=True)

    def _refresh_preview_overlay(self):
        if self.sp_reg_left.value() >= self.sp_reg_right.value() - 7:
            self.sp_reg_right.blockSignals(True)
            self.sp_reg_right.setValue(min(100, self.sp_reg_left.value() + 8))
            self.sp_reg_right.blockSignals(False)
        if self.sp_reg_top.value() >= self.sp_reg_bot.value() - 4:
            self.sp_reg_bot.blockSignals(True)
            self.sp_reg_bot.setValue(min(100, self.sp_reg_top.value() + 5))
            self.sp_reg_bot.blockSignals(False)
        l = self.sp_reg_left.value() / 100.0
        r = self.sp_reg_right.value() / 100.0
        t = self.sp_reg_top.value() / 100.0
        b = self.sp_reg_bot.value() / 100.0
        self.preview.set_roi(l, t, r, b, emit=False)
        self.lbl_roi_info.setText(
            f"🎯 Khung quét: X {self.sp_reg_left.value()}%→{self.sp_reg_right.value()}% · "
            f"Y {self.sp_reg_top.value()}%→{self.sp_reg_bot.value()}%"
        )

    def _draw_scan_region_and_show(self, frame: np.ndarray):
        self.preview.set_frame(frame)

    def _preview_blur_frame(self):
        frame, t = self._read_current_frame()
        if frame is None:
            return
        try:
            from dubber.subtitles import (
                Blurrer,
                _detect_boxes_with_engine,
                _get_ocr_engine,
                _merge_lines,
                get_roi_bounds,
                recognize_crop_rapidocr,
            )

            if self._ocr_detector is None:
                self._ocr_detector = _get_ocr_engine()
            engine = self._ocr_detector
            settings = self._collect_settings()

            h, w = frame.shape[:2]
            scale = 1.0
            small = frame
            if w > 960:
                nw = 960
                nh = int(round(h * nw / w))
                small = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
                scale = w / nw
            sh, sw = small.shape[:2]
            x0, y0, x1, y1 = get_roi_bounds(settings, sw, sh)
            custom_x = (settings.sub_region_left > 0.05) or (settings.sub_region_right < 0.95)
            crop = small[y0:y1, x0:x1]
            boxes = []
            if crop.size:
                for bx1, by1, bx2, by2 in _detect_boxes_with_engine(engine, crop):
                    bh = by2 - by1
                    bw = bx2 - bx1
                    if 0.015 * sh <= bh <= 0.24 * sh and bw >= 0.85 * bh:
                        boxes.append([bx1 + x0, by1 + y0, bx2 + x0, by2 + y0])

            blocks = _merge_lines(boxes, W=sw, H=sh, custom_x_roi=custom_x) if boxes else []
            ocr_preview_txt = recognize_crop_rapidocr(engine, crop) if blocks else ""
            for B in blocks:
                B["rect"] = [v * scale for v in B["rect"]]
                B["line_h"] *= scale
            samples = [{"t": 0.0, "blocks": blocks}]
            blurrer = Blurrer(samples, 5.0, w, h, style=self.cb_blur_style.currentData())
            out = blurrer.apply(frame, 0.0)
            for rx1, ry1, rx2, ry2 in blurrer.rects_at(0.0):
                cv2.rectangle(out, (rx1, ry1), (rx2, ry2), (0, 210, 255), max(2, h // 360))
            wm_boxes = self.preview.get_wm_boxes()
            if wm_boxes:
                from dubber import watermark
                wm_m = self.cb_wm_method.currentData() or "telea"
                out = watermark.preview_frame_erasure(out, wm_boxes, method=wm_m, use_gpu=self.chk_gpu.isChecked(), log=self._log)
            self.preview.set_frame(out)
            txt_hint = f' — Chữ OCR sơ bộ: "{ocr_preview_txt}"' if ocr_preview_txt else ""
            wm_hint = f" + {len(wm_boxes)} vùng Logo ({self.cb_wm_method.currentData()})" if wm_boxes else ""
            self._log(f"🔍 Xem thử tại {t:.2f}s: đã xóa {len(blocks)} cụm phụ đề{wm_hint}{txt_hint}.")
        except Exception as e:
            QMessageBox.warning(self, "Lỗi xem thử OCR", str(e))

    # ------------------------------------------------------------------ Dialogue & Character Table
    def _refresh_script_count_badge(self):
        n = self.table.rowCount()
        self.btn_view_script.setText(f"📝 Kịch bản && Phân vai ({n})" if n > 0 else "📝 Kịch bản && Phân vai")

    def _populate_table(self, segments: list[dict]):
        self.table.setUpdatesEnabled(False)
        self.table.blockSignals(True)
        try:
            self.table.setRowCount(0)
            for seg in segments:
                self._insert_row(seg)
        finally:
            self.table.blockSignals(False)
            self.table.setUpdatesEnabled(True)
        self._refresh_script_count_badge()

    def _insert_row(self, seg: dict):
        r = self.table.rowCount()
        self.table.insertRow(r)
        start = float(seg.get("start", 0.0))
        end = float(seg.get("end", 0.0))
        gender = seg.get("gender", "male")
        spk = seg.get("speaker", "NAM_1" if gender == "male" else ("TRE_1" if gender == "child" else "NU_1"))
        spk_lbl = seg.get("speaker_label", "Nam 1" if gender == "male" else ("Trẻ em" if gender == "child" else "Nữ 1"))
        voice_ov = seg.get("voice_override", "auto")

        self.table.setItem(r, 0, QTableWidgetItem(f"{start:.2f}"))
        self.table.setItem(r, 1, QTableWidgetItem(f"{end:.2f}"))

        cb = QComboBox()
        # Full 7-Age & Multi-Character Role Presets (Child / Young / Middle-Aged / Elderly)
        role_options = [
            ("📝 Phụ đề OCR", ("female", "SUB_1", "📝 Phụ đề OCR", "auto")),
            ("👨 Nam trẻ 1 (Chính)", ("male", "NAM_1", "👨 Nam trẻ", "auto")),
            ("👨 Nam trẻ 2 (Phụ)", ("male", "NAM_2", "👨 Nam trẻ 2", "auto")),
            ("👨 Nam trẻ 3", ("male", "NAM_3", "👨 Nam trẻ 3", "auto")),
            ("🧔 Nam trung niên", ("male", "NAM_TRUNG", "🧔 Nam trung niên", "auto")),
            ("👴 Ông lão (Người già)", ("male", "ONG_LAO", "👴 Ông lão", "auto")),
            ("👩 Nữ trẻ 1 (Chính)", ("female", "NU_1", "👩 Nữ trẻ", "auto")),
            ("👩 Nữ trẻ 2 (Phụ)", ("female", "NU_2", "👩 Nữ trẻ 2", "auto")),
            ("👩 Nữ trẻ 3", ("female", "NU_3", "👩 Nữ trẻ 3", "auto")),
            ("👩‍💼 Nữ trung niên", ("female", "NU_TRUNG", "👩‍💼 Nữ trung niên", "auto")),
            ("👵 Bà lão (Người già)", ("female", "BA_LAO", "👵 Bà lão", "auto")),
            ("🧒 Trẻ em (Thiếu nhi)", ("child", "TRE_1", "🧒 Trẻ em", "auto")),
        ]
        selected_idx = 1  # Default Nam trẻ 1 when unspecified
        for idx, (label, meta) in enumerate(role_options):
            cb.addItem(label, meta)
            if voice_ov in ("", "auto") and meta[1] == spk:
                selected_idx = idx

        # Also allow picking a specific neural voice directly on any individual line!
        lang_code = self.cb_tgt.currentData() or "vi"
        for v in get_voices_for_lang(lang_code):
            spec = encode_voice_spec(v)
            short_nm = v.name.split("—")[0].strip()
            cb.addItem(f"🎙 {short_nm}", (v.gender, spk, spk_lbl, spec))
            if voice_ov == spec:
                selected_idx = cb.count() - 1

        cb.setCurrentIndex(selected_idx)
        self.table.setCellWidget(r, 2, cb)

        it_src = QTableWidgetItem(seg.get("text", ""))
        self.table.setItem(r, 3, it_src)
        self.table.setItem(r, 4, QTableWidgetItem(seg.get("translation", "")))

    def _collect_segments(self) -> list[dict]:
        segs = []
        for r in range(self.table.rowCount()):
            try:
                start = float(self.table.item(r, 0).text())
                end = float(self.table.item(r, 1).text())
            except (ValueError, AttributeError):
                continue
            cb = self.table.cellWidget(r, 2)
            meta = cb.currentData() if isinstance(cb, QComboBox) else ("male", "NAM_1", "Nam 1", "auto")
            gender, spk, spk_lbl, voice_ov = meta
            src_txt = self.table.item(r, 3).text().strip() if self.table.item(r, 3) else ""
            trn_txt = self.table.item(r, 4).text().strip() if self.table.item(r, 4) else ""
            if end > start:
                segs.append({
                    "start": start,
                    "end": end,
                    "gender": gender,
                    "speaker": spk,
                    "speaker_label": spk_lbl,
                    "voice_override": voice_ov,
                    "text": src_txt,
                    "translation": trn_txt,
                })
        segs.sort(key=lambda s: s["start"])
        return segs

    def _add_segment_row(self):
        last_end = 0.0
        if self.table.rowCount() > 0:
            try:
                last_end = float(self.table.item(self.table.rowCount() - 1, 1).text())
            except Exception:
                pass
        self._insert_row({"start": last_end + 0.15, "end": last_end + 2.65, "gender": "male", "speaker": "NAM_1"})
        self._refresh_script_count_badge()

    def _del_segment_row(self):
        rows = sorted({i.row() for i in self.table.selectedIndexes()}, reverse=True)
        for r in rows:
            self.table.removeRow(r)
        self._refresh_script_count_badge()

    def _bulk_set_role(self, spk_code: str):
        count = 0
        for r in range(self.table.rowCount()):
            cb = self.table.cellWidget(r, 2)
            if isinstance(cb, QComboBox):
                for i in range(cb.count()):
                    meta = cb.itemData(i)
                    if isinstance(meta, tuple) and len(meta) >= 4 and meta[1] == spk_code and meta[3] == "auto":
                        cb.setCurrentIndex(i)
                        count += 1
                        break
        if count:
            lbl = "Nam 1" if spk_code == "NAM_1" else "Nữ 1"
            self._log(f"🔁 Đã đồng bộ toàn bộ {count} câu thoại về cùng 1 vai [{lbl}].")

    def _save_edits(self):
        if not self.video_path:
            return
        segs = self._collect_segments()
        s = self._collect_settings()
        proj = pipeline.load_project(self.video_path) or {}
        pipeline.save_project(self.video_path, s, segs, proj.get("source_lang", s.source_lang))
        self._log(f"💾 Đã lưu {len(segs)} câu thoại & phân vai vào project.json.")

    def _jump_to_segment(self, row: int, _col: int):
        if not self.video_info:
            return
        try:
            t = float(self.table.item(row, 0).text())
            dur = max(0.01, self.video_info["duration"])
            self.slider_time.setValue(int(np.clip(t / dur * 1000, 0, 1000)))
        except Exception:
            pass

    # ------------------------------------------------------------------ Single Video Execution
    def _collect_settings(self) -> Settings:
        l, t, r, b = self.preview.get_roi()
        dmode = self.cb_diarize_mode.currentData() or "auto_multi"
        vmode_map = {
            "auto_multi": "auto_character",
            "single_auto": "auto",
            "force_male": "male",
            "force_female": "female",
            "custom_fixed": "custom",
        }
        amode = self.cb_audio_mix.currentData() or "clean_bgm"
        sep_on = amode in ("clean_bgm", "sep_blend")
        orig_v = (float(self.sp_orig_duck_pct.value()) / 100.0) if amode in ("voiceover_duck", "sep_blend") else 0.0
        return Settings(
            process_mode=self.cb_process_mode.currentData() or "dub_audio",
            source_lang=self.cb_src.currentData(),
            target_lang=self.cb_tgt.currentData(),
            whisper_model=self.cb_whisper.currentData(),
            translation_engine=self.cb_trans_engine.currentData(),
            offline_llm_model=self.cb_offline_llm.currentData() or "qwen2.5-3b",
            translation_style=self.cb_trans_style.currentData(),
            translation_notes=self.ed_trans_notes.text().strip(),
            gemini_fallback_nllb=self.chk_gem_fallback.isChecked(),
            nllb_model=self.cb_nllb.currentData(),
            use_gpu=self.chk_gpu.isChecked(),
            separate_vocals=sep_on,
            audio_mix_mode=amode,
            separator_mode=self.cb_sep_mode.currentData() or "demucs",
            original_vocals_volume=orig_v,
            dub_volume=float(self.sp_dub_vol.value()),
            speech_speed=float(self.sp_speech_speed.value()),
            voice_pitch_hz=int(self.sp_voice_pitch.value()) if hasattr(self, "sp_voice_pitch") else 0,
            max_speedup=float(self.sp_speed.value()),
            min_gap_ms=int(self.sp_gap_ms.value()),
            keep_orig_audio_track=self.chk_keep_track2.isChecked(),
            tts_engine=self.cb_tts_engine.currentData() or "omnivoice",
            vieneu_preset=(self.cb_vieneu_voice.currentData() or "vn:auto_roles") if hasattr(self, "cb_vieneu_voice") else "vn:auto_roles",
            gemini_voice_preset=(self.cb_gemini_voice.currentData() or "auto_roles") if hasattr(self, "cb_gemini_voice") else "auto_roles",
            voicevox_preset=(self.cb_voicevox_voice.currentData() or "vv:auto_roles") if hasattr(self, "cb_voicevox_voice") else "vv:auto_roles",
            supertonic_ko_preset=(self.cb_supertonic_voice.currentData() or "st2:auto_roles") if hasattr(self, "cb_supertonic_voice") else "st2:auto_roles",
            omnivoice_preset=self.cb_omni_preset.currentData() or "design_auto",
            omnivoice_ref_audio=self.ed_omni_ref.text().strip(),
            omnivoice_steps=int(self.cb_omni_steps.currentData() or 16),
            diarization_mode=dmode,
            voice_mode=vmode_map.get(dmode, "auto_character"),
            custom_voice=self.cb_voice_pick.currentData() or "",
            blur_old_subs=self.chk_blur.isChecked(),
            burn_new_subs=self.chk_burn.isChecked(),
            sub_style_mode=self.cb_sub_style_mode.currentData() or "standard",
            save_external_srt=self.chk_save_ext_srt.isChecked(),
            sub_region_left=float(l),
            sub_region_right=float(r),
            sub_region_top=float(t),
            sub_region_bottom=float(b),
            ocr_fps=float(self.sp_ocr_fps.value()),
            blur_style=self.cb_blur_style.currentData(),
            sub_font_size=int(self.sp_fontsize.value()),
            sub_place_on_old=self.chk_place_old.isChecked(),
            sub_bg_box=self.chk_sub_bg.isChecked(),
            remove_watermarks=bool(self.preview.get_wm_boxes()) or self.chk_wm_moving.isChecked(),
            wm_boxes=self.preview.get_wm_boxes(),
            wm_auto_static=False,
            wm_auto_moving=self.chk_wm_moving.isChecked(),
            wm_method=self.cb_wm_method.currentData() or "telea",
            reup_enabled=self.chk_reup_on.isChecked(),
            reup_aspect=self.cb_reup_aspect.currentData() or "9:16",
            reup_layout=self.cb_reup_layout.currentData() or "blur_pad",
            reup_logo_path=self.ed_reup_logo.text().strip(),
            reup_gen_post_txt=self.chk_gen_post_txt.isChecked(),
        )

    def _get_current_ai_prefs(self) -> tuple[str, str]:
        eng = self.cb_trans_engine.currentData() or "gemini"
        ai_m = "offline_llm" if eng == "offline_llm" else "gemini"
        return ai_m, (self.cb_offline_llm.currentData() or "qwen2.5-3b")

    def _refresh_omni_presets_combo(self):
        cur = self.cb_omni_preset.currentData() if self.cb_omni_preset.count() else "design_auto"
        self.cb_omni_preset.blockSignals(True)
        self.cb_omni_preset.clear()
        for pid, plabel, _inst, _gen in omnivoice_tts.OMNIVOICE_PRESETS:
            self.cb_omni_preset.addItem(plabel, pid)
        for sv in voice_recorder.list_saved_voices():
            self.cb_omni_preset.addItem(f"🎙 Giọng của tôi: {sv['name']} ({sv.get('duration', 0):.1f}s)", f"myvoice:{sv['id']}")
        idx = self.cb_omni_preset.findData(cur)
        if idx >= 0:
            self.cb_omni_preset.setCurrentIndex(idx)
        self.cb_omni_preset.blockSignals(False)

    def _refresh_vieneu_presets_combo(self):
        if not hasattr(self, "cb_vieneu_voice"):
            return
        cur = self.cb_vieneu_voice.currentData() if self.cb_vieneu_voice.count() else "vn:auto_roles"
        self.cb_vieneu_voice.blockSignals(True)
        self.cb_vieneu_voice.clear()
        for vn_id, vn_lbl, _vn_g in vieneu_tts.VIENEU_PRESETS:
            self.cb_vieneu_voice.addItem(vn_lbl, vn_id)
        for sv in voice_recorder.list_saved_voices():
            self.cb_vieneu_voice.addItem(
                f"🎙 Giọng của tôi (VieNeu 48kHz Clone): {sv['name']} ({sv.get('duration', 0):.1f}s)",
                f"vn:myvoice:{sv['id']}",
            )
        idx = self.cb_vieneu_voice.findData(cur)
        if idx >= 0:
            self.cb_vieneu_voice.setCurrentIndex(idx)
        self.cb_vieneu_voice.blockSignals(False)

    def _open_voice_recorder_dialog(self):
        dlg = studio_tabs.VoiceRecorderDialog(self)
        dlg.voices_changed.connect(self._refresh_omni_presets_combo)
        dlg.voices_changed.connect(self._refresh_vieneu_presets_combo)
        if self.tab_content is not None:
            dlg.voices_changed.connect(self.tab_content._populate_recap_voices)
        dlg.exec()

    def _browse_reup_logo(self):
        p, _ = QFileDialog.getOpenFileName(self, "Chọn ảnh Logo chèn góc", "", "Images (*.png *.jpg *.jpeg *.webp)")
        if p:
            self.ed_reup_logo.setText(p)

    def _on_input_url_entered(self):
        raw = self.ed_input.text().strip()
        if not raw:
            return
        if raw.startswith(("http://", "https://")):
            from dubber import content_tools
            self._log(f"🎞 Đã đẩy tác vụ tải liên kết vào Hàng Chờ: {raw}")
            encoder_queue.enqueue_task(
                category="🌐 Nạp Link Video",
                title=f"Tải link vào bàn dựng: {raw[:56]}",
                source_label=raw,
                preset_summary="Tải MP4 & nạp vào Tab Dịch & Lồng Tiếng",
                runner_fn=lambda log, progress, cancelled, u=raw: content_tools.resolve_input_media(
                    u, log=log, cancelled=cancelled
                ),
                is_gpu_heavy=False,
                on_complete_ui=lambda res: self._load_video(res[0]) if res and res[0] else None,
            )
        elif os.path.isfile(raw):
            self._load_video(raw)

    def _adv_dialog_open(self):
        self._adv_dialog.exec()

    def _receive_video_from_other_tab(self, path: str, auto_start: bool = False):
        if os.path.isfile(path):
            self._switch_workspace(0)
            self._load_video(path)
            if auto_start:
                QTimer.singleShot(300, lambda: self._start_worker("both"))

    def _enqueue_urls_from_trending(self, urls: list, auto_action: str):
        self._switch_workspace(1)
        if self.tab_downloader is not None:
            self.tab_downloader.enqueue_urls_batch(urls, auto_action=auto_action)

    def _on_extension_url_received(self, url: str, cookie_path: str):
        self.showNormal()
        self.raise_()
        self.activateWindow()
        self._switch_workspace(1)
        if self.tab_downloader is not None:
            self.tab_downloader.receive_external_url(url, cookie_path)

    def _validate_tts_settings(self, settings: Settings) -> bool:
        if getattr(settings, "process_mode", "dub_audio") == "ocr_sub_only":
            return True
        if settings.tts_engine == "omnivoice" and settings.omnivoice_preset == "clone_file":
            if not settings.omnivoice_ref_audio or not os.path.isfile(settings.omnivoice_ref_audio):
                QMessageBox.warning(
                    self,
                    "Chưa chọn file giọng mẫu",
                    "Bạn đang chọn chế độ OmniVoice 'Clone từ file giọng mẫu' nhưng chưa chọn file hợp lệ.\n"
                    "Vui lòng chọn file .wav / .mp3 (3–10 giây) hoặc đổi sang 'Tự động Clone giọng gốc nhân vật'.",
                )
                return False
        return True

    def _set_running_ui(self, running: bool):
        self.btn_analyze.setEnabled(not running)
        self.btn_render.setEnabled(not running)
        self.btn_both.setEnabled(not running)
        self.btn_cancel.setEnabled(True)

    def _start_worker(self, mode: str):
        if not self.video_path:
            QMessageBox.information(self, "Chưa chọn video", "Vui lòng chọn một file video đầu vào trước.")
            return
        segs = []
        if mode == "render":
            segs = self._collect_segments()
            if not segs:
                QMessageBox.information(
                    self,
                    "Chưa có bản dịch",
                    "Bảng lời thoại đang trống. Hãy bấm 'Bước 1: Phân tích & Dịch' hoặc 'ĐẨY VÀO HÀNG CHỜ DỊCH & LỒNG TIẾNG' trước.",
                )
                return

        settings = self._collect_settings()
        if not self._ensure_gemini_key_if_needed(settings, will_translate=(mode in ("analyze", "both"))):
            return
        if mode in ("render", "both") and not self._validate_tts_settings(settings):
            return

        vid_snap = str(self.video_path)
        settings_snap = copy.deepcopy(settings)
        segs_snap = copy.deepcopy(segs)
        out_snap = self.ed_output.text().strip() or None

        pmode = settings_snap.process_mode
        if pmode == "ocr_sub_only":
            prog_mode = {"analyze": "analyze_ocr", "render": "render_ocr", "both": "both_ocr"}.get(mode, "both_ocr")
        elif pmode == "ocr_sub_dub":
            prog_mode = {"analyze": "analyze_ocr", "render": "render", "both": "both_ocr_dub"}.get(mode, "both_ocr_dub")
        else:
            prog_mode = mode

        mode_names = {
            "analyze": "🔍 Bước 1: Phân tích & Dịch",
            "render": "🎬 Bước 2: Xuất Video",
            "both": "🎬 Dịch & Lồng Tiếng (A→Z)",
        }
        cat_label = mode_names.get(mode, "🎬 Dịch & Lồng Tiếng")
        tts_lbl = (
            "Chỉ Phụ Đề OCR"
            if pmode == "ocr_sub_only"
            else (
                "Gemini 4 Live"
                if settings_snap.tts_engine == "gemini_live"
                else ("OmniVoice AI" if settings_snap.tts_engine == "omnivoice" else "Edge Neural")
            )
        )
        preset_str = (
            f"{settings_snap.source_lang}→{settings_snap.target_lang} · {tts_lbl} · "
            f"{'GPU' if settings_snap.use_gpu else 'CPU'}"
        )

        def _run_dub_job(log_cb, prog_cb, cancel_cb):
            if auth.get_current_user() is not None:
                ok, auth_err = auth.verify_session_online()
                if not ok:
                    raise RuntimeError(f"AUTH_REVOKED::{auth_err}")

            def _wrapped_prog(st_name: str, frac: float):
                prog_cb(st_name, frac)

            cb = pipeline.Callbacks(log=log_cb, progress=_wrapped_prog, cancelled=cancel_cb)
            cur_segs = segs_snap
            src_lang = settings_snap.source_lang
            out_final = ""
            if mode in ("analyze", "both"):
                cur_segs, src_lang = pipeline.analyze(vid_snap, settings_snap, cb)
            if mode in ("render", "both"):
                out_final = str(pipeline.render(vid_snap, settings_snap, cur_segs, cb, output=out_snap) or "")
            return {
                "mode": mode,
                "video": vid_snap,
                "segments": cur_segs,
                "src_lang": src_lang,
                "out_path": out_final,
            }

        started_card = [False]

        def _on_prog_ui(pct: float, stage_lbl: str):
            if self.video_path == vid_snap:
                if not started_card[0]:
                    self.prog_card.start(prog_mode)
                    started_card[0] = True
                # Extract canonical stage prefix before " ("
                raw_st = stage_lbl.split(" (")[0].strip()
                frac = 0.0
                if "(" in stage_lbl and "%)" in stage_lbl:
                    try:
                        frac = float(stage_lbl.split("(")[-1].split("%")[0]) / 100.0
                    except Exception:
                        frac = pct / 100.0
                if raw_st:
                    self.prog_card.update_stage(raw_st, frac)

        def _on_done_ui(res: dict):
            if not isinstance(res, dict):
                return
            segs_out = res.get("segments") or []
            out_p = str(res.get("out_path") or "")
            if segs_out and self.video_path == vid_snap and mode in ("analyze", "both"):
                self._populate_table(segs_out)
                self._switch_right_view(0)
            if self.video_path == vid_snap and started_card[0]:
                self.prog_card.finish(cancelled=False)
            if out_p:
                self.last_output = out_p
                self.btn_open_out.setEnabled(True)
                self.btn_play_out.setEnabled(True)
                self._status_bar.showMessage(f"🎉 Đã xuất video thành công: {out_p}", 12000)

        def _on_err_ui(err_str: str):
            if err_str.startswith("AUTH_REVOKED::"):
                reason = err_str.split("AUTH_REVOKED::", 1)[1]
                self._force_kick_to_login(reason)
                return
            if self.video_path == vid_snap and started_card[0]:
                if err_str == "CANCELLED":
                    self.prog_card.finish(cancelled=True)
                else:
                    self.prog_card.fail()

        encoder_queue.enqueue_task(
            category=cat_label,
            title=Path(vid_snap).name,
            source_label=vid_snap,
            preset_summary=preset_str,
            runner_fn=_run_dub_job,
            output_target=out_snap or "",
            stage_plan=prog_mode,
            is_gpu_heavy=True,
            on_complete_ui=_on_done_ui,
            on_error_ui=_on_err_ui,
            on_progress_ui=_on_prog_ui,
        )

    def _cancel_worker(self):
        if self.worker is not None and self.worker.isRunning():
            self._was_cancelled = True
            self.worker.cancel()
            return
        self._switch_workspace(getattr(self, "_queue_ws_idx", 5))

    def _log(self, msg: str):
        s = str(msg)
        self._global_logs.append(s)
        if len(self._global_logs) > 4000:
            self._global_logs = self._global_logs[-2500:]
        self._pending_log_lines.append(s)
        if not self._log_flush_timer.isActive():
            self._log_flush_timer.start(45)

    def _flush_pending_logs(self):
        if not self._pending_log_lines:
            return
        chunk = "\n".join(self._pending_log_lines)
        self._pending_log_lines.clear()
        self.txt_log.appendPlainText(chunk)
        if self._logs_dialog is not None and self._logs_dialog.isVisible():
            self._logs_dialog.append_line(chunk)

    def _on_analyzed(self, segments: list, _src_lang: str):
        self._populate_table(segments)
        self._switch_right_view(0)

    def _on_finished(self, out_path: str):
        self._set_running_ui(False)
        cancelled = getattr(self, "_was_cancelled", False) and not out_path
        self.prog_card.finish(cancelled=cancelled)
        if out_path:
            self.last_output = out_path
            self.btn_open_out.setEnabled(True)
            self.btn_play_out.setEnabled(True)
            QMessageBox.information(self, "Xuất video hoàn tất", f"🎉 Video đã được xuất thành công tại:\n{out_path}")

    def _on_error(self, err: str):
        self._set_running_ui(False)
        if err.startswith("AUTH_REVOKED::"):
            reason = err.split("AUTH_REVOKED::", 1)[1]
            self._force_kick_to_login(reason)
            return
        self.prog_card.fail()
        QMessageBox.critical(self, "Lỗi xử lý video", err)

    def _open_output_folder(self):
        target = self.last_output or self.ed_output.text().strip()
        if target and os.path.exists(target):
            subprocess.Popen(["explorer", "/select,", str(Path(target).resolve())])
        elif self.video_path:
            subprocess.Popen(["explorer", str(Path(self.video_path).parent)])

    # ------------------------------------------------------------------ Batch Operations
    def _batch_add_paths(self, paths: list[str]):
        existing = {
            self.batch_table.item(r, 5).text()
            for r in range(self.batch_table.rowCount())
            if self.batch_table.item(r, 5)
        }
        for p in paths:
            p_str = str(Path(p).resolve())
            if p_str in existing or not os.path.exists(p_str):
                continue
            r = self.batch_table.rowCount()
            self.batch_table.insertRow(r)

            dur_str = "..."
            try:
                cached = media.get_cached_probe(p_str)
                if cached is not None:
                    dur_str = _fmt_mmss(cached.get("duration", 0.0))
            except Exception:
                pass

            self.batch_table.setItem(r, 0, QTableWidgetItem(str(r + 1)))
            self.batch_table.setItem(r, 1, QTableWidgetItem(Path(p_str).name))
            self.batch_table.setItem(r, 2, QTableWidgetItem(dur_str))
            it_status = QTableWidgetItem("⏳ Chờ xử lý")
            it_status.setForeground(QColor("#6b7280"))
            self.batch_table.setItem(r, 3, it_status)

            prog = QProgressBar()
            prog.setRange(0, 100)
            prog.setValue(0)
            prog.setTextVisible(True)
            self.batch_table.setCellWidget(r, 4, prog)

            self.batch_table.setItem(r, 5, QTableWidgetItem(p_str))
            existing.add(p_str)

        self.lbl_batch_status.setText(f"📋 Danh sách sẵn sàng: {self.batch_table.rowCount()} video")

    def _batch_add_files(self):
        self._switch_workspace(4)
        if self.batch_studio is not None:
            self.batch_studio.add_local_files_dialog()

    def _batch_add_folder(self):
        from dubber import storage_optimizer
        folder = QFileDialog.getExistingDirectory(self, "Chọn thư mục chứa video")
        if folder:
            paths = []
            for root, dirs, files in os.walk(folder):
                dirs[:] = [d for d in dirs if not storage_optimizer.is_ignored_walk_dir(d)]
                for f in files:
                    fp = str(Path(root) / f)
                    if storage_optimizer.is_valid_scannable_video(fp):
                        paths.append(fp)
            if paths:
                self._batch_add_paths(paths)

    def _batch_remove_selected(self):
        rows = sorted({idx.row() for idx in self.batch_table.selectedIndexes()}, reverse=True)
        for r in rows:
            self.batch_table.removeRow(r)
        for r in range(self.batch_table.rowCount()):
            self.batch_table.setItem(r, 0, QTableWidgetItem(str(r + 1)))
        self.lbl_batch_status.setText(f"📋 Danh sách sẵn sàng: {self.batch_table.rowCount()} video")

    def _batch_clear(self):
        self.batch_table.setRowCount(0)
        self.lbl_batch_status.setText("Danh sách trống")
        self.progress_batch.setValue(0)
        self.lbl_batch_pct.setText("0%")

    def _batch_browse_out_dir(self):
        d = QFileDialog.getExistingDirectory(self, "Chọn thư mục lưu video kết quả")
        if d:
            self.ed_batch_out.setText(d)

    def _batch_open_output_dir(self):
        d = self.ed_batch_out.text().strip()
        if d and os.path.exists(d):
            subprocess.Popen(["explorer", str(Path(d).resolve())])
        elif self.batch_table.rowCount() > 0:
            first_path = self.batch_table.item(0, 5).text()
            subprocess.Popen(["explorer", str(Path(first_path).parent)])

    def _batch_start(self):
        total = self.batch_table.rowCount()
        if total == 0:
            QMessageBox.information(self, "Danh sách trống", "Vui lòng thêm ít nhất 1 video vào danh sách.")
            return

        items = []
        for r in range(total):
            p = self.batch_table.item(r, 5).text()
            items.append({"path": p, "row": r})
            it_status = self.batch_table.item(r, 3)
            if it_status:
                it_status.setText("⏳ Chờ xử lý")
                it_status.setForeground(QColor("#6b7280"))
            prog = self.batch_table.cellWidget(r, 4)
            if isinstance(prog, QProgressBar):
                prog.setValue(0)

        settings = self._collect_settings()
        if not self._ensure_gemini_key_if_needed(settings, will_translate=True):
            return
        if not self._validate_tts_settings(settings):
            return
        out_dir = self.ed_batch_out.text().strip()

        self.btn_batch_start.setEnabled(False)
        self.btn_batch_stop.setEnabled(True)
        self.progress_batch.setValue(0)
        self.lbl_batch_pct.setText("0%")
        self.txt_batch_log.clear()

        self.batch_worker = BatchWorker(items, settings, out_dir=out_dir)
        self.batch_worker.item_started.connect(self._on_batch_item_started)
        self.batch_worker.item_progress.connect(self._on_batch_item_progress)
        self.batch_worker.item_finished.connect(self._on_batch_item_finished)
        self.batch_worker.item_error.connect(self._on_batch_item_error)
        self.batch_worker.batch_finished.connect(self._on_batch_finished)
        self.batch_worker.auth_revoked.connect(self._force_kick_to_login)
        self.batch_worker.log_sig.connect(self.txt_batch_log.appendPlainText)
        self.batch_worker.start()

    def _batch_cancel(self):
        if self.batch_worker:
            self.batch_worker.cancel()
            self.lbl_batch_status.setText("⏹ Đang dừng danh sách...")

    def _on_batch_item_started(self, idx: int, fname: str):
        total = self.batch_table.rowCount()
        self.lbl_batch_status.setText(f"🔵 Đang xử lý video [{idx + 1}/{total}]: {fname}")
        it_status = self.batch_table.item(idx, 3)
        if it_status:
            it_status.setText("Khởi tạo...")
            it_status.setForeground(QColor("#2563eb"))

    def _on_batch_item_progress(self, idx: int, stage: str, mapped_frac: float):
        it_status = self.batch_table.item(idx, 3)
        if it_status:
            it_status.setText(stage)
        prog = self.batch_table.cellWidget(idx, 4)
        if isinstance(prog, QProgressBar):
            prog.setValue(int(np.clip(round(mapped_frac * 100), 0, 99)))

        total = max(1, self.batch_table.rowCount())
        overall_pct = ((idx + mapped_frac) / total) * 100.0
        self.progress_batch.setValue(int(np.clip(round(overall_pct * 10), 0, 995)))
        self.lbl_batch_pct.setText(f"{int(round(overall_pct))}%")

    def _on_batch_item_finished(self, idx: int, _out_path: str):
        it_status = self.batch_table.item(idx, 3)
        if it_status:
            it_status.setText("✅ Hoàn thành")
            it_status.setForeground(QColor("#16a34a"))
        prog = self.batch_table.cellWidget(idx, 4)
        if isinstance(prog, QProgressBar):
            prog.setValue(100)
        total = max(1, self.batch_table.rowCount())
        pct = int(round(((idx + 1) / total) * 100))
        self.progress_batch.setValue(pct * 10)
        self.lbl_batch_pct.setText(f"{pct}%")

    def _on_batch_item_error(self, idx: int, _err: str):
        it_status = self.batch_table.item(idx, 3)
        if it_status:
            it_status.setText("❌ Gặp lỗi")
            it_status.setForeground(QColor("#dc2626"))

    def _on_batch_finished(self, success_cnt: int, fail_cnt: int):
        self.btn_batch_start.setEnabled(True)
        self.btn_batch_stop.setEnabled(False)
        self.progress_batch.setValue(1000)
        self.lbl_batch_pct.setText("100%")
        self.lbl_batch_status.setText(f"✅ Hoàn tất danh sách: {success_cnt} thành công · {fail_cnt} lỗi")
        QMessageBox.information(
            self,
            "Hoàn tất danh sách",
            f"Đã xử lý xong toàn bộ danh sách video!\n\n"
            f"• Thành công: {success_cnt} video\n"
            f"• Lỗi: {fail_cnt} video",
        )

    # ------------------------------------------------------------------ Tray & Window Lifecycle
    def _setup_tray(self):
        try:
            from dubber.tray import TrayIcon
            self._tray = TrayIcon(self)
            self._tray.show()
        except Exception:
            self._tray = None

    def _show_about(self):
        QMessageBox.about(
            self,
            f"Về Video Dubber Studio v{APP_VERSION}",
            f"<h3>🎬 Video Dubber Studio v{APP_VERSION}</h3>"
            "<p>Giải pháp dịch thuật chuẩn văn phong, nhận diện nhân vật Viterbi HMM, Clone giọng OmniVoice AI, Tóm tắt phim cắt cảnh 1.0x và thay thế phụ đề chuyên nghiệp.</p>"
            "<ul>"
            "<li><b>Nhận diện giọng & Phân vai Viterbi HMM (v3.3):</b> Chống nhảy vai Nam/Nữ/Trẻ em giữa chừng, triệt tiêu nhân đôi quãng tám và hỗ trợ khóa cứng 1 người thuyết minh xuyên suốt</li>"
            "<li><b>Chỉnh tốc độ giọng đọc linh hoạt (0.70x – 1.50x):</b> Hỗ trợ tăng/giảm tốc độ đọc mượt mà trên cả OmniVoice AI, Edge Neural TTS, Nghe thử & Tóm tắt phim</li>"
            "<li><b>Tóm tắt phim cắt cảnh 1.0x chống chóng mặt:</b> Chọn nhiều phân cảnh tốc độ thật 1.0x sáng rõ khớp từng câu kể thay vì tua nhanh khung hình</li>"
            "<li><b>Adaptive Turbo Engine:</b> Băng thông dải ROI giảm 96% RAM + Quét OCR song song siêu tốc thích ứng mọi cấu hình GPU/CPU</li>"
            "<li><b>Dịch kịch bản chuẩn văn phong:</b> Google Gemini AI (8 Model Cao ➜ Thấp), Qwen Offline & NLLB-200</li>"
            "<li><b>Bảo mật & Tự cập nhật:</b> Khóa thiết bị Firebase thời gian thực + GitHub Auto-Update</li>"
            "</ul>",
        )

    def closeEvent(self, ev):
        if not self._signing_out:
            bs_run = (
                self.batch_studio is not None
                and self.batch_studio._run_worker is not None
                and self.batch_studio._run_worker.isRunning()
            )
            q_run = hasattr(self, "tab_queue") and self.tab_queue.has_active_work()
            if (self.worker and self.worker.isRunning()) or (self.batch_worker and self.batch_worker.isRunning()) or bs_run or q_run:
                ret = QMessageBox.question(
                    self,
                    "Đang xử lý tác vụ",
                    "Hàng Chờ đang có tiến trình đang chạy hoặc tạm dừng. Bạn có chắc chắn muốn hủy và đóng ứng dụng không?",
                    QMessageBox.Yes | QMessageBox.No,
                    QMessageBox.No,
                )
                if ret != QMessageBox.Yes:
                    ev.ignore()
                    return
                if self.worker:
                    self.worker.cancel()
                    self.worker.wait(1500)
                if self.batch_worker:
                    self.batch_worker.cancel()
                    self.batch_worker.wait(1500)
                if bs_run:
                    self.batch_studio._run_worker.cancel()
                    self.batch_studio._run_worker.wait(1500)

        try:
            is_max = bool(self.isMaximized())
            ui_theme.save_ui_pref("win_max", is_max)
            if not is_max:
                ui_theme.save_ui_pref("win_w", int(self.width()))
                ui_theme.save_ui_pref("win_h", int(self.height()))
            ui_theme.save_ui_pref("sidebar_collapsed", bool(getattr(self, "_sidebar_collapsed", False)))
        except Exception:
            pass
        if hasattr(self, "tab_queue"):
            self.tab_queue.shutdown_all()

        self._auth_timer.stop()
        if hasattr(self, "_ext_bridge") and self._ext_bridge is not None:
            self._ext_bridge.stop()
        llm_engine.stop_offline_llm_server()
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        if self._tray is not None:
            self._tray.dispose()
            self._tray = None
        super().closeEvent(ev)


# =============================================================================
# INSTANT STUDIO SPLASH & SESSION CONTROLLER (<1.0s LAUNCH + STRICT AUTH GATE)
# =============================================================================
class StartupSplash(QFrame):
    """Lightweight frameless Studio Splash shown immediately (<0.2s) while MainWindow mounts."""

    def __init__(self):
        super().__init__(None, Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.SplashScreen)
        self.setFixedSize(440, 188)
        self.setStyleSheet(
            "QFrame { background-color: #09090b; border: 1.5px solid #14b8a6; border-radius: 14px; }"
        )
        lay = QVBoxLayout(self)
        lay.setContentsMargins(26, 24, 26, 22)
        lay.setSpacing(8)

        lbl_title = QLabel(f"🎬 Video Dubber Studio v{APP_VERSION}")
        lbl_title.setFont(QFont("Segoe UI", 15, QFont.Bold))
        lbl_title.setStyleSheet("color: #f8fafc; border: none; background: transparent;")

        lbl_sub = QLabel("Studio Dịch Thuật · Lồng Tiếng Đa Nhân Vật · Sáng Tạo AI")
        lbl_sub.setStyleSheet("color: #5eead4; font-size: 12px; font-weight: 600; border: none; background: transparent;")

        self.lbl_state = QLabel("⚡ Đang mở nhanh bàn dựng Studio...")
        self.lbl_state.setStyleSheet("color: #a1a1aa; font-size: 12px; border: none; background: transparent;")

        bar = QProgressBar()
        bar.setRange(0, 0)
        bar.setFixedHeight(6)
        bar.setTextVisible(False)
        bar.setStyleSheet(
            "QProgressBar { background: #18181b; border: none; border-radius: 3px; }"
            "QProgressBar::chunk { background: #14b8a6; border-radius: 3px; }"
        )

        lay.addWidget(lbl_title)
        lay.addWidget(lbl_sub)
        lay.addStretch(1)
        lay.addWidget(self.lbl_state)
        lay.addWidget(bar)

        scr = QApplication.primaryScreen()
        if scr is not None:
            geo = scr.availableGeometry()
            self.move(geo.center().x() - self.width() // 2, geo.center().y() - self.height() // 2)


class AppSessionController:
    def __init__(self, app: QApplication):
        self.app = app
        self.win: MainWindow | None = None

    def start(self, splash: StartupSplash | None = None):
        # Fast-path: if a valid Windows-DPAPI hardware-bound session exists on this PC (~2ms),
        # open MainWindow immediately (<1s) AND trigger mandatory online Firebase verification at 0ms!
        has_local, _email, _uid = auth.has_saved_local_session()
        if has_local:
            if splash is not None:
                splash.lbl_state.setText("⚡ Đang dựng giao diện & đồng bộ GPU...")
                self.app.processEvents()
            self._open_main_window(splash=splash, verify_startup_async=True)
        else:
            if splash is not None:
                splash.close()
                splash.deleteLater()
            self._prompt_login(initial_message="")

    def _prompt_login(self, initial_message: str = ""):
        if self.win is not None:
            self.win.close()
            self.win.deleteLater()
            self.win = None

        dlg = LoginDialog(initial_message=initial_message)
        if dlg.exec() == QDialog.Accepted and auth.get_current_user() is not None:
            self._open_main_window(verify_startup_async=False)
        else:
            # User cancelled login or failed verification -> terminate process completely!
            auth.logout()
            self.app.quit()
            sys.exit(0)

    def _open_main_window(self, splash: StartupSplash | None = None, verify_startup_async: bool = False):
        self.win = MainWindow()
        self.win.logout_requested.connect(self._on_logout_requested)
        self.win.show()
        if splash is not None:
            splash.close()
            splash.deleteLater()
        self.win.raise_()
        self.win.activateWindow()
        if verify_startup_async:
            # Immediately verify account active status & 1-machine lock online against Firebase!
            self.win._run_heartbeat_check(startup_strict=True)

    def _on_logout_requested(self, reason_msg: str):
        # Defer to next event loop tick so MainWindow finishes closing cleanly
        QTimer.singleShot(50, lambda m=reason_msg: self._prompt_login(initial_message=m))


def main():
    if "--self-test-gpu" in sys.argv:
        import json as _json
        idx = sys.argv.index("--self-test-gpu")
        out_p = Path(sys.argv[idx + 1]) if idx + 1 < len(sys.argv) else (Path(tempfile.gettempdir()) / "vd_gpu_selftest.json")
        logs: list[str] = []
        from dubber import gpu_accel
        ok_dml = gpu_accel.ensure_directml_ort(log=logs.append)
        import onnxruntime as _ort
        provs = gpu_accel.get_ort_gpu_providers(use_gpu=True, log=logs.append)
        prof = hw_profile.get_hw_profile()
        report = {
            "version": APP_VERSION,
            "frozen": bool(getattr(sys, "frozen", False)),
            "ort_file": getattr(_ort, "__file__", ""),
            "available_providers": _ort.get_available_providers(),
            "selected_providers": provs,
            "ensure_directml_ok": ok_dml,
            "hw_badge": prof.badge_text,
            "logs": logs,
        }
        out_p.write_text(_json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        sys.exit(0)

    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(True)
    app.setWindowIcon(_app_icon())

    splash = StartupSplash()
    splash.show()
    app.processEvents()

    controller = AppSessionController(app)
    controller.start(splash=splash)
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
