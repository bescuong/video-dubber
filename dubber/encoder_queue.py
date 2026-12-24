"""Centralized Adobe Media Encoder-Style Task Queue (`dubber/encoder_queue.py`).

Every processing, dubbing, rendering, downloading, batch, or AI studio action across all tabs pushes a
`QueueJob` into this unified Queue Manager instead of blocking the originating tab:
- Master Queue Transport: `▶ Bắt đầu Hàng Chờ` (Start/Resume), `⏸ Tạm dừng` (Real-time OS child-process
  `NtSuspendProcess` + Python thread gate -> instant 0% CPU/GPU pause!), `⏹ Dừng` (Safe Cancel).
- Per-Job Controls: Pause/Resume, Move Top / Up / Down, Retry / Duplicate, Per-Job Log Viewer,
  Built-in Video Player (`▶ Xem`), Show in Explorer (`📂`), and 1-Click Send to Dubber.
- Smart GPU VRAM Semaphore: Serializes heavy GPU AI jobs on <8.5 GB GPUs while allowing concurrent
  network downloads when parallel slots > 1.
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import traceback
from typing import Any, Callable, Optional

from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from . import hw_profile, pipeline, video_player

PREFS_PATH = (
    Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
    / "VideoDubber"
    / "encoder_queue_prefs.json"
)

# Multi-stage progress plans matching `pipeline.py` canonical stage names
_STAGE_PLANS: dict[str, list[tuple[str, float]]] = {
    "analyze": [
        (pipeline.STAGE_SEPARATE, 0.28),
        (pipeline.STAGE_ASR, 0.34),
        (pipeline.STAGE_DIARIZE, 0.14),
        (pipeline.STAGE_TRANSLATE, 0.24),
    ],
    "analyze_ocr": [
        (pipeline.STAGE_OCR, 0.70),
        (pipeline.STAGE_TRANSLATE, 0.30),
    ],
    "render": [
        (pipeline.STAGE_TTS, 0.38),
        (pipeline.STAGE_MIX, 0.06),
        (pipeline.STAGE_OCR, 0.20),
        (pipeline.STAGE_RENDER, 0.36),
    ],
    "render_ocr": [
        (pipeline.STAGE_OCR, 0.25),
        (pipeline.STAGE_RENDER, 0.75),
    ],
    "both": [
        (pipeline.STAGE_SEPARATE, 0.14),
        (pipeline.STAGE_ASR, 0.16),
        (pipeline.STAGE_DIARIZE, 0.07),
        (pipeline.STAGE_TRANSLATE, 0.11),
        (pipeline.STAGE_TTS, 0.20),
        (pipeline.STAGE_MIX, 0.04),
        (pipeline.STAGE_OCR, 0.10),
        (pipeline.STAGE_RENDER, 0.18),
    ],
    "both_ocr": [
        (pipeline.STAGE_OCR, 0.42),
        (pipeline.STAGE_TRANSLATE, 0.18),
        (pipeline.STAGE_RENDER, 0.40),
    ],
    "both_ocr_dub": [
        (pipeline.STAGE_OCR, 0.30),
        (pipeline.STAGE_TRANSLATE, 0.14),
        (pipeline.STAGE_TTS, 0.26),
        (pipeline.STAGE_MIX, 0.05),
        (pipeline.STAGE_RENDER, 0.25),
    ],
}

_SUSPENDABLE_WORKER_EXES = {
    "ffmpeg.exe",
    "ffprobe.exe",
    "main.exe",
    "yt-dlp.exe",
    "aria2c.exe",
    "gallery-dl.exe",
}


# =============================================================================
# 1. WIN32 CHILD PROCESS SUSPEND / RESUME (0% CPU & GPU REAL-TIME PAUSE)
# =============================================================================
if sys.platform == "win32":
    class _PROCESSENTRY32W(ctypes.Structure):
        _fields_ = [
            ("dwSize", ctypes.wintypes.DWORD),
            ("cntUsage", ctypes.wintypes.DWORD),
            ("th32ProcessID", ctypes.wintypes.DWORD),
            ("th32DefaultHeapID", ctypes.c_size_t),
            ("th32ModuleID", ctypes.wintypes.DWORD),
            ("cntThreads", ctypes.wintypes.DWORD),
            ("th32ParentProcessID", ctypes.wintypes.DWORD),
            ("pcPriClassBase", ctypes.c_long),
            ("dwFlags", ctypes.wintypes.DWORD),
            ("szExeFile", ctypes.c_wchar * 260),
        ]


def _list_suspendable_child_pids(root_pid: Optional[int] = None) -> list[int]:
    """Return active child worker PIDs (`ffmpeg.exe`, `main.exe`, `yt-dlp.exe`) spawned by this process."""
    if sys.platform != "win32":
        return []
    my_pid = int(root_pid or os.getpid())
    TH32CS_SNAPPROCESS = 0x00000002
    k32 = ctypes.windll.kernel32
    snap = k32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
    if snap in (-1, 0xFFFFFFFF, ctypes.c_void_p(-1).value):
        return []
    try:
        pe = _PROCESSENTRY32W()
        pe.dwSize = ctypes.sizeof(_PROCESSENTRY32W)
        parent_map: dict[int, tuple[int, str]] = {}
        if k32.Process32FirstW(snap, ctypes.byref(pe)):
            while True:
                parent_map[int(pe.th32ProcessID)] = (int(pe.th32ParentProcessID), str(pe.szExeFile or "").lower())
                if not k32.Process32NextW(snap, ctypes.byref(pe)):
                    break

        descendants: list[int] = []
        for pid, (ppid, exe_name) in parent_map.items():
            if pid == my_pid:
                continue
            # Walk up parent chain up to 4 levels
            cur_p = ppid
            is_child = False
            for _ in range(4):
                if cur_p == my_pid:
                    is_child = True
                    break
                nxt = parent_map.get(cur_p)
                if not nxt or nxt[0] == cur_p:
                    break
                cur_p = nxt[0]
            if is_child and exe_name in _SUSPENDABLE_WORKER_EXES:
                descendants.append(pid)
        return descendants
    except Exception:
        return []
    finally:
        k32.CloseHandle(snap)


def _nt_suspend_or_resume_pid(pid: int, suspend: bool) -> bool:
    if sys.platform != "win32" or pid <= 0 or pid == os.getpid():
        return False
    PROCESS_SUSPEND_RESUME = 0x0800
    k32 = ctypes.windll.kernel32
    ntdll = ctypes.windll.ntdll
    h = k32.OpenProcess(PROCESS_SUSPEND_RESUME, False, int(pid))
    if not h:
        return False
    try:
        rc = ntdll.NtSuspendProcess(h) if suspend else ntdll.NtResumeProcess(h)
        return rc == 0
    except Exception:
        return False
    finally:
        k32.CloseHandle(h)


# =============================================================================
# 2. QUEUE JOB MODEL & WORKER THREAD
# =============================================================================
def _fmt_duration(sec: float) -> str:
    s = max(0, int(round(sec)))
    if s >= 3600:
        return f"{s // 3600}:{(s % 3600) // 60:02d}:{s % 60:02d}"
    return f"{s // 60:02d}:{s % 60:02d}"


def _extract_output_path(res: Any, fallback: str = "") -> str:
    if isinstance(res, (str, Path)):
        s = str(res).strip()
        if s and (os.path.exists(s) or (":\\" in s or s.startswith("/"))):
            return s
    elif isinstance(res, (tuple, list)) and res:
        for item in res:
            if isinstance(item, (str, Path)):
                s = str(item).strip()
                if s and os.path.exists(s):
                    return s
    elif isinstance(res, dict):
        for k in ("output", "out_path", "speech", "video", "path"):
            v = res.get(k)
            if isinstance(v, (str, Path)) and os.path.exists(str(v)):
                return str(v)
    return fallback


@dataclass
class QueueJob:
    job_id: str
    category: str
    title: str
    source_label: str
    preset_summary: str
    runner_fn: Callable[[Callable[[str], None], Callable[[str, float], None], Callable[[], bool]], Any]
    output_target: str = ""
    stage_plan: str = ""                 # "" (linear 0..1) or key in _STAGE_PLANS
    is_gpu_heavy: bool = True
    on_complete_ui: Optional[Callable[[Any], None]] = None
    on_error_ui: Optional[Callable[[str], None]] = None
    on_progress_ui: Optional[Callable[[float, str], None]] = None
    status: str = "queued"               # "queued" | "running" | "paused" | "done" | "error" | "cancelled"
    progress_pct: float = 0.0
    stage_text: str = "⏳ Chờ chạy"
    created_at: float = field(default_factory=time.time)
    elapsed_sec: float = 0.0
    error_msg: str = ""
    logs: list[str] = field(default_factory=list)
    result_data: Any = None


class _QueueJobWorker(QThread):
    log_sig = Signal(str, str)                  # (job_id, line)
    progress_sig = Signal(str, float, str)      # (job_id, pct_0_100, stage_label)
    done_sig = Signal(str, object, str)         # (job_id, result_obj, resolved_out_path)
    failed_sig = Signal(str, str, bool)         # (job_id, err_msg, was_cancelled)

    def __init__(self, job: QueueJob, gpu_sem: threading.Semaphore):
        super().__init__()
        self.job = job
        self.gpu_sem = gpu_sem
        self._resume_evt = threading.Event()
        self._resume_evt.set()
        self._cancel_flag = False
        self._suspended_pids: set[int] = set()
        self._pid_lock = threading.Lock()
        self._active_run_t0: Optional[float] = None
        self._accum_sec: float = float(job.elapsed_sec or 0.0)

        plan_items = _STAGE_PLANS.get(job.stage_plan, [])
        self._stage_offsets: dict[str, tuple[float, float]] = {}
        acc_w = 0.0
        for s_name, w in plan_items:
            self._stage_offsets[s_name] = (acc_w, w)
            acc_w += w
        self._max_pct = 0.0

    def current_elapsed(self) -> float:
        base = self._accum_sec
        if self._active_run_t0 is not None and self._resume_evt.is_set():
            base += max(0.0, time.time() - self._active_run_t0)
        return base

    def pause_worker(self, suspend_os_children: bool = True) -> None:
        if not self._resume_evt.is_set():
            return
        if self._active_run_t0 is not None:
            self._accum_sec += max(0.0, time.time() - self._active_run_t0)
            self._active_run_t0 = None
        self._resume_evt.clear()
        if suspend_os_children:
            with self._pid_lock:
                for pid in _list_suspendable_child_pids():
                    if _nt_suspend_or_resume_pid(pid, suspend=True):
                        self._suspended_pids.add(pid)

    def resume_worker(self) -> None:
        with self._pid_lock:
            for pid in list(self._suspended_pids):
                _nt_suspend_or_resume_pid(pid, suspend=False)
            self._suspended_pids.clear()
        if not self._resume_evt.is_set():
            self._active_run_t0 = time.time()
            self._resume_evt.set()

    def cancel_worker(self) -> None:
        self._cancel_flag = True
        self.resume_worker()

    def _cooperative_gate(self) -> bool:
        while not self._resume_evt.is_set() and not self._cancel_flag:
            self._resume_evt.wait(0.15)
        return self._cancel_flag

    def run(self):
        acquired_gpu = False
        try:
            if self._cooperative_gate():
                self.failed_sig.emit(self.job.job_id, "Đã hủy", True)
                return

            if self.job.is_gpu_heavy:
                while not self._cancel_flag:
                    if self._cooperative_gate():
                        self.failed_sig.emit(self.job.job_id, "Đã hủy", True)
                        return
                    if self.gpu_sem.acquire(timeout=0.25):
                        acquired_gpu = True
                        break

            if self._cancel_flag:
                self.failed_sig.emit(self.job.job_id, "Đã hủy", True)
                return

            self._active_run_t0 = time.time()

            def _log_cb(msg: str):
                self._cooperative_gate()
                if msg:
                    self.log_sig.emit(self.job.job_id, str(msg))

            def _prog_cb(stage_or_frac: Any, frac_opt: Optional[float] = None):
                if self._cooperative_gate():
                    raise InterruptedError("Đã hủy tác vụ")
                if frac_opt is None and isinstance(stage_or_frac, (int, float)):
                    stage_name = ""
                    frac = float(stage_or_frac)
                else:
                    stage_name = str(stage_or_frac or "")
                    frac = float(frac_opt if frac_opt is not None else 0.0)
                frac = max(0.0, min(1.0, frac))

                if stage_name and stage_name in self._stage_offsets:
                    base_o, weight_o = self._stage_offsets[stage_name]
                    pct = (base_o + weight_o * frac) * 100.0
                elif self._stage_offsets and stage_name:
                    pct = max(self._max_pct, frac * 100.0)
                else:
                    pct = frac * 100.0

                self._max_pct = max(self._max_pct, min(99.4, pct))
                lbl = f"{stage_name} ({int(round(frac * 100))}%)" if stage_name else f"Đang xử lý ({int(round(self._max_pct))}%)"
                self.progress_sig.emit(self.job.job_id, self._max_pct, lbl)

            def _cancel_cb() -> bool:
                return self._cooperative_gate()

            res = self.job.runner_fn(_log_cb, _prog_cb, _cancel_cb)
            if self._cancel_flag:
                self.failed_sig.emit(self.job.job_id, "Đã hủy", True)
                return

            self.job.elapsed_sec = self.current_elapsed()
            out_resolved = _extract_output_path(res, self.job.output_target)
            self.done_sig.emit(self.job.job_id, res, out_resolved)
        except InterruptedError:
            self.job.elapsed_sec = self.current_elapsed()
            self.failed_sig.emit(self.job.job_id, "Đã hủy theo yêu cầu", True)
        except Exception as e:
            self.job.elapsed_sec = self.current_elapsed()
            msg = str(e).strip() or e.__class__.__name__
            if self._cancel_flag or msg.upper() == "CANCELLED" or "ĐÃ HỦY" in msg.upper():
                self.failed_sig.emit(self.job.job_id, "Đã hủy theo yêu cầu", True)
            else:
                tb_short = traceback.format_exc()[-1200:]
                self.log_sig.emit(self.job.job_id, f"❌ Chi tiết lỗi:\n{tb_short}")
                self.failed_sig.emit(self.job.job_id, msg, False)
        finally:
            self.resume_worker()
            if acquired_gpu:
                try:
                    self.gpu_sem.release()
                except Exception:
                    pass


# =============================================================================
# 3. GLOBAL SINGLETON HOOK FOR ALL TABS
# =============================================================================
_GLOBAL_QUEUE_TAB: Optional["EncoderQueueTab"] = None
_JOB_SEQ = 0


def register_queue_manager(tab: "EncoderQueueTab") -> None:
    global _GLOBAL_QUEUE_TAB
    _GLOBAL_QUEUE_TAB = tab


def get_queue_manager() -> Optional["EncoderQueueTab"]:
    return _GLOBAL_QUEUE_TAB


def enqueue_task(
    *,
    category: str,
    title: str,
    source_label: str,
    preset_summary: str,
    runner_fn: Callable[[Callable[[str], None], Callable[[str, float], None], Callable[[], bool]], Any],
    output_target: str = "",
    stage_plan: str = "",
    is_gpu_heavy: bool = True,
    on_complete_ui: Optional[Callable[[Any], None]] = None,
    on_error_ui: Optional[Callable[[str], None]] = None,
    on_progress_ui: Optional[Callable[[float, str], None]] = None,
    start_immediately: bool = False,
) -> Optional[QueueJob]:
    """Push any task from any tab into the unified Adobe Media Encoder Queue."""
    if _GLOBAL_QUEUE_TAB is None:
        return None
    return _GLOBAL_QUEUE_TAB.add_job(
        category=category,
        title=title,
        source_label=source_label,
        preset_summary=preset_summary,
        runner_fn=runner_fn,
        output_target=output_target,
        stage_plan=stage_plan,
        is_gpu_heavy=is_gpu_heavy,
        on_complete_ui=on_complete_ui,
        on_error_ui=on_error_ui,
        on_progress_ui=on_progress_ui,
        start_immediately=start_immediately,
    )


def enqueue_tasks_batch(
    specs: list[dict],
    start_immediately: bool = False,
) -> list[QueueJob]:
    """Atomically push a batch of 2–200 tasks into the Central Queue with a SINGLE table refresh & pump!"""
    if _GLOBAL_QUEUE_TAB is None or not specs:
        return []
    return _GLOBAL_QUEUE_TAB.add_jobs_batch(specs, start_immediately=start_immediately)


# =============================================================================
# 4. ADOBE MEDIA ENCODER STUDIO TAB WIDGET
# =============================================================================
class EncoderQueueTab(QWidget):
    queue_stats_changed = Signal(int, int, str)   # (waiting_plus_active, active_running, queue_state)
    job_enqueued_toast = Signal(str, int, bool)   # (job_title, waiting_count, is_running_now)
    send_to_dubber = Signal(str, bool)            # (video_path, auto_start)

    def __init__(self, append_global_log_fn: Optional[Callable[[str], None]] = None, parent=None):
        super().__init__(parent)
        self._global_log = append_global_log_fn or (lambda _m: None)
        self.jobs: list[QueueJob] = []
        self._workers: dict[str, _QueueJobWorker] = {}
        self._queue_state: str = "idle"  # "idle" | "running" | "paused"
        self._last_prog_ui_ts: dict[str, float] = {}
        self._last_prog_stage: dict[str, str] = {}
        self._last_log_ui_ts: float = 0.0

        prof = hw_profile.get_fast_ui_profile()
        gpu_slots = 2 if (prof.vram_gb >= 8.5 and not prof.low_cpu_mode) else 1
        self._gpu_sem = threading.Semaphore(gpu_slots)

        self._prefs = self._load_prefs()
        self._build_ui()

        self._tick_timer = QTimer(self)
        self._tick_timer.setInterval(1000)
        self._tick_timer.timeout.connect(self._on_second_tick)
        self._tick_timer.start()

    def _load_prefs(self) -> dict:
        try:
            if PREFS_PATH.is_file():
                return json.loads(PREFS_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
        return {"auto_start": False, "max_parallel": 1, "after_done": "none"}

    def _save_prefs(self) -> None:
        try:
            PREFS_PATH.parent.mkdir(parents=True, exist_ok=True)
            PREFS_PATH.write_text(
                json.dumps(
                    {
                        "auto_start": self.chk_auto_start.isChecked(),
                        "max_parallel": int(self.sp_parallel.value()),
                        "after_done": str(self.cb_after_done.currentData() or "none"),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        except Exception:
            pass

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)

        # ── 1. Top Adobe Media Encoder Master Transport & Live Monitor Card ──
        mon_card = QFrame()
        mon_card.setObjectName("StudioCard")
        mv = QVBoxLayout(mon_card)
        mv.setContentsMargins(16, 12, 16, 12)
        mv.setSpacing(9)

        top_bar = QHBoxLayout()
        top_bar.setSpacing(8)

        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        lbl_hdr = QLabel("🎞  Hàng Chờ Xử Lý Trung Tâm (Studio Media Encoder)")
        f_hdr = QFont()
        f_hdr.setPointSize(12)
        f_hdr.setBold(True)
        lbl_hdr.setFont(f_hdr)
        self.lbl_counts = QLabel("Tổng: 0  ·  ⏳ Chờ chạy: 0  ·  ▶ Đang chạy: 0  ·  ⏸ Tạm dừng: 0  ·  ✅ Hoàn tất: 0")
        self.lbl_counts.setStyleSheet("color: #64748b; font-size: 11.5px; font-weight: 600;")
        title_col.addWidget(lbl_hdr)
        title_col.addWidget(self.lbl_counts)
        top_bar.addLayout(title_col, 1)

        self.btn_start_queue = QPushButton("▶  Bắt đầu Hàng Chờ")
        self.btn_start_queue.setMinimumHeight(38)
        self.btn_start_queue.setCursor(Qt.PointingHandCursor)
        self.btn_start_queue.setToolTip("Bắt đầu chạy tuần tự các tác vụ trong Hàng Chờ (hoặc Tiếp tục khi đang Tạm dừng)")
        self.btn_start_queue.setStyleSheet(
            "QPushButton { background: #059669; color: #ffffff; font-weight: 700; font-size: 12.5px; "
            "padding: 0 18px; border-radius: 8px; border: none; }"
            "QPushButton:hover { background: #047857; }"
            "QPushButton:disabled { background: #94a3b8; color: #e2e8f0; }"
        )
        self.btn_start_queue.clicked.connect(self.start_or_resume_queue)

        self.btn_pause_queue = QPushButton("⏸  Tạm dừng")
        self.btn_pause_queue.setMinimumHeight(38)
        self.btn_pause_queue.setCursor(Qt.PointingHandCursor)
        self.btn_pause_queue.setEnabled(False)
        self.btn_pause_queue.setToolTip("Đóng băng ngay tức thì tiến trình đang chạy về 0% CPU/GPU (bấm Tiếp tục để chạy tiếp đúng vị trí đang dở)")
        self.btn_pause_queue.setStyleSheet(
            "QPushButton { background: #d97706; color: #ffffff; font-weight: 700; font-size: 12.5px; "
            "padding: 0 16px; border-radius: 8px; border: none; }"
            "QPushButton:hover { background: #b45309; }"
            "QPushButton:disabled { background: #cbd5e1; color: #64748b; }"
        )
        self.btn_pause_queue.clicked.connect(self.pause_queue)

        self.btn_stop_active = QPushButton("⏹  Dừng mục đang chạy")
        self.btn_stop_active.setMinimumHeight(38)
        self.btn_stop_active.setCursor(Qt.PointingHandCursor)
        self.btn_stop_active.setEnabled(False)
        self.btn_stop_active.setToolTip("Hủy tác vụ đang chạy và tạm ngừng Hàng Chờ")
        self.btn_stop_active.setStyleSheet(
            "QPushButton { background: #dc2626; color: #ffffff; font-weight: 700; font-size: 12px; "
            "padding: 0 14px; border-radius: 8px; border: none; }"
            "QPushButton:hover { background: #b91c1c; }"
            "QPushButton:disabled { background: #cbd5e1; color: #64748b; }"
        )
        self.btn_stop_active.clicked.connect(self.stop_active_and_hold)

        top_bar.addWidget(self.btn_start_queue)
        top_bar.addWidget(self.btn_pause_queue)
        top_bar.addWidget(self.btn_stop_active)
        mv.addLayout(top_bar)

        # Live Encoding Monitor Strip
        live_box = QFrame()
        self._live_box = live_box
        live_box.setObjectName("SubtleDrawer")
        lb_v = QVBoxLayout(live_box)
        lb_v.setContentsMargins(12, 9, 12, 9)
        lb_v.setSpacing(5)

        lb_r1 = QHBoxLayout()
        self.lbl_active_title = QLabel("💤 Hàng chờ đang nghỉ — các tác vụ bạn tạo từ mọi Tab sẽ tập kết tại đây.")
        self.lbl_active_title.setStyleSheet("font-weight: 700; font-size: 12px; border: none; background: transparent;")
        self.lbl_active_timer = QLabel("Đã chạy: 00:00  ·  ETA: --:--")
        self.lbl_active_timer.setStyleSheet("color: #0d9488; font-weight: 700; font-size: 11.5px; border: none; background: transparent;")
        lb_r1.addWidget(self.lbl_active_title, 1)
        lb_r1.addWidget(self.lbl_active_timer)
        lb_v.addLayout(lb_r1)

        self.prog_master = QProgressBar()
        self.prog_master.setRange(0, 1000)
        self.prog_master.setValue(0)
        self.prog_master.setFixedHeight(16)
        self.prog_master.setFormat("%p%")
        lb_v.addWidget(self.prog_master)

        self.lbl_live_log = QLabel("Nhật ký trực tiếp: Sẵn sàng.")
        self.lbl_live_log.setWordWrap(True)
        self.lbl_live_log.setStyleSheet("color: #64748b; font-size: 11px; border: none; background: transparent;")
        lb_v.addWidget(self.lbl_live_log)
        mv.addWidget(live_box)

        # Preferences Row
        pref_row = QHBoxLayout()
        pref_row.setSpacing(10)
        self.chk_auto_start = QCheckBox("⚡ Tự động chạy ngay khi thêm tác vụ mới")
        self.chk_auto_start.setChecked(bool(self._prefs.get("auto_start", False)))
        self.chk_auto_start.setToolTip(
            "Mặc định TẮT (giống Adobe Media Encoder): mọi tác vụ đẩy vào Hàng Chờ sẽ nằm chờ cho tới khi bạn bấm '▶ Bắt đầu Hàng Chờ'.\n"
            "Bật tùy chọn này nếu bạn muốn Hàng Chờ tự khởi chạy ngay khi thêm."
        )
        self.chk_auto_start.toggled.connect(lambda _v: self._save_prefs())

        pref_row.addWidget(self.chk_auto_start)
        pref_row.addStretch(1)

        pref_row.addWidget(QLabel("Số luồng song song:"))
        self.sp_parallel = QSpinBox()
        self.sp_parallel.setRange(1, 3)
        self.sp_parallel.setValue(int(self._prefs.get("max_parallel", 1)))
        self.sp_parallel.setSuffix(" tác vụ")
        self.sp_parallel.setToolTip("1 tác vụ tuần tự là tối ưu nhất cho GPU; tăng lên 2-3 khi tải nhiều video cùng lúc")
        self.sp_parallel.valueChanged.connect(lambda _v: (self._save_prefs(), self._pump()))
        pref_row.addWidget(self.sp_parallel)

        pref_row.addWidget(QLabel("Khi xong Hàng Chờ:"))
        self.cb_after_done = QComboBox()
        self.cb_after_done.addItem("Không làm gì", "none")
        self.cb_after_done.addItem("🔔 Phát âm báo hoàn tất", "beep")
        self.cb_after_done.addItem("📂 Mở thư mục xuất cuối", "open_dir")
        self.cb_after_done.addItem("⏻ Tắt máy tính (sau 60s)", "shutdown")
        saved_after = str(self._prefs.get("after_done", "none"))
        for idx in range(self.cb_after_done.count()):
            if self.cb_after_done.itemData(idx) == saved_after:
                self.cb_after_done.setCurrentIndex(idx)
                break
        self.cb_after_done.currentIndexChanged.connect(lambda _i: self._save_prefs())
        pref_row.addWidget(self.cb_after_done)

        mv.addLayout(pref_row)
        root.addWidget(mon_card)

        # ── 2. Queue Table Management Toolbar & Interactive 7-Column Table ──
        tbl_card = QFrame()
        tbl_card.setObjectName("StudioCard")
        tv = QVBoxLayout(tbl_card)
        tv.setContentsMargins(14, 10, 14, 12)
        tv.setSpacing(8)

        tbar = QHBoxLayout()
        tbar.setSpacing(6)
        self.cb_filter = QComboBox()
        self.cb_filter.addItem("📋 Tất cả tác vụ", "all")
        self.cb_filter.addItem("⏳ Đang chờ chạy", "queued")
        self.cb_filter.addItem("▶ Đang chạy / Tạm dừng", "active")
        self.cb_filter.addItem("✅ Đã hoàn tất", "done")
        self.cb_filter.addItem("❌ Lỗi / Đã hủy", "failed")
        self.cb_filter.currentIndexChanged.connect(lambda _i: self._refresh_table())
        tbar.addWidget(self.cb_filter)

        btn_top = QPushButton("⏫ Lên đầu")
        btn_top.setToolTip("Đưa tác vụ đang chọn lên vị trí ưu tiên chạy kế tiếp")
        btn_top.clicked.connect(lambda: self._move_selected("top"))

        btn_up = QPushButton("▲ Lên")
        btn_up.clicked.connect(lambda: self._move_selected("up"))

        btn_dn = QPushButton("▼ Xuống")
        btn_dn.clicked.connect(lambda: self._move_selected("down"))

        btn_retry_all = QPushButton("↻ Chạy lại mục lỗi")
        btn_retry_all.setToolTip("Đưa toàn bộ các tác vụ bị lỗi hoặc đã hủy trở lại trạng thái Chờ chạy")
        btn_retry_all.clicked.connect(self._retry_all_failed)

        btn_clear_done = QPushButton("🧹 Dọn mục đã xong")
        btn_clear_done.clicked.connect(self._clear_completed)

        btn_clear_wait = QPushButton("🗑 Xóa mục đang chờ")
        btn_clear_wait.clicked.connect(self._clear_queued)

        for b in (btn_top, btn_up, btn_dn, btn_retry_all, btn_clear_done, btn_clear_wait):
            b.setMinimumHeight(30)
            b.setCursor(Qt.PointingHandCursor)

        tbar.addWidget(btn_top)
        tbar.addWidget(btn_up)
        tbar.addWidget(btn_dn)
        tbar.addStretch(1)
        tbar.addWidget(btn_retry_all)
        tbar.addWidget(btn_clear_done)
        tbar.addWidget(btn_clear_wait)
        tv.addLayout(tbar)

        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels([
            "#", "Loại tác vụ", "Tên / Nguồn dữ liệu", "Cấu hình xử lý", "Trạng thái", "Tiến độ", "Thao tác nhanh"
        ])
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(44)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setSelectionMode(QTableWidget.ExtendedSelection)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.Stretch)
        hdr.setSectionResizeMode(3, QHeaderView.Stretch)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(5, QHeaderView.Fixed)
        self.table.setColumnWidth(5, 175)
        hdr.setSectionResizeMode(6, QHeaderView.Fixed)
        self.table.setColumnWidth(6, 265)
        self.table.cellDoubleClicked.connect(self._on_row_double_clicked)
        tv.addWidget(self.table, 1)

        root.addWidget(tbl_card, 1)

    # ------------------------------------------------------------------ Public API
    def add_job(
        self,
        *,
        category: str,
        title: str,
        source_label: str,
        preset_summary: str,
        runner_fn: Callable,
        output_target: str = "",
        stage_plan: str = "",
        is_gpu_heavy: bool = True,
        on_complete_ui: Optional[Callable[[Any], None]] = None,
        on_error_ui: Optional[Callable[[str], None]] = None,
        on_progress_ui: Optional[Callable[[float, str], None]] = None,
        start_immediately: bool = False,
    ) -> QueueJob:
        global _JOB_SEQ
        _JOB_SEQ += 1
        jid = f"ame_{int(time.time() * 1000)}_{_JOB_SEQ}"
        job = QueueJob(
            job_id=jid,
            category=category,
            title=title,
            source_label=source_label,
            preset_summary=preset_summary,
            runner_fn=runner_fn,
            output_target=output_target,
            stage_plan=stage_plan,
            is_gpu_heavy=is_gpu_heavy,
            on_complete_ui=on_complete_ui,
            on_error_ui=on_error_ui,
            on_progress_ui=on_progress_ui,
        )
        self.jobs.append(job)
        self._global_log(f"🎞 [Hàng Chờ] Đã thêm #{len(self.jobs)}: [{category}] {title}")

        if start_immediately or self.chk_auto_start.isChecked():
            if self._queue_state != "running":
                self._queue_state = "running"

        self._refresh_table()
        if self._queue_state == "running":
            self._pump()
        else:
            self._sync_transport_ui()

        waiting_n = sum(1 for j in self.jobs if j.status in ("queued", "running", "paused"))
        self.job_enqueued_toast.emit(f"[{category}] {title}", waiting_n, self._queue_state == "running")
        return job

    def add_jobs_batch(self, specs: list[dict], start_immediately: bool = False) -> list[QueueJob]:
        global _JOB_SEQ
        created: list[QueueJob] = []
        base_ms = int(time.time() * 1000)
        for sp in specs:
            _JOB_SEQ += 1
            jid = f"ame_{base_ms}_{_JOB_SEQ}"
            job = QueueJob(
                job_id=jid,
                category=str(sp.get("category") or "Tác vụ"),
                title=str(sp.get("title") or f"Mục #{_JOB_SEQ}"),
                source_label=str(sp.get("source_label") or ""),
                preset_summary=str(sp.get("preset_summary") or ""),
                runner_fn=sp["runner_fn"],
                output_target=str(sp.get("output_target") or ""),
                stage_plan=str(sp.get("stage_plan") or ""),
                is_gpu_heavy=bool(sp.get("is_gpu_heavy", True)),
                on_complete_ui=sp.get("on_complete_ui"),
                on_error_ui=sp.get("on_error_ui"),
                on_progress_ui=sp.get("on_progress_ui"),
            )
            self.jobs.append(job)
            created.append(job)

        if created:
            self._global_log(
                f"🎞 [Hàng Chờ] Đã xếp hàng loạt {len(created)} tác vụ ({created[0].category})."
            )
            if start_immediately or self.chk_auto_start.isChecked():
                if self._queue_state != "running":
                    self._queue_state = "running"
            self._refresh_table()
            if self._queue_state == "running":
                self._pump()
            else:
                self._sync_transport_ui()
            waiting_n = sum(1 for j in self.jobs if j.status in ("queued", "running", "paused"))
            self.job_enqueued_toast.emit(
                f"{len(created)} tác vụ ({created[0].category})",
                waiting_n,
                self._queue_state == "running",
            )
        return created

    def start_or_resume_queue(self):
        # Resume any paused workers first
        resumed_any = False
        for jid, w in list(self._workers.items()):
            job = self._find_job(jid)
            if job and job.status == "paused":
                w.resume_worker()
                job.status = "running"
                job.stage_text = "▶ Đang tiếp tục..."
                resumed_any = True

        if not resumed_any and not any(j.status == "queued" for j in self.jobs) and not self._workers:
            QMessageBox.information(
                self,
                "Hàng Chờ đang trống",
                "Hiện chưa có tác vụ nào đang chờ chạy.\n"
                "👉 Hãy thiết lập tác vụ ở các Tab (Dịch & Lồng Tiếng, Tải Video, Kho Công Cụ AI, Hàng Loạt...) để đẩy vào Hàng Chờ.",
            )
            return

        self._queue_state = "running"
        self._pump()
        self._refresh_table()

    def pause_queue(self):
        if self._queue_state != "running" and not self._workers:
            return
        self._queue_state = "paused"
        for jid, w in list(self._workers.items()):
            job = self._find_job(jid)
            if job and job.status == "running":
                w.pause_worker(suspend_os_children=True)
                job.status = "paused"
                job.elapsed_sec = w.current_elapsed()
                job.stage_text = f"⏸ Đã tạm dừng ({job.progress_pct:.0f}%)"
        self._global_log("⏸ [Hàng Chờ] Đã tạm dừng toàn bộ tiến trình đang chạy (0% tải CPU/GPU).")
        self._refresh_table()
        self._sync_transport_ui()

    def stop_active_and_hold(self):
        self._queue_state = "idle"
        for jid, w in list(self._workers.items()):
            job = self._find_job(jid)
            if job:
                job.stage_text = "⏹ Đang dừng..."
            w.cancel_worker()
        self._refresh_table()
        self._sync_transport_ui()

    def has_active_work(self) -> bool:
        return bool(self._workers)

    def shutdown_all(self):
        """Ensure no suspended child process survives on application exit."""
        self._queue_state = "idle"
        for w in list(self._workers.values()):
            try:
                w.cancel_worker()
            except Exception:
                pass
        for w in list(self._workers.values()):
            try:
                w.wait(1500)
            except Exception:
                pass

    def apply_theme(self, mode: str):
        self._theme_mode = mode
        t = ui_theme.get_tokens(mode) if "ui_theme" in globals() else None
        is_dark = mode == "dark"
        sub_fg = "#94a3b8" if is_dark else "#64748b"
        if t is not None:
            sub_fg = t["text_secondary"]
        self.lbl_counts.setStyleSheet(f"color: {sub_fg}; font-size: 11.5px; font-weight: 600;")
        self.lbl_live_log.setStyleSheet(f"color: {sub_fg}; font-size: 11px; border: none; background: transparent;")

    # ------------------------------------------------------------------ Core Pump & Signals
    def _find_job(self, job_id: str) -> Optional[QueueJob]:
        for j in self.jobs:
            if j.job_id == job_id:
                return j
        return None

    def _pump(self):
        if self._queue_state != "running":
            self._sync_transport_ui()
            return

        max_p = max(1, int(self.sp_parallel.value()))
        # Pure network download tasks (`is_gpu_heavy == False`) safely run at least 2 parallel streams out-of-the-box
        # while GPU-heavy encoding/AI tasks strictly obey `max_p` and `self._gpu_sem`!
        dl_cap = max(max_p, 2)
        for job in self.jobs:
            if job.status != "queued" or job.job_id in self._workers:
                continue
            active_jobs = [self._find_job(k) for k in self._workers.keys()]
            active_gpu = sum(1 for aj in active_jobs if aj is not None and aj.is_gpu_heavy)
            if job.is_gpu_heavy:
                if active_gpu >= max_p or len(self._workers) >= max(max_p, dl_cap):
                    continue
            else:
                if len(self._workers) >= dl_cap:
                    continue
            if True:
                job.status = "running"
                job.stage_text = "▶ Đang khởi chạy..."
                job.error_msg = ""
                w = _QueueJobWorker(job, self._gpu_sem)
                w.log_sig.connect(self._on_worker_log)
                w.progress_sig.connect(self._on_worker_progress)
                w.done_sig.connect(self._on_worker_done)
                w.failed_sig.connect(self._on_worker_failed)
                self._workers[job.job_id] = w
                w.start()

        if not self._workers and not any(j.status == "queued" for j in self.jobs):
            self._queue_state = "idle"
            self._handle_queue_all_finished()

        self._refresh_table()
        self._sync_transport_ui()

    def _on_worker_log(self, job_id: str, line: str):
        job = self._find_job(job_id)
        if job is not None:
            job.logs.append(line)
            if len(job.logs) > 1500:
                job.logs = job.logs[-1000:]
            now_t = time.monotonic()
            if now_t - self._last_log_ui_ts >= 0.065:
                self._last_log_ui_ts = now_t
                self.lbl_live_log.setText(f"[{job.title[:42]}]  {line}")
        self._global_log(line)

    def _on_worker_progress(self, job_id: str, pct: float, stage_lbl: str):
        job = self._find_job(job_id)
        if job is None:
            return
        job.progress_pct = pct
        if job.status == "running":
            job.stage_text = f"▶ {stage_lbl}"

        now_t = time.monotonic()
        stage_head = stage_lbl.split("(", 1)[0].strip()
        prev_ts = self._last_prog_ui_ts.get(job_id, 0.0)
        stage_changed = self._last_prog_stage.get(job_id) != stage_head
        if (not stage_changed) and pct < 99.2 and (now_t - prev_ts) < 0.085:
            return
        self._last_prog_ui_ts[job_id] = now_t
        self._last_prog_stage[job_id] = stage_head

        if job.on_progress_ui:
            try:
                job.on_progress_ui(pct, stage_lbl)
            except Exception:
                pass
        self._update_single_row_live(job)
        self._sync_monitor_banner()

    def _on_worker_done(self, job_id: str, res: object, out_path: str):
        self._workers.pop(job_id, None)
        job = self._find_job(job_id)
        if job is not None:
            job.status = "done"
            job.progress_pct = 100.0
            job.result_data = res
            if out_path:
                job.output_target = out_path
            job.stage_text = f"✅ Hoàn tất ({_fmt_duration(job.elapsed_sec)})"
            self._global_log(f"✅ [Hàng Chờ] Hoàn tất: {job.title}" + (f" ➔ {out_path}" if out_path else ""))
            if job.on_complete_ui:
                try:
                    job.on_complete_ui(res)
                except Exception as cb_e:
                    self._global_log(f"⚠ Lỗi cập nhật giao diện sau tác vụ: {cb_e}")
        self._refresh_table()
        if self._queue_state == "running":
            self._pump()
        else:
            self._sync_transport_ui()

    def _on_worker_failed(self, job_id: str, err_msg: str, was_cancelled: bool):
        self._workers.pop(job_id, None)
        job = self._find_job(job_id)
        if job is not None:
            if was_cancelled:
                job.status = "cancelled"
                job.stage_text = "⏹ Đã hủy"
                job.error_msg = ""
            else:
                job.status = "error"
                job.error_msg = err_msg
                job.stage_text = f"❌ Lỗi: {err_msg[:48]}"
                self._global_log(f"❌ [Hàng Chờ] Lỗi '{job.title}': {err_msg}")
            if job.on_error_ui:
                try:
                    job.on_error_ui("CANCELLED" if was_cancelled else err_msg)
                except Exception:
                    pass
        self._refresh_table()
        if self._queue_state == "running":
            self._pump()
        else:
            self._sync_transport_ui()

    def _handle_queue_all_finished(self):
        self.lbl_live_log.setText("🎉 Toàn bộ tác vụ trong Hàng Chờ đã xử lý xong!")
        mode = str(self.cb_after_done.currentData() or "none")
        if mode == "beep":
            try:
                QApplication.beep()
            except Exception:
                pass
        elif mode == "open_dir":
            done_jobs = [j for j in reversed(self.jobs) if j.status == "done" and j.output_target and os.path.exists(j.output_target)]
            if done_jobs:
                self._reveal_path(done_jobs[0].output_target)
        elif mode == "shutdown" and sys.platform == "win32":
            ans = QMessageBox.question(
                self,
                "Hàng Chờ đã hoàn tất",
                "Tất cả tác vụ trong Hàng Chờ đã hoàn thành! Máy tính sẽ tắt sau 60 giây.\nBấm 'No' nếu muốn hủy tắt máy.",
                QMessageBox.Yes | QMessageBox.No,
            )
            if ans == QMessageBox.Yes:
                subprocess.Popen(["shutdown", "/s", "/t", "60"])

    # ------------------------------------------------------------------ Per-Row & Toolbar Actions
    def _toggle_single_job(self, job_id: str):
        job = self._find_job(job_id)
        if job is None:
            return
        w = self._workers.get(job_id)
        if job.status == "running" and w is not None:
            only_one = len(self._workers) == 1
            w.pause_worker(suspend_os_children=only_one)
            job.status = "paused"
            job.elapsed_sec = w.current_elapsed()
            job.stage_text = f"⏸ Đã tạm dừng ({job.progress_pct:.0f}%)"
            if only_one:
                self._queue_state = "paused"
        elif job.status == "paused" and w is not None:
            w.resume_worker()
            job.status = "running"
            job.stage_text = "▶ Đang tiếp tục..."
            self._queue_state = "running"
        elif job.status in ("queued", "error", "cancelled"):
            if job.status in ("error", "cancelled"):
                job.status = "queued"
                job.progress_pct = 0.0
                job.elapsed_sec = 0.0
                job.error_msg = ""
                job.stage_text = "⏳ Chờ chạy"
            # Move right ahead of other queued jobs and start queue
            self.jobs.remove(job)
            ins_at = 0
            for idx, existing in enumerate(self.jobs):
                if existing.status in ("running", "paused"):
                    ins_at = idx + 1
            self.jobs.insert(ins_at, job)
            self._queue_state = "running"
            self._pump()
            return
        self._refresh_table()
        self._sync_transport_ui()

    def _retry_single_job(self, job_id: str):
        job = self._find_job(job_id)
        if job is None or job.status in ("running", "paused"):
            return
        job.status = "queued"
        job.progress_pct = 0.0
        job.elapsed_sec = 0.0
        job.error_msg = ""
        job.stage_text = "⏳ Chờ chạy lại"
        self._refresh_table()
        if self._queue_state == "running":
            self._pump()
        else:
            self._sync_transport_ui()

    def _remove_or_cancel_job(self, job_id: str):
        job = self._find_job(job_id)
        if job is None:
            return
        w = self._workers.get(job_id)
        if w is not None and job.status in ("running", "paused"):
            w.cancel_worker()
            return
        if job.output_target:
            video_player.release_file_locks(job.output_target)
        self.jobs = [j for j in self.jobs if j.job_id != job_id]
        self._refresh_table()
        self._sync_transport_ui()

    def _delete_job_output_file(self, job_id: str):
        job = self._find_job(job_id)
        if job is None or not job.output_target:
            return
        fp = job.output_target
        ans = QMessageBox.question(
            self,
            "Mở khóa & Xóa tệp kết quả",
            f"Bạn có chắc muốn tự động gỡ khóa và xóa vĩnh viễn tệp kết quả này khỏi ổ đĩa không?\n\n{fp}",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if ans != QMessageBox.Yes:
            return
        video_player.release_file_locks(fp)
        try:
            from . import social_hub
            ok, msg = social_hub.delete_library_item(fp, delete_on_disk=True, delete_companions=True)
        except Exception:
            from . import media
            ok, msg = media.force_unlock_and_delete_file(fp, delete_companions=True)
        if ok:
            self._refresh_table()
        else:
            QMessageBox.warning(self, "Không thể xóa tệp", msg)

    def _show_job_log_dialog(self, job_id: str):
        job = self._find_job(job_id)
        if job is None:
            return
        dlg = QDialog(self)
        dlg.setWindowTitle(f"📜 Nhật ký tác vụ: {job.title[:60]}")
        dlg.resize(740, 460)
        lay = QVBoxLayout(dlg)
        info_lbl = QLabel(
            f"<b>Loại:</b> {job.category} &nbsp;·&nbsp; <b>Trạng thái:</b> {job.stage_text}<br>"
            f"<b>Nguồn:</b> {job.source_label}<br><b>Đầu ra:</b> {job.output_target or '(Chưa có)'}"
        )
        info_lbl.setWordWrap(True)
        lay.addWidget(info_lbl)
        txt = QPlainTextEdit()
        txt.setReadOnly(True)
        body = "\n".join(job.logs)
        if job.error_msg and job.error_msg not in body:
            body += f"\n\n❌ Lỗi: {job.error_msg}"
        txt.setPlainText(body or "Chưa có nhật ký chi tiết cho tác vụ này.")
        lay.addWidget(txt, 1)
        b_row = QHBoxLayout()
        b_copy = QPushButton("📋 Sao chép Log")
        b_copy.clicked.connect(lambda: QApplication.clipboard().setText(txt.toPlainText()))
        b_close = QPushButton("Đóng")
        b_close.clicked.connect(dlg.accept)
        b_row.addStretch(1)
        b_row.addWidget(b_copy)
        b_row.addWidget(b_close)
        lay.addLayout(b_row)
        dlg.exec()

    def _play_job_output(self, job_id: str):
        job = self._find_job(job_id)
        if job is None:
            return
        target = job.output_target if (job.output_target and os.path.isfile(job.output_target)) else (
            job.source_label if os.path.isfile(job.source_label) else ""
        )
        if target:
            dlg = video_player.VideoPlayerDialog(
                target,
                parent=self,
                theme_mode=getattr(self, "_theme_mode", None),
            )
            if job.title:
                dlg.setWindowTitle(f"Xem kết quả: {job.title}")
            self._open_players = [p for p in getattr(self, "_open_players", []) if p.isVisible()]
            self._open_players.append(dlg)
            dlg.show()

    def _reveal_path(self, path_str: str):
        if not path_str:
            return
        p = Path(path_str)
        if p.is_file():
            if sys.platform == "win32":
                subprocess.Popen(["explorer", "/select,", str(p.resolve())])
            else:
                os.startfile(str(p.parent))
        elif p.is_dir():
            if sys.platform == "win32":
                subprocess.Popen(["explorer", str(p.resolve())])

    def _selected_job_ids(self) -> list[str]:
        rows = sorted({idx.row() for idx in self.table.selectedIndexes()})
        ids = []
        for r in rows:
            it = self.table.item(r, 0)
            if it is not None:
                jid = it.data(Qt.UserRole)
                if jid:
                    ids.append(str(jid))
        return ids

    def _move_selected(self, direction: str):
        sel_ids = set(self._selected_job_ids())
        if not sel_ids:
            return
        if direction == "top":
            picked = [j for j in self.jobs if j.job_id in sel_ids and j.status == "queued"]
            rest = [j for j in self.jobs if not (j.job_id in sel_ids and j.status == "queued")]
            ins = 0
            for idx, j in enumerate(rest):
                if j.status in ("running", "paused"):
                    ins = idx + 1
            self.jobs = rest[:ins] + picked + rest[ins:]
        elif direction == "up":
            for i in range(1, len(self.jobs)):
                if self.jobs[i].job_id in sel_ids and self.jobs[i].status == "queued" and self.jobs[i - 1].status == "queued":
                    self.jobs[i - 1], self.jobs[i] = self.jobs[i], self.jobs[i - 1]
        elif direction == "down":
            for i in range(len(self.jobs) - 2, -1, -1):
                if self.jobs[i].job_id in sel_ids and self.jobs[i].status == "queued" and self.jobs[i + 1].status == "queued":
                    self.jobs[i + 1], self.jobs[i] = self.jobs[i], self.jobs[i + 1]
        self._refresh_table()

    def _retry_all_failed(self):
        cnt = 0
        for j in self.jobs:
            if j.status in ("error", "cancelled"):
                j.status = "queued"
                j.progress_pct = 0.0
                j.elapsed_sec = 0.0
                j.error_msg = ""
                j.stage_text = "⏳ Chờ chạy lại"
                cnt += 1
        if cnt:
            self._refresh_table()
            if self._queue_state == "running":
                self._pump()
            else:
                self._sync_transport_ui()

    def _clear_completed(self):
        self.jobs = [j for j in self.jobs if j.status != "done"]
        self._refresh_table()
        self._sync_transport_ui()

    def _clear_queued(self):
        self.jobs = [j for j in self.jobs if j.status not in ("queued", "cancelled", "error")]
        self._refresh_table()
        self._sync_transport_ui()

    def _on_row_double_clicked(self, row: int, _col: int):
        it = self.table.item(row, 0)
        if not it:
            return
        jid = str(it.data(Qt.UserRole) or "")
        job = self._find_job(jid)
        if not job:
            return
        if job.status == "done" and job.output_target and os.path.isfile(job.output_target):
            if Path(job.output_target).suffix.lower() in {".mp4", ".mkv", ".mov", ".webm", ".avi", ".mp3", ".wav", ".m4a"}:
                self._play_job_output(jid)
            else:
                self._reveal_path(job.output_target)
        else:
            self._show_job_log_dialog(jid)

    # ------------------------------------------------------------------ UI Rendering & Live Tick
    def _visible_jobs(self) -> list[QueueJob]:
        flt = str(self.cb_filter.currentData() or "all")
        if flt == "queued":
            return [j for j in self.jobs if j.status == "queued"]
        if flt == "active":
            return [j for j in self.jobs if j.status in ("running", "paused")]
        if flt == "done":
            return [j for j in self.jobs if j.status == "done"]
        if flt == "failed":
            return [j for j in self.jobs if j.status in ("error", "cancelled")]
        return list(self.jobs)

    def _refresh_table(self):
        vis = self._visible_jobs()
        self._row_by_jid: dict[str, int] = {}
        self.table.setUpdatesEnabled(False)
        try:
            self.table.setRowCount(len(vis))
            for r, job in enumerate(vis):
                self._row_by_jid[job.job_id] = r
                it_num = QTableWidgetItem(str(r + 1))
                it_num.setData(Qt.UserRole, job.job_id)
                it_num.setTextAlignment(Qt.AlignCenter)
                self.table.setItem(r, 0, it_num)

                it_cat = QTableWidgetItem(job.category)
                self.table.setItem(r, 1, it_cat)

                it_title = QTableWidgetItem(job.title)
                it_title.setToolTip(f"Nguồn: {job.source_label}\nĐầu ra: {job.output_target or '(Tự động)'}")
                self.table.setItem(r, 2, it_title)

                it_pre = QTableWidgetItem(job.preset_summary)
                it_pre.setToolTip(job.preset_summary)
                self.table.setItem(r, 3, it_pre)

                it_st = QTableWidgetItem(job.stage_text)
                it_st.setToolTip(job.error_msg or job.stage_text)
                self._style_status_item(it_st, job.status)
                self.table.setItem(r, 4, it_st)

                pb = QProgressBar()
                pb.setRange(0, 1000)
                pb.setValue(int(round(job.progress_pct * 10)))
                pb.setFormat(f"{job.progress_pct:.1f}%")
                pb.setFixedHeight(20)
                cw_pb = QWidget()
                l_pb = QVBoxLayout(cw_pb)
                l_pb.setContentsMargins(6, 0, 6, 0)
                l_pb.setAlignment(Qt.AlignVCenter)
                l_pb.addWidget(pb)
                self.table.setCellWidget(r, 5, cw_pb)

                self.table.setCellWidget(r, 6, self._build_action_cell(job))
        finally:
            self.table.setUpdatesEnabled(True)

        self._sync_transport_ui()

    def _style_status_item(self, item: QTableWidgetItem, status: str):
        colors = {
            "queued": "#64748b",
            "running": "#0284c7",
            "paused": "#d97706",
            "done": "#059669",
            "error": "#dc2626",
            "cancelled": "#94a3b8",
        }
        item.setForeground(QColor(colors.get(status, "#64748b")))

    def _build_action_cell(self, job: QueueJob) -> QWidget:
        w = QWidget()
        h = QHBoxLayout(w)
        h.setContentsMargins(4, 2, 4, 2)
        h.setSpacing(4)

        jid = job.job_id
        if job.status == "running":
            b_toggle = QPushButton("⏸")
            b_toggle.setToolTip("Tạm dừng tác vụ này")
            b_toggle.clicked.connect(lambda _=False, x=jid: self._toggle_single_job(x))
            h.addWidget(b_toggle)
        elif job.status == "paused":
            b_toggle = QPushButton("▶")
            b_toggle.setToolTip("Tiếp tục chạy tác vụ này")
            b_toggle.clicked.connect(lambda _=False, x=jid: self._toggle_single_job(x))
            h.addWidget(b_toggle)
        elif job.status == "queued":
            b_toggle = QPushButton("▶")
            b_toggle.setToolTip("Ưu tiên chạy ngay tác vụ này")
            b_toggle.clicked.connect(lambda _=False, x=jid: self._toggle_single_job(x))
            h.addWidget(b_toggle)

        has_media_out = bool(
            job.output_target
            and os.path.isfile(job.output_target)
            and Path(job.output_target).suffix.lower() in {".mp4", ".mkv", ".mov", ".webm", ".avi", ".mp3", ".wav", ".m4a"}
        )
        if has_media_out:
            b_play = QPushButton("▶ Xem")
            b_play.setToolTip("Xem trực tiếp kết quả bằng trình phát tích hợp")
            b_play.clicked.connect(lambda _=False, x=jid: self._play_job_output(x))
            h.addWidget(b_play)

            if Path(job.output_target).suffix.lower() in {".mp4", ".mkv", ".mov", ".webm", ".avi"}:
                b_dub = QPushButton("🎬")
                b_dub.setToolTip("Đưa tệp video này sang bàn dựng Dịch & Lồng Tiếng")
                b_dub.clicked.connect(lambda _=False, p=job.output_target: self.send_to_dubber.emit(p, False))
                h.addWidget(b_dub)

        if job.output_target and os.path.exists(job.output_target):
            b_open = QPushButton("📂")
            b_open.setToolTip(f"Mở vị trí lưu: {job.output_target}")
            b_open.clicked.connect(lambda _=False, p=job.output_target: self._reveal_path(p))
            h.addWidget(b_open)
            if job.status in ("done", "error", "cancelled") and os.path.isfile(job.output_target):
                b_burn = QPushButton("🗑")
                b_burn.setToolTip("Tự động gỡ khóa & xóa vĩnh viễn tệp kết quả này khỏi ổ đĩa")
                b_burn.clicked.connect(lambda _=False, x=jid: self._delete_job_output_file(x))
                h.addWidget(b_burn)

        b_log = QPushButton("📜")
        b_log.setToolTip("Xem nhật ký chi tiết của tác vụ")
        b_log.clicked.connect(lambda _=False, x=jid: self._show_job_log_dialog(x))
        h.addWidget(b_log)

        if job.status in ("done", "error", "cancelled"):
            b_retry = QPushButton("↻")
            b_retry.setToolTip("Đưa tác vụ này vào chạy lại")
            b_retry.clicked.connect(lambda _=False, x=jid: self._retry_single_job(x))
            h.addWidget(b_retry)

        b_del = QPushButton("✕")
        b_del.setToolTip("Hủy tác vụ đang chạy" if job.status in ("running", "paused") else "Xóa khỏi danh sách")
        b_del.clicked.connect(lambda _=False, x=jid: self._remove_or_cancel_job(x))
        h.addWidget(b_del)

        for child_b in w.findChildren(QPushButton):
            child_b.setFixedHeight(28)
            child_b.setMinimumWidth(28)
            child_b.setCursor(Qt.PointingHandCursor)
            child_b.setStyleSheet("QPushButton { padding: 2px 6px; font-size: 11px; font-weight: 600; }")

        h.addStretch(1)
        return w

    def _update_single_row_live(self, job: QueueJob):
        r = getattr(self, "_row_by_jid", {}).get(job.job_id)
        if r is None or r >= self.table.rowCount():
            return
        it_st = self.table.item(r, 4)
        if it_st is not None:
            it_st.setText(job.stage_text)
            self._style_status_item(it_st, job.status)
        cw = self.table.cellWidget(r, 5)
        if cw is not None:
            pb = cw.findChild(QProgressBar)
            if pb is not None:
                pb.setValue(int(round(job.progress_pct * 10)))
                pb.setFormat(f"{job.progress_pct:.1f}%")

    def _sync_transport_ui(self):
        n_total = len(self.jobs)
        n_wait = sum(1 for j in self.jobs if j.status == "queued")
        n_run = sum(1 for j in self.jobs if j.status == "running")
        n_pause = sum(1 for j in self.jobs if j.status == "paused")
        n_done = sum(1 for j in self.jobs if j.status == "done")
        n_err = sum(1 for j in self.jobs if j.status == "error")

        self.lbl_counts.setText(
            f"Tổng: {n_total}  ·  ⏳ Chờ chạy: {n_wait}  ·  ▶ Đang chạy: {n_run}  ·  "
            f"⏸ Tạm dừng: {n_pause}  ·  ✅ Hoàn tất: {n_done}"
            + (f"  ·  ❌ Lỗi: {n_err}" if n_err else "")
        )

        if self._queue_state == "paused" or (n_pause > 0 and n_run == 0):
            self.btn_start_queue.setText(f"▶  Tiếp tục Hàng Chờ ({n_pause + n_wait})")
            self.btn_start_queue.setEnabled(True)
            self.btn_pause_queue.setEnabled(False)
            self.btn_stop_active.setEnabled(True)
        elif self._queue_state == "running" and n_run > 0:
            self.btn_start_queue.setText("▶  Đang chạy Hàng Chờ...")
            self.btn_start_queue.setEnabled(False)
            self.btn_pause_queue.setEnabled(True)
            self.btn_stop_active.setEnabled(True)
        else:
            lbl_n = f" ({n_wait} mục)" if n_wait > 0 else ""
            self.btn_start_queue.setText(f"▶  Bắt đầu Hàng Chờ{lbl_n}")
            self.btn_start_queue.setEnabled(True)
            self.btn_pause_queue.setEnabled(False)
            self.btn_stop_active.setEnabled(False)

        self._sync_monitor_banner()
        self.queue_stats_changed.emit(n_wait + n_run + n_pause, n_run, self._queue_state)

    def _sync_monitor_banner(self):
        active_jobs = [j for j in self.jobs if j.status in ("running", "paused")]
        if active_jobs:
            cur = active_jobs[0]
            w = self._workers.get(cur.job_id)
            el = w.current_elapsed() if w is not None else cur.elapsed_sec
            eta_str = "--:--"
            if cur.progress_pct >= 3.0 and el >= 1.5:
                rem = max(0.0, el * (100.0 - cur.progress_pct) / max(1.0, cur.progress_pct))
                eta_str = f"~{_fmt_duration(rem)}"
            icon = "⏸ [TẠM DỪNG]" if cur.status == "paused" else "⚡ [ĐANG XỬ LÝ]"
            self.lbl_active_title.setText(f"{icon}  {cur.category} — {cur.title}   ({cur.stage_text})")
            self.lbl_active_timer.setText(f"Đã chạy: {_fmt_duration(el)}  ·  Còn lại: {eta_str}")
            self.prog_master.setValue(int(round(cur.progress_pct * 10)))
        else:
            n_wait = sum(1 for j in self.jobs if j.status == "queued")
            if n_wait > 0:
                self.lbl_active_title.setText(
                    f"⏳ Đang có {n_wait} tác vụ xếp hàng sẵn sàng — Bấm '▶ Bắt đầu Hàng Chờ' ở góc phải trên để khởi chạy!"
                )
                self.lbl_active_timer.setText("Chờ lệnh chạy")
                self.prog_master.setValue(0)
            else:
                self.lbl_active_title.setText("💤 Hàng chờ đang nghỉ — các tác vụ bạn tạo từ mọi Tab sẽ tập kết tại đây.")
                self.lbl_active_timer.setText("Đã chạy: 00:00  ·  Còn lại: --:--")
                self.prog_master.setValue(0)

    def _on_second_tick(self):
        if self._workers:
            self._sync_monitor_banner()
