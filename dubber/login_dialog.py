"""Modern, Secure Login & Machine Activation Dialog for Video Dubber Studio."""
from __future__ import annotations

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)

from dubber import auth


class _LoginWorker(QThread):
    done = Signal(bool, str)

    def __init__(self, email: str, password: str):
        super().__init__()
        self.email = email
        self.password = password

    def run(self):
        try:
            ok, msg = auth.login(self.email, self.password)
            self.done.emit(ok, msg)
        except Exception as e:
            self.done.emit(False, str(e))


class LoginDialog(QDialog):
    """Modal login dialog shown before MainWindow and after Logout / Session Revocation."""

    def __init__(self, parent=None, initial_message: str = ""):
        super().__init__(parent)
        self.setWindowTitle("Video Dubber Studio — Đăng nhập bản quyền")
        self.setWindowFlags(self.windowFlags() & ~Qt.WindowContextHelpButtonHint)
        self.setFixedSize(460, 410)
        self._worker: _LoginWorker | None = None
        self._build_ui()
        self._apply_theme()
        if initial_message:
            self.lbl_status.setText(initial_message)

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(34, 28, 34, 24)
        layout.setSpacing(12)

        title = QLabel("🎬 Video Dubber Studio")
        title.setAlignment(Qt.AlignCenter)
        title.setFont(QFont("Segoe UI", 19, QFont.Bold))
        title.setStyleSheet("color: #0f172a;")
        layout.addWidget(title)

        sub = QLabel("Đăng nhập tài khoản bản quyền để sử dụng trên thiết bị này")
        sub.setAlignment(Qt.AlignCenter)
        sub.setStyleSheet("color: #64748b; font-size: 12px;")
        layout.addWidget(sub)

        mid_card = QFrame()
        mid_card.setStyleSheet("background-color: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px;")
        mid_layout = QHBoxLayout(mid_card)
        mid_layout.setContentsMargins(14, 8, 14, 8)

        lbl_mid_title = QLabel("Mã thiết bị:")
        lbl_mid_title.setStyleSheet("font-size: 11px; color: #475569; font-weight: 600; border: none;")
        self.lbl_mid = QLabel(auth.get_short_machine_id())
        self.lbl_mid.setStyleSheet("font-size: 12px; font-weight: bold; color: #4f46e5; font-family: Consolas; border: none;")

        btn_copy = QPushButton("Sao chép")
        btn_copy.setCursor(Qt.PointingHandCursor)
        btn_copy.setStyleSheet(
            "QPushButton { font-size: 11px; padding: 4px 10px; background: white; border: 1px solid #cbd5e1; border-radius: 6px; color: #334155; font-weight: 600; }"
            "QPushButton:hover { background: #f1f5f9; }"
        )
        btn_copy.clicked.connect(self._copy_machine_id)

        mid_layout.addWidget(lbl_mid_title)
        mid_layout.addWidget(self.lbl_mid)
        mid_layout.addStretch()
        mid_layout.addWidget(btn_copy)
        layout.addWidget(mid_card)

        form = QFormLayout()
        form.setSpacing(10)

        self.ed_email = QLineEdit()
        self.ed_email.setPlaceholderText("ten-tai-khoan@gmail.com")
        self.ed_email.setMinimumHeight(38)

        self.ed_pass = QLineEdit()
        self.ed_pass.setEchoMode(QLineEdit.Password)
        self.ed_pass.setPlaceholderText("••••••••")
        self.ed_pass.setMinimumHeight(38)
        self.ed_pass.returnPressed.connect(self._do_login)

        form.addRow("Email:", self.ed_email)
        form.addRow("Mật khẩu:", self.ed_pass)
        layout.addLayout(form)

        opts_row = QHBoxLayout()
        self.chk_show = QCheckBox("Hiện mật khẩu")
        self.chk_show.toggled.connect(
            lambda v: self.ed_pass.setEchoMode(QLineEdit.Normal if v else QLineEdit.Password)
        )
        opts_row.addWidget(self.chk_show)
        opts_row.addStretch()
        layout.addLayout(opts_row)

        self.btn_login = QPushButton("🔐 Đăng nhập & Xác thực thiết bị")
        self.btn_login.setMinimumHeight(42)
        self.btn_login.setCursor(Qt.PointingHandCursor)
        self.btn_login.setStyleSheet(
            "QPushButton { background-color: #4f46e5; color: white; font-weight: bold; border-radius: 8px; font-size: 13px; }"
            "QPushButton:hover { background-color: #4338ca; }"
            "QPushButton:disabled { background-color: #a5b4fc; }"
        )
        self.btn_login.clicked.connect(self._do_login)
        layout.addWidget(self.btn_login)

        self.lbl_status = QLabel("")
        self.lbl_status.setAlignment(Qt.AlignCenter)
        self.lbl_status.setStyleSheet("color: #dc2626; font-size: 12px; font-weight: 500;")
        self.lbl_status.setWordWrap(True)
        layout.addWidget(self.lbl_status)

    def _apply_theme(self):
        self.setStyleSheet(
            "QDialog { background-color: #ffffff; }"
            "QLabel { font-family: 'Segoe UI'; color: #1e293b; }"
            "QLineEdit { border: 1px solid #cbd5e1; border-radius: 8px; padding: 6px 12px; font-size: 13px; background: #ffffff; color: #0f172a; }"
            "QLineEdit:focus { border: 1.5px solid #4f46e5; }"
        )

    def _copy_machine_id(self):
        QApplication.clipboard().setText(auth.get_short_machine_id())
        self.lbl_status.setStyleSheet("color: #16a34a; font-size: 12px; font-weight: 600;")
        self.lbl_status.setText("✅ Đã sao chép Mã thiết bị vào bộ nhớ tạm.")

    def _do_login(self):
        email = self.ed_email.text().strip()
        password = self.ed_pass.text()
        if not email or not password:
            self.lbl_status.setStyleSheet("color: #dc2626; font-size: 12px; font-weight: 500;")
            self.lbl_status.setText("Vui lòng nhập đầy đủ Email và Mật khẩu.")
            return

        self.btn_login.setEnabled(False)
        self.btn_login.setText("⏳ Đang xác thực trực tuyến...")
        self.lbl_status.setText("")

        self._worker = _LoginWorker(email, password)
        self._worker.done.connect(self._on_done)
        self._worker.start()

    def _on_done(self, success: bool, msg: str):
        self.btn_login.setEnabled(True)
        self.btn_login.setText("🔐 Đăng nhập & Xác thực thiết bị")
        if success:
            self.accept()
        else:
            self.lbl_status.setStyleSheet("color: #dc2626; font-size: 12px; font-weight: 500;")
            self.lbl_status.setText(msg)
            if "MÁY KHÁC" in msg or "vô hiệu hóa" in msg or "khóa" in msg:
                QMessageBox.critical(self, "Tài khoản bị chặn", msg)
