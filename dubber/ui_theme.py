"""Centralized Google Stitch Semantic Design System & Dual-Theme Engine (Light & Dark Zinc + Studio Teal).

Provides:
- Calibrated Zinc neutral tokens + singular Studio Teal accent (matching `DESIGN.md`)
- Dynamic crisp vector SVG icon generator for QComboBox chevrons, QSpinBox arrows, and QCheckBox checkmarks
- Persistent user preference (`light` | `dark`) stored in `%APPDATA%/VideoDubber/ui_prefs.json`
- Helper style builders for Primary, Tonal, Subtle, Danger, and Segmented Pill controls across all 5 workspaces
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Dict

_PREFS_PATH = (
    Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
    / "VideoDubber"
    / "ui_prefs.json"
)

PALETTES: Dict[str, Dict[str, str]] = {
    "light": {
        "mode": "light",
        "bg_canvas": "#f4f4f5",        # Zinc-100
        "bg_surface": "#ffffff",       # Pure surface
        "bg_subtle": "#fafafa",        # Zinc-50
        "bg_hover": "#f4f4f5",         # Zinc-100 hover
        "bg_pill_rail": "#f4f4f5",     # Segmented pill container
        "bg_rail": "#111114",          # Obsidian Zinc sidebar
        "bg_rail_card": "#18181b",     # Zinc-900 sidebar card
        "bg_rail_hover": "#27272a",    # Zinc-800 sidebar hover
        "border_rail": "#27272a",      # Zinc-800 border
        "border_subtle": "#e4e4e7",    # Zinc-200 card hairline
        "border_control": "#d4d4d8",   # Zinc-300 input border
        "border_hover": "#a1a1aa",     # Zinc-400 hover border
        "text_primary": "#18181b",     # Zinc-900
        "text_secondary": "#52525b",   # Zinc-600
        "text_muted": "#71717a",       # Zinc-500
        "text_rail": "#d4d4d8",        # Zinc-300
        "text_rail_muted": "#a1a1aa",  # Zinc-400
        "accent": "#0d9488",           # Studio Teal-600
        "accent_hover": "#0f766e",     # Teal-700
        "accent_text": "#ffffff",
        "accent_tint": "#f0fdfa",      # Teal-50
        "accent_tint_hover": "#ccfbf1",# Teal-100
        "accent_tint_text": "#0f766e", # Teal-700
        "accent_tint_border": "#99f6e4",# Teal-200
        "table_sel_bg": "#f0fdfa",
        "table_sel_fg": "#134e4a",
        "table_alt": "#fafafa",
        "table_grid": "#f4f4f5",
        "console_bg": "#111114",
        "console_fg": "#e4e4e7",
        "console_border": "#27272a",
        "danger_bg": "#fff1f2",
        "danger_hover": "#ffe4e6",
        "danger_fg": "#be123c",
        "danger_border": "#fecdd3",
        "success_bg": "#ecfdf5",
        "success_fg": "#047857",
        "success_border": "#a7f3d0",
        "warn_bg": "#fffbeb",
        "warn_fg": "#b45309",
        "warn_border": "#fde68a",
        "icon_stroke": "#52525b",
        "check_stroke": "#ffffff",
        "disabled_bg": "#f4f4f5",
        "disabled_fg": "#a1a1aa",
        "scroll_track": "#f4f4f5",
        "scroll_handle": "#d4d4d8",
        "scroll_handle_hover": "#a1a1aa",
    },
    "dark": {
        "mode": "dark",
        "bg_canvas": "#09090b",        # Zinc-950
        "bg_surface": "#111114",       # Elevated Carbon
        "bg_subtle": "#18181b",        # Zinc-900
        "bg_hover": "#27272a",         # Zinc-800
        "bg_pill_rail": "#18181b",     # Segmented pill container
        "bg_rail": "#050507",          # Ultra-deep Obsidian rail
        "bg_rail_card": "#111114",     # Sidebar footer card
        "bg_rail_hover": "#1f1f24",    # Sidebar hover
        "border_rail": "#27272a",      # Zinc-800
        "border_subtle": "#27272a",    # Zinc-800 card hairline
        "border_control": "#3f3f46",   # Zinc-700 input border
        "border_hover": "#52525b",     # Zinc-600 hover border
        "text_primary": "#f4f4f5",     # Zinc-100
        "text_secondary": "#a1a1aa",   # Zinc-400
        "text_muted": "#71717a",       # Zinc-500
        "text_rail": "#d4d4d8",
        "text_rail_muted": "#71717a",
        "accent": "#0d9488",           # Studio Teal-600 (balanced contrast w/ white text)
        "accent_hover": "#14b8a6",     # Teal-500 glow-free bright step
        "accent_text": "#ffffff",
        "accent_tint": "#0c2726",      # Deep Teal Surface
        "accent_tint_hover": "#113b39",
        "accent_tint_text": "#5eead4", # Teal-300
        "accent_tint_border": "#115e59",
        "table_sel_bg": "#0c2726",
        "table_sel_fg": "#99f6e4",
        "table_alt": "#16161a",
        "table_grid": "#1f1f24",
        "console_bg": "#09090b",
        "console_fg": "#d4d4d8",
        "console_border": "#27272a",
        "danger_bg": "#2b0d14",
        "danger_hover": "#42141e",
        "danger_fg": "#fda4af",
        "danger_border": "#881337",
        "success_bg": "#07261d",
        "success_fg": "#6ee7b7",
        "success_border": "#065f46",
        "warn_bg": "#291b06",
        "warn_fg": "#fcd34d",
        "warn_border": "#92400e",
        "icon_stroke": "#a1a1aa",
        "check_stroke": "#ffffff",
        "disabled_bg": "#18181b",
        "disabled_fg": "#52525b",
        "scroll_track": "#09090b",
        "scroll_handle": "#3f3f46",
        "scroll_handle_hover": "#52525b",
    },
}

_ACTIVE_THEME = "light"


def load_ui_prefs() -> dict:
    try:
        if _PREFS_PATH.is_file():
            data = json.loads(_PREFS_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
    except Exception:
        pass
    return {}


def save_ui_pref(key: str, value) -> None:
    try:
        _PREFS_PATH.parent.mkdir(parents=True, exist_ok=True)
        cur = load_ui_prefs()
        cur[key] = value
        _PREFS_PATH.write_text(json.dumps(cur, indent=2, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass


def load_theme_mode() -> str:
    global _ACTIVE_THEME
    data = load_ui_prefs()
    m = str(data.get("theme", "light")).strip().lower()
    if m in PALETTES:
        _ACTIVE_THEME = m
    return _ACTIVE_THEME


def save_theme_mode(mode: str) -> None:
    global _ACTIVE_THEME
    if mode not in PALETTES:
        return
    _ACTIVE_THEME = mode
    save_ui_pref("theme", mode)


def get_tokens(mode: str | None = None) -> Dict[str, str]:
    m = mode if mode in PALETTES else _ACTIVE_THEME
    return PALETTES[m]


def _ensure_svg_assets(mode: str) -> Dict[str, str]:
    """Generate crisp vector SVG controls (chevrons & checkmarks) in temp dir for Qt QSS url()."""
    t = get_tokens(mode)
    icon_dir = Path(tempfile.gettempdir()) / "videodubber_ui_svg" / mode
    icon_dir.mkdir(parents=True, exist_ok=True)

    stroke = t["icon_stroke"]
    chk = t["check_stroke"]

    svgs = {
        "chev_down": (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="12" height="12" viewBox="0 0 12 12">'
            f'<path d="M2.5 4.25L6 7.75L9.5 4.25" fill="none" stroke="{stroke}" '
            f'stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>'
        ),
        "chev_up": (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10" viewBox="0 0 12 12">'
            f'<path d="M2.5 7.75L6 4.25L9.5 7.75" fill="none" stroke="{stroke}" '
            f'stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>'
        ),
        "check": (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="12" height="12" viewBox="0 0 12 12">'
            f'<path d="M2.3 6.2L4.9 8.8L9.8 3.5" fill="none" stroke="{chk}" '
            f'stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"/></svg>'
        ),
    }

    paths: Dict[str, str] = {}
    for name, body in svgs.items():
        p = icon_dir / f"{name}.svg"
        if not p.is_file():
            p.write_text(body, encoding="utf-8")
        paths[name] = str(p).replace("\\", "/")
    return paths


# =============================================================================
# SEMANTIC BUTTON & COMPONENT STYLE HELPERS
# =============================================================================
def btn_primary_css(mode: str | None = None, font_px: int = 13, pad: str = "0 22px") -> str:
    t = get_tokens(mode)
    return (
        f"QPushButton {{ background-color: {t['accent']}; color: {t['accent_text']}; font-weight: 700; "
        f"font-size: {font_px}px; padding: {pad}; border-radius: 8px; border: none; }}"
        f"QPushButton:hover {{ background-color: {t['accent_hover']}; }}"
        f"QPushButton:disabled {{ background-color: {t['disabled_bg']}; color: {t['disabled_fg']}; border: 1px solid {t['border_subtle']}; }}"
    )


def btn_tonal_css(mode: str | None = None, font_px: int = 12, pad: str = "5px 12px") -> str:
    t = get_tokens(mode)
    return (
        f"QPushButton {{ background-color: {t['accent_tint']}; color: {t['accent_tint_text']}; font-weight: 600; "
        f"font-size: {font_px}px; padding: {pad}; border-radius: 8px; border: 1px solid {t['accent_tint_border']}; }}"
        f"QPushButton:hover {{ background-color: {t['accent_tint_hover']}; }}"
        f"QPushButton:disabled {{ background-color: {t['disabled_bg']}; color: {t['disabled_fg']}; border-color: {t['border_subtle']}; }}"
    )


def btn_danger_css(mode: str | None = None, font_px: int = 12, pad: str = "5px 12px") -> str:
    t = get_tokens(mode)
    return (
        f"QPushButton {{ background-color: {t['danger_bg']}; color: {t['danger_fg']}; font-weight: 600; "
        f"font-size: {font_px}px; padding: {pad}; border-radius: 8px; border: 1px solid {t['danger_border']}; }}"
        f"QPushButton:hover {{ background-color: {t['danger_hover']}; }}"
        f"QPushButton:disabled {{ background-color: {t['disabled_bg']}; color: {t['disabled_fg']}; border-color: {t['border_subtle']}; }}"
    )


def btn_subtle_css(mode: str | None = None, font_px: int = 11.5, pad: str = "3px 10px") -> str:
    t = get_tokens(mode)
    return (
        f"QPushButton {{ background-color: {t['bg_subtle']}; color: {t['text_secondary']}; font-weight: 600; "
        f"font-size: {font_px}px; padding: {pad}; border-radius: 7px; border: 1px solid {t['border_subtle']}; }}"
        f"QPushButton:hover {{ background-color: {t['accent_tint']}; color: {t['accent_tint_text']}; border-color: {t['accent_tint_border']}; }}"
    )


def info_banner_css(mode: str | None = None, font_px: float = 12.0, pad: str = "8px 12px") -> str:
    """Dual-mode semantic callout banner replacing legacy light-only `#eff6ff` / `#f3f4f6` boxes."""
    t = get_tokens(mode)
    return (
        f"background-color: {t['accent_tint']}; color: {t['accent_tint_text']}; "
        f"border: 1px solid {t['accent_tint_border']}; border-radius: 8px; "
        f"padding: {pad}; font-size: {font_px}px; font-weight: 600;"
    )


def subtle_card_css(mode: str | None = None, pad: str = "10px 12px") -> str:
    t = get_tokens(mode)
    return (
        f"background-color: {t['bg_subtle']}; color: {t['text_primary']}; "
        f"border: 1px solid {t['border_subtle']}; border-radius: 9px; padding: {pad};"
    )


def build_app_stylesheet(mode: str = "light") -> str:
    """Compile the full Stitch Semantic Design System QSS for Video Dubber Studio."""
    t = get_tokens(mode)
    icons = _ensure_svg_assets(mode)

    return f"""
    QMainWindow, QDialog {{
        background-color: {t['bg_canvas']};
    }}
    QWidget {{
        font-family: 'Segoe UI Variable Text', 'Segoe UI', Arial;
        font-size: 13px;
        color: {t['text_primary']};
    }}
    QMenuBar {{
        background-color: {t['bg_surface']};
        color: {t['text_secondary']};
        border-bottom: 1px solid {t['border_subtle']};
        padding: 2px 6px;
        font-size: 12px;
    }}
    QMenuBar::item {{
        padding: 4px 10px;
        border-radius: 6px;
    }}
    QMenuBar::item:selected {{
        background-color: {t['bg_hover']};
        color: {t['text_primary']};
    }}
    QMenu {{
        background-color: {t['bg_surface']};
        color: {t['text_primary']};
        border: 1px solid {t['border_subtle']};
        border-radius: 8px;
        padding: 4px;
    }}
    QMenu::item {{
        padding: 6px 18px;
        border-radius: 6px;
    }}
    QMenu::item:selected {{
        background-color: {t['accent_tint']};
        color: {t['accent_tint_text']};
    }}
    QStatusBar {{
        background-color: {t['bg_surface']};
        color: {t['text_muted']};
        border-top: 1px solid {t['border_subtle']};
        font-size: 11.5px;
        padding: 2px 8px;
    }}

    /* ── Persistent Obsidian Left Rail ──────────────────────────────── */
    QFrame#SidebarRail {{
        background-color: {t['bg_rail']};
        border-right: 1px solid {t['border_rail']};
    }}

    /* ── Elevated Surface Cards ─────────────────────────────────────── */
    QFrame#StudioCard, QFrame#HeaderBar {{
        background-color: {t['bg_surface']};
        border: 1px solid {t['border_subtle']};
        border-radius: 12px;
    }}
    QFrame#ProgressCard {{
        background-color: {t['bg_surface']};
        border: 1px solid {t['border_subtle']};
        border-radius: 12px;
    }}
    QFrame#PillRail {{
        background-color: {t['bg_pill_rail']};
        border: 1px solid {t['border_subtle']};
        border-radius: 9px;
    }}
    QFrame#SubtleDrawer, QFrame#ExportStrip {{
        background-color: {t['bg_subtle']};
        border: 1px solid {t['border_subtle']};
        border-radius: 10px;
    }}
    QToolTip {{
        background-color: {t['console_bg']};
        color: {t['console_fg']};
        border: 1px solid {t['accent']};
        border-radius: 6px;
        padding: 5px 8px;
        font-size: 12px;
    }}
    QTabWidget::pane {{
        background-color: {t['bg_surface']};
        border: 1px solid {t['border_subtle']};
        border-radius: 10px;
        top: -1px;
    }}
    QTabBar::tab {{
        background-color: {t['bg_subtle']};
        color: {t['text_secondary']};
        border: 1px solid {t['border_subtle']};
        border-bottom: none;
        border-top-left-radius: 8px;
        border-top-right-radius: 8px;
        padding: 7px 14px;
        margin-right: 4px;
        font-weight: 600;
        font-size: 12.5px;
    }}
    QTabBar::tab:hover {{
        color: {t['text_primary']};
        background-color: {t['bg_hover']};
    }}
    QTabBar::tab:selected {{
        background-color: {t['bg_surface']};
        color: {t['accent_tint_text']};
        border-color: {t['border_subtle']};
        border-top: 2px solid {t['accent']};
        font-weight: 700;
    }}
    QFrame#ToolLauncherCard {{
        background-color: {t['bg_surface']};
        border: 1px solid {t['border_subtle']};
        border-radius: 12px;
    }}
    QFrame#ToolLauncherCard:hover {{
        border: 1.5px solid {t['accent']};
        background-color: {t['bg_subtle']};
    }}

    QGroupBox {{
        background-color: {t['bg_surface']};
        font-weight: 700;
        color: {t['text_primary']};
        border: 1px solid {t['border_subtle']};
        border-radius: 12px;
        margin-top: 10px;
        padding-top: 12px;
    }}
    QGroupBox::title {{
        subcontrol-origin: margin;
        left: 14px;
        padding: 0 6px;
        color: {t['text_primary']};
        font-size: 12.5px;
    }}

    /* ── Tactile Inputs, Custom Vector ComboBox & SpinBox ───────────── */
    QLineEdit, QPlainTextEdit {{
        background-color: {t['bg_surface']};
        border: 1px solid {t['border_control']};
        border-radius: 8px;
        padding: 5px 10px;
        min-height: 22px;
        color: {t['text_primary']};
        selection-background-color: {t['accent']};
        selection-color: #ffffff;
    }}
    QLineEdit:hover, QPlainTextEdit:hover {{
        border-color: {t['border_hover']};
    }}
    QLineEdit:focus, QPlainTextEdit:focus {{
        border: 1.5px solid {t['accent']};
    }}

    QComboBox {{
        background-color: {t['bg_surface']};
        border: 1px solid {t['border_control']};
        border-radius: 8px;
        padding: 5px 28px 5px 10px;
        min-height: 22px;
        color: {t['text_primary']};
    }}
    QComboBox:hover {{
        border-color: {t['border_hover']};
        background-color: {t['bg_subtle']};
    }}
    QComboBox:focus, QComboBox:on {{
        border: 1.5px solid {t['accent']};
    }}
    QComboBox::drop-down {{
        subcontrol-origin: padding;
        subcontrol-position: top right;
        width: 24px;
        border: none;
        background: transparent;
    }}
    QComboBox::down-arrow {{
        image: url({icons['chev_down']});
        width: 11px;
        height: 11px;
    }}
    QComboBox QAbstractItemView {{
        background-color: {t['bg_surface']};
        color: {t['text_primary']};
        border: 1px solid {t['border_control']};
        border-radius: 8px;
        padding: 4px;
        outline: 0;
        selection-background-color: {t['accent_tint']};
        selection-color: {t['accent_tint_text']};
    }}
    QComboBox QAbstractItemView::item {{
        min-height: 28px;
        padding: 4px 8px;
        border-radius: 6px;
    }}

    QSpinBox, QDoubleSpinBox {{
        background-color: {t['bg_surface']};
        border: 1px solid {t['border_control']};
        border-radius: 8px;
        padding: 4px 22px 4px 9px;
        min-height: 22px;
        color: {t['text_primary']};
        font-family: 'Cascadia Mono', 'Consolas', 'Segoe UI';
        font-size: 12.5px;
    }}
    QSpinBox:hover, QDoubleSpinBox:hover {{
        border-color: {t['border_hover']};
    }}
    QSpinBox:focus, QDoubleSpinBox:focus {{
        border: 1.5px solid {t['accent']};
    }}
    QSpinBox::up-button, QDoubleSpinBox::up-button {{
        subcontrol-origin: border;
        subcontrol-position: top right;
        width: 20px;
        border: none;
        border-top-right-radius: 7px;
        background: transparent;
    }}
    QSpinBox::down-button, QDoubleSpinBox::down-button {{
        subcontrol-origin: border;
        subcontrol-position: bottom right;
        width: 20px;
        border: none;
        border-bottom-right-radius: 7px;
        background: transparent;
    }}
    QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover,
    QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {{
        background-color: {t['bg_hover']};
    }}
    QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{
        image: url({icons['chev_up']});
        width: 9px;
        height: 9px;
    }}
    QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{
        image: url({icons['chev_down']});
        width: 9px;
        height: 9px;
    }}

    QComboBox:disabled, QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled {{
        background-color: {t['disabled_bg']};
        color: {t['disabled_fg']};
        border-color: {t['border_subtle']};
    }}

    /* ── Custom Modern CheckBox (Zero Windows-98 Boxes) ─────────────── */
    QCheckBox {{
        spacing: 7px;
        color: {t['text_primary']};
        font-weight: 600;
        font-size: 12.5px;
    }}
    QCheckBox::indicator {{
        width: 16px;
        height: 16px;
        border-radius: 5px;
        border: 1.5px solid {t['border_control']};
        background-color: {t['bg_surface']};
    }}
    QCheckBox::indicator:hover {{
        border-color: {t['accent']};
    }}
    QCheckBox::indicator:checked {{
        background-color: {t['accent']};
        border-color: {t['accent']};
        image: url({icons['check']});
    }}

    /* ── Sleek Video Timeline Slider ────────────────────────────────── */
    QSlider::groove:horizontal {{
        height: 5px;
        background: {t['border_subtle']};
        border-radius: 3px;
    }}
    QSlider::sub-page:horizontal {{
        background: {t['accent']};
        border-radius: 3px;
    }}
    QSlider::handle:horizontal {{
        background: {t['bg_surface']};
        border: 2px solid {t['accent']};
        width: 14px;
        height: 14px;
        margin: -5px 0;
        border-radius: 8px;
    }}
    QSlider::handle:horizontal:hover {{
        background: {t['accent']};
    }}

    /* ── Buttons ────────────────────────────────────────────────────── */
    QPushButton {{
        background-color: {t['bg_surface']};
        border: 1px solid {t['border_control']};
        padding: 6px 13px;
        border-radius: 8px;
        color: {t['text_primary']};
        font-weight: 600;
    }}
    QPushButton:hover {{
        background-color: {t['bg_hover']};
        border-color: {t['border_hover']};
    }}
    QPushButton:disabled {{
        background-color: {t['disabled_bg']};
        color: {t['disabled_fg']};
        border-color: {t['border_subtle']};
    }}

    /* ── Crisp Data Tables ──────────────────────────────────────────── */
    QTableWidget {{
        background-color: {t['bg_surface']};
        alternate-background-color: {t['table_alt']};
        border: 1px solid {t['border_subtle']};
        border-radius: 10px;
        gridline-color: {t['table_grid']};
        selection-background-color: {t['table_sel_bg']};
        selection-color: {t['table_sel_fg']};
        outline: 0;
    }}
    QTableWidget::item {{
        padding: 4px 6px;
        border: none;
    }}
    QHeaderView::section {{
        background-color: {t['bg_subtle']};
        font-weight: 700;
        font-size: 12px;
        color: {t['text_secondary']};
        border: none;
        border-bottom: 1px solid {t['border_subtle']};
        padding: 8px 6px;
    }}

    /* ── Progress Bars & Scrollbars ─────────────────────────────────── */
    QProgressBar {{
        background-color: {t['border_subtle']};
        border: none;
        border-radius: 4px;
    }}
    QProgressBar::chunk {{
        background-color: {t['accent']};
        border-radius: 4px;
    }}
    QScrollBar:vertical {{
        background: {t['scroll_track']}; width: 8px; margin: 2px; border-radius: 4px;
    }}
    QScrollBar::handle:vertical {{
        background: {t['scroll_handle']}; min-height: 28px; border-radius: 4px;
    }}
    QScrollBar::handle:vertical:hover {{ background: {t['scroll_handle_hover']}; }}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0px; }}
    QScrollBar:horizontal {{
        background: {t['scroll_track']}; height: 8px; margin: 2px; border-radius: 4px;
    }}
    QScrollBar::handle:horizontal {{
        background: {t['scroll_handle']}; min-width: 28px; border-radius: 4px;
    }}
    QScrollBar::handle:horizontal:hover {{ background: {t['scroll_handle_hover']}; }}
    QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width: 0px; }}

    QSplitter::handle {{
        background: transparent;
    }}
    """
