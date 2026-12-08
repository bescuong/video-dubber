# Video Dubber Studio — Semantic Design System (`DESIGN.md`)

> Synthesized using the **Google Stitch `taste-design` & `design-md`** methodology for desktop creative production software (PySide6 / Qt6).

---

## 1. Visual Atmosphere & Design Intent
- **Personality:** Precision Broadcast & Post-Production Studio — calm, disciplined, tactile, and focused on video frames and dialogue scripts rather than decorative chrome.
- **Density Calibration:** `6 / 10` (*Daily Studio Balanced*) — spacious enough to eliminate eye fatigue over multi-hour dubbing sessions, structured enough to keep high-frequency tools 1 click away.
- **Surface Philosophy:** Pure neutral **Zinc** tonal hierarchy (never mixing warm gray with cool blue-slate; never pure `#000000`). Content frames float via crisp `1px` hairline borders and subtle surface stepping instead of heavy drop shadows.
- **Dual-Mode Native Support:** Instant switch between **☀ Sáng Studio (Daylight Zinc)** and **🌙 Tối Studio (Obsidian Zinc)** persisted across sessions.

---

## 2. Calibrated Color Palette & Semantic Roles

### Singular Accent (Strict Saturation < 80%, Anti-AI-Purple-Slop)
| Token | Light Studio | Dark Studio | Semantic Role |
|---|---|---|---|
| `accent.primary` | **Studio Teal** `#0D9488` | **Luminous Teal** `#14B8A6` | Primary CTA, active nav indicator, active slider track, focus ring |
| `accent.hover` | **Deep Teal** `#0F766E` | **Bright Teal** `#2DD4BF` | Primary CTA hover state |
| `accent.tint` | **Mist Teal** `#F0FDFA` | **Deep Ink Teal** `#0D2C2B` | Tonal secondary buttons, active table selection, subtle highlight badges |
| `accent.tintBorder` | **Soft Teal Hairline** `#99F6E4` | **Muted Teal Edge** `#115E59` | Border for tonal accent buttons & active progress card |

### Absolute Neutral Zinc Scale (Zero Warm/Cool Drift)
| Token | Light Studio | Dark Studio | Semantic Role |
|---|---|---|---|
| `bg.canvas` | **Alabaster Zinc** `#F4F4F5` | **Obsidian Zinc** `#09090B` | Main application workspace canvas |
| `bg.surface` | **Pure Surface** `#FFFFFF` | **Carbon Card** `#111114` | Primary cards (`StudioCard`, `HeaderBar`), tables, input fields |
| `bg.subtle` | **Soft Zinc** `#FAFAFA` | **Elevated Slate-Zinc** `#18181B` | Alternating table rows, segmented pill rail, hover button fill |
| `bg.rail` | **Obsidian Rail** `#111114` | **Deep Rail** `#050507` | Persistent 228px left studio navigation rail |
| `border.subtle` | **Zinc Hairline** `#E4E4E7` | **Carbon Hairline** `#27272A` | Card borders, table headers, dividers |
| `border.control` | **Control Edge** `#D4D4D8` | **Control Edge Dark** `#3F3F46` | Input, ComboBox, SpinBox, and default button borders |
| `text.primary` | **Charcoal Ink** `#18181B` | **Crisp Off-White** `#F4F4F5` | Headings, active labels, dialogue text |
| `text.secondary` | **Graphite** `#52525B` | **Silver Zinc** `#A1A1AA` | Field labels, secondary metadata, idle tabs |
| `text.muted` | **Ash Zinc** `#71717A` | **Dim Zinc** `#71717A` | Placeholders, micro-section titles, disabled controls |

### Restrained Functional Status Colors
- **Success (`#059669` Light / `#10B981` Dark):** Completed stage pills, saved API badge, finished downloads.
- **Warning (`#B45309` Light / `#F59E0B` Dark):** Missing API key hint, outdated GPU driver bar.
- **Danger (`#BE123C` Light / `#FB7185` Dark):** Cancel / Stop running task, Voice Record active, Sign Out.

---

## 3. Typographic Architecture
- **UI Sans Stack:** `'Segoe UI Variable Text', 'Segoe UI', Arial, sans-serif` (clean, legible Vietnamese diacritics at all DPI scales; serif fonts strictly banned).
- **Monospace Stack:** `'Cascadia Mono', 'Consolas', monospace` exclusively for timecodes (`00:00 / 00:00`), percentages (`22%`), speed multipliers (`1.00x`), and console output.
- **Hierarchy Scale:**
  - Studio Page Heading: `16px`, Bold (`700`), `-0.01em` visual weight.
  - Card Header: `13px`, Bold (`700`), `text.primary`.
  - Section Micro-Label: `10.5px`, Bold (`700`), uppercase muted `text.muted`.
  - Body / Controls / Table Cells: `12.5px – 13px`, Regular/Semibold (`400 / 600`).
  - Badges & Helper Hints: `11px – 11.5px`.

---

## 4. Component & Layout Rules
1. **Strict Single-Primary CTA Hierarchy:** Each workspace screen has at most ONE solid primary Studio Teal CTA (`⚡ BẮT ĐẦU DỊCH & LỒNG TIẾNG`, `⬇ Tải Ngay`, `🎬 Tạo Video Tóm Tắt Phim`). Supporting actions use Tonal Teal (`accent.tint`) or Neutral Outline buttons.
2. **Custom Vector Controls (Zero Legacy OS Chrome):** All `QComboBox` dropdown chevrons, `QSpinBox` steppers, `QCheckBox` ticks, and `QSlider` tracks use crisp custom SVG assets generated to match the active light/dark palette (`min-height: 32px`, `border-radius: 8px`).
3. **Zero Squished Inputs:** Every editable input (`ed_input`, `ed_kw`, `ed_batch_out`, `cb_omni_preset`, `slider_time`) has explicit minimum width & stretch priority so controls never collapse into narrow stubs at `1280×760` or `1440×860`.
4. **8px Spatial Grid:** Outer workspace margin `14px`, card padding `12px 14px`, inter-card gap `10px`, intra-row control gap `8px`, consistent border radii (`12px` cards, `8px` inputs/buttons, `6px` badges).
5. **Banned Anti-Patterns:** No purple/blue neon glow buttons, no rainbow 6-color card grids, no pure `#000000` backgrounds, no raw Windows 98 3D bevels, no overflowing status bars.
