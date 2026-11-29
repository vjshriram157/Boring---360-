# Boring360 Mobile — Design System (`DESIGN.md`)

A precision camera hardware and optical-tool interface inspired by **Raycast** and **Leica / Ricoh Theta** instruments. Every surface prioritizes live optical clarity, tactile control, and high-contrast legibility under varied ambient light.

---

## 1. Strict Anti-Slop Rules
- **No decorative gradients:** Zero purple/blue, rainbow, or multi-stop gradients on cards, buttons, or backgrounds.
- **No nested cards:** Never nest cards inside cards. Separate grouped rows with `1px` hairline dividers or clean spacing.
- **No badge clutter:** Avoid decorative pill badges, glowing halos, or status tags on every item. Use `7px` status dots or tabular monospace values inline.
- **No generic system defaults or emojis:** Never rely on unstyled default body copy for readouts or display headers, and never use Unicode emoji in place of crisp icons or geometric SVGs.
- **No low-contrast grey on tinted surfaces:** Secondary labels must maintain strong legibility on `#08090C` and `#111318` (`#A6ACB8` / `#F4F4F6`); on `#E5A93C` amber surfaces, always use `#08090C` carbon ink.
- **No kickers/eyebrows or verbose fluff:** Controls name their action directly; errors state the cause and recovery concisely.

---

## 2. Hardware Color Palette

| Token | Value | Role |
|---|---|---|
| `canvas` | `#08090C` | Matte carbon primary background & splash surface |
| `surface` | `#111318` | Elevated sheets, input wells, and tactile tiles |
| `surfaceRaised` | `#181B22` | Pressed / active control surface |
| `hudGlass` | `rgba(17, 19, 24, 0.78)` | Translucent matte camera HUD dock & floating bars |
| `hudGlassStrong` | `rgba(8, 9, 12, 0.90)` | High-contrast camera overlays & tags |
| `borderHairline` | `rgba(255, 255, 255, 0.10)` | Crisp `1px` structural hairline border |
| `borderActive` | `rgba(255, 255, 255, 0.22)` | Focused inputs and primary interactive outlines |
| `textPrimary` | `#F4F4F6` | High-contrast off-white primary ink |
| `textSecondary` | `#A6ACB8` | Secondary labels & metadata on dark carbon |
| `textMuted` | `#7D8494` | Placeholders & inactive controls |
| `accent` | `#E5A93C` | Precision amber active focus, reticle lock, primary CTA |
| `accentInk` | `#08090C` | High-contrast carbon text/icons on amber |
| `ok` | `#10B981` | Emerald captured target dot & verified ready state |
| `danger` | `#EF4444` | Offline status & inline validation errors |

---

## 3. Typography & Hierarchy
- **Display Wordmarks & Section Headers:** Uppercase, crisp weight (`700`), positive tracking (`letterSpacing: 1.6` to `3.2`) — intentional hardware engraving feel rather than generic sans-serif headings.
- **Screen & Sheet Titles:** Clean geometric weight (`600`–`700`), tight tracking (`-0.2`), `#F4F4F6`.
- **Telemetry & Numeric Readouts:** Platform monospace (`Menlo` on iOS, `monospace` on Android) with `fontVariant: ['tabular-nums']` for yaw/pitch angles, `0 / 20` sphere coverage, percentages, IP/host strings, and elapsed timers.

---

## 4. Spacing, Radii & Borders
- **Spacing Scale:** `4`, `8`, `12`, `16`, `20`, `24`.
- **Radii:**
  - `8px` (`sm`): input wells, compact action buttons, frame tiles
  - `12px` (`md`): primary CTAs, alert bars, floating progress bars
  - `16px` (`lg`): bottom modal sheets (top corners)
  - `999px` (`pill`): camera HUD pills and circular shutter controls
- **Elevation:** Declare elevation once via a `1px` hairline border (`borderHairline`), never a border + blurry drop shadow together.

---

## 5. Motion & Micro-Interactions
- **Native Driver Transitions:** Use `Animated` (`useNativeDriver: true`) for splash reveal, scale/opacity transitions, and crisp tactile feedback.
- **Tactile Press Feedback:** Buttons respond immediately with subtle scale (`0.97`) or opacity (`0.75`) plus `expo-haptics` (`ImpactFeedbackStyle.Medium`) on sphere node capture.
