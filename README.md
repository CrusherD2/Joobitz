# Joobitz — New Super Mario Bros. U Deluxe Modding Studio & Blender Add-on

**Joobitz** is a two-part toolkit for modding **New Super Mario Bros. U Deluxe** (`.Nin_NX_NVN.szs`, Switch BFRES v8.1.1, BNTX, `Wii_UBER.Nin_NX_NVN.bfsha`, and `Sound.bfsar`):

1. **Joobitz Studio** (`joobitz.exe`) — A native Rust + `egui`/`wgpu` desktop studio modeled on SSBH Studio's clean dark UI with live `Wii_UBER` 3D shading, full shader/material editing, editable Skin Count (0–4), embedded BNTX texture studio, skeletal + visibility + texture-pattern animation preview, and a native instant-playback `Sound.bfsar` Studio.
2. **Joobitz Blender Add-on** (`blender_addon/joobitz_blender`) — A Blender 4.2+ / 5.0+ add-on for direct `.Nin_NX_NVN.szs` / `.bfres` model, skeletal animation (`FSKA`), and visibility animation (`FBVS` / `FMAA`) import & export via `joobitz-cli`, with an **Open in Joobitz** topbar button.

---

## Pain Points Eliminated

| Old Workflow (Switch-Toolbox + Collada + SMD + Web Audio Tool) | Joobitz |
| --- | --- |
| Export `.DAE`, lose **Mark Sharp** / custom split normals | Direct `.Nin_NX_NVN.szs` / `.bfres` export preserving split normals & sharp edges |
| Run `fix_skeleton.py` manually to fix Z-up vs Y-up & bone axes | Automatic Z-up ↔ Y-up & Reference Skeleton Axis Alignment built into both Blender export & Joobitz Studio (including Straighten Legs, Pelvis Height, Lift, Gimbal Nudge, `*_all_root` auto-wrap) |
| **Skin Count** locked to 1 unless mesh matches original name | Editable **Skin Count (0–4)** per shape in Joobitz Studio & Blender (or Auto from weights), automatically updating `_i0`/`_w0`, `FSKL` palettes, and inverse bind matrices |
| Can't add materials, can't edit shaders, no alpha eyelashes | Add / Duplicate / Delete materials, edit `Wii_UBER` Shader Options / RenderInfos / ShaderParams / Samplers live, one-click **Alpha Mask (Cutout)** & **Translucent** presets, and inspect/swap `Wii_UBER.Nin_NX_NVN.bfsha` |
| Source Engine `.SMD` exporter + single-collection hack | Direct `FSKA` export from active Action or batch-export all Actions in Blender 4.2+ & 5.0+ |
| Must open Anim folder before Model; frame count stuck until reopen | Open Model & Animation `.szs` in **any order**; editing `Frame Count` updates immediately |
| Vis mesh animations unknown | Full read, write, preview, and Blender keyframing for **Bone Visibility (`FBVS`)** and **Material Visibility (`FMAA _fvm`)** + **Eye Texture Pattern (`FMAA _ftp`)** |
| Browser-based `Sound.bfsar` tool, slow "Render and play", trailing silence, no shortcuts, no character bulk export | Native `cpal` instant-playback **Sound Studio**, zero blank silence, `Ctrl+S` / `Ctrl+Shift+S` / `Ctrl+R` / `Ctrl+E` / `Space` shortcuts, character quick-filter chips, multi-select **Bulk Export WAVs**, and **Bulk Replace from Folder** |

---

## Building

Requires Rust stable (`cargo`).

```powershell
# Build Joobitz Studio + joobitz-cli (release)
cargo build --release --workspace

# Run Joobitz Studio
.\target\release\joobitz.exe

# Run full unit + real NSMBU DX integration tests
cargo test -p joobitz_formats
```

Outputs:
- `target/release/joobitz.exe` — Joobitz Studio desktop application
- `target/release/joobitz-cli.exe` — Fast native bridge used by the Blender add-on

---

## Installing the Blender Add-on (Blender 4.2+ / 5.0+)

1. Zip the `blender_addon/joobitz_blender` folder (or point Blender at it).
2. In Blender: **Edit → Preferences → Add-ons → Install from Disk...** and enable **Joobitz — NSMBU Deluxe Tools**.
3. Open the **Joobitz** tab in the 3D Viewport sidebar (`N`), or click **Open in Joobitz** in the 3D Viewport header.
   - `joobitz-cli.exe` and `joobitz.exe` are auto-detected from `target/release/` or `target/debug/` (or set their paths in Add-on Preferences).

---

## Vis Mesh Animations in NSMBU Deluxe

NSMBU Deluxe supports two native BFRES visibility animation mechanisms (plus texture-pattern swaps for Mario/Luigi/Peach win expressions):

1. **Bone Visibility (`FBVS`)** — Hides/shows any shape attached to a bone on exact frames (StepBool curve). In Blender, use **Joobitz → Vis & Mat → Add Bone Vis Track (FBVS)** and keyframe `0` (hidden) / `1` (visible).
2. **Material Visibility (`FMAA _fvm`)** — Hides/shows any material on exact frames. Use **Add Material Vis Track (FMAA _fvm)** in Blender or **Model → + New Material Vis Anim** in Joobitz Studio.
3. **Texture Pattern (`FMAA _ftp`)** — Swaps eye/mouth textures frame-by-frame (e.g., `PH_goal_puton_cap_ftp`, `PH_goal_glad_ftp`). Previewed live in Joobitz Studio's 3D viewport alongside skeletal animations.

---

## Keyboard Shortcuts (Joobitz Studio)

- `Ctrl+O` — Open `.szs` / `.bfres` / `Sound.bfsar` (or drag-and-drop onto the window)
- `Ctrl+S` / `Ctrl+Shift+S` — Save / Save As
- `Space` — Play / Pause animation (or Play / Stop audio in Sound Studio)
- `Ctrl+E` (Sound Studio) — Export selected wave as `.wav`
- `Ctrl+R` (Sound Studio) — Replace selected wave from `.wav` or `.bfwav`
- Viewport: Left-drag = Orbit · Middle/Right-drag = Pan · Scroll = Zoom
