# Joobitz

Joobitz is a modding toolkit for **New Super Mario Bros. U Deluxe**. It replaces the Switch Toolbox / Collada / SMD / browser-audio workflow with a native desktop studio and a standalone Blender add-on.

The two tools work on the same game files and can be used together or separately:

- **Joobitz Studio** — desktop editor for models, materials, shaders, textures, animations, and `Sound.bfsar`
- **Joobitz Blender Add-on** — Blender 4.2+ / 5.x import and export for models and animations, with no Studio or CLI dependency

Game assets are not included. Use files dumped from your own copy of the game.

## What it handles

| File | What Joobitz does |
| --- | --- |
| `.Nin_NX_NVN.szs` / `.bfres` | Read and write Switch BFRES models, skeletons, shapes, materials, and embedded textures |
| `textures.bntx` | Decode, replace, add, and export BNTX textures |
| `Wii_UBER.Nin_NX_NVN.bfsha` | Inspect shader models and edit material shader options |
| Animation `.szs` | Skeletal (`FSKA`), material / eye (`FMAA`), and bone visibility (`FBVS`) animations |
| `Sound.bfsar` | Browse, play, export, and replace character voices and other waves |

## Joobitz Studio

Studio is a native Windows app with a live 3D viewport, independent left-rail tabs, and a Sound Studio.

- Open model and animation `.szs` files in any order
- **Attach Head** mounts a paired `*H_model` onto the body's `face_1` bone
- Edit **Skin Count (0–4)** per shape
- Add, duplicate, and delete materials
- Apply Opaque, Alpha Mask, and Translucent presets
- Edit `Wii_UBER` shader options, render infos, shader params, and samplers
- Sampler slots keep the `_a0` / `_a1` / `_a2` names and show a texture thumbnail beside each one
- Preview skeletal, visibility, and texture-pattern animations
- Play `Sound.bfsar` immediately, bulk-export WAVs, and bulk-replace from a folder
- **File → Open Recent** remembers the last opened files

### Build and run

Requires a recent stable Rust toolchain.

```powershell
cargo build --release --workspace
.\target\release\joobitz.exe
```

Optional CLI for inspect / convert / skeleton-fix scripts:

```powershell
.\target\release\joobitz-cli.exe inspect PeachMdl.Nin_NX_NVN.szs
```

### Studio shortcuts

- `Ctrl+O` — open a `.szs`, `.bfres`, or `.bfsar`
- `Ctrl+S` / `Ctrl+Shift+S` — save / save as
- `Space` — play or pause the current animation, or play / stop the selected sound
- `Ctrl+E` — export the selected wave as `.wav` in Sound Studio
- `Ctrl+R` — replace the selected wave in Sound Studio
- Viewport: left-drag orbit, middle/right-drag pan, scroll zoom

## Blender add-on

The add-on is standalone. It ships its own Python NSMBU Deluxe readers and writers and does not need `joobitz.exe` or `joobitz-cli.exe`.

### Install

1. Zip the `blender_addon/joobitz_blender` folder.
2. In Blender: **Edit → Preferences → Add-ons → Install from Disk...**
3. Enable **Joobitz — NSMBU Deluxe Tools**.
4. Open the **Joobitz** tab in the 3D Viewport sidebar (`N`).

Blender 4.2 or newer is required. NumPy is used by the add-on and is included with official Blender builds.

### Model workflow

1. **Open Model .szs...** and pick one model from the list, for example `KB_model`.
2. Leave **Attach Matching Head** on to import `KH_model` onto `face_1`.
3. Edit the mesh, weights, materials, or skeleton in Blender.
4. **Replace Model in .szs (Save)** writes back into the opened archive, or use **Save As New .szs...**.

Export keeps Mark Sharp / custom split normals, can pack textures into BNTX, and can auto-align bone axes to a vanilla reference skeleton.

### Animation workflow

1. Select the body armature, for example `KB_model`.
2. **Open Anim .szs...** and pick one animation from the list.
3. **Load onto Selected Model** applies only that animation.
4. Edit the action, then **Replace Selected Anim (Save)** to overwrite it in the archive.

**Save Active Action As...** and **Batch Save All Actions...** write new animation files. Visibility tracks can be added from the **Vis & Mat** tab and keyed with `0` (hidden) or `1` (visible).

**Open in Joobitz** in the viewport header is optional and only launches Studio if it is installed.

## Tests

```powershell
cargo test --workspace
```

Format round-trip tests look for a local NSMBU Deluxe dump. If those files are missing, the tests skip instead of failing.

## License

MIT. See [LICENSE](LICENSE).
