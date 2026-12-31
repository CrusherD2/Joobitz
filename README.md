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

Studio is a native Windows app with a live 3D viewport and a tab each for models, materials, textures, animations, shaders, and sounds. It is styled after the game's own menus.

- Open model and animation `.szs` files in any order
- **Head** mounts a paired `*H_model` onto the body's `face_1` bone
- Edit **Skin Count (0–4)** per shape
- Add, duplicate, and delete materials
- Switch a material between Opaque, Cutout, and See-through
- Edit `Wii_UBER` shader options, render infos, shader params, and samplers
- Sampler slots keep the `_a0` / `_a1` / `_a2` names and show a texture thumbnail beside each one
- Preview skeletal, visibility, and texture-pattern animations on a timeline drawn as a course: keyframes are coins, and the end is a pipe when the animation loops or a goal pole when it doesn't
- Hear every sound in `Sound.bfsar` as the game plays it, see the waves it is made of, and export or replace each one
- Bulk-export sounds (as heard, or their original waves) and bulk-replace waves from a folder. Waves are named after the sound that plays them, with `_wave1`, `_wave2` and so on when it has several
- Viewport with an endless floor grid, a clickable axis gizmo, and a skeleton drawn in front of the model
- Dark and light mode, with the frame in one of four colors, under **File → Settings**
- **File → Open Recent** remembers the last opened files, and **Close All** closes everything
- Finds new versions on this repository's releases page, and updates itself from **Settings → Updates**
- Reloading, closing, and exiting ask first when there are unsaved changes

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
- `Ctrl+S` / `Ctrl+Shift+S` — save every changed file / save the current one as
- `Ctrl+R` — reload the open files from disk
- `Ctrl+W` — close all
- `Ctrl+,` — settings
- `Q` / `E` — previous / next tab
- `←` / `→` — one frame back / forward
- `Space` — play or pause the current animation, or play / stop the selected sound
- `Ctrl+E` / `Ctrl+H` — export / replace the selected sound in Sound Studio
- `1` / `3` / `7` — front / right / top view, again for the opposite side; `F` — frame the model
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

Under **More Save Options**, both buttons save a copy of the opened archive and leave the original alone. Each action keeps its own name: it replaces the animation with that name, or is added as a new one.

- **Save Copy As...** saves the armature's active action.
- **Save All Actions to Copy...** lets you tick which actions to save, and shows whether each one replaces an animation or adds a new one.

Visibility tracks can be added from the **Vis & Mat** tab and keyed with `0` (hidden) or `1` (visible).

**Open in Joobitz** in the viewport header is optional and only launches Studio if it is installed.

### Updates

The add-on looks for a new version when Blender starts and offers it at the top of the **Joobitz** tab. **Update Now** switches to it without restarting Blender. You can also check from the **Tools** tab or the add-on's preferences, where the check at startup can be turned off.

This needs **Preferences → System → Allow Online Access**. A copy that runs from a clone of this repository isn't overwritten: update it with Git. Version 0.1.0 can't update itself, in Studio or in Blender, so install the next version by hand.

### Files saved with 0.1.0

Version 0.1.0 wrote a wrong header into the `.szs` files it saved, from both Studio and the add-on, so Switch Toolbox shows no animations in them. To repair one, open it in a newer Studio and save it, or replace an animation in it with the newer add-on.

## Tests

```powershell
cargo test --workspace
```

Format and UI tests look for game files in the folder `JOOBITZ_TEST_FILES` points to. If those files are missing, the tests skip instead of failing.

## Releases

Studio and the add-on read the latest release of this repository, so a release needs:

- a tag such as `v0.2.0`, matching the version in `Cargo.toml` and the add-on's `bl_info`
- `Joobitz-Studio-v0.2.0-windows.zip`, containing `joobitz.exe` and `joobitz-cli.exe`
- `joobitz_blender-v0.2.0.zip`, containing the `joobitz_blender` folder

Drafts and pre-releases are not offered as updates.

## License

MIT. See [LICENSE](LICENSE). The Baloo 2 font in `assets/fonts` is under the [SIL Open Font License](assets/fonts/Baloo2-OFL.txt).
