"""Blender 4.2+ / 5.0+ Action F-Curve compatibility helpers & optional Joobitz Studio launcher.

The Joobitz Blender add-on is 100% standalone (pure Python + NumPy) and does NOT require
joobitz.exe or joobitz-cli.exe to import/export NSMBU Deluxe models, textures, or animations.
"""

import os
import shutil
import subprocess
from pathlib import Path
from typing import Optional

import bpy


def _addon_prefs():
    addon = bpy.context.preferences.addons.get(__package__)
    return addon.preferences if addon else None


def find_studio_executable() -> Optional[str]:
    """Optionally locates Joobitz Studio (joobitz.exe) for the 'Open in Joobitz' shortcut."""
    prefs = _addon_prefs()
    if prefs and getattr(prefs, "studio_path", ""):
        p = Path(bpy.path.abspath(prefs.studio_path))
        if p.is_file():
            return str(p)
    exe = "joobitz.exe" if os.name == "nt" else "joobitz"
    addon_dir = Path(__file__).resolve().parent
    repo_root = addon_dir.parent.parent
    for cand in (
        addon_dir / "bin" / exe,
        repo_root / "target" / "release" / exe,
        repo_root / "target" / "debug" / exe,
    ):
        if cand.is_file():
            return str(cand)
    which = shutil.which(exe)
    return str(Path(which)) if which else None


def launch_studio(file_path: Optional[str] = None) -> None:
    studio = find_studio_executable()
    if not studio:
        raise RuntimeError(
            "Joobitz Studio executable not configured. Set its path in Edit > Preferences > Add-ons > Joobitz."
        )
    cmd = [studio]
    if file_path and os.path.isfile(file_path):
        cmd.append(file_path)
    subprocess.Popen(cmd)


# ---- Blender 4.x & Blender 5.0+ Action F-Curve Compatibility Helpers ----

def get_action_fcurves(action, target_id, create: bool = False):
    """Returns the F-Curves collection for `action` on both Blender 4.x and Blender 5.0+ Action Slots."""
    if hasattr(action, "fcurves") and not hasattr(action, "layers"):
        return action.fcurves

    if hasattr(action, "layers"):
        if len(action.layers) == 0:
            if not create:
                return []
            layer = action.layers.new("Layer")
        else:
            layer = action.layers[0]

        if len(layer.strips) == 0:
            if not create:
                return []
            strip = layer.strips.new(type="KEYFRAME")
        else:
            strip = layer.strips[0]

        slot = None
        if target_id is not None and hasattr(action, "slots"):
            id_type = getattr(target_id, "id_type", "OBJECT")
            for s in action.slots:
                if getattr(s, "target_id_type", id_type) == id_type:
                    slot = s
                    break
            if slot is None and create:
                slot = action.slots.new(id_type=id_type, name=target_id.name)
            if slot is not None and hasattr(target_id, "animation_data") and target_id.animation_data:
                try:
                    target_id.animation_data.action_slot = slot
                except Exception:
                    pass
        elif hasattr(action, "slots") and len(action.slots) > 0:
            slot = action.slots[0]

        if slot is None:
            return []

        bag = strip.channelbag(slot, ensure=create)
        return bag.fcurves if bag is not None else []

    return getattr(action, "fcurves", [])
