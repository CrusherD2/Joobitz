"""Finds newer add-on releases on GitHub and installs them over this copy, without restarting Blender."""

import hashlib
import io
import json
import re
import shutil
import sys
import tempfile
import threading
import urllib.error
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

import addon_utils
import bpy

LATEST = "https://api.github.com/repos/CrusherD2/Joobitz/releases/latest"
RELEASES_PAGE = "https://github.com/CrusherD2/Joobitz/releases"
FOLDER = "joobitz_blender"
LARGEST_DOWNLOAD = 50 << 20

# IDLE, CHECKING, UP_TO_DATE, AVAILABLE, INSTALLING, UPDATED or FAILED
state = "IDLE"
message = ""
release = None

_finished = None


def current_version() -> tuple:
    return tuple(sys.modules[__package__].bl_info["version"])


def version_text(version) -> str:
    return ".".join(str(n) for n in version)


def parse_version(tag: str) -> tuple:
    found = re.fullmatch(r"v?(\d+)\.(\d+)(?:\.(\d+))?(?:[-+].*)?", tag)
    return tuple(int(n or 0) for n in found.groups()) if found else ()


def is_source_copy() -> bool:
    """Whether this runs from the repository, whose files an update must not overwrite."""
    return any((folder / ".git").exists() for folder in Path(__file__).resolve().parents)


def is_online() -> bool:
    return getattr(bpy.app, "online_access", True)


def _get(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "Joobitz"})
    with urllib.request.urlopen(request, timeout=30) as response:
        data = response.read(LARGEST_DOWNLOAD + 1)
    if len(data) > LARGEST_DOWNLOAD:
        raise RuntimeError("the download is too large")
    return data


def find_latest() -> dict:
    try:
        found = json.loads(_get(LATEST))
    except urllib.error.HTTPError as e:
        if e.code in (403, 429):
            raise RuntimeError("GitHub is getting too many requests, try again later") from e
        raise
    asset = next((a for a in found["assets"]
                  if a["name"].startswith(FOLDER) and a["name"].endswith(".zip")), None)
    return {
        "version": parse_version(found["tag_name"]),
        "page": found["html_url"],
        "url": asset["browser_download_url"] if asset else "",
        "digest": (asset.get("digest") or "") if asset else "",
    }


def download(found: dict) -> dict:
    """The add-on's files in a release, by their path inside the add-on's folder."""
    if not found["digest"].startswith("sha256:"):
        raise RuntimeError("the download can't be verified")
    data = _get(found["url"])
    if hashlib.sha256(data).hexdigest() != found["digest"][len("sha256:"):].lower():
        raise RuntimeError("the download is damaged, try again")
    return read_zip(data)


def read_zip(data: bytes) -> dict:
    files = {}
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        if sum(info.file_size for info in archive.infolist()) > LARGEST_DOWNLOAD:
            raise RuntimeError("the download is too large")
        for info in archive.infolist():
            path = PurePosixPath(info.filename.replace("\\", "/"))
            if info.is_dir() or "__pycache__" in path.parts:
                continue
            if path.parts[0] != FOLDER or ".." in path.parts or ":" in str(path):
                raise RuntimeError(f"the download has an unexpected file: {info.filename}")
            files["/".join(path.parts[1:])] = archive.read(info)
    if "__init__.py" not in files:
        raise RuntimeError("the download doesn't contain the add-on")
    return files


class Replacement:
    """Files written over the add-on, which can be put back."""

    def __init__(self, folder: Path, files: dict):
        self.folder = folder
        self.backup = Path(tempfile.mkdtemp(prefix="joobitz_backup_"))
        self.written = []
        try:
            for name, data in files.items():
                target = folder / name
                if target.is_file():
                    saved = self.backup / name
                    saved.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(target, saved)
                self.written.append(name)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
        except OSError:
            self.undo()
            raise

    def undo(self):
        for name in self.written:
            saved = self.backup / name
            if saved.is_file():
                shutil.copyfile(saved, self.folder / name)
            else:
                (self.folder / name).unlink(missing_ok=True)
        self.finish()

    def finish(self):
        shutil.rmtree(self.backup, ignore_errors=True)


def _restart_addon() -> bool:
    """Turns the add-on off and on, reading its files again. Its preferences stay."""
    addon_utils.disable(__package__, default_set=False)
    for name in [n for n in sys.modules if n == __package__ or n.startswith(__package__ + ".")]:
        del sys.modules[name]
    return addon_utils.enable(__package__, default_set=False) is not None


def _apply(files: dict):
    if is_source_copy():
        raise RuntimeError("this copy runs from its source folder")
    replacement = Replacement(Path(__file__).parent, files)
    if _restart_addon():
        replacement.finish()
        result = ("UPDATED", "")
    else:
        replacement.undo()
        _restart_addon()
        result = ("FAILED", "The new version didn't start, so the previous one was put back")
    # The add-on now runs from newly loaded modules, not this one.
    new = sys.modules.get(__package__ + ".updates")
    if new:
        new.state, new.message = result


def _redraw():
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type in {"VIEW_3D", "PREFERENCES"}:
                area.tag_redraw()


def _poll():
    """Runs in Blender's own thread, as nothing else may touch its data."""
    global state, message, release, _finished
    if _finished is None:
        return 0.2
    kind, value = _finished
    _finished = None
    if kind == "RELEASE":
        release = value
        newer = bool(value["version"]) and value["version"] > current_version()
        state = "AVAILABLE" if newer else "UP_TO_DATE"
    elif kind == "FILES":
        try:
            _apply(value)
        except Exception as e:
            state, message = "FAILED", f"Couldn't update: {e}"
    else:
        state, message = "FAILED", value
    _redraw()
    return None


def _start(new_state: str, failure: str, kind: str, work):
    global state, message
    state, message = new_state, ""

    def run():
        global _finished
        try:
            _finished = (kind, work())
        except Exception as e:
            _finished = ("ERROR", f"{failure}: {e}")

    threading.Thread(target=run, daemon=True).start()
    bpy.app.timers.register(_poll, first_interval=0.2)


def check():
    if state not in {"CHECKING", "INSTALLING"}:
        _start("CHECKING", "Couldn't check for updates", "RELEASE", find_latest)


def install():
    found = release
    _start("INSTALLING", "Couldn't update", "FILES", lambda: download(found))


def _check_at_start():
    addon = bpy.context.preferences.addons.get(__package__)
    if state == "IDLE" and is_online() and addon and addon.preferences.check_updates:
        check()


class JOOBITZ_OT_check_updates(bpy.types.Operator):
    bl_idname = "joobitz.check_updates"
    bl_label = "Check for Updates"
    bl_description = "Look for a newer version of this add-on on GitHub"

    def execute(self, context):
        if not is_online():
            self.report({"ERROR"}, "Turn on Preferences > System > Allow Online Access first.")
            return {"CANCELLED"}
        check()
        return {"FINISHED"}


class JOOBITZ_OT_install_update(bpy.types.Operator):
    bl_idname = "joobitz.install_update"
    bl_label = "Update Now"
    bl_description = "Download the new version and switch to it. Your scene stays as it is"

    @classmethod
    def poll(cls, context):
        return state == "AVAILABLE" and bool(release["url"]) and not is_source_copy()

    def execute(self, context):
        if not is_online():
            self.report({"ERROR"}, "Turn on Preferences > System > Allow Online Access first.")
            return {"CANCELLED"}
        install()
        return {"FINISHED"}


def has_news() -> bool:
    return state in {"AVAILABLE", "INSTALLING", "UPDATED"}


def draw_news(layout):
    """Shown on top of the sidebar, only when there is something to do or know."""
    if has_news():
        draw_status(layout.box())


def draw_status(layout):
    current = version_text(current_version())
    if state == "AVAILABLE":
        layout.label(text=f"Joobitz {version_text(release['version'])} is available", icon="INFO")
        if is_source_copy():
            layout.label(text="This copy runs from its source folder: update it with Git")
        row = layout.row(align=True)
        row.operator(JOOBITZ_OT_install_update.bl_idname, icon="IMPORT")
        row.operator("wm.url_open", text="See What's New", icon="URL").url = release["page"]
        return
    if state == "INSTALLING":
        layout.label(text="Updating...", icon="SORTTIME")
        return
    if state == "UPDATED":
        layout.label(text=f"Updated to Joobitz {current}", icon="CHECKMARK")
        return
    if state == "CHECKING":
        layout.label(text="Checking for updates...", icon="SORTTIME")
        return
    if state == "FAILED":
        layout.label(text=message, icon="ERROR")
        layout.operator("wm.url_open", text="Open Download Page", icon="URL").url = RELEASES_PAGE
    elif state == "UP_TO_DATE":
        layout.label(text=f"Joobitz {current} is the newest version", icon="CHECKMARK")
    else:
        layout.label(text=f"You have Joobitz {current}")
    if not is_online():
        layout.label(text="Updates need Preferences > System > Allow Online Access", icon="INTERNET_OFFLINE")
    row = layout.row()
    row.enabled = is_online()
    row.operator(JOOBITZ_OT_check_updates.bl_idname, icon="FILE_REFRESH")


CLASSES = (JOOBITZ_OT_check_updates, JOOBITZ_OT_install_update)


def register():
    if not bpy.app.background:
        bpy.app.timers.register(_check_at_start, first_interval=3.0)


def unregister():
    for timer in (_check_at_start, _poll):
        if bpy.app.timers.is_registered(timer):
            bpy.app.timers.unregister(timer)
