"""Standalone NSMBU Deluxe Skeletal (FSKA) & Vis Mesh (FBVS / FMAA _fvm) Animation Exporter.

100% pure Python — zero external executables required! Automatically updates exact frame_count!
"""

import os
from pathlib import Path
from typing import List, Optional, Tuple

import bpy
from bpy.props import BoolProperty, StringProperty
from bpy_extras.io_utils import ExportHelper

from . import bridge, ik
from .export_model import find_target_armature
from .import_model import ZUP_TO_YUP_MAT
from .nsmbu import NsmbuPackage
from .nsmbu.package import save_animations_into
from .retarget import RigMap, find_game_skeleton
from .nsmbu.bfres import (
    AnimCurve,
    BfresFile,
    BoneAnim,
    BoneVisAnim,
    MaterialAnim,
    SkeletalAnim,
)


def _make_linear_curve(target_offset: int, samples: List[Tuple[float, float]]) -> AnimCurve:
    """Straight segments, stored as cubic keys: the only float curve type the game's own files use."""
    frames = [f for f, _ in samples]
    keys = []
    for i, (_, v) in enumerate(samples):
        delta = (samples[i + 1][1] - v) if i + 1 < len(samples) else 0.0
        keys.append([float(v), float(delta), 0.0, 0.0])
    return AnimCurve(
        target_offset=target_offset,
        interpolation="Hermite",
        pre_wrap="Clamp",
        post_wrap="Clamp",
        start_frame=frames[0] if frames else 0.0,
        end_frame=frames[-1] if frames else 0.0,
        delta=0.0,
        frames=frames,
        keys=keys,
    )


def _action_range(context, action) -> Tuple[int, int]:
    start, end = (int(round(v)) for v in action.frame_range)
    if end <= start:
        start, end = context.scene.frame_start, context.scene.frame_end
    return start, max(end, start + 1)


def _sample_action_to_skeletal_anim(context, arm, action, name: str, looping: bool, game) -> Tuple[SkeletalAnim, float]:
    location = context.scene.joobitz.anim_location
    old_action = arm.animation_data.action if arm.animation_data else None
    old_frame = context.scene.frame_current
    if not arm.animation_data:
        arm.animation_data_create()
    if arm.animation_data.action != action:
        arm.animation_data.action = action

    start_f, end_f = _action_range(context, action)
    frame_count = end_f - start_f
    tracks = {}
    try:
        context.scene.frame_set(start_f)
        rig = RigMap(arm, game)
        if len(rig.shared) == 0:
            raise RuntimeError(f"No bone of '{arm.name}' exists in {game.model_name}. Pick the right 'Plays On' model.")
        for f_idx in range(frame_count + 1):
            context.scene.frame_set(start_f + f_idx)
            eval_arm = arm.evaluated_get(context.evaluated_depsgraph_get())
            to_yup = ZUP_TO_YUP_MAT @ eval_arm.matrix_world
            pose = {n: to_yup @ eval_arm.pose.bones[n].matrix for n in rig.shared}
            for n, m in rig.pose_to_game(pose).items():
                tr = tracks.setdefault(n, {"t": [], "r": [], "s": [], "prev": None})
                # Staying near the previous frame keeps in-between frames from spinning at +-180 degrees
                eul = m.to_euler("XYZ", tr["prev"]) if tr["prev"] is not None else m.to_euler("XYZ")
                tr["prev"] = eul
                ff = float(f_idx)
                tr["t"].append((ff, list(m.to_translation())))
                tr["r"].append((ff, list(eul)))
                tr["s"].append((ff, [1.0 if abs(v - 1.0) < 1e-4 else v for v in m.to_scale()]))
    finally:
        if arm.animation_data.action != old_action:
            arm.animation_data.action = old_action
        context.scene.frame_set(old_frame)

    scaled = {n for n, tr in tracks.items() if any(v != 1.0 for _, row in tr["s"] for v in row)}
    bone_anims: List[BoneAnim] = []
    for n in rig.names:
        if n not in tracks:
            continue
        tr = tracks[n]
        curves: List[AnimCurve] = []
        parent = rig.game_parent[n]
        moves = location == "ALL" or (location == "BODY" and (n == "skl_root" or not parent))
        channels = [(tr["s"], (0x04, 0x08, 0x0C)), (tr["r"], (0x20, 0x24, 0x28))]
        if moves:
            channels.append((tr["t"], (0x10, 0x14, 0x18)))
        for series, offsets in channels:
            for ch, off in enumerate(offsets):
                vals = [v[ch] for _, v in series]
                if max(vals) - min(vals) > 1e-5:
                    curves.append(_make_linear_curve(off, [(f, v[ch]) for f, v in series]))
        bone_anims.append(
            BoneAnim(
                name=n,
                # The sampled locals already include the parent's scale
                segment_scale_compensate=bool(parent) and parent not in scaled,
                base_scale=tr["s"][0][1],
                base_rotation=tr["r"][0][1] + [0.0],
                # Without one, the game keeps the bone where its skeleton has it
                base_translation=tr["t"][0][1] if moves else None,
                curves=curves,
            )
        )

    anim = SkeletalAnim(
        name=name,
        frame_count=frame_count,
        looping=looping,
        rotation_mode="Euler",
        scale_mode="Maya",
        bones=bone_anims,
    )
    return anim, rig.error


def _collect_vis_anims(context, arm, actions):
    bone_vis_anims: List[BoneVisAnim] = []
    mat_vis_anims: List[MaterialAnim] = []
    vis_props = [k for k in arm.keys() if k.startswith("joobitz_vis_")]
    mat_vis_props = [k for k in arm.keys() if k.startswith("joobitz_matvis_")]
    if not vis_props and not mat_vis_props:
        return bone_vis_anims, mat_vis_anims

    old_action = arm.animation_data.action if arm.animation_data else None
    old_frame = context.scene.frame_current

    for act in actions:
        if not arm.animation_data:
            arm.animation_data_create()
        arm.animation_data.action = act
        start_f = int(round(act.frame_range[0]))
        end_f = int(round(act.frame_range[1]))
        frame_count = max(1, end_f - start_f)

        if vis_props:
            bone_names = [k[len("joobitz_vis_"):] for k in vis_props]
            base_vals = []
            curves = []
            for idx, k in enumerate(vis_props):
                frames, keys = [], []
                prev = None
                for f_idx in range(frame_count + 1):
                    context.scene.frame_set(start_f + f_idx)
                    val = float(arm.get(k, 1)) >= 0.5
                    if f_idx == 0:
                        base_vals.append(val)
                    if prev is None or val != prev:
                        frames.append(float(f_idx))
                        keys.append([1.0 if val else 0.0, 0.0, 0.0, 0.0])
                        prev = val
                if len(frames) > 1:
                    curves.append(
                        AnimCurve(
                            target_offset=idx,
                            interpolation="StepBool",
                            start_frame=frames[0],
                            end_frame=frames[-1],
                            frames=frames,
                            keys=keys,
                        )
                    )
            if curves:
                bone_vis_anims.append(
                    BoneVisAnim(
                        name=act.name.removeprefix("VIS_"),
                        frame_count=frame_count,
                        looping=bool(act.get("joobitz_loop", False)),
                        bone_names=bone_names,
                        base_values=base_vals,
                        curves=curves,
                    )
                )

        if mat_vis_props:
            entries = []
            for k in mat_vis_props:
                mat_name = k[len("joobitz_matvis_"):]
                frames, keys = [], []
                prev = None
                base_v = True
                for f_idx in range(frame_count + 1):
                    context.scene.frame_set(start_f + f_idx)
                    val = float(arm.get(k, 1)) >= 0.5
                    if f_idx == 0:
                        base_v = val
                    if prev is None or val != prev:
                        frames.append(float(f_idx))
                        keys.append([1.0 if val else 0.0, 0.0, 0.0, 0.0])
                        prev = val
                vc = (
                    AnimCurve(
                        target_offset=0,
                        interpolation="StepBool",
                        start_frame=frames[0],
                        end_frame=frames[-1],
                        frames=frames,
                        keys=keys,
                    )
                    if len(frames) > 1
                    else None
                )
                entries.append({"material_name": mat_name, "visibility_base": base_v, "visibility_curve": vc})
            if entries:
                mat_vis_anims.append(
                    MaterialAnim(
                        name=f"{act.name}_fvm",
                        frame_count=frame_count,
                        looping=bool(act.get("joobitz_loop", False)),
                        kind="Visibility",
                        texture_names=[],
                        entries=entries,
                    )
                )

    if arm.animation_data:
        arm.animation_data.action = old_action
    context.scene.frame_set(old_frame)
    return bone_vis_anims, mat_vis_anims


def export_nsmbu_animations(
    context,
    filepath: str,
    actions: Optional[list] = None,
    override_anim_name: str = "",
) -> Tuple[int, str]:
    """Saves `actions` (by default the active one) into `filepath`. Returns (count, note for the user)."""
    arm = find_target_armature(context)
    if not arm:
        raise RuntimeError("No Armature found.")

    if actions is None:
        if not arm.animation_data or not arm.animation_data.action:
            raise RuntimeError("Armature has no active Action to export.")
        actions = [arm.animation_data.action]

    # Save into the opened animation .szs if there is one, so its other animations are kept
    target_tpl = bpy.path.abspath(context.scene.joobitz.target_anim_szs)
    tpl_path = target_tpl if (target_tpl and os.path.isfile(target_tpl)) else (filepath if os.path.isfile(filepath) else None)
    existing = {a.name: a for a in NsmbuPackage.open_file(tpl_path).bfres.skeletal_anims} if tpl_path else {}

    first_name = override_anim_name or actions[0].name
    game = find_game_skeleton(context, arm, tpl_path or filepath, first_name)

    skeletal_anims, misfit = [], 0.0
    for act in actions:
        name = override_anim_name if override_anim_name and len(actions) == 1 else act.name
        loop_mode = context.scene.joobitz.anim_loop
        if loop_mode != "KEEP":
            looping = loop_mode == "ON"
        elif name in existing:
            looping = existing[name].looping
        else:
            looping = bool(act.get("joobitz_loop", act.use_cyclic))
        with ik.shown_by(arm, act):
            anim, err = _sample_action_to_skeletal_anim(context, arm, act, name, looping, game)
        skeletal_anims.append(anim)
        misfit = max(misfit, err)
    bone_vis_anims, mat_vis_anims = _collect_vis_anims(context, arm, actions)

    if tpl_path:
        save_animations_into(tpl_path, filepath, skeletal_anims, mat_vis_anims, bone_vis_anims)
    else:
        NsmbuPackage(BfresFile(
            name=Path(filepath).name.split(".")[0],
            skeletal_anims=skeletal_anims,
            material_anims=mat_vis_anims,
            bone_vis_anims=bone_vis_anims,
        )).save_file(filepath)
    context.scene.joobitz.last_exported_path = filepath

    if game is None:
        note = "WARNING: no game model known, so the rig's own bone axes were used. Set 'Plays On' if it looks folded."
    elif misfit > 0.15:
        note = f"WARNING: this rig's rest pose differs a lot from {game.model_name}. Check the result."
    else:
        note = f"matched to {game.model_name} in {os.path.basename(game.path)}"
    return len(skeletal_anims), note


class JOOBITZ_OT_replace_selected_anim(bpy.types.Operator):
    bl_idname = "joobitz.replace_selected_anim"
    bl_label = "Replace Selected Anim (Save)"
    bl_description = "Replace the selected animation in the Anim .szs with the Armature's active Action and save"
    bl_options = {"REGISTER"}

    def execute(self, context):
        s = context.scene.joobitz
        ap = bpy.path.abspath(s.target_anim_szs)
        if not ap or not os.path.isfile(ap):
            self.report({"ERROR"}, "Open an Anim .szs archive first.")
            return {"CANCELLED"}
        if not s.anim_items or s.anim_item_index >= len(s.anim_items):
            self.report({"ERROR"}, "Select an animation in the list to replace.")
            return {"CANCELLED"}
        target_name = s.anim_items[s.anim_item_index].name
        try:
            _, note = export_nsmbu_animations(context, ap, override_anim_name=target_name)
            index = s.anim_item_index
            # Refresh list frame counts immediately!
            from . import import_anim
            import_anim.scan_anim_archive(context, ap)
            s.anim_item_index = index
            self.report({"WARNING" if note.startswith("WARNING") else "INFO"},
                        f"Replaced '{target_name}' in {os.path.basename(ap)} ({note})")
            return {"FINISHED"}
        except Exception as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}


class JOOBITZ_OT_export_anim(bpy.types.Operator, ExportHelper):
    bl_idname = "joobitz.export_anim"
    bl_label = "Save Anim Copy As..."
    bl_description = (
        "Save the Armature's active Action, under its own name, to a file you choose. "
        "The file is a copy of the opened Anim .szs, which stays untouched"
    )
    bl_options = {"REGISTER"}

    filename_ext = ".szs"
    filter_glob: StringProperty(default="*.szs;*.bfres", options={"HIDDEN"})
    only_ticked: BoolProperty(
        name="Ticked Actions",
        description="Save the actions ticked in the list instead of the active one",
        default=False,
        options={"HIDDEN", "SKIP_SAVE"},
    )

    def execute(self, context):
        try:
            actions = None
            if self.only_ticked:
                ticked = [bpy.data.actions.get(it.name) for it in context.scene.joobitz.save_items if it.use]
                actions = [a for a in ticked if a]
                if not actions:
                    raise RuntimeError("Tick at least one action to save.")
            cnt, note = export_nsmbu_animations(context, self.filepath, actions=actions)
            self.report({"WARNING" if note.startswith("WARNING") else "INFO"},
                        f"Saved {cnt} animation(s) to {os.path.basename(self.filepath)} ({note})")
            return {"FINISHED"}
        except Exception as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}


def list_actions_to_save(context) -> None:
    """Fills `save_items` with every pose Action, ticking the ones that move this rig's bones."""
    arm = find_target_armature(context)
    if not arm:
        raise RuntimeError("No Armature found.")
    s = context.scene.joobitz
    opened = bpy.path.abspath(s.target_anim_szs)
    existing = None
    if opened and os.path.isfile(opened):
        existing = {a.name for a in NsmbuPackage.open_file(opened).bfres.skeletal_anims}

    s.save_items.clear()
    s.save_item_index = 0
    for act in bpy.data.actions:
        if act.name.startswith("VIS_"):
            continue
        paths = {fc.data_path for fc in bridge.get_action_fcurves(act, None)}
        bones = {p.split('"')[1] for p in paths if p.startswith('pose.bones["')}
        if not bones and not any(p.startswith('["joobitz_') for p in paths):
            continue
        it = s.save_items.add()
        it.name = act.name
        it.use = not bones or any(b in arm.pose.bones for b in bones)
        if not it.use:
            it.status = "other rig"
        elif existing is not None:
            it.status = "replaces" if act.name in existing else "adds new"


class JOOBITZ_OT_pick_actions(bpy.types.Operator):
    bl_idname = "joobitz.pick_actions"
    bl_label = "Save All Actions to Copy..."
    bl_description = (
        "Tick which Actions to save, then choose a file. "
        "The file is a copy of the opened Anim .szs, which stays untouched"
    )

    def invoke(self, context, event):
        try:
            list_actions_to_save(context)
        except Exception as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        if not context.scene.joobitz.save_items:
            self.report({"ERROR"}, "There are no animation Actions to save.")
            return {"CANCELLED"}
        return context.window_manager.invoke_props_dialog(self, width=420, confirm_text="Choose File...")

    def draw(self, context):
        s = context.scene.joobitz
        opened = bpy.path.abspath(s.target_anim_szs)
        col = self.layout.column()
        if opened and os.path.isfile(opened):
            col.label(text=f"Saves a copy of {os.path.basename(opened)} with:")
        else:
            col.label(text="No Anim .szs is open, so these go into the file you choose:")
        col.template_list("JOOBITZ_UL_save_actions", "", s, "save_items", s, "save_item_index", rows=8)

    def execute(self, context):
        if not any(it.use for it in context.scene.joobitz.save_items):
            self.report({"ERROR"}, "Tick at least one action to save.")
            return {"CANCELLED"}
        return bpy.ops.joobitz.export_anim("INVOKE_DEFAULT", only_ticked=True)


CLASSES = (JOOBITZ_OT_replace_selected_anim, JOOBITZ_OT_export_anim, JOOBITZ_OT_pick_actions)
