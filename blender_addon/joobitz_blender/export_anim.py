"""Standalone NSMBU Deluxe Skeletal (FSKA) & Vis Mesh (FBVS / FMAA _fvm) Animation Exporter.

100% pure Python — zero external executables required! Automatically updates exact frame_count!
"""

import os
from pathlib import Path
from typing import List, Tuple

import bpy
from bpy.props import BoolProperty, StringProperty
from bpy_extras.io_utils import ExportHelper

from .export_model import find_target_armature
from .import_model import ZUP_TO_YUP_MAT
from .nsmbu import NsmbuPackage
from .nsmbu.bfres import (
    AnimCurve,
    BfresFile,
    BoneAnim,
    BoneVisAnim,
    MaterialAnim,
    SkeletalAnim,
)


def _make_linear_curve(target_offset: int, samples: List[Tuple[float, float]]) -> AnimCurve:
    frames = [f for f, _ in samples]
    keys = []
    for i, (_, v) in enumerate(samples):
        delta = (samples[i + 1][1] - v) if i + 1 < len(samples) else 0.0
        keys.append([float(v), float(delta), 0.0, 0.0])
    return AnimCurve(
        target_offset=target_offset,
        interpolation="Linear",
        pre_wrap="Clamp",
        post_wrap="Clamp",
        start_frame=frames[0] if frames else 0.0,
        end_frame=frames[-1] if frames else 0.0,
        delta=0.0,
        frames=frames,
        keys=keys,
    )


def _sample_action_to_skeletal_anim(context, arm, action) -> SkeletalAnim:
    old_action = arm.animation_data.action if arm.animation_data else None
    old_frame = context.scene.frame_current
    if not arm.animation_data:
        arm.animation_data_create()
    arm.animation_data.action = action

    start_f = int(round(action.frame_range[0]))
    end_f = int(round(action.frame_range[1]))
    if end_f <= start_f:
        start_f = context.scene.frame_start
        end_f = context.scene.frame_end
    frame_count = max(1, end_f - start_f)

    pose_bones = [pb for pb in arm.pose.bones if not pb.name.startswith("BL_")]
    tracks = {pb.name: {"t": [], "r": [], "s": []} for pb in pose_bones}

    arm_world = arm.matrix_world
    depsgraph = context.evaluated_depsgraph_get()

    for f_idx in range(frame_count + 1):
        context.scene.frame_set(start_f + f_idx)
        depsgraph.update()
        eval_arm = arm.evaluated_get(depsgraph)

        world_yup = {}
        for pb in eval_arm.pose.bones:
            if not pb.name.startswith("BL_"):
                world_yup[pb.name] = ZUP_TO_YUP_MAT @ (arm_world @ pb.matrix)

        ff = float(f_idx)
        for pb in pose_bones:
            w = world_yup[pb.name]
            local = (world_yup[pb.parent.name].inverted_safe() @ w) if (pb.parent and pb.parent.name in world_yup) else w
            t = local.to_translation()
            r = local.to_euler("XYZ")
            s = local.to_scale()
            tracks[pb.name]["t"].append((ff, [float(t.x), float(t.y), float(t.z)]))
            tracks[pb.name]["r"].append((ff, [float(r.x), float(r.y), float(r.z)]))
            tracks[pb.name]["s"].append((ff, [float(s.x), float(s.y), float(s.z)]))

    arm.animation_data.action = old_action
    context.scene.frame_set(old_frame)

    bone_anims: List[BoneAnim] = []
    for pb in pose_bones:
        tr = tracks[pb.name]
        curves: List[AnimCurve] = []
        b_s = tr["s"][0][1]
        b_r = tr["r"][0][1] + [0.0]
        b_t = tr["t"][0][1]

        def add_if_animated(series, offsets):
            for ch, off in enumerate(offsets):
                vals = [v[ch] for _, v in series]
                if max(vals) - min(vals) > 1e-5:
                    curves.append(_make_linear_curve(off, [(f, v[ch]) for f, v in series]))

        add_if_animated(tr["s"], (0x04, 0x08, 0x0C))
        add_if_animated(tr["t"], (0x10, 0x14, 0x18))
        add_if_animated(tr["r"], (0x20, 0x24, 0x28))

        bone_anims.append(
            BoneAnim(
                name=pb.name,
                segment_scale_compensate=True,
                base_scale=b_s,
                base_rotation=b_r,
                base_translation=b_t,
                curves=curves,
            )
        )

    return SkeletalAnim(
        name=action.name,
        frame_count=frame_count,
        looping=bool(action.get("joobitz_loop", False)),
        rotation_mode="Euler",
        scale_mode="Maya",
        bones=bone_anims,
    )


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
    export_all_actions: bool = False,
    override_anim_name: str = "",
) -> int:
    arm = find_target_armature(context)
    if not arm:
        raise RuntimeError("No Armature found.")

    if export_all_actions:
        actions = [a for a in bpy.data.actions if not a.name.startswith("VIS_")]
    else:
        if not arm.animation_data or not arm.animation_data.action:
            raise RuntimeError("Armature has no active Action to export.")
        actions = [arm.animation_data.action]

    skeletal_anims = [_sample_action_to_skeletal_anim(context, arm, act) for act in actions]
    if override_anim_name and len(skeletal_anims) == 1:
        skeletal_anims[0].name = override_anim_name
    bone_vis_anims, mat_vis_anims = _collect_vis_anims(context, arm, actions)

    # Merge into existing target/template animation .szs if available
    target_tpl = bpy.path.abspath(context.scene.joobitz.target_anim_szs)
    tpl_path = target_tpl if (target_tpl and os.path.isfile(target_tpl)) else (filepath if os.path.isfile(filepath) else None)
    if tpl_path:
        pkg = NsmbuPackage.open_file(tpl_path)
    else:
        pkg = NsmbuPackage(BfresFile(name=Path(filepath).stem))

    def upsert(lst, item):
        for i, existing in enumerate(lst):
            if existing.name == item.name:
                lst[i] = item
                return
        lst.append(item)

    for a in skeletal_anims:
        upsert(pkg.bfres.skeletal_anims, a)
    for bv in bone_vis_anims:
        upsert(pkg.bfres.bone_vis_anims, bv)
    for mv in mat_vis_anims:
        upsert(pkg.bfres.material_anims, mv)

    pkg.save_file(filepath)
    context.scene.joobitz.last_exported_path = filepath
    return len(skeletal_anims)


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
            export_nsmbu_animations(context, ap, export_all_actions=False, override_anim_name=target_name)
            # Refresh list frame counts immediately!
            from . import import_anim
            import_anim.scan_anim_archive(context, ap)
            self.report({"INFO"}, f"Replaced '{target_name}' and saved -> {os.path.basename(ap)}")
            return {"FINISHED"}
        except Exception as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}


class JOOBITZ_OT_export_anim(bpy.types.Operator, ExportHelper):
    bl_idname = "joobitz.export_anim"
    bl_label = "Save Anim .szs As..."
    bl_options = {"REGISTER"}

    filename_ext = ".szs"
    filter_glob: StringProperty(default="*.szs;*.bfres", options={"HIDDEN"})
    export_all: BoolProperty(
        name="Batch Export All Actions",
        description="Export every Action in the .blend file into the target animation .szs",
        default=False,
    )

    def execute(self, context):
        try:
            cnt = export_nsmbu_animations(context, self.filepath, export_all_actions=self.export_all)
            self.report({"INFO"}, f"Saved {cnt} NSMBU DX animation(s) -> {os.path.basename(self.filepath)}")
            return {"FINISHED"}
        except Exception as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}


CLASSES = (JOOBITZ_OT_replace_selected_anim, JOOBITZ_OT_export_anim)
