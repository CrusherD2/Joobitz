"""Standalone NSMBU Deluxe (.Nin_NX_NVN.szs / .bfres) Model Exporter for Blender 4.2+ & 5.0+.

100% pure Python + NumPy — zero external executables required!
"""

import json
import os
from pathlib import Path
from typing import Dict, List, Optional

import bpy
import numpy as np
from bpy.props import StringProperty
from bpy_extras.io_utils import ExportHelper
from mathutils import Matrix, Vector

from .nsmbu import NsmbuPackage, SkeletonFixOptions, fix_model_skeleton
from .nsmbu.bfres import (
    BfresFile,
    Bone,
    LodMesh,
    Material,
    Model,
    Shape,
    Skeleton,
    VertexAttribute,
    VertexBuffer,
    default_attrib_fmt,
)
from .nsmbu.bntx import BntxFile, BntxTexture
from .nsmbu.skeleton_fix import compute_world_mats, recompute_inverse_bind


def zup_to_yup_vec(v: Vector):
    return [float(v.x), float(v.z), float(-v.y)]


ZUP_TO_YUP_MAT = Matrix((
    (1.0, 0.0, 0.0, 0.0),
    (0.0, 0.0, 1.0, 0.0),
    (0.0, -1.0, 0.0, 0.0),
    (0.0, 0.0, 0.0, 1.0),
))


def find_target_armature(context):
    obj = context.active_object
    if obj:
        if obj.type == "ARMATURE":
            return obj
        if obj.parent and obj.parent.type == "ARMATURE":
            return obj.parent
        for mod in obj.modifiers:
            if mod.type == "ARMATURE" and mod.object:
                return mod.object
    for o in context.selected_objects:
        if o.type == "ARMATURE":
            return o
    for o in context.scene.objects:
        if o.type == "ARMATURE":
            return o
    return None


def find_armature_meshes(context, arm_obj):
    meshes = []
    for o in context.scene.objects:
        if o.type != "MESH" or o.hide_viewport:
            continue
        is_bound = o.parent == arm_obj or any(
            m.type == "ARMATURE" and m.object == arm_obj for m in o.modifiers
        )
        if is_bound:
            meshes.append(o)
    return meshes


def run_export_doctor(context):
    issues = []
    arm = find_target_armature(context)
    if not arm:
        issues.append(("ERROR", "No Armature found in scene."))
        return issues

    meshes = find_armature_meshes(context, arm)
    if not meshes:
        issues.append(("ERROR", f"Armature '{arm.name}' has no bound visible mesh children."))

    if any(abs(s - 1.0) > 1e-3 for s in arm.scale):
        issues.append(("WARNING", f"Armature '{arm.name}' has unapplied scale — will be baked automatically."))

    for m in meshes:
        if len(m.data.uv_layers) == 0:
            issues.append(("WARNING", f"Mesh '{m.name}' has no UVMap — textures will sample (0,0)."))
        if len(m.data.materials) == 0:
            issues.append(("WARNING", f"Mesh '{m.name}' has no material — will inherit template's first material."))
        over4 = sum(1 for v in m.data.vertices if len(v.groups) > 4)
        if over4 > 0:
            issues.append(("INFO", f"Mesh '{m.name}' has {over4} vertices with >4 weights — top 4 weights will be normalized."))

    if not context.scene.joobitz.template_szs:
        issues.append(("WARNING", "No Template .szs set — export will create a standalone BFRES without Wii_UBER.bfsha."))

    if not issues:
        issues.append(("OK", f"Ready! Armature '{arm.name}' with {len(arm.data.bones)} bones and {len(meshes)} mesh(es)."))
    return issues


def _pack_blender_image_to_bntx(bl_img: bpy.types.Image, tex_name: str, packed_textures: Dict[str, BntxTexture]) -> None:
    if tex_name in packed_textures:
        return
    w, h = int(bl_img.size[0]), int(bl_img.size[1])
    if w <= 0 or h <= 0:
        return
    try:
        px = np.empty(w * h * 4, dtype=np.float32)
        bl_img.pixels.foreach_get(px)
        rgba = np.clip(np.round(px.reshape(h, w, 4)[::-1, :, :] * 255.0), 0, 255).astype(np.uint8)
        packed_textures[tex_name] = BntxTexture.from_rgba8(tex_name, rgba, bc3=True)
    except Exception:
        pass


def _serialize_material(
    mat: bpy.types.Material,
    template_mats: List[Material],
    packed_textures: Dict[str, BntxTexture],
    pack_textures: bool,
) -> Material:
    if mat.joobitz_mat.raw_material_json:
        try:
            d = json.loads(mat.joobitz_mat.raw_material_json)
        except Exception:
            d = {}
    else:
        d = {}

    if not d and template_mats:
        base_m = next((tm for tm in template_mats if tm.name == mat.name), template_mats[0])
        d = base_m.to_dict()

    d["name"] = mat.name
    d.setdefault("visible", True)
    d.setdefault("texture_refs", [])
    d.setdefault("samplers", [])
    d.setdefault("params", [])
    d.setdefault("render_infos", [])
    d.setdefault("user_data", [])

    albedo_img = None
    if mat.use_nodes and mat.node_tree:
        for node in mat.node_tree.nodes:
            if node.type == "TEX_IMAGE" and node.image:
                albedo_img = node.image
                break

    if albedo_img is not None:
        tex_name = Path(albedo_img.name).stem
        if not d["texture_refs"]:
            d["texture_refs"] = [tex_name]
        else:
            d["texture_refs"][0] = tex_name
        if not d["samplers"]:
            d["samplers"] = [{
                "name": "_a0",
                "wrap_u": "Repeat",
                "wrap_v": "Repeat",
                "wrap_w": "Repeat",
                "filter_linear": True,
                "mip_linear": True,
                "lod_bias": 0.0,
                "min_lod": 0.0,
                "max_lod": 13.0,
                "max_anisotropy": 1,
            }]
        if pack_textures:
            _pack_blender_image_to_bntx(albedo_img, tex_name, packed_textures)

    rm = mat.joobitz_mat.render_mode
    alpha_ref = float(mat.joobitz_mat.alpha_test_ref)

    def _set_ri(name, val_dict):
        for ri in d["render_infos"]:
            if ri["name"] == name:
                ri["value"] = val_dict
                return
        d["render_infos"].append({"name": name, "value": val_dict})

    _set_ri("gsys_render_state_mode", {"String": [rm]})
    if rm == "mask":
        _set_ri("gsys_alpha_test_enable", {"String": ["true"]})
        _set_ri("gsys_alpha_test_func", {"String": ["gequal"]})
        _set_ri("gsys_alpha_test_value", {"Float": [alpha_ref]})
    else:
        _set_ri("gsys_alpha_test_enable", {"String": ["false"]})

    if mat.joobitz_mat.shader_model or d.get("shader_assign"):
        sa = d.get("shader_assign") or {
            "archive": "Wii_UBER",
            "model": mat.joobitz_mat.shader_model,
            "options": [],
            "samplers": [["_a0", "_a0"]],
            "attributes": [["_p0", "_p0"], ["_n0", "_n0"], ["_u0", "_u0"]],
        }
        if mat.joobitz_mat.shader_model:
            sa["model"] = mat.joobitz_mat.shader_model
        opts = dict(sa.get("options", []))
        if rm == "mask":
            opts["gsys_renderstate"] = "1"
            opts["gsys_alpha_test_enable"] = "1"
        elif rm == "translucent":
            opts["gsys_renderstate"] = "2"
            opts["gsys_alpha_test_enable"] = "0"
        else:
            opts["gsys_renderstate"] = "0"
            opts["gsys_alpha_test_enable"] = "0"
        sa["options"] = [[k, v] for k, v in opts.items()]
        d["shader_assign"] = sa

    return Material.from_dict(d)


def export_nsmbu_model(context, filepath: str) -> str:
    arm = find_target_armature(context)
    if not arm:
        raise RuntimeError("No Armature found to export.")
    meshes = find_armature_meshes(context, arm)
    if not meshes:
        raise RuntimeError(f"Armature '{arm.name}' has no bound visible meshes.")

    settings = context.scene.joobitz
    depsgraph = context.evaluated_depsgraph_get()

    # Load template .szs if available (preserves Wii_UBER.bfsha, other models, BNTX textures, FMAA anims!)
    tpl_pkg: Optional[NsmbuPackage] = None
    tpl_model: Optional[Model] = None
    if settings.template_szs:
        tp = bpy.path.abspath(settings.template_szs)
        if os.path.isfile(tp):
            tpl_pkg = NsmbuPackage.open_file(tp)
            tpl_model = next((m for m in tpl_pkg.bfres.models if m.name == arm.name), tpl_pkg.bfres.models[0] if tpl_pkg.bfres.models else None)

    # 1. Build Skeleton in Y-up NSMBU DX space
    # BL_ bones are Blender-only helpers, such as the IK controls
    bones_list = [b for b in arm.data.bones if not b.name.startswith("BL_")]
    bone_name_to_idx = {b.name: i for i, b in enumerate(bones_list)}
    arm_world = arm.matrix_world
    bone_world_yup = {}
    for b in bones_list:
        bone_world_yup[b.name] = ZUP_TO_YUP_MAT @ (arm_world @ b.matrix_local)

    bf_bones: List[Bone] = []
    for i, b in enumerate(bones_list):
        w = bone_world_yup[b.name]
        if b.parent and b.parent.name in bone_name_to_idx:
            local = bone_world_yup[b.parent.name].inverted_safe() @ w
            p_idx = bone_name_to_idx[b.parent.name]
        else:
            local = w
            p_idx = None
        t = local.to_translation()
        r = local.to_euler("XYZ")
        s = local.to_scale()
        bf_bones.append(
            Bone(
                name=b.name,
                parent=p_idx,
                translation=[float(t.x), float(t.y), float(t.z)],
                rotation=("Euler", [float(r.x), float(r.y), float(r.z)]),
                scale=[float(s.x), float(s.y), float(s.z)],
                visible=True,
                smooth_matrix_index=i,
                rigid_matrix_index=-1,
            )
        )

    skeleton = Skeleton(
        bones=bf_bones,
        smooth_bones=list(range(len(bf_bones))),
        rigid_bones=[],
        flags=tpl_model.skeleton.flags if tpl_model else 0x1200,
    )
    recompute_inverse_bind(skeleton)
    rest_world_np = compute_world_mats(skeleton.bones)

    # 2. Extract Meshes & Materials (with exact split normals / Mark Sharp!)
    mat_list: List[Material] = []
    mat_name_to_idx: Dict[str, int] = {}
    packed_textures: Dict[str, BntxTexture] = {}
    vbs: List[VertexBuffer] = []
    shapes: List[Shape] = []
    tpl_mats = tpl_model.materials if tpl_model else []

    for mesh_obj in meshes:
        disabled_mods = []
        for m in mesh_obj.modifiers:
            if m.type == "ARMATURE" and m.show_viewport:
                m.show_viewport = False
                disabled_mods.append(m)
        try:
            depsgraph.update()
            eval_obj = mesh_obj.evaluated_get(depsgraph)
            me = eval_obj.to_mesh()
            me.calc_loop_triangles()

            world_m = eval_obj.matrix_world
            normal_m = world_m.to_3x3().inverted_safe().transposed()
            uv_layers = list(me.uv_layers)
            col_attr = me.color_attributes.active_color if len(me.color_attributes) > 0 else None

            vg_to_bone = {vg.index: bone_name_to_idx[vg.name] for vg in mesh_obj.vertex_groups if vg.name in bone_name_to_idx}

            tris_by_mat: Dict[int, list] = {}
            for tri in me.loop_triangles:
                tris_by_mat.setdefault(tri.material_index, []).append(tri)

            for slot_idx, tris in tris_by_mat.items():
                bl_mat = me.materials[slot_idx] if slot_idx < len(me.materials) else None
                if bl_mat is not None:
                    if bl_mat.name not in mat_name_to_idx:
                        mat_name_to_idx[bl_mat.name] = len(mat_list)
                        mat_list.append(_serialize_material(bl_mat, tpl_mats, packed_textures, settings.pack_textures))
                    mat_index = mat_name_to_idx[bl_mat.name]
                else:
                    if not mat_list and tpl_mats:
                        mat_list.append(Material.from_dict(tpl_mats[0].to_dict()))
                    mat_index = 0

                vert_map = {}
                positions, normals, colors_l = [], [], []
                uvs_l = [[] for _ in uv_layers]
                b_idxs, b_wgts, indices = [], [], []
                max_inf = 0

                for tri in tris:
                    for loop_idx in tri.loops:
                        loop = me.loops[loop_idx]
                        vi = loop.vertex_index
                        v = me.vertices[vi]
                        n_world = (normal_m @ loop.normal).normalized()
                        uv_key = tuple(
                            (round(uvl.data[loop_idx].uv[0], 5), round(1.0 - uvl.data[loop_idx].uv[1], 5))
                            for uvl in uv_layers
                        )
                        n_key = (round(n_world.x, 4), round(n_world.y, 4), round(n_world.z, 4))
                        key = (vi, n_key, uv_key)
                        out_vi = vert_map.get(key)
                        if out_vi is None:
                            out_vi = len(positions)
                            vert_map[key] = out_vi
                            p_w = world_m @ v.co
                            positions.append(zup_to_yup_vec(p_w))
                            normals.append(zup_to_yup_vec(n_world))
                            for ui, uvl in enumerate(uv_layers):
                                u, tv = uvl.data[loop_idx].uv
                                uvs_l[ui].append([float(u), float(1.0 - tv)])
                            if col_attr is not None:
                                c = col_attr.data[loop_idx].color if col_attr.domain == "CORNER" else col_attr.data[vi].color
                                colors_l.append([float(c[0]), float(c[1]), float(c[2]), float(c[3])])

                            infs = sorted(
                                [(vg_to_bone[g.group], float(g.weight)) for g in v.groups if g.weight > 1e-5 and g.group in vg_to_bone],
                                key=lambda x: x[1],
                                reverse=True,
                            )[:4]
                            max_inf = max(max_inf, len(infs))
                            wsum = sum(w for _, w in infs)
                            bi4, bw4 = [0, 0, 0, 0], [0.0, 0.0, 0.0, 0.0]
                            if wsum > 1e-6:
                                for k, (bi, bw) in enumerate(infs):
                                    bi4[k] = bi
                                    bw4[k] = bw / wsum
                            else:
                                bw4[0] = 1.0
                            b_idxs.append(bi4)
                            b_wgts.append(bw4)
                        indices.append(out_vi)

                req_sc = int(mesh_obj.joobitz_mesh.skin_count)
                sc = max(0, min(4, max_inf if req_sc < 0 else req_sc))
                vc = len(positions)
                pos_arr = np.ones((vc, 4), dtype=np.float32)
                pos_arr[:, :3] = np.array(positions, dtype=np.float32)
                nrm_arr = np.zeros((vc, 4), dtype=np.float32)
                nrm_arr[:, :3] = np.array(normals, dtype=np.float32)

                # For skin_count == 0, convert model-space -> bone 0 local space
                if sc == 0 and rest_world_np:
                    inv0 = np.linalg.inv(rest_world_np[0])
                    pos_arr[:, :3] = (pos_arr[:, :3] @ inv0[:3, :3].T + inv0[:3, 3]).astype(np.float32)
                    nrm_arr[:, :3] = (nrm_arr[:, :3] @ inv0[:3, :3].T).astype(np.float32)

                attrs = [
                    VertexAttribute("_p0", default_attrib_fmt("_p0", sc), pos_arr),
                    VertexAttribute("_n0", default_attrib_fmt("_n0", sc), nrm_arr),
                ]
                if uvs_l:
                    for ui, u_data in enumerate(uvs_l):
                        ua = np.zeros((vc, 4), dtype=np.float32)
                        ua[:, :2] = np.array(u_data, dtype=np.float32)
                        attrs.append(VertexAttribute(f"_u{ui}", default_attrib_fmt(f"_u{ui}", sc), ua))
                else:
                    attrs.append(VertexAttribute("_u0", default_attrib_fmt("_u0", sc), np.zeros((vc, 4), dtype=np.float32)))

                if colors_l:
                    attrs.append(VertexAttribute("_c0", default_attrib_fmt("_c0", sc), np.array(colors_l, dtype=np.float32)))
                else:
                    attrs.append(VertexAttribute("_c0", default_attrib_fmt("_c0", sc), np.ones((vc, 4), dtype=np.float32)))

                used_bones: List[int] = []
                if sc > 0:
                    ia = np.array(b_idxs, dtype=np.float32)
                    wa = np.array(b_wgts, dtype=np.float32)
                    if sc < 4:
                        wa[:, sc:] = 0.0
                        ws = wa.sum(axis=1, keepdims=True)
                        wa = np.where(ws > 1e-6, wa / np.maximum(ws, 1e-6), np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
                    attrs.append(VertexAttribute("_i0", default_attrib_fmt("_i0", sc), ia))
                    if sc > 1:
                        attrs.append(VertexAttribute("_w0", default_attrib_fmt("_w0", sc), wa))
                    used_bones = sorted(set(int(x) for row in b_idxs for x in row[:sc]))

                vb_idx = len(vbs)
                vbs.append(VertexBuffer(vertex_count=vc, skin_count=sc, attributes=attrs))
                sname = mesh_obj.name if len(tris_by_mat) == 1 else f"{mesh_obj.name}__{bl_mat.name if bl_mat else slot_idx}"
                shapes.append(
                    Shape(
                        name=sname,
                        material_index=min(mat_index, max(0, len(mat_list) - 1)),
                        bone_index=0,
                        vertex_buffer_index=vb_idx,
                        skin_count=sc,
                        skin_bone_indices=used_bones,
                        lods=[LodMesh(indices=np.array(indices, dtype=np.uint32), primitive=3)],
                    )
                )

            eval_obj.to_mesh_clear()
        finally:
            for m in disabled_mods:
                m.show_viewport = True

    if not mat_list:
        mat_list.append(Material(name="mat_default"))

    new_model = Model(name=arm.name, skeleton=skeleton, vertex_buffers=vbs, shapes=shapes, materials=mat_list)

    # 3. Optional Automatic Skeleton Axis Alignment (replaces fix_skeleton.py!)
    if settings.align_skeleton:
        ref_skel = None
        if settings.ref_skeleton_szs:
            rp = bpy.path.abspath(settings.ref_skeleton_szs)
            if os.path.isfile(rp):
                rpkg = NsmbuPackage.open_file(rp)
                if rpkg.bfres.models:
                    ref_skel = rpkg.bfres.models[0].skeleton
        if ref_skel is None and tpl_model is not None:
            ref_skel = tpl_model.skeleton
        if ref_skel is not None:
            fix_model_skeleton(
                new_model,
                ref_skel,
                SkeletonFixOptions(
                    straighten_legs=settings.straighten_legs,
                    pelvis_height=settings.pelvis_height if settings.use_pelvis_height else None,
                    lift_y=settings.lift_y,
                    gimbal_nudge_deg=settings.gimbal_nudge,
                ),
            )

    # 4. Merge into template package (or create fresh BFRES) and save directly!
    if tpl_pkg is not None:
        out_pkg = tpl_pkg
        replaced = False
        for idx, m in enumerate(out_pkg.bfres.models):
            if m.name == new_model.name:
                out_pkg.bfres.models[idx] = new_model
                replaced = True
                break
        if not replaced:
            if out_pkg.bfres.models:
                out_pkg.bfres.models[0] = new_model
            else:
                out_pkg.bfres.models.append(new_model)
    else:
        out_pkg = NsmbuPackage(BfresFile(name=Path(filepath).stem, models=[new_model]))

    if packed_textures:
        if out_pkg.bfres.bntx is None:
            out_pkg.bfres.bntx = BntxFile(name="textures")
        for btex in packed_textures.values():
            out_pkg.bfres.bntx.set_texture(btex)

    out_pkg.save_file(filepath)
    settings.last_exported_path = filepath
    return f"Exported {new_model.name} ({len(shapes)} shape(s), {len(mat_list)} material(s)) -> {filepath}"


class JOOBITZ_OT_save_model_in_place(bpy.types.Operator):
    bl_idname = "joobitz.save_model_in_place"
    bl_label = "Replace Model in .szs (Save)"
    bl_description = "Replace the matching model inside the current Model .szs archive and save"
    bl_options = {"REGISTER"}

    def execute(self, context):
        tp = bpy.path.abspath(context.scene.joobitz.template_szs)
        if not tp or not os.path.isfile(tp):
            self.report({"ERROR"}, "No Model .szs set. Use 'Export As New .szs...' or open a Model .szs first.")
            return {"CANCELLED"}
        try:
            msg = export_nsmbu_model(context, tp)
            self.report({"INFO"}, msg)
            return {"FINISHED"}
        except Exception as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}


class JOOBITZ_OT_export_model(bpy.types.Operator, ExportHelper):
    bl_idname = "joobitz.export_model"
    bl_label = "Export NSMBU DX Model (.szs / .bfres)"
    bl_options = {"REGISTER"}

    filename_ext = ".szs"
    filter_glob: StringProperty(default="*.szs;*.bfres", options={"HIDDEN"})

    def execute(self, context):
        try:
            msg = export_nsmbu_model(context, self.filepath)
            self.report({"INFO"}, msg)
            return {"FINISHED"}
        except Exception as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}


def menu_func_export(self, context):
    self.layout.operator(JOOBITZ_OT_export_model.bl_idname, text="NSMBU Deluxe Model (.szs / .bfres)")


CLASSES = (JOOBITZ_OT_save_model_in_place, JOOBITZ_OT_export_model)
