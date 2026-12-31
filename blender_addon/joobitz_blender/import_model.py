"""Standalone NSMBU Deluxe (.Nin_NX_NVN.szs / .bfres) Model Browser & Selective Importer.

Pure Python + NumPy — zero external executables required!
"""

import json
import os
from typing import Dict, Iterable, Optional, Set

import bpy
import numpy as np
from bpy.props import StringProperty
from bpy_extras.io_utils import ImportHelper
from mathutils import Euler, Matrix, Vector

from .nsmbu import NsmbuPackage
from .nsmbu.bfres import triangulate_lod
from .nsmbu.skeleton_fix import compute_world_mats


def yup_to_zup_vec(v):
    return Vector((float(v[0]), float(-v[2]), float(v[1])))


YUP_TO_ZUP_MAT = Matrix((
    (1.0, 0.0, 0.0, 0.0),
    (0.0, 0.0, -1.0, 0.0),
    (0.0, 1.0, 0.0, 0.0),
    (0.0, 0.0, 0.0, 1.0),
))
ZUP_TO_YUP_MAT = YUP_TO_ZUP_MAT.inverted()


def _bone_local_mat_yup(bone) -> Matrix:
    t = Vector([float(v) for v in bone.translation])
    rx, ry, rz = bone.rotation_euler()
    r = Euler((rx, ry, rz), "XYZ").to_matrix().to_4x4()
    s = [float(v) for v in bone.scale]
    sm = Matrix.Diagonal((s[0], s[1], s[2], 1.0))
    return Matrix.Translation(t) @ r @ sm


def _paired_head_name(body_name: str) -> Optional[str]:
    if body_name.endswith("B_model"):
        return body_name[:-7] + "H_model"
    if body_name.endswith("_body"):
        return body_name[:-5] + "_head"
    if body_name.endswith("Body"):
        return body_name[:-4] + "Head"
    return None


def scan_model_archive(context, filepath: str) -> int:
    """Scans a .szs / .bfres archive and populates `scene.joobitz.model_items` without importing yet."""
    pkg = NsmbuPackage.open_file(filepath)
    settings = context.scene.joobitz
    settings.template_szs = filepath
    settings.model_items.clear()
    for m in pkg.bfres.models:
        item = settings.model_items.add()
        item.name = m.name
        item.bone_count = len(m.skeleton.bones)
        item.shape_count = len(m.shapes)
    settings.model_item_index = 0
    return len(pkg.bfres.models)


def _decode_bntx_to_blender_image(bntx_tex, cache: Dict[str, bpy.types.Image]) -> Optional[bpy.types.Image]:
    if bntx_tex.name in cache:
        return cache[bntx_tex.name]
    existing = bpy.data.images.get(bntx_tex.name)
    if existing is not None and existing.size[0] == bntx_tex.width and existing.size[1] == bntx_tex.height:
        cache[bntx_tex.name] = existing
        return existing
    try:
        rgba = bntx_tex.decode_rgba8()
        h, w, _ = rgba.shape
        flipped = np.ascontiguousarray(rgba[::-1, :, :], dtype=np.float32) * (1.0 / 255.0)
        img = bpy.data.images.new(name=bntx_tex.name, width=w, height=h, alpha=True)
        img.pixels.foreach_set(flipped.ravel())
        try:
            img.pack()
        except Exception:
            pass
        cache[bntx_tex.name] = img
        return img
    except Exception:
        return None


def _build_material(mat_obj, bntx, img_cache: Dict[str, bpy.types.Image]) -> bpy.types.Material:
    mat_dict = mat_obj.to_dict()
    mat = bpy.data.materials.new(name=mat_obj.name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out_node = nt.nodes.new("ShaderNodeOutputMaterial")
    out_node.location = (400, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (100, 0)
    nt.links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])

    mat.joobitz_mat.raw_material_json = json.dumps(mat_dict)

    sa = mat_obj.shader_assign
    if sa:
        mat.joobitz_mat.shader_model = sa.get("model", "")

    render_mode = "opaque"
    alpha_ref = 0.5
    for ri in mat_obj.render_infos:
        if ri["name"] == "gsys_render_state_mode":
            val = ri["value"].get("String", [])
            if val and val[0] in ("opaque", "mask", "translucent"):
                render_mode = val[0]
        elif ri["name"] == "gsys_alpha_test_value":
            val = ri["value"].get("Float", [])
            if val:
                alpha_ref = float(val[0])
    mat.joobitz_mat.render_mode = render_mode
    mat.joobitz_mat.alpha_test_ref = alpha_ref

    albedo_name = None
    for idx, samp in enumerate(mat_obj.samplers):
        if samp.get("name") in ("_a0", "tex_map0") and idx < len(mat_obj.texture_refs):
            albedo_name = mat_obj.texture_refs[idx]
            break
    if not albedo_name and mat_obj.texture_refs:
        albedo_name = mat_obj.texture_refs[0]

    if albedo_name and bntx is not None:
        btex = bntx.get(albedo_name)
        if btex is not None:
            img = _decode_bntx_to_blender_image(btex, img_cache)
            if img is not None:
                tex_node = nt.nodes.new("ShaderNodeTexImage")
                tex_node.location = (-280, 0)
                tex_node.image = img
                nt.links.new(tex_node.outputs["Color"], bsdf.inputs["Base Color"])
                if render_mode in ("mask", "translucent"):
                    nt.links.new(tex_node.outputs["Alpha"], bsdf.inputs["Alpha"])

    return mat


def _import_single_model(context, model, bntx, img_cache: Dict[str, bpy.types.Image], parent_col=None):
    mname = model.name
    col = parent_col
    if col is None:
        col = bpy.data.collections.new(mname)
        context.scene.collection.children.link(col)

    arm_data = bpy.data.armatures.new(f"{mname}_Armature")
    arm_obj = bpy.data.objects.new(mname, arm_data)
    col.objects.link(arm_obj)
    context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")

    bones_list = model.skeleton.bones
    world_yup = []
    for bd in bones_list:
        local = _bone_local_mat_yup(bd)
        p = bd.parent
        if p is not None and 0 <= p < len(world_yup):
            world_yup.append(world_yup[p] @ local)
        else:
            world_yup.append(local)

    edit_bones = []
    for i, bd in enumerate(bones_list):
        eb = arm_data.edit_bones.new(bd.name)
        w_zup = YUP_TO_ZUP_MAT @ world_yup[i]
        head = w_zup.to_translation()
        rot_mat = w_zup.to_3x3().normalized()
        length = 1.5
        children = [ci for ci, cb in enumerate(bones_list) if cb.parent == i]
        if children:
            child_pos = (YUP_TO_ZUP_MAT @ world_yup[children[0]]).to_translation()
            dist = (child_pos - head).length
            if dist > 0.05:
                length = dist
        eb.head = head
        eb.tail = head + rot_mat @ Vector((0.0, length, 0.0))
        eb.align_roll(rot_mat @ Vector((0.0, 0.0, 1.0)))
        edit_bones.append(eb)

    for i, bd in enumerate(bones_list):
        p = bd.parent
        if p is not None and 0 <= p < len(edit_bones):
            edit_bones[i].parent = edit_bones[p]

    bpy.ops.object.mode_set(mode="OBJECT")

    bl_mats = [_build_material(mt, bntx, img_cache) for mt in model.materials]

    rest_world_np = compute_world_mats(bones_list)
    smooth_cnt = len(model.skeleton.smooth_bones)
    pal_to_bone = list(model.skeleton.smooth_bones) + list(model.skeleton.rigid_bones)

    for shp in model.shapes:
        if shp.vertex_buffer_index >= len(model.vertex_buffers):
            continue
        vb = model.vertex_buffers[shp.vertex_buffer_index]
        vc = vb.vertex_count
        p_attr = vb.attr("_p0")
        n_attr = vb.attr("_n0")
        c_attr = vb.attr("_c0")
        i_attr = vb.attr("_i0")
        w_attr = vb.attr("_w0")

        pos_yup = p_attr.values[:, :3].copy() if p_attr is not None else np.zeros((vc, 3), dtype=np.float32)
        nrm_yup = n_attr.values[:, :3].copy() if n_attr is not None else np.tile([0.0, 1.0, 0.0], (vc, 1)).astype(np.float32)

        if shp.skin_count == 0 and shp.bone_index < len(rest_world_np):
            wm = rest_world_np[shp.bone_index]
            pos_yup = (pos_yup @ wm[:3, :3].T + wm[:3, 3]).astype(np.float32)
            nrm_yup = (nrm_yup @ wm[:3, :3].T).astype(np.float32)
        elif shp.skin_count == 1 and i_attr is not None:
            pal_idxs = np.round(i_attr.values[:, 0]).astype(np.int32)
            for unique_pal in np.unique(pal_idxs):
                if unique_pal >= smooth_cnt and 0 <= unique_pal < len(pal_to_bone):
                    bi = pal_to_bone[unique_pal]
                    if bi < len(rest_world_np):
                        mask = pal_idxs == unique_pal
                        wm = rest_world_np[bi]
                        pos_yup[mask] = (pos_yup[mask] @ wm[:3, :3].T + wm[:3, 3]).astype(np.float32)
                        nrm_yup[mask] = (nrm_yup[mask] @ wm[:3, :3].T).astype(np.float32)

        positions = [(float(p[0]), float(-p[2]), float(p[1])) for p in pos_yup]
        normals = [yup_to_zup_vec(n).normalized() for n in nrm_yup]

        idx_arr = triangulate_lod(shp.lods[0]) if shp.lods else np.empty(0, dtype=np.uint32)
        faces = [
            (int(idx_arr[k]), int(idx_arr[k + 1]), int(idx_arr[k + 2]))
            for k in range(0, len(idx_arr) - 2, 3)
            if idx_arr[k] != idx_arr[k + 1]
            and idx_arr[k + 1] != idx_arr[k + 2]
            and idx_arr[k] != idx_arr[k + 2]
        ]

        me = bpy.data.meshes.new(shp.name)
        me.from_pydata(positions, [], faces)
        me.update()

        if len(normals) == len(positions) and len(me.loops) > 0:
            loop_nrms = [normals[loop.vertex_index] for loop in me.loops]
            try:
                me.normals_split_custom_set(loop_nrms)
            except Exception:
                pass

        for uv_ch in range(4):
            u_attr = vb.attr(f"_u{uv_ch}")
            if u_attr is None:
                continue
            uv_layer = me.uv_layers.new(name=f"UVMap{uv_ch}" if uv_ch > 0 else "UVMap")
            uv_vals = u_attr.values
            for loop in me.loops:
                vi = loop.vertex_index
                uv_layer.data[loop.index].uv = (float(uv_vals[vi, 0]), float(1.0 - uv_vals[vi, 1]))

        if c_attr is not None and len(c_attr.values) == len(positions):
            col_attr = me.color_attributes.new(name="Color", type="BYTE_COLOR", domain="CORNER")
            c_vals = c_attr.values
            for loop in me.loops:
                c = c_vals[loop.vertex_index]
                col_attr.data[loop.index].color = (float(c[0]), float(c[1]), float(c[2]), float(c[3]))

        if 0 <= shp.material_index < len(bl_mats):
            me.materials.append(bl_mats[shp.material_index])

        obj = bpy.data.objects.new(shp.name, me)
        obj.joobitz_mesh.skin_count = int(shp.skin_count)
        obj.parent = arm_obj
        mod = obj.modifiers.new(name="Armature", type="ARMATURE")
        mod.object = arm_obj
        col.objects.link(obj)

        if shp.skin_count > 0 and i_attr is not None:
            vg_cache = {}
            i_vals = i_attr.values
            w_vals = w_attr.values if w_attr is not None else None
            sc_lim = min(int(shp.skin_count), 4)
            for vi in range(vc):
                for c in range(sc_lim):
                    bw = 1.0 if shp.skin_count == 1 else (float(w_vals[vi, c]) if w_vals is not None else (1.0 if c == 0 else 0.0))
                    if bw <= 1e-6:
                        continue
                    pal = int(round(float(i_vals[vi, c])))
                    bi = pal_to_bone[pal] if 0 <= pal < len(pal_to_bone) else pal
                    if 0 <= bi < len(bones_list):
                        bname = bones_list[bi].name
                        vg = vg_cache.get(bname)
                        if vg is None:
                            vg = obj.vertex_groups.new(name=bname)
                            vg_cache[bname] = vg
                        vg.add([vi], bw, "ADD")
        elif shp.skin_count == 0 and 0 <= shp.bone_index < len(bones_list):
            vg = obj.vertex_groups.new(name=bones_list[shp.bone_index].name)
            vg.add(list(range(vc)), 1.0, "REPLACE")

    return arm_obj, col


def import_nsmbu_model(
    context,
    filepath: str,
    model_names: Optional[Iterable[str]] = None,
    attach_head: bool = True,
) -> int:
    pkg = NsmbuPackage.open_file(filepath)
    scan_model_archive(context, filepath)

    wanted: Optional[Set[str]] = set(model_names) if model_names is not None else None
    img_cache: Dict[str, bpy.types.Image] = {}
    models_by_name = {m.name: m for m in pkg.bfres.models}

    primary_arm = None
    imported = 0

    for model in pkg.bfres.models:
        if wanted is not None and model.name not in wanted:
            continue
        arm_obj, col = _import_single_model(context, model, pkg.bfres.bntx, img_cache)
        if primary_arm is None:
            primary_arm = arm_obj
        imported += 1

        # If importing a single body model (*B_model) with Attach Matching Head enabled,
        # mount its paired *H_model onto the body's `face_1` bone so it follows animations!
        if attach_head and wanted is not None:
            hname = _paired_head_name(model.name)
            if hname and hname in models_by_name and hname not in wanted:
                attach_bone = next((b.name for b in model.skeleton.bones if b.name == "face_1"), None)
                if attach_bone:
                    head_arm, _ = _import_single_model(context, models_by_name[hname], pkg.bfres.bntx, img_cache, parent_col=col)
                    # Parent head armature directly to body's face_1 bone!
                    head_arm.parent = arm_obj
                    head_arm.parent_type = "BONE"
                    head_arm.parent_bone = attach_bone
                    # Bone-parenting in Blender puts child at bone TAIL and applies YUP_TO_ZUP via bl_bone;
                    # shift back to bone HEAD and undo the extra YUP_TO_ZUP on KH_model's already-Z-up geometry!
                    bl_bone = arm_obj.data.bones.get(attach_bone)
                    head_arm.matrix_parent_inverse = (
                        Matrix.Translation((0.0, -(bl_bone.length if bl_bone else 0.0), 0.0))
                        @ ZUP_TO_YUP_MAT
                    )
                    imported += 1

    # Select & activate the primary (body) armature so animation loading works immediately!
    if primary_arm is not None:
        bpy.ops.object.select_all(action="DESELECT")
        primary_arm.select_set(True)
        context.view_layer.objects.active = primary_arm

    return imported


class JOOBITZ_OT_browse_model_szs(bpy.types.Operator, ImportHelper):
    bl_idname = "joobitz.browse_model_szs"
    bl_label = "Open Model .szs"
    bl_description = "Open an NSMBU DX model .szs / .bfres and list its models to choose from"

    filename_ext = ".szs"
    filter_glob: StringProperty(default="*.szs;*.bfres", options={"HIDDEN"})

    def execute(self, context):
        try:
            cnt = scan_model_archive(context, self.filepath)
            self.report({"INFO"}, f"Found {cnt} model(s) in {os.path.basename(self.filepath)} — select one and click Import")
            return {"FINISHED"}
        except Exception as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}


class JOOBITZ_OT_import_selected_model(bpy.types.Operator):
    bl_idname = "joobitz.import_selected_model"
    bl_label = "Import Selected Model"
    bl_description = "Import only the selected model from the list into Blender"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        s = context.scene.joobitz
        if not s.template_szs or not os.path.isfile(bpy.path.abspath(s.template_szs)):
            self.report({"ERROR"}, "Open a Model .szs archive first.")
            return {"CANCELLED"}
        if not s.model_items or s.model_item_index >= len(s.model_items):
            self.report({"ERROR"}, "Select a model from the list.")
            return {"CANCELLED"}
        chosen = s.model_items[s.model_item_index].name
        try:
            cnt = import_nsmbu_model(
                context,
                bpy.path.abspath(s.template_szs),
                model_names=[chosen],
                attach_head=s.attach_head_on_import,
            )
            self.report({"INFO"}, f"Imported '{chosen}' ({cnt} model(s) total)")
            return {"FINISHED"}
        except Exception as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}


class JOOBITZ_OT_import_model(bpy.types.Operator, ImportHelper):
    bl_idname = "joobitz.import_model"
    bl_label = "Import NSMBU DX Model (.szs / .bfres)"
    bl_options = {"REGISTER", "UNDO"}

    filename_ext = ".szs"
    filter_glob: StringProperty(default="*.szs;*.bfres", options={"HIDDEN"})

    def execute(self, context):
        try:
            cnt = scan_model_archive(context, self.filepath)
            s = context.scene.joobitz
            if cnt == 1:
                import_nsmbu_model(context, self.filepath, model_names=[s.model_items[0].name], attach_head=s.attach_head_on_import)
                self.report({"INFO"}, f"Imported '{s.model_items[0].name}' from {os.path.basename(self.filepath)}")
            else:
                s.active_tab = "MODEL"
                self.report({"INFO"}, f"Loaded {cnt} models from {os.path.basename(self.filepath)} into Joobitz > Model list — pick one and click Import Selected")
            return {"FINISHED"}
        except Exception as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}


def menu_func_import(self, context):
    self.layout.operator(JOOBITZ_OT_import_model.bl_idname, text="NSMBU Deluxe Model (.szs / .bfres)")


CLASSES = (
    JOOBITZ_OT_browse_model_szs,
    JOOBITZ_OT_import_selected_model,
    JOOBITZ_OT_import_model,
)
