"""IK for the legs and arms of NSMBU Deluxe characters.

Built like the IK rig of Smash Ultimate Blender DX: the animation keeps its own keys on the
game's bones, and the controls, solver and output live on extra bones beside them. Every limb of
this game is two bones and an end (leg_l1 > leg_l2 > ankle_l1, arm_l1 > arm_l2 > wrist_l1), so
one solver pair per limb is enough.

    BL_IK_leg_l       control: where the foot is and how it is turned
    BL_Pole_leg_l     control: where the knee points
    BL_Solve_leg_l1   hidden: straight from hip to knee, solved by Blender's IK
    BL_Out_leg_l1     hidden: the solved pose in the game bone's own axes, which copies it

Names start with BL_ so that nothing here is saved into models or animations.
"""

import math
import re
from contextlib import contextmanager

import bpy
from bpy.props import BoolProperty, EnumProperty, IntProperty
from mathutils import Matrix, Vector

from . import bridge
from .export_model import find_target_armature

PREFIX = "BL_"
CONTROL, POLE, SOLVE, OUT = "BL_IK_", "BL_Pole_", "BL_Solve_", "BL_Out_"
OUTPUT = "Joobitz IK"
MIX = "IK"
CONTROLS_GROUP, HIDDEN_GROUP = "IK Controls", "IK Hidden"
LINEAR = 1
# Below this bend, as a part of the limb's length, a limb counts as straight
STRAIGHT = 0.01
# From BENT on, the animation alone decides where a knee points. Below it the usual side weighs in,
# up to SLIGHT, where it decides alone: a leg that is almost straight can lean backward a hair, and
# taking that as its side would snap the knee backward as soon as the foot is moved
SLIGHT, BENT = 0.02, 0.04
# How much the solver bends a straight limb, so that it folds the right way when it is moved
NUDGE = 0.001

WHICH = [
    ("BOTH", "Legs + Arms", "Both legs and both arms"),
    ("LEGS", "Legs", "Only the legs"),
    ("ARMS", "Arms", "Only the arms"),
]


class Limb:
    def __init__(self, key, bones):
        self.key = key  # leg_l
        self.bones = bones  # leg_l1, leg_l2, ankle_l1
        self.kind = "LEGS" if key.startswith("leg") else "ARMS"
        self.control = CONTROL + key
        self.pole = POLE + key
        self.solve = [SOLVE + n for n in bones[:2]]
        self.out = [OUT + n for n in bones]
        self.label = {"l": "Left ", "r": "Right "}[key[4]] + ("Leg" if self.kind == "LEGS" else "Arm")

    def helpers(self):
        return [self.control, self.pole, *self.solve, *self.out]


def limbs(arm, which="BOTH"):
    """The limbs of this skeleton that IK can move."""
    found = []
    bones = arm.data.bones
    for b in bones:
        m = re.fullmatch(r"(leg|arm)_([lr])1", b.name)
        if not m:
            continue
        part, side = m.groups()
        limb = Limb(f"{part}_{side}", [b.name, f"{part}_{side}2", f"{'ankle' if part == 'leg' else 'wrist'}_{side}1"])
        chain = [bones.get(n) for n in limb.bones]
        if None in chain or chain[1].parent != chain[0] or chain[2].parent != chain[1]:
            continue
        if which in (limb.kind, "BOTH") and all(_length(a, b) > 1e-5 for a, b in zip(chain, chain[1:])):
            found.append(limb)
    return found


def rigged(arm, which="BOTH"):
    """The limbs that have IK now."""
    return [l for l in limbs(arm, which) if all(n in arm.data.bones for n in l.helpers())]


def _length(bone, child):
    return (child.head_local - bone.head_local).length


def _forward(arm, limb):
    """Where knees (forward) and elbows (backward) point on the rest pose of this skeleton."""
    bones = arm.data.bones
    part, side = limb.key.split("_")
    other = bones.get(f"{part}_{'r' if side == 'l' else 'l'}1")
    own = bones[limb.bones[0]].head_local
    left = (own - other.head_local) if other else Vector((1.0, 0.0, 0.0))
    if side == "r":
        left = -left
    ankles = [bones[n].head_local for n in ("ankle_l1", "ankle_r1") if n in bones]
    arms = [bones[n].head_local for n in ("arm_l1", "arm_r1") if n in bones]
    up = Vector((0.0, 0.0, 1.0))
    if ankles and arms:
        up = sum(arms, Vector()) / len(arms) - sum(ankles, Vector()) / len(ankles)
    forward = left.cross(up)
    if forward.length < 1e-8:
        forward = Vector((0.0, -1.0, 0.0))
    forward.normalize()
    return forward if limb.kind == "LEGS" else -forward


def _bend(root, joint, tip):
    """How far, and in which direction, the joint stands off the line from root to tip."""
    axis = tip - root
    if axis.length < 1e-8:
        return Vector(), Vector()
    axis.normalize()
    offset = joint - root
    return offset - axis * offset.dot(axis), axis


def _across(direction, axis):
    side = direction - axis * direction.dot(axis)
    return side.normalized() if side.length > 1e-6 else axis.orthogonal().normalized()


def _side(offset, usual, reach):
    """Which way the joint of a limb points."""
    weight = min(max((offset.length / reach - SLIGHT) / (BENT - SLIGHT), 0.0), 1.0)
    if weight == 0.0:
        return usual
    if weight == 1.0:
        return offset.normalized()
    return usual.slerp(offset.normalized(), weight, usual).normalized()


def _joint(root, tip, lengths, side):
    """Where the joint of a two-bone limb is, and the point beside it on the line from root to tip."""
    axis = tip - root
    a, b = lengths
    reach = min(max(axis.length, abs(a - b), 1e-6), a + b)
    along = (a * a - b * b + reach * reach) / (2.0 * reach)
    foot = root + axis.normalized() * along
    return foot + side * max(math.sqrt(max(a * a - along * along, 0.0)), (a + b) * NUDGE), foot


# ---- Building the rig ----


@contextmanager
def _mode(context, arm, mode):
    """Puts `arm` in `mode`, then goes back to the object and mode the user was in."""
    layer = context.view_layer
    before, before_mode = layer.objects.active, context.mode
    if before and before.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    if arm.name not in layer.objects or not arm.visible_get():
        raise RuntimeError(f"Show '{arm.name}' in the viewport first.")
    layer.objects.active = arm
    bpy.ops.object.mode_set(mode=mode)
    try:
        yield
    finally:
        if arm.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        layer.objects.active = before
        if before_mode == "POSE" and before and before.type == "ARMATURE":
            bpy.ops.object.mode_set(mode="POSE")


def _widget(name, points, edges):
    obj = bpy.data.objects.get(name)
    if obj is None:
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(points, edges, [])
        obj = bpy.data.objects.new(name, mesh)
    return obj


def _box():
    corners = [(x * 0.45, y, z * 0.3) for x in (-1, 1) for y in (-0.25, 1.0) for z in (-1, 1)]
    edges = [(a, b) for a in range(8) for b in range(a + 1, 8) if bin(a ^ b).count("1") == 1]
    return _widget("BL_IK_Box", corners, edges)


def _ball():
    points, edges, n = [], [], 16
    for ring in range(3):
        start = len(points)
        for i in range(n):
            c, s = math.cos(math.tau * i / n) * 0.5, math.sin(math.tau * i / n) * 0.5
            points.append([(c, s, 0.0), (c, 0.0, s), (0.0, c, s)][ring])
            edges.append((start + i, start + (i + 1) % n))
    return _widget("BL_IK_Ball", points, edges)


def add_rig(context, arm, which="BOTH"):
    """Builds the bones and constraints of every limb that has no IK yet."""
    if arm.library or arm.data.library:
        raise RuntimeError("This rig is linked from another file. Make it local first.")
    new = [l for l in limbs(arm, which) if l.key not in {r.key for r in rigged(arm)}]
    if not new:
        return []
    remove_rig(context, arm, new)  # Leftovers of a rig someone took apart by hand
    forward = {l.key: _forward(arm, l) for l in new}
    with _mode(context, arm, "EDIT"):
        bones = arm.data.edit_bones
        for limb in new:
            a, b, c = (bones[n] for n in limb.bones)
            root, joint, tip = a.head.copy(), b.head.copy(), c.head.copy()
            size = (joint - root).length + (tip - joint).length
            offset, axis = _bend(root, joint, tip)
            side = offset.normalized() if offset.length > size * STRAIGHT else _across(forward[limb.key], axis)

            def add(name, head, tail, parent):
                bone = bones.new(name)
                bone.head, bone.tail, bone.parent = head, tail, parent
                bone.use_deform = False
                return bone

            control = add(limb.control, tip, tip + c.vector.normalized() * size * 0.35, None)
            control.roll = c.roll
            pole = joint + side * size
            add(limb.pole, pole, pole + side * size * 0.15, None)

            first = add(limb.solve[0], root, joint, a.parent)
            second = add(limb.solve[1], joint, tip, first)
            second.use_connect = True
            for bone in (first, second):
                # Its X axis points at the pole, so the pole angle is always zero
                x = side - bone.vector.normalized() * side.dot(bone.vector.normalized())
                bone.align_roll(x.cross(bone.vector))
                bone.inherit_scale = "NONE"
            for name, source, parent in zip(limb.out, (a, b, c), (first, second, control)):
                out = add(name, source.head, source.tail, parent)
                out.roll = source.roll
                out.inherit_scale = "FULL" if source is c else "NONE"
    for name, visible in ((CONTROLS_GROUP, True), (HIDDEN_GROUP, False)):
        group = arm.data.collections.get(name) or arm.data.collections.new(name)
        group.is_visible = visible
    for limb in new:
        _wire(arm, limb)
    context.view_layer.update()
    return new


def _wire(arm, limb):
    pose = arm.pose.bones
    shown, hidden = arm.data.collections[CONTROLS_GROUP], arm.data.collections[HIDDEN_GROUP]
    for name in limb.helpers():
        bone = arm.data.bones[name]
        for group in list(bone.collections):
            group.unassign(bone)
        (shown if name in (limb.control, limb.pole) else hidden).assign(bone)
        pose[name].rotation_mode = "QUATERNION"

    control, pole = pose[limb.control], pose[limb.pole]
    colour = "THEME03" if limb.key[4] == "l" else "THEME01"
    for bone, shape in ((control, _box()), (pole, _ball())):
        bone.custom_shape = shape
        bone.color.palette = colour
        bone.bone.color.palette = colour
        bone.bone.show_wire = True
    pole.lock_rotation = pole.lock_scale = (True, True, True)
    pole.lock_rotation_w = True

    control[MIX] = 1.0
    control.id_properties_ui(MIX).update(
        min=0.0, max=1.0, soft_min=0.0, soft_max=1.0, default=1.0,
        description="1 follows the IK controls, 0 plays the animation's own keys. Can be keyframed",
    )

    ik = pose[limb.solve[1]].constraints.new("IK")
    ik.target = ik.pole_target = arm
    ik.subtarget, ik.pole_subtarget = limb.control, limb.pole
    ik.pole_angle = 0.0
    ik.chain_count = 2
    ik.use_stretch = False
    ik.iterations = 500

    # The end stays on the limb when the control is out of reach
    end = pose[limb.out[2]].constraints.new("COPY_LOCATION")
    end.target, end.subtarget, end.head_tail = arm, limb.solve[1], 1.0

    for name, out in zip(limb.bones, limb.out):
        con = pose[name].constraints.new("COPY_TRANSFORMS")
        con.name = OUTPUT
        con.target, con.subtarget = arm, out
        driver = con.driver_add("influence").driver
        driver.type = "AVERAGE"
        var = driver.variables.new()
        var.targets[0].id = arm
        var.targets[0].data_path = control.path_from_id() + f'["{MIX}"]'


def remove_rig(context, arm, which):
    """Takes IK off these limbs. The game's bones keep the keys they have."""
    names = {n for limb in which for n in limb.helpers()}
    for limb in which:
        for name in limb.bones:
            pose_bone = arm.pose.bones[name]
            con = pose_bone.constraints.get(OUTPUT)
            if con:
                con.driver_remove("influence")
                pose_bone.constraints.remove(con)
    present = [n for n in names if n in arm.data.bones]
    if present:
        with _mode(context, arm, "EDIT"):
            for name in present:
                arm.data.edit_bones.remove(arm.data.edit_bones[name])
    for act in bpy.data.actions:
        if present and _belongs(act, arm):
            _drop_curves(act, names)
    if not any(b.name.startswith((CONTROL, POLE, SOLVE, OUT)) for b in arm.data.bones):
        for name in (CONTROLS_GROUP, HIDDEN_GROUP):
            group = arm.data.collections.get(name)
            if group and not group.bones:
                arm.data.collections.remove(group)
        for name in ("BL_IK_Box", "BL_IK_Ball"):
            obj = bpy.data.objects.get(name)
            if obj and obj.users == 0:
                mesh = obj.data
                bpy.data.objects.remove(obj)
                if mesh.users == 0:
                    bpy.data.meshes.remove(mesh)


# ---- Keys ----


def _bone_of(path):
    m = re.match(r'pose\.bones\["([^"]+)"\]', path)
    return m[1] if m else ""


def _curves(action, arm=None, create=False):
    return bridge.get_action_fcurves(action, arm, create=create)


def _belongs(action, arm):
    """Whether this action was made for this rig, rather than another one with the same names."""
    animated = {_bone_of(fc.data_path) for fc in _curves(action)} - {""}
    return bool(animated) and all(n in arm.data.bones or n.startswith(PREFIX) for n in animated)


def _drop_curves(action, names):
    curves = _curves(action)
    for fc in [fc for fc in curves if _bone_of(fc.data_path) in names]:
        curves.remove(fc)


def matched(action, limb):
    """Whether this action has its own keys on the limb's controls."""
    return any(_bone_of(fc.data_path) == limb.control for fc in _curves(action))


def unmatched(arm):
    action = _action(arm)
    if not action:
        return []
    animated = {_bone_of(fc.data_path) for fc in _curves(action)}
    return [l for l in rigged(arm) if l.control not in animated and animated.intersection(l.bones)]


def _action(arm):
    return arm.animation_data.action if arm.animation_data else None


def _write(curves, bone, prop, frames, rows, interpolation=LINEAR):
    """Replaces one channel's keys; a value that never changes takes a single key."""
    path = f'pose.bones["{bone}"].{prop}'
    for i in range(len(rows[0])):
        values = [r[i] for r in rows]
        old = curves.find(path, index=i)
        if old:
            curves.remove(old)
        fc = curves.new(path, index=i)
        still = max(values) - min(values) < 1e-6
        count = 1 if still else len(frames)
        fc.keyframe_points.add(count)
        fc.keyframe_points.foreach_set("co", [v for pair in zip(frames[:count], values) for v in pair])
        fc.keyframe_points.foreach_set("interpolation", [interpolation] * count)
        fc.update()


def _store(arm, action, frames, tracks):
    """`tracks`: (bone, channel) -> one value per frame. Without an action they become the pose."""
    if action is None:
        for (bone, prop), rows in tracks.items():
            setattr(arm.pose.bones[bone], prop, rows[-1])
        return
    curves = _curves(action, arm, create=True)
    for (bone, prop), rows in tracks.items():
        _write(curves, bone, prop, frames, rows)


def _near(quaternion, rows):
    """The same turn, written so it doesn't flip sign from one key to the next."""
    if rows and quaternion.dot(rows[-1]) < 0:
        return -quaternion
    return quaternion


def _action_frames(context, action):
    if action is None:
        return [context.scene.frame_current]
    start, end = (int(round(v)) for v in action.frame_range)
    return list(range(start, max(start, end) + 1))


def _basis(pose_bone, world, parent_world):
    bone = pose_bone.bone
    if bone.parent is None:
        return bone.convert_local_to_pose(world, bone.matrix_local, invert=True)
    return bone.convert_local_to_pose(
        world, bone.matrix_local, parent_matrix=parent_world,
        parent_matrix_local=bone.parent.matrix_local, invert=True)


def _sample(context, arm, frames, names, keep_pose=False):
    """Where these bones are on each frame, as the viewport shows them."""
    scene, found = context.scene, []
    for frame in frames:
        if keep_pose:
            context.view_layer.update()
        else:
            scene.frame_set(frame)
        pose = arm.evaluated_get(context.evaluated_depsgraph_get()).pose.bones
        found.append({n: pose[n].matrix.copy() for n in names})
    return found


@contextmanager
def without_ik(arm, which):
    """Shows these limbs with the animation's own keys."""
    cons = [c for l in which for n in l.bones if (c := arm.pose.bones[n].constraints.get(OUTPUT))]
    before = [c.mute for c in cons]
    for c in cons:
        c.mute = True
    try:
        yield
    finally:
        for c, mute in zip(cons, before):
            c.mute = mute


def match(context, arm, which, keep_length=False, keep_ends=False):
    """Puts the controls where the animation has the limbs, on every frame of the active action.

    With `keep_ends`, feet and hands stay where their controls are, and only knees and elbows move.

    Returns the limbs whose joints are pulled apart by location keys, which this game never does.
    """
    if not which:
        return []
    action = _action(arm)
    still = action is None
    frames = _action_frames(context, action)
    before = context.scene.frame_current
    bones, pose = arm.data.bones, arm.pose.bones
    names = {n for l in which for n in l.bones}
    names |= {bones[l.bones[0]].parent.name for l in which if bones[l.bones[0]].parent}
    stretched = []
    try:
        with without_ik(arm, which):
            fk = _sample(context, arm, frames, names | {l.control for l in which}, still)
        tracks = {}

        def put(bone, prop, value):
            rows = tracks.setdefault((bone, prop), [])
            rows.append(_near(value, rows) if prop == "rotation_quaternion" else value)

        for limb in which:
            a, b, c = (bones[n] for n in limb.bones)
            rest = [_length(a, b), _length(b, c)]
            forward = a.matrix_local.to_3x3().inverted() @ _forward(arm, limb)
            pulled = 0.0
            for world in fk:
                m = [world[n] for n in limb.bones]
                root, joint, tip = (x.to_translation() for x in m)
                turned = m[0].to_3x3().normalized() @ forward
                lengths = [(joint - root).length, (tip - joint).length]
                above = world[a.parent.name] if a.parent else None
                # The game's own squash and stretch uses scale, so only location keys count here
                scaled = any(abs(v - 1.0) > 1e-3 for x in (*m, above or m[0]) for v in x.to_scale())
                if not scaled:
                    pulled = max(pulled, *(abs(x - y) / y for x, y in zip(lengths, rest)))
                    if keep_length:
                        lengths = rest
                        if above:
                            root = above @ (a.parent.matrix_local.inverted() @ a.head_local)
                if keep_ends:
                    tip = world[limb.control].to_translation()
                else:
                    place = _basis(pose[limb.control], m[2], None)
                    put(limb.control, "location", place.to_translation())
                    put(limb.control, "rotation_quaternion", place.to_quaternion())
                    put(limb.control, "scale", place.to_scale())
                offset, axis = _bend(m[0].to_translation(), joint, m[2].to_translation())
                reach = sum(rest)
                up = Vector((0.0, 0.0, 1.0))
                side = _side(offset, _across(turned, axis if axis.length else up), reach)
                line = tip - root
                side = _across(side, line.normalized() if line.length > 1e-8 else up)
                knee, beside = _joint(root, tip, lengths, side)
                spot = Matrix.Translation(beside + side * reach) @ bones[limb.pole].matrix_local.to_3x3().to_4x4()
                put(limb.pole, "location", _basis(pose[limb.pole], spot, None).to_translation())

                # Start the solver where it should end up, or it may settle on another solution.
                # A straight limb starts slightly bent, so that it bends the right way when moved.
                for name, start, end, length, r in zip(limb.solve, (root, knee), (knee, tip), lengths, rest):
                    y = (end - start).normalized()
                    x = _across(side, y)
                    turn = Matrix((x, y, x.cross(y))).transposed().to_quaternion()
                    placed = Matrix.LocRotScale(start, turn, Vector((max(length / r, 1e-4),) * 3))
                    basis = _basis(pose[name], placed, above)
                    put(name, "rotation_quaternion", basis.to_quaternion())
                    put(name, "scale", basis.to_scale())
                    if name == limb.solve[0]:
                        put(name, "location", basis.to_translation())
                    above = placed
            if pulled > 0.01:
                stretched.append(limb)
        _store(arm, action, frames, tracks)

        # The game bones may be turned about the limb in ways the solver isn't: keep that turn
        solved = _sample(context, arm, frames, {n for l in which for n in l.solve}, still)
        tracks = {}
        for limb in which:
            chain = [bones[n] for n in limb.bones]
            for i in range(2):
                to_child = chain[i].matrix_local.inverted() @ chain[i + 1].head_local
                for world, solver in zip(fk, solved):
                    turn = world[limb.bones[i]].to_quaternion()
                    s = solver[limb.solve[i]]
                    toward = s.to_quaternion() @ Vector((0.0, 1.0, 0.0))
                    turn = (turn @ to_child).rotation_difference(toward) @ turn
                    placed = Matrix.LocRotScale(s.to_translation(), turn, world[limb.bones[i]].to_scale())
                    basis = _basis(pose[limb.out[i]], placed, s)
                    put(limb.out[i], "rotation_quaternion", basis.to_quaternion())
                    put(limb.out[i], "scale", basis.to_scale())
        _store(arm, action, frames, tracks)
    finally:
        if still:
            context.view_layer.update()
        else:
            context.scene.frame_set(before)
    return stretched


def _rigid(arm, limb, world):
    """Where the limb's bones go when they can only turn. Hands and feet stay where they are in
    `world` as far as the limb reaches, and knees and elbows give way."""
    a, b, c = (arm.data.bones[n] for n in limb.bones)
    m = [world[n] for n in limb.bones]
    to_child = [x.matrix_local.inverted() @ y.head_local for x, y in ((a, b), (b, c))]
    root = m[0].to_translation()
    if a.parent:
        root = world[a.parent.name] @ (a.parent.matrix_local.inverted() @ a.head_local)
    joint, tip = m[1].to_translation(), m[2].to_translation()
    off = max((root - m[0].to_translation()).length, (m[0] @ to_child[0] - joint).length, (m[1] @ to_child[1] - tip).length)
    lengths = [(x.to_3x3() @ v).length for x, v in zip(m, to_child)]
    reach = sum(lengths)
    if off < reach * 1e-3:
        return m
    offset, axis = _bend(m[0].to_translation(), joint, tip)
    up = Vector((0.0, 0.0, 1.0))
    usual = m[0].to_3x3().normalized() @ (a.matrix_local.to_3x3().inverted() @ _forward(arm, limb))
    side = _side(offset, _across(usual, axis if axis.length else up), reach)
    line = tip - root
    side = _across(side, line.normalized() if line.length > 1e-8 else up)
    joint = _joint(root, tip, lengths, side)[0]
    placed, at = [], root
    for x, v, target in zip(m, to_child, (joint, tip)):
        x = x.copy()
        turn = (x.to_3x3() @ v).rotation_difference(target - at)
        x = turn.to_matrix().to_4x4() @ x
        x.translation = at
        placed.append(x)
        at = x @ v
    foot = m[2].copy()
    foot.translation = at
    return [*placed, foot]


def bake(context, arm, which):
    """Writes what the IK shows into the game's own bones, on every frame of the active action.

    Only as rotation: these bones end up without any location, and keep the scale they had. Hands
    and feet still go where they are shown, unless that is out of reach.
    """
    action = _action(arm)
    still = action is None
    frames = _action_frames(context, action)
    before = context.scene.frame_current
    names = {n for l in which for n in l.bones}
    parents = {n: arm.data.bones[n].parent for n in names}
    try:
        shown = _sample(context, arm, frames, names | {p.name for p in parents.values() if p}, still)
        tracks = {}
        for limb in which:
            for world in shown:
                world.update(zip(limb.bones, _rigid(arm, limb, world)))
            for name in limb.bones:
                bone, parent = arm.pose.bones[name], parents[name]
                mode = bone.rotation_mode
                prop = {"QUATERNION": "rotation_quaternion", "AXIS_ANGLE": "rotation_axis_angle"}.get(mode, "rotation_euler")
                turns = []
                for world in shown:
                    basis = _basis(bone, world[name], world[parent.name] if parent else None)
                    turn = basis.decompose()[1]
                    if prop == "rotation_quaternion":
                        turns.append(_near(turn, turns))
                    elif prop == "rotation_axis_angle":
                        axis, angle = turn.to_axis_angle()
                        turns.append((angle, *axis))
                    else:
                        turns.append(turn.to_euler(mode, turns[-1]) if turns else turn.to_euler(mode))
                tracks[name, prop] = turns
        _store(arm, action, frames, tracks)
        curves = _curves(action, arm)
        for name in names:
            path = f'pose.bones["{name}"].location'
            for i in range(3):
                old = curves.find(path, index=i) if curves else None
                if old:
                    curves.remove(old)
            arm.pose.bones[name].location = (0.0, 0.0, 0.0)
    finally:
        if still:
            context.view_layer.update()
        else:
            context.scene.frame_set(before)


def bake_and_remove(context, arm, which):
    """Bakes every action that uses these controls, then takes the IK off."""
    kept = _action(arm)
    actions = [a for a in bpy.data.actions if any(matched(a, l) for l in which) and _belongs(a, arm)]
    if kept is None:
        bake(context, arm, which)
    try:
        for action in actions:
            arm.animation_data.action = action
            bake(context, arm, [l for l in which if matched(action, l)])
    finally:
        if arm.animation_data:
            arm.animation_data.action = kept
    remove_rig(context, arm, which)
    return len(actions)


def hold(context, arm, controls, start, end):
    """Keeps controls exactly where they are now from `start` to `end`."""
    curves = _curves(_action(arm), arm, create=True)
    for bone in controls:
        for prop in ("location", "rotation_quaternion", "scale"):
            if prop != "location" and bone.name.startswith(POLE):
                continue
            path = bone.path_from_id(prop)
            for i, value in enumerate(getattr(bone, prop)):
                fc = curves.find(path, index=i) or curves.new(path, index=i)
                # What the curve does outside the held frames must not change
                outside = [(f, fc.evaluate(f)) for f in (start - 1, end + 1)] if len(fc.keyframe_points) > 1 else []
                for index in reversed([k for k, p in enumerate(fc.keyframe_points) if start <= p.co.x <= end]):
                    fc.keyframe_points.remove(fc.keyframe_points[index], fast=True)
                fc.update()
                for frame, v in [*outside, (start, value), (end, value)]:
                    fc.keyframe_points.insert(frame, v).interpolation = "LINEAR"
                fc.update()


@contextmanager
def shown_by(arm, action):
    """While saving `action`: limbs it has no IK keys for play their own animation instead."""
    if _action(arm) == action:
        yield
        return
    helpers = [b for b in arm.pose.bones if b.name.startswith((CONTROL, POLE, SOLVE, OUT))]
    before = [(b, b.matrix_basis.copy(), b.get(MIX)) for b in helpers]
    try:
        with without_ik(arm, [l for l in rigged(arm) if not matched(action, l)]):
            yield
    finally:
        for b, basis, mix in before:
            b.matrix_basis = basis
            if mix is not None:
                b[MIX] = mix


# ---- Buttons ----


def _finish(op, stretched, keep_length, done):
    if stretched and not keep_length:
        op.report({"WARNING"}, f"{done}. This animation stretches the {_names(stretched)} with "
                               "location keys. If that isn't wanted, match again with Keep Limb Length")
    else:
        op.report({"INFO"}, done)


def _names(which):
    return ", ".join(l.label.lower() for l in which)


class _IkOperator:
    @classmethod
    def poll(cls, context):
        return find_target_armature(context) is not None

    def execute(self, context):
        try:
            return self.run(context, find_target_armature(context))
        except RuntimeError as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}


KEEP_LENGTH = dict(
    name="Keep Limb Length",
    description="Feet and hands stay in place, but legs and arms no longer stretch to reach them. "
                "For animations retargeted from another game",
    default=False,
)


class JOOBITZ_OT_ik_add(_IkOperator, bpy.types.Operator):
    bl_idname = "joobitz.ik_add"
    bl_label = "Add IK"
    bl_description = "Add controls that move feet and hands directly. The animation stays as it is"
    bl_options = {"REGISTER", "UNDO"}

    which: EnumProperty(name="Limbs", items=WHICH, default="BOTH")
    keep_length: BoolProperty(**KEEP_LENGTH)

    def run(self, context, arm):
        if not limbs(arm):
            raise RuntimeError("This rig has no leg_l1 > leg_l2 > ankle_l1 or arm_l1 > arm_l2 > wrist_l1 bones.")
        new = add_rig(context, arm, self.which)
        if not new:
            raise RuntimeError("Those limbs already have IK.")
        stretched = match(context, arm, new, self.keep_length)
        context.view_layer.objects.active = arm
        arm.select_set(True)
        bpy.ops.object.mode_set(mode="POSE")
        _finish(self, stretched, self.keep_length, f"Added IK to {len(new)} limb(s)")
        return {"FINISHED"}


class JOOBITZ_OT_ik_match(_IkOperator, bpy.types.Operator):
    bl_idname = "joobitz.ik_match"
    bl_label = "Match IK to Animation"
    bl_description = "Move the controls to where the animation's own keys have the limbs. Replaces the controls' keys"
    bl_options = {"REGISTER", "UNDO"}

    which: EnumProperty(name="Limbs", items=WHICH, default="BOTH")
    keep_length: BoolProperty(**KEEP_LENGTH)
    keep_ends: BoolProperty(
        name="Keep Feet and Hands",
        description="Leave feet and hands where you have put them, and only place knees and elbows again",
        default=False,
        options={"SKIP_SAVE"},
    )

    @classmethod
    def description(cls, context, properties):
        if properties.keep_ends:
            return "Point knees and elbows the way the animation has them again. Feet and hands stay where you have put them"
        return cls.bl_description

    def run(self, context, arm):
        found = rigged(arm, self.which)
        if not found:
            raise RuntimeError("Those limbs have no IK.")
        _finish(self, match(context, arm, found, self.keep_length, self.keep_ends), self.keep_length, f"Matched {_names(found)}")
        return {"FINISHED"}


class JOOBITZ_OT_ik_switch(_IkOperator, bpy.types.Operator):
    bl_idname = "joobitz.ik_switch"
    bl_label = "Switch IK/FK"
    bl_description = "Choose whether the limbs follow the IK controls or the animation's own keys"
    bl_options = {"REGISTER", "UNDO"}

    use_ik: BoolProperty(options={"HIDDEN"})

    def run(self, context, arm):
        action = _action(arm)
        for limb in rigged(arm):
            control = arm.pose.bones[limb.control]
            control[MIX] = float(self.use_ik)
            path = control.path_from_id() + f'["{MIX}"]'
            # Once it is keyframed, the keys decide
            if action and _curves(action).find(path):
                arm.keyframe_insert(path)
        arm.update_tag()
        return {"FINISHED"}


class JOOBITZ_OT_ik_hold(_IkOperator, bpy.types.Operator):
    bl_idname = "joobitz.ik_hold"
    bl_label = "Hold in Place"
    bl_description = "Keep the selected IK controls exactly where they are now, so feet don't slide or shake"
    bl_options = {"REGISTER", "UNDO"}

    start: IntProperty(name="From Frame")
    end: IntProperty(name="To Frame")

    @classmethod
    def poll(cls, context):
        arm = find_target_armature(context)
        if not arm or not _action(arm):
            return False
        if not cls._selected(context):
            cls.poll_message_set("Select an IK control in Pose Mode first")
            return False
        return True

    @staticmethod
    def _selected(context):
        return [b for b in context.selected_pose_bones or [] if b.name.startswith((CONTROL, POLE))]

    def invoke(self, context, event):
        frames = _action_frames(context, _action(find_target_armature(context)))
        self.start, self.end = frames[0], frames[-1]
        return context.window_manager.invoke_props_dialog(self, confirm_text="Hold")

    def run(self, context, arm):
        if self.end < self.start:
            raise RuntimeError("'To Frame' comes before 'From Frame'.")
        controls = [b for b in self._selected(context) if b.id_data == arm]
        hold(context, arm, controls, self.start, self.end)
        context.scene.frame_set(context.scene.frame_current)
        self.report({"INFO"}, f"Held {len(controls)} control(s) from frame {self.start} to {self.end}")
        return {"FINISHED"}


class JOOBITZ_OT_ik_bake(_IkOperator, bpy.types.Operator):
    bl_idname = "joobitz.ik_bake"
    bl_label = "Bake & Remove IK"
    bl_description = ("Write what the IK shows into the animation's own keys, in every action that uses it, "
                      "and remove the controls. Legs and arms get rotation only, no location. Saving to the game doesn't need this")
    bl_options = {"REGISTER", "UNDO"}

    def run(self, context, arm):
        count = bake_and_remove(context, arm, rigged(arm))
        self.report({"INFO"}, f"Removed the IK and baked {count} action(s)")
        return {"FINISHED"}


def draw(layout, context, arm):
    box = layout.box()
    box.label(text="IK Controls", icon="CON_KINEMATIC")
    if not limbs(arm):
        box.label(text="This rig has no game legs or arms")
        return
    have = rigged(arm)
    missing = {l.kind for l in limbs(arm)} - {l.kind for l in have}
    if missing:
        row = box.row(align=True)
        for which, label, _ in WHICH:
            if which in missing or (which == "BOTH" and len(missing) == 2):
                row.operator(JOOBITZ_OT_ik_add.bl_idname, text=f"Add to {label}").which = which
    if not have:
        return
    lost = unmatched(arm)
    if lost:
        box.label(text="The controls don't follow this action yet", icon="ERROR")
    box.operator(JOOBITZ_OT_ik_match.bl_idname, icon="SNAP_ON").keep_ends = False
    box.operator(JOOBITZ_OT_ik_match.bl_idname, text="Reset Knees & Elbows", icon="LOOP_BACK").keep_ends = True
    row = box.row(align=True)
    on = [arm.pose.bones[l.control].get(MIX, 1.0) for l in have]
    row.operator(JOOBITZ_OT_ik_switch.bl_idname, text="Use IK", depress=min(on) > 0.5).use_ik = True
    row.operator(JOOBITZ_OT_ik_switch.bl_idname, text="Use FK", depress=max(on) < 0.5).use_ik = False
    grid = box.grid_flow(columns=2, row_major=True, align=True)
    for limb in have:
        grid.prop(arm.pose.bones[limb.control], f'["{MIX}"]', text=f"{limb.key[4].upper()} {limb.label.split()[1]}", slider=True)
    box.operator(JOOBITZ_OT_ik_hold.bl_idname, icon="PINNED")
    box.operator(JOOBITZ_OT_ik_bake.bl_idname, icon="RENDER_ANIMATION")


CLASSES = (
    JOOBITZ_OT_ik_add,
    JOOBITZ_OT_ik_match,
    JOOBITZ_OT_ik_switch,
    JOOBITZ_OT_ik_hold,
    JOOBITZ_OT_ik_bake,
)
