"""Maps poses between a Blender rig and the skeleton the game really plays the animation on.

An FSKA stores each bone's local transform in the *game* skeleton's axes. A Blender rig that
came from a DAE/SMD, was re-rolled, or was re-aligned on export has other rest axes, so writing
Blender's own local matrices folds the character up. What both sides share is how the mesh
moves, so the motion is carried over as each bone's change from its rest pose.
"""

import itertools
import os
from typing import Dict, List, Optional, Tuple

import bpy
from mathutils import Matrix, Vector

from .import_model import ZUP_TO_YUP_MAT, _bone_local_mat_yup
from .nsmbu import NsmbuPackage


class GameSkeleton:
    def __init__(self, model, path: str = ""):
        self.model_name = model.name
        self.path = path
        self.names: List[str] = [b.name for b in model.skeleton.bones]
        self.parent: Dict[str, Optional[str]] = {}
        self.local: Dict[str, Matrix] = {}
        self.world: Dict[str, Matrix] = {}
        for b in model.skeleton.bones:
            p = b.parent
            pname = self.names[p] if p is not None and 0 <= p < len(self.names) else None
            local = _bone_local_mat_yup(b)
            self.parent[b.name] = pname
            self.local[b.name] = local
            self.world[b.name] = self.world[pname] @ local if pname in self.world else local.copy()


def sibling_model_path(anim_path: str) -> str:
    """WarioAnm.Nin_NX_NVN.szs -> WarioMdl.Nin_NX_NVN.szs in the same folder, if it is there."""
    folder, fname = os.path.split(anim_path)
    if "Anm" in fname:
        cand = os.path.join(folder, fname.replace("Anm", "Mdl", 1))
        if os.path.isfile(cand):
            return cand
    return ""


def _base_name(name: str) -> str:
    head, _, tail = name.rpartition(".")
    return head if head and tail.isdigit() else name


def find_game_skeleton(context, arm, anim_path: str = "", anim_name: str = "") -> Optional[GameSkeleton]:
    """The skeleton of the model this animation plays on, or None when no model file is known."""
    s = context.scene.joobitz
    seen = set()
    for raw in (s.anim_model_szs, sibling_model_path(anim_path), s.template_szs):
        path = bpy.path.abspath(raw) if raw else ""
        if not path or path in seen or not os.path.isfile(path):
            continue
        seen.add(path)
        models = NsmbuPackage.open_file(path).bfres.models
        rig = {b.name for b in arm.data.bones}
        prefix = anim_name.split("_")[0]
        best, best_key = None, (0, 0, 0)
        for m in models:
            overlap = sum(b.name in rig for b in m.skeleton.bones)
            key = (overlap, m.name == _base_name(arm.name), m.name.split("_")[0] == prefix)
            if key > best_key:
                best, best_key = m, key
        # A 1-2 bone match is a head or prop model, unless the rig itself is that small
        if best is not None and best_key[0] >= min(3, len(rig)):
            return GameSkeleton(best, path)
    return None


def _axis_rotations() -> List[Matrix]:
    out = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1.0, -1.0), repeat=3):
            m = Matrix.Diagonal((0.0, 0.0, 0.0))
            for row, (col, sg) in enumerate(zip(perm, signs)):
                m[row][col] = sg
            if m.determinant() > 0:
                out.append(m)
    return out


class RigMap:
    """Rest-pose relation between `arm` and `game`; `game=None` treats the rig as the skeleton."""

    def __init__(self, arm, game: Optional[GameSkeleton]):
        self.arm = arm
        self.game = game
        self.to_yup = ZUP_TO_YUP_MAT @ arm.matrix_world
        self.rest = {b.name: self.to_yup @ b.matrix_local for b in arm.data.bones}
        self.rest_inv = {n: m.inverted_safe() for n, m in self.rest.items()}
        if game is None:
            self.names = [b.name for b in arm.data.bones if not b.name.startswith("BL_")]
            self.game_parent = {}
            for n in self.names:
                p = arm.data.bones[n].parent
                while p and p.name not in self.rest_inv:
                    p = p.parent
                self.game_parent[n] = p.name if p and not p.name.startswith("BL_") else None
            self.game_world = dict(self.rest)
        else:
            self.names = game.names
            self.game_parent = game.parent
            self.game_world = game.world
        self.game_inv = {n: m.inverted_safe() for n, m in self.game_world.items()}
        self.shared = [n for n in self.names if n in self.rest]
        self.rot, self.scale, self.error = self._align()
        self.lin = self.rot * self.scale
        self.lin_inv = self.lin.inverted()

    def _align(self) -> Tuple[Matrix, float, float]:
        """Rotation (whole axes only) and scale taking rig space to game space, and the misfit."""
        identity = Matrix.Identity(3)
        a = [self.rest[n].to_translation() for n in self.shared]
        g = [self.game_world[n].to_translation() for n in self.shared]
        if self.game is None or len(a) < 4:
            return identity, 1.0, 0.0
        ca, cg = sum(a, Vector()) / len(a), sum(g, Vector()) / len(g)
        a, g = [v - ca for v in a], [v - cg for v in g]
        saa, sgg = sum(v.length_squared for v in a), sum(v.length_squared for v in g)
        if saa < 1e-9 or sgg < 1e-9:
            return identity, 1.0, 0.0

        def fit(r):
            s = max(sum((r @ v).dot(w) for v, w in zip(a, g)) / saa, 1e-9)
            err = (sum((r @ v * s - w).length_squared for v, w in zip(a, g)) / sgg) ** 0.5
            return err, s

        err, s = fit(identity)
        best = identity
        for r in _axis_rotations():
            e2, s2 = fit(r)
            if e2 < err * 0.5 and e2 < err - 0.05:
                best, err, s = r, e2, s2
        return best, (1.0 if 0.8 < s < 1.25 else s), err

    def pose_to_game(self, pose_world: Dict[str, Matrix]) -> Dict[str, Matrix]:
        """`pose_world`: rig bone -> posed matrix (Y-up world). Returns game-local matrices."""
        world, local = {}, {}
        for n in self.names:
            p = self.game_parent[n]
            parent_w = world.get(p) if p else None
            if n not in self.rest:
                rest_l = self.game.local[n]
                world[n] = parent_w @ rest_l if parent_w is not None else rest_l.copy()
                continue
            delta = pose_world[n] @ self.rest_inv[n]
            anc = p
            while anc and anc not in self.rest:
                anc = self.game_parent[anc]
            joint = self.rest[n].to_translation()
            moved = delta @ joint
            if anc:
                moved = self.rest[anc] @ (pose_world[anc].inverted_safe() @ moved)
            pos = self.game_world[n].to_translation() + self.lin @ (moved - joint)
            if parent_w is not None:
                pos = parent_w @ (self.game_inv[p] @ pos)
            rot = self.rot @ delta.to_3x3() @ self.rot.transposed() @ self.game_world[n].to_3x3()
            m = rot.to_4x4()
            m.translation = pos
            world[n] = m
            local[n] = parent_w.inverted_safe() @ m if parent_w is not None else m
        return local

    def game_to_pose(self, game_local: Dict[str, Matrix]) -> Dict[str, Matrix]:
        """Game-local matrices -> `matrix_basis` for each shared rig bone."""
        gworld = {}
        for n in self.names:
            p = self.game_parent[n]
            m = game_local.get(n)
            if m is None:
                m = self.game.local[n] if self.game else (
                    self.game_inv[p] @ self.game_world[n] if p else self.game_world[n])
            gworld[n] = gworld[p] @ m if p else m
        posed, basis = {}, {}
        for b in self.arm.data.bones:  # parents always come first
            n = b.name
            pp = b.parent.name if b.parent else None
            rest_l = self.rest_inv[pp] @ self.rest[n] if pp else self.rest[n]
            base = posed[pp] @ rest_l if pp else rest_l
            if n not in gworld:
                posed[n] = base
                continue
            p = self.game_parent[n]
            while p and p not in self.rest:
                p = self.game_parent[p]
            delta = gworld[n] @ self.game_inv[n]
            joint = self.game_world[n].to_translation()
            moved = gworld[n].to_translation()
            if p:
                moved = self.game_world[p] @ (gworld[p].inverted_safe() @ moved)
            pos = self.rest[n].to_translation() + self.lin_inv @ (moved - joint)
            if p:
                pos = posed[p] @ (self.rest_inv[p] @ pos)
            m = (self.rot.transposed() @ delta.to_3x3() @ self.rot @ self.rest[n].to_3x3()).to_4x4()
            m.translation = pos
            posed[n] = m
            basis[n] = base.inverted_safe() @ m
        return basis
