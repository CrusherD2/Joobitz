"""Complete standalone pure-Python (+ NumPy) Switch BFRES v8.1.1 reader & writer.

Supports FMDL, FSKL (exact 0x60 Switch v8 bone stride!), FVTX, FSHP, FMAT,
FSKA (skeletal anims), FMAA (material/tex-pattern/visibility anims), FBVS (bone vis anims),
embedded `textures.bntx`, Patricia Trie `_DIC`, 4096-byte aligned NVN GPU buffers, and `_RLT`.
"""

import math
import struct
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .bntx import BntxFile, write_rlt
from .patricia import build_res_dic
from .sarc import align_up
from .skeleton_fix import compute_world_mats, recompute_inverse_bind


# ---- Data Structures ----

@dataclass
class Bone:
    name: str
    parent: Optional[int] = None
    translation: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    rotation: Tuple[str, List[float]] = field(default_factory=lambda: ("Euler", [0.0, 0.0, 0.0]))
    scale: List[float] = field(default_factory=lambda: [1.0, 1.0, 1.0])
    inverse_bind: Optional[List[List[float]]] = None
    visible: bool = True
    smooth_matrix_index: int = -1
    rigid_matrix_index: int = -1
    billboard_index: int = -1
    flags: int = 0x1001

    def rotation_euler(self) -> List[float]:
        kind, vals = self.rotation
        if kind == "Euler":
            return [float(vals[0]), float(vals[1]), float(vals[2])]
        # Quaternion [x, y, z, w] -> extrinsic XYZ (Rz * Ry * Rx)
        x, y, z, w = [float(v) for v in vals]
        norm = math.sqrt(x * x + y * y + z * z + w * w)
        if norm > 1e-8:
            x, y, z, w = x / norm, y / norm, z / norm, w / norm
        else:
            return [0.0, 0.0, 0.0]
        r20 = 2.0 * (x * z - w * y)
        sy = max(-1.0, min(1.0, -r20))
        ry = math.asin(sy)
        if abs(abs(sy) - 1.0) > 1e-6:
            r21 = 2.0 * (y * z + w * x)
            r22 = 1.0 - 2.0 * (x * x + y * y)
            r10 = 2.0 * (x * y + w * z)
            r00 = 1.0 - 2.0 * (y * y + z * z)
            rx = math.atan2(r21, r22)
            rz = math.atan2(r10, r00)
        else:
            r12 = 2.0 * (y * z - w * x)
            r11 = 1.0 - 2.0 * (x * x + z * z)
            rx = math.atan2(-r12, r11)
            rz = 0.0
        return [rx, ry, rz]


@dataclass
class Skeleton:
    bones: List[Bone] = field(default_factory=list)
    smooth_bones: List[int] = field(default_factory=list)
    rigid_bones: List[int] = field(default_factory=list)
    flags: int = 0x1200


@dataclass
class VertexAttribute:
    name: str
    fmt_raw: int  # Big-endian Switch format code (e.g. 0x0518 = R32G32B32Float)
    values: np.ndarray  # (N, 4) float32


@dataclass
class VertexBuffer:
    vertex_count: int
    skin_count: int
    attributes: List[VertexAttribute] = field(default_factory=list)

    def attr(self, name: str) -> Optional[VertexAttribute]:
        for a in self.attributes:
            if a.name == name:
                return a
        return None


@dataclass
class LodMesh:
    indices: np.ndarray  # uint32 1D
    primitive: int = 3  # 3=Triangles, 4=TriangleStrip


@dataclass
class Shape:
    name: str
    material_index: int
    bone_index: int
    vertex_buffer_index: int
    skin_count: int
    skin_bone_indices: List[int] = field(default_factory=list)
    lods: List[LodMesh] = field(default_factory=list)


@dataclass
class Material:
    name: str
    visible: bool = True
    texture_refs: List[str] = field(default_factory=list)
    samplers: List[dict] = field(default_factory=list)
    shader_assign: Optional[dict] = None
    params: List[dict] = field(default_factory=list)
    render_infos: List[dict] = field(default_factory=list)
    user_data: List[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "visible": self.visible,
            "texture_refs": list(self.texture_refs),
            "samplers": list(self.samplers),
            "shader_assign": self.shader_assign,
            "params": list(self.params),
            "render_infos": list(self.render_infos),
            "user_data": list(self.user_data),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Material":
        return cls(
            name=d.get("name", "mat_default"),
            visible=bool(d.get("visible", True)),
            texture_refs=list(d.get("texture_refs", [])),
            samplers=list(d.get("samplers", [])),
            shader_assign=d.get("shader_assign"),
            params=list(d.get("params", [])),
            render_infos=list(d.get("render_infos", [])),
            user_data=list(d.get("user_data", [])),
        )


@dataclass
class Model:
    name: str
    skeleton: Skeleton
    vertex_buffers: List[VertexBuffer]
    shapes: List[Shape]
    materials: List[Material]


@dataclass
class AnimCurve:
    target_offset: int
    interpolation: str  # "Hermite", "Linear", "StepInt", "StepBool"
    pre_wrap: str = "Clamp"
    post_wrap: str = "Clamp"
    start_frame: float = 0.0
    end_frame: float = 0.0
    delta: float = 0.0
    frames: List[float] = field(default_factory=list)
    keys: List[List[float]] = field(default_factory=list)


@dataclass
class BoneAnim:
    name: str
    segment_scale_compensate: bool = False
    base_scale: Optional[List[float]] = None
    base_rotation: Optional[List[float]] = None
    base_translation: Optional[List[float]] = None
    curves: List[AnimCurve] = field(default_factory=list)


@dataclass
class SkeletalAnim:
    name: str
    frame_count: int
    looping: bool = False
    rotation_mode: str = "Euler"  # "Euler" or "Quaternion"
    scale_mode: str = "Maya"
    bones: List[BoneAnim] = field(default_factory=list)


@dataclass
class MaterialAnim:
    name: str
    frame_count: int
    looping: bool = False
    kind: str = "TexturePattern"  # "ShaderParam", "TexturePattern", "Visibility", "TexSrt"
    texture_names: List[str] = field(default_factory=list)
    entries: List[dict] = field(default_factory=list)


@dataclass
class BoneVisAnim:
    name: str
    frame_count: int
    looping: bool = False
    bone_names: List[str] = field(default_factory=list)
    base_values: List[bool] = field(default_factory=list)
    curves: List[AnimCurve] = field(default_factory=list)


@dataclass
class BfresFile:
    name: str = "model"
    version: Tuple[int, int, int] = (8, 1, 1)
    models: List[Model] = field(default_factory=list)
    skeletal_anims: List[SkeletalAnim] = field(default_factory=list)
    material_anims: List[MaterialAnim] = field(default_factory=list)
    bone_vis_anims: List[BoneVisAnim] = field(default_factory=list)
    bntx: Optional[BntxFile] = None
    external_files: List[Tuple[str, bytes]] = field(default_factory=list)


# ---- Switch Vertex Attribute Formats ----

# Switch format code (big-endian u16) -> byte size
FMT_BYTE_SIZES = {
    0x0102: 1, 0x0202: 1, 0x0302: 1, 0x0402: 1,  # R8
    0x0109: 2, 0x0209: 2, 0x0309: 2, 0x0409: 2,  # R8G8
    0x010B: 4, 0x020B: 4, 0x030B: 4, 0x040B: 4,  # R8G8B8A8
    0x020E: 4,  # R10G10B10A2Snorm
    0x010A: 2, 0x020A: 2, 0x030A: 2, 0x040A: 2, 0x050A: 2,  # R16
    0x0112: 4, 0x0212: 4, 0x0312: 4, 0x0412: 4, 0x0512: 4,  # R16G16
    0x0115: 8, 0x0215: 8, 0x0315: 8, 0x0415: 8, 0x0515: 8,  # R16G16B16A16
    0x0314: 4, 0x0416: 4, 0x0516: 4,  # R32
    0x0317: 8, 0x0417: 8, 0x0517: 8,  # R32G32
    0x0318: 12, 0x0418: 12, 0x0518: 12,  # R32G32B32
    0x0319: 16, 0x0419: 16, 0x0519: 16,  # R32G32B32A32
}

FMT_R8_UINT = 0x0302
FMT_R8G8_UNORM = 0x0109
FMT_R8G8_UINT = 0x0309
FMT_R8G8B8A8_UNORM = 0x010B
FMT_R8G8B8A8_SNORM = 0x020B
FMT_R8G8B8A8_UINT = 0x030B
FMT_R10G10B10A2_SNORM = 0x020E
FMT_R32G32_FLOAT = 0x0517
FMT_R32G32B32_FLOAT = 0x0518


def default_attrib_fmt(name: str, skin_count: int) -> int:
    if name.startswith("_p"):
        return FMT_R32G32B32_FLOAT
    if name.startswith("_n"):
        return FMT_R10G10B10A2_SNORM
    if name.startswith(("_t", "_b")):
        return FMT_R8G8B8A8_SNORM
    if name.startswith("_u"):
        return FMT_R32G32_FLOAT
    if name.startswith("_c"):
        return FMT_R8G8B8A8_UNORM
    if name.startswith("_i"):
        if skin_count <= 1:
            return FMT_R8_UINT
        if skin_count == 2:
            return FMT_R8G8_UINT
        return FMT_R8G8B8A8_UINT
    if name.startswith("_w"):
        if skin_count <= 2:
            return FMT_R8G8_UNORM
        return FMT_R8G8B8A8_UNORM
    return FMT_R32G32B32_FLOAT


def decode_switch_attribute(name: str, fmt: int, buf: bytes, count: int, stride: int, offset: int) -> np.ndarray:
    out = np.zeros((count, 4), dtype=np.float32)
    if name.startswith("_p"):
        out[:, 3] = 1.0
    bsz = FMT_BYTE_SIZES.get(fmt, 0)
    if count == 0 or bsz == 0 or stride == 0 or offset + bsz > len(buf):
        return out

    max_count = min(count, (len(buf) - offset - bsz) // stride + 1)
    if max_count <= 0:
        return out
    raw = np.lib.stride_tricks.as_strided(
        np.frombuffer(buf, dtype=np.uint8, offset=offset),
        shape=(max_count, bsz),
        strides=(stride, 1),
    ).copy()

    def f16(a):
        return a.view("<f2").astype(np.float32)

    if fmt == 0x0102:
        out[:max_count, 0] = raw[:, 0].astype(np.float32) / 255.0
    elif fmt == 0x0202:
        out[:max_count, 0] = np.maximum(raw[:, 0].view(np.int8).astype(np.float32) / 127.0, -1.0)
    elif fmt == 0x0302:
        out[:max_count, 0] = raw[:, 0].astype(np.float32)
    elif fmt == 0x0402:
        out[:max_count, 0] = raw[:, 0].view(np.int8).astype(np.float32)
    elif fmt == 0x0109:
        out[:max_count, :2] = raw.astype(np.float32) / 255.0
    elif fmt == 0x0209:
        out[:max_count, :2] = np.maximum(raw.view(np.int8).astype(np.float32) / 127.0, -1.0)
    elif fmt == 0x0309:
        out[:max_count, :2] = raw.astype(np.float32)
    elif fmt == 0x010B:
        out[:max_count, :4] = raw.astype(np.float32) / 255.0
    elif fmt == 0x020B:
        out[:max_count, :4] = np.maximum(raw.view(np.int8).astype(np.float32) / 127.0, -1.0)
    elif fmt == 0x030B:
        out[:max_count, :4] = raw.astype(np.float32)
    elif fmt == 0x020E:  # R10G10B10A2Snorm
        w = raw.view("<u4").reshape(-1)
        for c, sh, bits in ((0, 0, 10), (1, 10, 10), (2, 20, 10), (3, 30, 2)):
            mask = (1 << bits) - 1
            sign = 1 << (bits - 1)
            b = ((w >> sh) & mask).astype(np.int32)
            s = np.where((b & sign) != 0, b - (1 << bits), b)
            if bits == 10:
                out[:max_count, c] = np.maximum(s.astype(np.float32) / 511.0, -1.0)
            else:
                out[:max_count, c] = s.astype(np.float32)
    elif fmt == 0x010A:
        out[:max_count, 0] = raw.view("<u2").reshape(-1).astype(np.float32) / 65535.0
    elif fmt == 0x020A:
        out[:max_count, 0] = raw.view("<u2").reshape(-1).astype(np.float32)
    elif fmt == 0x030A:
        v = raw.view("<i2").reshape(-1).astype(np.float32)
        out[:max_count, 0] = v if name.startswith("_i") else np.maximum(v / 32767.0, -1.0)
    elif fmt == 0x050A:
        out[:max_count, 0] = f16(raw).reshape(-1)
    elif fmt == 0x0112:
        out[:max_count, :2] = raw.view("<u2").reshape(-1, 2).astype(np.float32) / 65535.0
    elif fmt == 0x0212:
        out[:max_count, :2] = np.maximum(raw.view("<i2").reshape(-1, 2).astype(np.float32) / 32767.0, -1.0)
    elif fmt == 0x0312:
        out[:max_count, :2] = raw.view("<u2").reshape(-1, 2).astype(np.float32)
    elif fmt == 0x0512:
        out[:max_count, :2] = f16(raw).reshape(-1, 2)
    elif fmt == 0x0115:
        out[:max_count, :4] = raw.view("<u2").reshape(-1, 4).astype(np.float32) / 65535.0
    elif fmt == 0x0215:
        out[:max_count, :4] = np.maximum(raw.view("<i2").reshape(-1, 4).astype(np.float32) / 32767.0, -1.0)
    elif fmt == 0x0315:
        out[:max_count, :4] = raw.view("<u2").reshape(-1, 4).astype(np.float32)
    elif fmt == 0x0515:
        out[:max_count, :4] = f16(raw).reshape(-1, 4)
    elif fmt == 0x0314:
        out[:max_count, 0] = raw.view("<u4").reshape(-1).astype(np.float32)
    elif fmt == 0x0516:
        out[:max_count, 0] = raw.view("<f4").reshape(-1)
    elif fmt == 0x0517:
        out[:max_count, :2] = raw.view("<f4").reshape(-1, 2)
    elif fmt == 0x0518:
        out[:max_count, :3] = raw.view("<f4").reshape(-1, 3)
    elif fmt == 0x0519:
        out[:max_count, :4] = raw.view("<f4").reshape(-1, 4)
    return out


def encode_switch_attribute(fmt: int, values: np.ndarray, stride: int) -> bytes:
    n = values.shape[0]
    buf = np.zeros((n, stride), dtype=np.uint8)
    v = values.astype(np.float32, copy=False)

    if fmt == 0x0102:  # R8Unorm
        buf[:, 0] = np.clip(np.round(v[:, 0] * 255.0), 0, 255).astype(np.uint8)
    elif fmt == 0x0202:  # R8Snorm
        buf[:, 0] = np.clip(np.round(v[:, 0] * 127.0), -127, 127).astype(np.int8).view(np.uint8)
    elif fmt == 0x0302:  # R8Uint
        buf[:, 0] = np.clip(np.round(v[:, 0]), 0, 255).astype(np.uint8)
    elif fmt == 0x0402:  # R8Sint
        buf[:, 0] = np.clip(np.round(v[:, 0]), -128, 127).astype(np.int8).view(np.uint8)
    elif fmt == 0x0109:  # R8G8Unorm
        buf[:, :2] = np.clip(np.round(v[:, :2] * 255.0), 0, 255).astype(np.uint8)
    elif fmt == 0x0209:  # R8G8Snorm
        buf[:, :2] = np.clip(np.round(v[:, :2] * 127.0), -127, 127).astype(np.int8).view(np.uint8)
    elif fmt == 0x0309:  # R8G8Uint
        buf[:, :2] = np.clip(np.round(v[:, :2]), 0, 255).astype(np.uint8)
    elif fmt == 0x0409:  # R8G8Sint
        buf[:, :2] = np.clip(np.round(v[:, :2]), -128, 127).astype(np.int8).view(np.uint8)
    elif fmt == 0x010B:  # R8G8B8A8Unorm
        buf[:, :4] = np.clip(np.round(v[:, :4] * 255.0), 0, 255).astype(np.uint8)
    elif fmt == 0x020B:  # R8G8B8A8Snorm
        buf[:, :4] = np.clip(np.round(v[:, :4] * 127.0), -127, 127).astype(np.int8).view(np.uint8)
    elif fmt == 0x030B:  # R8G8B8A8Uint
        buf[:, :4] = np.clip(np.round(v[:, :4]), 0, 255).astype(np.uint8)
    elif fmt == 0x040B:  # R8G8B8A8Sint
        buf[:, :4] = np.clip(np.round(v[:, :4]), -128, 127).astype(np.int8).view(np.uint8)
    elif fmt == 0x020E:  # R10G10B10A2Snorm
        x = np.clip(np.round(v[:, 0] * 511.0), -511, 511).astype(np.int32) & 0x3FF
        y = np.clip(np.round(v[:, 1] * 511.0), -511, 511).astype(np.int32) & 0x3FF
        z = np.clip(np.round(v[:, 2] * 511.0), -511, 511).astype(np.int32) & 0x3FF
        w = np.clip(np.round(v[:, 3]), -2, 1).astype(np.int32) & 0x3
        packed = (x | (y << 10) | (z << 20) | (w << 30)).astype(np.uint32)
        buf[:, :4] = packed.view(np.uint8).reshape(n, 4)
    elif fmt == 0x010A:  # R16Unorm
        buf[:, :2] = np.clip(np.round(v[:, 0] * 65535.0), 0, 65535).astype("<u2").view(np.uint8).reshape(n, 2)
    elif fmt == 0x020A:  # R16Uint
        buf[:, :2] = np.clip(np.round(v[:, 0]), 0, 65535).astype("<u2").view(np.uint8).reshape(n, 2)
    elif fmt == 0x030A:  # R16Snorm
        buf[:, :2] = np.clip(np.round(v[:, 0] * 32767.0), -32767, 32767).astype("<i2").view(np.uint8).reshape(n, 2)
    elif fmt == 0x050A:  # R16Float
        buf[:, :2] = v[:, 0].astype("<f2").view(np.uint8).reshape(n, 2)
    elif fmt == 0x0112:  # R16G16Unorm
        buf[:, :4] = np.clip(np.round(v[:, :2] * 65535.0), 0, 65535).astype("<u2").view(np.uint8).reshape(n, 4)
    elif fmt == 0x0212:  # R16G16Snorm
        buf[:, :4] = np.clip(np.round(v[:, :2] * 32767.0), -32767, 32767).astype("<i2").view(np.uint8).reshape(n, 4)
    elif fmt == 0x0312:  # R16G16Uint
        buf[:, :4] = np.clip(np.round(v[:, :2]), 0, 65535).astype("<u2").view(np.uint8).reshape(n, 4)
    elif fmt == 0x0512:  # R16G16Float
        buf[:, :4] = v[:, :2].astype("<f2").view(np.uint8).reshape(n, 4)
    elif fmt == 0x0115:  # R16G16B16A16Unorm
        buf[:, :8] = np.clip(np.round(v[:, :4] * 65535.0), 0, 65535).astype("<u2").view(np.uint8).reshape(n, 8)
    elif fmt == 0x0215:  # R16G16B16A16Snorm
        buf[:, :8] = np.clip(np.round(v[:, :4] * 32767.0), -32767, 32767).astype("<i2").view(np.uint8).reshape(n, 8)
    elif fmt == 0x0315:  # R16G16B16A16Uint
        buf[:, :8] = np.clip(np.round(v[:, :4]), 0, 65535).astype("<u2").view(np.uint8).reshape(n, 8)
    elif fmt == 0x0515:  # R16G16B16A16Float
        buf[:, :8] = v[:, :4].astype("<f2").view(np.uint8).reshape(n, 8)
    elif fmt == 0x0314:  # R32Uint
        buf[:, :4] = np.clip(np.round(v[:, 0]), 0, 0xFFFFFFFF).astype("<u4").view(np.uint8).reshape(n, 4)
    elif fmt == 0x0516:  # R32Float
        buf[:, :4] = v[:, 0].astype("<f4").view(np.uint8).reshape(n, 4)
    elif fmt == 0x0517:  # R32G32Float
        buf[:, :8] = v[:, :2].astype("<f4").view(np.uint8).reshape(n, 8)
    elif fmt == 0x0518:  # R32G32B32Float
        buf[:, :12] = v[:, :3].astype("<f4").view(np.uint8).reshape(n, 12)
    elif fmt == 0x0519:  # R32G32B32A32Float
        buf[:, :16] = v[:, :4].astype("<f4").view(np.uint8).reshape(n, 16)
    elif stride >= 12:
        buf[:, :12] = v[:, :3].astype("<f4").view(np.uint8).reshape(n, 12)
    return buf.tobytes()


def triangulate_lod(lod: LodMesh) -> np.ndarray:
    if lod.primitive == 3:
        return lod.indices
    if lod.primitive == 4:
        tris = []
        idx = lod.indices
        flip = False
        i = 0
        while i + 2 < len(idx):
            a, b, c = int(idx[i]), int(idx[i + 1]), int(idx[i + 2])
            if a == 0xFFFFFFFF or b == 0xFFFFFFFF or c == 0xFFFFFFFF:
                flip = False
                i += 1
                continue
            if a != b and b != c and a != c:
                if flip:
                    tris.extend((a, c, b))
                else:
                    tris.extend((a, b, c))
            flip = not flip
            i += 1
        return np.array(tris, dtype=np.uint32)
    return lod.indices


# ---- BFRES Reader ----

class _Reader:
    def __init__(self, data: bytes, major: int):
        self.data = data
        self.major = major
        self.buffer_base = 0

    def u8(self, o: int) -> int: return self.data[o]
    def i8(self, o: int) -> int: return struct.unpack_from("<b", self.data, o)[0]
    def u16(self, o: int) -> int: return struct.unpack_from("<H", self.data, o)[0]
    def i16(self, o: int) -> int: return struct.unpack_from("<h", self.data, o)[0]
    def u32(self, o: int) -> int: return struct.unpack_from("<I", self.data, o)[0]
    def i32(self, o: int) -> int: return struct.unpack_from("<i", self.data, o)[0]
    def u64(self, o: int) -> int: return struct.unpack_from("<Q", self.data, o)[0]
    def f32(self, o: int) -> float: return struct.unpack_from("<f", self.data, o)[0]

    def str_at(self, off: int) -> str:
        if off <= 0 or off + 2 > len(self.data):
            return ""
        slen = self.u16(off)
        return self.data[off + 2 : off + 2 + slen].decode("utf-8", errors="replace")

    def str_ptr(self, ptr_off: int) -> str:
        return self.str_at(self.u64(ptr_off))

    def dict_keys(self, off: int) -> List[str]:
        if off <= 0:
            return []
        cnt = self.u32(off + 4)
        return [self.str_at(self.u64(off + 8 + i * 16 + 8)) for i in range(1, cnt + 1)]


WRAP_NAMES = {0: "Repeat", 1: "Mirror", 2: "Clamp", 3: "Border", 4: "MirrorOnce", 5: "MirrorOnce"}
WRAP_TO_RAW = {"Repeat": 0, "Mirror": 1, "Clamp": 2, "Border": 3, "MirrorOnce": 4}
WRAP_CURVE_NAMES = {0: "Clamp", 1: "Repeat", 2: "Mirror", 3: "Clamp"}
WRAP_CURVE_TO_RAW = {"Clamp": 0, "Repeat": 1, "Mirror": 2}


def read_bfres(data: bytes) -> BfresFile:
    if len(data) < 0xC8 or data[:4] != b"FRES":
        raise ValueError("Not a BFRES file")
    if data[4:8] != b"    ":
        raise ValueError("Only Nintendo Switch BFRES files are supported")

    raw_ver = struct.unpack_from("<I", data, 8)[0]
    ver = (raw_ver >> 16, (raw_ver >> 8) & 0xFF, raw_ver & 0xFF)
    r = _Reader(data, ver[0])

    name = r.str_ptr(0x20)
    model_arr = r.u64(0x28)
    model_dic = r.u64(0x30)
    cur = 0x38 + (32 if r.major >= 9 else 0)
    ska_arr, ska_dic = r.u64(cur), r.u64(cur + 8)
    fmaa_arr, fmaa_dic = r.u64(cur + 16), r.u64(cur + 24)
    fbvs_arr, fbvs_dic = r.u64(cur + 32), r.u64(cur + 40)
    buf_info_off = r.u64(cur + 88)
    ext_arr, ext_dic = r.u64(cur + 96), r.u64(cur + 104)

    if buf_info_off:
        r.buffer_base = r.u64(buf_info_off + 8)

    # External files & embedded BNTX
    bntx = None
    ext_files: List[Tuple[str, bytes]] = []
    for i, ename in enumerate(r.dict_keys(ext_dic)):
        eo = ext_arr + i * 16
        off, sz = r.u64(eo), r.u64(eo + 8)
        payload = bytes(data[off : off + sz]) if off and sz else b""
        if BntxFile.is_bntx(payload) and bntx is None:
            try:
                bntx = BntxFile.from_bytes(payload)
            except Exception:
                ext_files.append((ename, payload))
        else:
            ext_files.append((ename, payload))

    models = [_read_model(r, model_arr + i * 0x78) for i in range(len(r.dict_keys(model_dic)))]

    ska_stride = 0x50 if r.major >= 9 else 0x60
    skeletal_anims: List[SkeletalAnim] = []
    for i in range(len(r.dict_keys(ska_dic))):
        try:
            skeletal_anims.append(_read_skeletal_anim(r, ska_arr + i * ska_stride))
        except Exception:
            pass

    material_anims: List[MaterialAnim] = []
    if fmaa_arr and r.major < 9:
        for i in range(len(r.dict_keys(fmaa_dic))):
            try:
                material_anims.append(_read_material_anim(r, fmaa_arr + i * 0x78))
            except Exception:
                pass

    bone_vis_anims: List[BoneVisAnim] = []
    if fbvs_arr and r.major < 9:
        for i in range(len(r.dict_keys(fbvs_dic))):
            try:
                bone_vis_anims.append(_read_bone_vis_anim(r, fbvs_arr + i * 0x68))
            except Exception:
                pass

    return BfresFile(
        name=name,
        version=ver,
        models=models,
        skeletal_anims=skeletal_anims,
        material_anims=material_anims,
        bone_vis_anims=bone_vis_anims,
        bntx=bntx,
        external_files=ext_files,
    )


def _read_model(r: _Reader, off: int) -> Model:
    if r.data[off : off + 4] != b"FMDL":
        raise ValueError(f"Expected FMDL at {off:#x}")
    base = off + (8 if r.major >= 9 else 0x10)
    name = r.str_ptr(base)
    skel_off = r.u64(base + 16)
    fvtx_arr = r.u64(base + 24)
    fshp_arr = r.u64(base + 32)
    fshp_dic = r.u64(base + 40)
    fmat_arr = r.u64(base + 48)
    fmat_dic = r.u64(base + 56)
    if r.major == 9:
        third = r.u64(base + 64)
        if third:
            fmat_dic = third
    fvtx_cnt = r.u16(off + 0x68)

    skel = _read_skeleton(r, skel_off)
    fvtx_stride = 0x58 if r.major >= 9 else 0x60
    vbs = [_read_vertex_buffer(r, fvtx_arr + i * fvtx_stride) for i in range(fvtx_cnt)]

    fshp_stride = 0x60 if r.major >= 9 else 0x70
    shapes = [_read_shape(r, fshp_arr + i * fshp_stride) for i in range(len(r.dict_keys(fshp_dic)))]

    fmat_stride = 0xA0 if r.major >= 9 else 0xB8
    mats = [_read_material(r, fmat_arr + i * fmat_stride) for i in range(len(r.dict_keys(fmat_dic)))]
    return Model(name=name, skeleton=skel, vertex_buffers=vbs, shapes=shapes, materials=mats)


def _read_skeleton(r: _Reader, off: int) -> Skeleton:
    if not off:
        return Skeleton()
    if r.data[off : off + 4] != b"FSKL":
        raise ValueError(f"Expected FSKL at {off:#x}")
    p = off + (8 if r.major >= 9 else 0x10)
    bone_dic = r.u64(p)
    bone_arr = r.u64(p + 8)
    pal_off = r.u64(p + 16)
    inv_off = r.u64(p + 24)
    p += 40
    if r.major == 8:
        p += 16
    elif r.major >= 9:
        p += 8
    if r.major < 9:
        flags = r.u32(p)
        p += 4
    else:
        flags = r.u32(off + 4)
    _bcnt, smooth_cnt, rigid_cnt = r.u16(p), r.u16(p + 2), r.u16(p + 4)

    bone_names = r.dict_keys(bone_dic)
    # EXACT Switch BFRES Bone stride: 0x60 for v8/v9 (0x28 hdr + 0x38 fields), 0x58 for v10+, 0x50 for v<8!
    bone_stride = 0x60 if r.major in (8, 9) else (0x58 if r.major > 9 else 0x50)
    field_off = 0x28 if r.major in (8, 9) else (0x20 if r.major > 9 else 0x18)

    palette = [r.u16(pal_off + i * 2) for i in range(smooth_cnt + rigid_cnt)] if pal_off else []
    inv_mats = []
    if inv_off:
        for i in range(smooth_cnt):
            mo = inv_off + i * 48
            vals = struct.unpack_from("<12f", r.data, mo)
            inv_mats.append([list(vals[0:4]), list(vals[4:8]), list(vals[8:12]), [0.0, 0.0, 0.0, 1.0]])

    bones: List[Bone] = []
    for i in range(len(bone_names)):
        bo = bone_arr + i * bone_stride
        bname = r.str_ptr(bo)
        fo = bo + field_off
        _idx, parent_raw, smooth_idx, rigid_idx, bill_idx, _ud = struct.unpack_from("<HhhhhH", r.data, fo)
        bflags = r.u32(fo + 12)
        s0, s1, s2, r0, r1, r2, r3, t0, t1, t2 = struct.unpack_from("<10f", r.data, fo + 16)
        rot = ("Euler", [r0, r1, r2]) if (bflags & (0b0111 << 12)) == (1 << 12) else ("Quaternion", [r0, r1, r2, r3])
        inv_b = inv_mats[smooth_idx] if 0 <= smooth_idx < len(inv_mats) else None
        bones.append(
            Bone(
                name=bname,
                parent=parent_raw if parent_raw >= 0 else None,
                translation=[t0, t1, t2],
                rotation=rot,
                scale=[s0, s1, s2],
                inverse_bind=inv_b,
                visible=(bflags & 1) != 0,
                smooth_matrix_index=smooth_idx,
                rigid_matrix_index=rigid_idx,
                billboard_index=bill_idx,
                flags=bflags,
            )
        )

    smooth_bones = palette[:smooth_cnt]
    rigid_bones = palette[smooth_cnt:]
    return Skeleton(bones=bones, smooth_bones=smooth_bones, rigid_bones=rigid_bones, flags=flags)


def _read_vertex_buffer(r: _Reader, off: int) -> VertexBuffer:
    base = off + (8 if r.major >= 9 else 0x10)
    attr_arr = r.u64(base)
    size_arr = r.u64(base + 40)
    stride_arr = r.u64(base + 48)
    buf_off_pool = r.u32(base + 64)
    attr_cnt = r.u8(base + 68)
    buf_cnt = r.u8(base + 69)
    vert_cnt = r.u32(base + 72)
    skin_cnt = r.u8(base + 76)

    sub_bufs = []
    rel = buf_off_pool
    for b in range(buf_cnt):
        sz = r.u32(size_arr + b * 16)
        st = r.u32(stride_arr + b * 16)
        rel = (rel + 7) & ~7
        sub_bufs.append((r.buffer_base + rel, sz, st))
        rel += sz

    attrs: List[VertexAttribute] = []
    for a in range(attr_cnt):
        ao = attr_arr + a * 16
        aname = r.str_ptr(ao)
        raw_fmt = (r.u8(ao + 8) << 8) | r.u8(ao + 9)
        elem_off = r.u16(ao + 12)
        buf_idx = r.u16(ao + 14)
        b_start, b_sz, stride = sub_bufs[buf_idx]
        vals = decode_switch_attribute(aname, raw_fmt, r.data[b_start : b_start + b_sz], vert_cnt, stride, elem_off)
        attrs.append(VertexAttribute(name=aname, fmt_raw=raw_fmt, values=vals))
    return VertexBuffer(vertex_count=vert_cnt, skin_count=skin_cnt, attributes=attrs)


def _read_shape(r: _Reader, off: int) -> Shape:
    base = off + (8 if r.major >= 9 else 0x10)
    name = r.str_ptr(base)
    mesh_arr = r.u64(base + 16)
    skin_list = r.u64(base + 24)
    p = base + 72 + (4 if r.major < 9 else 0)
    _idx, mat_idx, bone_idx, vb_idx, skin_bone_cnt = struct.unpack_from("<5H", r.data, p)
    skin_cnt = r.u8(p + 10)
    mesh_cnt = r.u8(p + 11)

    skin_bones = [r.u16(skin_list + i * 2) for i in range(skin_bone_cnt)] if skin_list else []
    lods: List[LodMesh] = []
    for i in range(mesh_cnt):
        mo = mesh_arr + i * 56
        face_off, prim_raw, fmt_raw, idx_cnt, first_v = struct.unpack_from("<5I", r.data, mo + 32)
        start = r.buffer_base + face_off
        if fmt_raw == 0:
            arr = np.frombuffer(r.data, dtype=np.uint8, count=idx_cnt, offset=start).astype(np.uint32)
            restart = 0xFF
        elif fmt_raw == 1:
            arr = np.frombuffer(r.data, dtype="<u2", count=idx_cnt, offset=start).astype(np.uint32)
            restart = 0xFFFF
        else:
            arr = np.frombuffer(r.data, dtype="<u4", count=idx_cnt, offset=start).copy()
            restart = 0xFFFFFFFF
        if prim_raw == 4:
            arr = np.where(arr == restart, np.uint32(0xFFFFFFFF), arr + np.uint32(first_v))
        else:
            arr = arr + np.uint32(first_v)
        lods.append(LodMesh(indices=arr, primitive=prim_raw))

    return Shape(
        name=name,
        material_index=mat_idx,
        bone_index=bone_idx,
        vertex_buffer_index=vb_idx,
        skin_count=skin_cnt,
        skin_bone_indices=skin_bones,
        lods=lods,
    )


def _read_material(r: _Reader, off: int) -> Material:
    base = off + (8 if r.major >= 9 else 0x10)
    name = r.str_ptr(base)
    ri_arr, ri_dic = r.u64(base + 8), r.u64(base + 16)
    sa_off = r.u64(base + 24)
    tex_arr = r.u64(base + 40)
    samp_arr, samp_dic = r.u64(base + 56), r.u64(base + 64)
    param_arr, param_dic = r.u64(base + 72), r.u64(base + 80)
    param_data_off = r.u64(base + 88)
    ud_arr, ud_dic = r.u64(base + 96), r.u64(base + 104)

    if r.major >= 9:
        visible = (r.u32(off + 4) & 1) != 0
    else:
        # Joobitz 0.1.0 left the parameter count and flags at zero, so only trust them together.
        visible = (r.u32(base + 144) & 1) != 0 or r.u16(base + 154) == 0

    # RenderInfos
    render_infos = []
    for i, rname in enumerate(r.dict_keys(ri_dic)):
        ro = ri_arr + i * 24
        arr_off = r.u64(ro + 8)
        cnt = r.u16(ro + 16)
        rtype = r.u8(ro + 18)
        if rtype == 0:
            val = {"Int": [r.i32(arr_off + j * 4) for j in range(cnt)]}
        elif rtype == 1:
            val = {"Float": [r.f32(arr_off + j * 4) for j in range(cnt)]}
        else:
            val = {"String": [r.str_ptr(arr_off + j * 8) for j in range(cnt)]}
        render_infos.append({"name": rname, "value": val})

    # Samplers & Texture Refs
    samp_names = r.dict_keys(samp_dic)
    tex_refs = [r.str_ptr(tex_arr + i * 8) for i in range(len(samp_names))] if tex_arr else []
    samplers = []
    for i, sname in enumerate(samp_names):
        so = samp_arr + i * 32
        wrap_u = WRAP_NAMES.get(r.u8(so), "Repeat")
        wrap_v = WRAP_NAMES.get(r.u8(so + 1), "Repeat")
        wrap_w = WRAP_NAMES.get(r.u8(so + 2), "Repeat")
        legacy = r.u8(so + 5) == 0  # files saved by Joobitz 0.1.0 had these fields misplaced
        filt = 0x2A if legacy else r.u16(so + 6)
        samplers.append({
            "name": sname,
            "wrap_u": wrap_u,
            "wrap_v": wrap_v,
            "wrap_w": wrap_w,
            "filter_linear": ((filt >> 2) & 3) != 1,
            "mip_linear": (filt & 3) == 2,
            "filter_bits": filt,
            "compare": r.u8(so + 3),
            "border": r.u8(so + 4),
            "min_lod": 0.0 if legacy else r.f32(so + 8),
            "max_lod": 13.0 if legacy else r.f32(so + 12),
            "lod_bias": 0.0 if legacy else r.f32(so + 16),
            "max_anisotropy": 1 if legacy else r.u8(so + 5),
        })

    # ShaderAssign
    shader_assign = None
    if sa_off:
        sh_arc = r.str_ptr(sa_off)
        sh_mdl = r.str_ptr(sa_off + 8)
        attr_val, attr_dic = r.u64(sa_off + 16), r.u64(sa_off + 24)
        smp_val, smp_dic = r.u64(sa_off + 32), r.u64(sa_off + 40)
        opt_val, opt_dic = r.u64(sa_off + 48), r.u64(sa_off + 56)
        attrs = [[k, r.str_ptr(attr_val + i * 8)] for i, k in enumerate(r.dict_keys(attr_dic))] if attr_val else []
        smps = [[k, r.str_ptr(smp_val + i * 8)] for i, k in enumerate(r.dict_keys(smp_dic))] if smp_val else []
        opts = [[k, r.str_ptr(opt_val + i * 8)] for i, k in enumerate(r.dict_keys(opt_dic))] if opt_val else []
        shader_assign = {"archive": sh_arc, "model": sh_mdl, "options": opts, "samplers": smps, "attributes": attrs}

    # Shader Params (32 bytes each in Switch v8)
    params = []
    for i, pname in enumerate(r.dict_keys(param_dic)):
        po = param_arr + i * 32
        ptype = r.u8(po + 16)
        psize = r.u8(po + 17)
        doff = r.u16(po + 18)
        dep_idx = r.u16(po + 24)
        depd_idx = r.u16(po + 26)
        vp = param_data_off + doff
        val_dict = _read_param_val(r, ptype, psize, vp)
        params.append({
            "name": pname,
            "param_type_id": ptype,
            "size": psize,
            "value": val_dict,
            "data_offset": doff,
            "depend_index": dep_idx,
            "depended_index": depd_idx,
        })

    return Material(
        name=name,
        visible=visible,
        texture_refs=tex_refs,
        samplers=samplers,
        shader_assign=shader_assign,
        params=params,
        render_infos=render_infos,
        user_data=_read_user_data(r, ud_arr, r.dict_keys(ud_dic)),
    )


_UD_SIZE = {0: 4, 1: 4, 2: 8, 3: 8, 4: 1}


def _read_user_data(r: _Reader, arr: int, names: List[str]) -> List[dict]:
    out = []
    for i, nm in enumerate(names if arr else []):
        uo = arr + i * 0x40
        data, cnt, kind = r.u64(uo + 8), r.u32(uo + 16), r.u8(uo + 20)
        if kind in (2, 3):
            val = [r.str_ptr(data + k * 8) for k in range(cnt)]
        else:
            val = list(r.data[data : data + cnt * _UD_SIZE.get(kind, 1)])
        out.append({"name": nm, "kind": kind, "count": cnt, "value": val})
    return out


def _read_param_val(r: _Reader, ptype: int, psize: int, vp: int) -> dict:
    if ptype in (0, 1, 2, 3):  # Bool..Bool4
        n = ptype + 1
        return {"Bool": [r.u32(vp + i * 4) != 0 for i in range(n)]}
    if ptype in (4, 5, 6, 7):  # Int..Int4
        n = ptype - 3
        return {"Int": [r.i32(vp + i * 4) for i in range(n)]}
    if ptype in (8, 9, 10, 11):  # UInt..UInt4
        n = ptype - 7
        return {"UInt": [r.u32(vp + i * 4) for i in range(n)]}
    if 12 <= ptype <= 25:  # Float..Float4x4
        n = max(1, psize // 4)
        return {"Float": [r.f32(vp + i * 4) for i in range(n)]}
    if ptype in (26, 27, 28, 29):  # Srt2D / Srt3D / TexSrt / TexSrtEx
        n = max(1, psize // 4)
        return {"RawU32": [r.u32(vp + i * 4) for i in range(n)]}
    return {"RawBytes": list(r.data[vp : vp + psize])}


# ---- Animation Curve Reader & Evaluator ----

def _read_anim_curve(r: _Reader, off: int) -> AnimCurve:
    frames_off = r.u64(off)
    keys_off = r.u64(off + 8)
    flags = r.u16(off + 16)
    key_cnt = r.u16(off + 18)
    target_off = r.u32(off + 20)
    start_f = r.f32(off + 24)
    end_f = r.f32(off + 28)
    scale = r.f32(off + 32)
    offset = r.f32(off + 36)
    delta = r.f32(off + 40)

    frame_type = flags & 3
    key_type = (flags >> 2) & 3
    curve_type = (flags >> 4) & 7
    pre_wrap = WRAP_CURVE_NAMES.get((flags >> 8) & 3, "Clamp")
    post_wrap = WRAP_CURVE_NAMES.get((flags >> 12) & 3, "Clamp")

    frames: List[float] = []
    if frames_off and key_cnt:
        for i in range(key_cnt):
            if frame_type == 0:
                frames.append(r.f32(frames_off + i * 4))
            elif frame_type == 1:
                frames.append(r.i16(frames_off + i * 2) / 32.0)
            else:
                frames.append(float(r.u8(frames_off + i)))

    interp_map = {0: "Hermite", 1: "Linear", 2: "Linear", 4: "StepInt", 5: "StepInt", 6: "StepBool", 7: "StepBool"}
    interp = interp_map.get(curve_type, "Linear")
    elems = 4 if curve_type == 0 else (2 if curve_type == 1 else 1)
    eff_scale = scale if scale > 0.0 else 1.0

    keys: List[List[float]] = []
    if keys_off and key_cnt:
        if curve_type == 6:  # StepBool bit-packed
            for i in range(key_cnt):
                word = r.u32(keys_off + (i >> 5) * 4)
                val = 1.0 if ((word >> (i & 31)) & 1) else 0.0
                keys.append([val, 0.0, 0.0, 0.0])
        else:
            for i in range(key_cnt):
                kv = [0.0, 0.0, 0.0, 0.0]
                for e in range(elems):
                    idx = i * elems + e
                    if key_type == 0:
                        raw = float(r.i32(keys_off + idx * 4)) if curve_type in (4, 5) else r.f32(keys_off + idx * 4)
                    elif key_type == 1:
                        raw = float(r.i16(keys_off + idx * 2))
                    else:
                        raw = float(r.i8(keys_off + idx))
                    if curve_type in (4, 5):
                        kv[e] = raw + float(struct.unpack("<i", struct.pack("<f", offset))[0])
                    elif e == 0:
                        kv[e] = raw * eff_scale + offset
                    else:
                        kv[e] = raw * eff_scale
                keys.append(kv)
    return AnimCurve(
        target_offset=target_off,
        interpolation=interp,
        pre_wrap=pre_wrap,
        post_wrap=post_wrap,
        start_frame=start_f,
        end_frame=end_f,
        delta=delta,
        frames=frames,
        keys=keys,
    )


def eval_curve(c: AnimCurve, frame: float) -> float:
    if not c.frames or not c.keys:
        return 0.0
    if len(c.frames) == 1:
        return c.keys[0][0]
    first, last = c.frames[0], c.frames[-1]
    span = max(last - first, 1e-6)
    if frame < first:
        if c.pre_wrap == "Repeat":
            frame = first + ((frame - first) % span)
        else:
            return c.keys[0][0]
    elif frame >= last:
        if c.post_wrap == "Repeat":
            frame = first + ((frame - first) % span)
        else:
            return c.keys[-1][0]
    # Binary search
    lo, hi = 0, len(c.frames) - 1
    while lo < hi:
        mid = (lo + hi + 1) >> 1
        if c.frames[mid] <= frame:
            lo = mid
        else:
            hi = mid - 1
    k = c.keys[lo]
    if lo + 1 >= len(c.frames):
        return k[0]
    dt = max(c.frames[lo + 1] - c.frames[lo], 1e-6)
    t = max(0.0, min(1.0, (frame - c.frames[lo]) / dt))
    if c.interpolation == "Hermite":
        return k[0] + t * (k[1] + t * (k[2] + t * k[3]))
    if c.interpolation == "Linear":
        return k[0] + k[1] * t
    return k[0]


def _read_skeletal_anim(r: _Reader, off: int) -> SkeletalAnim:
    if r.data[off : off + 4] != b"FSKA":
        raise ValueError(f"Expected FSKA at {off:#x}")
    base = off + (8 if r.major >= 9 else 0x10)
    name = r.str_ptr(base)
    # +8 path, +16 bind_skel, +24 bind_indices, +32 bone_arr, +40 user_data, +48 user_dict
    bone_anim_arr = r.u64(base + 32)
    p = base + 56
    if r.major < 9:
        flags = r.u32(p)
        p += 4
    else:
        flags = r.u32(off + 4)
    frame_cnt = r.u32(p)
    bone_cnt = r.u16(p + 12)

    looping = (flags & 4) != 0
    rot_mode = "Euler" if ((flags >> 12) & 7) == 1 else "Quaternion"

    ba_stride = 0x38 if r.major >= 9 else 0x28
    bones: List[BoneAnim] = []
    for i in range(bone_cnt):
        bo = bone_anim_arr + i * ba_stride
        bname = r.str_ptr(bo)
        curves_off = r.u64(bo + 8)
        base_off = r.u64(bo + 16)
        bflags = r.u32(bo + 24)
        c_cnt = r.u8(bo + 30)

        ssc = (bflags & (1 << 23)) != 0
        b_scale = None
        b_rot = None
        b_trans = None
        if base_off:
            bp = base_off
            if bflags & (1 << 3):
                b_scale = [r.f32(bp), r.f32(bp + 4), r.f32(bp + 8)]
                bp += 12
            if bflags & (1 << 4):
                rw = 0.0 if rot_mode == "Euler" else r.f32(bp + 12)
                b_rot = [r.f32(bp), r.f32(bp + 4), r.f32(bp + 8), rw]
                bp += 16
            if bflags & (1 << 5):
                b_trans = [r.f32(bp), r.f32(bp + 4), r.f32(bp + 8)]

        curves = [_read_anim_curve(r, curves_off + c * 0x30) for c in range(c_cnt)] if curves_off else []
        bones.append(
            BoneAnim(
                name=bname,
                segment_scale_compensate=ssc,
                base_scale=b_scale,
                base_rotation=b_rot,
                base_translation=b_trans,
                curves=curves,
            )
        )
    scale_mode = ("None", "Standard", "Maya", "Softimage")[(flags >> 8) & 3]
    return SkeletalAnim(name=name, frame_count=max(0, frame_cnt), looping=looping, rotation_mode=rot_mode,
                        scale_mode=scale_mode, bones=bones)


def _read_material_anim(r: _Reader, off: int) -> MaterialAnim:
    if r.data[off : off + 4] != b"FMAA":
        raise ValueError(f"Expected FMAA at {off:#x}")
    name = r.str_ptr(off + 0x10)
    mat_arr = r.u64(off + 0x30)
    tex_names_arr = r.u64(off + 0x40)
    if tex_names_arr and r.u64(tex_names_arr) == 0xFFFFFFFFFFFFFFFF:
        tex_names_arr = r.u64(off + 0x38)  # saved by Joobitz 0.1.0
    flags = r.u32(off + 0x60)
    tex_names = [r.str_ptr(tex_names_arr + i * 8) for i in range(r.u16(off + 0x76))] if tex_names_arr else []
    kind = "Visibility" if name.endswith("_fvm") else ("TexturePattern" if tex_names else "ShaderParam")
    entries = []
    for i in range(r.u16(off + 0x64) if mat_arr else 0):
        mo = mat_arr + i * 0x40
        params, patterns, curve_arr, consts = (r.u64(mo + k) for k in (0x08, 0x10, 0x18, 0x20))
        idx = struct.unpack_from("<9H", r.data, mo + 0x28)
        n_param, n_tp, n_const, n_curve = idx[5:9]
        entries.append({
            "material_name": r.str_ptr(mo),
            "indices": list(idx[:5]),
            "params": [(r.str_ptr(params + k * 0x18), bytes(r.data[params + k * 0x18 + 8 : params + k * 0x18 + 0x18]))
                       for k in range(n_param)],
            "patterns": [(r.str_ptr(patterns + k * 0x10), bytes(r.data[patterns + k * 0x10 + 8 : patterns + k * 0x10 + 0x10]))
                         for k in range(n_tp)],
            "curves": [_read_anim_curve(r, curve_arr + k * 0x30) for k in range(n_curve)],
            "constants": [(r.u32(consts + k * 8), r.u32(consts + k * 8 + 4)) for k in range(n_const)],
        })
    return MaterialAnim(name=name, frame_count=r.u32(off + 0x68), looping=(flags & 4) != 0, kind=kind,
                        texture_names=tex_names, entries=entries)


def _read_bone_vis_anim(r: _Reader, off: int) -> BoneVisAnim:
    if r.data[off : off + 4] != b"FBVS":
        raise ValueError(f"Expected FBVS at {off:#x}")
    name = r.str_ptr(off + 0x10)
    curves_off = r.u64(off + 0x30)
    base_off = r.u64(off + 0x38)
    names_off = r.u64(off + 0x40)
    flags = r.u16(off + 0x58)
    frame_cnt = r.u32(off + 0x5C)
    bone_cnt = r.u16(off + 0x60)
    curve_cnt = r.u16(off + 0x62)
    bnames = [r.str_ptr(names_off + i * 8) for i in range(bone_cnt)] if names_off else []
    base_vals = [((r.u32(base_off + (i // 32) * 4) >> (i % 32)) & 1) != 0 for i in range(bone_cnt)] if base_off else [True] * bone_cnt
    curves = [_read_anim_curve(r, curves_off + c * 0x30) for c in range(curve_cnt)] if curves_off else []
    return BoneVisAnim(
        name=name,
        frame_count=frame_cnt,
        looping=(flags & 4) != 0,
        bone_names=bnames,
        base_values=base_vals,
        curves=curves,
    )


# ---- BFRES v8.1.1 Binary Writer ----

class _Builder:
    def __init__(self):
        self.buf = bytearray()
        self.sec0_ptrs: List[int] = []
        self.sec1_ptrs: List[int] = []
        self.sec3_ptrs: List[int] = []
        self.sec4_ptrs: List[int] = []
        self.strings: List[str] = [""]
        self.str_map: Dict[str, int] = {"": 0}
        self.str_fixups: List[Tuple[int, int]] = []

    def intern(self, s: str) -> int:
        idx = self.str_map.get(s)
        if idx is None:
            idx = len(self.strings)
            self.strings.append(s)
            self.str_map[s] = idx
        return idx

    def pos(self) -> int:
        return len(self.buf)

    def align(self, a: int) -> None:
        n = align_up(len(self.buf), a)
        if n > len(self.buf):
            self.buf.extend(b"\x00" * (n - len(self.buf)))

    def reserve(self, n: int) -> int:
        p = len(self.buf)
        self.buf.extend(b"\x00" * n)
        return p

    def set_sec0(self, at: int, target: int) -> None:
        if target:
            struct.pack_into("<Q", self.buf, at, target)
            self.sec0_ptrs.append(at)

    def patch_str(self, at: int, s: str) -> None:
        self.sec0_ptrs.append(at)
        self.str_fixups.append((at, self.intern(s)))

    def write_str_ptr(self, s: str) -> None:
        at = self.reserve(8)
        self.patch_str(at, s)

    def write_dict(self, keys: List[str]) -> int:
        if not keys:
            return 0
        self.align(8)
        start = self.pos()
        nodes = build_res_dic(keys)
        self.buf.extend(struct.pack("<II", 0, len(keys)))
        for ref_bit, li, ri, key in nodes:
            self.buf.extend(struct.pack("<iHH", ref_bit, li, ri))
            self.write_str_ptr(key)
        return start


def _write_curve(b: _Builder, c: AnimCurve, at: int) -> None:
    # Write frames (f32) and keys (f32) cleanly — zero quantization loss!
    b.align(4)
    f_off = b.pos()
    for fr in c.frames:
        b.buf.extend(struct.pack("<f", float(fr)))
    b.align(4)
    k_off = b.pos()

    if c.interpolation == "StepBool":
        ctype = 6
        n_words = (len(c.keys) + 31) // 32
        words = [0] * max(1, n_words)
        for i, kv in enumerate(c.keys):
            if kv[0] >= 0.5:
                words[i >> 5] |= 1 << (i & 31)
        for w in words:
            b.buf.extend(struct.pack("<I", w))
    elif c.interpolation == "StepInt":
        ctype = 4
        for kv in c.keys:
            b.buf.extend(struct.pack("<i", int(round(kv[0]))))
    elif c.interpolation == "Hermite":
        ctype = 0
        for kv in c.keys:
            b.buf.extend(struct.pack("<4f", kv[0], kv[1], kv[2], kv[3]))
    else:
        ctype = 1
        for kv in c.keys:
            b.buf.extend(struct.pack("<2f", kv[0], kv[1]))

    pre = WRAP_CURVE_TO_RAW.get(c.pre_wrap, 0)
    post = WRAP_CURVE_TO_RAW.get(c.post_wrap, 0)
    flags = (ctype << 4) | (pre << 8) | (post << 12)
    b.set_sec0(at, f_off)
    b.set_sec0(at + 8, k_off)
    struct.pack_into("<HHIfffff", b.buf, at + 16, flags, len(c.frames), c.target_offset, c.start_frame, c.end_frame, 1.0, 0.0, c.delta)


def write_bfres(file: BfresFile) -> bytes:
    b = _Builder()
    b.intern("")  # the string table always starts with the empty string

    # ---- Pack GPU Index & Vertex Buffers ----
    index_pool = bytearray()
    vertex_pool = bytearray()
    enc_shps = []
    enc_vbs = []

    for model in file.models:
        m_shps = []
        for shp in model.shapes:
            lods_info = []
            for lod in shp.lods:
                off = align_up(len(index_pool), 8)
                if off > len(index_pool):
                    index_pool.extend(b"\x00" * (off - len(index_pool)))
                idx = lod.indices
                max_i = int(idx.max()) if len(idx) else 0
                if max_i > 65535:
                    fmt_raw = 2
                    raw = idx.astype("<u4").tobytes()
                else:
                    fmt_raw = 1
                    raw = idx.astype("<u2").tobytes()
                index_pool.extend(raw)
                lods_info.append((off, len(raw), lod.primitive, fmt_raw, len(idx)))
            # Bounds
            vb = model.vertex_buffers[shp.vertex_buffer_index]
            pa = vb.attr("_p0")
            if pa is not None and len(pa.values) > 0:
                p3 = pa.values[:, :3]
                pmin, pmax = p3.min(axis=0), p3.max(axis=0)
                ctr = ((pmin + pmax) * 0.5).tolist()
                ext = ((pmax - pmin) * 0.5).tolist()
                rad = float(np.linalg.norm(ctr) + np.linalg.norm(ext))
            else:
                ctr, ext, rad = [0.0, 0.0, 0.0], [1.0, 1.0, 1.0], 1.0
            m_shps.append((lods_info, ctr, ext, rad))
        enc_shps.append(m_shps)

    idx_aligned = align_up(len(index_pool), 16)
    if idx_aligned > len(index_pool):
        index_pool.extend(b"\x00" * (idx_aligned - len(index_pool)))

    for model in file.models:
        m_vbs = []
        for vb in model.vertex_buffers:
            vb_start = align_up(len(vertex_pool), 8)
            if vb_start > len(vertex_pool):
                vertex_pool.extend(b"\x00" * (vb_start - len(vertex_pool)))
            pool_rel_off = len(index_pool) + vb_start
            sub_sizes, sub_strides, attr_layout = [], [], []
            for ai, attr in enumerate(vb.attributes):
                s_start = align_up(len(vertex_pool), 8)
                if s_start > len(vertex_pool):
                    vertex_pool.extend(b"\x00" * (s_start - len(vertex_pool)))
                bsz = FMT_BYTE_SIZES.get(attr.fmt_raw, 12)
                stride = bsz
                raw = encode_switch_attribute(attr.fmt_raw, attr.values, stride)
                sub_sizes.append(len(raw))
                sub_strides.append(stride)
                attr_layout.append((attr.name, attr.fmt_raw, 0, ai))
                vertex_pool.extend(raw)
            m_vbs.append((pool_rel_off, sub_sizes, sub_strides, attr_layout))
        enc_vbs.append(m_vbs)

    all_externals: List[Tuple[str, bytes]] = []
    if file.bntx is not None:
        all_externals.append(("textures.bntx", file.bntx.to_bytes()))
    all_externals.extend(file.external_files)

    # ---- BFRES v8.1.1 Header (0xD0 bytes) ----
    b.reserve(0xD0)
    b.buf[0:8] = b"FRES    "
    has_blocks = bool(index_pool or vertex_pool or all_externals)
    struct.pack_into("<IHBB", b.buf, 0x08, (8 << 16) | (1 << 8) | 1, 0xFEFF, 12 if has_blocks else 3, 0)
    struct.pack_into("<HH", b.buf, 0x14, 0, 0x00D0)
    b.patch_str(0x20, file.name)
    struct.pack_into("<HHHH", b.buf, 0xBC, len(file.models), len(file.skeletal_anims), len(file.material_anims), len(file.bone_vis_anims))
    struct.pack_into("<H", b.buf, 0xC8, len(all_externals))

    mem_pool_sites: List[int] = []
    has_gpu = bool(index_pool or vertex_pool)

    # ---- FMDL Models ----
    if file.models:
        b.align(8)
        m_arr = b.reserve(len(file.models) * 0x78)
        b.set_sec0(0x28, m_arr)
        b.set_sec0(0x30, b.write_dict([m.name for m in file.models]))

        for mi, model in enumerate(file.models):
            mo = m_arr + mi * 0x78
            b.buf[mo : mo + 4] = b"FMDL"
            b.patch_str(mo + 0x10, model.name)
            b.patch_str(mo + 0x18, "")
            b.set_sec0(mo + 0x20, _write_skeleton(b, model.skeleton))

            # FVTX array (0x60 bytes each)
            fvtx_offs = []
            if model.vertex_buffers:
                b.align(8)
                fvtx_arr = b.reserve(len(model.vertex_buffers) * 0x60)
                b.set_sec0(mo + 0x28, fvtx_arr)
                for vi, vb in enumerate(model.vertex_buffers):
                    vo = fvtx_arr + vi * 0x60
                    fvtx_offs.append(vo)
                    pool_rel, s_sizes, s_strides, a_layout = enc_vbs[mi][vi]
                    b.buf[vo : vo + 4] = b"FVTX"
                    base = vo + 0x10
                    b.align(8)
                    a_arr = b.reserve(len(a_layout) * 16)
                    b.set_sec0(base, a_arr)
                    b.set_sec0(base + 8, b.write_dict([x[0] for x in a_layout]))
                    for ai, (aname, afmt, aoff, bidx) in enumerate(a_layout):
                        ao = a_arr + ai * 16
                        b.patch_str(ao, aname)
                        b.buf[ao + 8] = (afmt >> 8) & 0xFF
                        b.buf[ao + 9] = afmt & 0xFF
                        struct.pack_into("<HH", b.buf, ao + 12, aoff, bidx)
                    if has_gpu:
                        mem_pool_sites.append(base + 16)
                    # Scratch the game fills in: a 0x48 byte buffer object and a pointer per buffer.
                    b.align(8)
                    b.set_sec0(base + 24, b.reserve(len(s_sizes) * 0x48))
                    b.set_sec0(base + 32, b.reserve(len(s_sizes) * 8))
                    b.align(8)
                    sz_arr = b.reserve(len(s_sizes) * 16)
                    b.set_sec0(base + 40, sz_arr)
                    for si, sz in enumerate(s_sizes):
                        struct.pack_into("<I", b.buf, sz_arr + si * 16, sz)
                    b.align(8)
                    st_arr = b.reserve(len(s_strides) * 16)
                    b.set_sec0(base + 48, st_arr)
                    for si, st in enumerate(s_strides):
                        struct.pack_into("<I", b.buf, st_arr + si * 16, st)
                    struct.pack_into("<IBBHIHH", b.buf, base + 64, pool_rel, len(a_layout), len(s_sizes), vi, vb.vertex_count, vb.skin_count, 8)

            # FSHP array (0x70 bytes each)
            if model.shapes:
                b.align(8)
                fshp_arr = b.reserve(len(model.shapes) * 0x70)
                b.set_sec0(mo + 0x30, fshp_arr)
                b.set_sec0(mo + 0x38, b.write_dict([s.name for s in model.shapes]))
                for si, shp in enumerate(model.shapes):
                    so = fshp_arr + si * 0x70
                    lods_info, ctr, ext, rad = enc_shps[mi][si]
                    b.buf[so : so + 4] = b"FSHP"
                    base = so + 0x10
                    b.patch_str(base, shp.name)
                    if shp.vertex_buffer_index < len(fvtx_offs):
                        b.set_sec0(base + 8, fvtx_offs[shp.vertex_buffer_index])
                    # Mesh array (56 bytes each)
                    b.align(8)
                    mesh_arr = b.reserve(len(lods_info) * 56)
                    b.set_sec0(base + 16, mesh_arr)
                    for li, (foff, blen, prim, ifmt, icnt) in enumerate(lods_info):
                        mmo = mesh_arr + li * 56
                        b.align(8)
                        sub_off = b.reserve(8)
                        struct.pack_into("<II", b.buf, sub_off, 0, icnt)
                        b.set_sec0(mmo, sub_off)
                        if has_gpu:
                            mem_pool_sites.append(mmo + 8)
                        b.align(8)
                        b.set_sec0(mmo + 16, b.reserve(0x48))
                        b.align(8)
                        sz_off = b.reserve(16)
                        struct.pack_into("<I", b.buf, sz_off, blen)
                        b.set_sec0(mmo + 24, sz_off)
                        struct.pack_into("<5IHH", b.buf, mmo + 32, foff, prim, ifmt, icnt, 0, 1, 0)
                    if shp.skin_bone_indices:
                        b.align(8)
                        sl_off = b.pos()
                        for sb in shp.skin_bone_indices:
                            b.buf.extend(struct.pack("<H", sb))
                        b.set_sec0(base + 24, sl_off)
                    b.align(8)
                    bb_off = b.pos()
                    for _ in range(len(lods_info) * 2):  # each LOD's submesh, then its total
                        b.buf.extend(struct.pack("<6f", *ctr, *ext))
                    b.set_sec0(base + 48, bb_off)
                    b.align(4)
                    rad_off = b.pos()
                    b.buf.extend(struct.pack("<f", rad) * max(1, len(lods_info)))
                    b.set_sec0(base + 56, rad_off)
                    struct.pack_into(
                        "<I5HBBBB",
                        b.buf,
                        base + 72,
                        2,
                        si,
                        shp.material_index,
                        shp.bone_index,
                        shp.vertex_buffer_index,
                        len(shp.skin_bone_indices),
                        shp.skin_count,
                        len(lods_info),
                        0,
                        0,
                    )

            # FMAT array (0xB8 bytes each)
            if model.materials:
                b.align(8)
                fmat_arr = b.reserve(len(model.materials) * 0xB8)
                b.set_sec0(mo + 0x40, fmat_arr)
                b.set_sec0(mo + 0x48, b.write_dict([m.name for m in model.materials]))
                for mti, mat in enumerate(model.materials):
                    _write_material(b, mat, fmat_arr + mti * 0xB8, mti)

            total_verts = sum(vb.vertex_count for vb in model.vertex_buffers)
            struct.pack_into("<HHHHI", b.buf, mo + 0x68, len(model.vertex_buffers), len(model.shapes), len(model.materials), 0, total_verts)

    # ---- FSKA Skeletal Anims (0x60 bytes each) ----
    if file.skeletal_anims:
        b.align(8)
        s_arr = b.reserve(len(file.skeletal_anims) * 0x60)
        b.set_sec0(0x38, s_arr)
        b.set_sec0(0x40, b.write_dict([a.name for a in file.skeletal_anims]))
        for ai, anim in enumerate(file.skeletal_anims):
            _write_skeletal_anim(b, anim, s_arr + ai * 0x60)

    # ---- FMAA Material Anims (0x78 bytes each) ----
    if file.material_anims:
        b.align(8)
        ma_arr = b.reserve(len(file.material_anims) * 0x78)
        b.set_sec0(0x48, ma_arr)
        b.set_sec0(0x50, b.write_dict([a.name for a in file.material_anims]))
        for ai, anim in enumerate(file.material_anims):
            _write_material_anim(b, anim, ma_arr + ai * 0x78)

    # ---- FBVS Bone Vis Anims (0x68 bytes each) ----
    if file.bone_vis_anims:
        b.align(8)
        bv_arr = b.reserve(len(file.bone_vis_anims) * 0x68)
        b.set_sec0(0x58, bv_arr)
        b.set_sec0(0x60, b.write_dict([a.name for a in file.bone_vis_anims]))
        for ai, anim in enumerate(file.bone_vis_anims):
            _write_bone_vis_anim(b, anim, bv_arr + ai * 0x68)

    # ---- BufferInfo & External File Headers ----
    buf_info_pos = None
    if has_gpu:
        b.align(8)
        buf_info_pos = b.reserve(0x20)
        struct.pack_into("<I", b.buf, buf_info_pos, 0x22)
        b.set_sec0(0x90, buf_info_pos)

    ext_entry_offs = []
    if all_externals:
        b.align(8)
        e_arr = b.reserve(len(all_externals) * 16)
        b.set_sec0(0x98, e_arr)
        b.set_sec0(0xA0, b.write_dict([e[0] for e in all_externals]))
        for i, (_, edata) in enumerate(all_externals):
            eo = e_arr + i * 16
            struct.pack_into("<Q", b.buf, eo + 8, len(edata))
            ext_entry_offs.append(eo)

    # ---- `_STR` String Table ----
    b.align(8)
    str_blk = b.pos()
    b.set_sec0(0xB0, str_blk + 20)
    b.buf.extend(b"_STR")
    b.buf.extend(struct.pack("<IQI", 0, 0, len(b.strings) - 1))  # the empty string is not counted
    str_offs = []
    for s in b.strings:
        b.align(2)
        str_offs.append(b.pos())
        sb = s.encode("utf-8")
        b.buf.extend(struct.pack("<H", len(sb)) + sb + b"\x00")
    struct.pack_into("<I", b.buf, 0xB8, b.pos() - (str_blk + 20))
    b.align(8)
    struct.pack_into("<Q", b.buf, str_blk + 8, b.pos() - str_blk)
    fname_idx = b.intern(file.name)
    struct.pack_into("<I", b.buf, 0x10, str_offs[fname_idx] + 2)
    for site, sidx in b.str_fixups:
        struct.pack_into("<Q", b.buf, site, str_offs[sidx])

    sec0_size = b.pos()
    rlt_secs: List[Tuple[int, int, List[int]]] = [(0, sec0_size, b.sec0_ptrs)]

    if has_gpu:
        b.align(0x1000)
        sec1_start = b.pos()
        b.buf.extend(index_pool)
        sec1_size = len(index_pool)
        sec2_start = b.pos()
        b.buf.extend(vertex_pool)
        b.align(0x1000)
        sec2_size = b.pos() - sec2_start
        total_gpu = b.pos() - sec1_start
        struct.pack_into("<IQ", b.buf, buf_info_pos + 4, total_gpu, sec1_start)
        b.sec1_ptrs.append(buf_info_pos + 8)

        sec3_start = b.reserve(0x120)
        struct.pack_into("<Q", b.buf, 0x88, sec3_start)
        b.sec3_ptrs.append(0x88)
        for site in mem_pool_sites:
            struct.pack_into("<Q", b.buf, site, sec3_start)
            b.sec3_ptrs.append(site)

        rlt_secs.append((sec1_start, sec1_size, b.sec1_ptrs))
        rlt_secs.append((sec2_start, sec2_size, []))
        rlt_secs.append((sec3_start, 0x120, b.sec3_ptrs))

    if all_externals:
        b.align(0x1000)
        sec4_start = b.pos()
        for i, (_, edata) in enumerate(all_externals):
            b.align(0x1000)
            fstart = b.pos()
            b.buf.extend(edata)
            struct.pack_into("<Q", b.buf, ext_entry_offs[i], fstart)
            b.sec4_ptrs.append(ext_entry_offs[i])
        b.align(0x1000)
        rlt_secs.append((sec4_start, b.pos() - sec4_start, b.sec4_ptrs))

    b.align(8)
    rlt_off = b.pos()
    struct.pack_into("<I", b.buf, 0x18, rlt_off)
    write_rlt(b.buf, rlt_off, rlt_secs)
    struct.pack_into("<I", b.buf, 0x1C, b.pos())
    return bytes(b.buf)


def _write_skeleton(b: _Builder, skel: Skeleton) -> int:
    b.align(8)
    start = b.reserve(0x58)
    b.buf[start : start + 4] = b"FSKL"
    b.set_sec0(start + 0x10, b.write_dict([bn.name for bn in skel.bones]))

    # Bone array (EXACT 0x60 bytes each in Switch v8!)
    if skel.bones:
        b.align(8)
        arr_off = b.pos()
        b.set_sec0(start + 0x18, arr_off)
        for i, bn in enumerate(skel.bones):
            bo = b.reserve(0x60)
            b.patch_str(bo, bn.name)
            fo = bo + 0x28
            flags = bn.flags | 1 if bn.visible else (bn.flags & ~1)
            if bn.rotation[0] == "Euler":
                flags = (flags & ~(0b0111 << 12)) | (1 << 12)
                r4 = [bn.rotation[1][0], bn.rotation[1][1], bn.rotation[1][2], 1.0]
            else:
                flags &= ~(0b0111 << 12)
                r4 = list(bn.rotation[1][:4])
            struct.pack_into(
                "<HhhhhHI10f",
                b.buf,
                fo,
                i,
                bn.parent if bn.parent is not None else -1,
                bn.smooth_matrix_index,
                bn.rigid_matrix_index,
                bn.billboard_index,
                0,
                flags,
                bn.scale[0], bn.scale[1], bn.scale[2],
                r4[0], r4[1], r4[2], r4[3],
                bn.translation[0], bn.translation[1], bn.translation[2],
            )

    palette = list(skel.smooth_bones) + list(skel.rigid_bones)
    if palette:
        b.align(8)
        pal_off = b.pos()
        b.set_sec0(start + 0x20, pal_off)
        for bi in palette:
            b.buf.extend(struct.pack("<H", bi))

    if skel.smooth_bones:
        if any(skel.bones[bi].inverse_bind is None for bi in skel.smooth_bones if bi < len(skel.bones)):
            recompute_inverse_bind(skel)
        b.align(8)
        inv_off = b.pos()
        b.set_sec0(start + 0x28, inv_off)
        for bi in skel.smooth_bones:
            m = skel.bones[bi].inverse_bind if bi < len(skel.bones) and skel.bones[bi].inverse_bind else [
                [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]
            ]
            b.buf.extend(struct.pack("<12f", *m[0][:4], *m[1][:4], *m[2][:4]))

    struct.pack_into("<IHHH", b.buf, start + 0x48, skel.flags, len(skel.bones), len(skel.smooth_bones), len(skel.rigid_bones))
    return start


def _write_material(b: _Builder, mat: Material, mo: int, mti: int) -> None:
    b.buf[mo : mo + 4] = b"FMAT"
    base = mo + 0x10
    b.patch_str(base, mat.name)

    # RenderInfos
    if mat.render_infos:
        b.align(8)
        ri_arr = b.reserve(len(mat.render_infos) * 24)
        b.set_sec0(base + 8, ri_arr)
        b.set_sec0(base + 16, b.write_dict([ri["name"] for ri in mat.render_infos]))
        for i, ri in enumerate(mat.render_infos):
            ro = ri_arr + i * 24
            b.patch_str(ro, ri["name"])
            val = ri["value"]
            b.align(8)
            voff = b.pos()
            if "Int" in val:
                vs = val["Int"]
                for x in vs:
                    b.buf.extend(struct.pack("<i", int(x)))
                rtype, cnt = 0, len(vs)
            elif "Float" in val:
                vs = val["Float"]
                for x in vs:
                    b.buf.extend(struct.pack("<f", float(x)))
                rtype, cnt = 1, len(vs)
            else:
                vs = val.get("String", [])
                for s in vs:
                    b.write_str_ptr(str(s))
                rtype, cnt = 2, len(vs)
            b.set_sec0(ro + 8, voff)
            struct.pack_into("<HB", b.buf, ro + 16, cnt, rtype)

    # ShaderAssign
    if mat.shader_assign:
        sa = mat.shader_assign
        b.align(8)
        sa_off = b.reserve(0x48)
        b.set_sec0(base + 24, sa_off)
        b.patch_str(sa_off, sa.get("archive", "Wii_UBER"))
        b.patch_str(sa_off + 8, sa.get("model", ""))
        for idx, (k, po_v, po_d) in enumerate((("attributes", 16, 24), ("samplers", 32, 40), ("options", 48, 56))):
            pairs = sa.get(k, [])
            if pairs:
                b.align(8)
                va = b.pos()
                for _, v in pairs:
                    b.write_str_ptr(str(v))
                b.set_sec0(sa_off + po_v, va)
                b.set_sec0(sa_off + po_d, b.write_dict([str(x[0]) for x in pairs]))
        struct.pack_into("<IBBH", b.buf, sa_off + 64, int(sa.get("revision", 0)), len(sa.get("attributes", [])),
                         len(sa.get("samplers", [])), len(sa.get("options", [])))

    # Texture Refs & Samplers
    if mat.texture_refs:
        b.align(8)
        ta = b.pos()
        for t in mat.texture_refs:
            b.write_str_ptr(t)
        b.set_sec0(base + 40, ta)
        b.align(8)
        b.set_sec0(base + 32, b.reserve(len(mat.texture_refs) * 8))

    if mat.samplers:
        b.align(8)
        b.set_sec0(base + 48, b.reserve(len(mat.samplers) * 0x78))  # scratch the game fills in
        b.align(8)
        sa_arr = b.reserve(len(mat.samplers) * 32)
        b.set_sec0(base + 56, sa_arr)
        b.set_sec0(base + 64, b.write_dict([s["name"] for s in mat.samplers]))
        for i, s in enumerate(mat.samplers):
            so = sa_arr + i * 32
            b.buf[so] = WRAP_TO_RAW.get(s.get("wrap_u", "Repeat"), 0)
            b.buf[so + 1] = WRAP_TO_RAW.get(s.get("wrap_v", "Repeat"), 0)
            b.buf[so + 2] = WRAP_TO_RAW.get(s.get("wrap_w", "Repeat"), 0)
            filt = int(s.get("filter_bits", 0x2A))
            if s.get("mip_linear", True) != ((filt & 3) == 2):
                filt = (filt & ~3) | (2 if s.get("mip_linear", True) else 1)
            if s.get("filter_linear", True) != (((filt >> 2) & 3) != 1):
                filt = (filt & 3) | (0x28 if s.get("filter_linear", True) else 0x14)
            struct.pack_into("<BBBHfff", b.buf, so + 3, int(s.get("compare", 0)), int(s.get("border", 0)),
                             max(1, int(s.get("max_anisotropy", 1))), filt, float(s.get("min_lod", 0.0)),
                             float(s.get("max_lod", 13.0)), float(s.get("lod_bias", 0.0)))

    # Shader Params
    param_data_size = 0
    if mat.params:
        # Pack parameter data block
        pblock = bytearray()
        offsets = []
        sizes = []
        for p in mat.params:
            raw_v = _encode_param_val(p)
            doff = int(p.get("data_offset", len(pblock)))
            need = doff + len(raw_v)
            if need > len(pblock):
                pblock.extend(b"\x00" * (need - len(pblock)))
            pblock[doff : doff + len(raw_v)] = raw_v
            offsets.append(doff)
            sizes.append(len(raw_v))
        param_data_size = len(pblock)

        b.align(8)
        pa_arr = b.reserve(len(mat.params) * 32)
        b.set_sec0(base + 72, pa_arr)
        b.set_sec0(base + 80, b.write_dict([p["name"] for p in mat.params]))
        for i, p in enumerate(mat.params):
            po = pa_arr + i * 32
            b.patch_str(po + 8, p["name"])
            ptype = int(p.get("param_type_id", 12))
            struct.pack_into("<BBH", b.buf, po + 16, ptype, sizes[i], offsets[i])
            struct.pack_into("<IHH", b.buf, po + 20, 0xFFFFFFFF, int(p.get("depend_index", i)), int(p.get("depended_index", i)))
        b.align(8)
        pd_off = b.pos()
        b.buf.extend(pblock)
        b.set_sec0(base + 88, pd_off)

    if mat.params:
        b.align(8)
        b.set_sec0(base + 112, b.reserve(align_up(len(mat.params), 8) // 8))  # volatile flags
    for at, n in ((128, len(mat.texture_refs)), (136, len(mat.samplers))):  # descriptor slots, unassigned
        if n:
            b.align(8)
            b.set_sec0(base + at, b.pos())
            b.buf.extend(b"\xff" * (n * 8))
    if mat.user_data:
        _write_user_data(b, mat.user_data, base + 96, base + 104)

    struct.pack_into("<IHHBBHHHHH", b.buf, base + 144, 1 if mat.visible else 0, mti, len(mat.render_infos),
                     len(mat.texture_refs), len(mat.samplers), len(mat.params), 0, param_data_size, 0, len(mat.user_data))


def _write_user_data(b: _Builder, items: List[dict], arr_at: int, dic_at: int) -> None:
    b.align(8)
    arr = b.reserve(len(items) * 0x40)
    b.set_sec0(arr_at, arr)
    b.set_sec0(dic_at, b.write_dict([u["name"] for u in items]))
    for i, u in enumerate(items):
        uo = arr + i * 0x40
        b.patch_str(uo, u["name"])
        b.align(8)
        if u["value"]:
            b.set_sec0(uo + 8, b.pos())
        if u["kind"] in (2, 3):
            for t in u["value"]:
                b.write_str_ptr(t)
        else:
            b.buf.extend(bytes(u["value"]))
        struct.pack_into("<IB", b.buf, uo + 16, u["count"], u["kind"])


def _encode_param_val(p: dict) -> bytes:
    val = p.get("value", {})
    if "Bool" in val:
        return b"".join(struct.pack("<I", 1 if x else 0) for x in val["Bool"])
    if "Int" in val:
        return b"".join(struct.pack("<i", int(x)) for x in val["Int"])
    if "UInt" in val:
        return b"".join(struct.pack("<I", int(x)) for x in val["UInt"])
    if "Float" in val:
        return b"".join(struct.pack("<f", float(x)) for x in val["Float"])
    if "RawU32" in val:
        return b"".join(struct.pack("<I", int(x)) for x in val["RawU32"])
    if "RawBytes" in val:
        return bytes(val["RawBytes"])
    return struct.pack("<f", 0.0)


SCALE_MODES = {"None": 0, "Standard": 1, "Maya": 2, "Softimage": 3}
_CURVE_BITS = {0x04: 6, 0x08: 7, 0x0C: 8, 0x20: 9, 0x24: 10, 0x28: 11, 0x2C: 12, 0x10: 13, 0x14: 14, 0x18: 15}


def pack_bone_anim_info(buf, bo: int, scale, rotation, translation, targets, ssc: bool, begin_curve: int) -> None:
    """Fills a BoneAnim's flags and index fields. The game finds base values and curves through
    these, not by scanning, so zeros here make it read the scale as the translation."""
    flags = 1 << 23 if ssc else 0
    for bit, present in ((3, scale), (4, rotation), (5, translation)):
        if present is not None:
            flags |= 1 << bit
    for t in targets:
        if t in _CURVE_BITS:
            flags |= 1 << _CURVE_BITS[t]
    if scale is not None and not flags & 0x1C0 and scale[0] == scale[1] == scale[2]:
        flags |= 3 << 24 if scale[0] == 1.0 else 1 << 24
    if rotation is not None and not flags & 0x1E00 and not any(rotation[:3]):
        flags |= 1 << 26
    if translation is not None and not flags & 0xE000 and not any(translation[:3]):
        flags |= 1 << 27
    begin_t = (3 if scale is not None else 0) + (4 if rotation is not None else 0)
    struct.pack_into("<IBBBBii", buf, bo + 24, flags, 3, 6, len(targets), begin_t, begin_curve, 0)


def _write_skeletal_anim(b: _Builder, anim: SkeletalAnim, so: int) -> None:
    b.buf[so : so + 4] = b"FSKA"
    base = so + 0x10
    b.patch_str(base, anim.name)
    b.patch_str(base + 8, "")

    total_curves = sum(len(ba.curves) for ba in anim.bones)
    if anim.bones:
        b.align(8)
        bind = b.reserve(len(anim.bones) * 2)
        b.buf[bind:] = b"\xff" * (len(anim.bones) * 2)
        b.set_sec0(base + 24, bind)
        b.align(8)
        ba_arr = b.reserve(len(anim.bones) * 0x28)
        begin_curve = 0
        b.set_sec0(base + 32, ba_arr)
        for i, ba in enumerate(anim.bones):
            bo = ba_arr + i * 0x28
            b.patch_str(bo, ba.name)
            base_bytes = bytearray()
            rot = None
            if ba.base_scale is not None:
                base_bytes.extend(struct.pack("<3f", *ba.base_scale[:3]))
            if ba.base_rotation is not None:
                rot = (list(ba.base_rotation) + [0.0] * 4)[:4]
                if anim.rotation_mode == "Euler":
                    rot[3] = 1.0
                base_bytes.extend(struct.pack("<4f", *rot))
            if ba.base_translation is not None:
                base_bytes.extend(struct.pack("<3f", *ba.base_translation[:3]))
            if base_bytes:
                b.align(4)
                bd_off = b.pos()
                b.buf.extend(base_bytes)
                b.set_sec0(bo + 16, bd_off)
            if ba.curves:
                b.align(8)
                c_arr = b.reserve(len(ba.curves) * 0x30)
                b.set_sec0(bo + 8, c_arr)
                for ci, c in enumerate(ba.curves):
                    _write_curve(b, c, c_arr + ci * 0x30)
            pack_bone_anim_info(b.buf, bo, ba.base_scale, rot, ba.base_translation,
                                [c.target_offset for c in ba.curves], ba.segment_scale_compensate, begin_curve)
            begin_curve += len(ba.curves)

    flags = (4 if anim.looping else 0) | (SCALE_MODES.get(anim.scale_mode, 2) << 8) | ((1 << 12) if anim.rotation_mode == "Euler" else 0)
    struct.pack_into("<IIIIH", b.buf, base + 56, flags, anim.frame_count, total_curves, total_curves * (anim.frame_count + 8) * 4, len(anim.bones))


def _write_material_anim(b: _Builder, anim: MaterialAnim, mo: int) -> None:
    b.buf[mo : mo + 4] = b"FMAA"
    b.patch_str(mo + 0x10, anim.name)
    b.patch_str(mo + 0x18, "")
    n_curves = n_params = n_patterns = 0
    if anim.entries:
        b.align(8)
        bind = b.reserve(len(anim.entries) * 2)
        b.buf[bind:] = b"\xff" * (len(anim.entries) * 2)
        b.set_sec0(mo + 0x28, bind)
        b.align(8)
        m_arr = b.reserve(len(anim.entries) * 0x40)
        b.set_sec0(mo + 0x30, m_arr)
        for i, ent in enumerate(anim.entries):
            eo = m_arr + i * 0x40
            b.patch_str(eo, ent["material_name"])
            curves, consts = ent.get("curves", []), ent.get("constants", [])
            params, patterns = ent.get("params", []), ent.get("patterns", [])
            idx = ent.get("indices", [0xFFFF] * 5)
            vc = ent.get("visibility_curve")
            if vc is not None:
                curves, idx = [vc], [0xFFFF, 0xFFFF, 0, 0xFFFF, 0xFFFF]
            elif "visibility_base" in ent:
                consts, idx = [(0, int(ent["visibility_base"]))], [0xFFFF, 0xFFFF, 0xFFFF, 0, 0]
            for field_at, infos in ((0x08, params), (0x10, patterns)):
                if infos:
                    b.align(8)
                    b.set_sec0(eo + field_at, b.pos())
                    for nm, raw in infos:
                        b.write_str_ptr(nm)
                        b.buf.extend(raw)
            if curves:
                b.align(8)
                c_arr = b.reserve(len(curves) * 0x30)
                b.set_sec0(eo + 0x18, c_arr)
                for k, c in enumerate(curves):
                    _write_curve(b, c, c_arr + k * 0x30)
            if consts:
                b.align(8)
                b.set_sec0(eo + 0x20, b.pos())
                for o, v in consts:
                    b.buf.extend(struct.pack("<II", o, v))
            struct.pack_into("<9H", b.buf, eo + 0x28, *idx, len(params), len(patterns), len(consts), len(curves))
            n_curves += len(curves)
            n_params += len(params)
            n_patterns += len(patterns)
    if anim.texture_names:
        n = len(anim.texture_names)
        b.align(8)
        b.set_sec0(mo + 0x38, b.reserve(n * 8))  # texture views, filled in by the game
        b.set_sec0(mo + 0x40, b.pos())
        for t in anim.texture_names:
            b.write_str_ptr(t)
        bind = b.reserve(n * 8)
        b.buf[bind:] = b"\xff" * (n * 8)
        b.set_sec0(mo + 0x58, bind)
    baked = max(n_curves * (anim.frame_count + 8) * 4, 32)
    struct.pack_into("<IHHIIHHHH", b.buf, mo + 0x60, 4 if anim.looping else 0, len(anim.entries), n_curves,
                     anim.frame_count, baked, n_params, n_patterns, 0, len(anim.texture_names))


def _write_bone_vis_anim(b: _Builder, anim: BoneVisAnim, vo: int) -> None:
    b.buf[vo : vo + 4] = b"FBVS"
    b.patch_str(vo + 0x10, anim.name)
    b.patch_str(vo + 0x18, "")
    if anim.bone_names:
        b.align(8)
        bind = b.reserve(len(anim.bone_names) * 2)
        b.buf[bind:] = b"\xff" * (len(anim.bone_names) * 2)
        b.set_sec0(vo + 0x28, bind)
    if anim.curves:
        b.align(8)
        c_arr = b.reserve(len(anim.curves) * 0x30)
        b.set_sec0(vo + 0x30, c_arr)
        for i, c in enumerate(anim.curves):
            _write_curve(b, c, c_arr + i * 0x30)
    if anim.base_values:
        b.align(4)
        bv_off = b.pos()
        n_words = max(1, (len(anim.base_values) + 31) // 32)
        words = [0] * n_words
        for i, v in enumerate(anim.base_values):
            if v:
                words[i >> 5] |= 1 << (i & 31)
        for w in words:
            b.buf.extend(struct.pack("<I", w))
        b.set_sec0(vo + 0x38, bv_off)
    if anim.bone_names:
        b.align(8)
        n_arr = b.pos()
        for bn in anim.bone_names:
            b.write_str_ptr(bn)
        b.set_sec0(vo + 0x40, n_arr)
    flags = 4 if anim.looping else 0
    struct.pack_into("<HHIHH", b.buf, vo + 0x58, flags, 0, anim.frame_count, len(anim.bone_names), len(anim.curves))
