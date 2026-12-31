"""Pure-Python + NumPy Nintendo Switch BNTX texture container reader & writer.

Supports Tegra X1 block-linear deswizzle/swizzle, BC1/BC3/BC4/BC5/RGBA8 decode,
and BC3/RGBA8 encode with full BNTX/NX/BRTI/BRTD/_DIC/_RLT binary serialization.
"""

import struct
from typing import List, Optional, Tuple

import numpy as np

from .patricia import build_res_dic
from .sarc import align_up


# ---- Tegra X1 Block-Linear Swizzle / Deswizzle (vectorized with NumPy) ----

def block_height_mip0(height_in_blocks: int) -> int:
    bh = 16
    while bh > 1 and (bh // 2) * 8 >= height_in_blocks:
        bh //= 2
    return bh


def _tegra_gob_offsets(width_bytes: int, height_rows: int, block_height: int) -> Tuple[np.ndarray, int]:
    """Computes swizzled byte offset for every (row, byte_col) in a 2D surface."""
    bh = max(1, block_height)
    gobs_per_row = (width_bytes + 63) // 64
    blocks_y = (height_rows + bh * 8 - 1) // (bh * 8)
    total_size = blocks_y * gobs_per_row * bh * 512

    y = np.arange(height_rows, dtype=np.int64)[:, None]
    x = np.arange(width_bytes, dtype=np.int64)[None, :]

    gob_y = y >> 3
    gob_x = x >> 6
    block_y = gob_y // bh
    in_block_gob = gob_y % bh

    base = (block_y * gobs_per_row + gob_x) * (bh * 512) + in_block_gob * 512
    in_gob = (
        ((x & 0x3F) >> 5) * 256
        + ((y & 7) >> 1) * 64
        + ((x & 0x1F) >> 4) * 32
        + (y & 1) * 16
        + (x & 0x0F)
    )
    return base + in_gob, total_size


def deswizzle_block_linear(data: bytes, width_blocks: int, height_blocks: int, bpp: int, block_height: int) -> bytes:
    width_bytes = width_blocks * bpp
    offsets, needed = _tegra_gob_offsets(width_bytes, height_blocks, block_height)
    src = np.frombuffer(data, dtype=np.uint8)
    if src.size < needed:
        padded = np.zeros(needed, dtype=np.uint8)
        padded[: src.size] = src
        src = padded
    return src[offsets].tobytes()


def swizzle_block_linear(linear: bytes, width_blocks: int, height_blocks: int, bpp: int, block_height: int) -> bytes:
    width_bytes = width_blocks * bpp
    offsets, total_size = _tegra_gob_offsets(width_bytes, height_blocks, block_height)
    dst = np.zeros(total_size, dtype=np.uint8)
    src = np.frombuffer(linear, dtype=np.uint8).reshape(height_blocks, width_bytes)
    dst[offsets] = src
    return dst.tobytes()


# ---- Fast Vectorized BC1 / BC3 / BC4 / BC5 / RGBA8 Decoders & BC3 Encoder ----

def _decode_rgb565(c: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    r = ((c >> 11) & 0x1F).astype(np.int32)
    g = ((c >> 5) & 0x3F).astype(np.int32)
    b = (c & 0x1F).astype(np.int32)
    r = (r << 3) | (r >> 2)
    g = (g << 2) | (g >> 4)
    b = (b << 3) | (b >> 2)
    return r, g, b


def _decode_bc1_blocks(blocks: np.ndarray, has_1bit_alpha: bool) -> np.ndarray:
    """blocks: (N, 8) uint8 -> returns (N, 4, 4, 4) uint8 RGBA."""
    c0 = blocks[:, 0].astype(np.uint16) | (blocks[:, 1].astype(np.uint16) << 8)
    c1 = blocks[:, 2].astype(np.uint16) | (blocks[:, 3].astype(np.uint16) << 8)
    r0, g0, b0 = _decode_rgb565(c0)
    r1, g1, b1 = _decode_rgb565(c1)

    n = blocks.shape[0]
    pal = np.zeros((n, 4, 4), dtype=np.uint8)
    pal[:, 0, 0], pal[:, 0, 1], pal[:, 0, 2], pal[:, 0, 3] = r0, g0, b0, 255
    pal[:, 1, 0], pal[:, 1, 1], pal[:, 1, 2], pal[:, 1, 3] = r1, g1, b1, 255

    opaque = (c0 > c1) if has_1bit_alpha else np.ones(n, dtype=bool)
    pal[:, 2, 0] = np.where(opaque, (2 * r0 + r1 + 1) // 3, (r0 + r1) // 2)
    pal[:, 2, 1] = np.where(opaque, (2 * g0 + g1 + 1) // 3, (g0 + g1) // 2)
    pal[:, 2, 2] = np.where(opaque, (2 * b0 + b1 + 1) // 3, (b0 + b1) // 2)
    pal[:, 2, 3] = 255

    pal[:, 3, 0] = np.where(opaque, (r0 + 2 * r1 + 1) // 3, 0)
    pal[:, 3, 1] = np.where(opaque, (g0 + 2 * g1 + 1) // 3, 0)
    pal[:, 3, 2] = np.where(opaque, (b0 + 2 * b1 + 1) // 3, 0)
    pal[:, 3, 3] = np.where(opaque, 255, 0)

    idx_bits = (
        blocks[:, 4].astype(np.uint32)
        | (blocks[:, 5].astype(np.uint32) << 8)
        | (blocks[:, 6].astype(np.uint32) << 16)
        | (blocks[:, 7].astype(np.uint32) << 24)
    )
    shifts = np.arange(0, 32, 2, dtype=np.uint32)[None, :]
    idxs = ((idx_bits[:, None] >> shifts) & 3).astype(np.intp)
    rows = np.arange(n, dtype=np.intp)[:, None]
    out = pal[rows, idxs]  # (N, 16, 4)
    return out.reshape(n, 4, 4, 4)


def _decode_bc4_blocks(blocks: np.ndarray) -> np.ndarray:
    """blocks: (N, 8) uint8 -> returns (N, 4, 4) uint8."""
    n = blocks.shape[0]
    a0 = blocks[:, 0].astype(np.int32)
    a1 = blocks[:, 1].astype(np.int32)
    pal = np.zeros((n, 8), dtype=np.uint8)
    pal[:, 0] = a0
    pal[:, 1] = a1
    gt = a0 > a1
    pal[:, 2] = np.where(gt, (6 * a0 + 1 * a1) // 7, (4 * a0 + 1 * a1) // 5)
    pal[:, 3] = np.where(gt, (5 * a0 + 2 * a1) // 7, (3 * a0 + 2 * a1) // 5)
    pal[:, 4] = np.where(gt, (4 * a0 + 3 * a1) // 7, (2 * a0 + 3 * a1) // 5)
    pal[:, 5] = np.where(gt, (3 * a0 + 4 * a1) // 7, (1 * a0 + 4 * a1) // 5)
    pal[:, 6] = np.where(gt, (2 * a0 + 5 * a1) // 7, 0)
    pal[:, 7] = np.where(gt, (1 * a0 + 6 * a1) // 7, 255)

    bits = np.zeros(n, dtype=np.uint64)
    for k in range(6):
        bits |= blocks[:, 2 + k].astype(np.uint64) << np.uint64(8 * k)
    shifts = np.arange(0, 48, 3, dtype=np.uint64)[None, :]
    idxs = ((bits[:, None] >> shifts) & np.uint64(7)).astype(np.intp)
    rows = np.arange(n, dtype=np.intp)[:, None]
    return pal[rows, idxs].reshape(n, 4, 4)


def decode_surface_rgba8(linear: bytes, width: int, height: int, fmt_raw: int) -> np.ndarray:
    """Returns (H, W, 4) uint8 RGBA image."""
    fmt_type = (fmt_raw >> 8) & 0xFF
    bw = max(1, (width + 3) // 4)
    bh = max(1, (height + 3) // 4)

    if fmt_type == 0x0B:  # RGBA8
        arr = np.frombuffer(linear[: width * height * 4], dtype=np.uint8)
        if arr.size < width * height * 4:
            p = np.zeros(width * height * 4, dtype=np.uint8)
            p[: arr.size] = arr
            arr = p
        return arr.reshape(height, width, 4).copy()

    if fmt_type == 0x1A:  # BC1
        raw = np.frombuffer(linear[: bw * bh * 8], dtype=np.uint8).reshape(bw * bh, 8)
        rgba = _decode_bc1_blocks(raw, True).reshape(bh, bw, 4, 4, 4)
        return rgba.transpose(0, 2, 1, 3, 4).reshape(bh * 4, bw * 4, 4)[:height, :width, :].copy()

    if fmt_type == 0x1C:  # BC3 (DXT5)
        raw = np.frombuffer(linear[: bw * bh * 16], dtype=np.uint8).reshape(bw * bh, 16)
        alpha = _decode_bc4_blocks(raw[:, :8])
        rgba = _decode_bc1_blocks(raw[:, 8:], False)
        rgba[:, :, :, 3] = alpha
        rgba = rgba.reshape(bh, bw, 4, 4, 4)
        return rgba.transpose(0, 2, 1, 3, 4).reshape(bh * 4, bw * 4, 4)[:height, :width, :].copy()

    if fmt_type == 0x1D:  # BC4
        raw = np.frombuffer(linear[: bw * bh * 8], dtype=np.uint8).reshape(bw * bh, 8)
        ch = _decode_bc4_blocks(raw).reshape(bh, bw, 4, 4).transpose(0, 2, 1, 3).reshape(bh * 4, bw * 4)[:height, :width]
        out = np.full((height, width, 4), 255, dtype=np.uint8)
        out[:, :, 0] = ch
        out[:, :, 1] = ch
        out[:, :, 2] = ch
        return out

    if fmt_type == 0x1E:  # BC5
        raw = np.frombuffer(linear[: bw * bh * 16], dtype=np.uint8).reshape(bw * bh, 16)
        r = _decode_bc4_blocks(raw[:, :8]).reshape(bh, bw, 4, 4).transpose(0, 2, 1, 3).reshape(bh * 4, bw * 4)[:height, :width]
        g = _decode_bc4_blocks(raw[:, 8:]).reshape(bh, bw, 4, 4).transpose(0, 2, 1, 3).reshape(bh * 4, bw * 4)[:height, :width]
        out = np.full((height, width, 4), 255, dtype=np.uint8)
        out[:, :, 0] = r
        out[:, :, 1] = g
        out[:, :, 2] = 255
        return out

    # Fallback placeholder (e.g. unsupported ASTC/BC7)
    return np.full((height, width, 4), 200, dtype=np.uint8)


def encode_bc3_linear(rgba: np.ndarray) -> bytes:
    """Fast vectorized BC3 (DXT5) encoder: (H, W, 4) uint8 -> linear BC3 bytes."""
    h, w, _ = rgba.shape
    bw = max(1, (w + 3) // 4)
    bh = max(1, (h + 3) // 4)
    pw, ph = bw * 4, bh * 4
    padded = np.zeros((ph, pw, 4), dtype=np.uint8)
    padded[:h, :w] = rgba
    if w < pw:
        padded[:h, w:] = rgba[:, w - 1 : w]
    if h < ph:
        padded[h:, :] = padded[h - 1 : h, :]

    blocks = padded.reshape(bh, 4, bw, 4, 4).transpose(0, 2, 1, 3, 4).reshape(bw * bh, 16, 4)
    n = blocks.shape[0]
    out = np.zeros((n, 16), dtype=np.uint8)

    # ---- Alpha block (8 bytes, 8-value interpolation) ----
    a = blocks[:, :, 3]  # (N, 16)
    a_max = a.max(axis=1).astype(np.int32)
    a_min = a.min(axis=1).astype(np.int32)
    # Ensure a0 > a1 when non-constant so 8-value ramp is used
    same = a_max == a_min
    a0 = a_max
    a1 = np.where(same, a_min, a_min)
    out[:, 0] = a0.astype(np.uint8)
    out[:, 1] = a1.astype(np.uint8)

    # Build 8-entry alpha palette per block: [a0, a1, (6a0+a1)/7, ..., (a0+6a1)/7]
    a_pal = np.stack([
        a0,
        a1,
        (6 * a0 + 1 * a1) // 7,
        (5 * a0 + 2 * a1) // 7,
        (4 * a0 + 3 * a1) // 7,
        (3 * a0 + 4 * a1) // 7,
        (2 * a0 + 5 * a1) // 7,
        (1 * a0 + 6 * a1) // 7,
    ], axis=1)  # (N, 8)
    a_diff = np.abs(a[:, :, None].astype(np.int32) - a_pal[:, None, :])  # (N, 16, 8)
    a_idx = np.argmin(a_diff, axis=2).astype(np.uint64)  # (N, 16)
    a_idx = np.where(same[:, None], np.uint64(0), a_idx)
    shifts = np.arange(0, 48, 3, dtype=np.uint64)[None, :]
    a_bits = np.bitwise_or.reduce(a_idx << shifts, axis=1)
    for k in range(6):
        out[:, 2 + k] = ((a_bits >> np.uint64(8 * k)) & np.uint64(0xFF)).astype(np.uint8)

    # ---- Color block (8 bytes, 4-value opaque BC1) ----
    rgb = blocks[:, :, :3].astype(np.int32)  # (N, 16, 3)
    cmin = rgb.min(axis=1)
    cmax = rgb.max(axis=1)
    # Slight inset improves visual quality
    inset = (cmax - cmin) >> 4
    cmax = np.clip(cmax - inset, 0, 255)
    cmin = np.clip(cmin + inset, 0, 255)

    def pack565(c):
        return ((c[:, 0] >> 3) << 11) | ((c[:, 1] >> 2) << 5) | (c[:, 2] >> 3)

    p0 = pack565(cmax).astype(np.uint16)
    p1 = pack565(cmin).astype(np.uint16)
    swap = p0 < p1
    p0_f = np.where(swap, p1, p0)
    p1_f = np.where(swap, p0, p1)

    r0, g0, b0 = _decode_rgb565(p0_f)
    r1, g1, b1 = _decode_rgb565(p1_f)
    c_pal = np.stack([
        np.stack([r0, g0, b0], axis=1),
        np.stack([r1, g1, b1], axis=1),
        np.stack([(2 * r0 + r1 + 1) // 3, (2 * g0 + g1 + 1) // 3, (2 * b0 + b1 + 1) // 3], axis=1),
        np.stack([(r0 + 2 * r1 + 1) // 3, (g0 + 2 * g1 + 1) // 3, (b0 + 2 * b1 + 1) // 3], axis=1),
    ], axis=1)  # (N, 4, 3)

    # Nearest color per pixel
    diff = rgb[:, :, None, :] - c_pal[:, None, :, :]  # (N, 16, 4, 3)
    dist2 = np.sum(diff * diff, axis=3)
    c_idx = np.argmin(dist2, axis=2).astype(np.uint32)  # (N, 16)
    c_idx = np.where((p0_f == p1_f)[:, None], np.uint32(0), c_idx)
    c_shifts = np.arange(0, 32, 2, dtype=np.uint32)[None, :]
    c_bits = np.bitwise_or.reduce(c_idx << c_shifts, axis=1)

    out[:, 8] = (p0_f & 0xFF).astype(np.uint8)
    out[:, 9] = (p0_f >> 8).astype(np.uint8)
    out[:, 10] = (p1_f & 0xFF).astype(np.uint8)
    out[:, 11] = (p1_f >> 8).astype(np.uint8)
    out[:, 12] = (c_bits & 0xFF).astype(np.uint8)
    out[:, 13] = ((c_bits >> 8) & 0xFF).astype(np.uint8)
    out[:, 14] = ((c_bits >> 16) & 0xFF).astype(np.uint8)
    out[:, 15] = ((c_bits >> 24) & 0xFF).astype(np.uint8)
    return out.tobytes()


def format_block_info(fmt_raw: int) -> Tuple[int, int, int]:
    """Returns (block_w, block_h, bytes_per_block)."""
    t = (fmt_raw >> 8) & 0xFF
    if t == 0x0B:
        return 1, 1, 4
    if t in (0x1A, 0x1D):
        return 4, 4, 8
    if t in (0x1B, 0x1C, 0x1E, 0x1F, 0x20):
        return 4, 4, 16
    return 4, 4, 16


# ---- Switch `_RLT` Relocation Table Writer (shared by BNTX and BFRES) ----

def write_rlt(buf: bytearray, rlt_off: int, sections: List[Tuple[int, int, List[int]]]) -> None:
    """Writes Nintendo Switch `_RLT` relocation table for `sections = [(pos, size, ptr_sites), ...]`."""
    entries: List[Tuple[int, int, int, int]] = []  # (first_pos, struct_cnt, offset_cnt, padding)
    sec_entry_ranges: List[Tuple[int, int]] = []

    for _pos, _sz, raw_sites in sections:
        sites = sorted(set(raw_sites))
        first_entry = len(entries)
        i = 0
        while i < len(sites):
            base = sites[i]
            # Group consecutive 8-byte pointers into a single entry (up to 255)
            cnt = 1
            while i + cnt < len(sites) and cnt < 255 and sites[i + cnt] == base + cnt * 8:
                cnt += 1
            entries.append((base, 1, cnt, 0))
            i += cnt
        sec_entry_ranges.append((first_entry, len(entries) - first_entry))

    while len(buf) < rlt_off:
        buf.append(0)
    buf.extend(b"_RLT")
    buf.extend(struct.pack("<III", rlt_off, len(sections), 0))
    for idx, (pos, size, _) in enumerate(sections):
        first_e, e_cnt = sec_entry_ranges[idx]
        buf.extend(struct.pack("<QIII", 0, pos, size, first_e))
        buf.extend(struct.pack("<I", e_cnt))
    for pos, sc, oc, pad in entries:
        buf.extend(struct.pack("<IHBB", pos, sc, oc, pad))


# ---- BNTX Container ----

class BntxTexture:
    def __init__(
        self,
        name: str,
        width: int,
        height: int,
        fmt_raw: int,
        raw_image_data: bytes,
        block_height_log2: int = 4,
        mip_offsets: Optional[List[int]] = None,
        channel_sources: Tuple[int, int, int, int] = (2, 3, 4, 5),
    ):
        self.name = name
        self.width = width
        self.height = height
        self.fmt_raw = fmt_raw
        self.raw_image_data = raw_image_data
        self.block_height_log2 = block_height_log2
        self.mip_offsets = mip_offsets or [0]
        self.channel_sources = channel_sources

    def decode_rgba8(self) -> np.ndarray:
        bw, bh, bpp = format_block_info(self.fmt_raw)
        w_blk = max(1, (self.width + bw - 1) // bw)
        h_blk = max(1, (self.height + bh - 1) // bh)
        blk_h = 1 << self.block_height_log2
        linear = deswizzle_block_linear(self.raw_image_data, w_blk, h_blk, bpp, blk_h)
        rgba = decode_surface_rgba8(linear, self.width, self.height, self.fmt_raw)
        # Apply channel swizzle if non-identity (2=R, 3=G, 4=B, 5=A, 0=0, 1=255)
        if self.channel_sources != (2, 3, 4, 5):
            out = np.empty_like(rgba)
            for c, src in enumerate(self.channel_sources):
                if src == 0:
                    out[:, :, c] = 0
                elif src == 1:
                    out[:, :, c] = 255
                elif 2 <= src <= 5:
                    out[:, :, c] = rgba[:, :, src - 2]
            return out
        return rgba

    @classmethod
    def from_rgba8(cls, name: str, rgba: np.ndarray, bc3: bool = True) -> "BntxTexture":
        """Creates a Switch BNTX texture (BC3_UNORM by default, matching NSMBU DX!) from (H, W, 4) uint8."""
        h, w, _ = rgba.shape
        if bc3:
            fmt_raw = 0x1C01  # BC3_UNORM (matches vanilla NSMBU DX!)
            bw, bh, bpp = 4, 4, 16
            w_blk = max(1, (w + 3) // 4)
            h_blk = max(1, (h + 3) // 4)
            blk_h = block_height_mip0(h_blk)
            linear = encode_bc3_linear(rgba)
        else:
            fmt_raw = 0x0B01  # RGBA8_UNORM
            bw, bh, bpp = 1, 1, 4
            w_blk, h_blk = w, h
            blk_h = block_height_mip0(h_blk)
            linear = np.ascontiguousarray(rgba, dtype=np.uint8).tobytes()

        swizzled = swizzle_block_linear(linear, w_blk, h_blk, bpp, blk_h)
        bh_log2 = max(0, blk_h.bit_length() - 1)
        return cls(
            name=name,
            width=w,
            height=h,
            fmt_raw=fmt_raw,
            raw_image_data=swizzled,
            block_height_log2=bh_log2,
            mip_offsets=[0],
            channel_sources=(2, 3, 4, 5),
        )


class BntxFile:
    def __init__(self, name: str = "textures", textures: Optional[List[BntxTexture]] = None):
        self.name = name
        self.textures: List[BntxTexture] = list(textures) if textures else []

    @staticmethod
    def is_bntx(data: bytes) -> bool:
        return len(data) >= 0x40 and data[:4] == b"BNTX"

    def get(self, name: str) -> Optional[BntxTexture]:
        for t in self.textures:
            if t.name == name:
                return t
        return None

    def set_texture(self, tex: BntxTexture) -> None:
        for i, t in enumerate(self.textures):
            if t.name == tex.name:
                self.textures[i] = tex
                return
        self.textures.append(tex)

    @classmethod
    def from_bytes(cls, data: bytes) -> "BntxFile":
        if not cls.is_bntx(data):
            raise ValueError("Not a BNTX file")
        # Header: 0x00 "BNTX\0\0\0\0", 0x08 ver, 0x0C bom, ...
        # 0x20: "NX  ", 0x24: tex_count (u32), 0x28: info_ptrs_off (u64), 0x30: data_blk_off (u64), 0x38: dic_off (u64)
        tex_cnt = struct.unpack_from("<I", data, 0x24)[0]
        info_ptrs_off = struct.unpack_from("<Q", data, 0x28)[0]

        def read_str(off: int) -> str:
            if off <= 0 or off + 2 > len(data):
                return ""
            slen = struct.unpack_from("<H", data, off)[0]
            return data[off + 2 : off + 2 + slen].decode("utf-8", errors="replace")

        name_off = struct.unpack_from("<I", data, 0x10)[0]
        file_name = read_str(name_off - 2) if name_off >= 2 else "textures"

        textures: List[BntxTexture] = []
        for i in range(tex_cnt):
            brti = struct.unpack_from("<Q", data, info_ptrs_off + i * 8)[0]
            if data[brti : brti + 4] != b"BRTI":
                continue
            # BRTI layout (Switch):
            # +0x10: flags(1), dim(1), tile_mode(2), swizzle(2), mip_cnt(2), sample_cnt(4), fmt_raw(4)
            # +0x20: access(4), width(4), height(4), depth(4), array_len(4), block_height_log2(4)
            # +0x50: image_size(4), align(4), comp_sel(4), tex_type(4), name_off(8), parent_off(8), ptrs_off(8)
            mip_cnt = struct.unpack_from("<H", data, brti + 0x16)[0]
            fmt_raw = struct.unpack_from("<I", data, brti + 0x1C)[0]
            width, height = struct.unpack_from("<II", data, brti + 0x24)
            bh_log2 = struct.unpack_from("<I", data, brti + 0x34)[0] & 0x7
            img_size = struct.unpack_from("<I", data, brti + 0x50)[0]
            comp_sel = struct.unpack_from("<I", data, brti + 0x58)[0]
            tname_off, _parent, mip_ptrs_off = struct.unpack_from("<QQQ", data, brti + 0x60)

            tname = read_str(tname_off)
            mips = [struct.unpack_from("<Q", data, mip_ptrs_off + m * 8)[0] for m in range(max(1, mip_cnt))]
            base_off = mips[0]
            raw_bytes = bytes(data[base_off : base_off + img_size])
            rel_mips = [m - base_off for m in mips]
            ch_src = (
                comp_sel & 0xFF,
                (comp_sel >> 8) & 0xFF,
                (comp_sel >> 16) & 0xFF,
                (comp_sel >> 24) & 0xFF,
            )
            textures.append(
                BntxTexture(
                    name=tname,
                    width=width,
                    height=height,
                    fmt_raw=fmt_raw,
                    raw_image_data=raw_bytes,
                    block_height_log2=bh_log2,
                    mip_offsets=rel_mips,
                    channel_sources=ch_src,
                )
            )
        return cls(name=file_name, textures=textures)

    def to_bytes(self) -> bytes:
        buf = bytearray(0x58)
        sec0_ptrs: List[int] = []
        sec1_ptrs: List[int] = []

        # String pool interning
        strings: List[str] = [""]
        str_map = {"": 0}
        str_fixups: List[Tuple[int, int]] = []

        def intern(s: str) -> int:
            idx = str_map.get(s)
            if idx is None:
                idx = len(strings)
                strings.append(s)
                str_map[s] = idx
            return idx

        def patch_str(at: int, s: str) -> None:
            sec0_ptrs.append(at)
            str_fixups.append((at, intern(s)))

        def align(a: int) -> None:
            n = align_up(len(buf), a)
            if n > len(buf):
                buf.extend(b"\x00" * (n - len(buf)))

        # BNTX header
        buf[0x00:0x08] = b"BNTX\x00\x00\x00\x00"
        struct.pack_into("<IHBB", buf, 0x08, 0x00040000, 0xFEFF, 12, 0)
        struct.pack_into("<HH", buf, 0x14, 0, 0x0020)
        buf[0x20:0x24] = b"NX  "
        struct.pack_into("<I", buf, 0x24, len(self.textures))
        file_name_idx = intern(self.name)

        # Info pointer array
        align(8)
        info_ptrs_off = len(buf)
        struct.pack_into("<Q", buf, 0x28, info_ptrs_off)
        sec0_ptrs.append(0x28)
        buf.extend(b"\x00" * (len(self.textures) * 8))

        # Dictionary (`_DIC`)
        align(8)
        dic_off = len(buf)
        struct.pack_into("<Q", buf, 0x38, dic_off)
        sec0_ptrs.append(0x38)
        dic_nodes = build_res_dic([t.name for t in self.textures])
        buf.extend(b"_DIC")
        buf.extend(struct.pack("<I", len(self.textures)))
        for ref_bit, l_idx, r_idx, key in dic_nodes:
            buf.extend(struct.pack("<iHH", ref_bit, l_idx, r_idx))
            at = len(buf)
            buf.extend(b"\x00" * 8)
            patch_str(at, key)

        # BRTI blocks + mip pointer arrays
        mip_patch_sites: List[Tuple[int, int, int]] = []  # (site, tex_idx, rel_mip_off)
        for ti, tex in enumerate(self.textures):
            align(8)
            brti = len(buf)
            struct.pack_into("<Q", buf, info_ptrs_off + ti * 8, brti)
            sec0_ptrs.append(info_ptrs_off + ti * 8)
            buf.extend(b"\x00" * 0xA0)
            buf[brti : brti + 4] = b"BRTI"
            struct.pack_into("<II", buf, brti + 4, 0xA0, 0xA0)
            mip_cnt = max(1, len(tex.mip_offsets))
            struct.pack_into("<BBHHHII", buf, brti + 0x10, 1, 2, 0, 0, mip_cnt, 1, tex.fmt_raw)
            struct.pack_into("<IIIIII", buf, brti + 0x20, 0x20, tex.width, tex.height, 1, 1, tex.block_height_log2)
            comp_sel = (
                (tex.channel_sources[0] & 0xFF)
                | ((tex.channel_sources[1] & 0xFF) << 8)
                | ((tex.channel_sources[2] & 0xFF) << 16)
                | ((tex.channel_sources[3] & 0xFF) << 24)
            )
            struct.pack_into("<IIII", buf, brti + 0x50, len(tex.raw_image_data), 512, comp_sel, 1)
            patch_str(brti + 0x60, tex.name)
            struct.pack_into("<Q", buf, brti + 0x68, 0x20)
            sec0_ptrs.append(brti + 0x68)

            align(8)
            mip_arr = len(buf)
            struct.pack_into("<Q", buf, brti + 0x70, mip_arr)
            sec0_ptrs.append(brti + 0x70)
            for mo in tex.mip_offsets:
                site = len(buf)
                buf.extend(b"\x00" * 8)
                mip_patch_sites.append((site, ti, mo))

        # `_STR` string table
        align(8)
        str_blk = len(buf)
        struct.pack_into("<Q", buf, 0x40, str_blk)
        sec0_ptrs.append(0x40)
        buf.extend(b"_STR")
        buf.extend(struct.pack("<III", 0, 0, len(strings)))
        str_offsets: List[int] = []
        for s in strings:
            align(2)
            str_offsets.append(len(buf))
            sb = s.encode("utf-8")
            buf.extend(struct.pack("<H", len(sb)))
            buf.extend(sb + b"\x00")
        align(8)
        str_sz = len(buf) - str_blk
        struct.pack_into("<II", buf, str_blk + 4, str_sz, str_sz)
        struct.pack_into("<I", buf, 0x10, str_offsets[file_name_idx] + 2)
        for site, sidx in str_fixups:
            struct.pack_into("<Q", buf, site, str_offsets[sidx])

        sec0_size = len(buf)

        # Section 1: `BRTD` texture data block (4096-byte aligned)
        align(0x1000)
        brtd_off = len(buf)
        struct.pack_into("<Q", buf, 0x30, brtd_off)
        sec1_ptrs.append(0x30)
        buf.extend(b"BRTD")
        buf.extend(struct.pack("<III", 0, 0, 0))
        tex_data_offsets: List[int] = []
        for tex in self.textures:
            align(512)
            tex_data_offsets.append(len(buf))
            buf.extend(tex.raw_image_data)
        align(0x1000)
        brtd_sz = len(buf) - brtd_off
        struct.pack_into("<II", buf, brtd_off + 4, brtd_sz, brtd_sz)

        for site, ti, rel_mo in mip_patch_sites:
            struct.pack_into("<Q", buf, site, tex_data_offsets[ti] + rel_mo)
            sec1_ptrs.append(site)

        # `_RLT` relocation table
        align(8)
        rlt_off = len(buf)
        struct.pack_into("<I", buf, 0x18, rlt_off)
        write_rlt(buf, rlt_off, [(0, sec0_size, sec0_ptrs), (brtd_off, brtd_sz, sec1_ptrs)])
        struct.pack_into("<I", buf, 0x1C, len(buf))
        return bytes(buf)
