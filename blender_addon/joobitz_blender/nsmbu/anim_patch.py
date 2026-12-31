"""Writes animations into an existing BFRES without rebuilding it.

Everything already in the file stays byte for byte where it is. New data is appended before the
relocation table, and only the header, the replaced animation's struct and that table change.
"""

import struct
from typing import Dict, List, Set, Tuple

from . import bfres as B

# kind -> (header array ptr, header dict ptr, header count, struct size, pointer fields, writer)
_KINDS = {
    "FSKA": (0x38, 0x40, 0xBE, 0x60, range(0x10, 0x48, 8), B._write_skeletal_anim),
    "FMAA": (0x48, 0x50, 0xC0, 0x78, range(0x10, 0x60, 8), B._write_material_anim),
    "FBVS": (0x58, 0x60, 0xC2, 0x68, range(0x10, 0x58, 8), B._write_bone_vis_anim),
}


def _read_rlt(data: bytes, off: int) -> Tuple[List[list], List[List[tuple]]]:
    if data[off : off + 4] != b"_RLT":
        raise ValueError("BFRES has no relocation table")
    count = struct.unpack_from("<I", data, off + 8)[0]
    first = off + 16 + count * 24
    secs, entries = [], []
    for i in range(count):
        ptr, start, size, idx, n = struct.unpack_from("<QIIII", data, off + 16 + i * 24)
        secs.append([ptr, start, size])
        entries.append([struct.unpack_from("<IHBB", data, first + (idx + k) * 8) for k in range(n)])
    return secs, entries


def _covered(entries: List[List[tuple]]) -> Set[int]:
    out = set()
    for sec in entries:
        for pos, structs, ptrs, pad in sec:
            for s in range(structs):
                at = pos + s * (ptrs + pad) * 8
                out.update(range(at, at + ptrs * 8, 8))
    return out


def _u(buf, fmt: str, off: int) -> int:
    return struct.unpack_from("<" + fmt, buf, off)[0]


def _names(buf, arr: int, count: int, stride: int) -> List[str]:
    r = B._Reader(buf, 8)
    return [r.str_ptr(arr + i * stride + 0x10) for i in range(count)]


def patch_animations(data: bytes, skeletal=(), material=(), bone_vis=()) -> bytes:
    """Replaces same-named animations in a Switch v8 BFRES, adding the ones it does not have."""
    if data[:8] != b"FRES    " or _u(data, "I", 8) >> 16 != 8:
        raise ValueError("Only New Super Mario Bros. U Deluxe (v8) BFRES files can be saved into")
    if _u(data, "Q", 0xA8):  # saved by Joobitz 0.1.0, whose header the game cannot read
        data = B.write_bfres(B.read_bfres(data))
    rlt = _u(data, "I", 0x18)
    secs, entries = _read_rlt(data, rlt)
    b = B._Builder()
    b.buf = bytearray(data[:rlt])
    done = _covered(entries)

    for magic, items in (("FSKA", skeletal), ("FMAA", material), ("FBVS", bone_vis)):
        if not items:
            continue
        arr_at, dic_at, cnt_at, stride, ptr_fields, write = _KINDS[magic]
        arr, count = _u(b.buf, "Q", arr_at), _u(b.buf, "H", cnt_at)
        names = _names(b.buf, arr, count, stride)
        new = [a.name for a in items if a.name not in names]
        if new:
            b.align(8)
            grown = b.reserve((count + len(new)) * stride)
            b.buf[grown : grown + count * stride] = b.buf[arr : arr + count * stride]
            for i in range(count):
                for f in ptr_fields:
                    at = grown + i * stride + f
                    if _u(b.buf, "Q", at):
                        b.sec0_ptrs.append(at)
            arr, names = grown, names + new
            b.set_sec0(arr_at, arr)
            b.set_sec0(dic_at, b.write_dict(names))
            struct.pack_into("<H", b.buf, cnt_at, len(names))
        for a in items:
            so = arr + names.index(a.name) * stride
            b.align(8)
            write(b, a, so)
            struct.pack_into("<IQ", b.buf, so + 4, stride, stride)

    b.align(8)
    offs: Dict[int, int] = {}
    for i, s in enumerate(b.strings):
        b.align(2)
        offs[i] = b.pos()
        raw = s.encode("utf-8")
        b.buf.extend(struct.pack("<H", len(raw)) + raw + b"\x00")
    for site, idx in b.str_fixups:
        struct.pack_into("<Q", b.buf, site, offs[idx])
    b.align(8)

    end = b.pos()
    entries[0].extend((at, 1, 1, 0) for at in sorted(set(b.sec0_ptrs) - done))
    if all(size == 0 for _, _, size in secs[1:]):  # animation file: one section holds everything
        secs[0][2] = end
        for s in secs[1:]:
            s[1] = end

    struct.pack_into("<I", b.buf, 0x18, end)
    b.buf.extend(struct.pack("<4sIII", b"_RLT", end, len(secs), 0))
    idx = 0
    for (ptr, start, size), ents in zip(secs, entries):
        b.buf.extend(struct.pack("<QIIII", ptr, start, size, idx, len(ents)))
        idx += len(ents)
    for ents in entries:
        for e in ents:
            b.buf.extend(struct.pack("<IHBB", *e))
    struct.pack_into("<I", b.buf, 0x1C, b.pos())
    return bytes(b.buf)
