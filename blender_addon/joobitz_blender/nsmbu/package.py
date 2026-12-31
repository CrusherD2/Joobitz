"""High-level NSMBU Deluxe package (.Nin_NX_NVN.szs / .sarc / .bfres) loader & saver."""

import os
from collections import OrderedDict
from pathlib import Path
from typing import List, Optional, Tuple

from . import anim_patch, bfres, sarc, yaz0


# Unpacked contents of the files used last, as unpacking takes most of the time of opening one.
# Each entry holds the file's date and size, to notice when something else changed it.
_unpacked = OrderedDict()
_KEEP_FILES = 4
_KEEP_BYTES = 200 << 20


def _stamp(path: Path) -> tuple:
    stat = path.stat()
    return stat.st_mtime_ns, stat.st_size


def _remember(path: Path, stamp: tuple, raw: bytes) -> None:
    key = os.path.abspath(path)
    _unpacked.pop(key, None)
    _unpacked[key] = (stamp, raw)
    while len(_unpacked) > _KEEP_FILES or (
        len(_unpacked) > 1 and sum(len(r) for _, r in _unpacked.values()) > _KEEP_BYTES
    ):
        _unpacked.popitem(last=False)


def read_unpacked(path) -> Tuple[bytes, bool]:
    """A file's contents without its Yaz0 packing, and whether it had one."""
    path = Path(path)
    stamp = _stamp(path)
    known = _unpacked.get(os.path.abspath(path))
    if known and known[0] == stamp:
        _unpacked.move_to_end(os.path.abspath(path))
        return known[1], True
    data = path.read_bytes()
    if not yaz0.is_yaz0(data):
        return data, False
    raw = yaz0.decompress(data)
    _remember(path, stamp, raw)
    return raw, True


def _write_packed(path: Path, raw: bytes) -> None:
    _write_atomic(path, yaz0.compress(raw))
    _remember(path, _stamp(path), raw)


class NsmbuPackage:
    def __init__(
        self,
        bfres_file: bfres.BfresFile,
        is_szs: bool = True,
        sarc_archive: Optional[sarc.SarcArchive] = None,
        bfres_entry_name: str = "model.bfres",
    ):
        self.bfres = bfres_file
        self.is_szs = is_szs
        self.sarc_archive = sarc_archive
        self.bfres_entry_name = bfres_entry_name

    @classmethod
    def from_bytes(cls, data: bytes, filename: str = "model.szs") -> "NsmbuPackage":
        is_szs = yaz0.is_yaz0(data)
        return cls._from_raw(yaz0.decompress(data) if is_szs else data, is_szs, filename)

    @classmethod
    def _from_raw(cls, raw: bytes, is_szs: bool, filename: str) -> "NsmbuPackage":
        if sarc.is_sarc(raw):
            arc = sarc.SarcArchive.from_bytes(raw)
            bfres_entry = None
            bfres_data = None
            for ename, edata in arc.entries:
                if edata[:4] == b"FRES":
                    bfres_entry = ename
                    bfres_data = edata
                    break
            if bfres_data is None:
                raise ValueError(f"SARC archive '{filename}' contains no BFRES entry")
            parsed = bfres.read_bfres(bfres_data)
            return cls(parsed, is_szs=is_szs, sarc_archive=arc, bfres_entry_name=bfres_entry)

        if raw[:4] == b"FRES":
            parsed = bfres.read_bfres(raw)
            return cls(parsed, is_szs=is_szs, sarc_archive=None, bfres_entry_name=Path(filename).name)

        raise ValueError(f"Unsupported NSMBU DX file format: {filename}")

    @classmethod
    def open_file(cls, path: str) -> "NsmbuPackage":
        raw, is_szs = read_unpacked(path)
        return cls._from_raw(raw, is_szs, Path(path).name)

    def to_bytes(self, compress_szs: Optional[bool] = None) -> bytes:
        bfres_bytes = bfres.write_bfres(self.bfres)
        if self.sarc_archive is not None:
            arc = sarc.SarcArchive(
                entries=list(self.sarc_archive.entries),
                big_endian=self.sarc_archive.big_endian,
                hash_mult=self.sarc_archive.hash_mult,
            )
            arc.set(self.bfres_entry_name, bfres_bytes)
            payload = arc.to_bytes()
        else:
            payload = bfres_bytes

        use_szs = self.is_szs if compress_szs is None else compress_szs
        if use_szs:
            return yaz0.compress(payload)
        return payload

    def save_file(self, path: str) -> None:
        p = Path(path)
        use_szs = p.suffix.lower() == ".szs"
        if use_szs and self.sarc_archive is None:
            # Wrap raw BFRES in a SARC archive when saving as .szs (matches NSMBU DX expectation!)
            stem = p.name.split(".")[0]
            self.sarc_archive = sarc.SarcArchive(entries=[(f"{stem}.bfres", b"")])
            self.bfres_entry_name = f"{stem}.bfres"
        raw = self.to_bytes(compress_szs=False)
        if use_szs:
            _write_packed(p, raw)
        else:
            _write_atomic(p, raw)


def _write_atomic(path: Path, data: bytes) -> None:
    """A crash or full disk mid-save must not cost the user the original file."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def save_animations_into(src: str, dst: str, skeletal=(), material=(), bone_vis=()) -> None:
    """Copies `src` to `dst` with these animations replaced or added; all else stays untouched."""
    raw, _ = read_unpacked(src)
    arc = sarc.SarcArchive.from_bytes(raw) if sarc.is_sarc(raw) else None
    entry = next((n for n, d in arc.entries if d[:4] == b"FRES"), None) if arc else None
    if arc and entry is None:
        raise ValueError(f"'{Path(src).name}' contains no BFRES entry")
    out = anim_patch.patch_animations(arc.get(entry) if arc else raw, skeletal, material, bone_vis)
    p = Path(dst)
    if p.suffix.lower() == ".szs":
        arc = arc or sarc.SarcArchive()
        arc.set(entry or f"{p.name.split('.')[0]}.bfres", out)
        _write_packed(p, arc.to_bytes())
    else:
        _write_atomic(p, out)
