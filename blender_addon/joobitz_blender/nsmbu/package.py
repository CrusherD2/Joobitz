"""High-level NSMBU Deluxe package (.Nin_NX_NVN.szs / .sarc / .bfres) loader & saver."""

from pathlib import Path
from typing import List, Optional, Tuple

from . import bfres, sarc, yaz0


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
        raw = yaz0.decompress(data) if is_szs else data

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
        p = Path(path)
        return cls.from_bytes(p.read_bytes(), filename=p.name)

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
        p.write_bytes(self.to_bytes(compress_szs=use_szs))
