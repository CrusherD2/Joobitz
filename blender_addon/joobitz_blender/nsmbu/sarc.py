"""Pure-Python Nintendo SARC archive reader & writer."""

import struct
from typing import List, Optional, Tuple


def align_up(v: int, a: int) -> int:
    return (v + a - 1) & ~(a - 1)


def sarc_hash(name: str, mult: int = 0x65) -> int:
    h = 0
    for b in name.encode("utf-8"):
        h = (h * mult + b) & 0xFFFFFFFF
    return h


def is_sarc(data: bytes) -> bool:
    return len(data) >= 20 and data[:4] == b"SARC"


class SarcArchive:
    def __init__(self, entries: Optional[List[Tuple[str, bytes]]] = None, big_endian: bool = False, hash_mult: int = 0x65):
        self.entries: List[Tuple[str, bytes]] = list(entries) if entries else []
        self.big_endian = big_endian
        self.hash_mult = hash_mult

    @classmethod
    def from_bytes(cls, data: bytes) -> "SarcArchive":
        if not is_sarc(data):
            raise ValueError("Not a SARC archive")
        bom = struct.unpack_from(">H", data, 6)[0]
        big_endian = bom == 0xFEFF
        e = ">" if big_endian else "<"
        hdr_len = struct.unpack_from(e + "H", data, 4)[0]
        data_off = struct.unpack_from(e + "I", data, 12)[0]

        sfat = hdr_len
        if data[sfat : sfat + 4] != b"SFAT":
            raise ValueError("Missing SFAT in SARC")
        sfat_hdr_len = struct.unpack_from(e + "H", data, sfat + 4)[0]
        node_cnt = struct.unpack_from(e + "H", data, sfat + 6)[0]
        hash_mult = struct.unpack_from(e + "I", data, sfat + 8)[0]

        sfnt = sfat + sfat_hdr_len + node_cnt * 16
        if data[sfnt : sfnt + 4] != b"SFNT":
            raise ValueError("Missing SFNT in SARC")
        sfnt_hdr_len = struct.unpack_from(e + "H", data, sfnt + 4)[0]
        names_base = sfnt + sfnt_hdr_len

        entries: List[Tuple[str, bytes]] = []
        for i in range(node_cnt):
            no = sfat + sfat_hdr_len + i * 16
            _h, attrs, start, end = struct.unpack_from(e + "IIII", data, no)
            has_name = (attrs >> 24) != 0
            if has_name:
                noff = (attrs & 0xFFFFFF) * 4
                nul = data.find(b"\x00", names_base + noff)
                name = data[names_base + noff : nul].decode("utf-8", errors="replace")
            else:
                name = f"{_h:08X}.bin"
            entries.append((name, bytes(data[data_off + start : data_off + end])))

        return cls(entries=entries, big_endian=big_endian, hash_mult=hash_mult)

    def get(self, name: str) -> Optional[bytes]:
        for k, v in self.entries:
            if k == name:
                return v
        return None

    def set(self, name: str, payload: bytes) -> None:
        for i, (k, _) in enumerate(self.entries):
            if k == name:
                self.entries[i] = (name, payload)
                return
        self.entries.append((name, payload))

    def to_bytes(self) -> bytes:
        e = ">" if self.big_endian else "<"
        bom = 0xFEFF if self.big_endian else 0xFFFE
        sorted_entries = sorted(self.entries, key=lambda kv: sarc_hash(kv[0], self.hash_mult))

        # Build SFNT string table (4-byte aligned per name)
        name_offsets: List[int] = []
        sfnt_buf = bytearray()
        for name, _ in sorted_entries:
            name_offsets.append(len(sfnt_buf) // 4)
            sfnt_buf.extend(name.encode("utf-8") + b"\x00")
            while len(sfnt_buf) % 4 != 0:
                sfnt_buf.append(0)

        hdr_size = 20
        sfat_size = 12 + len(sorted_entries) * 16
        sfnt_size = 8 + len(sfnt_buf)
        data_off = align_up(hdr_size + sfat_size + sfnt_size, 0x1000)

        # Lay out entry payloads (4096-byte align BFRES/BFSHA/BNTX)
        data_buf = bytearray()
        spans: List[Tuple[int, int]] = []
        for name, payload in sorted_entries:
            al = 0x1000 if (payload[:4] in (b"FRES", b"FSHA", b"BNTX") or name.endswith((".bfres", ".bfsha", ".bntx"))) else 0x80
            start = align_up(len(data_buf), al)
            if start > len(data_buf):
                data_buf.extend(b"\x00" * (start - len(data_buf)))
            data_buf.extend(payload)
            spans.append((start, start + len(payload)))

        total_size = data_off + len(data_buf)
        out = bytearray()
        out.extend(b"SARC")
        out.extend(struct.pack(e + "H", hdr_size))
        out.extend(b"\xFE\xFF" if self.big_endian else b"\xFF\xFE")
        out.extend(struct.pack(e + "III", total_size, data_off, 0x0100))
        out.extend(b"SFAT")
        out.extend(struct.pack(e + "HHI", 12, len(sorted_entries), self.hash_mult))
        for i, (name, _) in enumerate(sorted_entries):
            h = sarc_hash(name, self.hash_mult)
            attrs = (1 << 24) | (name_offsets[i] & 0xFFFFFF)
            start, end = spans[i]
            out.extend(struct.pack(e + "IIII", h, attrs, start, end))
        out.extend(b"SFNT")
        out.extend(struct.pack(e + "HH", 8, 0))
        out.extend(sfnt_buf)
        if len(out) < data_off:
            out.extend(b"\x00" * (data_off - len(out)))
        out.extend(data_buf)
        return bytes(out)
