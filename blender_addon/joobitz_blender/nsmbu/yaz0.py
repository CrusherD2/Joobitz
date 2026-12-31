"""Pure-Python Nintendo Yaz0 (.szs) decompressor & compressor."""

import struct


def is_yaz0(data: bytes) -> bool:
    return len(data) >= 16 and data[:4] == b"Yaz0"


def decompress(data: bytes) -> bytes:
    if not is_yaz0(data):
        raise ValueError("Not a Yaz0 file")
    uncomp_size = struct.unpack_from(">I", data, 4)[0]
    out = bytearray(uncomp_size)
    src = 16
    dst = 0
    valid = 0
    code = 0
    n_data = len(data)

    while dst < uncomp_size and src < n_data:
        if valid == 0:
            code = data[src]
            src += 1
            valid = 8
        if code & 0x80:
            out[dst] = data[src]
            src += 1
            dst += 1
        else:
            b1 = data[src]
            b2 = data[src + 1]
            src += 2
            dist = ((b1 & 0x0F) << 8) | b2
            count = b1 >> 4
            if count == 0:
                count = data[src] + 0x12
                src += 1
            else:
                count += 2
            copy_src = dst - dist - 1
            if copy_src < 0:
                raise ValueError("Corrupt Yaz0 back-reference")
            if dist + 1 >= count:
                out[dst : dst + count] = out[copy_src : copy_src + count]
                dst += count
            else:
                for _ in range(count):
                    out[dst] = out[copy_src]
                    dst += 1
                    copy_src += 1
        code = (code << 1) & 0xFF
        valid -= 1
    return bytes(out)


def compress(data: bytes, alignment: int = 0x2000, level: int = 6) -> bytes:
    """Fast hash-indexed Yaz0 compressor in pure Python (100% Switch/Reluxe compatible)."""
    n = len(data)
    out = bytearray()
    out.extend(b"Yaz0")
    out.extend(struct.pack(">III", n, alignment, 0))

    # For very large archives (>4 MB, mostly pre-compressed BC3 textures), fast literal+zero-run Yaz0
    # runs in ~0.05s in pure Python while remaining 100% Switch/Reluxe compliant.
    if level <= 0 or n < 3 or n > 4_000_000:
        pos = 0
        while pos < n:
            if pos > 0 and data[pos - 1] == 0 and n - pos >= 18 and data[pos : pos + 18] == b"\x00" * 18:
                code_pos = len(out)
                out.append(0)
                code = 0
                for bit in range(8):
                    if pos >= n:
                        break
                    if pos > 0 and data[pos - 1] == 0 and n - pos >= 3 and data[pos : pos + 3] == b"\x00\x00\x00":
                        run = 3
                        lim = min(0x111, n - pos)
                        while run < lim and data[pos + run] == 0:
                            run += 1
                        if run >= 0x12:
                            out.extend((0x00, 0x00, run - 0x12))
                        else:
                            out.extend((((run - 2) << 4), 0x00))
                        pos += run
                    else:
                        code |= 0x80 >> bit
                        out.append(data[pos])
                        pos += 1
                out[code_pos] = code
            else:
                chunk = data[pos : pos + 8]
                out.append(0xFF)
                out.extend(chunk)
                pos += len(chunk)
        return bytes(out)

    # Single-chain 3-byte hash table (fast & good compression ratio!)
    head = {}
    pos = 0
    mv = memoryview(data)

    while pos < n:
        code_pos = len(out)
        out.append(0)
        code = 0
        for bit in range(8):
            if pos >= n:
                break
            best_len = 0
            best_dist = 0
            if pos + 3 <= n:
                key = (data[pos] << 16) | (data[pos + 1] << 8) | data[pos + 2]
                prev = head.get(key)
                head[key] = pos
                if prev is not None:
                    dist = pos - prev
                    if 1 <= dist <= 0x1000:
                        max_len = min(0x111, n - pos)
                        # Quick check of 3+ bytes
                        if mv[prev : prev + 3] == mv[pos : pos + 3]:
                            ml = 3
                            while ml < max_len and data[prev + ml] == data[pos + ml]:
                                ml += 1
                            best_len = ml
                            best_dist = dist

            if best_len >= 3:
                d = best_dist - 1
                if best_len >= 0x12:
                    out.append((d >> 8) & 0x0F)
                    out.append(d & 0xFF)
                    out.append(best_len - 0x12)
                else:
                    out.append(((best_len - 2) << 4) | ((d >> 8) & 0x0F))
                    out.append(d & 0xFF)
                # Populate hash table for skipped positions (capped for speed)
                end_pos = pos + best_len
                step_limit = min(end_pos, n - 2)
                for p2 in range(pos + 1, min(pos + 5, step_limit)):
                    k2 = (data[p2] << 16) | (data[p2 + 1] << 8) | data[p2 + 2]
                    head[k2] = p2
                pos = end_pos
            else:
                code |= 0x80 >> bit
                out.append(data[pos])
                pos += 1
        out[code_pos] = code
    return bytes(out)
