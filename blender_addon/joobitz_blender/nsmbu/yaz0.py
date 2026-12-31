"""Nintendo Yaz0 (.szs) decompressor & compressor, in Python and NumPy.

A file is a row of groups: a byte whose bits tell literals (1) from matches (0), then those eight
tokens. A match repeats 3 to 0x111 bytes found at most 0x1000 bytes back.
"""

import os
import struct
from concurrent.futures import ThreadPoolExecutor

import numpy as np

MAX_DISTANCE = 0x1000
MAX_LENGTH = 0x111
PART = 1 << 20
# Texture blocks are 16 bytes, or 8 in some formats.
TEXTURE_DISTANCES = (16, 32, 48, 64, 1, 96, 128, 224, 256, 512)


def is_yaz0(data: bytes) -> bool:
    return len(data) >= 16 and data[:4] == b"Yaz0"


def _group_steps():
    """For each flag byte: how many literals to copy at once, or 0 for a match."""
    steps = []
    for code in range(256):
        row = []
        for bit in range(7, -1, -1):
            if not code >> bit & 1:
                row.append(0)
            elif row and row[-1]:
                row[-1] += 1
            else:
                row.append(1)
        steps.append(tuple(row))
    return steps


_STEPS = _group_steps()
# Files with many textures have long stretches of groups holding nothing but literals.
_BATCH = 64
_LITERALS = b"\xff" * _BATCH


def decompress(data: bytes) -> bytes:
    if not is_yaz0(data):
        raise ValueError("Not a Yaz0 file")
    size = struct.unpack_from(">I", data, 4)[0]
    out = bytearray()
    src, dst = 16, 0
    steps = _STEPS
    batch = _BATCH * 9
    try:
        while dst < size:
            code = data[src]
            if code == 0xFF:
                if data[src : src + batch : 9] == _LITERALS and len(data) - src >= batch:
                    chunk = bytearray(data[src : src + batch])
                    del chunk[::9]
                    out += chunk
                    src += batch
                    dst += _BATCH * 8
                else:
                    out += data[src + 1 : src + 9]
                    src += 9
                    dst += 8
                continue
            src += 1
            for literals in steps[code]:
                if literals:
                    out += data[src : src + literals]
                    src += literals
                    dst += literals
                    continue
                if dst >= size:
                    break
                b = data[src]
                start = dst - ((b & 0x0F) << 8 | data[src + 1]) - 1
                if b > 0x0F:
                    count = (b >> 4) + 2
                    src += 2
                else:
                    count = data[src + 2] + 0x12
                    src += 3
                if start < 0:
                    raise ValueError("Corrupt Yaz0 back-reference")
                end = start + count
                if end <= dst:
                    out += out[start:end]
                else:
                    pattern = out[start:]
                    out += (pattern * (count // len(pattern) + 1))[:count]
                dst += count
    except IndexError:
        raise ValueError("The Yaz0 file is cut short") from None
    if len(out) < size:
        raise ValueError("The Yaz0 file is cut short")
    del out[size:]
    return bytes(out)


def _find_texture_matches(data: bytes, start: int, end: int) -> np.ndarray:
    """Like `_find_matches`, but much faster by only looking at the distances textures repeat at."""
    free = np.ones(end - start, bool)
    rows = [np.zeros((0, 3), np.int64)]
    for dist in TEXTURE_DISTANCES:
        skip = max(0, dist - start)
        if skip >= end - start:
            continue
        here = np.frombuffer(data, np.uint8, end - start - skip, start + skip)
        equal = np.zeros(end - start + 2, np.int8)
        equal[skip + 1 : -1] = here == np.frombuffer(data, np.uint8, len(here), start + skip - dist)
        equal[1:-1] &= free
        edges = np.flatnonzero(equal[1:] != equal[:-1])
        begins, lengths = edges[::2], edges[1::2] - edges[::2]
        worth = lengths >= 4
        begins, lengths = begins[worth], lengths[worth]
        # A match can't be longer than MAX_LENGTH, so long stretches become several.
        pieces = (lengths + MAX_LENGTH - 1) // MAX_LENGTH
        within = np.arange(pieces.sum()) - np.repeat(np.cumsum(pieces) - pieces, pieces)
        pos = np.repeat(begins, pieces) + within * MAX_LENGTH
        length = np.minimum(np.repeat(lengths, pieces) - within * MAX_LENGTH, MAX_LENGTH)
        pos, length = pos[length >= 3], length[length >= 3]
        rows.append(np.stack((pos + start, length, np.full(len(pos), dist)), 1))
        taken = np.zeros(end - start + 1, np.int8)
        taken[pos] += 1
        taken[pos + length] -= 1
        free &= np.cumsum(taken[:-1], dtype=np.int8) == 0
    matches = np.concatenate(rows)
    return matches[np.argsort(matches[:, 0])]


def _find_matches(data: bytes, start: int, end: int) -> np.ndarray:
    """Matches for the bytes from `start` to `end`, as rows of (position, length, distance)."""
    first = max(0, start - MAX_DISTANCE)
    last = min(end, len(data) - 2)
    if last <= start:
        return np.zeros((0, 3), np.int64)
    raw = np.frombuffer(data, np.uint8, last - first + 2, first)
    key = raw[:-2].astype(np.uint64)
    key |= raw[1:-1].astype(np.uint64) << np.uint64(8)
    key |= raw[2:].astype(np.uint64) << np.uint64(16)
    key <<= np.uint64(32)
    # Sorting key and position as one number puts equal keys together, in order of position.
    key |= np.arange(len(key), dtype=np.uint64)
    key.sort()
    at = key.astype(np.uint32).astype(np.int32)
    key >>= np.uint64(32)
    distance = at[1:] - at[:-1]
    distance[(key[1:] != key[:-1]) | (distance > MAX_DISTANCE)] = 0
    # For each byte from `start`, how far back the same bytes were last seen, or 0.
    back = np.zeros(last - first, np.uint16)
    back[at[1:]] = distance
    back = back[start - first :]
    known = (back != 0).tobytes()
    back = memoryview(back)

    matches = []
    find = known.find
    at = find(1)
    while at >= 0:
        pos = start + at
        most = end - pos
        if most > MAX_LENGTH:
            most = MAX_LENGTH
        dist = back[at]
        prev = pos - dist
        if data[prev : prev + most] == data[pos : pos + most]:
            length = most
        else:
            # The two places differ within `most` bytes: halve the stretch the difference is in.
            length, unequal = 0, most
            while unequal > 1:
                half = unequal >> 1
                if data[prev + length : prev + length + half] == data[pos + length : pos + length + half]:
                    length += half
                    unequal -= half
                else:
                    unequal = half
        if length >= 3:
            matches.append((pos, length, dist))
            at = find(1, at + length)
        else:
            at = find(1, at + 1)
    return np.array(matches, np.int64).reshape(-1, 3)


def compress(data: bytes, alignment: int = 0x2000) -> bytes:
    header = b"Yaz0" + struct.pack(">III", len(data), alignment, 0)
    n = len(data)
    if n == 0:
        return header
    find = _find_matches if n <= 4_000_000 else _find_texture_matches
    # NumPy works outside of Python's lock, so parts can be done at the same time.
    parts = [(at, min(at + PART, n)) for at in range(0, n, PART)]
    with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
        found = list(pool.map(lambda part: find(data, *part), parts))
        # Each part's first token and byte, counting a flag byte before every eighth token.
        tokens, sizes = [0], [0]
        for (start, end), matches in zip(parts, found):
            literals = end - start - int(matches[:, 1].sum())
            tokens.append(tokens[-1] + literals + len(matches))
            sizes.append(sizes[-1] + literals + 2 * len(matches) + int((matches[:, 1] >= 0x12).sum()))
        out = np.zeros(sizes[-1] + (tokens[-1] + 7) // 8, np.uint8)
        flags = list(pool.map(lambda i: _write_part(data, *parts[i], found[i], tokens[i], sizes[i], out),
                              range(len(parts))))
    # Parts can share a flag byte, so these are written one after the other.
    shared = 0
    for places, values in flags:
        if places[0] < 0:
            places[0] = shared
        out[places] |= values
        shared = places[-1]
    return header + out.tobytes()


def _write_part(data: bytes, start: int, end: int, matches: np.ndarray, token: int, size: int, out: np.ndarray):
    """Puts a part's tokens in `out`. Returns where its flag bytes are, and their bits."""
    raw = np.frombuffer(data, np.uint8, end - start, start)
    pos, length, dist = matches[:, 0] - start, matches[:, 1], matches[:, 2] - 1
    # Bytes that start a token: all but the insides of matches.
    inside = np.zeros(end - start + 1, np.int8)
    inside[pos + 1] += 1
    inside[pos + length] -= 1
    token_at = np.flatnonzero(np.cumsum(inside[:-1], dtype=np.int8) == 0)
    # A match can end where the next begins, so its first token is found by position.
    index = np.searchsorted(token_at, pos)
    is_literal = np.ones(len(token_at), bool)
    is_literal[index] = False
    long = length >= 0x12
    sizes = np.ones(len(token_at), np.int64)
    sizes[index] = np.where(long, 3, 2)
    number = np.arange(token, token + len(token_at))
    offset = np.cumsum(sizes)
    offset += size - sizes + (number >> 3) + 1

    out[offset[is_literal]] = raw[token_at[is_literal]]
    to = offset[index]
    out[to] = (dist >> 8) | np.where(long, 0, (length - 2) << 4)
    out[to + 1] = dist & 0xFF
    out[to[long] + 2] = length[long] - 0x12

    lead = token & 7
    bits = np.packbits(np.concatenate((np.zeros(lead, bool), is_literal)))
    # A group's flag byte comes right before its first token.
    places = np.empty(len(bits), np.int64)
    opens = offset[(-lead) % 8 :: 8] - 1
    places[len(bits) - len(opens) :] = opens
    if len(opens) < len(bits):
        places[0] = -1
    return places, bits
