"""Exact Switch Nintendo `nn::util::ResDic` Patricia Trie builder (right-to-left bit indexing)."""

from typing import List, Tuple


def _get_bit(key: bytes, bit_index: int) -> int:
    if bit_index < 0:
        return 0
    byte_from_right = bit_index >> 3
    if byte_from_right >= len(key):
        return 0
    byte = key[len(key) - 1 - byte_from_right]
    return (byte >> (bit_index & 7)) & 1


def _first_diff_bit(a: bytes, b: bytes) -> int:
    max_len = max(len(a), len(b))
    for byte_from_right in range(max_len):
        ba = a[len(a) - 1 - byte_from_right] if byte_from_right < len(a) else 0
        bb = b[len(b) - 1 - byte_from_right] if byte_from_right < len(b) else 0
        diff = ba ^ bb
        if diff:
            for bit in range(8):
                if (diff >> bit) & 1:
                    return (byte_from_right << 3) | bit
    return -1


def build_res_dic(keys: List[str]) -> List[Tuple[int, int, int, str]]:
    """Returns list of `(ref_bit, idx_left, idx_right, key)` including root node 0."""
    # Node format: [ref_bit, idx_left, idx_right, key_str, key_bytes]
    nodes = [[-1, 0, 0, "", b""]]

    for k_str in keys:
        kb = k_str.encode("utf-8")
        new_idx = len(nodes)

        # Traverse from root.left to find closest leaf
        parent = 0
        child = nodes[0][1]
        while nodes[child][0] > nodes[parent][0]:
            parent = child
            bit = _get_bit(kb, nodes[child][0])
            child = nodes[child][2] if bit else nodes[child][1]

        ref_bit = _first_diff_bit(kb, nodes[child][4])

        # Find insertion point on path from root
        parent = 0
        child = nodes[0][1]
        while nodes[child][0] > nodes[parent][0] and nodes[child][0] < ref_bit:
            parent = child
            bit = _get_bit(kb, nodes[child][0])
            child = nodes[child][2] if bit else nodes[child][1]

        if _get_bit(kb, ref_bit):
            left, right = child, new_idx
        else:
            left, right = new_idx, child
        nodes.append([ref_bit, left, right, k_str, kb])

        if parent == 0 or not _get_bit(kb, nodes[parent][0]):
            nodes[parent][1] = new_idx
        else:
            nodes[parent][2] = new_idx

    return [(n[0], n[1], n[2], n[3]) for n in nodes]
