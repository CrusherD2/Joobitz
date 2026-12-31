//! Nintendo Switch `nn::util::ResDic` (`_DIC`) Patricia Radix Trie builder & lookup verifier.
//!
//! Building a valid Patricia trie (not zeroed dummy indices!) is mandatory so that
//! `nn::util::ResDic::FindIndex` on Nintendo Switch and Reluxe finds every bone, shape,
//! material, texture, shader model, and animation cleanly.

#[derive(Debug, Clone)]
pub struct ResDicNode {
    pub ref_bit: i32,
    pub idx_left: u16,
    pub idx_right: u16,
    pub key: String,
}

/// Returns bit `ref_bit` counting from the end of `key` (right-to-left bytes, LSB-first within
/// each byte) — the exact convention of Nintendo Switch `nn::util::ResDic`.
fn get_bit(key: &[u8], ref_bit: i32) -> usize {
    if ref_bit < 0 {
        return 0;
    }
    let byte_from_end = (ref_bit as usize) >> 3;
    let bit_idx = (ref_bit as usize) & 7;
    if byte_from_end >= key.len() {
        return 0;
    }
    let b = key[key.len() - 1 - byte_from_end];
    ((b >> bit_idx) & 1) as usize
}

/// Finds the lowest bit position (from the right/end of the string) where `a` and `b` differ.
fn first_diff_bit(a: &[u8], b: &[u8]) -> i32 {
    let max_len = a.len().max(b.len());
    for byte_from_end in 0..max_len {
        let ba = if byte_from_end < a.len() {
            a[a.len() - 1 - byte_from_end]
        } else {
            0
        };
        let bb = if byte_from_end < b.len() {
            b[b.len() - 1 - byte_from_end]
        } else {
            0
        };
        let diff = ba ^ bb;
        if diff != 0 {
            let bit_idx = diff.trailing_zeros() as i32;
            return (byte_from_end as i32) * 8 + bit_idx;
        }
    }
    -1
}

/// Builds a Nintendo Switch `nn::util::ResDic` node table (index 0 = root sentinel, indices 1..=N = keys).
pub fn build_res_dic(keys: &[String]) -> Vec<ResDicNode> {
    let mut nodes = Vec::with_capacity(keys.len() + 1);
    // Root sentinel node at index 0.
    nodes.push(ResDicNode {
        ref_bit: -1,
        idx_left: 0,
        idx_right: 0,
        key: String::new(),
    });

    for key in keys {
        let new_idx = nodes.len() as u16;
        let kb = key.as_bytes();

        // Traverse down from root to find closest leaf.
        let mut parent = 0usize;
        let mut cur = nodes[0].idx_left as usize;
        while nodes[cur].ref_bit > nodes[parent].ref_bit {
            parent = cur;
            let bit = get_bit(kb, nodes[cur].ref_bit);
            cur = if bit == 0 {
                nodes[cur].idx_left as usize
            } else {
                nodes[cur].idx_right as usize
            };
        }

        let diff_bit = first_diff_bit(kb, nodes[cur].key.as_bytes());
        // Duplicate keys (rare, e.g. empty names) still get inserted safely at the bottom.
        let insert_bit = if diff_bit < 0 {
            (kb.len() as i32) * 8
        } else {
            diff_bit
        };

        // Re-walk from root to find the edge where `ref_bit` crosses `insert_bit`.
        let mut p = 0usize;
        let mut c = nodes[0].idx_left as usize;
        while nodes[c].ref_bit > nodes[p].ref_bit && nodes[c].ref_bit < insert_bit {
            p = c;
            let bit = get_bit(kb, nodes[c].ref_bit);
            c = if bit == 0 {
                nodes[c].idx_left as usize
            } else {
                nodes[c].idx_right as usize
            };
        }

        let bit = get_bit(kb, insert_bit);
        let (idx_left, idx_right) = if bit == 0 {
            (new_idx, c as u16)
        } else {
            (c as u16, new_idx)
        };

        nodes.push(ResDicNode {
            ref_bit: insert_bit,
            idx_left,
            idx_right,
            key: key.clone(),
        });

        if p == 0 {
            nodes[0].idx_left = new_idx;
        } else if get_bit(kb, nodes[p].ref_bit) == 0 {
            nodes[p].idx_left = new_idx;
        } else {
            nodes[p].idx_right = new_idx;
        }
    }

    nodes
}

/// Simulates Nintendo Switch `nn::util::ResDic::FindIndex(key)` to verify our built trie.
pub fn find_index(nodes: &[ResDicNode], key: &str) -> Option<usize> {
    if nodes.len() <= 1 {
        return None;
    }
    let kb = key.as_bytes();
    let mut parent = 0usize;
    let mut cur = nodes[0].idx_left as usize;
    while nodes[cur].ref_bit > nodes[parent].ref_bit {
        parent = cur;
        let bit = get_bit(kb, nodes[cur].ref_bit);
        cur = if bit == 0 {
            nodes[cur].idx_left as usize
        } else {
            nodes[cur].idx_right as usize
        };
    }
    if cur > 0 && nodes[cur].key == key {
        Some(cur - 1)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn res_dic_finds_every_key() {
        let keys: Vec<String> = vec![
            "peach_all_root",
            "skl_root",
            "hip_1",
            "hip_2",
            "leg_l1",
            "leg_l2",
            "ankle_l1",
            "leg_r1",
            "leg_r2",
            "ankle_r1",
            "mat_player_body",
            "mat_player_eye",
            "mat_player_eyelash",
            "pCylinder1__mat_player_body",
            "polySurface9__mat_player_body",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let nodes = build_res_dic(&keys);
        for (i, k) in keys.iter().enumerate() {
            assert_eq!(find_index(&nodes, k), Some(i), "key {k}");
        }
        assert_eq!(find_index(&nodes, "does_not_exist"), None);
    }
}
