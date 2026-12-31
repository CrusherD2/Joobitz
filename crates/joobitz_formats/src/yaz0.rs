//! Nintendo Yaz0 compression and decompression (used by `.Nin_NX_NVN.szs`).

use anyhow::{Context, Result, bail};

pub const MAGIC: &[u8; 4] = b"Yaz0";

pub fn is_yaz0(data: &[u8]) -> bool {
    data.len() >= 16 && &data[0..4] == MAGIC
}

/// Decompresses a Yaz0-encoded buffer. If the buffer does not start with `Yaz0`, returns an error.
pub fn decompress(data: &[u8]) -> Result<Vec<u8>> {
    if !is_yaz0(data) {
        bail!("data does not start with Yaz0 magic");
    }
    let uncompressed_size = u32::from_be_bytes(data[4..8].try_into().unwrap()) as usize;
    let mut out = Vec::with_capacity(uncompressed_size);
    let mut src = 16usize;
    let mut valid_bits = 0u8;
    let mut code_byte = 0u8;

    while out.len() < uncompressed_size {
        if valid_bits == 0 {
            code_byte = *data.get(src).context("unexpected EOF in Yaz0 code byte")?;
            src += 1;
            valid_bits = 8;
        }
        if (code_byte & 0x80) != 0 {
            let b = *data.get(src).context("unexpected EOF in Yaz0 literal")?;
            src += 1;
            out.push(b);
        } else {
            let b1 = *data.get(src).context("unexpected EOF in Yaz0 match b1")?;
            let b2 = *data
                .get(src + 1)
                .context("unexpected EOF in Yaz0 match b2")?;
            src += 2;
            let dist = (((b1 & 0x0F) as usize) << 8) | (b2 as usize);
            let copy_dist = dist + 1;
            if copy_dist > out.len() {
                bail!(
                    "invalid Yaz0 back-reference distance {} at output offset {}",
                    copy_dist,
                    out.len()
                );
            }
            let mut count = (b1 >> 4) as usize;
            if count == 0 {
                let b3 = *data
                    .get(src)
                    .context("unexpected EOF in Yaz0 extended length")?;
                src += 1;
                count = b3 as usize + 0x12;
            } else {
                count += 2;
            }
            let mut copy_src = out.len() - copy_dist;
            for _ in 0..count {
                if out.len() >= uncompressed_size {
                    break;
                }
                let byte = out[copy_src];
                out.push(byte);
                copy_src += 1;
            }
        }
        code_byte <<= 1;
        valid_bits -= 1;
    }

    Ok(out)
}

/// Fast hash-chain Yaz0 compressor (good compression ratio, fast on multi-MB BFRES/SARC files).
/// `alignment` is written to header bytes 8..12 (Nintendo tools commonly write 0 or 0x1000).
pub fn compress(data: &[u8]) -> Vec<u8> {
    compress_with_alignment(data, 0)
}

pub fn compress_with_alignment(data: &[u8], alignment: u32) -> Vec<u8> {
    const WINDOW: usize = 0x1000; // max distance 4096 (dist = 0..=4095)
    const MAX_MATCH: usize = 0x111; // 273 bytes
    const HASH_BITS: usize = 15;
    const HASH_SIZE: usize = 1 << HASH_BITS;
    const HASH_MASK: usize = HASH_SIZE - 1;
    const MAX_CHAIN: usize = 64;

    let len = data.len();
    let mut out = Vec::with_capacity(len / 2 + 64);
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&(len as u32).to_be_bytes());
    out.extend_from_slice(&alignment.to_be_bytes());
    out.extend_from_slice(&0u32.to_be_bytes());

    if len == 0 {
        return out;
    }

    let mut head = vec![u32::MAX; HASH_SIZE];
    let mut prev = vec![u32::MAX; len];

    let hash3 = |p: usize| -> usize {
        if p + 2 >= len {
            return 0;
        }
        let v = ((data[p] as usize) << 10) ^ ((data[p + 1] as usize) << 5) ^ (data[p + 2] as usize);
        v & HASH_MASK
    };

    let insert = |p: usize, head: &mut [u32], prev: &mut [u32]| {
        if p + 2 < len {
            let h = hash3(p);
            prev[p] = head[h];
            head[h] = p as u32;
        }
    };

    let find_match = |p: usize, head: &[u32], prev: &[u32]| -> (usize, usize) {
        if p + 2 >= len {
            return (0, 0);
        }
        let h = hash3(p);
        let mut cur = head[h];
        let min_pos = p.saturating_sub(WINDOW);
        let max_len = (len - p).min(MAX_MATCH);
        let mut best_len = 2usize;
        let mut best_dist = 0usize;
        let mut steps = 0usize;

        while cur != u32::MAX && steps < MAX_CHAIN {
            let c = cur as usize;
            if c < min_pos {
                break;
            }
            if data[c + best_len] == data[p + best_len] && data[c] == data[p] {
                let mut mlen = 0usize;
                while mlen < max_len && data[c + mlen] == data[p + mlen] {
                    mlen += 1;
                }
                if mlen > best_len {
                    best_len = mlen;
                    best_dist = p - c;
                    if best_len == max_len {
                        break;
                    }
                }
            }
            cur = prev[c];
            steps += 1;
        }

        if best_len >= 3 {
            (best_len, best_dist)
        } else {
            (0, 0)
        }
    };

    let mut pos = 0usize;
    let mut group_buf = Vec::with_capacity(24);
    while pos < len {
        let mut code_byte = 0u8;
        group_buf.clear();

        for bit in 0..8 {
            if pos >= len {
                break;
            }
            let (mut mlen, mut mdist) = find_match(pos, &head, &prev);
            insert(pos, &mut head, &mut prev);

            // Lazy evaluation: check if pos + 1 has a strictly better match.
            if mlen >= 3 && mlen < MAX_MATCH && pos + 1 < len {
                let (next_len, _) = find_match(pos + 1, &head, &prev);
                if next_len > mlen + 1 {
                    mlen = 0;
                    mdist = 0;
                }
            }

            if mlen >= 3 {
                let d = mdist - 1;
                if mlen >= 0x12 {
                    group_buf.push(((d >> 8) & 0x0F) as u8);
                    group_buf.push((d & 0xFF) as u8);
                    group_buf.push((mlen - 0x12) as u8);
                } else {
                    group_buf.push((((mlen - 2) << 4) | ((d >> 8) & 0x0F)) as u8);
                    group_buf.push((d & 0xFF) as u8);
                }
                for i in 1..mlen {
                    insert(pos + i, &mut head, &mut prev);
                }
                pos += mlen;
            } else {
                code_byte |= 1 << (7 - bit);
                group_buf.push(data[pos]);
                pos += 1;
            }
        }

        out.push(code_byte);
        out.extend_from_slice(&group_buf);
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_yaz0() {
        let mut src = Vec::new();
        for i in 0..5000u32 {
            src.extend_from_slice(b"NSMBU_DX_JOOBITZ_TEST_BLOCK_");
            src.extend_from_slice(&(i % 17).to_le_bytes());
        }
        let comp = compress(&src);
        assert!(comp.len() < src.len() / 4);
        let dec = decompress(&comp).unwrap();
        assert_eq!(dec, src);
    }
}
