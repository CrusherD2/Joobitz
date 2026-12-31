//! Sequence (`FSEQ`) bytecode.
//!
//! `[a2 if] [a3/a4/a5 time] [a0 random | a1 variable] op args`: notes are 0x00-0x7F with a velocity
//! and a variable-length duration, 0xB0-0xDF take one byte, 0xE0-0xEF an i16, 0xF0 is extended.

use super::bfsar::Bytes;
use anyhow::{Context, Result, bail};

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Arg {
    None,
    Value(i32),
    Random(i32, i32),
    Variable(u8),
}

#[derive(Debug, Clone, Copy)]
pub struct Command {
    pub offset: usize,
    pub size: usize,
    /// Runs only when the last comparison was true.
    pub conditional: bool,
    pub op: u8,
    /// Extended opcode, for `op == 0xF0`.
    pub ex: u8,
    /// Note velocity, track number or variable number.
    pub first: u8,
    pub arg: Arg,
    pub target: usize,
}

#[derive(Clone, Copy)]
enum Kind {
    U8,
    I8,
    I16,
    U16,
    VarLen,
    Random,
    Variable,
}

/// The bytecode of an FSEQ file.
pub fn sequence_data(file: &[u8]) -> Result<&[u8]> {
    if file.get(..4) != Some(b"FSEQ") {
        bail!("not a sequence (FSEQ) file");
    }
    let (at, size) = Bytes(file).block(0x5000)?.context("sequence has no DATA block")?;
    file.get(at + 8..at + size).context("sequence data out of bounds")
}

fn read_arg(r: Bytes, p: &mut usize, kind: Kind) -> Result<Arg> {
    let at = *p;
    let (arg, size) = match kind {
        Kind::U8 => (Arg::Value(r.u8(at)? as i32), 1),
        Kind::I8 => (Arg::Value(r.u8(at)? as i8 as i32), 1),
        Kind::I16 => (Arg::Value(r.u16(at)? as i16 as i32), 2),
        Kind::U16 => (Arg::Value(r.u16(at)? as i32), 2),
        Kind::Random => (Arg::Random(r.u16(at)? as i16 as i32, r.u16(at + 2)? as i16 as i32), 4),
        Kind::Variable => (Arg::Variable(r.u8(at)?), 1),
        Kind::VarLen => {
            let (mut v, mut n) = (0u32, 0);
            loop {
                let b = r.u8(at + n)?;
                n += 1;
                v = (v << 7) | (b & 0x7F) as u32;
                if b & 0x80 == 0 {
                    break;
                }
            }
            (Arg::Value(v as i32), n)
        }
    };
    *p += size;
    Ok(arg)
}

pub fn decode(data: &[u8], offset: usize) -> Result<Command> {
    let r = Bytes(data);
    let mut p = offset;
    let next = |p: &mut usize| -> Result<u8> {
        *p += 1;
        r.u8(*p - 1)
    };
    let mut c = Command {
        offset,
        size: 0,
        conditional: false,
        op: next(&mut p)?,
        ex: 0,
        first: 0,
        arg: Arg::None,
        target: 0,
    };
    if c.op == 0xA2 {
        c.conditional = true;
        c.op = next(&mut p)?;
    }
    let mut time = None;
    if let 0xA3..=0xA5 = c.op {
        time = Some([Kind::I16, Kind::Random, Kind::Variable][(c.op - 0xA3) as usize]);
        c.op = next(&mut p)?;
    }
    let mut prefix = None;
    if let 0xA0 | 0xA1 = c.op {
        prefix = Some(if c.op == 0xA0 { Kind::Random } else { Kind::Variable });
        c.op = next(&mut p)?;
    }
    let main = |default| prefix.unwrap_or(default);
    match c.op {
        0x00..=0x7F => {
            c.first = next(&mut p)?;
            c.arg = read_arg(r, &mut p, main(Kind::VarLen))?;
        }
        0x80 | 0x81 => c.arg = read_arg(r, &mut p, main(Kind::VarLen))?,
        0x88..=0x8A => {
            if c.op == 0x88 {
                c.first = next(&mut p)?;
            }
            c.target = r.u16(p)? as usize | (r.u8(p + 2)? as usize) << 16;
            p += 3;
        }
        0xC3 | 0xC4 => c.arg = read_arg(r, &mut p, main(Kind::I8))?,
        0xB0..=0xDF => c.arg = read_arg(r, &mut p, main(Kind::U8))?,
        0xE0..=0xEF => c.arg = read_arg(r, &mut p, main(Kind::I16))?,
        0xF0 => {
            c.ex = next(&mut p)?;
            match c.ex >> 4 {
                0xA | 0xB => c.arg = read_arg(r, &mut p, Kind::U8)?,
                0xE => c.arg = read_arg(r, &mut p, main(Kind::U16))?,
                0x8 | 0x9 => {
                    c.first = next(&mut p)?;
                    c.arg = read_arg(r, &mut p, main(Kind::I16))?;
                }
                _ => {}
            }
        }
        0xFE => c.arg = read_arg(r, &mut p, Kind::U16)?,
        _ => {}
    }
    if let Some(kind) = time {
        read_arg(r, &mut p, kind)?;
    }
    c.size = p - offset;
    Ok(c)
}
