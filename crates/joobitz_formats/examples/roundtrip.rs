//! Reads a raw BFRES and writes it back, for comparing the writer's output with the original.
use joobitz_formats::bfres::BfresFile;

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let (Some(input), Some(output)) = (args.next(), args.next()) else {
        anyhow::bail!("usage: roundtrip <in.bfres> <out.bfres>");
    };
    let file = BfresFile::from_bytes(&std::fs::read(input)?)?;
    std::fs::write(output, file.to_bytes()?)?;
    Ok(())
}
