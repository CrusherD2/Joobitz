//! Renders sounds of a Sound.bfsar to WAV files, for comparing with the game or another player.
use joobitz_formats::audio::{bfsar::BfsarArchive, synth};

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [archive, out, names @ ..] = args.as_slice() else {
        anyhow::bail!("usage: sound_dump <Sound.bfsar> <out folder | -> [sound names; default all]");
    };
    let mut archive = BfsarArchive::open(archive)?;
    let start = std::time::Instant::now();
    let (mut ok, mut failed) = (0, std::collections::BTreeMap::<String, Vec<String>>::new());
    for i in 0..archive.sounds.len() {
        let label = archive.sounds[i].label.clone();
        if !names.is_empty() && !names.contains(&label) {
            continue;
        }
        let t = std::time::Instant::now();
        match synth::render(&mut archive, i) {
            Ok(sound) => {
                ok += 1;
                if t.elapsed().as_secs_f32() > 1.0 {
                    println!("slow: {label} {:?} {} s", t.elapsed(), sound.samples.len() / 96000);
                }
                if out != "-" {
                    std::fs::write(format!("{out}/{label}.wav"), sound.to_wav_bytes())?;
                }
            }
            Err(e) => failed.entry(format!("{e:#}")).or_default().push(label),
        }
    }
    println!("rendered {ok} in {:?}", start.elapsed());
    for (reason, labels) in failed {
        println!("{} failed: {reason} (e.g. {:?})", labels.len(), &labels[..labels.len().min(4)]);
    }
    Ok(())
}
