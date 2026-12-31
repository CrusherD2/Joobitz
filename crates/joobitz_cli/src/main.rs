//! `joobitz-cli` — High-speed native bridge for the Joobitz Blender Add-on and batch scripting.
//!
//! Commands:
//! - `inspect <file.szs|file.bfres>` — Print JSON summary of models, shapes, materials, textures, anims, BFSHA
//! - `export-exchange <in.szs|bfres> <out.jbtz> [--textures-dir <dir>]` — Convert NSMBU DX SZS/BFRES -> `.jbtz` + PNG textures for Blender
//! - `import-exchange <in.jbtz> <out.szs|bfres> [--template <orig.szs>] [--ref-skeleton <ref.szs>] [--textures-dir <dir>] [--straighten-legs] [--pelvis <Y>] [--lift <H>] [--nudge <DEG>]` — Convert `.jbtz` from Blender -> NSMBU DX `.Nin_NX_NVN.szs` / `.bfres`!
//! - `import-anim-exchange <in.jbtz> <out.szs|bfres> [--template <orig_anm.szs>]` — Merge/write skeletal + vis + mat anims into an animation `.szs`!
//! - `fix-skeleton <in.szs> <ref.szs> <out.szs> [--straighten-legs] [--pelvis <Y>] [--lift <H>] [--nudge <DEG>]` — Direct skeleton axis alignment!

use anyhow::{Context, Result, bail};
use joobitz_formats::bfres::skeleton_fix::{SkeletonFixOptions, fix_model_skeleton};
use joobitz_formats::bntx::{BntxFile, BntxFormat, BntxTexture};
use joobitz_formats::exchange::ExchangeScene;
use joobitz_formats::NsmbuPackage;
use std::path::PathBuf;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        print_usage();
        return Ok(());
    }

    match args[0].as_str() {
        "inspect" => cmd_inspect(&args[1..]),
        "export-exchange" => cmd_export_exchange(&args[1..]),
        "import-exchange" => cmd_import_exchange(&args[1..]),
        "import-anim-exchange" => cmd_import_anim_exchange(&args[1..]),
        "fix-skeleton" => cmd_fix_skeleton(&args[1..]),
        _ => {
            print_usage();
            bail!("unknown subcommand {:?}", args[0]);
        }
    }
}

fn print_usage() {
    eprintln!("joobitz-cli — NSMBU Deluxe model/animation/texture converter & Blender bridge");
    eprintln!("Commands:");
    eprintln!("  inspect <file.szs|bfres>");
    eprintln!("  export-exchange <in.szs|bfres> <out.jbtz> [--textures-dir <dir>]");
    eprintln!("  import-exchange <in.jbtz> <out.szs|bfres> [--template <orig.szs>] [--ref-skeleton <ref.szs>] [--textures-dir <dir>] [--straighten-legs] [--pelvis <Y>] [--lift <H>] [--nudge <DEG>]");
    eprintln!("  import-anim-exchange <in.jbtz> <out.szs|bfres> [--template <orig_anm.szs>]");
    eprintln!("  fix-skeleton <in.szs> <ref.szs> <out.szs> [--straighten-legs] [--pelvis <Y>] [--lift <H>] [--nudge <DEG>]");
}

fn cmd_inspect(args: &[String]) -> Result<()> {
    let path = args.first().context("missing input path")?;
    let pkg = NsmbuPackage::open_file(path)?;
    let summary = serde_json::json!({
        "name": pkg.bfres.name,
        "version": format!("{}.{}.{}", pkg.bfres.version.major, pkg.bfres.version.minor, pkg.bfres.version.micro),
        "is_szs": pkg.is_szs_compressed,
        "models": pkg.bfres.models.iter().map(|m| serde_json::json!({
            "name": m.name,
            "bones": m.skeleton.bones.len(),
            "shapes": m.shapes.iter().map(|s| serde_json::json!({
                "name": s.name,
                "skin_count": s.skin_count,
                "material": m.materials.get(s.material_index).map(|mt| mt.name.as_str()).unwrap_or(""),
                "vertices": m.vertex_buffers.get(s.vertex_buffer_index).map(|v| v.vertex_count).unwrap_or(0),
            })).collect::<Vec<_>>(),
            "materials": m.materials.iter().map(|mt| mt.name.clone()).collect::<Vec<_>>(),
        })).collect::<Vec<_>>(),
        "skeletal_anims": pkg.bfres.skeletal_anims.iter().map(|a| serde_json::json!({
            "name": a.name,
            "frame_count": a.frame_count,
            "looping": a.looping,
            "bones": a.bones.len(),
        })).collect::<Vec<_>>(),
        "material_anims": pkg.bfres.material_anims.iter().map(|a| serde_json::json!({
            "name": a.name,
            "frame_count": a.frame_count,
            "kind": format!("{:?}", a.kind),
        })).collect::<Vec<_>>(),
        "bone_vis_anims": pkg.bfres.bone_vis_anims.iter().map(|a| serde_json::json!({
            "name": a.name,
            "frame_count": a.frame_count,
            "bones": a.bone_names.len(),
        })).collect::<Vec<_>>(),
        "textures": pkg.bfres.bntx.as_ref().map(|b| b.textures.iter().map(|t| serde_json::json!({
            "name": t.name,
            "width": t.width,
            "height": t.height,
            "format": t.format.label(),
        })).collect::<Vec<_>>()).unwrap_or_default(),
        "bfsha_models": pkg.bfsha.as_ref().map(|s| s.shader_models.iter().map(|m| m.name.clone()).collect::<Vec<_>>()).unwrap_or_default(),
    });
    println!("{}", serde_json::to_string_pretty(&summary)?);
    Ok(())
}

fn cmd_export_exchange(args: &[String]) -> Result<()> {
    if args.len() < 2 {
        bail!("usage: export-exchange <in.szs|bfres> <out.jbtz> [--textures-dir <dir>]");
    }
    let in_path = &args[0];
    let out_path = &args[1];
    let mut tex_dir: Option<PathBuf> = None;
    let mut i = 2;
    while i < args.len() {
        if args[i] == "--textures-dir" && i + 1 < args.len() {
            tex_dir = Some(PathBuf::from(&args[i + 1]));
            i += 2;
        } else {
            i += 1;
        }
    }

    let pkg = NsmbuPackage::open_file(in_path)?;
    if let (Some(dir), Some(bntx)) = (tex_dir, &pkg.bfres.bntx) {
        std::fs::create_dir_all(&dir)?;
        for tex in &bntx.textures {
            if let Ok(rgba) = tex.decode_rgba8() {
                let safe = sanitize_filename(&tex.name);
                let out_png = dir.join(format!("{safe}.png"));
                let _ = rgba.save(out_png);
            }
        }
    }

    let scene = ExchangeScene::from_bfres(&pkg.bfres);
    let json = serde_json::to_string(&scene)?;
    std::fs::write(out_path, json)?;
    println!("Exported {} models, {} skeletal anims, {} mat anims, {} vis anims -> {}",
        scene.models.len(),
        scene.skeletal_anims.len(),
        scene.material_anims.len(),
        scene.bone_vis_anims.len(),
        out_path
    );
    Ok(())
}

fn cmd_import_exchange(args: &[String]) -> Result<()> {
    if args.len() < 2 {
        bail!("usage: import-exchange <in.jbtz> <out.szs|bfres> [options]");
    }
    let in_jbtz = &args[0];
    let out_path = &args[1];
    let mut template_path: Option<PathBuf> = None;
    let mut ref_skel_path: Option<PathBuf> = None;
    let mut tex_dir: Option<PathBuf> = None;
    let mut fix_opts = SkeletonFixOptions::default();

    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--template" if i + 1 < args.len() => {
                template_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--ref-skeleton" if i + 1 < args.len() => {
                ref_skel_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--textures-dir" if i + 1 < args.len() => {
                tex_dir = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--straighten-legs" => {
                fix_opts.straighten_legs = true;
                i += 1;
            }
            "--pelvis" if i + 1 < args.len() => {
                fix_opts.pelvis_height = args[i + 1].parse().ok();
                i += 2;
            }
            "--lift" if i + 1 < args.len() => {
                fix_opts.lift_y = args[i + 1].parse().unwrap_or(0.0);
                i += 2;
            }
            "--nudge" if i + 1 < args.len() => {
                fix_opts.gimbal_nudge_deg = args[i + 1].parse().unwrap_or(0.0);
                i += 2;
            }
            _ => i += 1,
        }
    }

    let scene: ExchangeScene = serde_json::from_str(&std::fs::read_to_string(in_jbtz)?)?;
    let mut pkg = if let Some(ref tp) = template_path {
        NsmbuPackage::open_file(tp)?
    } else {
        NsmbuPackage {
            is_szs_compressed: out_path.ends_with(".szs"),
            sarc: if out_path.ends_with(".szs") {
                Some(joobitz_formats::sarc::SarcArchive::default())
            } else {
                None
            },
            bfres_entry_name: "output.bfres".to_string(),
            bfres: joobitz_formats::bfres::BfresFile::default(),
            bfsha_entry_name: None,
            bfsha: None,
        }
    };

    let ref_skel = if let Some(ref rp) = ref_skel_path {
        let rpkg = NsmbuPackage::open_file(rp)?;
        rpkg.bfres.models.first().map(|m| m.skeleton.clone())
    } else {
        pkg.bfres.models.first().map(|m| m.skeleton.clone())
    };

    if !scene.models.is_empty() {
        let mut new_models = scene.into_bfres_models(Some(&pkg.bfres));
        if let Some(ref rskel) = ref_skel {
            for m in &mut new_models {
                let rep = fix_model_skeleton(m, rskel, &fix_opts);
                eprintln!(
                    "Aligned skeleton {:?}: {} bones aligned, {} custom bones",
                    m.name,
                    rep.bones_aligned,
                    rep.custom_bones_inherited.len()
                );
            }
        }
        // Replace matching models by name or replace the full list if count matches
        for nm in new_models {
            if let Some(existing) = pkg.bfres.models.iter_mut().find(|m| m.name == nm.name) {
                *existing = nm;
            } else if pkg.bfres.models.len() == 1 && scene.models.len() == 1 {
                pkg.bfres.models[0] = nm;
            } else {
                pkg.bfres.models.push(nm);
            }
        }
    }

    // Merge animations if present
    for anim in scene.into_bfres_skeletal_anims() {
        if let Some(ex) = pkg.bfres.skeletal_anims.iter_mut().find(|a| a.name == anim.name) {
            *ex = anim;
        } else {
            pkg.bfres.skeletal_anims.push(anim);
        }
    }
    for ma in scene.material_anims {
        if let Some(ex) = pkg.bfres.material_anims.iter_mut().find(|a| a.name == ma.name) {
            *ex = ma;
        } else {
            pkg.bfres.material_anims.push(ma);
        }
    }
    for va in scene.bone_vis_anims {
        if let Some(ex) = pkg.bfres.bone_vis_anims.iter_mut().find(|a| a.name == va.name) {
            *ex = va;
        } else {
            pkg.bfres.bone_vis_anims.push(va);
        }
    }

    // Pack any PNG textures from `--textures-dir` into embedded `textures.bntx`
    if let Some(dir) = tex_dir {
        if dir.is_dir() {
            let bntx = pkg.bfres.bntx.get_or_insert_with(BntxFile::default);
            for entry in std::fs::read_dir(&dir)? {
                let entry = entry?;
                let p = entry.path();
                if p.extension().and_then(|e| e.to_str()).map(|s| s.eq_ignore_ascii_case("png")).unwrap_or(false) {
                    let stem = p.file_stem().unwrap().to_string_lossy().into_owned();
                    let bytes = std::fs::read(&p)?;
                    // Preserve existing format if replacing, else BC3_SRGB for alpha-safe color
                    let fmt = bntx
                        .get(&stem)
                        .map(|t| t.format)
                        .unwrap_or(BntxFormat::Bc3Srgb);
                    let tex = BntxTexture::from_image_bytes(stem.clone(), &bytes, fmt, true)?;
                    if let Some(ex) = bntx.get_mut(&stem) {
                        *ex = tex;
                    } else {
                        bntx.textures.push(tex);
                    }
                }
            }
        }
    }

    pkg.save_file(out_path)?;
    println!("Wrote NSMBU DX package -> {out_path}");
    Ok(())
}

fn cmd_import_anim_exchange(args: &[String]) -> Result<()> {
    cmd_import_exchange(args)
}

fn cmd_fix_skeleton(args: &[String]) -> Result<()> {
    if args.len() < 3 {
        bail!("usage: fix-skeleton <in.szs> <ref.szs> <out.szs> [options]");
    }
    let mut opts = SkeletonFixOptions::default();
    let mut i = 3;
    while i < args.len() {
        match args[i].as_str() {
            "--straighten-legs" => {
                opts.straighten_legs = true;
                i += 1;
            }
            "--pelvis" if i + 1 < args.len() => {
                opts.pelvis_height = args[i + 1].parse().ok();
                i += 2;
            }
            "--lift" if i + 1 < args.len() => {
                opts.lift_y = args[i + 1].parse().unwrap_or(0.0);
                i += 2;
            }
            "--nudge" if i + 1 < args.len() => {
                opts.gimbal_nudge_deg = args[i + 1].parse().unwrap_or(0.0);
                i += 2;
            }
            _ => i += 1,
        }
    }
    let mut pkg = NsmbuPackage::open_file(&args[0])?;
    let ref_pkg = NsmbuPackage::open_file(&args[1])?;
    let rskel = &ref_pkg
        .bfres
        .models
        .first()
        .context("reference package has no models")?
        .skeleton;
    for m in &mut pkg.bfres.models {
        let rep = fix_model_skeleton(m, rskel, &opts);
        println!(
            "Fixed {:?}: aligned {} bones, {} custom bones, top_root={:?}",
            m.name,
            rep.bones_aligned,
            rep.custom_bones_inherited.len(),
            rep.inserted_top_root
        );
    }
    pkg.save_file(&args[2])?;
    Ok(())
}

fn sanitize_filename(name: &str) -> String {
    name.chars()
        .map(|c| if matches!(c, '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*') { '_' } else { c })
        .collect()
}
