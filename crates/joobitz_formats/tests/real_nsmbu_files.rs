use joobitz_formats::audio::bfsar::BfsarArchive;
use joobitz_formats::audio::bfwav::BfwavFile;
use joobitz_formats::bfres::anim::{evaluate_bone_vis_anim, evaluate_material_anim, evaluate_skeletal_anim, make_step_bool_curve};
use joobitz_formats::bfres::skeleton_fix::{SkeletonFixOptions, fix_model_skeleton};
use joobitz_formats::bfres::{BoneVisAnim, MaterialAnim, MaterialAnimEntry, MaterialAnimKind};
use joobitz_formats::bntx::{BntxFormat, BntxTexture};
use joobitz_formats::exchange::ExchangeScene;
use joobitz_formats::sarc::SarcArchive;
use joobitz_formats::NsmbuPackage;
use std::path::PathBuf;

/// Game files next to the repository, or in `JOOBITZ_TEST_FILES`. Tests skip themselves without them.
fn game_files() -> PathBuf {
    match std::env::var_os("JOOBITZ_TEST_FILES") {
        Some(path) => path.into(),
        None => PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../game-files"),
    }
}

#[test]
fn roundtrip_peach_and_mario_models_with_edits() {
    let peach_path = game_files()
        .join("UDX Tools")
        .join("Reluxe-v0.0.4-windows")
        .join("Rom")
        .join("romfs")
        .join("Model")
        .join("PeachMdl.Nin_NX_NVN.szs");
    if !peach_path.exists() {
        eprintln!("SKIP: {:?} not found", peach_path);
        return;
    }

    let mut pkg = NsmbuPackage::open_file(&peach_path).expect("open PeachMdl");
    assert_eq!(pkg.bfres.models.len(), 1);
    assert_eq!(pkg.bfres.models[0].name, "peach_model");
    assert!(pkg.bfres.bntx.is_some(), "PeachMdl should have embedded BNTX");
    assert!(pkg.bfsha.is_some(), "PeachMdl should have Wii_UBER BFSHA");

    let bfsha = pkg.bfsha.as_ref().unwrap();
    assert_eq!(bfsha.name, "Wii_UBER");
    assert_eq!(bfsha.shader_models.len(), 2);
    assert_eq!(bfsha.shader_models[0].name, "peach_model_mat_player_body");

    // 1. Add a brand new alpha-masked material (solving Switch-Toolbox limitation!)
    let mut eyelash_mat = pkg.bfres.models[0].materials[0].duplicate_as("mat_player_eyelash");
    eyelash_mat.apply_alpha_mask_preset(0.5);
    pkg.bfres.models[0].materials.push(eyelash_mat);

    // 2. Increase skin count on shape 0 to 4 (solving Switch-Toolbox skin_count=1 lock!)
    let vb_idx = pkg.bfres.models[0].shapes[0].vertex_buffer_index;
    pkg.bfres.models[0].shapes[0].skin_count = 4;
    pkg.bfres.models[0].vertex_buffers[vb_idx].set_skin_count(4);

    // 3. Add a brand new texture into embedded textures.bntx
    let img = image::RgbaImage::from_pixel(32, 32, image::Rgba([255, 128, 200, 255]));
    let new_tex = BntxTexture::from_rgba8("rosa_eyelash_Alb", &img, BntxFormat::Bc3Srgb, true)
        .expect("encode BC3 texture");
    pkg.bfres.bntx.as_mut().unwrap().textures.push(new_tex);

    // 4. Add a BoneVisAnim (FBVS)
    pkg.bfres.bone_vis_anims.push(BoneVisAnim {
        name: "peach_win_vis".to_string(),
        frame_count: 90,
        looping: false,
        bone_names: vec!["face_1".to_string(), "hair_1".to_string()],
        base_values: vec![true, true],
        curves: vec![make_step_bool_curve(1, &[(0.0, true), (30.0, false), (60.0, true)])],
    });

    // 5. Serialize -> Re-parse and verify EVERY edit!
    let saved = pkg.to_bytes().expect("serialize edited PeachMdl");
    let reloaded = NsmbuPackage::from_bytes(&saved).expect("re-parse edited PeachMdl");

    let m = &reloaded.bfres.models[0];
    assert_eq!(m.materials.len(), 3);
    assert_eq!(m.materials[2].name, "mat_player_eyelash");
    assert_eq!(m.materials[2].render_info_str("gsys_render_state_mode"), Some("mask"));
    assert_eq!(m.shapes[0].skin_count, 4);
    assert_eq!(m.vertex_buffers[vb_idx].skin_count, 4);
    assert!(reloaded.bfres.bntx.as_ref().unwrap().get("rosa_eyelash_Alb").is_some());
    assert_eq!(reloaded.bfres.bone_vis_anims.len(), 1);
    let vis_at_40 = evaluate_bone_vis_anim(&reloaded.bfres.bone_vis_anims[0], 40.0);
    assert_eq!(vis_at_40.get("hair_1"), Some(&false));
    let vis_at_70 = evaluate_bone_vis_anim(&reloaded.bfres.bone_vis_anims[0], 70.0);
    assert_eq!(vis_at_70.get("hair_1"), Some(&true));

    // 6. Verify ExchangeScene roundtrip (Blender bridge)
    let ex = ExchangeScene::from_bfres(&reloaded.bfres);
    let rebuilt_models = ex.into_bfres_models(Some(&reloaded.bfres));
    assert_eq!(rebuilt_models[0].shapes.len(), m.shapes.len());
    assert_eq!(rebuilt_models[0].materials.len(), m.materials.len());

    // 7. Verify skeleton fixer works cleanly
    let mut fixed = rebuilt_models[0].clone();
    let report = fix_model_skeleton(&mut fixed, &m.skeleton, &SkeletonFixOptions::default());
    assert_eq!(report.bones_aligned, m.skeleton.bones.len());
}

#[test]
fn roundtrip_wario_and_peach_animations_and_update_frame_count() {
    let wario_mdl_path = game_files().join("Slotted Models (MOD)").join("WarioMdl.Nin_NX_NVN.szs");
    let wario_anm_path = game_files().join("Slotted Models (MOD)").join("WarioAnm.Nin_NX_NVN.szs");
    if !wario_mdl_path.exists() || !wario_anm_path.exists() {
        eprintln!("SKIP: Wario files not found");
        return;
    }

    let mdl_pkg = NsmbuPackage::open_file(&wario_mdl_path).expect("open WarioMdl");
    let mut anm_pkg = NsmbuPackage::open_file(&wario_anm_path).expect("open WarioAnm");
    assert!(!anm_pkg.bfres.skeletal_anims.is_empty());

    // Evaluate an animation against Wario's model skeleton
    let wait_anim = anm_pkg
        .bfres
        .skeletal_anims
        .iter_mut()
        .find(|a| a.name == "KB_wait")
        .expect("KB_wait present");
    let world = evaluate_skeletal_anim(&mdl_pkg.bfres.models[0].skeleton, wait_anim, 15.0);
    assert_eq!(world.len(), mdl_pkg.bfres.models[0].skeleton.bones.len());

    // Change frame count (e.g. 160 -> 90) and verify round-trip updates immediately!
    wait_anim.frame_count = 90;
    let saved = anm_pkg.to_bytes().expect("write WarioAnm");
    let reloaded = NsmbuPackage::from_bytes(&saved).expect("reload WarioAnm");
    let reloaded_wait = reloaded
        .bfres
        .skeletal_anims
        .iter()
        .find(|a| a.name == "KB_wait")
        .unwrap();
    assert_eq!(reloaded_wait.frame_count, 90);
}

#[test]
fn read_vanilla_fbvs_and_fmaa_from_jyotyu_pack() {
    let pack_path = game_files()
        .join("UDX Tools")
        .join("Reluxe-v0.0.4-windows")
        .join("Rom")
        .join("romfs")
        .join("Pack")
        .join("jyotyuActorPack.pack");
    if !pack_path.exists() {
        eprintln!("SKIP: jyotyuActorPack.pack not found");
        return;
    }
    let pack = SarcArchive::from_bytes(&std::fs::read(&pack_path).unwrap()).unwrap();

    // Check MarioMdl FMAA
    let mario_pkg = NsmbuPackage::from_bytes(pack.get("Model/MarioMdl.Nin_NX_NVN.szs").unwrap()).unwrap();
    assert_eq!(mario_pkg.bfres.models.len(), 12);
    assert_eq!(mario_pkg.bfres.material_anims.len(), 37);
    let goal_ftp = mario_pkg
        .bfres
        .material_anims
        .iter()
        .find(|a| a.name == "PH_goal_puton_cap_ftp")
        .expect("PH_goal_puton_cap_ftp");
    assert_eq!(goal_ftp.kind, MaterialAnimKind::TexturePattern);
    let eval = evaluate_material_anim(goal_ftp, 10.0);
    assert!(!eval.texture_overrides.is_empty());

    // Check EF_HipdropEX FBVS
    let ef_pkg = NsmbuPackage::from_bytes(pack.get("Model/EF_HipdropEX.Nin_NX_NVN.szs").unwrap()).unwrap();
    assert_eq!(ef_pkg.bfres.bone_vis_anims.len(), 2);
    assert_eq!(ef_pkg.bfres.bone_vis_anims[0].name, "EF_HipdropEXFB");

    // Roundtrip a custom MaterialAnim with Material Visibility
    let mut custom_vis = MaterialAnim {
        name: "mat_cap_vis_fvm".to_string(),
        frame_count: 60,
        looping: false,
        kind: MaterialAnimKind::Visibility,
        texture_names: Vec::new(),
        entries: vec![MaterialAnimEntry {
            material_name: "mat_player_hat".to_string(),
            tex_patterns: Vec::new(),
            param_tracks: Vec::new(),
            visibility_base: Some(true),
            visibility_curve: Some(make_step_bool_curve(0, &[(0.0, true), (20.0, false), (45.0, true)])),
        }],
    };
    let mut test_pkg = ef_pkg;
    test_pkg.bfres.material_anims.push(custom_vis.clone());
    let re = NsmbuPackage::from_bytes(&test_pkg.to_bytes().unwrap()).unwrap();
    let fvm = re.bfres.material_anims.iter().find(|a| a.name == "mat_cap_vis_fvm").unwrap();
    let e25 = evaluate_material_anim(fvm, 25.0);
    assert_eq!(e25.material_visibility.get("mat_player_hat"), Some(&false));
    let _ = &mut custom_vis;
}

#[test]
fn read_sound_bfsar_and_dsp_adpcm_roundtrip() {
    let bfsar_path = game_files()
        .join("UDX Tools")
        .join("Reluxe-v0.0.4-windows")
        .join("Rom")
        .join("romfs")
        .join("Sound")
        .join("Sound.bfsar");
    if !bfsar_path.exists() {
        eprintln!("SKIP: Sound.bfsar not found");
        return;
    }

    let mut bfsar = BfsarArchive::open(&bfsar_path).expect("open Sound.bfsar");
    assert!(bfsar.sounds.len() > 3000);
    assert!(bfsar.wave_archives.len() > 100);

    // Find a valid internal wave archive and decode its first BFWAV -> WAV -> re-encode BFWAV -> decode!
    let mut decoded_any = false;
    let war_ids: Vec<u32> = bfsar.wave_archives.iter().map(|w| w.file_id).collect();
    for fid in war_ids {
        if let Ok(wav) = bfsar.decode_wave(fid, 0) {
            if wav.sample_count > 100 && !wav.channels.is_empty() {
                let riff = wav.to_wav_bytes();
                let reencoded = BfwavFile::from_wav_bytes(&riff, None).expect("encode DSP-ADPCM BFWAV");
                let reparsed = BfwavFile::from_bytes(&reencoded.raw_bytes).expect("reparse BFWAV");
                assert_eq!(reparsed.sample_count, wav.sample_count);
                assert_eq!(reparsed.sample_rate, wav.sample_rate);
                assert_eq!(reparsed.channels.len(), wav.channels.len());
                decoded_any = true;
                break;
            }
        }
    }
    assert!(decoded_any, "should decode and roundtrip at least one BFWAV from Sound.bfsar");
}
