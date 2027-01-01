//! Drives the whole window off-screen with real game files, found next to the repository or in
//! `JOOBITZ_TEST_FILES`. Without them these tests skip themselves. Set `JOOBITZ_SHOTS` to a folder
//! to keep a picture of each step.

use crate::app::JoobitzApp;
use egui::{Key, Modifiers, Pos2, Vec2};
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use std::path::PathBuf;
use std::time::{Duration, Instant};

struct Ui {
    harness: Harness<'static, JoobitzApp>,
    name: &'static str,
}

fn game_file(path: &str) -> Option<PathBuf> {
    let root = std::env::var_os("JOOBITZ_TEST_FILES").map_or_else(
        || PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../game-files"),
        PathBuf::from,
    );
    let path = root.join(path);
    if !path.exists() {
        eprintln!("SKIPPED: {} not found", path.display());
        return None;
    }
    Some(path)
}

const MODEL: &str = "Slotted Models (MOD)/WarioMdl.Nin_NX_NVN.szs";
const WALUIGI: &str = "Slotted Models (MOD)/WaluigiMdl.Nin_NX_NVN.szs";
const MARIO: &str = "Slotted Models (MOD)/MarioSlotMdl.Nin_NX_NVN.szs";
const ANIMATIONS: &str = "Slotted Models (MOD)/WarioAnm.Nin_NX_NVN.szs";
const MENUS: &str = "UDX Tools/Reluxe-v0.0.4-windows/Rom/romfs/Pack/Layout.pack";
const SOUND: &str = "UDX Tools/Reluxe-v0.0.4-windows/Rom/romfs/Sound/Sound.bfsar";

impl Ui {
    fn new(name: &'static str) -> Self {
        let harness = Harness::builder()
            .with_size(Vec2::new(1440.0, 860.0))
            .with_accessibility_check(false)
            .wgpu()
            .build_eframe(|cc| JoobitzApp::new(cc, None));
        Self { harness, name }
    }

    fn steps(&mut self) {
        self.harness.run_steps(4);
    }

    fn shot(&mut self, step: &str) {
        self.steps();
        if let Some(folder) = std::env::var_os("JOOBITZ_SHOTS") {
            let image = self.harness.render().unwrap();
            image.save(PathBuf::from(folder).join(format!("{}_{step}.png", self.name))).unwrap();
        }
    }

    fn click(&mut self, label: &str) {
        self.harness.get_by_label(label).click();
        self.steps();
    }

    fn click_at(&mut self, x: f32, y: f32) {
        self.harness.hover_at(Pos2::new(x, y));
        self.harness.step();
        self.harness.drag_at(Pos2::new(x, y));
        self.harness.step();
        self.harness.drop_at(Pos2::new(x, y));
        self.steps();
    }

    fn official_icons(&mut self, menus: PathBuf) {
        self.harness.state_mut().load_game_art(menus);
        let start = Instant::now();
        while !self.harness.state().has_game_art() {
            assert!(start.elapsed() < Duration::from_secs(30), "no game art");
            std::thread::sleep(Duration::from_millis(20));
            self.steps();
        }
    }

    fn press(&mut self, modifiers: Modifiers, key: Key) {
        self.harness.key_press_modifiers(modifiers, key);
        self.steps();
    }

    fn has(&self, text: &str) -> bool {
        self.harness.query_all_by_label_contains(text).next().is_some()
    }

    fn wait_for(&mut self, what: &str, done: impl Fn(&JoobitzApp) -> bool) {
        let start = Instant::now();
        while !done(self.harness.state()) {
            assert!(start.elapsed() < Duration::from_secs(30), "timed out waiting for {what}");
            std::thread::sleep(Duration::from_millis(20));
            self.harness.step();
        }
    }
}

#[test]
fn reload_and_close_ask_about_unsaved_changes() {
    let (Some(model), Some(animations)) = (game_file(MODEL), game_file(ANIMATIONS)) else { return };
    let mut ui = Ui::new("files");
    ui.shot("empty");
    ui.harness.state_mut().open_any_file(&model);
    ui.harness.state_mut().open_any_file(&animations);
    ui.click("File");
    ui.shot("menu");
    ui.press(Modifiers::NONE, Key::Escape);

    // Nothing changed: reloads at once, and the camera stays where it was.
    ui.harness.state_mut().camera.orbit(200.0, 50.0);
    let yaw = ui.harness.state().camera.yaw;
    ui.press(Modifiers::COMMAND, Key::R);
    assert!(ui.has("Reloaded WarioMdl.Nin_NX_NVN.szs, WarioAnm.Nin_NX_NVN.szs"));
    assert_eq!(ui.harness.state().camera.yaw, yaw);

    let rename = |ui: &mut Ui| {
        let app = ui.harness.state_mut();
        app.model_pkg.as_mut().unwrap().bfres.models[0].skeleton.bones[0].name = "changed".into();
        app.model_dirty = true;
    };
    let bone = |ui: &Ui| ui.harness.state().model_pkg.as_ref().unwrap().bfres.models[0].skeleton.bones[0].name.clone();
    let original = bone(&ui);
    rename(&mut ui);
    ui.press(Modifiers::COMMAND, Key::R);
    ui.shot("unsaved");
    ui.click("Cancel");
    assert_eq!(bone(&ui), "changed");
    ui.press(Modifiers::COMMAND, Key::R);
    ui.click("Discard Changes");
    assert_eq!(bone(&ui), original);
    assert!(!ui.harness.state().model_dirty);

    rename(&mut ui);
    ui.click("File");
    ui.harness.get_by_label_contains("Close All").click();
    ui.steps();
    ui.click("Discard Changes");
    ui.shot("closed");
    let app = ui.harness.state();
    assert!(app.model_pkg.is_none() && app.anim_pkg.is_none());
}

#[test]
fn viewport_gizmo_and_animation() {
    let Some(model) = game_file(MODEL) else { return };
    // `JOOBITZ_TEST_ANIM` shows another animation file in the pictures.
    let animations = std::env::var_os("JOOBITZ_TEST_ANIM").map(PathBuf::from).or_else(|| game_file(ANIMATIONS));
    let Some(animations) = animations else { return };
    let mut ui = Ui::new("view");
    ui.harness.state_mut().open_any_file(&model);
    ui.harness.state_mut().open_any_file(&animations);
    ui.steps();
    ui.click("Skeleton");
    let index = |app: &JoobitzApp| {
        app.anim_pkg.as_ref().unwrap().bfres.skeletal_anims.iter().position(|a| a.name == "KB_wait").unwrap()
    };
    let wait = index(ui.harness.state());
    let app = ui.harness.state_mut();
    app.active_ska = Some((true, wait));
    app.selected_target = crate::panels::inspector::InspectorTarget::SkeletalAnim(wait);
    app.anim_frame = 11.0;
    app.tab = crate::app::WorkspaceTab::Animations;
    ui.shot("animation");

    // Click the gizmo's X ball where it is drawn when looking from the front, then again.
    ui.press(Modifiers::NONE, Key::Num1);
    ui.harness.run_steps(30);
    assert!(ui.harness.state().camera.direction().z > 0.999);
    let gizmo = |ui: &Ui, x| crate::panels::view_gizmo::ball_at(ui.harness.state().viewport_rect, x, 0.0);
    let at = gizmo(&ui, 1.0);
    ui.click_at(at.x, at.y);
    ui.harness.run_steps(30);
    ui.shot("from_right");
    assert!(ui.harness.state().camera.direction().x > 0.999);
    let at = gizmo(&ui, 0.0);
    ui.click_at(at.x, at.y);
    ui.harness.run_steps(30);
    assert!(ui.harness.state().camera.direction().x < -0.999);
    ui.press(Modifiers::NONE, Key::Num7);
    ui.harness.run_steps(30);
    ui.shot("top");
    assert!(ui.harness.state().camera.direction().y > 0.999);
}

#[test]
fn material_inspector() {
    let Some(model) = game_file(MODEL) else { return };
    let mut ui = Ui::new("material");
    ui.harness.state_mut().open_any_file(&model);
    let app = ui.harness.state_mut();
    app.tab = crate::app::WorkspaceTab::Materials;
    app.selected_target = crate::panels::inspector::InspectorTarget::Material(0);
    ui.shot("top");
    ui.harness.set_size(Vec2::new(1440.0, 3000.0));
    ui.shot("all");
    assert!(ui.has("Shader values"));
    assert!(!ui.harness.state().model_dirty, "showing a material must not change it");
}

#[test]
fn dragging_checks_sounds() {
    let Some(sound) = game_file(SOUND) else { return };
    let mut ui = Ui::new("check");
    ui.harness.state_mut().open_any_file(&sound);
    ui.steps();
    let mut boxes: Vec<Pos2> =
        ui.harness.get_all_by_role(egui::accesskit::Role::CheckBox).map(|b| b.rect().center()).collect();
    boxes.sort_by(|a, b| a.y.total_cmp(&b.y));
    // The buttons above the list are in there too. The top box is for all sounds.
    boxes.drain(..3);
    let checked = |ui: &Ui| ui.harness.state().sound_studio.checked();
    let move_to = |ui: &mut Ui, pos: Pos2| {
        ui.harness.hover_at(pos);
        ui.steps();
    };

    ui.click_at(boxes[1].x, boxes[1].y);
    assert_eq!(checked(&ui), [1], "a click checks one");
    ui.click_at(boxes[1].x, boxes[1].y);
    assert!(checked(&ui).is_empty(), "and unchecks it");

    ui.harness.drag_at(boxes[2]);
    ui.steps();
    assert_eq!(checked(&ui), [2]);
    move_to(&mut ui, boxes[9]);
    assert_eq!(checked(&ui), (2..=9).collect::<Vec<_>>(), "also the ones a fast drag skips");
    move_to(&mut ui, boxes[6]);
    ui.shot("dragged");
    ui.harness.drop_at(boxes[6]);
    ui.steps();
    assert_eq!(checked(&ui), (2..=6).collect::<Vec<_>>(), "dragging back takes them off");
    move_to(&mut ui, boxes[9]);
    assert_eq!(checked(&ui).len(), 5, "nothing once let go");

    ui.harness.drag_at(boxes[5]);
    ui.steps();
    move_to(&mut ui, boxes[3]);
    ui.harness.drop_at(boxes[3]);
    ui.steps();
    assert_eq!(checked(&ui), [2, 6], "upward, unchecking");

    let below = Pos2::new(boxes[0].x, 845.0);
    ui.harness.drag_at(boxes[8]);
    ui.steps();
    ui.harness.hover_at(below);
    ui.harness.run_steps(120);
    ui.harness.drop_at(below);
    ui.steps();
    ui.shot("scrolled");
    let all = checked(&ui);
    assert!(all.len() > boxes.len() + 10, "scrolls past the end: {}", all.len());
    assert_eq!(all[2..], (8..all.len() + 6).collect::<Vec<_>>()[..], "without gaps");
}

#[test]
fn sounds_play_from_the_list() {
    let Some(sound) = game_file(SOUND) else { return };
    let mut ui = Ui::new("sound");
    ui.harness.state_mut().sound_studio.volume = 0.02;
    ui.harness.state_mut().open_any_file(&sound);
    ui.shot("opened");
    // That work keeps the processor busy, which would make a short sound end between two steps.
    ui.wait_for("the waves to be named", |app| app.sound_studio.knows_wave_names());
    ui.harness.get_by_role(egui::accesskit::Role::TextInput).focus();
    ui.steps();
    ui.harness.get_by_role(egui::accesskit::Role::TextInput).type_text("SE_VOC_MA_GAME_OVER");
    ui.steps();
    ui.harness.get_by_label_contains("SE_VOC_MA_GAME_OVER SEQ").click();
    ui.wait_for("the sound to play", |app| app.audio_player.progress() > 0.05);
    ui.shot("playing");
    assert!(ui.harness.state().audio_player.is_playing());
    ui.press(Modifiers::NONE, Key::Space);
    assert!(!ui.harness.state().audio_player.is_playing());
    ui.press(Modifiers::NONE, Key::Space);
    assert!(ui.harness.state().audio_player.is_playing());
    ui.press(Modifiers::COMMAND, Key::R);
    assert!(ui.has("Reloaded Sound.bfsar"));
    ui.wait_for("the waves to be named", |app| app.sound_studio.knows_wave_names());
    ui.shot("wave_names");
    ui.click("Wave Archives");
    ui.harness.get_all_by_label_contains("WARC_").nth(3).unwrap().click();
    ui.harness.run_steps(60);
    std::thread::sleep(Duration::from_millis(500));
    ui.shot("wave_archives");

    let users = ui.harness.state().sound_studio.sounds_sharing_a_wave().expect("a shared wave");
    let ctx = ui.harness.ctx.clone();
    ui.harness.state_mut().sound_studio.open_sound(users[0], &ctx);
    ui.wait_for("the sound to open", |app| app.sound_studio.shows_sound(users[0]));
    ui.shot("used_by");
    let other = ui.harness.state().sound_studio.sound_label(users[1]);
    ui.click(&other);
    ui.wait_for("the other sound to open", |app| app.sound_studio.shows_sound(users[1]));
}

#[test]
fn eyes_hide_shapes() {
    let Some(model) = game_file(MARIO) else { return };
    let mut ui = Ui::new("eyes");
    ui.harness.state_mut().open_any_file(&model);
    ui.steps();
    let most = (0..).zip(&ui.harness.state().model_pkg.as_ref().unwrap().bfres.models).max_by_key(|(_, m)| m.shapes.len());
    let (most, names) = most.map(|(i, m)| (i, m.shapes.iter().map(|s| s.name.clone()).collect::<Vec<_>>())).unwrap();
    assert!(names.len() > 2);
    ui.harness.state_mut().show_model(most);
    ui.steps();
    ui.shot("all");
    let hidden = |ui: &Ui| {
        let mut shapes: Vec<usize> = ui.harness.state().hidden_shapes.iter().map(|&(_, shape)| shape).collect();
        shapes.sort_unstable();
        shapes
    };
    let eyes: Vec<Pos2> =
        names.iter().map(|n| ui.harness.get_by_label(&format!("Hide {n}")).rect().center()).collect();
    ui.click_at(eyes[0].x, eyes[0].y);
    assert_eq!(hidden(&ui), [0]);
    ui.shot("first_hidden");
    ui.click_at(eyes[0].x, eyes[0].y);
    assert!(hidden(&ui).is_empty(), "shown again");
    ui.click(&format!("Hide {}", names[1]));
    assert_eq!(hidden(&ui), [1], "also pressed and let go at once");

    let last = names.len() - 1;
    ui.harness.drag_at(eyes[0]);
    ui.steps();
    ui.harness.hover_at(eyes[last]);
    ui.steps();
    ui.harness.drop_at(eyes[last]);
    ui.steps();
    assert_eq!(hidden(&ui), (0..=last).collect::<Vec<_>>(), "dragging hides all of them");
    ui.shot("all_hidden");
    assert!(ui.has("All changes saved"), "only in the viewport");
    ui.harness.state_mut().open_any_file(&model);
    ui.steps();
    assert!(hidden(&ui).is_empty(), "another file starts with all of them");
}

#[test]
fn a_body_lists_its_head() {
    use crate::panels::inspector::InspectorTarget;
    let Some(model) = game_file(MARIO) else { return };
    let mut ui = Ui::new("head");
    ui.harness.state_mut().open_any_file(&model);
    ui.steps();
    let models = &ui.harness.state().model_pkg.as_ref().unwrap().bfres.models;
    let head = models.iter().position(|m| m.name == "MH_model").unwrap();
    let shapes: Vec<String> = models[head].shapes.iter().map(|s| s.name.clone()).collect();
    let (bone, material) = (models[head].skeleton.bones[0].name.clone(), models[head].materials[0].name.clone());
    let is_selected = |ui: &Ui, target: InspectorTarget| {
        let app = ui.harness.state();
        app.selected_target == target && app.target_model == head
    };
    assert!(ui.has("Head: MH_model"));
    ui.shot("listed");
    ui.harness.set_size(Vec2::new(1440.0, 1300.0));
    ui.steps();

    ui.click(&format!("{} Skin count 0", shapes[0]));
    assert!(is_selected(&ui, InspectorTarget::Shape(0)));
    ui.shot("shape");
    ui.click(&format!("Hide {}", shapes[0]));
    assert!(ui.harness.state().hidden_shapes.contains(&(head, 0)));
    ui.shot("hidden");
    ui.click(&bone);
    assert!(is_selected(&ui, InspectorTarget::Bone(0)));
    ui.shot("bone");

    ui.click("Head");
    assert!(!ui.has("Head: MH_model"));
    assert_eq!(ui.harness.state().selected_target, InspectorTarget::None, "it is gone with the head");
    ui.click("Head");
    ui.press(Modifiers::NONE, Key::E);
    ui.harness.get_all_by_label_contains(&material).last().unwrap().click();
    ui.steps();
    assert!(is_selected(&ui, InspectorTarget::Material(0)));
    ui.shot("materials");
    assert!(ui.has("All changes saved"));
}

/// Goes through the tabs with the E key, and through the settings.
#[test]
fn clicking_beside_the_model_deselects() {
    use crate::panels::inspector::InspectorTarget;
    let Some(model) = game_file(MODEL) else { return };
    let mut ui = Ui::new("deselect");
    ui.harness.state_mut().open_any_file(&model);
    ui.click("Skeleton");
    ui.harness.run_steps(10);
    ui.harness.get_by_label("spin").click();
    ui.harness.run_steps(10);
    ui.shot("selected");
    let selected = |ui: &Ui| ui.harness.state().selected_target.clone();
    assert!(matches!(selected(&ui), InspectorTarget::Bone(_)));
    let view = ui.harness.state().viewport_rect;

    ui.click_at(view.center().x, view.center().y);
    assert!(matches!(selected(&ui), InspectorTarget::Bone(_)), "a click on the model keeps it");

    let empty = Pos2::new(view.left() + 40.0, view.bottom() - 40.0);
    ui.harness.hover_at(empty);
    ui.harness.step();
    ui.harness.drag_at(empty);
    ui.harness.step();
    ui.harness.hover_at(empty + Vec2::new(60.0, 0.0));
    ui.harness.step();
    ui.harness.drop_at(empty + Vec2::new(60.0, 0.0));
    ui.steps();
    assert!(matches!(selected(&ui), InspectorTarget::Bone(_)), "turning the camera keeps it");

    ui.click_at(empty.x, empty.y);
    ui.shot("cleared");
    assert_eq!(selected(&ui), InspectorTarget::None);
}

#[test]
fn an_update_is_offered_and_waits_for_unsaved_changes() {
    use crate::update::{State, sample_release};
    let Some(model) = game_file(MODEL) else { return };
    let mut ui = Ui::new("update");
    ui.harness.state_mut().open_any_file(&model);
    ui.press(Modifiers::COMMAND, Key::Comma);
    ui.shot("none");
    ui.press(Modifiers::COMMAND, Key::Comma);
    ui.harness.state_mut().updater.state = State::Available(sample_release());
    ui.harness.state_mut().offer_update();
    ui.harness.run_steps(10);
    assert!(ui.has("Joobitz 99.1.0 is out!"));
    ui.shot("popup");
    ui.click("Later");
    assert!(!ui.has("is out!"));
    ui.harness.state_mut().offer_update();
    ui.steps();
    ui.harness.state_mut().updater.state = State::Installed(sample_release());
    ui.harness.run_steps(10);
    ui.shot("popup_installed");
    ui.harness.state_mut().model_dirty = true;
    ui.click("Restart Now");
    assert!(ui.has("Save changes before restarting?"));
    ui.click("Cancel");
    ui.harness.state_mut().model_dirty = false;
    ui.harness.state_mut().updater.state = State::Available(sample_release());
    ui.harness.state_mut().offer_update();
    ui.harness.run_steps(10);
    ui.click("Don't ask again about this version");
    ui.harness.state_mut().offer_update();
    ui.steps();
    assert!(!ui.has("is out!"), "not asked about again");
    ui.click("Update to Joobitz 99.1.0");
    ui.harness.run_steps(10);
    assert!(ui.has("Joobitz 99.1.0 is available"));
    assert_eq!(ui.has("Update Now"), cfg!(windows));
    ui.shot("available");
    ui.harness.state_mut().updater.state =
        State::Failed("Couldn't update: can't write to C:\\Program Files\\Joobitz: Access is denied. (os error 5)".into());
    ui.shot("failed");
    ui.harness.state_mut().updater.state = State::Installed(sample_release());
    ui.harness.state_mut().model_dirty = true;
    ui.steps();
    ui.shot("installed");
    ui.click("Restart Now");
    assert!(ui.has("Save changes before restarting?"));
    ui.click("Cancel");
    assert!(ui.harness.state().model_pkg.is_some());
}

#[test]
fn colors_of_characters() {
    use crate::forms::{Flower, Form};
    let (Some(toads), Some(mario)) = (game_file(MODEL), game_file(MARIO)) else { return };
    let package = joobitz_formats::NsmbuPackage::open_file(&toads).unwrap();
    let yellow_ice = Form { yellow: true, flower: Some(Flower::Ice), super_acorn: false };
    let looks = crate::forms::looks(&package.bfres, "KB_model", yellow_ice);
    let materials: Vec<&str> =
        looks.iter().flat_map(|(anim, _)| &anim.entries).map(|entry| entry.material_name.as_str()).collect();
    assert_eq!(materials, ["mat_player_body", "mat_player_hat"], "the eyes stay open");

    let mut ui = Ui::new("forms");
    ui.harness.state_mut().open_any_file(&toads);
    ui.shot("blue");
    ui.click("Ice Flower");
    ui.shot("blue_ice");
    ui.click("Yellow Toad");
    assert_eq!(ui.harness.state().form, yellow_ice, "both at once");
    ui.click("Fire Flower");
    assert_eq!(ui.harness.state().form.flower, Some(Flower::Fire), "only one flower");
    ui.shot("yellow_fire");
    ui.click("Fire Flower");
    assert_eq!(ui.harness.state().form.flower, None, "off again");
    ui.harness.state_mut().open_any_file(&mario);
    ui.steps();
    assert_eq!(ui.harness.state().form, Form::default());
    assert!(!ui.has("Yellow Toad"));
    ui.click("Fire Flower");
    ui.shot("mario_fire");
    ui.click("Mario");
    assert_eq!(ui.harness.state().form, Form::default());
    assert!(ui.has("All changes saved"), "only a preview");
    if let Some(menus) = game_file(MENUS) {
        ui.official_icons(menus);
        ui.shot("mario_official");
        ui.harness.state_mut().open_any_file(&toads);
        ui.steps();
        ui.click("Yellow Toad");
        ui.click("Ice Flower");
        ui.shot("yellow_ice_official");
        ui.harness.set_size(Vec2::new(960.0, 600.0));
        ui.shot("narrow_official");
        ui.harness.set_size(Vec2::new(1440.0, 860.0));
        ui.press(Modifiers::COMMAND, Key::Comma);
        ui.shot("settings_official");
        ui.click("Use Joobitz's Icons");
        assert!(!ui.harness.state().has_game_art());
        ui.shot("settings_own");
        assert!(!ui.has("Use Joobitz's Icons"));
    }
}

#[test]
fn squirrel_suits_have_a_super_acorn() {
    use crate::forms::{Form, looks};
    let (Some(toads), Some(toadette)) = (game_file(MODEL), game_file(WALUIGI)) else { return };
    let textures = |file: &std::path::Path, model: &str, form: Form| {
        let package = joobitz_formats::NsmbuPackage::open_file(file).unwrap();
        let mut used: Vec<String> = looks(&package.bfres, model, form)
            .iter()
            .flat_map(|(anim, frame)| {
                joobitz_formats::bfres::anim::evaluate_material_anim(anim, *frame).texture_overrides.into_values()
            })
            .collect();
        used.sort();
        used
    };
    for (file, model, yellow, super_acorn, number) in [
        (&toads, "MKB_model", false, false, 0),
        (&toads, "MKB_model", true, false, 1),
        (&toads, "MKB_model", false, true, 2),
        (&toads, "MKB_model", true, true, 3),
        (&toadette, "MCB_model", false, false, 0),
        (&toadette, "MCB_model", false, true, 1),
    ] {
        let form = Form { yellow, super_acorn, flower: None };
        let expected = [format!("player_mbody.{number}"), format!("player_mhead.{number}")];
        assert_eq!(textures(file, model, form), expected, "{model} {form:?}");
    }

    // Custom characters can rename their textures, and any slot has the suit.
    let slots = toads.parent().unwrap();
    for file in std::fs::read_dir(slots).unwrap().map(|entry| entry.unwrap().path()) {
        let name = file.file_name().unwrap().to_string_lossy().into_owned();
        if !name.contains("Mdl.") {
            continue;
        }
        let mut bfres = joobitz_formats::NsmbuPackage::open_file(&file).unwrap().bfres;
        for texture in bfres.material_anims.iter_mut().flat_map(|anim| &mut anim.texture_names) {
            *texture = format!("custom_{texture}");
        }
        bfres.bntx = None;
        assert!(crate::forms::hero(&bfres).is_some(), "{name}");
        let suits: Vec<&str> = bfres
            .models
            .iter()
            .map(|m| m.name.as_str())
            .filter(|model| crate::forms::has_super_acorn(&bfres, model))
            .collect();
        assert_eq!(suits.len(), 2, "{name}: {suits:?}");
        assert!(suits[0].starts_with('M') && suits[0].len() == "MKB_model".len(), "{name}: {suits:?}");
    }

    let mut ui = Ui::new("acorn");
    for (file, model, name) in [(&toads, "MKB_model", "toads"), (&toadette, "MCB_model", "toadette")] {
        ui.harness.state_mut().open_any_file(file);
        ui.steps();
        assert!(ui.has("Fire Flower") && !ui.has("Super Acorn"));
        let models = &ui.harness.state().model_pkg.as_ref().unwrap().bfres.models;
        let index = models.iter().position(|m| m.name == model).unwrap();
        ui.harness.state_mut().show_model(index);
        ui.steps();
        assert!(!ui.has("Fire Flower") && !ui.has("Ice Flower"));
        ui.shot(&format!("{name}_usual"));
        ui.click("Super Acorn");
        assert!(ui.harness.state().form.super_acorn);
        ui.shot(&format!("{name}_super"));
    }
    ui.click("Toadette");
    assert_eq!(ui.harness.state().form, Form::default());
    if let Some(menus) = game_file(MENUS) {
        ui.official_icons(menus);
        ui.click("Super Acorn");
        ui.shot("official");
    }
    ui.click("Super Acorn");
    assert!(!ui.harness.state().form.super_acorn, "off again");
}

#[test]
fn tabs_and_settings() {
    let (Some(model), Some(animations)) = (game_file(MODEL), game_file(ANIMATIONS)) else { return };
    let mut ui = Ui::new("look");
    ui.harness.state_mut().open_any_file(&model);
    ui.harness.state_mut().open_any_file(&animations);
    ui.shot("own_icons");
    if let Some(menus) = game_file(MENUS) {
        let start = Instant::now();
        ui.official_icons(menus);
        eprintln!("game art read in {:?}", start.elapsed());
    }
    ui.steps();
    ui.harness.get_by_label("spin").click();
    ui.harness.run_steps(20);
    ui.shot("models");
    ui.click("Loop");
    ui.harness.state_mut().anim_frame = 22.0;
    ui.shot("goal");
    ui.click("Loop");
    ui.press(Modifiers::NONE, Key::E);
    assert!(ui.harness.state().tab == crate::app::WorkspaceTab::Materials);
    ui.press(Modifiers::NONE, Key::E);
    ui.harness.get_by_label_contains("player_body.0").click();
    ui.harness.run_steps(20);
    ui.shot("textures");
    ui.press(Modifiers::NONE, Key::E);
    ui.press(Modifiers::NONE, Key::E);
    ui.harness.get_all_by_label_contains("mat_player_body").next().unwrap().click();
    ui.harness.run_steps(20);
    ui.shot("shaders");
    for _ in 0..2 {
        ui.press(Modifiers::NONE, Key::E);
    }
    assert!(ui.harness.state().tab == crate::app::WorkspaceTab::Model, "goes around the end");

    assert!(crate::theme::look().dark, "dark until changed");
    ui.press(Modifiers::COMMAND, Key::Comma);
    ui.shot("settings");
    ui.click("Glacier");
    ui.click("Light");
    ui.harness.run_steps(10);
    ui.shot("settings_light");
    assert_eq!(crate::theme::look(), crate::theme::Look { dark: false, world: crate::theme::World::Glacier });
    ui.press(Modifiers::COMMAND, Key::Comma);
    ui.click("Switch to dark mode");
    assert!(crate::theme::look().dark);
    ui.harness.get_all_by_label("Fold this panel away").next().unwrap().click();
    ui.harness.set_size(Vec2::new(960.0, 600.0));
    ui.shot("small");
}

#[test]
fn matching_animations_and_field_of_view() {
    let (Some(model), Some(animations)) = (game_file(MODEL), game_file(ANIMATIONS)) else { return };
    let mut ui = Ui::new("matching");
    ui.harness.state_mut().open_any_file(&model);
    ui.harness.run_steps(10);
    let fov = |ui: &Ui| ui.harness.state().camera.fov_y_rad.to_degrees().round();
    assert_eq!(fov(&ui), 40.0);
    let slider = ui.harness.get_by_role(egui::accesskit::Role::Slider).rect();
    ui.click_at(slider.center().x, slider.center().y);
    assert!(fov(&ui) > 45.0, "{}", fov(&ui));
    ui.shot("fov");

    ui.harness.get_by_label("Animations").click();
    ui.steps();
    ui.shot("offered");
    ui.click("Open Animations");
    assert_eq!(ui.harness.state().anim_path.as_deref(), Some(animations.as_path()));
    assert!(!ui.has("Open Animations"), "not offered again once it is open");
    ui.shot("opened");

    // Without a match nothing is offered.
    let alone = std::env::temp_dir().join(format!("joobitz_alone_{}", std::process::id()));
    std::fs::create_dir_all(&alone).unwrap();
    let copy = alone.join("WarioMdl.Nin_NX_NVN.szs");
    std::fs::copy(&model, &copy).unwrap();
    ui.harness.state_mut().open_any_file(&copy);
    ui.steps();
    assert!(!ui.has("Open Animations"));
    std::fs::remove_dir_all(&alone).unwrap();
}
