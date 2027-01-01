//! Joobitz — New Super Mario Bros. U Deluxe Model, Shader, Animation & Sound Studio.

// Without this, Windows opens a console window along with the program.
#![windows_subsystem = "windows"]

mod app;
mod audio_player;
mod forms;
mod game_art;
mod icons;
mod panels;
mod theme;
mod update;
#[cfg(test)]
mod ui_tests;

use app::JoobitzApp;
use std::path::PathBuf;
use std::sync::Arc;

pub const LOGO_PNG_BYTES: &[u8] = include_bytes!("../assets/joobitz_logo.png");

fn load_window_icon() -> Option<Arc<egui::IconData>> {
    let img = image::load_from_memory(LOGO_PNG_BYTES).ok()?.to_rgba8();
    let (width, height) = img.dimensions();
    Some(Arc::new(egui::IconData {
        rgba: img.into_raw(),
        width,
        height,
    }))
}

fn main() -> eframe::Result<()> {
    let initial_file = std::env::args().nth(1).map(PathBuf::from);
    let mut viewport = egui::ViewportBuilder::default()
        .with_title("Joobitz")
        .with_inner_size([1440.0, 860.0])
        .with_min_inner_size([960.0, 600.0])
        .with_drag_and_drop(true);
    if let Some(icon) = load_window_icon() {
        viewport = viewport.with_icon(icon);
    }

    let options = eframe::NativeOptions {
        viewport,
        renderer: eframe::Renderer::Wgpu,
        ..Default::default()
    };

    // With no console, an error has to be shown in a window to be seen at all.
    let result = eframe::run_native(
        "Joobitz",
        options,
        Box::new(move |cc| Ok(Box::new(JoobitzApp::new(cc, initial_file)))),
    );
    if let Err(e) = &result {
        rfd::MessageDialog::new()
            .set_level(rfd::MessageLevel::Error)
            .set_title("Joobitz couldn't start")
            .set_description(e.to_string())
            .show();
    }
    result
}
