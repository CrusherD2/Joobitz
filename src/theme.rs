//! Joobitz Studio dark visual system — modeled cleanly on SSBH Studio's color tokens & layout sizing.

use egui::{Color32, CornerRadius, Margin, RichText, Stroke, TextStyle, Vec2, Visuals, style::WidgetVisuals};

pub mod tokens {
    use egui::Color32;

    pub const BASE: Color32 = Color32::from_rgb(0x17, 0x18, 0x1B);
    pub const PANEL: Color32 = Color32::from_rgb(0x1F, 0x20, 0x24);
    pub const RAISED: Color32 = Color32::from_rgb(0x2A, 0x2C, 0x31);
    pub const LINE: Color32 = Color32::from_rgb(0x2F, 0x31, 0x36);
    pub const TEXT: Color32 = Color32::from_rgb(0xE7, 0xE8, 0xEA);
    pub const MUTED: Color32 = Color32::from_rgb(0x91, 0x94, 0xA0);
    pub const ACCENT: Color32 = Color32::from_rgb(0x4D, 0x8D, 0xFF);
    pub const ACCENT_SOFT: Color32 = Color32::from_rgba_unmultiplied_const(0x4D, 0x8D, 0xFF, 44);
    pub const UNSAVED: Color32 = Color32::from_rgb(0xE3, 0xA7, 0x4A);
    pub const HOVER: Color32 = Color32::from_rgb(0x33, 0x35, 0x3B);
    pub const PRESSED: Color32 = Color32::from_rgb(0x3A, 0x3D, 0x44);
    pub const ERROR: Color32 = Color32::from_rgb(0xF0, 0x62, 0x62);
    pub const WARNING: Color32 = Color32::from_rgb(0xE8, 0xB3, 0x4B);
    pub const SUCCESS: Color32 = Color32::from_rgb(0x4C, 0xC3, 0x7A);
}

pub const CONTROL: f32 = 24.0;
pub const RADIUS: u8 = 6;
pub const OVERLAY_RADIUS: u8 = 10;

fn widget(fill: Color32, stroke: Stroke, fg: Color32) -> WidgetVisuals {
    WidgetVisuals {
        bg_fill: fill,
        weak_bg_fill: fill,
        bg_stroke: stroke,
        fg_stroke: Stroke::new(1.0, fg),
        corner_radius: CornerRadius::same(RADIUS),
        expansion: 0.0,
    }
}

pub fn apply(ctx: &egui::Context) {
    ctx.set_theme(egui::ThemePreference::Dark);
    ctx.style_mut_of(egui::Theme::Dark, |style| {
        use tokens::*;
        let mut v = Visuals::dark();
        v.panel_fill = PANEL;
        v.window_fill = PANEL;
        v.extreme_bg_color = BASE;
        v.faint_bg_color = RAISED;
        v.code_bg_color = BASE;
        v.window_stroke = Stroke::new(1.0, LINE);
        v.window_corner_radius = CornerRadius::same(OVERLAY_RADIUS);
        v.menu_corner_radius = CornerRadius::same(OVERLAY_RADIUS);
        v.hyperlink_color = ACCENT;
        v.error_fg_color = ERROR;
        v.warn_fg_color = WARNING;
        v.selection.bg_fill = ACCENT_SOFT;
        v.selection.stroke = Stroke::new(1.0, ACCENT);
        v.widgets.noninteractive = widget(PANEL, Stroke::new(1.0, LINE), TEXT);
        v.widgets.inactive = widget(RAISED, Stroke::NONE, TEXT);
        v.widgets.hovered = widget(HOVER, Stroke::NONE, TEXT);
        v.widgets.active = widget(PRESSED, Stroke::NONE, TEXT);
        v.widgets.open = widget(PRESSED, Stroke::NONE, TEXT);
        style.visuals = v;

        let s = &mut style.spacing;
        s.item_spacing = Vec2::new(8.0, 5.0);
        s.button_padding = Vec2::new(8.0, 4.0);
        s.interact_size.y = CONTROL;
        s.menu_margin = Margin::same(6);
        s.window_margin = Margin::same(12);

        for (ts, sz) in [
            (TextStyle::Body, 13.0),
            (TextStyle::Button, 13.0),
            (TextStyle::Monospace, 12.5),
            (TextStyle::Small, 11.0),
            (TextStyle::Heading, 15.5),
        ] {
            if let Some(font) = style.text_styles.get_mut(&ts) {
                font.size = sz;
            }
        }
    });
}

pub fn section_heading(ui: &mut egui::Ui, label: &str) {
    ui.add_space(4.0);
    ui.label(RichText::new(label).strong().color(tokens::TEXT));
    ui.separator();
}

pub fn pill_badge(ui: &mut egui::Ui, text: &str, color: Color32) {
    let fill = Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 36);
    egui::Frame::new()
        .fill(fill)
        .stroke(Stroke::new(1.0, color))
        .corner_radius(CornerRadius::same(4))
        .inner_margin(Margin::symmetric(6, 2))
        .show(ui, |ui| {
            ui.label(RichText::new(text).size(11.0).color(color));
        });
}
