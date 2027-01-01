//! How Joobitz looks: riveted blocks on a coloured frame, like the game's own menus. Everything here is
//! drawn from shapes, except the icons on the frame, which come from `game_art`.

use egui::epaint::RectShape;
use egui::text::{LayoutJob, TextWrapping};
use egui::{
    Align2, Button, Color32, CornerRadius, FontData, FontDefinitions, FontFamily, FontId, Frame, Margin, Painter,
    Pos2, Rect, Response, RichText, Sense, Shadow, Shape, Stroke, StrokeKind, TextStyle, TextWrapMode, TextureHandle, Ui, Vec2,
    Visuals, WidgetInfo, Role, style::WidgetVisuals,
};
use serde::{Deserialize, Serialize};
use std::cell::Cell;

/// The color of the frame around the window and of the ground under the timeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum World {
    #[default]
    Plains,
    Desert,
    Glacier,
    Studio,
}

impl World {
    pub const ALL: [World; 4] = [World::Plains, World::Desert, World::Glacier, World::Studio];

    pub fn name(self) -> &'static str {
        match self {
            World::Plains => "Plains",
            World::Desert => "Desert",
            World::Glacier => "Glacier",
            World::Studio => "Studio",
        }
    }

    pub fn frame(self, dark: bool) -> Color32 {
        rgb(match (self, dark) {
            (World::Plains, false) => 0xDC3732,
            (World::Desert, false) => 0xE07B00,
            (World::Glacier, false) => 0x0096C8,
            (World::Studio, false) => 0x4A4D58,
            (World::Plains, true) => 0x701C20,
            (World::Desert, true) => 0x6E3C0C,
            (World::Glacier, true) => 0x0C4762,
            (World::Studio, true) => 0x2B2F37,
        })
    }

    /// Top and body of the ground.
    pub fn ground(self, dark: bool) -> [Color32; 2] {
        match (self, dark) {
            (World::Plains, false) => [0x8FD65A, 0x4FAE3A],
            (World::Desert, false) => [0xF5D58A, 0xDBA650],
            (World::Glacier, false) => [0xF5FCFF, 0xB4DCF0],
            (World::Studio, false) => [0xBFC4CE, 0x9AA0AC],
            (World::Plains, true) => [0x35804E, 0x1D4F35],
            (World::Desert, true) => [0x80593A, 0x4A3228],
            (World::Glacier, true) => [0x3F7A96, 0x1D4A62],
            (World::Studio, true) => [0x4A515D, 0x2F343D],
        }
        .map(rgb)
    }
}

/// What the user picked in Settings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Look {
    pub dark: bool,
    pub world: World,
}

impl Default for Look {
    fn default() -> Self {
        Self { dark: true, world: World::Plains }
    }
}

thread_local! {
    /// The interface is drawn on one thread, so its look can be read from anywhere on it.
    static LOOK: Cell<Look> = const { Cell::new(Look { dark: true, world: World::Plains }) };
}

pub fn look() -> Look {
    LOOK.get()
}

const fn rgb(hex: u32) -> Color32 {
    Color32::from_rgb((hex >> 16) as u8, (hex >> 8) as u8, hex as u8)
}

pub mod tokens {
    use super::{look, rgb};
    use egui::Color32;

    macro_rules! tokens {
        ($($(#[$doc:meta])* $name:ident: $dark:literal, $light:literal;)*) => {
            $($(#[$doc])* pub fn $name() -> Color32 {
                rgb(if look().dark { $dark } else { $light })
            })*
        };
    }

    tokens! {
        /// Panels, buttons and windows.
        tile: 0x1B2428, 0xFFFFFF;
        /// Tab blocks and key caps.
        block: 0x2A373E, 0xFFFFFF;
        /// Behind values that can be edited.
        well: 0x2E3C43, 0xE8EEF2;
        hover: 0x3A4A52, 0xDAE3E9;
        pressed: 0x455861, 0xCBD7DF;
        /// Every other row.
        stripe: 0x212C31, 0xF4F7F9;
        /// Outlines.
        line: 0x0A0F12, 0x32333A;
        /// The lit top edge that keeps dark blocks looking solid.
        edge: 0x36454D, 0xFFFFFF;
        rivet: 0x52636C, 0x32333A;
        text: 0xEEF3F5, 0x32333A;
        muted: 0xA3B1B8, 0x666A78;
        accent: 0x0082AE, 0x0087B4;
        go: 0x178A0C, 0x1A9A0D;
        error: 0xFF8078, 0xC22A25;
        warning: 0xFFB84D, 0xA85E00;
        success: 0x6FD162, 0x147A0A;
        /// Behind the model.
        viewport: 0x2A3037, 0x9197A3;
    }

    /// Selected tabs and keyframes, in both modes.
    pub const COIN: Color32 = rgb(0xFFC814);
    pub const RED: Color32 = rgb(0xDC3732);
    /// Text on a coin-coloured block.
    pub const INK: Color32 = rgb(0x32333A);

    pub fn frame() -> Color32 {
        look().world.frame(look().dark)
    }

    pub fn ground() -> [Color32; 2] {
        look().world.ground(look().dark)
    }
}

pub const CONTROL: f32 = 27.0;
pub const RADIUS: u8 = 7;
const BLOCK_RADIUS: u8 = 9;
const TILE_RADIUS: u8 = 15;
/// Room between blocks, where the frame shows.
pub const GAP: i8 = 12;

const BOLD: &str = "Baloo Bold";

pub fn bold(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name(BOLD.into()))
}

/// Loads the fonts. Call once, before `apply`.
pub fn install_fonts(ctx: &egui::Context) {
    let mut fonts = FontDefinitions::default();
    let fallback = fonts.families[&FontFamily::Proportional].clone();
    for (family, name, bytes) in [
        (FontFamily::Proportional, "Baloo", &include_bytes!("../assets/fonts/Baloo2-SemiBold.ttf")[..]),
        (FontFamily::Name(BOLD.into()), BOLD, &include_bytes!("../assets/fonts/Baloo2-ExtraBold.ttf")[..]),
    ] {
        fonts.font_data.insert(name.into(), FontData::from_static(bytes).into());
        // The other fonts have the characters Baloo doesn't.
        let mut names = vec![name.to_owned()];
        names.extend(fallback.iter().cloned());
        fonts.families.insert(family, names);
    }
    ctx.set_fonts(fonts);
}

fn widget(fill: Color32, fg: Color32) -> WidgetVisuals {
    WidgetVisuals {
        bg_fill: fill,
        weak_bg_fill: fill,
        bg_stroke: Stroke::NONE,
        fg_stroke: Stroke::new(1.5, fg),
        corner_radius: CornerRadius::same(RADIUS),
        expansion: 0.0,
    }
}

/// Switches the whole program to `look`.
pub fn apply(ctx: &egui::Context, look: Look) {
    LOOK.set(look);
    let theme = if look.dark { egui::Theme::Dark } else { egui::Theme::Light };
    ctx.set_theme(theme);
    // The title bar belongs to the system, but it can match.
    let system = if look.dark { egui::SystemTheme::Dark } else { egui::SystemTheme::Light };
    ctx.send_viewport_cmd(egui::ViewportCommand::SetTheme(system));
    ctx.style_mut_of(theme, |style| {
        use tokens::*;
        let mut v = if look.dark { Visuals::dark() } else { Visuals::light() };
        let shadow = Shadow { offset: [0, 5], blur: 0, spread: 0, color: Color32::from_black_alpha(90) };
        v.panel_fill = tile();
        v.window_fill = tile();
        v.extreme_bg_color = well();
        v.text_edit_bg_color = Some(well());
        v.faint_bg_color = stripe();
        v.code_bg_color = well();
        v.window_stroke = Stroke::new(3.0, line());
        v.window_corner_radius = CornerRadius::same(TILE_RADIUS);
        v.menu_corner_radius = CornerRadius::same(12);
        v.window_shadow = shadow;
        v.popup_shadow = shadow;
        v.hyperlink_color = accent();
        v.error_fg_color = error();
        v.warn_fg_color = warning();
        v.weak_text_color = Some(muted());
        v.selection.bg_fill = accent();
        v.selection.stroke = Stroke::new(1.5, Color32::WHITE);
        v.widgets.noninteractive = widget(tile(), text());
        v.widgets.noninteractive.bg_stroke = Stroke::new(1.5, well());
        v.widgets.inactive = widget(well(), text());
        // Check boxes and slider rails, which are too small to show in the color of a field.
        v.widgets.inactive.bg_fill = pressed();
        v.widgets.hovered = widget(hover(), text());
        v.widgets.active = widget(pressed(), text());
        v.widgets.open = widget(hover(), text());
        v.slider_trailing_fill = true;
        v.indent_has_left_vline = false;
        style.visuals = v;

        let s = &mut style.spacing;
        s.item_spacing = Vec2::new(8.0, 5.0);
        s.button_padding = Vec2::new(9.0, 3.0);
        s.interact_size.y = CONTROL;
        s.menu_margin = Margin::same(7);
        s.window_margin = Margin::same(16);
        s.indent = 20.0;
        s.combo_height = 420.0;
        // Beside the content rather than over it, so it never hides the notes at the right edge.
        s.scroll = egui::style::ScrollStyle::thin();

        for (text_style, size) in
            [(TextStyle::Body, 14.5), (TextStyle::Button, 14.5), (TextStyle::Monospace, 13.0), (TextStyle::Small, 13.0)]
        {
            if let Some(font) = style.text_styles.get_mut(&text_style) {
                font.size = size;
            }
        }
        style.text_styles.insert(TextStyle::Heading, bold(20.0));
    });
}

// ---------------------------------------------------------------------------------------------
// Blocks
// ---------------------------------------------------------------------------------------------

/// The frame around everything, with its pattern of `icons`.
pub fn paint_frame(painter: &Painter, rect: Rect, icons: &TextureHandle) {
    painter.rect_filled(rect, 0.0, tokens::frame());
    // Small enough for the first row of icons to fit in the header.
    let sheet = Vec2::new(640.0, 360.0);
    let uv = Rect::from_min_size(Pos2::ZERO, rect.size() / sheet);
    let tint = Color32::from_black_alpha(if look().dark { 50 } else { 30 });
    painter.image(icons.id(), rect, uv, tint);
}

/// The block a panel is.
pub fn tile() -> Frame {
    Frame::new()
        .fill(tokens::tile())
        .stroke(Stroke::new(3.0, tokens::line()))
        .corner_radius(TILE_RADIUS)
        .inner_margin(Margin::symmetric(9, 9))
        .shadow(Shadow { offset: [0, 4], blur: 0, spread: 0, color: Color32::from_black_alpha(75) })
}

/// The lit edge along the top of a block. Only shows in dark mode.
fn lit_edge(painter: &Painter, rect: Rect, radius: f32, inset: f32) {
    if look().dark {
        let y = rect.top() + inset;
        painter.hline(rect.left() + radius..=rect.right() - radius, y, Stroke::new(1.5, tokens::edge()));
    }
}

/// Rivets in the corners of the `tile` that `ui` fills. Call before adding anything to it.
pub fn panel_rivets(ui: &Ui) {
    let rect = ui.max_rect().expand(12.0);
    let painter = &ui.painter().with_clip_rect(rect);
    lit_edge(painter, rect, f32::from(TILE_RADIUS), 4.0);
    let inner = rect.shrink(9.5);
    for corner in [inner.left_top(), inner.right_top(), inner.left_bottom(), inner.right_bottom()] {
        painter.circle_filled(corner, 2.6, tokens::rivet());
    }
}

/// A tab in the header: an icon on a riveted block, with its name when selected.
pub fn tab_block(painter: &Painter, rect: Rect, selected: bool, response: &Response) -> Color32 {
    let rect = if response.is_pointer_button_down_on() { rect.translate(Vec2::Y * 2.0) } else { rect };
    let fill = match (selected, response.hovered()) {
        (true, _) => tokens::COIN,
        (false, true) if look().dark => tokens::hover(),
        (false, true) => rgb(0xFFF3C4),
        (false, false) => tokens::block(),
    };
    let radius = CornerRadius::same(10);
    painter.rect_filled(rect.translate(Vec2::Y * 3.0), radius, tokens::line().gamma_multiply(0.75));
    painter.rect(rect, radius, fill, Stroke::new(3.0, tokens::line()), StrokeKind::Inside);
    let foreground = if selected { tokens::INK } else { tokens::text() };
    if selected {
        painter.hline(rect.left() + 9.0..=rect.right() - 9.0, rect.top() + 4.0, Stroke::new(1.5, rgb(0xFFE27A)));
    } else {
        lit_edge(painter, rect, 9.0, 4.0);
    }
    let inner = rect.shrink(7.5);
    for corner in [inner.left_top(), inner.right_top(), inner.left_bottom(), inner.right_bottom()] {
        painter.circle_filled(corner, 1.6, foreground.gamma_multiply(0.65));
    }
    if response.has_focus() {
        painter.rect_stroke(rect.expand(3.0), 12.0, Stroke::new(2.5, Color32::WHITE), StrokeKind::Inside);
    }
    foreground
}

/// A button standing on its shadow.
fn solid(ui: &mut Ui, button: Button<'_>, fill: Color32) -> Response {
    let shadow = ui.painter().add(Shape::Noop);
    let radius = CornerRadius::same(BLOCK_RADIUS);
    let response = ui.add(button.fill(fill).stroke(Stroke::new(2.5, tokens::line())).corner_radius(radius));
    let rect = response.rect;
    if response.enabled() {
        if !response.is_pointer_button_down_on() {
            let shape = RectShape::filled(rect.translate(Vec2::Y * 3.0), radius, Color32::from_black_alpha(80));
            ui.painter().set(shadow, shape);
        }
        if fill == tokens::tile() {
            lit_edge(ui.painter(), rect, 8.0, 3.5);
        }
        if response.hovered() {
            let light = if look().dark { Color32::from_white_alpha(14) } else { Color32::from_black_alpha(14) };
            ui.painter().rect_filled(rect.shrink(2.5), RADIUS, light);
        }
    }
    if response.has_focus() {
        ui.painter().rect_stroke(rect.expand(2.5), 11.0, Stroke::new(2.0, tokens::COIN), StrokeKind::Inside);
    }
    response
}

/// The usual button.
pub fn button(ui: &mut Ui, text: impl Into<String>) -> Response {
    solid(ui, Button::new(RichText::new(text)), tokens::tile())
}

pub fn button_enabled(ui: &mut Ui, enabled: bool, text: impl Into<String>) -> Response {
    ui.add_enabled_ui(enabled, |ui| button(ui, text)).inner
}

/// The green button for the main thing to do.
pub fn go_button(ui: &mut Ui, enabled: bool, text: &str, size: f32) -> Response {
    ui.add_enabled_ui(enabled, |ui| {
        ui.spacing_mut().button_padding = Vec2::new(size, size * 0.24);
        let (fill, color) =
            if enabled { (tokens::go(), Color32::WHITE) } else { (tokens::well(), tokens::muted()) };
        solid(ui, Button::new(RichText::new(text).font(bold(size)).color(color)), fill)
    })
    .inner
}

/// A button that stays blue while `on`.
pub fn toggle(ui: &mut Ui, on: &mut bool, text: &str) -> Response {
    let (fill, color) = if *on { (tokens::accent(), Color32::WHITE) } else { (tokens::tile(), tokens::text()) };
    let mut response = solid(ui, Button::new(RichText::new(text).color(color)), fill);
    if response.clicked() {
        *on = !*on;
        response.mark_changed();
    }
    let state = *on;
    response.widget_info(|| WidgetInfo::selected(Role::CheckBox, true, state, text));
    response
}

/// A square button for an icon the caller paints in the returned color.
pub fn icon_button(ui: &mut Ui, name: &str) -> (Response, Color32) {
    let response = solid(ui, Button::new("").min_size(Vec2::new(36.0, 33.0)), tokens::tile());
    response.widget_info(|| WidgetInfo::labeled(Role::Button, true, name));
    (response.on_hover_text(name), tokens::text())
}

/// An eye at the side of a row, crossed out when what the row is about is hidden.
pub fn eye(ui: &mut Ui, open: bool, name: &str) -> Response {
    let (rect, response) = ui.allocate_exact_size(Vec2::splat(CONTROL), Sense::click());
    response.widget_info(|| WidgetInfo::labeled(Role::Button, true, name));
    let painter = ui.painter();
    if response.hovered() {
        painter.rect_filled(rect, RADIUS, tokens::well());
    }
    if response.has_focus() {
        painter.rect_stroke(rect, RADIUS, Stroke::new(2.0, tokens::COIN), StrokeKind::Inside);
    }
    let color = if open { tokens::text() } else { tokens::muted() };
    let center = rect.center();
    let lid = |side: f32| {
        (0..=12).map(move |i| {
            let along = i as f32 / 6.0 - 1.0;
            center + Vec2::new(8.0 * along * side, 5.5 * (along * along - 1.0) * side)
        })
    };
    painter.add(Shape::closed_line(lid(1.0).chain(lid(-1.0)).collect(), Stroke::new(1.6, color)));
    painter.circle_filled(center, 2.6, color);
    if !open {
        painter.line_segment([center + Vec2::new(-7.0, 7.0), center + Vec2::new(7.0, -7.0)], Stroke::new(2.0, color));
    }
    response
}

/// A square button with a picture, blue while `on`.
pub fn picture_button(ui: &mut Ui, on: bool, enabled: bool, picture: &TextureHandle, name: &str) -> Response {
    ui.add_enabled_ui(enabled, |ui| {
        let fill = if on { tokens::accent() } else { tokens::tile() };
        let response = solid(ui, Button::new("").min_size(Vec2::splat(46.0)), fill);
        let whole = Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0));
        let rect = Rect::from_center_size(response.rect.center(), Vec2::splat(36.0));
        let fade = if enabled { 1.0 } else { 0.35 };
        ui.painter().image(picture.id(), rect, whole, Color32::WHITE.gamma_multiply(fade));
        response.widget_info(|| WidgetInfo::selected(Role::CheckBox, enabled, on, name));
        response
    })
    .inner
}

/// Gives widgets of this `ui` the outline of a block, to stand on the viewport.
pub fn outline_widgets(ui: &mut Ui) {
    let widgets = &mut ui.visuals_mut().widgets;
    for w in [&mut widgets.inactive, &mut widgets.hovered, &mut widgets.active, &mut widgets.open] {
        w.weak_bg_fill = tokens::tile();
        w.bg_fill = tokens::tile();
        w.bg_stroke = Stroke::new(2.5, tokens::line());
        w.corner_radius = CornerRadius::same(BLOCK_RADIUS);
    }
}

// ---------------------------------------------------------------------------------------------
// What goes on the blocks
// ---------------------------------------------------------------------------------------------

/// One line of text cut off with an ellipsis where it doesn't fit.
fn line_of_text(ui: &Ui, text: &str, font: FontId, color: Color32, width: f32) -> std::sync::Arc<egui::Galley> {
    let mut job = LayoutJob::simple_singleline(text.into(), font, color);
    job.wrap = TextWrapping::truncate_at_width(width.max(0.0));
    ui.fonts_mut(|f| f.layout_job(job))
}

/// The name of what a panel shows, with a note at the right and a button to fold the panel away.
/// Returns whether that was clicked.
pub fn panel_title(ui: &mut Ui, title: &str, note: &str, fold: Option<&str>) -> bool {
    let (rect, response) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 31.0), Sense::hover());
    let mut right = rect.right() - 13.0;
    let mut folded = false;
    if let Some(arrow) = fold {
        let button = Rect::from_center_size(Pos2::new(right - 9.0, rect.center().y), Vec2::new(26.0, 24.0));
        let hint = "Fold this panel away";
        let response = ui.interact(button, ui.scope_id().with("fold"), Sense::click()).on_hover_text(hint);
        response.widget_info(|| WidgetInfo::labeled(Role::Button, true, hint));
        if response.hovered() {
            ui.painter().rect_filled(button, RADIUS, tokens::hover());
        }
        chevron(ui.painter(), button.center(), arrow == "<", tokens::muted());
        folded = response.clicked();
        right -= 26.0;
    }
    if !note.is_empty() {
        let note = line_of_text(ui, note, FontId::proportional(13.5), tokens::muted(), rect.width() * 0.5);
        right -= note.size().x + 4.0;
        let y = rect.center().y - note.size().y * 0.5 + 1.5;
        ui.painter().galley(Pos2::new(right, y), note, tokens::muted());
        right -= 8.0;
    }
    let left = rect.left() + 13.0;
    let name = line_of_text(ui, title, bold(19.0), tokens::text(), right - left);
    let cut = name.elided;
    ui.painter().galley(Pos2::new(left, rect.center().y - name.size().y * 0.5), name, tokens::text());
    response.widget_info(|| WidgetInfo::labeled(Role::Label, true, title));
    if cut {
        response.on_hover_text(title);
    }
    folded
}

pub fn chevron(painter: &Painter, center: Pos2, left: bool, color: Color32) {
    let x = if left { -3.0 } else { 3.0 };
    let points = [(-x, -6.0), (x, 0.0), (-x, 6.0)].map(|p| center + Vec2::from(p)).to_vec();
    painter.add(Shape::line(points, Stroke::new(2.5, color)));
}

/// The name of a group of rows.
pub fn section_heading(ui: &mut Ui, label: &str) {
    ui.add_space(6.0);
    ui.label(RichText::new(label).font(bold(14.5)));
}

/// A group of rows that can be folded.
pub fn group<R>(ui: &mut Ui, title: String, open: bool, contents: impl FnOnce(&mut Ui) -> R) {
    ui.add_space(3.0);
    // Named without the count at its end, which changes.
    let id = title.split(" (").next().unwrap_or_default().to_owned();
    egui::CollapsingHeader::new(RichText::new(&title).font(bold(14.5)))
        .id_salt(id)
        .default_open(open)
        .show_unindented(ui, contents);
}

/// A row of a list, as wide as the list.
#[derive(Default)]
pub struct Row<'a> {
    pub name: &'a str,
    pub note: &'a str,
    pub selected: bool,
    pub indent: f32,
    /// Shown faintly, for something that is hidden.
    pub dim: bool,
    pub image: Option<Option<egui::TextureId>>,
}

impl Row<'_> {
    pub fn show(self, ui: &mut Ui) -> Response {
        ui.spacing_mut().item_spacing.y = 1.0;
        let height = if self.image.is_some() { 38.0 } else { CONTROL };
        let (rect, response) = ui.allocate_exact_size(Vec2::new(ui.available_width(), height), Sense::click());
        let label = if self.note.is_empty() { self.name.to_owned() } else { format!("{} {}", self.name, self.note) };
        let selected = self.selected;
        response.widget_info(|| WidgetInfo::selected(Role::ListBoxOption, true, selected, label.as_str()));
        if !ui.is_rect_visible(rect) {
            return response;
        }
        let (fill, color, faint) = if selected {
            (tokens::accent(), Color32::WHITE, Color32::from_white_alpha(225))
        } else if response.hovered() {
            (tokens::well(), tokens::text(), tokens::muted())
        } else {
            (Color32::TRANSPARENT, tokens::text(), tokens::muted())
        };
        let fade = if self.dim { 0.55 } else { 1.0 };
        let (color, faint) = (color.gamma_multiply(fade), faint.gamma_multiply(fade));
        ui.painter().rect_filled(rect, RADIUS, fill);
        if response.has_focus() {
            ui.painter().rect_stroke(rect, RADIUS, Stroke::new(2.0, tokens::COIN), StrokeKind::Inside);
        }
        let mut left = rect.left() + 10.0 + self.indent;
        if let Some(image) = self.image {
            let place = Rect::from_center_size(Pos2::new(left + 15.0, rect.center().y), Vec2::splat(31.0));
            thumbnail(ui.painter(), place, image);
            left = place.right() + 9.0;
        }
        let mut right = rect.right() - 10.0;
        if !self.note.is_empty() {
            let note = line_of_text(ui, self.note, FontId::proportional(13.0), faint, rect.width() * 0.6);
            right -= note.size().x;
            ui.painter().galley(Pos2::new(right, rect.center().y - note.size().y * 0.5), note, faint);
            right -= 8.0;
        }
        let name = line_of_text(ui, self.name, FontId::proportional(14.5), color, right - left);
        let cut = name.elided;
        ui.painter().galley(Pos2::new(left, rect.center().y - name.size().y * 0.5), name, color);
        if cut { response.on_hover_text(self.name) } else { response }
    }
}

/// A texture in a small outlined block.
pub fn thumbnail(painter: &Painter, rect: Rect, image: Option<egui::TextureId>) {
    painter.rect_filled(rect, RADIUS, rgb(0x777B85));
    if let Some(id) = image {
        let uv = Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0));
        painter.add(RectShape::filled(rect.shrink(1.0), RADIUS, Color32::WHITE).with_texture(id, uv));
    }
    painter.rect_stroke(rect, RADIUS, Stroke::new(2.0, tokens::line()), StrokeKind::Inside);
}

/// The box above a list that narrows it down.
pub fn search(ui: &mut Ui, text: &mut String, hint: &str) -> Response {
    let response = Frame::new()
        .fill(tokens::stripe())
        .stroke(Stroke::new(2.0, tokens::muted().gamma_multiply(0.8)))
        .corner_radius(BLOCK_RADIUS)
        .inner_margin(Margin::symmetric(9, 2))
        .show(ui, |ui| {
            ui.add(
                egui::TextEdit::singleline(text)
                    .hint_text(hint)
                    .frame(Frame::NONE)
                    .align(egui::Align2::LEFT_CENTER)
                    .desired_width(f32::INFINITY),
            )
        })
        .inner;
    ui.add_space(3.0);
    response
}

/// White text with a thick outline, as names in the game have.
pub fn outlined_text(painter: &Painter, center: Pos2, text: &str, size: f32) -> Rect {
    let ring = 16;
    for i in 0..ring {
        let angle = i as f32 / ring as f32 * std::f32::consts::TAU;
        painter.text(center + Vec2::angled(angle) * 3.0, Align2::CENTER_CENTER, text, bold(size), tokens::line());
    }
    painter.text(center, Align2::CENTER_CENTER, text, bold(size), Color32::WHITE)
}

/// Text that stays on one line.
pub fn note(ui: &mut Ui, text: impl Into<String>) -> Response {
    ui.add(egui::Label::new(RichText::new(text).size(13.5).color(tokens::muted())).wrap_mode(TextWrapMode::Wrap))
}
