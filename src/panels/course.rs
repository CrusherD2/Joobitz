//! The timeline, drawn as a course: keyframes are coins, collected once playback has passed them,
//! and the end is a pipe for an animation that loops or a goal pole for one that doesn't.

use crate::game_art::Icons;
use crate::theme::{self, tokens};
use egui::epaint::RectShape;
use egui::{Align2, Color32, FontId, Painter, Pos2, Rect, Response, Sense, Stroke, StrokeKind, Ui, Vec2};
use joobitz_formats::bfres::AnimCurve;
use std::collections::BTreeMap;

pub const HEIGHT: f32 = 86.0;
/// From the left of the course to frame 0, and from the last frame to the right.
const START: f32 = 26.0;
const END: f32 = 58.0;
/// Coins closer than this would run into a wall.
const COIN_SPACING: f32 = 30.0;
const PIPE: Color32 = Color32::from_rgb(0x2C, 0xC4, 0x1C);

/// The keyframes of an animation, worked out again when it changes.
#[derive(Default)]
pub struct Coins {
    counts: BTreeMap<u32, usize>,
    keys: usize,
    of: Option<(u8, bool, usize)>,
}

impl Coins {
    /// `of` tells animations apart.
    pub fn update<'a>(&mut self, of: (u8, bool, usize), curves: impl Iterator<Item = &'a AnimCurve> + Clone) {
        let keys = curves.clone().map(|c| c.frames.len()).sum();
        if self.of == Some(of) && self.keys == keys {
            return;
        }
        (self.of, self.keys) = (Some(of), keys);
        self.counts.clear();
        for frame in curves.flat_map(|c| &c.frames) {
            *self.counts.entry(frame.max(0.0).round() as u32).or_default() += 1;
        }
    }

    pub fn clear(&mut self) {
        *self = Self::default();
    }

    /// The frames to put coins on. Where there are too many, those with the most keys.
    fn pick(&self, last: f32, width: f32) -> Vec<f32> {
        let apart = COIN_SPACING / width.max(1.0) * last;
        let mut order: Vec<(u32, usize)> = self.counts.iter().map(|(&f, &n)| (f, n)).collect();
        order.retain(|&(frame, _)| frame as f32 <= last);
        order.sort_by_key(|&(frame, count)| (std::cmp::Reverse(count), frame));
        let mut picked: BTreeMap<u32, ()> = BTreeMap::new();
        for (frame, _) in order {
            let before = picked.range(..=frame).next_back().map(|(&f, _)| f);
            let after = picked.range(frame..).next().map(|(&f, _)| f);
            if before.into_iter().chain(after).all(|f| f.abs_diff(frame) as f32 >= apart) {
                picked.insert(frame, ());
            }
        }
        picked.into_keys().map(|f| f as f32).collect()
    }
}

/// A strip of ground, grass on top.
pub fn ground(painter: &Painter, rect: Rect) {
    let [top, body] = tokens::ground();
    painter.rect_filled(rect, theme::RADIUS, body);
    let grass = Rect::from_min_size(rect.min, Vec2::new(rect.width(), 9.0));
    painter.add(RectShape::filled(grass, egui::CornerRadius { nw: 7, ne: 7, sw: 0, se: 0 }, top));
    painter.rect_stroke(rect, theme::RADIUS, Stroke::new(3.0, tokens::line()), StrokeKind::Inside);
}

/// Fills the rest of the row with the course. Dragging along it moves `frame`.
pub fn show(ui: &mut Ui, frame: &mut f32, last: f32, looping: bool, coins: Option<&Coins>, icons: &Icons) -> Response {
    let (rect, mut response) = ui.allocate_exact_size(Vec2::new(ui.available_width(), HEIGHT), Sense::click_and_drag());
    let (left, right) = (rect.left() + START, rect.right() - END);
    let x_at = |f: f32| left + f / last.max(1.0) * (right - left);
    if let Some(pos) = response.interact_pointer_pos().filter(|_| coins.is_some()) {
        let fraction = ((pos.x - left) / (right - left)).clamp(0.0, 1.0);
        // Whole frames, unless Shift is held.
        let at = fraction * last;
        *frame = if ui.input(|i| i.modifiers.shift) { at } else { at.round() };
        response.mark_changed();
    }
    let painter = ui.painter_at(rect.expand(4.0));
    let floor = rect.top() + 57.0;
    let strip = Rect::from_min_max(Pos2::new(rect.left(), floor), Pos2::new(rect.right(), floor + 27.0));
    ground(&painter, strip);
    let text = if theme::look().dark { Color32::WHITE } else { Color32::from_rgb(0x26, 0x27, 0x2E) };
    let Some(coins) = coins else {
        let hint = "Pick an animation to play it here.";
        painter.text(Pos2::new(rect.center().x, floor - 26.0), Align2::CENTER_CENTER, hint, FontId::proportional(14.5), tokens::muted());
        return response;
    };

    // Frame numbers about 60 points apart or more.
    let per_point = last / (right - left).max(1.0);
    let step = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000]
        .into_iter()
        .find(|&s| s as f32 / per_point.max(1e-6) >= 48.0)
        .unwrap_or(10_000);
    for f in (0..=last as u32).step_by(step) {
        if f == 0 || (last - f as f32) / per_point > 30.0 {
            let at = Pos2::new(x_at(f as f32), floor + 18.0);
            painter.text(at, Align2::CENTER_CENTER, f.to_string(), FontId::proportional(12.5), text);
        }
    }

    let (end, color) = if looping { (&icons.pipe, PIPE) } else { (&icons.flag, tokens::COIN) };
    end.paint(&painter, Pos2::new(right + 34.0, floor), color, tokens::line());
    for f in coins.pick(last, right - left) {
        let fade = if f < *frame - 0.01 { 0.25 } else { 1.0 };
        let foot = Pos2::new(x_at(f), floor - 6.0);
        icons.coin.paint(&painter, foot, tokens::COIN.gamma_multiply(fade), tokens::line().gamma_multiply(fade));
    }

    let x = x_at(*frame);
    let line = [Pos2::new(x, rect.top() + 22.0), Pos2::new(x, floor)];
    painter.line_segment(line, Stroke::new(6.5, tokens::line()));
    painter.line_segment(line, Stroke::new(2.5, tokens::RED));
    let flag = Rect::from_center_size(Pos2::new(x, rect.top() + 12.0), Vec2::new(40.0, 23.0));
    painter.rect(flag, 7.0, tokens::RED, Stroke::new(3.0, tokens::line()), StrokeKind::Inside);
    painter.text(flag.center(), Align2::CENTER_CENTER, format!("{frame:.0}"), theme::bold(14.0), Color32::WHITE);

    if response.has_focus() {
        painter.rect_stroke(rect, theme::RADIUS, Stroke::new(2.0, tokens::COIN), StrokeKind::Inside);
    }
    response.on_hover_text("Drag to move through the animation. The left and right arrow keys go one frame.")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crowded_keys_leave_the_busiest_frames() {
        let mut coins = Coins::default();
        coins.counts = (0..=100).map(|f| (f, if f % 25 == 0 { 9 } else { 1 })).collect();
        // Room for a coin every 20 frames, so nothing else fits between those.
        assert_eq!(coins.pick(100.0, 150.0), [0.0, 25.0, 50.0, 75.0, 100.0]);
        assert_eq!(coins.pick(100.0, 3000.0).len(), 101);
        assert_eq!(coins.pick(40.0, 1200.0).last(), Some(&40.0));
    }
}
