//! Line icons on a 24x24 grid, drawn with `egui::Painter` so they are sharp at any size.

use crate::app::WorkspaceTab;
use egui::epaint::CubicBezierShape;
use egui::{Color32, Painter, Pos2, Rect, Shape, Stroke, StrokeKind, Vec2};
use std::f32::consts::TAU;

struct Pen<'a> {
    painter: &'a Painter,
    rect: Rect,
    stroke: Stroke,
}

impl<'a> Pen<'a> {
    fn new(painter: &'a Painter, center: Pos2, size: f32, color: Color32) -> Self {
        let rect = Rect::from_center_size(center, Vec2::splat(size));
        Self { painter, rect, stroke: Stroke::new(size / 24.0 * 2.5, color) }
    }

    fn at(&self, (x, y): (f32, f32)) -> Pos2 {
        self.rect.min + Vec2::new(x, y) * self.rect.width() / 24.0
    }

    fn size(&self, units: f32) -> f32 {
        units * self.rect.width() / 24.0
    }

    /// A line with round ends.
    fn line(&self, points: &[(f32, f32)]) {
        let points: Vec<Pos2> = points.iter().map(|&p| self.at(p)).collect();
        for end in [points[0], points[points.len() - 1]] {
            self.painter.circle_filled(end, self.stroke.width * 0.5, self.stroke.color);
        }
        self.painter.add(Shape::line(points, self.stroke));
    }

    fn outline(&self, points: &[(f32, f32)]) {
        self.painter.add(Shape::closed_line(points.iter().map(|&p| self.at(p)).collect(), self.stroke));
    }

    fn curve(&self, points: [(f32, f32); 4]) {
        let points = points.map(|p| self.at(p));
        self.painter.add(CubicBezierShape::from_points_stroke(points, false, Color32::TRANSPARENT, self.stroke));
    }

    fn ring(&self, center: (f32, f32), radius: f32) {
        self.painter.circle_stroke(self.at(center), self.size(radius), self.stroke);
    }

    fn dot(&self, center: (f32, f32), radius: f32) {
        self.painter.circle_filled(self.at(center), self.size(radius), self.stroke.color);
    }
}

pub fn paint_tab_icon(painter: &Painter, center: Pos2, size: f32, tab: WorkspaceTab, color: Color32) {
    let pen = Pen::new(painter, center, size, color);
    match tab {
        // A block
        WorkspaceTab::Model => {
            pen.outline(&[(12.0, 2.5), (21.0, 7.5), (21.0, 16.5), (12.0, 21.5), (3.0, 16.5), (3.0, 7.5)]);
            pen.line(&[(3.0, 7.5), (12.0, 12.5), (21.0, 7.5)]);
            pen.line(&[(12.0, 12.5), (12.0, 21.5)]);
        }
        // A drop of paint
        WorkspaceTab::Materials => {
            pen.curve([(12.0, 2.5), (16.0, 7.5), (18.5, 11.0), (18.5, 14.5)]);
            pen.curve([(18.5, 14.5), (18.5, 23.2), (5.5, 23.2), (5.5, 14.5)]);
            pen.curve([(5.5, 14.5), (5.5, 11.0), (8.0, 7.5), (12.0, 2.5)]);
            pen.dot((12.0, 2.7), 1.2);
            pen.curve([(9.2, 14.8), (9.2, 16.6), (10.4, 17.6), (12.0, 17.7)]);
        }
        // A picture
        WorkspaceTab::Textures => {
            let frame = Rect::from_min_max(pen.at((3.0, 4.0)), pen.at((21.0, 20.0)));
            pen.painter.rect_stroke(frame, pen.size(3.0), pen.stroke, StrokeKind::Middle);
            pen.line(&[(4.2, 17.0), (9.0, 12.0), (13.0, 16.0), (16.0, 13.0), (20.0, 17.0)]);
            pen.dot((15.5, 8.5), 1.8);
        }
        // Somebody running
        WorkspaceTab::Animations => {
            pen.dot((14.0, 4.2), 2.7);
            pen.line(&[(5.0, 9.6), (10.0, 7.8), (14.0, 9.8), (16.0, 13.4), (20.0, 14.0)]);
            pen.line(&[(13.2, 9.6), (10.2, 15.0), (15.0, 17.2), (15.0, 22.0)]);
            pen.line(&[(10.2, 15.0), (8.2, 19.0), (4.2, 19.0)]);
        }
        // A star
        WorkspaceTab::Shaders => {
            let point = |i: usize| {
                let radius = if i % 2 == 0 { 10.0 } else { 4.9 };
                let angle = i as f32 / 10.0 * TAU;
                (12.0 + radius * angle.sin(), 12.8 - radius * angle.cos())
            };
            pen.outline(&std::array::from_fn::<_, 10, _>(point));
        }
        // Notes
        WorkspaceTab::Sound => {
            pen.line(&[(9.0, 18.0), (9.0, 5.0), (20.0, 3.0), (20.0, 16.0)]);
            pen.ring((6.2, 18.0), 2.9);
            pen.ring((17.2, 16.0), 2.9);
        }
    }
}

pub fn paint_sun(painter: &Painter, center: Pos2, size: f32, color: Color32) {
    let pen = Pen::new(painter, center, size, color);
    pen.dot((12.0, 12.0), 5.2);
    for i in 0..8 {
        let (sin, cos) = (i as f32 / 8.0 * TAU).sin_cos();
        pen.line(&[(12.0 + 8.4 * cos, 12.0 + 8.4 * sin), (12.0 + 10.4 * cos, 12.0 + 10.4 * sin)]);
    }
}

/// `background` is what shows through the bite taken out of the moon.
pub fn paint_moon(painter: &Painter, center: Pos2, size: f32, color: Color32, background: Color32) {
    let pen = Pen::new(painter, center, size, color);
    pen.dot((12.0, 12.0), 9.0);
    painter.circle_filled(pen.at((16.3, 8.2)), pen.size(7.4), background);
}

pub fn paint_gear(painter: &Painter, center: Pos2, size: f32, color: Color32) {
    let pen = Pen::new(painter, center, size, color);
    pen.ring((12.0, 12.0), 5.6);
    for i in 0..8 {
        let (sin, cos) = (i as f32 / 8.0 * TAU).sin_cos();
        pen.line(&[(12.0 + 7.0 * cos, 12.0 + 7.0 * sin), (12.0 + 9.8 * cos, 12.0 + 9.8 * sin)]);
    }
}

/// A triangle to play, or two bars to pause.
pub fn paint_play(painter: &Painter, center: Pos2, size: f32, color: Color32, playing: bool) {
    let pen = Pen::new(painter, center, size, color);
    if playing {
        for x in [5.5, 14.0] {
            let bar = Rect::from_min_max(pen.at((x, 4.5)), pen.at((x + 4.5, 19.5)));
            painter.rect_filled(bar, pen.size(1.2), color);
        }
    } else {
        let points = [(7.0, 3.5), (20.5, 12.0), (7.0, 20.5)].map(|p| pen.at(p)).to_vec();
        painter.add(Shape::convex_polygon(points, color, Stroke::NONE));
    }
}
