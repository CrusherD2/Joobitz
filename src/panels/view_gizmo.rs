//! The axis gizmo in the viewport's top right corner, ported from SSBH Studio's orientation widget.
//! Clicking an axis looks along it, clicking it again looks from the other side, and dragging orbits.

use crate::theme::tokens;
use egui::{Color32, Pos2, Rect, Sense, Stroke, Ui, Vec2};
use glam::Vec3;
use joobitz_render::OrbitCamera;
use std::f32::consts::{FRAC_PI_2, PI, TAU};

const RADIUS: f32 = 32.0;
const BALL: f32 = 10.0;
const MARGIN: f32 = 14.0;
/// How long a turn takes.
const TURN_SECONDS: f64 = 0.25;

/// A side to look from, as camera yaw and pitch. Listed in positive and negative pairs.
pub struct View {
    pub name: &'static str,
    letter: &'static str,
    direction: Vec3,
    color: Color32,
    yaw: f32,
    pitch: f32,
}

const X: Color32 = Color32::from_rgb(0xDC, 0x37, 0x32);
const Y: Color32 = Color32::from_rgb(0x1E, 0xAF, 0x0F);
const Z: Color32 = Color32::from_rgb(0x00, 0x82, 0xE0);

const fn view(name: &'static str, letter: &'static str, direction: Vec3, color: Color32, yaw: f32, pitch: f32) -> View {
    View { name, letter, direction, color, yaw, pitch }
}

pub const VIEWS: [View; 6] = [
    view("Right", "X", Vec3::X, X, FRAC_PI_2, 0.0),
    view("Left", "X", Vec3::NEG_X, X, -FRAC_PI_2, 0.0),
    view("Top", "Y", Vec3::Y, Y, 0.0, FRAC_PI_2),
    view("Bottom", "Y", Vec3::NEG_Y, Y, 0.0, -FRAC_PI_2),
    view("Front", "Z", Vec3::Z, Z, 0.0, 0.0),
    view("Back", "Z", Vec3::NEG_Z, Z, PI, 0.0),
];

/// A turn in progress.
pub struct Turn {
    from: (f32, f32),
    to: (f32, f32),
    start: f64,
    /// What this turn last set. Any other value means something else moved the camera.
    last: (f32, f32),
}

impl Turn {
    /// Turns to look from `VIEWS[index]`, or from the opposite side when already there.
    pub fn to_view(ctx: &egui::Context, camera: &OrbitCamera, index: usize) -> Self {
        let there = camera.direction().dot(VIEWS[index].direction) > 0.999;
        let target = &VIEWS[if there { index ^ 1 } else { index }];
        let from = (camera.yaw, camera.pitch);
        // The short way around.
        let yaw = from.0 + (target.yaw - from.0 + PI).rem_euclid(TAU) - PI;
        ctx.request_repaint();
        Self { from, to: (yaw, target.pitch), start: ctx.input(|i| i.time), last: from }
    }

    /// Moves the camera one frame along. Returns whether the turn goes on.
    pub fn step(&mut self, ctx: &egui::Context, camera: &mut OrbitCamera) -> bool {
        if (camera.yaw, camera.pitch) != self.last {
            return false;
        }
        let t = ((ctx.input(|i| i.time) - self.start) / TURN_SECONDS).clamp(0.0, 1.0) as f32;
        let ease = t * t * (3.0 - 2.0 * t);
        camera.yaw = self.from.0 + (self.to.0 - self.from.0) * ease;
        camera.pitch = self.from.1 + (self.to.1 - self.from.1) * ease;
        self.last = (camera.yaw, camera.pitch);
        ctx.request_repaint();
        t < 1.0
    }
}

/// The letters are strokes rather than font glyphs, so they stay centered in the small balls.
fn axis_label(painter: &egui::Painter, center: Pos2, letter: &str, negative: bool, color: Color32) {
    let (w, h) = (2.6, 3.5);
    let v = Vec2::new;
    let mut lines = match letter {
        "X" => vec![vec![v(-w, -h), v(w, h)], vec![v(-w, h), v(w, -h)]],
        "Y" => vec![vec![v(-w, -h), Vec2::ZERO, v(w, -h)], vec![Vec2::ZERO, v(0.0, h)]],
        _ => vec![vec![v(-w, -h), v(w, -h), v(-w, h), v(w, h)]],
    };
    if negative {
        lines.iter_mut().flatten().for_each(|p| p.x += 2.3);
        lines.push(vec![v(-4.9, 0.0), v(-1.7, 0.0)]);
    }
    for line in lines {
        let points = line.into_iter().map(|p| center + p).collect();
        painter.add(egui::Shape::line(points, Stroke::new(1.8, color)));
    }
}

fn rect_in(viewport: Rect) -> Rect {
    let size = Vec2::splat((RADIUS + BALL + 2.0) * 2.0);
    Rect::from_min_size(viewport.right_top() + Vec2::new(-MARGIN - size.x, MARGIN), size)
}

/// A place in the gizmo, from its middle in units of how far the balls reach.
#[cfg(test)]
pub fn ball_at(viewport: Rect, x: f32, y: f32) -> Pos2 {
    rect_in(viewport).center() + Vec2::new(x, y) * RADIUS
}

/// Draws the gizmo in a corner of `viewport`. Call after the viewport's own interaction, so clicks
/// on the gizmo go to it.
pub fn show(ui: &mut Ui, viewport: Rect, camera: &mut OrbitCamera, turn: &mut Option<Turn>) {
    if let Some(running) = turn
        && !running.step(ui.ctx(), camera)
    {
        *turn = None;
    }
    let rect = rect_in(viewport);
    let size = rect.size();
    if viewport.width() < size.x * 2.0 || viewport.height() < size.y * 1.5 {
        return;
    }
    let response = ui.interact(rect, ui.scope_id().with("view_gizmo"), Sense::click_and_drag());
    let center = rect.center();

    let rotation = camera.view_matrix();
    // Far axes first, so near ones draw on top.
    let mut order: Vec<(usize, Pos2, f32)> = VIEWS
        .iter()
        .enumerate()
        .map(|(i, view)| {
            let v = rotation.transform_vector3(view.direction);
            (i, center + Vec2::new(v.x, -v.y) * RADIUS, v.z)
        })
        .collect();
    order.sort_by(|a, b| a.2.total_cmp(&b.2));
    let hovered = response.hover_pos().and_then(|p| {
        order.iter().rev().find(|(_, pos, _)| pos.distance(p) <= BALL + 2.0).map(|&(i, ..)| i)
    });

    let painter = ui.painter_at(rect);
    if response.hovered() || response.dragged() {
        painter.circle_filled(center, RADIUS + BALL, Color32::from_white_alpha(18));
    }
    for &(i, pos, _) in &order {
        let reach = pos - center;
        if i % 2 == 0 && reach.length() > BALL {
            let end = pos - reach.normalized() * BALL;
            painter.line_segment([center, end], Stroke::new(6.0, tokens::line()));
            painter.line_segment([center, end], Stroke::new(2.8, VIEWS[i].color));
        }
    }
    for &(i, pos, depth) in &order {
        let view = &VIEWS[i];
        let negative = i % 2 == 1;
        let lit = hovered == Some(i);
        // Looking straight along a negative axis, it is filled so the positive one behind it
        // doesn't show through.
        if !negative || lit || depth > 0.999 {
            painter.circle(pos, BALL, view.color, Stroke::new(2.5, if lit { tokens::COIN } else { tokens::line() }));
            let color = Color32::WHITE;
            axis_label(&painter, pos, view.letter, negative, color);
        } else {
            painter.circle(pos, BALL - 3.5, Color32::from_gray(240), Stroke::new(2.5, tokens::line()));
        }
    }

    if response.dragged() {
        let delta = response.drag_delta();
        camera.orbit(delta.x, delta.y);
    } else if response.clicked()
        && let Some(i) = hovered
    {
        *turn = Some(Turn::to_view(ui.ctx(), camera, i));
    }
    response.on_hover_text(match hovered {
        Some(i) => format!("{} view. Click again to look from the opposite side.", VIEWS[i].name),
        None => "Click an axis to look along it. Drag to orbit.".to_owned(),
    });
}
