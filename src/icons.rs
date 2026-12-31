//! Crisp vector icons painted directly with `egui::Painter` on a 24x24 design grid,
//! matching SSBH Studio's clean Tabler-style line aesthetic with zero blur at any DPI.

use crate::app::WorkspaceTab;
use egui::{Color32, CornerRadius, Painter, Pos2, Rect, Shape, Stroke, StrokeKind, Vec2};
use std::f32::consts::PI;

fn pt(rect: Rect, x: f32, y: f32) -> Pos2 {
    Pos2::new(
        rect.left() + (x / 24.0) * rect.width(),
        rect.top() + (y / 24.0) * rect.height(),
    )
}

fn arc_points(rect: Rect, cx: f32, cy: f32, r: f32, start_rad: f32, end_rad: f32, steps: usize) -> Vec<Pos2> {
    (0..=steps)
        .map(|i| {
            let t = i as f32 / steps as f32;
            let a = start_rad + (end_rad - start_rad) * t;
            pt(rect, cx + r * a.cos(), cy + r * a.sin())
        })
        .collect()
}

/// Paint a crisp 24x24-grid vector icon for a workspace navigation rail tab.
pub fn paint_tab_icon(painter: &Painter, rect: Rect, tab: WorkspaceTab, color: Color32) {
    let sw = (rect.width() / 24.0 * 1.75).clamp(1.3, 2.2);
    let stroke = Stroke::new(sw, color);

    match tab {
        WorkspaceTab::Model => {
            // 3D isometric cube
            let top = pt(rect, 12.0, 2.8);
            let tr = pt(rect, 20.2, 7.5);
            let br = pt(rect, 20.2, 16.5);
            let bot = pt(rect, 12.0, 21.2);
            let bl = pt(rect, 3.8, 16.5);
            let tl = pt(rect, 3.8, 7.5);
            let mid = pt(rect, 12.0, 12.2);

            painter.add(Shape::closed_line(vec![top, tr, br, bot, bl, tl], stroke));
            painter.line_segment([tl, mid], stroke);
            painter.line_segment([tr, mid], stroke);
            painter.line_segment([mid, bot], stroke);
        }
        WorkspaceTab::Materials => {
            // Material / shader orb: outer circle, specular highlight arc, and diagonal latitude band
            let center = pt(rect, 12.0, 12.0);
            let radius = rect.width() * (8.6 / 24.0);
            painter.circle_stroke(center, radius, stroke);

            // Upper-left specular highlight arc
            let spec = arc_points(rect, 12.0, 12.0, 5.4, PI * 1.08, PI * 1.48, 10);
            painter.add(Shape::line(spec, stroke));

            // Lower-right subtle inner shading curve
            let shade = arc_points(rect, 12.0, 12.0, 5.4, PI * 0.08, PI * 0.52, 10);
            let soft = Stroke::new(sw * 0.85, Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 150));
            painter.add(Shape::line(shade, soft));

            // Center-top-left specular glint dot
            let dot_r = rect.width() * (1.2 / 24.0);
            painter.circle_filled(pt(rect, 9.2, 9.2), dot_r, color);
        }
        WorkspaceTab::Textures => {
            // Rounded image frame with sun & mountain peaks
            let frame = Rect::from_min_max(pt(rect, 3.2, 4.0), pt(rect, 20.8, 20.0));
            let rad = CornerRadius::same(((rect.width() / 24.0) * 2.6).round() as u8);
            painter.rect_stroke(frame, rad, stroke, StrokeKind::Middle);

            // Sun dot
            let sun_r = rect.width() * (1.5 / 24.0);
            painter.circle_filled(pt(rect, 15.8, 8.8), sun_r, color);

            // Mountain polyline
            let mtn = vec![
                pt(rect, 3.6, 17.6),
                pt(rect, 9.2, 11.4),
                pt(rect, 13.6, 16.0),
                pt(rect, 16.3, 13.2),
                pt(rect, 20.4, 17.6),
            ];
            painter.add(Shape::line(mtn, stroke));
        }
        WorkspaceTab::Animations => {
            // Filmstrip frame with sprocket dividers + centered play triangle
            let frame = Rect::from_min_max(pt(rect, 2.8, 4.2), pt(rect, 21.2, 19.8));
            let rad = CornerRadius::same(((rect.width() / 24.0) * 2.4).round() as u8);
            painter.rect_stroke(frame, rad, stroke, StrokeKind::Middle);

            // Left & right sprocket bars
            painter.line_segment([pt(rect, 6.8, 4.2), pt(rect, 6.8, 19.8)], stroke);
            painter.line_segment([pt(rect, 17.2, 4.2), pt(rect, 17.2, 19.8)], stroke);

            // Sprocket ticks
            for y in [8.2, 12.0, 15.8] {
                painter.line_segment([pt(rect, 3.0, y), pt(rect, 6.8, y)], stroke);
                painter.line_segment([pt(rect, 17.2, y), pt(rect, 21.0, y)], stroke);
            }

            // Play triangle inside center frame
            let tri = vec![
                pt(rect, 10.3, 9.2),
                pt(rect, 14.9, 12.0),
                pt(rect, 10.3, 14.8),
            ];
            painter.add(Shape::convex_polygon(tri, color, Stroke::NONE));
        }
        WorkspaceTab::Shaders => {
            // Shader code brackets: < / >
            let left = vec![
                pt(rect, 7.8, 7.2),
                pt(rect, 3.2, 12.0),
                pt(rect, 7.8, 16.8),
            ];
            let right = vec![
                pt(rect, 16.2, 7.2),
                pt(rect, 20.8, 12.0),
                pt(rect, 16.2, 16.8),
            ];
            painter.add(Shape::line(left, stroke));
            painter.add(Shape::line(right, stroke));
            painter.line_segment([pt(rect, 13.8, 5.8), pt(rect, 10.2, 18.2)], stroke);
        }
        WorkspaceTab::Sound => {
            // Speaker cone + two sound waves
            let speaker = vec![
                pt(rect, 3.4, 9.4),
                pt(rect, 7.4, 9.4),
                pt(rect, 12.4, 5.2),
                pt(rect, 12.4, 18.8),
                pt(rect, 7.4, 14.6),
                pt(rect, 3.4, 14.6),
            ];
            painter.add(Shape::closed_line(speaker, stroke));

            let wave1 = arc_points(rect, 13.2, 12.0, 3.8, -0.32 * PI, 0.32 * PI, 10);
            let wave2 = arc_points(rect, 13.2, 12.0, 7.0, -0.36 * PI, 0.36 * PI, 12);
            painter.add(Shape::line(wave1, stroke));
            painter.add(Shape::line(wave2, stroke));
        }
    }
}

/// Helper to create an icon rect centered inside `outer`.
pub fn centered_icon_rect(outer: Rect, size: f32) -> Rect {
    Rect::from_center_size(outer.center(), Vec2::splat(size))
}
