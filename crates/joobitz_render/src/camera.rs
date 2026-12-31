//! Orbit/pan/zoom 3D camera with framing helpers.

use glam::{Mat4, Vec3};
use std::f32::consts::FRAC_PI_2;

/// The usual field of view from top to bottom, in degrees.
pub const DEFAULT_FOV: f32 = 40.0;

#[derive(Debug, Clone)]
pub struct OrbitCamera {
    pub target: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
    pub fov_y_rad: f32,
}

impl Default for OrbitCamera {
    fn default() -> Self {
        Self {
            target: Vec3::new(0.0, 12.0, 0.0),
            yaw: 0.35,
            pitch: 0.22,
            distance: 42.0,
            fov_y_rad: DEFAULT_FOV.to_radians(),
        }
    }
}

impl OrbitCamera {
    /// From the target toward the camera.
    pub fn direction(&self) -> Vec3 {
        let (sp, cp) = self.pitch.sin_cos();
        let (sy, cy) = self.yaw.sin_cos();
        Vec3::new(cp * sy, sp, cp * cy)
    }

    pub fn eye(&self) -> Vec3 {
        self.target + self.direction() * self.distance
    }

    pub fn view_matrix(&self) -> Mat4 {
        let eye = self.eye();
        let f = -self.direction();
        // From the yaw rather than from the up vector, so looking straight down works.
        let s = Vec3::new(self.yaw.cos(), 0.0, -self.yaw.sin());
        let u = s.cross(f);
        Mat4::from_cols_array(&[
            s.x, u.x, -f.x, 0.0,
            s.y, u.y, -f.y, 0.0,
            s.z, u.z, -f.z, 0.0,
            -s.dot(eye), -u.dot(eye), f.dot(eye), 1.0,
        ])
    }

    pub fn proj_matrix(&self, aspect: f32) -> Mat4 {
        let near = (self.distance * 0.005).clamp(0.05, 1.0);
        let far = (self.distance * 40.0).max(500.0);
        let f = 1.0 / (0.5 * self.fov_y_rad).tan();
        let inv_range = 1.0 / (near - far);
        // Right-handed perspective with WebGPU/Vulkan [0, 1] depth range
        Mat4::from_cols_array(&[
            f / aspect.max(0.01), 0.0, 0.0, 0.0,
            0.0, f, 0.0, 0.0,
            0.0, 0.0, far * inv_range, -1.0,
            0.0, 0.0, near * far * inv_range, 0.0,
        ])
    }

    pub fn orbit(&mut self, dx: f32, dy: f32) {
        self.yaw -= dx * 0.007;
        self.pitch = (self.pitch + dy * 0.007).clamp(-FRAC_PI_2, FRAC_PI_2);
    }

    pub fn pan(&mut self, dx: f32, dy: f32) {
        let view = self.view_matrix();
        let right = Vec3::new(view.x_axis.x, view.y_axis.x, view.z_axis.x);
        let up = Vec3::new(view.x_axis.y, view.y_axis.y, view.z_axis.y);
        let scale = self.distance * 0.0016 * self.zoom_out();
        self.target -= right * (dx * scale);
        self.target += up * (dy * scale);
    }

    pub fn zoom(&mut self, scroll_delta: f32) {
        let factor = (1.0 - scroll_delta * 0.0015).clamp(0.5, 1.8);
        self.distance = (self.distance * factor).clamp(1.0, 2000.0);
    }

    /// Moves so the box fills the view, looking the way it already does.
    pub fn frame_bounds(&mut self, min: Vec3, max: Vec3) {
        self.target = 0.5 * (min + max);
        self.distance = ((max - min).length().max(4.0) * 1.35 / self.zoom_out()).clamp(6.0, 800.0);
    }

    /// How much more fits in the view than with the usual field of view.
    fn zoom_out(&self) -> f32 {
        (0.5 * self.fov_y_rad).tan() / (0.5 * DEFAULT_FOV.to_radians()).tan()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn view_matrix_is_right_handed_from_every_side() {
        for (yaw, pitch) in [(0.0, 0.0), (0.7, 0.4), (-2.0, -1.0), (0.0, FRAC_PI_2), (1.0, -FRAC_PI_2)] {
            let camera = OrbitCamera { yaw, pitch, ..Default::default() };
            let view = camera.view_matrix();
            assert!((view.determinant() - 1.0).abs() < 1e-4);
            // The target is straight ahead, and world up never points down on screen.
            let target = view.transform_point3(camera.target);
            assert!((target - Vec3::new(0.0, 0.0, -camera.distance)).length() < 1e-3, "{target}");
            assert!(view.transform_vector3(Vec3::Y).y > -1e-4);
        }
    }
}
