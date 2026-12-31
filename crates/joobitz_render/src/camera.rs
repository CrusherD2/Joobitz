//! Orbit/pan/zoom 3D camera with framing helpers.

use glam::{Mat4, Vec3};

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
            fov_y_rad: 40.0f32.to_radians(),
        }
    }
}

impl OrbitCamera {
    pub fn eye(&self) -> Vec3 {
        let cp = self.pitch.cos();
        let offset = Vec3::new(
            self.distance * cp * self.yaw.sin(),
            self.distance * self.pitch.sin(),
            self.distance * cp * self.yaw.cos(),
        );
        self.target + offset
    }

    pub fn view_matrix(&self) -> Mat4 {
        let eye = self.eye();
        let f = (self.target - eye).normalize();
        let s = f.cross(Vec3::Y).normalize();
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
        self.pitch = (self.pitch + dy * 0.007).clamp(-1.52, 1.52);
    }

    pub fn pan(&mut self, dx: f32, dy: f32) {
        let view = self.view_matrix();
        let right = Vec3::new(view.x_axis.x, view.y_axis.x, view.z_axis.x);
        let up = Vec3::new(view.x_axis.y, view.y_axis.y, view.z_axis.y);
        let scale = self.distance * 0.0016;
        self.target -= right * (dx * scale);
        self.target += up * (dy * scale);
    }

    pub fn zoom(&mut self, scroll_delta: f32) {
        let factor = (1.0 - scroll_delta * 0.0015).clamp(0.5, 1.8);
        self.distance = (self.distance * factor).clamp(1.0, 2000.0);
    }

    pub fn frame_bounds(&mut self, min: Vec3, max: Vec3) {
        let center = 0.5 * (min + max);
        let extent = (max - min).length().max(4.0);
        self.target = center;
        self.distance = (extent * 1.35).clamp(6.0, 800.0);
        self.yaw = 0.28;
        self.pitch = 0.18;
    }

    pub fn set_front(&mut self) {
        self.yaw = 0.0;
        self.pitch = 0.05;
    }

    pub fn set_side(&mut self) {
        self.yaw = std::f32::consts::FRAC_PI_2;
        self.pitch = 0.05;
    }

    pub fn set_top(&mut self) {
        self.yaw = 0.0;
        self.pitch = 1.48;
    }
}
