//! Deterministic CPU orthographic rasterizer, connected right-angle triangle grid,
//! embedded 5x7 coordinate labels, and color-coded skeleton overlay rendering.

use glam::Vec3;
use serde::Serialize;
use tiny_skia::{Color, Paint, PathBuilder, Pixmap, PixmapMut, Stroke, Transform};

use crate::glb::Aabb;
use crate::skeleton::{is_root_helper, joint_tail, Rig, Template};

#[derive(Debug, Clone, Serialize)]
pub struct CameraMeta {
    pub view: String,
    pub width: u32,
    pub height: u32,
    pub eye: [f32; 3],
    pub forward: [f32; 3],
    pub right: [f32; 3],
    pub up: [f32; 3],
    pub center: [f32; 3],
    pub half_width: f32,
    pub half_height: f32,
    pub grid_step: f32,
    /// world point for pixel (px, py) = center + right*(u) + up*(v), where
    /// u = (px/(W-1)*2 - 1)*half_width, v = (1 - py/(H-1)*2)*half_height
    pub pixel_to_world: String,
    pub world_to_pixel: String,
}

#[derive(Debug, Clone)]
pub struct Camera {
    pub name: String,
    pub eye: Vec3,
    pub forward: Vec3,
    pub right: Vec3,
    pub up: Vec3,
    pub center: Vec3,
    pub half_w: f32,
    pub half_h: f32,
    pub grid_step: f32,
}

impl Camera {
    pub fn new(name: &str, center: Vec3, right: Vec3, up: Vec3, forward: Vec3, bbox: &Aabb, width: u32, height: u32, margin: f32, grid_step: f32) -> Self {
        let corners = [
            Vec3::new(bbox.min.x, bbox.min.y, bbox.min.z),
            Vec3::new(bbox.min.x, bbox.min.y, bbox.max.z),
            Vec3::new(bbox.min.x, bbox.max.y, bbox.min.z),
            Vec3::new(bbox.min.x, bbox.max.y, bbox.max.z),
            Vec3::new(bbox.max.x, bbox.min.y, bbox.min.z),
            Vec3::new(bbox.max.x, bbox.min.y, bbox.max.z),
            Vec3::new(bbox.max.x, bbox.max.y, bbox.min.z),
            Vec3::new(bbox.max.x, bbox.max.y, bbox.max.z),
        ];
        let mut ext_r = 0.0f32;
        let mut ext_u = 0.0f32;
        let mut ext_f = 0.0f32;
        for c in corners {
            let d = c - center;
            ext_r = ext_r.max(d.dot(right).abs());
            ext_u = ext_u.max(d.dot(up).abs());
            ext_f = ext_f.max(d.dot(forward).abs());
        }
        let aspect = width as f32 / height as f32;
        let half_h = (ext_u * margin).max(ext_r * margin / aspect).max(0.01);
        let half_w = half_h * aspect;
        let eye = center - forward * (ext_f + half_w + half_h + 1.0);
        Self { name: name.into(), eye, forward, right, up, center, half_w, half_h, grid_step }
    }

    pub fn meta(&self, width: u32, height: u32) -> CameraMeta {
        CameraMeta {
            view: self.name.clone(),
            width,
            height,
            eye: self.eye.to_array(),
            forward: self.forward.to_array(),
            right: self.right.to_array(),
            up: self.up.to_array(),
            center: self.center.to_array(),
            half_width: self.half_w,
            half_height: self.half_h,
            grid_step: self.grid_step,
            pixel_to_world: "center + right*((px/(W-1)*2-1)*half_width) + up*((1-py/(H-1)*2)*half_height)".into(),
            world_to_pixel: "px=((dot(p-center,right)/half_width+1)/2)*(W-1); py=((1-dot(p-center,up)/half_height)/2)*(H-1)".into(),
        }
    }

    /// Returns (px, py, depth) where larger depth = farther from camera.
    pub fn project(&self, p: Vec3, width: u32, height: u32) -> [f32; 3] {
        let d = p - self.center;
        let u = d.dot(self.right);
        let v = d.dot(self.up);
        let px = (u / self.half_w * 0.5 + 0.5) * (width - 1) as f32;
        let py = (0.5 - v / self.half_h * 0.5) * (height - 1) as f32;
        let depth = (p - self.eye).dot(self.forward);
        [px, py, depth]
    }

    pub fn pixel_to_world(&self, px: f32, py: f32, width: u32, height: u32) -> Vec3 {
        let u = (px / (width - 1) as f32 * 2.0 - 1.0) * self.half_w;
        let v = (1.0 - py / (height - 1) as f32 * 2.0) * self.half_h;
        self.center + self.right * u + self.up * v
    }
}

pub fn make_camera(view: &str, bbox: &Aabb, width: u32, height: u32, grid_step: f32) -> Camera {
    //basis: right x up = -forward
    let (right, up, forward) = match view {
        "front" => (Vec3::X, Vec3::Y, -Vec3::Z),
        "back" => (-Vec3::X, Vec3::Y, Vec3::Z),
        "side" => (Vec3::Z, Vec3::Y, Vec3::X),       // camera at -X, +Z is screen-right
        "side_left" => (-Vec3::Z, Vec3::Y, -Vec3::X), // camera at +X
        "top" => (Vec3::X, -Vec3::Z, -Vec3::Y),      // camera at +Y, +X right (matches front), +Z is screen-down
        "bottom" => (Vec3::X, -Vec3::Z, Vec3::Y),
        "q34" => {
            let (s, c) = 35f32.to_radians().sin_cos();
            (Vec3::new(c, 0.0, -s), Vec3::Y, Vec3::new(-s, 0.0, -c))
        }
        _ => (Vec3::X, Vec3::Y, -Vec3::Z),
    };
    let center = bbox.center();
    // Snap the constant (forward) axis to zero where safe so grid labels are clean.
    let center = Vec3::new(
        if forward.x.abs() > 0.9 { 0.0 } else { center.x },
        if forward.y.abs() > 0.9 { 0.0 } else { center.y },
        if forward.z.abs() > 0.9 { 0.0 } else { center.z },
    );
    Camera::new(view, center, right, up, forward, bbox, width, height, 1.12, grid_step)
}

pub struct Framebuffer {
    pub width: u32,
    pub height: u32,
    pub color: Vec<u8>,
    pub depth: Vec<f32>,
}

impl Framebuffer {
    pub fn new(width: u32, height: u32, bg: [u8; 4]) -> Self {
        Self {
            width,
            height,
            color: bg.repeat((width * height) as usize),
            depth: vec![f32::INFINITY; (width * height) as usize],
        }
    }

    pub fn blend_pixel(&mut self, x: u32, y: u32, rgba: [u8; 4], depth: f32, depth_test: bool, depth_write: bool) {
        let idx = (y * self.width + x) as usize;
        if depth_test && depth >= self.depth[idx] {
            return;
        }
        let a = rgba[3] as f32 / 255.0;
        if a <= 0.0 { return; }
        let dst = &mut self.color[idx * 4..idx * 4 + 4];
        let ia = 1.0 - a;
        for k in 0..3 {
            dst[k] = (rgba[k] as f32 * a + dst[k] as f32 * ia).round().clamp(0.0, 255.0) as u8;
        }
        dst[3] = ((255.0 * a + dst[3] as f32 * ia).round().clamp(0.0, 255.0)) as u8;
        if depth_write {
            self.depth[idx] = depth;
        }
    }

    /// Rasterize a triangle with barycentric depth interpolation.
    pub fn triangle(&mut self, v0: [f32; 3], v1: [f32; 3], v2: [f32; 3], rgba: [u8; 4], depth_test: bool, depth_write: bool) {
        let w = self.width as f32;
        let h = self.height as f32;
        let area = (v1[0] - v0[0]) * (v2[1] - v0[1]) - (v1[1] - v0[1]) * (v2[0] - v0[0]);
        if area.abs() < 1e-6 { return; }
        let (a, b, c) = if area > 0.0 { (v0, v1, v2) } else { (v0, v2, v1) };
        let area = area.abs();
        let min_x = (a[0].min(b[0]).min(c[0]).floor().max(0.0)) as u32;
        let max_x = (a[0].max(b[0]).max(c[0]).ceil().min(w - 1.0)) as u32;
        let min_y = (a[1].min(b[1]).min(c[1]).floor().max(0.0)) as u32;
        let max_y = (a[1].max(b[1]).max(c[1]).ceil().min(h - 1.0)) as u32;
        if min_x > max_x || min_y > max_y { return; }
        for y in min_y..=max_y {
            let py = y as f32 + 0.5;
            for x in min_x..=max_x {
                let px = x as f32 + 0.5;
                let w0 = (b[0] - a[0]) * (py - a[1]) - (b[1] - a[1]) * (px - a[0]);
                let w1 = (c[0] - b[0]) * (py - b[1]) - (c[1] - b[1]) * (px - b[0]);
                let w2 = (a[0] - c[0]) * (py - c[1]) - (a[1] - c[1]) * (px - c[0]);
                if w0 < -1e-5 || w1 < -1e-5 || w2 < -1e-5 { continue; }
                let s = w0 + w1 + w2;
                if s.abs() < 1e-9 { continue; }
                let depth = (w1 * a[2] + w2 * b[2] + w0 * c[2]) / s;
                self.blend_pixel(x, y, rgba, depth, depth_test, depth_write);
            }
        }
        let _ = area;
    }

    pub fn disk(&mut self, cx: f32, cy: f32, radius: f32, rgb: [u8; 3], alpha: u8, depth: f32, depth_test: bool, depth_write: bool) {
        if radius <= 0.0 { return; }
        let min_x = (cx - radius - 1.0).floor().max(0.0) as u32;
        let max_x = (cx + radius + 1.0).ceil().min(self.width as f32 - 1.0) as u32;
        let min_y = (cy - radius - 1.0).floor().max(0.0) as u32;
        let max_y = (cy + radius + 1.0).ceil().min(self.height as f32 - 1.0) as u32;
        for y in min_y..=max_y {
            for x in min_x..=max_x {
                let dx = x as f32 + 0.5 - cx;
                let dy = y as f32 + 0.5 - cy;
                let d = (dx * dx + dy * dy).sqrt();
                if d > radius + 0.5 { continue; }
                let cov = (radius + 0.5 - d).clamp(0.0, 1.0);
                let a = (alpha as f32 * cov).round().clamp(0.0, 255.0) as u8;
                self.blend_pixel(x, y, [rgb[0], rgb[1], rgb[2], a], depth, depth_test, depth_write);
            }
        }
    }

    /// Convert straight-alpha RGBA to a tiny-skia premultiplied pixmap.
    fn to_pixmap(&self) -> Pixmap {
        let mut pm = Pixmap::new(self.width, self.height).expect("pixmap");
        for (i, chunk) in self.color.chunks_exact(4).enumerate() {
            let a = chunk[3] as u32;
            pm.data_mut()[i * 4..i * 4 + 4].copy_from_slice(&[
                (chunk[0] as u32 * a / 255) as u8,
                (chunk[1] as u32 * a / 255) as u8,
                (chunk[2] as u32 * a / 255) as u8,
                chunk[3],
            ]);
        }
        pm
    }

    fn from_pixmap(&mut self, pm: &Pixmap) {
        for (i, chunk) in pm.data().chunks_exact(4).enumerate() {
            let a = chunk[3] as u32;
            let c = if a == 0 { [0, 0, 0, 0] } else {
                [
                    ((chunk[0] as u32 * 255 + a / 2) / a).min(255) as u8,
                    ((chunk[1] as u32 * 255 + a / 2) / a).min(255) as u8,
                    ((chunk[2] as u32 * 255 + a / 2) / a).min(255) as u8,
                    chunk[3],
                ]
            };
            self.color[i * 4..i * 4 + 4].copy_from_slice(&c);
        }
    }

    pub(crate) fn with_pixmap(&mut self, f: impl FnOnce(PixmapMut<'_>)) {
        let mut pm = self.to_pixmap();
        f(pm.as_mut());
        self.from_pixmap(&pm);
    }

}

fn draw_bitmap_text(pm: &mut PixmapMut<'_>, x: f32, y: f32, s: &str, rgb: [u8; 3], scale: u32, shadow: bool) {
    let mut cx = x;
    for ch in s.chars() {
        let glyph = glyph5x7(ch);
        for (row, bits) in glyph.iter().enumerate() {
            for col in 0..5 {
                if (bits >> (4 - col)) & 1 != 0 {
                    let px = cx + col as f32 * scale as f32;
                    let py = y + row as f32 * scale as f32;
                    let w = pm.width() as i32;
                    let h = pm.height() as i32;
                    for dy in 0..scale as i32 {
                        for dx in 0..scale as i32 {
                            let ix = px as i32 + dx;
                            let iy = py as i32 + dy;
                            if ix < 0 || iy < 0 || ix >= w || iy >= h { continue; }
                            let p = (iy as usize * pm.width() as usize + ix as usize) * 4;
                            // premultiplied RGBA
                            pm.data_mut()[p..p + 4].copy_from_slice(&[
                                (rgb[0] as u32 * 255 / 255) as u8,
                                (rgb[1] as u32 * 255 / 255) as u8,
                                (rgb[2] as u32 * 255 / 255) as u8,
                                255,
                            ]);
                        }
                    }
                }
            }
        }
        cx += 6.0 * scale as f32;
    }
    let _ = shadow;
}

/// Compact 5x7 bitmap font (one byte per row, MSB = leftmost pixel).
fn glyph5x7(ch: char) -> [u8; 7] {
    let c = ch.to_ascii_uppercase();
    match c {
        '0' => [14, 17, 19, 21, 25, 17, 14],
        '1' => [4, 12, 4, 4, 4, 4, 14],
        '2' => [14, 17, 1, 2, 4, 8, 31],
        '3' => [31, 2, 4, 2, 1, 17, 14],
        '4' => [2, 6, 10, 18, 31, 2, 2],
        '5' => [31, 16, 30, 1, 1, 17, 14],
        '6' => [6, 8, 16, 30, 17, 17, 14],
        '7' => [31, 1, 2, 4, 8, 8, 8],
        '8' => [14, 17, 17, 14, 17, 17, 14],
        '9' => [14, 17, 17, 15, 1, 2, 12],
        'A' => [14, 17, 17, 31, 17, 17, 17],
        'B' => [30, 17, 17, 30, 17, 17, 30],
        'C' => [14, 17, 16, 16, 16, 17, 14],
        'D' => [28, 18, 17, 17, 17, 18, 28],
        'E' => [31, 16, 16, 30, 16, 16, 31],
        'F' => [31, 16, 16, 30, 16, 16, 16],
        'G' => [14, 17, 16, 23, 17, 17, 14],
        'H' => [17, 17, 17, 31, 17, 17, 17],
        'I' => [14, 4, 4, 4, 4, 4, 14],
        'J' => [7, 2, 2, 2, 2, 18, 12],
        'K' => [17, 18, 20, 24, 20, 18, 17],
        'L' => [16, 16, 16, 16, 16, 16, 31],
        'M' => [17, 27, 21, 21, 17, 17, 17],
        'N' => [17, 25, 21, 19, 17, 17, 17],
        'O' => [14, 17, 17, 17, 17, 17, 14],
        'P' => [30, 17, 17, 30, 16, 16, 16],
        'Q' => [14, 17, 17, 17, 21, 18, 13],
        'R' => [30, 17, 17, 30, 20, 18, 17],
        'S' => [15, 16, 16, 14, 1, 1, 30],
        'T' => [31, 4, 4, 4, 4, 4, 4],
        'U' => [17, 17, 17, 17, 17, 17, 14],
        'V' => [17, 17, 17, 17, 17, 10, 4],
        'W' => [17, 17, 17, 21, 21, 27, 17],
        'X' => [17, 17, 10, 4, 10, 17, 17],
        'Y' => [17, 17, 10, 4, 4, 4, 4],
        'Z' => [31, 1, 2, 4, 8, 16, 31],
        '.' => [0, 0, 0, 0, 0, 12, 12],
        ',' => [0, 0, 0, 0, 4, 4, 8],
        '-' => [0, 0, 0, 31, 0, 0, 0],
        '+' => [0, 4, 4, 31, 4, 4, 0],
        '(' => [2, 4, 8, 8, 8, 4, 2],
        ')' => [8, 4, 2, 2, 2, 4, 8],
        ':' => [0, 4, 4, 0, 4, 4, 0],
        '/' => [1, 1, 2, 4, 8, 16, 16],
        '=' => [0, 0, 31, 0, 31, 0, 0],
        '_' => [0, 0, 0, 0, 0, 0, 31],
        '[' => [14, 8, 8, 8, 8, 8, 14],
        ']' => [14, 2, 2, 2, 2, 2, 14],
        '#' => [10, 10, 31, 10, 31, 10, 10],
        ' ' | _ => [0; 7],
    }
}

/// Draw the connected right-angle triangle coordinate grid on the camera plane.
/// Labels show the two in-plane world coordinates (rounded to the grid step).
pub fn draw_grid(fb: &mut Framebuffer, cam: &Camera, requested_step: f32) {
    let w = fb.width as f32;
    let fw = fb.width as f32;
    if requested_step <= 0.0 { return; }
    // Keep grid lines and labels legible regardless of requested step.
    let mut step = requested_step;
    let mut spacing_px = step / (2.0 * cam.half_w) * fw;
    while spacing_px < 14.0 && step < cam.half_w {
        step *= 2.0;
        spacing_px *= 2.0;
    }
    let label_stride = ((72.0 / spacing_px).ceil() as usize).max(1);
    let h = fb.height as f32;
    let r_min = (-cam.half_w / step).floor() as i32;
    let r_max = (cam.half_w / step).ceil() as i32;
    let u_min = (-cam.half_h / step).floor() as i32;
    let u_max = (cam.half_h / step).ceil() as i32;
    let (fw_u32, fh_u32) = (fb.width, fb.height);
    let p = |kr: i32, ku: i32| -> [f32; 2] {
        let pr = cam.project(cam.center + cam.right * (kr as f32 * step) + cam.up * (ku as f32 * step), fw_u32, fh_u32);
        [pr[0], pr[1]]
    };
    let decimals = if step < 0.02 { 3 } else if step < 0.2 { 2 } else { 1 };
    let mut labels: Vec<(f32, f32, String)> = Vec::new();
    for kr in (r_min..=r_max).step_by(label_stride.max(1) as usize) {
        for ku in (u_min..=u_max).step_by(label_stride.max(1) as usize) {
            let wp = cam.center + cam.right * (kr as f32 * step) + cam.up * (ku as f32 * step);
            let pr = cam.project(wp, fb.width, fb.height);
            let (a, b) = axis_pair(&cam.name, wp);
            let s = format!("{:.dec$},{:.dec$}", a, b, dec = decimals);
            let text_w = s.len() as f32 * 6.0 + 4.0;
            if pr[0] > 4.0 && pr[0] + text_w < w - 2.0 && pr[1] > 22.0 && pr[1] < h - 10.0 {
                labels.push((pr[0] + 3.0, pr[1] + 2.0, s));
            }
        }
    }
    let narrow = w < 520.0;
    let header = if narrow {
        format!("{} {}M {}", cam.name.to_uppercase(), step, short_axes(&cam.name))
    } else {
        format!("{} VIEW  GRID={:.dec$}M  AXES={}", cam.name.to_uppercase(), step, axis_names(&cam.name), dec = decimals)
    };
    let header_scale = if narrow { 1 } else { 2 };
    let stroke = |pm: &mut PixmapMut<'_>, a: [f32; 2], b: [f32; 2], col: [u8; 4], width: f32| {
        let mut pb = PathBuilder::new();
        pb.move_to(a[0], a[1]);
        pb.line_to(b[0], b[1]);
        if let Some(path) = pb.finish() {
            let mut paint = Paint::default();
            paint.set_color(Color::from_rgba8(col[0], col[1], col[2], col[3]));
            paint.anti_alias = true;
            pm.stroke_path(&path, &paint, &Stroke { width, ..Stroke::default() }, Transform::identity(), None);
        }
    };
    fb.with_pixmap(|mut pm| {
        for kr in r_min..=r_max {
            let col = if kr == 0 { [255, 220, 90, 170] } else { [110, 170, 210, 75] };
            stroke(&mut pm, p(kr, u_min), p(kr, u_max), col, if kr == 0 { 2.0 } else { 1.0 });
        }
        for ku in u_min..=u_max {
            let col = if ku == 0 { [255, 220, 90, 170] } else { [110, 170, 210, 75] };
            stroke(&mut pm, p(r_min, ku), p(r_max, ku), col, if ku == 0 { 2.0 } else { 1.0 });
        }
        for kr in r_min..r_max {
            for ku in u_min..u_max {
                let (a, b) = if (kr + ku) & 1 == 0 { (p(kr, ku), p(kr + 1, ku + 1)) } else { (p(kr, ku + 1), p(kr + 1, ku)) };
                stroke(&mut pm, a, b, [90, 150, 190, 48], 0.8);
            }
        }
        for (x, y, s) in &labels {
            draw_bitmap_text(&mut pm, *x, *y, s, [228, 238, 248], 1, true);
        }
        draw_bitmap_text(&mut pm, 6.0, 6.0, &header, [255, 230, 120], header_scale, true);
    });
}

fn axis_names(view: &str) -> &'static str {
    match view {
        "front" | "back" => "H:X V:Y (Z FIXED)",
        "side" | "side_left" => "H:Z V:Y (X FIXED)",
        "top" => "H:+X V:-Z (Y FIXED)",
        "bottom" => "H:+X V:+Z (Y FIXED)",
        _ => "H:R V:U",
    }
}

fn short_axes(view: &str) -> &'static str {
    match view {
        "front" | "back" => "H:X V:Y",
        "side" => "H:Z V:Y",
        "side_left" => "H:-Z V:Y",
        "top" => "H:X V:-Z",
        "bottom" => "H:X V:Z",
        _ => "H:R V:U",
    }
}

fn axis_pair(view: &str, p: Vec3) -> (f32, f32) {
    match view {
        "front" | "back" => (p.x, p.y),
        "side" | "side_left" => (p.z, p.y),
        "top" | "bottom" => (p.x, p.z),
        _ => (p.x, p.y),
    }
}

pub fn chain_color(chain: &str) -> [u8; 3] {
    match chain {
        "left" => [70, 220, 255],
        "right" => [255, 120, 80],
        _ => [130, 255, 130],
    }
}

/// Draw a 3D octahedral bone between head and tail.
fn bone_octahedron(fb: &mut Framebuffer, cam: &Camera, head: Vec3, tail: Vec3, rgb: [u8; 3], alpha: u8, depth_test: bool, depth_write: bool, scale: f32) {
    let axis = tail - head;
    let len = axis.length();
    if len < 1e-5 { return; }
    let dir = axis / len;
    let up_ref = if dir.abs().dot(Vec3::Y) > 0.95 { Vec3::X } else { Vec3::Y };
    let side = dir.cross(up_ref).normalize();
    let up = side.cross(dir).normalize();
    let radius = (len * 0.14).clamp(0.004, 0.022) * scale;
    let mid = head + axis * 0.5;
    let ring = [
        mid + side * radius,
        mid + up * radius,
        mid - side * radius,
        mid - up * radius,
    ];
    let proj = |p: Vec3| cam.project(p, fb.width, fb.height);
    let h = proj(head);
    let t = proj(tail);
    let r: Vec<[f32; 3]> = ring.iter().map(|p| proj(*p)).collect();
    let rgba = [rgb[0], rgb[1], rgb[2], alpha];
    for i in 0..4 {
        let j = (i + 1) % 4;
        fb.triangle(h, r[i], r[j], rgba, depth_test, depth_write);
        fb.triangle(t, r[j], r[i], rgba, depth_test, depth_write);
    }
}

/// Two-pass skeleton rendering: dim occluded segments against the mesh depth,
/// then draw the full color-coded skeleton on top so internal joints stay visible.
pub fn draw_skeleton(fb: &mut Framebuffer, cam: &Camera, rig: &Rig, tpl: &Template, joint_radius: f32) {
    let tmap = tpl.map();
    let w = fb.width as f32;
    let px_per_meter = w / (2.0 * cam.half_w);

    for pass in 0..2 {
        let (alpha, dim, depth_test, depth_write) = if pass == 0 {
            (90u8, true, true, true)   // occluded behind mesh (dim)
        } else {
            (255u8, false, false, false) // always visible (full color)
        };
        for j in &rig.joints {
            // Non-anatomical helper roots (e.g. `_rootJoint` at the ground origin) are not
            // bones and must never be drawn as skeleton segments outside the mesh.
            if is_root_helper(tpl, &j.name) {
                continue;
            }
            let head = Vec3::from_array(j.position);
            let chain = tmap.get(&j.name).map(|t| t.chain.as_str()).unwrap_or("center");
            let rgb0 = chain_color(chain);
            let rgb = if dim { rgb0.map(|v| (v as f32 * 0.35) as u8) } else { rgb0 };
            let tail = joint_tail(rig, tpl, &j.name);
            let is_end = tmap.get(&j.name).map(|t| t.children.is_empty()).unwrap_or(false);
            if !is_end {
                bone_octahedron(fb, cam, head, tail, rgb, alpha, depth_test, depth_write, 1.0);
            }
            let p = cam.project(head, fb.width, fb.height);
            let depth = p[2];
            let radius = (joint_radius * px_per_meter).clamp(1.2, 14.0);
            fb.disk(p[0], p[1], radius, rgb, alpha, depth, depth_test, depth_write);
            if !dim {
                fb.disk(p[0], p[1], radius * 0.45, [255, 255, 255], 220, depth - 1e-4, false, false);
            }
        }
    }
}
