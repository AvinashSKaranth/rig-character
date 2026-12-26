//! Orthographic multi-view renderer: shaded mesh, 50% transparency overlay,
//! wireframe option, triangulated coordinate grid, and pixel->world metadata.

use glam::{Mat4, Vec3};
use serde::Serialize;
use serde_json::{json, Value};
use std::fs;
use std::path::Path;

use crate::glb::{Aabb, PrimitiveGeometry};
use crate::raster::{draw_grid, draw_skeleton, make_camera, Camera, CameraMeta, Framebuffer};
use crate::skeleton::{Rig, Template};

#[derive(Debug, Clone)]
pub struct RenderOptions {
    pub width: u32,
    pub height: u32,
    pub mesh_alpha: u8,
    pub wireframe: bool,
    pub grid: bool,
    pub grid_step: f32,
    pub bbox: Option<Aabb>,
    pub skeleton: Option<(Rig, Template)>,
    pub joint_radius: f32,
    pub bg: [u8; 4],
    pub label_prefix: String,
}

impl Default for RenderOptions {
    fn default() -> Self {
        Self {
            width: 1024,
            height: 1024,
            mesh_alpha: 255,
            wireframe: false,
            grid: true,
            grid_step: 0.1,
            bbox: None,
            skeleton: None,
            joint_radius: 0.008,
            bg: [22, 26, 34, 255],
            label_prefix: String::new(),
        }
    }
}

pub fn render_mesh(fb: &mut Framebuffer, geoms: &[PrimitiveGeometry], norm: Mat4, cam: &Camera, opts: &RenderOptions) {
    let light = Vec3::new(0.45, 0.78, 0.62).normalize();
    let base = [178.0f32, 194.0f32, 210.0f32];
    let mut wire: Vec<([f32; 2], [f32; 2])> = Vec::new();
    for g in geoms {
        let verts: Vec<Vec3> = g.positions.iter().map(|p| norm.transform_point3(*p)).collect();
        let screen: Vec<[f32; 3]> = verts.iter().map(|p| cam.project(*p, fb.width, fb.height)).collect();
        for chunk in g.indices.chunks_exact(3) {
            let (i0, i1, i2) = (chunk[0] as usize, chunk[1] as usize, chunk[2] as usize);
            if i0 >= verts.len() || i1 >= verts.len() || i2 >= verts.len() { continue; }
            let face_n = (verts[i1] - verts[i0]).cross(verts[i2] - verts[i0]).normalize_or_zero();
            let n = g.normals.as_ref().map(|ns| {
                (ns[i0] + ns[i1] + ns[i2]).normalize_or_zero()
            }).unwrap_or(face_n);
            let ndotl = n.dot(light).abs();
            let shade = 0.42 + 0.58 * ndotl;
            let rim = 0.08 * (1.0 - n.dot(cam.forward).abs());
            let s = (shade + rim).min(1.15);
            let rgb = [
                (base[0] * s).clamp(0.0, 255.0) as u8,
                (base[1] * s).clamp(0.0, 255.0) as u8,
                (base[2] * s).clamp(0.0, 255.0) as u8,
            ];
            fb.triangle(screen[i0], screen[i1], screen[i2], [rgb[0], rgb[1], rgb[2], opts.mesh_alpha], true, true);
            if opts.wireframe {
                wire.push(([screen[i0][0], screen[i0][1]], [screen[i1][0], screen[i1][1]]));
                wire.push(([screen[i1][0], screen[i1][1]], [screen[i2][0], screen[i2][1]]));
                wire.push(([screen[i2][0], screen[i2][1]], [screen[i0][0], screen[i0][1]]));
            }
        }
    }
    if opts.wireframe && !wire.is_empty() {
        use tiny_skia::{Color, Paint, PathBuilder, Stroke, Transform};
        fb.with_pixmap(|mut pm| {
            let mut paint = Paint::default();
            paint.set_color(Color::from_rgba8(35, 50, 70, 120));
            paint.anti_alias = true;
            let stroke = Stroke { width: 0.6, ..Stroke::default() };
            for (a, b) in &wire {
                let mut pb = PathBuilder::new();
                pb.move_to(a[0], a[1]);
                pb.line_to(b[0], b[1]);
                if let Some(path) = pb.finish() {
                    pm.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
                }
            }
        });
    }
}

pub struct RenderedView {
    pub file: String,
    pub camera: CameraMeta,
    pub framing: FramingReport,
}

/// Result of the per-view framing self-check (world -> pixel projection sanity).
#[derive(Debug, Clone, Serialize)]
pub struct FramingReport {
    pub view: String,
    pub width: u32,
    pub height: u32,
    pub points_checked: usize,
    pub px_range: [f32; 2],
    pub py_range: [f32; 2],
    pub fill_x: f32,
    pub fill_y: f32,
    pub min_depth: f32,
    pub max_roundtrip_error_px: f32,
    pub coverage_checked: bool,
    pub ok: bool,
}

const FRAMING_TOL_PX: f32 = 1.5;
const MIN_FILL: f32 = 0.5;
const MAX_ROUNDTRIP_PX: f32 = 0.05;

pub fn aabb_corners(b: &Aabb) -> Vec<Vec3> {
    let mut out = Vec::with_capacity(8);
    for x in [b.min.x, b.max.x] {
        for y in [b.min.y, b.max.y] {
            for z in [b.min.z, b.max.z] {
                out.push(Vec3::new(x, y, z));
            }
        }
    }
    out
}

/// Builds the camera + canvas size for one view. Shared by `render_views` and `rig-character selfcheck`
/// so the check always exercises the exact same framing math as the renderer.
pub fn view_camera(view: &str, rendered_aabb: &Aabb, max_w: u32, max_h: u32, grid_step: f32) -> (Camera, u32, u32) {
    // Choose canvas dimensions matching this view's projected silhouette aspect,
    // keeping uniform world units per pixel so the right-angle triangle grid is undistorted.
    let (right, up, _) = view_basis(view);
    let mut ext_r = 0.0f32;
    let mut ext_u = 0.0f32;
    for c in aabb_corners(rendered_aabb) {
        let d = c - rendered_aabb.center();
        ext_r = ext_r.max(d.dot(right).abs());
        ext_u = ext_u.max(d.dot(up).abs());
    }
    let aspect = ((ext_r + 0.02) / (ext_u + 0.02)).clamp(0.18, 5.5);
    let (w, h) = fit_aspect(aspect, max_w, max_h);
    let cam = make_camera(view, rendered_aabb, w, h, grid_step);
    (cam, w, h)
}

/// Mandatory framing guard: every supplied world-space point must project inside the canvas,
/// in front of the camera, with a consistent pixel<->world round-trip. With `coverage = true`
/// (full-body views) the projected subject must also fill a healthy share of the canvas —
/// this is what catches a camera bbox computed in a different coordinate space than the
/// rendered vertices (the chrono.glb scale-mismatch bug).
pub fn verify_framing(view: &str, cam: &Camera, points: &[Vec3], width: u32, height: u32, coverage: bool) -> Result<FramingReport, String> {
    let ctx = format!("framing check [{view}]");
    if width < 2 || height < 2 {
        return Err(format!("{ctx}: canvas too small ({width}x{height})"));
    }
    if points.is_empty() {
        return Err(format!("{ctx}: no vertices to project"));
    }
    // Camera basis must be orthonormal and right-handed (right x up = -forward).
    for (name, v) in [("right", cam.right), ("up", cam.up), ("forward", cam.forward)] {
        if !v.is_finite() || (v.length() - 1.0).abs() > 1e-3 {
            return Err(format!("{ctx}: camera basis '{name}' is not unit length ({:?})", v.to_array()));
        }
    }
    if cam.right.dot(cam.up).abs() > 1e-3 || cam.right.dot(cam.forward).abs() > 1e-3 || cam.up.dot(cam.forward).abs() > 1e-3 {
        return Err(format!("{ctx}: camera basis is not orthogonal (right={:?} up={:?} forward={:?})", cam.right.to_array(), cam.up.to_array(), cam.forward.to_array()));
    }
    if cam.right.cross(cam.up).dot(-cam.forward) < 0.999 {
        return Err(format!("{ctx}: camera basis is left-handed (right x up must equal -forward)"));
    }
    if !cam.center.is_finite() || !cam.half_w.is_finite() || !cam.half_h.is_finite() || cam.half_w <= 0.0 || cam.half_h <= 0.0 {
        return Err(format!("{ctx}: invalid camera frustum (center={:?} half_w={} half_h={})", cam.center.to_array(), cam.half_w, cam.half_h));
    }

    let nx = (width - 1) as f32;
    let ny = (height - 1) as f32;
    let (mut min_px, mut max_px) = (f32::INFINITY, f32::NEG_INFINITY);
    let (mut min_py, mut max_py) = (f32::INFINITY, f32::NEG_INFINITY);
    let mut min_depth = f32::INFINITY;
    let mut max_rt = 0.0f32;
    let mut outside = 0usize;
    let mut behind = 0usize;
    let mut non_finite = 0usize;
    let plane_tol = 1e-3 * (1.0 + cam.half_w.max(cam.half_h));

    for p in points {
        let [px, py, depth] = cam.project(*p, width, height);
        if !px.is_finite() || !py.is_finite() || !depth.is_finite() {
            non_finite += 1;
            continue;
        }
        if depth <= 0.0 {
            behind += 1;
        }
        min_depth = min_depth.min(depth);
        min_px = min_px.min(px);
        max_px = max_px.max(px);
        min_py = min_py.min(py);
        max_py = max_py.max(py);
        if px < -FRAMING_TOL_PX || px > nx + FRAMING_TOL_PX || py < -FRAMING_TOL_PX || py > ny + FRAMING_TOL_PX {
            outside += 1;
            continue;
        }
        // pixel -> world -> pixel round-trip; also check the unprojected point shares the
        // in-plane position of the original point (difference only along the view axis).
        let q = cam.pixel_to_world(px, py, width, height);
        let [rpx, rpy, _] = cam.project(q, width, height);
        max_rt = max_rt.max((rpx - px).abs()).max((rpy - py).abs());
        let off_r = (q - *p).dot(cam.right).abs();
        let off_u = (q - *p).dot(cam.up).abs();
        if !rpx.is_finite() || !rpy.is_finite() || off_r > plane_tol || off_u > plane_tol {
            return Err(format!("{ctx}: pixel_to_world/project disagree by ({off_r:.6}, {off_u:.6}) m for point {:?}; camera metadata is inconsistent", p.to_array()));
        }
    }

    if non_finite > 0 {
        return Err(format!("{ctx}: {non_finite}/{} points produced non-finite projections (NaN/Inf geometry or camera)", points.len()));
    }
    if behind > 0 {
        return Err(format!("{ctx}: {behind}/{} points have non-positive depth (behind the camera eye); eye/forward are inconsistent with the framed bbox", points.len()));
    }
    if outside > 0 {
        return Err(format!(
            "{ctx}: {outside}/{} points project outside the {width}x{height} canvas (px [{min_px:.1}, {max_px:.1}], py [{min_py:.1}, {max_py:.1}]). \
             The framing bbox and the rendered vertices are probably in different coordinate spaces \
             (apply the same normalization matrix to the camera bbox that is applied to the vertices), or the mesh has outlier geometry beyond the framed AABB",
            points.len()
        ));
    }
    if max_rt > MAX_ROUNDTRIP_PX {
        return Err(format!("{ctx}: pixel->world->pixel round-trip error is {max_rt:.4} px (limit {MAX_ROUNDTRIP_PX}); pixel_to_world does not invert project()"));
    }
    let fill_x = (max_px - min_px) / nx;
    let fill_y = (max_py - min_py) / ny;
    if coverage && fill_x.max(fill_y) < MIN_FILL {
        return Err(format!(
            "{ctx}: subject fills only {:.0}% x {:.0}% of the {width}x{height} canvas (px [{min_px:.1}, {max_px:.1}], py [{min_py:.1}, {max_py:.1}], need >= {:.0}% on one axis). \
             Framing is collapsed — the camera bbox is almost certainly in a different coordinate space than the rendered vertices",
            fill_x * 100.0, fill_y * 100.0, MIN_FILL * 100.0
        ));
    }
    Ok(FramingReport {
        view: view.to_string(),
        width,
        height,
        points_checked: points.len(),
        px_range: [min_px, max_px],
        py_range: [min_py, max_py],
        fill_x,
        fill_y,
        min_depth,
        max_roundtrip_error_px: max_rt,
        coverage_checked: coverage,
        ok: true,
    })
}

pub fn render_views(geoms: &[PrimitiveGeometry], norm: Mat4, views: &[String], opts: &RenderOptions, out_dir: &Path) -> Result<Vec<RenderedView>, String> {
    fs::create_dir_all(out_dir).map_err(|e| format!("cannot create {}: {e}", out_dir.display()))?;
    // Camera framing must be in the same coordinate space as the rendered vertices.
    let norm_verts: Vec<Vec3> = geoms.iter().flat_map(|g| g.positions.iter().copied())
        .map(|p| norm.transform_point3(p)).collect();
    let full_aabb = Aabb::from_points(norm_verts.iter().copied())
        .unwrap_or(Aabb { min: Vec3::ZERO, max: Vec3::ONE });
    let rendered_aabb = opts.bbox.unwrap_or(full_aabb);
    let corners = aabb_corners(&rendered_aabb);
    let mut results = Vec::new();
    for view in views {
        let (cam, w, h) = view_camera(view, &rendered_aabb, opts.width, opts.height, opts.grid_step);
        // Full-body views must fit AND fill the canvas; ROI views only need their framing box in frame.
        let check_points: &[Vec3] = if opts.bbox.is_some() { &corners } else { &norm_verts };
        let framing = verify_framing(view, &cam, check_points, w, h, opts.bbox.is_none())?;
        let mut fb = Framebuffer::new(w, h, opts.bg);
        render_mesh(&mut fb, geoms, norm, &cam, opts);
        if opts.grid {
            draw_grid(&mut fb, &cam, opts.grid_step);
        }
        if let Some((rig, tpl)) = &opts.skeleton {
            draw_skeleton(&mut fb, &cam, rig, tpl, opts.joint_radius);
        }
        let filename = if opts.label_prefix.is_empty() { format!("{view}.png") } else { format!("{}_{view}.png", opts.label_prefix) };
        let path = out_dir.join(&filename);
        let img = image::RgbaImage::from_raw(w, h, fb.color)
            .ok_or("framebuffer size mismatch")?;
        img.save(&path).map_err(|e| format!("cannot save {}: {e}", path.display()))?;
        results.push(RenderedView { file: filename, camera: cam.meta(w, h), framing });
    }
    Ok(results)
}

fn view_basis(view: &str) -> (Vec3, Vec3, Vec3) {
    match view {
        "front" => (Vec3::X, Vec3::Y, -Vec3::Z),
        "back" => (-Vec3::X, Vec3::Y, Vec3::Z),
        "side" => (Vec3::Z, Vec3::Y, Vec3::X),
        "side_left" => (-Vec3::Z, Vec3::Y, -Vec3::X),
        "top" => (Vec3::X, -Vec3::Z, -Vec3::Y),
        "bottom" => (Vec3::X, Vec3::Z, Vec3::Y),
        // Three-quarter front view (camera 35 deg around +Y from the front), used for animation stills.
        "q34" => {
            let (s, c) = 35f32.to_radians().sin_cos();
            (Vec3::new(c, 0.0, -s), Vec3::Y, Vec3::new(-s, 0.0, -c))
        }
        _ => (Vec3::X, Vec3::Y, -Vec3::Z),
    }
}

fn fit_aspect(aspect: f32, max_w: u32, max_h: u32) -> (u32, u32) {
    if aspect >= 1.0 {
        let w = max_w;
        let h = (max_w as f32 / aspect).round().clamp(128.0, max_h as f32) as u32;
        (w, h)
    } else {
        let h = max_h;
        let w = (max_h as f32 * aspect).round().clamp(128.0, max_w as f32) as u32;
        (w, h)
    }
}

pub fn meta_json(source: &str, norm: Mat4, inv: Mat4, aabb: &Aabb, views: &[RenderedView], extra: Value) -> Value {
    let norm_height = aabb.size().y * norm.x_axis.length();
    json!({
        "source": source,
        "coordinate_system": {
            "up": "+Y", "forward": "+Z", "left": "+X", "units": "meters",
            "target_height": 2.0, "normalized_height": norm_height
        },
        "original_aabb": { "min": aabb.min.to_array(), "max": aabb.max.to_array(), "size": aabb.size().to_array() },
        "normalization_matrix": norm.to_cols_array(),
        "inverse_normalization_matrix": inv.to_cols_array(),
        "views": views.iter().map(|v| json!({ "file": v.file, "camera": v.camera, "framing": v.framing })).collect::<Vec<_>>(),
        "extra": extra,
    })
}

pub fn write_meta(out_dir: &Path, meta: &Value) -> Result<(), String> {
    let path = out_dir.join("meta.json");
    fs::write(&path, serde_json::to_vec_pretty(meta).map_err(|e| e.to_string())?)
        .map_err(|e| format!("cannot write {}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit_bbox() -> Aabb {
        Aabb { min: Vec3::new(-0.5, 0.0, -0.3), max: Vec3::new(0.5, 2.0, 0.3) }
    }

    #[test]
    fn framing_accepts_matching_space() {
        let b = unit_bbox();
        let verts = aabb_corners(&b);
        let (cam, w, h) = view_camera("front", &b, 1024, 1024, 0.1);
        let r = verify_framing("front", &cam, &verts, w, h, true).expect("valid framing must pass");
        assert!(r.ok && r.fill_y > 0.8);
    }

    #[test]
    fn framing_rejects_bbox_in_original_space() {
        // Regression for the chrono.glb bug: camera bbox in original scale (height 0.966 m)
        // while vertices are normalized to 2.0 m. This must fail loudly.
        let norm_bbox = unit_bbox();
        let s = 0.483;
        let orig_bbox = Aabb { min: norm_bbox.min * s, max: norm_bbox.max * s };
        let verts = aabb_corners(&norm_bbox);
        let (cam, w, h) = view_camera("front", &orig_bbox, 1024, 1024, 0.1);
        let err = verify_framing("front", &cam, &verts, w, h, true).unwrap_err();
        assert!(err.contains("framing check [front]"), "unexpected error: {err}");
    }

    #[test]
    fn framing_rejects_collapsed_subject() {
        // Vertices clustered in the middle of a huge framing box => coverage check must fail.
        let big = Aabb { min: Vec3::new(-10.0, 0.0, -10.0), max: Vec3::new(10.0, 20.0, 10.0) };
        let tiny = Aabb { min: Vec3::new(-0.05, 0.0, -0.05), max: Vec3::new(0.05, 0.1, 0.05) };
        let verts = aabb_corners(&tiny);
        let (cam, w, h) = view_camera("front", &big, 1024, 1024, 0.1);
        let err = verify_framing("front", &cam, &verts, w, h, true).unwrap_err();
        assert!(err.contains("Framing is collapsed"), "unexpected error: {err}");
    }

    #[test]
    fn framing_roi_mode_only_bounds_checks_box() {
        let big = Aabb { min: Vec3::new(-10.0, 0.0, -10.0), max: Vec3::new(10.0, 20.0, 10.0) };
        let roi = Aabb { min: Vec3::new(-0.2, 1.0, -0.2), max: Vec3::new(0.2, 1.4, 0.2) };
        let corners = aabb_corners(&roi);
        let (cam, w, h) = view_camera("front", &roi, 1024, 1024, 0.01);
        // coverage=false is the ROI path: tiny subject relative to `big` is fine because we only frame `roi`.
        let r = verify_framing("front", &cam, &corners, w, h, false).expect("ROI framing must pass");
        assert!(r.ok && !r.coverage_checked && r.fill_y > 0.8);
        let _ = big;
    }
}
