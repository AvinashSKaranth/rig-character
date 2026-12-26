//! Self-contained orchestration harness (prepare / verify / finish) built into rig-character,
//! removing the need for any Python or Node.js runtime in the Agent Skill.

use glam::{Mat3, Mat4, Vec3};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::bench;
use crate::glb::{extract_geometry, load_glb, node_world_matrices, normalization, read_accessor, write_glb, Aabb};
use crate::render::{meta_json, render_views, verify_framing, view_camera, write_meta, RenderOptions};
use crate::skeleton::{check_rig, length_outlier, load_rig, load_template, primary_child, rig_from_template_prior, roi_bbox, template_problems, Rig, Template};
use crate::validate;

fn parse_list(s: &str) -> Vec<String> {
    s.split(',').map(|x| x.trim().to_lowercase()).filter(|x| !x.is_empty()).collect()
}

/// Rotates extracted geometry about +Y (degrees) so an asset whose facing axis is not +Z can
/// be brought into canonical space (e.g. a model facing +X needs `yaw = -90`).
pub fn apply_yaw(geoms: &mut [crate::glb::PrimitiveGeometry], yaw_deg: f32) {
    if yaw_deg == 0.0 { return; }
    let r = Mat4::from_rotation_y(yaw_deg.to_radians());
    let rv = glam::Mat3::from_mat4(r);
    for g in geoms {
        for p in &mut g.positions { *p = r.transform_point3(*p); }
        if let Some(ns) = &mut g.normals {
            for n in ns { *n = (rv * *n).normalize_or_zero(); }
        }
    }
}

pub fn load_active(input: &Path, no_normalize: bool, yaw: f32) -> Result<(crate::glb::Glb, Vec<crate::glb::PrimitiveGeometry>, Mat4, Mat4, Aabb), String> {
    let g = load_glb(input)?;
    let mut geoms = extract_geometry(&g)?;
    if geoms.is_empty() { return Err("no triangle primitives found in GLB".into()); }
    // Rotate BEFORE normalizing so off-origin assets facing ±X / -Z are centered in the
    // canonical (yawed) frame rather than around their pre-yaw center.
    apply_yaw(&mut geoms, yaw);
    let (n, inv, aabb) = normalization(&geoms);
    let (base_norm, base_inv) = if no_normalize { (Mat4::IDENTITY, Mat4::IDENTITY) } else { (n, inv) };
    // `geoms` are already rotated by apply_yaw, so forward stays base_norm while inverse
    // undoes base_norm and then un-rotates back to the original un-yawed GLB space.
    let inv = Mat4::from_rotation_y(-yaw.to_radians()) * base_inv;
    Ok((g, geoms, base_norm, inv, aabb))
}

fn default_step(extent: f32) -> f32 {
    let raw = (extent / 20.0).max(0.001);
    let base = 10f32.powf(raw.log10().floor());
    for m in [1.0, 2.0, 5.0, 10.0] {
        if m * base >= raw { return m * base; }
    }
    10.0 * base
}

pub fn prepare(
    input: &Path, work: &Path, template: &str, views: &str,
    grid_step: Option<f32>, no_normalize: bool, yaw: f32,
) -> Result<Value, String> {
    let t0 = Instant::now();
    fs::create_dir_all(work).map_err(|e| format!("cannot create {}: {e}", work.display()))?;
    let (glb, geoms, norm, inv, aabb) = load_active(input, no_normalize, yaw)?;
    let mut verts = 0usize;
    let mut tris = 0usize;
    for g in &geoms { verts += g.positions.len(); tris += g.indices.len() / 3; }
    let tpl = load_template(template)?;
    let mut rig = rig_from_template_prior(&tpl);
    if no_normalize {
        for j in &mut rig.joints {
            let p = inv.transform_point3(Vec3::from_array(j.position));
            j.position = p.to_array();
        }
    }
    let prior_path = work.join("prior_rig.json");
    fs::write(&prior_path, serde_json::to_vec_pretty(&serde_json::to_value(&rig).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?)
        .map_err(|e| format!("cannot write {}: {e}", prior_path.display()))?;

    let grid_dir = work.join("grid");
    let step = grid_step.unwrap_or_else(|| default_step(aabb.size().y * norm.x_axis.length()));
    let opts = RenderOptions {
        grid_step: step,
        ..RenderOptions::default()
    };
    let rendered = render_views(&geoms, norm, &parse_list(views), &opts, &grid_dir)?;
    let meta = meta_json(&input.to_string_lossy(), norm, inv, &aabb, &rendered, json!({
        "mode": "prepare", "template": tpl.name, "grid_type": "tri-right"
    }));
    write_meta(&grid_dir, &meta)?;
    let _ = glb;
    Ok(json!({
        "ok": true,
        "rig_character": std::env::current_exe().map(|p| p.to_string_lossy().to_string()).unwrap_or_default(),
        "inspect": {
            "input": input.to_string_lossy(),
            "vertices": verts, "triangles": tris, "primitives": geoms.len(),
            "aabb": { "min": aabb.min.to_array(), "max": aabb.max.to_array(), "size": aabb.size().to_array() },
            "normalization_matrix": norm.to_cols_array(),
            "inverse_normalization_matrix": inv.to_cols_array(),
        },
        "prior_rig": prior_path,
        "grid_dir": grid_dir,
        "grid_views": rendered.iter().map(|v| &v.file).collect::<Vec<_>>(),
        "grid_step": step,
        "timings_s": { "prepare": (Instant::now() - t0).as_secs_f64().round_millis() },
        "next": "Read the grid views, infer joint positions in world space, and write <work>/rig.json. Then run: rig-character verify <input.glb> --rig <work>/rig.json --work <work>"
    }))
}

pub fn verify(
    input: &Path, skeleton: &Path, work: &Path, template: &str, alpha: f32,
    views: &str, roi: Option<&str>, roi_step: Option<f32>, truth: Option<&Path>,
    contact_sheet: bool, asymmetric: bool, no_normalize: bool, yaw: f32,
) -> Result<Value, String> {
    let t0 = Instant::now();
    fs::create_dir_all(work).map_err(|e| format!("cannot create {}: {e}", work.display()))?;
    let (_, geoms, norm, inv, aabb) = load_active(input, no_normalize, yaw)?;
    let tpl = load_template(template)?;
    // ROI clusters: explicit --roi > template.default_rois > humanoid default (left/right hand).
    let roi_spec = match roi {
        Some(r) => r.to_string(),
        None => if tpl.default_rois.is_empty() { "left_hand,right_hand".to_string() } else { tpl.default_rois.join(",") },
    };
    let rig = load_rig(skeleton)?;
    let active_height = aabb.size().y * norm.x_axis.length();
    let report = check_rig(&rig, &tpl, active_height, asymmetric);
    let verify_dir = work.join("verify");
    let mesh_alpha = (alpha.clamp(0.0, 1.0) * 255.0).round() as u8;
    let step = default_step(aabb.size().y * norm.x_axis.length());
    let opts = RenderOptions {
        mesh_alpha, grid_step: step, skeleton: Some((rig.clone(), tpl.clone())),
        label_prefix: "overlay".into(), ..RenderOptions::default()
    };
    let rendered = render_views(&geoms, norm, &parse_list(views), &opts, &verify_dir)?;
    let mut extras = json!({ "mode": "verify", "alpha": alpha, "checks": report });
    if contact_sheet {
        let paths: Vec<PathBuf> = rendered.iter().map(|r| verify_dir.join(&r.file)).collect();
        extras["contact_sheet"] = json!(compose_contact_sheet(&paths, &verify_dir)?);
    }
    let meta = meta_json(&input.to_string_lossy(), norm, inv, &aabb, &rendered, extras);
    write_meta(&verify_dir, &meta)?;

    let mut roi_results = Vec::new();
    for roi_name in parse_list(&roi_spec) {
        let (mn, mx) = roi_bbox(&rig, &roi_name)?;
        let roi_aabb = Aabb { min: mn.min(mx), max: mn.max(mx) };
        let rstep = roi_step.unwrap_or_else(|| {
            let s = roi_name.to_lowercase();
            if s.contains("hand") || s.contains("palm") || s.contains("finger") || s.contains("paw") || s.contains("hoof") { 0.01 } else { 0.02 }
        });
        let roi_dir = work.join(format!("roi_{}", sanitize(&roi_name)));
        let roi_opts = RenderOptions {
            mesh_alpha, grid_step: rstep, bbox: Some(roi_aabb),
            skeleton: Some((rig.clone(), tpl.clone())), label_prefix: "overlay".into(),
            ..RenderOptions::default()
        };
        let r = render_views(&geoms, norm, &parse_list("front,top,side"), &roi_opts, &roi_dir)?;
        let rmeta = meta_json(&input.to_string_lossy(), norm, inv, &aabb, &r, json!({
            "mode": "verify_roi", "roi": roi_name, "alpha": alpha, "grid_step": rstep
        }));
        write_meta(&roi_dir, &rmeta)?;
        roi_results.push(json!({
            "roi": roi_name, "grid_step": rstep, "views": r.iter().map(|v| &v.file).collect::<Vec<_>>(),
            "dir": roi_dir
        }));
    }

    let mut result = json!({
        "ok": true,
        "overlay": {
            "out": verify_dir,
            "views": rendered.iter().map(|v| &v.file).collect::<Vec<_>>(),
            "grid_step": step,
            "rig_check_passed": report.passed,
            "contact_sheet": if contact_sheet { "contact_sheet.png" } else { "" },
            "meta": verify_dir.join("meta.json")
        },
        "roi": roi_results,
        "roi_used": roi_spec,
        "timings_s": { "verify": (Instant::now() - t0).as_secs_f64().round_millis() }
    });
    let truth_path = truth.map(Path::to_path_buf).or_else(|| {
        let stem = input.file_stem()?.to_str()?;
        let p = Path::new("tools").join(format!("{stem}_truth.json"));
        p.is_file().then_some(p)
    });
    if let Some(tp) = truth_path {
        if let Ok(t) = fs::read_to_string(&tp) {
            if let Ok(tv) = serde_json::from_str::<Value>(&t) {
                let prior_path = work.join("prior_rig.json");
                let prior = fs::read_to_string(&prior_path).ok().and_then(|s| serde_json::from_str::<Value>(&s).ok());
                result["benchmark"] = bench::score_rig(&serde_json::to_value(&rig).unwrap_or(json!({})), &tv, Some(&meta), prior.as_ref());
            }
        }
    }
    Ok(result)
}

pub fn finish(
    input: &Path, skeleton: &Path, out: &Path, template: &str, method: &str,
    asymmetric: bool, no_normalize: bool, yaw: f32,
) -> Result<Value, String> {
    let t0 = Instant::now();
    let (mut glb, geoms, norm, inv, aabb) = load_active(input, no_normalize, yaw)?;
    let tpl = load_template(template)?;
    let rig = load_rig(skeleton)?;
    let active_height = aabb.size().y * norm.x_axis.length();
    let report = check_rig(&rig, &tpl, active_height, asymmetric);
    let binding = crate::skin::attach_skin(&mut glb.doc, &mut glb.bin, &geoms, norm, inv, &rig, &tpl, method, yaw)?;
    write_glb(out, &glb.doc, &glb.bin)?;
    let v = validate::validate_glb(out)?;
    let valid = json!({ "ok": v.valid, "valid": v.valid, "errors": v.errors, "warnings": v.warnings, "stats": v.stats });
    Ok(json!({
        "ok": v.valid,
        "bind": { "ok": true, "out": out, "binding": binding, "rig_check": report },
        "validation": valid,
        "timings_s": { "finish": (Instant::now() - t0).as_secs_f64().round_millis() }
    }))
}

struct CheckLog {
    items: Vec<Value>,
    failed: usize,
}

impl CheckLog {
    fn new() -> Self {
        Self { items: Vec::new(), failed: 0 }
    }
    fn push(&mut self, name: &str, ok: bool, detail: Value) {
        if !ok {
            self.failed += 1;
        }
        self.items.push(json!({ "name": name, "ok": ok, "detail": detail }));
    }
}

/// Built-in pre-flight validation: normalization, coordinate-space/vertex framing for every
/// rendered view, end-to-end pixel occupancy, and (for already-rigged inputs) skin sanity.
/// Any failure flips `ok` to false, which makes the CLI exit non-zero.
pub fn selfcheck(input: &Path, width: u32, height: u32, yaw: f32) -> Result<Value, String> {
    let t0 = Instant::now();
    let (glb, geoms, norm, inv, _) = load_active(input, false, yaw)?;
    let mut log = CheckLog::new();

    // 1. Normalization matrix and its analytic inverse must undo each other.
    let prod = Mat4::from_rotation_y(yaw.to_radians()) * inv * norm;
    let mut max_roundtrip = 0.0f32;
    for (i, e) in prod.to_cols_array().iter().enumerate() {
        let expect = if i % 5 == 0 { 1.0 } else { 0.0 };
        max_roundtrip = max_roundtrip.max((e - expect).abs());
    }
    log.push("normalization_inverse", max_roundtrip < 1e-4, json!({
        "max_abs_error_inv_times_norm_minus_I": max_roundtrip, "tolerance": 1e-4
    }));

    // 2. Normalization scale must be finite and positive (no mirroring / zero scale).
    let scale = norm.x_axis.length();
    let det = Mat3::from_mat4(norm).determinant();
    let finite = norm.to_cols_array().iter().all(|v| v.is_finite());
    log.push("normalization_transform", finite && scale > 0.0 && det > 0.0, json!({
        "scale": scale, "det": det, "finite": finite
    }));

    // 3. Normalized vertices: height = 2.0 m, feet on Y = 0, centered in X/Z.
    let norm_verts: Vec<Vec3> = geoms.iter().flat_map(|g| g.positions.iter().copied())
        .map(|p| norm.transform_point3(p)).collect();
    let nb = Aabb::from_points(norm_verts.iter().copied()).ok_or("no triangle primitives found in GLB")?;
    let nsize = nb.size();
    let ncenter = nb.center();
    let tol = 1e-3;
    let height_ok = (nsize.y - 2.0).abs() < tol;
    let feet_ok = nb.min.y.abs() < tol;
    let center_ok = ncenter.x.abs() < tol && ncenter.z.abs() < tol;
    log.push("normalized_aabb", height_ok && feet_ok && center_ok, json!({
        "min": nb.min.to_array(), "max": nb.max.to_array(), "size": nsize.to_array(),
        "height_ok": height_ok, "feet_on_ground_ok": feet_ok, "centered_xz_ok": center_ok,
        "tolerance": tol
    }));

    // 4. Per-view framing, using the exact camera builder that render_views uses.
    let views: Vec<String> = ["front", "top", "side"].iter().map(|s| s.to_string()).collect();
    let mut framing_reports = Vec::new();
    let mut framing_all_ok = true;
    for view in &views {
        let (cam, w, h) = view_camera(view, &nb, width, height, 0.1);
        match verify_framing(view, &cam, &norm_verts, w, h, true) {
            Ok(r) => {
                framing_reports.push(serde_json::to_value(&r).unwrap_or_else(|_| json!({})));
                log.push(&format!("framing_{view}"), true, json!({
                    "width": r.width, "height": r.height, "points_checked": r.points_checked,
                    "fill_x": r.fill_x, "fill_y": r.fill_y, "min_depth": r.min_depth,
                    "max_roundtrip_error_px": r.max_roundtrip_error_px
                }));
            }
            Err(e) => {
                framing_all_ok = false;
                framing_reports.push(json!({ "view": view, "ok": false, "error": e }));
                log.push(&format!("framing_{view}"), false, json!({ "error": e }));
            }
        }
    }

    // 5. End-to-end pixel occupancy: actually render grid-less views and measure the
    // foreground bounding box, so a collapsed/blank render can never reach the agent.
    if framing_all_ok {
        let tmp = std::env::temp_dir().join(format!("rig_character_selfcheck_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let opts = RenderOptions { width, height, grid: false, ..RenderOptions::default() };
        match render_views(&geoms, norm, &views, &opts, &tmp) {
            Ok(rendered) => {
                for r in &rendered {
                    let view_name = r.camera.view.clone();
                    match image::open(tmp.join(&r.file)).map(|i| i.to_rgba8()) {
                        Ok(img) => {
                            let bg = opts.bg;
                            let (mut minx, mut maxx, mut miny, mut maxy) = (u32::MAX, 0u32, u32::MAX, 0u32);
                            let mut fg = 0usize;
                            for (x, y, px) in img.enumerate_pixels() {
                                if [px[0], px[1], px[2], px[3]] != bg {
                                    fg += 1;
                                    minx = minx.min(x);
                                    maxx = maxx.max(x);
                                    miny = miny.min(y);
                                    maxy = maxy.max(y);
                                }
                            }
                            let total = (img.width() * img.height()) as f32;
                            let fx = if fg > 0 { (maxx - minx) as f32 / (img.width() - 1) as f32 } else { 0.0 };
                            let fy = if fg > 0 { (maxy - miny) as f32 / (img.height() - 1) as f32 } else { 0.0 };
                            let frac = fg as f32 / total;
                            let ok = fg > 0 && fx.max(fy) >= 0.5 && frac >= 0.02;
                            log.push(&format!("occupancy_{view_name}"), ok, json!({
                                "canvas": [img.width(), img.height()], "foreground_pixels": fg,
                                "foreground_fraction": frac, "bbox_fill_x": fx, "bbox_fill_y": fy,
                                "min_fill": 0.5, "min_foreground_fraction": 0.02
                            }));
                        }
                        Err(e) => log.push(&format!("occupancy_{view_name}"), false, json!({ "error": e.to_string() })),
                    }
                }
            }
            Err(e) => log.push("render_occupancy", false, json!({ "error": e })),
        }
        let _ = fs::remove_dir_all(&tmp);
    } else {
        log.push("render_occupancy", true, json!({ "skipped": true, "reason": "framing check already failed" }));
    }

    // 6. Existing skin sanity (skipped for unrigged inputs).
    let skins = glb.doc.get("skins").and_then(Value::as_array).cloned().unwrap_or_default();
    let max_joints = skins.iter()
        .map(|s| s.get("joints").and_then(Value::as_array).map(|a| a.len()).unwrap_or(0))
        .max().unwrap_or(0);
    let weights = scan_weights(&glb.doc, &glb.bin, max_joints);
    if skins.is_empty() {
        log.push("skin_inverse_bind", true, json!({ "skipped": true, "reason": "input has no skin (unrigged mesh)" }));
    } else {
        let world = node_world_matrices(&glb.doc);
        let mut min_abs_det = f32::INFINITY;
        let mut max_rest_err = 0.0f32;
        let mut bad = 0usize;
        let mut joint_total = 0usize;
        let mut skinned_checked = 0usize;
        let mut unskinned = 0usize;
        for s in &skins {
            let joints: Vec<usize> = s.get("joints").and_then(Value::as_array)
                .map(|a| a.iter().filter_map(Value::as_u64).map(|x| x as usize).collect()).unwrap_or_default();
            let Some(ibm_idx) = s.get("inverseBindMatrices").and_then(Value::as_u64) else { bad += 1; continue; };
            let Ok(data) = read_accessor(&glb.doc, &glb.bin, ibm_idx as usize) else { bad += 1; continue; };
            if data.components != 16 || data.count != joints.len() { bad += 1; continue; }
            for (k, ji) in joints.iter().enumerate() {
                joint_total += 1;
                let mut arr = [0.0f32; 16];
                arr.copy_from_slice(&data.values[k * 16..k * 16 + 16]);
                let ibm = Mat4::from_cols_array(&arr);
                let d = Mat3::from_mat4(ibm).determinant().abs();
                if !d.is_finite() || d < 1e-12 { bad += 1; }
                min_abs_det = min_abs_det.min(d);
                // Tip/helper bones frequently ship an identity IBM and carry no vertices
                // (Toe_End, HeadTop_End, finger *4). Their rest pose is irrelevant, so only
                // joints with actual weight influence are checked for rest-pose consistency.
                if !weights.influenced.get(k).copied().unwrap_or(false) {
                    unskinned += 1;
                    continue;
                }
                skinned_checked += 1;
                let prod = world.get(*ji).copied().unwrap_or(Mat4::IDENTITY) * ibm;
                for (i, e) in prod.to_cols_array().iter().enumerate() {
                    let expect = if i % 5 == 0 { 1.0 } else { 0.0 };
                    max_rest_err = max_rest_err.max((e - expect).abs());
                }
            }
        }
        log.push("skin_inverse_bind", bad == 0 && joint_total > 0, json!({
            "skins": skins.len(), "joints": joint_total, "bad": bad, "min_abs_det": min_abs_det
        }));
        if skinned_checked == 0 {
            log.push("skin_rest_pose", true, json!({ "skipped": true, "reason": "no skinned joints (all joints unweighted)" }));
        } else {
            // Informational only: glTF does not require node rest transforms to equal the bind
            // pose (posed exports, animation-ready rigs, Daz/AdvancedSkeleton root-space splits).
            // M*IBM != I simply means the mesh rests in a pose different from its bind pose.
            log.push("skin_rest_pose", true, json!({
                "matches_node_rest_pose": max_rest_err < 1e-2,
                "max_abs_error_Mjoint_times_IBM_minus_I": max_rest_err,
                "skinned_joints_checked": skinned_checked, "unskinned_joints_skipped": unskinned,
                "informational": true,
                "note": "informational only; a mismatch means the node pose differs from the bind pose"
            }));
        }
    }

    // 7. Skin weight rows: stable joint indices, non-negative weights, sums to 1.
    if weights.prims == 0 {
        log.push("skin_weights", true, json!({ "skipped": true, "reason": "input has no JOINTS_0/WEIGHTS_0 attributes" }));
    } else {
        log.push("skin_weights", weights.bad_entries == 0 && weights.max_sum_err < 1e-2, json!({
            "primitives": weights.prims, "vertices": weights.verts,
            "max_weight_sum_error": weights.max_sum_err, "bad_entries": weights.bad_entries, "tolerance": 1e-2
        }));
    }

    let ok = log.failed == 0;
    Ok(json!({
        "ok": ok,
        "input": input.to_string_lossy(),
        "failed": log.failed,
        "checks": log.items,
        "framing": framing_reports,
        "timings_s": { "selfcheck": (Instant::now() - t0).as_secs_f64().round_millis() },
        "next": if ok { "selfcheck passed: normalization, framing, and skin checks are healthy; safe to run prepare/verify/finish" } else { "selfcheck FAILED: fix the failed checks before rendering or trusting any overlay" }
    }))
}

/// Full structural verifier for a rigged GLB ("is this skeleton/rig actually correct?").
/// Flags the failure classes discovered during development:
///   skin_definition   - skin present, inverse bind matrices countable & invertible
///   template_hierarchy- template is one tree, backlinks consistent, Neck->...->Head linked
///   joint_hierarchy   - exported joint nodes form one hierarchy (single root, all reachable)
///                       and match the template's parent/child structure
///   bone_layout       - joints inside the mesh bounds, bone lengths within template ratios
///   mesh_joint_space  - skinned vertices live in the same space as the joints (accessors were
///                       baked in world-rest space); dominant vertices cluster around their bone
///   weights           - weight rows valid, normalised, no unweighted vertices
///   rest_pose         - informational M_joint * IBM at rest
pub fn verify_rig(input: &Path, rig_path: Option<&Path>, template_arg: Option<&str>) -> Result<Value, String> {
    let glb = load_glb(input)?;
    let doc = glb.doc.clone();
    let geoms = extract_geometry(&glb)?;
    if geoms.is_empty() {
        return Err("no triangle primitives found in GLB".into());
    }
    let mut log = CheckLog::new();

    // Mesh world-rest bounds (extract_geometry returns skinned vertices in world space).
    let mesh_aabb = Aabb::from_points(geoms.iter().flat_map(|g| g.positions.iter().copied())).ok_or("empty mesh")?;
    let h = mesh_aabb.size().y.max(1e-6);

    // Template resolution: --template, else the template recorded in --rig.
    let rig: Option<Rig> = match rig_path {
        Some(p) => Some(load_rig(p)?),
        None => None,
    };
    let tpl_name: Option<String> = template_arg.map(|s| s.to_string()).or_else(|| rig.as_ref().map(|r| r.template.clone()));
    let mut tpl: Option<Template> = None;
    let mut tpl_errors: Vec<String> = Vec::new();
    if let Some(name) = &tpl_name {
        match load_template(name) {
            Ok(t) => {
                let probs = template_problems(&t);
                if probs.is_empty() { tpl = Some(t); } else { tpl_errors = probs; }
            }
            Err(e) => tpl_errors.push(e),
        }
    }
    if template_arg.is_none() && !tpl_errors.is_empty() {
        // template named by the rig may simply be unavailable outside its project; that is not a rig fault
        tpl_errors.clear();
    }
    if template_arg.is_some() {
        log.push("template_hierarchy", tpl_errors.is_empty(), if tpl_errors.is_empty() {
            json!({ "template": tpl_name, "problems": [] })
        } else {
            json!({ "template": tpl_name, "problems": tpl_errors })
        });
    } else {
        log.push("template_hierarchy", true, json!({ "skipped": true, "reason": "no --template given (template checks ran at template load time)" }));
    }

    let skins = doc.get("skins").and_then(Value::as_array).cloned().unwrap_or_default();
    if skins.is_empty() {
        log.push("skin_definition", false, json!({ "error": "input has no skin: not a rigged GLB (run `rig-character finish` first)" }));
        let ok = false;
        return Ok(json!({ "ok": ok, "input": input.to_string_lossy(), "failed": log.failed, "checks": log.items, "issues": collect_issues(&log.items) }));
    }
    let nodes = doc.get("nodes").and_then(Value::as_array).cloned().unwrap_or_default();
    let skin = &skins[0];
    let joints: Vec<usize> = skin.get("joints").and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_u64).map(|x| x as usize).collect()).unwrap_or_default();
    let joint_names: Vec<String> = joints.iter().map(|ji| nodes.get(*ji).and_then(|n| n.get("name")).and_then(Value::as_str).unwrap_or("").to_string()).collect();

    // 1. Skin definition / inverse bind matrices.
    let ibm_data = skin.get("inverseBindMatrices").and_then(Value::as_u64).and_then(|idx| read_accessor(&doc, &glb.bin, idx as usize).ok());
    let ibm: Vec<Mat4> = match &ibm_data {
        Some(d) if d.components == 16 && d.count == joints.len() && !joints.is_empty() => (0..joints.len()).map(|k| {
            let mut arr = [0.0f32; 16];
            arr.copy_from_slice(&d.values[k * 16..k * 16 + 16]);
            Mat4::from_cols_array(&arr)
        }).collect(),
        _ => Vec::new(),
    };
    if ibm.is_empty() {
        log.push("skin_definition", false, json!({ "error": "skin has no valid inverseBindMatrices matching its joint list", "skins": skins.len(), "joints": joints.len() }));
        return Ok(json!({ "ok": false, "input": input.to_string_lossy(), "failed": log.failed, "checks": log.items, "issues": collect_issues(&log.items) }));
    }
    let mut bad_ibm = 0usize;
    let mut min_det = f32::INFINITY;
    for m in &ibm {
        let det = Mat3::from_mat4(*m).determinant().abs();
        min_det = min_det.min(det);
        if !det.is_finite() || det < 1e-12 { bad_ibm += 1; }
    }
    log.push("skin_definition", bad_ibm == 0, json!({ "skins": skins.len(), "joints": joints.len(), "bad_inverse_bind_matrices": bad_ibm, "min_abs_det": min_det }));

    // Rest world matrices of the joint nodes (per the exported node hierarchy).
    let world = node_world_matrices(&doc);
    let jp: Vec<Vec3> = joints.iter().map(|ji| world.get(*ji).map(|m| m.w_axis.truncate()).unwrap_or(Vec3::ZERO)).collect();

    // 2. Rest-pose consistency M_joint * IBM (informational: a posed export may differ).
    let mut max_rest = 0.0f32;
    for k in 0..joints.len() {
        let prod = world.get(joints[k]).copied().unwrap_or(Mat4::IDENTITY) * ibm[k];
        for (i, e) in prod.to_cols_array().iter().enumerate() {
            let expect = if i % 5 == 0 { 1.0 } else { 0.0 };
            max_rest = max_rest.max((e - expect).abs());
        }
    }
    log.push("rest_pose", true, json!({ "matches_node_rest_pose": max_rest < 1e-2, "max_abs_error_Mjoint_times_IBM_minus_I": max_rest, "informational": true }));

    // 3. Exported joint hierarchy: single root, all joints reachable, matches template parents.
    let mut node_parent: Vec<Option<usize>> = vec![None; nodes.len()];
    for (i, nd) in nodes.iter().enumerate() {
        for c in nd.get("children").and_then(Value::as_array).into_iter().flatten() {
            if let Some(ci) = c.as_u64() {
                if (ci as usize) < nodes.len() && node_parent[ci as usize].is_none() { node_parent[ci as usize] = Some(i); }
            }
        }
    }
    let joint_pos_of: BTreeMap<usize, usize> = joints.iter().enumerate().map(|(k, ji)| (*ji, k)).collect();
    let mut parent_joint: Vec<Option<usize>> = vec![None; joints.len()];
    for (k, ji) in joints.iter().enumerate() {
        let mut cur = node_parent.get(*ji).copied().flatten();
        let mut guard = 0;
        while let Some(n) = cur {
            if let Some(pk) = joint_pos_of.get(&n) { parent_joint[k] = Some(*pk); break; }
            cur = node_parent.get(n).copied().flatten();
            guard += 1;
            if guard > 512 { break; }
        }
    }
    let mut jchildren: Vec<Vec<usize>> = vec![Vec::new(); joints.len()];
    for (k, p) in parent_joint.iter().enumerate() {
        if let Some(pk) = p { jchildren[*pk].push(k); }
    }
    let roots: Vec<usize> = (0..joints.len()).filter(|k| parent_joint[*k].is_none()).collect();
    let mut seen = vec![false; joints.len()];
    let mut stack: Vec<usize> = roots.clone();
    while let Some(k) = stack.pop() {
        if seen[k] { continue; }
        seen[k] = true;
        for &c in &jchildren[k] { stack.push(c); }
    }
    let reachable = seen.iter().filter(|b| **b).count();
    let mut hier_issues: Vec<String> = Vec::new();
    if roots.len() != 1 {
        hier_issues.push(format!("skeleton has {} root joints ({:?}) - expected a single root hierarchy", roots.len(), roots.iter().map(|k| joint_names[*k].clone()).collect::<Vec<_>>()));
    }
    if reachable != joints.len() {
        hier_issues.push(format!("{} of {} joints are unreachable from the root(s), or the hierarchy has a cycle", joints.len() - reachable, joints.len()));
    }
    let mut parent_mismatches: Vec<String> = Vec::new();
    if let Some(t) = &tpl {
        for (k, name) in joint_names.iter().enumerate() {
            let Some(tj) = t.get(name) else { continue };
            let exp = tj.parent.as_deref().and_then(|p| joint_names.iter().position(|n| n == p));
            if exp != parent_joint[k] {
                parent_mismatches.push(format!("{}: parent {:?} in GLB, expected {:?}", name, parent_joint[k].map(|p| joint_names[p].clone()), exp.map(|p| joint_names[p].clone())));
            }
        }
        if !parent_mismatches.is_empty() {
            hier_issues.push(format!("{} joint(s) have a different parent than the template: {}", parent_mismatches.len(), parent_mismatches.iter().take(4).cloned().collect::<Vec<_>>().join("; ")));
        }
        // template joints missing from the skin
        let missing: Vec<String> = t.joints.iter().filter(|j| !joint_names.iter().any(|n| n == &j.name)).map(|j| j.name.clone()).collect();
        if !missing.is_empty() {
            hier_issues.push(format!("{} template joint(s) missing from the exported skin: {:?}", missing.len(), &missing[..missing.len().min(5)]));
        }
    }
    log.push("joint_hierarchy", hier_issues.is_empty(), json!({
        "joint_count": joints.len(), "roots": roots.iter().map(|k| joint_names[*k].clone()).collect::<Vec<_>>(),
        "reachable": reachable, "parent_matches_template": parent_mismatches.is_empty(),
        "issues": hier_issues
    }));

    // 4. Bone layout: joints inside the mesh bounds; bone lengths within template ratios.
    let margin = mesh_aabb.size() * 0.06 + Vec3::splat(0.01 * h);
    let lo = mesh_aabb.min - margin;
    let hi = mesh_aabb.max + margin;
    let outside: Vec<String> = (0..joints.len()).filter(|k| {
        let p = jp[*k];
        p.x < lo.x || p.y < lo.y || p.z < lo.z || p.x > hi.x || p.y > hi.y || p.z > hi.z
    }).map(|k| format!("{} at [{:.3}, {:.3}, {:.3}]", joint_names[k], jp[k].x, jp[k].y, jp[k].z)).collect();
    let mut length_outliers: Vec<String> = Vec::new();
    let mut worst_len: Vec<(f32, String)> = Vec::new();
    if let Some(t) = &tpl {
        for tj in &t.joints {
            let Some(ck) = t.get(&tj.name).and_then(|_| primary_child(t, tj)) else { continue };
            // Leaf children are tip helpers (*_End, HeadTop_End, finger *4): they carry no skin
            // weights and legitimately vary with hats, hoods and stylized proportions.
            if t.get(ck).map(|cj| cj.children.is_empty()).unwrap_or(false) { continue; }
            let (Some(pk), Some(cid)) = (joint_names.iter().position(|n| n == &tj.name), joint_names.iter().position(|n| n == ck)) else { continue };
            let measured = jp[pk].distance(jp[cid]) / h;
            let expected = tj.length_ratio;
            worst_len.push(((measured - expected).abs(), format!("{}->{}: {:.4} vs expected {:.4}", tj.name, ck, measured, expected)));
            if length_outlier(t, measured, expected) {
                length_outliers.push(format!("{}->{}: {:.4} vs expected {:.4}", tj.name, ck, measured, expected));
            }
        }
        worst_len.sort_by(|a, b| b.0.total_cmp(&a.0));
    }
    let mut layout_issues: Vec<String> = Vec::new();
    if !outside.is_empty() {
        layout_issues.push(format!("{} joint(s) lie outside the mesh bounds: {:?}", outside.len(), outside.iter().take(5).cloned().collect::<Vec<_>>().join("; ")));
    }
    if !length_outliers.is_empty() {
        layout_issues.push(format!("{} bone(s) have implausible length vs the template: {:?}", length_outliers.len(), length_outliers.iter().take(5).cloned().collect::<Vec<_>>().join("; ")));
    }
    log.push("bone_layout", layout_issues.is_empty(), json!({
        "joints_outside_mesh_bounds": outside,
        "bone_length_outliers": length_outliers,
        "worst_length_deviation": worst_len.iter().take(5).map(|(_, s)| s.clone()).collect::<Vec<_>>(),
        "issues": layout_issues
    }));

    // 5. Mesh <-> joint space: dominant vertices must cluster around their bone segment (catches
    //    vertex accessors living in a different space than the joints / stash of unbaked exports).
    let mut dom_count = vec![0usize; joints.len()];
    let mut dom_sum = vec![Vec3::ZERO; joints.len()];
    let mut tail_pos: Vec<Vec3> = vec![Vec3::ZERO; joints.len()];
    for k in 0..joints.len() {
        tail_pos[k] = if let Some(t) = &tpl {
            let p = primary_child(t, t.get(&joint_names[k]).unwrap()).and_then(|c| joint_names.iter().position(|n| n == c)).map(|c| jp[c]);
            p.unwrap_or_else(|| parent_joint[k].map(|c| jp[c]).unwrap_or(jp[k]))
        } else if let Some(c) = jchildren[k].first() { jp[*c] } else { parent_joint[k].map(|c| jp[c]).unwrap_or(jp[k]) };
    }
    for g in &geoms {
        let n = g.positions.len();
        // JOINTS_0/WEIGHTS_0 are not kept on PrimitiveGeometry; read from accessors by mesh/primitive index.
        let prim = doc["meshes"].as_array().and_then(|m| m.get(g.mesh_index)).and_then(|m| m.get("primitives")).and_then(|p| p.get(g.primitive_index));
        let Some(attrs) = prim.and_then(|p| p.get("attributes")) else { continue };
        let (Some(ja), Some(wa)) = (attrs.get("JOINTS_0").and_then(Value::as_u64), attrs.get("WEIGHTS_0").and_then(Value::as_u64)) else { continue };
        let (Ok(jd), Ok(wd)) = (read_accessor(&doc, &glb.bin, ja as usize), read_accessor(&doc, &glb.bin, wa as usize)) else { continue };
        if jd.components != 4 || wd.components != 4 { continue; }
        for v in 0..n.min(jd.count).min(wd.count) {
            let base = v * 4;
            let mut best = 0usize;
            let mut bw = -1.0f32;
            for c in 0..4 {
                let w = wd.values[base + c];
                if w > bw { bw = w; best = c; }
            }
            if bw <= 1e-4 { continue; }
            let j = jd.values[base + best].round().max(0.0) as usize;
            if j < joints.len() {
                dom_count[j] += 1;
                dom_sum[j] += g.positions[v];
            }
        }
    }
    let mut space_issues: Vec<String> = Vec::new();
    let mut worst_joint: Vec<(f32, String)> = Vec::new();
    let mut checked_joints = 0usize;
    for k in 0..joints.len() {
        if dom_count[k] < 12 { continue; }
        checked_joints += 1;
        let c = dom_sum[k] / dom_count[k] as f32;
        let (a, b) = (jp[k], tail_pos[k]);
        let ab = b - a;
        let t = if ab.length_squared() > 1e-12 { ((c - a).dot(ab) / ab.length_squared()).clamp(0.0, 1.0) } else { 0.0 };
        let d = c.distance(a + ab * t);
        let len = ab.length();
        // Generous limit: big collars/capes legitimately cluster around tiny bones; a genuine
        // vertex-space mismatch puts the centroid far away (order of a mesh height).
        let limit = (0.14 * h).max(len * 1.6 + 0.10 * h);
        let ratio = d / limit;
        worst_joint.push((ratio, format!("{}: centroid {:.3}m from bone (limit {:.3}m, {} dominant verts)", joint_names[k], d, limit, dom_count[k])));
        if d > limit {
            space_issues.push(format!("{}: dominant vertex centroid is {:.3}m from its bone segment (limit {:.3}m; {} verts) - vertices and joints are probably in different coordinate spaces", joint_names[k], d, limit, dom_count[k]));
        }
    }
    worst_joint.sort_by(|a, b| b.0.total_cmp(&a.0));
    if !outside.is_empty() {
        space_issues.insert(0, format!("{} joint(s) outside the skinned mesh bounds: {:?}", outside.len(), outside.iter().take(4).cloned().collect::<Vec<_>>().join("; ")));
    }
    log.push("mesh_joint_space", space_issues.is_empty(), json!({
        "joints_outside_mesh_bounds": outside.len(),
        "joints_checked": checked_joints,
        "worst_centroid_distances": worst_joint.iter().take(5).map(|(_, s)| s.clone()).collect::<Vec<_>>(),
        "issues": space_issues
    }));

    // 6. Weight rows hygiene.
    let max_joints = joints.len();
    let ws = scan_weights(&doc, &glb.bin, max_joints);
    if ws.prims == 0 {
        log.push("weights", false, json!({ "error": "no JOINTS_0/WEIGHTS_0 attributes found on any primitive" }));
    } else {
        let ok = ws.bad_entries == 0 && ws.max_sum_err < 1e-2 && ws.unweighted == 0;
        log.push("weights", ok, json!({ "primitives": ws.prims, "vertices": ws.verts, "unweighted_vertices": ws.unweighted, "max_weight_sum_error": ws.max_sum_err, "bad_entries": ws.bad_entries }));
    }

    // 7. Rig JSON consistency (when supplied): joints cover the template, lengths pass check_rig.
    if let (Some(r), Some(t)) = (&rig, &tpl) {
        // check_rig expects the rib's own coordinate space height: normalized rigs always span 2.0.
        let rig_height = if r.space == "normalized" { 2.0 } else { h };
        let report = check_rig(r, t, rig_height, false);
        let ok = report.missing_joints.is_empty() && report.unknown_joints.is_empty() && report.bone_length_outliers.is_empty();
        log.push("rig_json", ok, json!({
            "template": report.template, "joints": r.joints.len(), "missing": report.missing_joints, "unknown": report.unknown_joints,
            "bone_length_outliers": report.bone_length_outliers, "max_symmetry_error": report.max_symmetry_error, "passed": report.passed
        }));
    } else {
        log.push("rig_json", true, json!({ "skipped": true, "reason": "no --rig / --template pair" }));
    }

    let ok = log.failed == 0;
    let issues = collect_issues(&log.items);
    Ok(json!({
        "ok": ok,
        "input": input.to_string_lossy(),
        "template": tpl_name,
        "failed": log.failed,
        "checks": log.items,
        "issues": issues,
        "next": if ok { "verify-rig passed: skeleton hierarchy, vertex/joint space, bone layout and weights are consistent" } else { "verify-rig FAILED: fix the reported issues (see checks[].detail.issues) before shipping this rig" }
    }))
}

fn collect_issues(items: &[Value]) -> Vec<Value> {
    let mut out = Vec::new();
    for c in items {
        if c.get("ok").and_then(Value::as_bool) == Some(false) {
            let name = c.get("name").and_then(Value::as_str).unwrap_or("");
            let detail = c.get("detail").cloned().unwrap_or(Value::Null);
            let msgs: Vec<String> = if let Some(arr) = detail.get("issues").and_then(Value::as_array) {
                arr.iter().filter_map(Value::as_str).map(|s| s.to_string()).collect()
            } else if let Some(e) = detail.get("error").and_then(Value::as_str) {
                vec![e.to_string()]
            } else if let Some(arr) = detail.get("problems").and_then(Value::as_array) {
                arr.iter().filter_map(Value::as_str).map(|s| s.to_string()).collect()
            } else {
                vec![format!("{} check failed", name)]
            };
            for m in msgs {
                out.push(json!({ "code": name, "message": m }));
            }
        }
    }
    out
}

struct WeightScan {
    prims: usize,
    verts: usize,
    max_sum_err: f32,
    bad_entries: usize,
    unweighted: usize,
    influenced: Vec<bool>,
}

/// Scans JOINTS_0/WEIGHTS_0 across all primitives: weight hygiene plus which skin joint
/// slots actually influence at least one vertex.
fn scan_weights(doc: &Value, bin: &[u8], max_joints: usize) -> WeightScan {
    let mut s = WeightScan { prims: 0, verts: 0, max_sum_err: 0.0, bad_entries: 0, unweighted: 0, influenced: vec![false; max_joints] };
    for mesh in doc.get("meshes").and_then(Value::as_array).into_iter().flatten() {
        for prim in mesh.get("primitives").and_then(Value::as_array).into_iter().flatten() {
            let attrs = prim.get("attributes");
            let ja = attrs.and_then(|a| a.get("JOINTS_0")).and_then(Value::as_u64);
            let wa = attrs.and_then(|a| a.get("WEIGHTS_0")).and_then(Value::as_u64);
            let (Some(ja), Some(wa)) = (ja, wa) else { continue };
            let (Ok(jd), Ok(wd)) = (read_accessor(doc, bin, ja as usize), read_accessor(doc, bin, wa as usize)) else {
                s.bad_entries += 1;
                continue;
            };
            if jd.components != 4 || wd.components != 4 || jd.count != wd.count {
                s.bad_entries += 1;
                continue;
            }
            s.prims += 1;
            for v in 0..wd.count {
                s.verts += 1;
                let base = v * 4;
                if wd.values[base..base + 4].iter().sum::<f32>() < 1e-6 {
                    s.unweighted += 1;
                }
                s.max_sum_err = s.max_sum_err.max((wd.values[base..base + 4].iter().sum::<f32>() - 1.0).abs());
                for k in 0..4 {
                    let w = wd.values[base + k];
                    let ji = jd.values[base + k].round();
                    if w < -1e-6 {
                        s.bad_entries += 1;
                    }
                    if w.abs() > 1e-6 {
                        let i = ji as usize;
                        if ji < 0.0 || i >= max_joints {
                            s.bad_entries += 1;
                        } else {
                            s.influenced[i] = true;
                        }
                    }
                }
            }
        }
    }
    s
}

fn sanitize(s: &str) -> String {
    s.chars().map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' }).collect()
}

fn compose_contact_sheet(paths: &[PathBuf], out_dir: &Path) -> Result<String, String> {
    if paths.is_empty() { return Err("no views for contact sheet".into()); }
    let imgs: Vec<image::RgbaImage> = paths.iter().map(|p| {
        image::open(p).map(|i| i.to_rgba8()).map_err(|e| format!("cannot open {}: {e}", p.display()))
    }).collect::<Result<_, _>>()?;
    // Native resolution, vertically centred, small gap between views. Rescaling a wide short
    // view (top) up to the height of a tall narrow view (side) makes the sheet unreadable.
    let gap: u32 = 12;
    let h: u32 = imgs.iter().map(|i| i.height()).max().unwrap_or(0);
    let w: u32 = imgs.iter().map(|i| i.width()).sum::<u32>() + gap * (imgs.len() as u32 - 1);
    let mut sheet = image::RgbaImage::from_pixel(w, h, image::Rgba([22, 26, 34, 255]));
    let mut x: i64 = 0;
    for img in &imgs {
        let y = ((h - img.height()) / 2) as i64;
        image::imageops::overlay(&mut sheet, img, x, y);
        x += img.width() as i64 + gap as i64;
    }
    let name = "contact_sheet.png";
    sheet.save(out_dir.join(name)).map_err(|e| format!("cannot save contact sheet: {e}"))?;
    Ok(name.into())
}

trait RoundMillis { fn round_millis(&self) -> f64; }
impl RoundMillis for f64 { fn round_millis(&self) -> f64 { (self * 1000.0).round() / 1000.0 } }

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glb::PrimitiveGeometry;

    #[test]
    fn yaw_before_normalization_centers_off_origin_mesh() {
        // Off-origin box facing +X, centered at (10, 0.5, -4), height = 1.0
        let orig = vec![
            Vec3::new(9.7, 0.0, -4.5),
            Vec3::new(10.3, 0.0, -3.5),
            Vec3::new(9.7, 1.0, -3.5),
            Vec3::new(10.3, 1.0, -4.5),
        ];
        let mut geoms = vec![PrimitiveGeometry {
            mesh_index: 0,
            primitive_index: 0,
            positions: orig.clone(),
            normals: None,
            indices: vec![0, 1, 2, 0, 2, 3],
        }];
        let yaw = -90.0f32;
        apply_yaw(&mut geoms, yaw);
        let (norm, base_inv, aabb) = normalization(&geoms);
        let inv = Mat4::from_rotation_y(-yaw.to_radians()) * base_inv;
        let nb = Aabb::from_points(geoms[0].positions.iter().map(|p| norm.transform_point3(*p))).unwrap();
        assert!((nb.size().y - 2.0).abs() < 1e-4, "height={}", nb.size().y);
        assert!(nb.min.y.abs() < 1e-4, "min.y={}", nb.min.y);
        assert!(nb.center().x.abs() < 1e-4, "center.x={}", nb.center().x);
        assert!(nb.center().z.abs() < 1e-4, "center.z={}", nb.center().z);
        for (p_orig, p_yaw) in orig.iter().zip(geoms[0].positions.iter()) {
            let p_norm = norm.transform_point3(*p_yaw);
            let roundtrip = inv.transform_point3(p_norm);
            assert!(roundtrip.distance(*p_orig) < 1e-4, "roundtrip {roundtrip:?} != {p_orig:?}");
        }
        let _ = aabb;
    }
}
