//! rig-character: headless vision-guided glTF 2.0 auto-rigging CLI.
//! Structured JSON on stdout, human-readable diagnostics on stderr.

mod anim;
mod bench;
mod fbx;
mod glb;
mod orchestrate;
mod raster;
mod video;
mod render;
mod skeleton;
mod skin;
mod validate;

use clap::{Parser, Subcommand};
use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use glb::{extract_geometry, load_glb, normalization, write_glb};
use render::{meta_json, render_views, write_meta, RenderOptions};
use skeleton::{apply_patch, check_rig, load_rig, load_template, rig_from_template_prior, roi_bbox, Rig};

#[derive(Parser)]
#[command(name = "rig-character", version, about = "Headless vision-guided 3D character auto-rigging CLI")]
struct Cli {
    #[command(subcommand)]
    cmd: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Inspect a GLB: AABB, normalization transform, meshes, existing skeleton.
    Inspect {
        input: PathBuf,
        #[arg(long)] out: Option<PathBuf>,
    },
    /// Generate an initial rig JSON from a skeleton template's proportional prior.
    InitRig {
        #[arg(long, default_value = "mixamo_69")] template: String,
        #[arg(long)] out: Option<PathBuf>,
    },
    /// Render orthographic multi-view / ROI images with a triangulated coordinate grid.
    Render {
        input: PathBuf,
        #[arg(long, default_value = "front,top,side")] views: String,
        #[arg(long, default_value = "tri-right")] grid: String,
        #[arg(long)] grid_step: Option<f32>,
        #[arg(long, default_value = "mixamo_69")] template: String,
        #[arg(long)] roi: Option<String>,
        #[arg(long)] bbox: Option<String>,
        #[arg(long, default_value_t = 1024)] width: u32,
        #[arg(long, default_value_t = 1024)] height: u32,
        #[arg(long)] wireframe: bool,
        #[arg(long)] no_grid: bool,
        #[arg(long)] no_normalize: bool,
        /// Rotate about +Y by this many degrees before normalizing (e.g. -90 for a +X-facing model).
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)] yaw: f32,
        #[arg(long)] out: PathBuf,
    },
    /// Render 50% transparency mesh-over-skeleton verification views.
    Overlay {
        input: PathBuf,
        #[arg(long)] skeleton: PathBuf,
        /// Optional base rig JSON; when set, --skeleton is merged onto it as a partial patch.
        #[arg(long)] base: Option<PathBuf>,
        #[arg(long, default_value_t = 0.5)] alpha: f32,
        #[arg(long, default_value = "front,top,side")] views: String,
        #[arg(long, default_value = "mixamo_69")] template: String,
        #[arg(long)] grid_step: Option<f32>,
        #[arg(long)] roi: Option<String>,
        #[arg(long)] bbox: Option<String>,
        #[arg(long, default_value_t = 1024)] width: u32,
        #[arg(long, default_value_t = 1024)] height: u32,
        #[arg(long)] wireframe: bool,
        #[arg(long)] no_grid: bool,
        #[arg(long)] contact_sheet: bool,
        #[arg(long)] asymmetric: bool,
        #[arg(long)] no_normalize: bool,
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)] yaw: f32,
        #[arg(long)] out: PathBuf,
    },
    /// Bind skin weights to an inferred skeleton and export a rigged GLB.
    Bind {
        input: PathBuf,
        #[arg(long)] skeleton: PathBuf,
        #[arg(long, default_value = "mixamo_69")] template: String,
        #[arg(long, default_value = "heat")] method: String,
        #[arg(long)] asymmetric: bool,
        #[arg(long)] no_normalize: bool,
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)] yaw: f32,
        #[arg(long)] out: PathBuf,
    },
    /// Validate a rigged GLB against glTF 2.0 and rig constraints.
    Validate { input: PathBuf },
    /// Extract ground-truth joint world positions and mesh stats from a rigged GLB.
    Truth {
        input: PathBuf,
        #[arg(long)] out: Option<PathBuf>,
    },
    /// All-in-one skill harness: inspect + prior + multi-view grid renders.
    Prepare {
        input: PathBuf,
        #[arg(long)] work: PathBuf,
        #[arg(long, default_value = "mixamo_69")] template: String,
        #[arg(long, default_value = "front,top,side")] views: String,
        #[arg(long)] grid_step: Option<f32>,
        #[arg(long)] no_normalize: bool,
        /// Rotate about +Y by this many degrees before normalizing (e.g. -90 for a +X-facing model).
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)] yaw: f32,
    },
    /// All-in-one skill harness: 50% overlay + mandatory ROI + benchmark score.
    Verify {
        input: PathBuf,
        #[arg(long)] rig: PathBuf,
        #[arg(long)] work: PathBuf,
        #[arg(long, default_value = "mixamo_69")] template: String,
        #[arg(long, default_value_t = 0.5)] alpha: f32,
        #[arg(long, default_value = "front,top,side")] views: String,
        /// ROI clusters to zoom (comma separated). Default: the template's default_rois
        /// (left_hand,right_hand for humanoids; paws,head for quadruped_33).
        #[arg(long)] roi: Option<String>,
        #[arg(long)] roi_step: Option<f32>,
        #[arg(long)] truth: Option<PathBuf>,
        #[arg(long)] contact_sheet: bool,
        #[arg(long)] asymmetric: bool,
        #[arg(long)] no_normalize: bool,
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)] yaw: f32,
    },
    /// All-in-one skill harness: bind + export + validate.
    Finish {
        input: PathBuf,
        #[arg(long)] rig: PathBuf,
        #[arg(long)] out: PathBuf,
        #[arg(long, default_value = "mixamo_69")] template: String,
        #[arg(long, default_value = "heat")] method: String,
        #[arg(long)] asymmetric: bool,
        #[arg(long)] no_normalize: bool,
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)] yaw: f32,
    },
    /// Score a candidate rig JSON against ground-truth joint positions.
    Benchmark {
        #[arg(long)] rig: PathBuf,
        #[arg(long)] truth: PathBuf,
        #[arg(long)] meta: Option<PathBuf>,
        #[arg(long)] prior: Option<PathBuf>,
    },
    /// Compare computed skin weights against a ground-truth rigged GLB.
    CompareWeights { truth: PathBuf, candidate: PathBuf },
    /// Pre-flight self-check: normalization, coordinate-space framing, pixel occupancy, skin sanity.
    Selfcheck {
        input: PathBuf,
        #[arg(long, default_value_t = 1024)] width: u32,
        #[arg(long, default_value_t = 1024)] height: u32,
        /// Rotate about +Y by this many degrees before normalizing (e.g. -90 for a +X-facing model).
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)] yaw: f32,
    },
    /// Structural rig verifier: template hierarchy, joint hierarchy, bone layout, mesh/joint space, weights.
    VerifyRig {
        input: PathBuf,
        #[arg(long)] rig: Option<PathBuf>,
        #[arg(long)] template: Option<String>,
    },
    /// Walk-cycle smoke test: FK-pose a rigged GLB, re-skin, render a contact sheet + MP4, measure edge stretch.
    Animate {
        input: PathBuf,
        #[arg(long)] out: PathBuf,
        #[arg(long, default_value_t = 24)] frames: usize,
        #[arg(long, default_value_t = 512)] width: u32,
        #[arg(long, default_value_t = 512)] height: u32,
        #[arg(long, default_value_t = 6)] cols: u32,
        /// Also write a copy of the GLB with the "walk" clip embedded as a glTF animation.
        #[arg(long)] embed: Option<PathBuf>,
        /// Also encode an MP4 video of the walk cycle.
        #[arg(long)] mp4: Option<PathBuf>,
        /// Use a binary FBX animation clip (e.g. Mixamo Ymca_Dance.fbx) instead of the built-in walk cycle.
        #[arg(long)] fbx: Option<PathBuf>,
        /// Take (AnimationStack) name for multi-take FBX files, e.g. `Walking` or `DogArmature|Walking`.
        #[arg(long)] take: Option<String>,
        /// Use a glTF animation embedded in a GLB (`animations[]`) as the clip source (e.g. a
        /// Quaternius animal GLB or the Khronos sample Fox). Mutually exclusive with --fbx.
        #[arg(long)] glb: Option<PathBuf>,
        /// Animation name to use from `--glb` (e.g. Walk, Run, Gallop); required when the GLB has several.
        #[arg(long)] clip: Option<String>,
        /// Exit non-zero when the percentage of edges stretched >3x exceeds this value.
        #[arg(long)] fail_on_stretch: Option<f32>,
        /// Rotate about +Y by this many degrees for rendering only (e.g. -90 for a +X-facing model).
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)] yaw: f32,
        /// Camera view for the stills: q34 (three-quarter) | front | side | top.
        #[arg(long, default_value = "q34")] view: String,
    },
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli.cmd) {
        Ok((value, message)) => {
            if let Some(m) = message {
                eprintln!("{m}");
            }
            println!("{}", serde_json::to_string_pretty(&value).unwrap_or_else(|_| json!({"ok":false}).to_string()));
            // Any structured result with "ok": false (selfcheck, validate, finish) must exit non-zero.
            if value.get("ok").and_then(Value::as_bool) == Some(false) {
                ExitCode::FAILURE
            } else {
                ExitCode::SUCCESS
            }
        }
        Err(e) => {
            eprintln!("error: {e}");
            println!("{}", json!({"ok": false, "error": e}));
            ExitCode::FAILURE
        }
    }
}

fn parse_views(s: &str) -> Vec<String> {
    s.split(',').map(|x| x.trim().to_lowercase()).filter(|x| !x.is_empty()).collect()
}

fn default_step(extent: f32) -> f32 {
    let raw = (extent / 20.0).max(0.001);
    let base = 10f32.powf(raw.log10().floor());
    for m in [1.0, 2.0, 5.0, 10.0] {
        if m * base >= raw {
            return m * base;
        }
    }
    10.0 * base
}

fn resolve_bbox(spec: &Option<String>, roi: &Option<String>, rig: &Rig) -> Result<Option<glb::Aabb>, String> {
    if let Some(s) = spec {
        let (mn, mx) = roi_bbox(rig, &format!("bbox:{s}"))?;
        return Ok(Some(glb::Aabb { min: mn, max: mx }));
    }
    if let Some(s) = roi {
        // Both `rig` and `render_views`' framing bbox live in the active (post-norm) space.
        let (mn, mx) = roi_bbox(rig, s)?;
        return Ok(Some(glb::Aabb { min: mn.min(mx), max: mn.max(mx) }));
    }
    Ok(None)
}

fn run(cmd: Command) -> Result<(Value, Option<String>), String> {
    match cmd {
        Command::Inspect { input, out } => {
            let g = load_glb(&input)?;
            let geoms = extract_geometry(&g)?;
            let (norm, inv, aabb) = normalization(&geoms);
            let mut verts = 0usize;
            let mut tris = 0usize;
            for p in &geoms {
                verts += p.positions.len();
                tris += p.indices.len() / 3;
            }
            let nodes = g.doc.get("nodes").and_then(Value::as_array).cloned().unwrap_or_default();
            let skins = g.doc.get("skins").and_then(Value::as_array).cloned().unwrap_or_default();
            let mut existing_joints = Vec::new();
            for s in &skins {
                for j in s.get("joints").and_then(Value::as_array).unwrap_or(&vec![]) {
                    if let Some(i) = j.as_u64() {
                        existing_joints.push(nodes.get(i as usize).and_then(|n| n.get("name")).and_then(Value::as_str).unwrap_or("").to_string());
                    }
                }
            }
            let info = json!({
                "ok": true,
                "input": input.to_string_lossy(),
                "vertices": verts,
                "triangles": tris,
                "primitives": geoms.len(),
                "aabb": { "min": aabb.min.to_array(), "max": aabb.max.to_array(), "size": aabb.size().to_array() },
                "normalization_matrix": norm.to_cols_array(),
                "inverse_normalization_matrix": inv.to_cols_array(),
                "skins": skins.len(),
                "joint_count": existing_joints.len(),
                "joint_names": existing_joints,
            });
            if let Some(p) = out {
                if let Some(parent) = p.parent().filter(|d| !d.as_os_str().is_empty()) {
                    fs::create_dir_all(parent).map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
                }
                fs::write(&p, serde_json::to_vec_pretty(&info).map_err(|e| e.to_string())?)
                    .map_err(|e| format!("cannot write {}: {e}", p.display()))?;
            }
            Ok((info, None))
        }
        Command::InitRig { template, out } => {
            let tpl = load_template(&template)?;
            let rig = rig_from_template_prior(&tpl);
            let val = serde_json::to_value(&rig).map_err(|e| e.to_string())?;
            if let Some(ref p) = out {
                std::fs::write(p, serde_json::to_vec_pretty(&val).map_err(|e| e.to_string())?)
                    .map_err(|e| format!("cannot write {}: {e}", p.display()))?;
            }
            Ok((json!({ "ok": true, "template": tpl.name, "joint_count": rig.joints.len(), "rig": val, "written_to": out }), None))
        }
        Command::Render { input, views, grid, grid_step, template, roi, bbox, width, height, wireframe, no_grid, no_normalize, yaw, out } => {
            if grid != "tri-right" && grid != "none" {
                return Err(format!("unsupported --grid '{grid}' (expected tri-right or none)"));
            }
            let (_, geoms, norm, inv, aabb) = orchestrate::load_active(&input, no_normalize, yaw)?;
            let tpl = load_template(&template)?;
            let prior = rig_from_template_prior(&tpl);
            let roi_bbox = resolve_bbox(&bbox, &roi, &prior)?;
            let active_aabb = glb::Aabb { min: norm.transform_point3(aabb.min), max: norm.transform_point3(aabb.max) };
            let size = roi_bbox.unwrap_or(active_aabb).size();
            let step = grid_step.unwrap_or_else(|| default_step(size.max_element()));
            let opts = RenderOptions {
                width, height, mesh_alpha: 255, wireframe, grid: !no_grid && grid == "tri-right",
                grid_step: step, bbox: roi_bbox, skeleton: None,
                ..RenderOptions::default()
            };
            let rendered = render_views(&geoms, norm, &parse_views(&views), &opts, &out)?;
            let meta = meta_json(&input.to_string_lossy(), norm, inv, &aabb, &rendered,
                json!({"mode": "grid", "template": tpl.name, "roi": roi, "bbox": bbox, "grid_type": "tri-right"}));
            write_meta(&out, &meta)?;
            Ok((json!({ "ok": true, "out": out, "views": rendered.iter().map(|v| &v.file).collect::<Vec<_>>(), "grid_step": step, "meta": out.join("meta.json") }), None))
        }
        Command::Overlay { input, skeleton, base, alpha, views, template, grid_step, roi, bbox, width, height, wireframe, no_grid, contact_sheet, asymmetric, no_normalize, yaw, out } => {
            let (_, geoms, norm, inv, aabb) = orchestrate::load_active(&input, no_normalize, yaw)?;
            let tpl = load_template(&template)?;
            let rig = match base {
                Some(ref base_path) => {
                    let base_rig = load_rig(base_path)?;
                    let patch_text = fs::read_to_string(&skeleton).map_err(|e| format!("cannot read {}: {e}", skeleton.display()))?;
                    let patch: Value = serde_json::from_str(&patch_text).map_err(|e| format!("invalid patch JSON {}: {e}", skeleton.display()))?;
                    apply_patch(&base_rig, &patch)?
                }
                None => load_rig(&skeleton)?,
            };
            let active_height = aabb.size().y * norm.x_axis.length();
            let report = check_rig(&rig, &tpl, active_height, asymmetric);
            let roi_bbox = resolve_bbox(&bbox, &roi, &rig)?;
            let active_aabb = glb::Aabb { min: norm.transform_point3(aabb.min), max: norm.transform_point3(aabb.max) };
            let size = roi_bbox.unwrap_or(active_aabb).size();
            let step = grid_step.unwrap_or_else(|| default_step(size.max_element()));
            let opts = RenderOptions {
                width, height,
                mesh_alpha: ((alpha.clamp(0.0, 1.0)) * 255.0).round() as u8,
                wireframe, grid: !no_grid, grid_step: step, bbox: roi_bbox,
                skeleton: Some((rig.clone(), tpl.clone())),
                label_prefix: "overlay".into(),
                ..RenderOptions::default()
            };
            let rendered = render_views(&geoms, norm, &parse_views(&views), &opts, &out)?;
            let mut extras = json!({"mode": "overlay", "alpha": alpha, "roi": roi, "bbox": bbox, "base": base, "checks": report});
            if contact_sheet {
                let paths: Vec<PathBuf> = rendered.iter().map(|r| out.join(&r.file)).collect();
                let sheet = make_contact_sheet(&paths, &out)?;
                extras["contact_sheet"] = json!(sheet);
            }
            let meta = meta_json(&input.to_string_lossy(), norm, inv, &aabb, &rendered, extras);
            write_meta(&out, &meta)?;
            Ok((json!({
                "ok": true, "out": out,
                "views": rendered.iter().map(|v| &v.file).collect::<Vec<_>>(),
                "grid_step": step,
                "rig_check_passed": report.passed,
                "meta": out.join("meta.json")
            }), Some(format!("rig check: passed={} symmetry_max={:.4}", report.passed, report.max_symmetry_error))))
        }
        Command::Bind { input, skeleton, template, method, asymmetric, no_normalize, yaw, out } => {
            if method != "heat" && method != "distance" {
                return Err(format!("unsupported --method '{method}' (expected heat or distance)"));
            }
            let (mut glb, geoms, norm, inv, aabb) = orchestrate::load_active(&input, no_normalize, yaw)?;
            let tpl = load_template(&template)?;
            let rig = load_rig(&skeleton)?;
            let active_height = aabb.size().y * norm.x_axis.length();
            let report = check_rig(&rig, &tpl, active_height, asymmetric);
            let info = skin::attach_skin(&mut glb.doc, &mut glb.bin, &geoms, norm, inv, &rig, &tpl, &method, yaw)?;
            write_glb(&out, &glb.doc, &glb.bin)?;
            Ok((json!({ "ok": true, "out": out, "binding": info, "rig_check": report }), None))
        }
        Command::Validate { input } => {
            let r = validate::validate_glb(&input)?;
            let val = json!({ "ok": r.valid, "valid": r.valid, "errors": r.errors, "warnings": r.warnings, "stats": r.stats });
            Ok((val, None))
        }
        Command::Truth { input, out } => {
            let t = bench::extract_truth(&input)?;
            if let Some(p) = out {
                fs::write(&p, serde_json::to_vec_pretty(&t).map_err(|e| e.to_string())?)
                    .map_err(|e| format!("cannot write {}: {e}", p.display()))?;
            }
            Ok((t, None))
        }
        Command::Prepare { input, work, template, views, grid_step, no_normalize, yaw } =>
            orchestrate::prepare(&input, &work, &template, &views, grid_step, no_normalize, yaw).map(|v| (v, None)),
        Command::Verify { input, rig, work, template, alpha, views, roi, roi_step, truth, contact_sheet, asymmetric, no_normalize, yaw } =>
            orchestrate::verify(&input, &rig, &work, &template, alpha, &views, roi.as_deref(), roi_step, truth.as_deref(), contact_sheet, asymmetric, no_normalize, yaw).map(|v| (v, None)),
        Command::Finish { input, rig, out, template, method, asymmetric, no_normalize, yaw } =>
            orchestrate::finish(&input, &rig, &out, &template, &method, asymmetric, no_normalize, yaw).map(|v| (v, None)),
        Command::Benchmark { rig, truth, meta, prior } => {
            let r = load_rig(&rig)?;
            let t = fs::read_to_string(&truth).map_err(|e| format!("cannot read {}: {e}", truth.display()))?;
            let tv: Value = serde_json::from_str(&t).map_err(|e| format!("invalid truth JSON: {e}"))?;
            let mv = meta.as_ref().map(|p| fs::read_to_string(p).and_then(|s| serde_json::from_str::<Value>(&s).map_err(Into::into))).transpose().map_err(|e| e.to_string())?;
            let pv = prior.as_ref().map(|p| fs::read_to_string(p).and_then(|s| serde_json::from_str::<Value>(&s).map_err(Into::into))).transpose().map_err(|e| e.to_string())?;
            Ok((json!({ "ok": true, "benchmark": bench::score_rig(&serde_json::to_value(&r).map_err(|e| e.to_string())?, &tv, mv.as_ref(), pv.as_ref()) }), None))
        }
        Command::CompareWeights { truth, candidate } =>
            bench::compare_weights(&truth, &candidate).map(|v| (v, None)),
        Command::Selfcheck { input, width, height, yaw } =>
            orchestrate::selfcheck(&input, width, height, yaw).map(|v| (v, None)),
        Command::VerifyRig { input, rig, template } =>
            orchestrate::verify_rig(&input, rig.as_deref(), template.as_deref()).map(|v| (v, None)),
        Command::Animate { input, out, frames, width, height, cols, embed, mp4, fbx, take, glb, clip, fail_on_stretch, yaw, view } =>
            anim::animate(
                &input, &out, frames, width, height, cols, embed.as_deref(), yaw, &view, mp4.as_deref(),
                fbx.as_deref(), take.as_deref(), glb.as_deref(), clip.as_deref(), fail_on_stretch,
            ).map(|v| (v, None)),
    }
}

/// Compose a horizontal contact sheet of rendered verification views at native resolution,
/// vertically centred with a small gap (no upscaling of wide or short views).
fn make_contact_sheet(paths: &[PathBuf], out_dir: &Path) -> Result<String, String> {
    if paths.is_empty() { return Err("no views for contact sheet".into()); }
    let imgs: Vec<image::RgbaImage> = paths.iter().map(|p| {
        image::open(p).map(|i| i.to_rgba8()).map_err(|e| format!("cannot open {}: {e}", p.display()))
    }).collect::<Result<_, _>>()?;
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

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;

    #[test]
    fn resolve_bbox_keeps_normalized_space() {
        let tpl = load_template("mixamo_65").unwrap();
        let rig = rig_from_template_prior(&tpl);
        let hand_pos = rig.position("mixamorig:LeftHand").unwrap();
        let roi = resolve_bbox(&None, &Some("left_hand".into()), &rig)
            .expect("left_hand ROI")
            .expect("bbox");
        assert!(roi.min.x <= hand_pos.x && hand_pos.x <= roi.max.x);
        assert!(roi.min.y <= hand_pos.y && hand_pos.y <= roi.max.y);
        assert!(roi.min.z <= hand_pos.z && hand_pos.z <= roi.max.z);
        assert!(roi.center().distance(hand_pos) < 0.25, "ROI center {:?} drifted from hand {:?}", roi.center(), hand_pos);
        // Sanity check: Vec3 used cleanly
        let _ = Vec3::ZERO;
    }
}
