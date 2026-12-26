//! Rig smoke-test animation: FK-poses a rigged GLB with a built-in simple looping walk cycle,
//! re-skins the mesh with linear blend skinning, renders frames + a contact sheet (and an MP4
//! video) so bad deformation is visible, measures per-frame edge stretch (catches torn /
//! left-behind weights), and optionally embeds the clip as a glTF animation into the GLB.

use glam::{Mat4, Quat, Vec3};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::time::Instant;

use crate::fbx::{self, FbxClip};
use crate::glb::{append_accessor, append_f32_accessor, load_glb, node_local_matrix, normalization, read_accessor, write_glb, Aabb, PrimitiveGeometry};
use crate::raster::Framebuffer;
use crate::render::{render_mesh, view_camera, RenderOptions};
use crate::video;

pub const ANIM_NAME: &str = "walk";
const POSE_COUNT: usize = 4;
/// Seconds per key pose; 4 poses => one full walk stride cycle (left step + right step) = 1.2 s.
const POSE_HOLD_S: f32 = 0.3;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Role {
    Spine,
    Head,
    UpperArm(bool),
    Thigh(bool),
    Shin(bool),
}

impl Role {
    fn left(self) -> bool {
        match self {
            Role::Spine | Role::Head => true,
            Role::UpperArm(l) | Role::Thigh(l) | Role::Shin(l) => l,
        }
    }
    fn slot(self) -> usize {
        let base = match self {
            Role::Spine => 0,
            Role::Head => 1,
            Role::UpperArm(_) => 2,
            Role::Thigh(_) => 3,
            Role::Shin(_) => 4,
        };
        let l = if matches!(self, Role::Spine | Role::Head) || self.left() { 0 } else { 1 };
        base * 2 + l
    }
    fn kind(self) -> &'static str {
        match self {
            Role::Spine => "spine",
            Role::Head => "head",
            Role::UpperArm(_) => "upper_arm",
            Role::Thigh(_) => "thigh",
            Role::Shin(_) => "shin",
        }
    }
    fn channels(self) -> &'static [Chan] {
        match self {
            Role::Spine => &[Chan::SpinePitch, Chan::SpineTwist],
            Role::Head => &[Chan::HeadNod],
            Role::UpperArm(_) => &[Chan::ArmLower, Chan::ArmSwing],
            Role::Thigh(_) => &[Chan::Hip],
            Role::Shin(_) => &[Chan::Knee],
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Chan {
    SpinePitch,
    SpineTwist,
    HeadNod,
    ArmLower,
    ArmSwing,
    Hip,
    Knee,
}

impl Chan {
    fn axis(self) -> Vec3 {
        match self {
            Chan::SpinePitch | Chan::HeadNod | Chan::ArmSwing | Chan::Hip | Chan::Knee => Vec3::X,
            Chan::SpineTwist => Vec3::Y,
            Chan::ArmLower => Vec3::Z,
        }
    }
}

/// Walk-cycle key angles in degrees about canonical world axes at rest.
///   pose 0: left-foot contact (left leg forward, right leg back, right arm forward)
///   pose 1: passing (right leg swings through with bent knee)
///   pose 2: right-foot contact (mirror of 0)
///   pose 3: passing (left leg swings through)
/// `arm_lower` lowers the arms from the rest pose (T-pose / A-pose) to a relaxed hang.
fn chan_angle(pose: usize, chan: Chan, left: bool, arm_lower: f32) -> f32 {
    match (pose, chan) {
        (0, Chan::Hip) => if left { -24.0 } else { 18.0 },
        (0, Chan::Knee) => if left { 6.0 } else { 14.0 },
        (1, Chan::Hip) => if left { 2.0 } else { -10.0 },
        (1, Chan::Knee) => if left { 5.0 } else { 48.0 },
        (2, Chan::Hip) => if left { 18.0 } else { -24.0 },
        (2, Chan::Knee) => if left { 14.0 } else { 6.0 },
        (3, Chan::Hip) => if left { -10.0 } else { 2.0 },
        (3, Chan::Knee) => if left { 48.0 } else { 5.0 },
        // Arms hang at the sides; left arm swings back when the left leg is forward.
        (0, Chan::ArmSwing) => if left { 20.0 } else { -20.0 },
        (2, Chan::ArmSwing) => if left { -20.0 } else { 20.0 },
        (_, Chan::ArmLower) => if left { -arm_lower } else { arm_lower },
        // Counter-rotating shoulders, slight forward lean, small head bob.
        (0, Chan::SpineTwist) => 5.0,
        (2, Chan::SpineTwist) => -5.0,
        (_, Chan::SpinePitch) => 4.0,
        (0 | 2, Chan::HeadNod) => 2.0,
        (1 | 3, Chan::HeadNod) => 3.5,
        _ => 0.0,
    }
}

fn phase_at(frame: usize, frames: usize) -> (usize, usize, f32) {
    let phase = (frame as f32 / frames.max(1) as f32) * POSE_COUNT as f32;
    let fl = phase.floor();
    let i0 = (fl as usize) % POSE_COUNT;
    let frac = phase - fl;
    let e = frac * frac * (3.0 - 2.0 * frac);
    (i0, (i0 + 1) % POSE_COUNT, e)
}

/// Local-space FK deltas for one time sample. Pose axes are canonical world axes; `rot` is the
/// yaw canonicalization applied to the mesh (so a +X-facing model rotated by --yaw -90 still
/// bends about its own left-right / forward axes).
fn deltas(animated: &[(usize, Role)], joints: &[usize], rest_world: &[Mat4], rot: Mat4, i0: usize, i1: usize, e: f32, arm_lower: f32) -> Vec<Quat> {
    animated.iter().map(|(k, role)| {
        let ji = joints[*k];
        let inv = (rot * rest_world[ji]).inverse();
        let left = role.left();
        let mut q = Quat::IDENTITY;
        for ch in role.channels() {
            let a = chan_angle(i0, *ch, left, arm_lower) * (1.0 - e) + chan_angle(i1, *ch, left, arm_lower) * e;
            if a.abs() > 1e-6 {
                let axis = inv.transform_vector3(ch.axis()).normalize_or_zero();
                if axis.length_squared() > 0.5 {
                    q = Quat::from_axis_angle(axis, a.to_radians()) * q;
                }
            }
        }
        q
    }).collect()
}

/// Assigns each skin joint an animated role from its name (works for Mixamo, Maya/AdvancedSkeleton,
/// UE-style names). For chains with several candidates the shallowest (topmost ancestor) wins.
fn pick_roles(names: &[String], depth: &[usize], joints: &[usize]) -> Vec<(usize, Role)> {
    let mut slots: Vec<Option<(usize, usize, Role)>> = vec![None; 16]; // (depth, skin_idx, role)
    for (k, name) in names.iter().enumerate() {
        let l = name.replace("mixamorig:", "").to_ascii_lowercase();
        let side = if l.contains("left") || l.contains("_l_") || l.ends_with("_l") {
            Some(true)
        } else if l.contains("right") || l.contains("_r_") || l.ends_with("_r") {
            Some(false)
        } else {
            None
        };
        let finger = ["thumb", "index", "middle", "ring", "pinky", "finger", "metacarpal"].iter().any(|s| l.contains(s));
        let base = l.trim_end_matches(|c: char| c.is_ascii_digit() || c == '_').to_string();
        let role = if l.starts_with("spine") && side.is_none() {
            Some(Role::Spine)
        } else if base == "head" {
            Some(Role::Head)
        } else if let Some(left) = side {
            if !finger && (l.contains("upperarm") || (l.contains("arm") && !l.contains("forearm") && !l.contains("lowerarm") && !l.contains("shoulder") && !l.contains("clavicle"))) {
                Some(Role::UpperArm(left))
            } else if l.contains("upleg") || l.contains("upperleg") || l.contains("thigh") {
                Some(Role::Thigh(left))
            } else if (l.contains("leg") && !l.contains("upleg") && !l.contains("upperleg")) || l.contains("lowerleg") || l.contains("calf") {
                Some(Role::Shin(left))
            } else {
                None
            }
        } else {
            None
        };
        if let Some(role) = role {
            let s = role.slot();
            let d = depth.get(joints[k]).copied().unwrap_or(0);
            if slots[s].map(|(pd, _, _)| d < pd).unwrap_or(true) {
                slots[s] = Some((d, k, role));
            }
        }
    }
    let mut out: Vec<(usize, Role)> = slots.into_iter().flatten().map(|(_, k, role)| (k, role)).collect();
    out.sort_by_key(|(k, _)| *k);
    out
}

struct RawPrim {
    mesh_index: usize,
    primitive_index: usize,
    pos: Vec<Vec3>,
    nrm: Option<Vec<Vec3>>,
    joints: Vec<[u32; 4]>,
    weights: Vec<[f32; 4]>,
    indices: Vec<u32>,
}

fn hierarchy(doc: &Value) -> (Vec<Option<usize>>, Vec<usize>) {
    let nodes = doc.get("nodes").and_then(Value::as_array).cloned().unwrap_or_default();
    let n = nodes.len();
    let mut parent = vec![None; n];
    for (i, nd) in nodes.iter().enumerate() {
        for c in nd.get("children").and_then(Value::as_array).into_iter().flatten() {
            if let Some(ci) = c.as_u64() {
                if (ci as usize) < n && parent[ci as usize].is_none() {
                    parent[ci as usize] = Some(i);
                }
            }
        }
    }
    let mut roots: Vec<usize> = Vec::new();
    if let Some(scenes) = doc.get("scenes").and_then(Value::as_array) {
        let si = doc.get("scene").and_then(Value::as_u64).unwrap_or(0) as usize;
        if let Some(rs) = scenes.get(si).or_else(|| scenes.first()).and_then(|s| s.get("nodes")).and_then(Value::as_array) {
            for r in rs {
                if let Some(ri) = r.as_u64() {
                    roots.push(ri as usize);
                }
            }
        }
    }
    for i in 0..n {
        if parent[i].is_none() && !roots.contains(&i) {
            roots.push(i);
        }
    }
    let mut order = Vec::with_capacity(n);
    let mut seen = vec![false; n];
    let mut stack: Vec<usize> = roots.iter().rev().copied().collect();
    while let Some(i) = stack.pop() {
        if i >= n || seen[i] {
            continue;
        }
        seen[i] = true;
        order.push(i);
        if let Some(ch) = nodes[i].get("children").and_then(Value::as_array) {
            for c in ch.iter().rev() {
                if let Some(ci) = c.as_u64() {
                    stack.push(ci as usize);
                }
            }
        }
    }
    for i in 0..n {
        if !seen[i] {
            order.push(i);
        }
    }
    (parent, order)
}

/// Canonical bone role for FBX <-> rig matching. Handles Mixamo names (`mixamorig:LeftForeArm`),
/// suffixed names (`LeftForeArm_014`, `lowerarm01_L_014`) and finger bones
/// (`LeftHandThumb1` <-> `finger1-1_L` <-> `LeftHandThumb1_018`).
pub fn canon_bone(name: &str) -> Option<String> {
    let l = name.replace("mixamorig:", "").to_ascii_lowercase();
    let l: String = l.chars().filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-').collect();
    let (side, rest): (Option<char>, String) = if let Some(r) = l.strip_prefix("left") {
        (Some('l'), r.to_string())
    } else if let Some(r) = l.strip_prefix("right") {
        (Some('r'), r.to_string())
    } else if l.contains("_l_") || l.ends_with("_l") {
        (Some('l'), l.replace("_l_", "_").trim_end_matches("_l").trim_end_matches('_').to_string())
    } else if l.contains("_r_") || l.ends_with("_r") {
        (Some('r'), l.replace("_r_", "_").trim_end_matches("_r").trim_end_matches('_').to_string())
    } else {
        (None, l.clone())
    };
    let r = rest.trim_matches('_');
    // Strip only a trailing "_<digits>" / "-<digits>" suffix (`spine1_03` -> `spine1`, `hips_01` -> `hips`).
    // A digit that is part of the name (`spine1`, `spine2`, `neck1`, `toe2-1`) is kept.
    let nodig: &str = match r.rfind(|c: char| c == '_' || c == '-') {
        Some(pos) if pos + 1 < r.len() && r[pos + 1..].chars().all(|c| c.is_ascii_digit()) => &r[..pos],
        _ => r,
    };
    // "name" followed immediately by a digit (shoulder01, forearm1, upperarm01) — AdvancedSkeleton-style
    // numbered helper segments — vs a trailing numeric suffix separated by '_' (shoulder_012).
    let digit_after = |prefix: &str| -> bool {
        r.starts_with(prefix) && r.as_bytes().get(prefix.len()).map(|c| c.is_ascii_digit()).unwrap_or(false)
    };
    match side {
        None => {
            // `nodig` keeps name digits: Hips_01 -> hips, Spine_02 -> spine, Spine1_03 -> spine1, Spine1 -> spine1.
            let c = nodig;
            let flat: String = c.chars().filter(|ch| ch.is_ascii_alphanumeric()).collect();
            if c == "hips" {
                Some("hips".into())
            } else if c == "spine" || c == "spine0" {
                Some("spine0".into())
            } else if c == "spine1" {
                Some("spine1".into())
            } else if c == "spine2" {
                Some("spine2".into())
            } else if c.starts_with("spine") && c.chars().skip(5).all(|ch| ch.is_ascii_digit()) {
                Some("spineX".into())
            } else if flat == "neck" || flat.starts_with("neck") {
                Some("neck".into())
            } else if flat == "head" {
                Some("head".into())
            } else if flat == "headtopend" || flat == "headtop" {
                Some("headtopend".into())
            } else {
                None
            }
        }
        Some(s) => {
            if nodig == "clavicle" { return Some(format!("{s}:shoulder")); }
            // Mixamo `LeftShoulder` / suit `LeftShoulder_012` = clavicle; business-man `shoulder01_L` = shoulder ball.
            if nodig == "shoulder" { return Some(format!("{s}:{}", if digit_after("shoulder") { "arm" } else { "shoulder" })); }
            if nodig == "arm" { return Some(format!("{s}:arm")); }
            // forearm twist helpers (`ForeArm1_015`) are skipped; `ForeArm_014` / `lowerarm01_L` are the elbow bone.
            if nodig == "forearm" { return if digit_after("forearm") { None } else { Some(format!("{s}:forearm")) }; }
            if nodig == "lowerarm" || nodig == "upperarm" { return if nodig == "lowerarm" { Some(format!("{s}:forearm")) } else { None }; }
            if nodig == "hand" && !r.contains("thumb") && !r.contains("index") && !r.contains("middle") && !r.contains("ring") && !r.contains("pinky") && !r.contains("finger") {
                return Some(format!("{s}:hand"));
            }
            if nodig == "wrist" { return Some(format!("{s}:hand")); }
            if nodig == "upleg" || nodig == "upperleg" { return Some(format!("{s}:upleg")); }
            if nodig == "leg" || nodig == "lowerleg" { return Some(format!("{s}:leg")); }
            if nodig == "ankle" || nodig == "foot" { return Some(format!("{s}:foot")); }
            if nodig == "toebase" || (nodig.starts_with("toe") && !r.contains("end")) { return Some(format!("{s}:toe")); }
            // fingers: Mixamo `handthumb1`, `handindex2`, ... ; AdvancedSkeleton `finger1-1` (1=thumb .. 5=pinky)
            let fname = if let Some(pos) = r.find("thumb") { Some(("thumb", &r[pos + 5..])) }
                else if let Some(pos) = r.find("index") { Some(("index", &r[pos + 5..])) }
                else if let Some(pos) = r.find("middle") { Some(("middle", &r[pos + 6..])) }
                else if let Some(pos) = r.find("ring") { Some(("ring", &r[pos + 4..])) }
                else if let Some(pos) = r.find("pinky") { Some(("pinky", &r[pos + 5..])) }
                else if let Some(fr) = r.strip_prefix("finger") {
                    let d = fr.chars().next().and_then(|c| c.to_digit(10)).unwrap_or(0);
                    let nm = match d { 1 => "thumb", 2 => "index", 3 => "middle", 4 => "ring", 5 => "pinky", _ => return None };
                    let k = fr.split('-').nth(1).and_then(|s| s.chars().next()).and_then(|c| c.to_digit(10)).unwrap_or(1);
                    let k = k.min(4).max(1);
                    return Some(format!("{s}:{nm}{k}"));
                } else { None };
            if let Some((nm, tail)) = fname {
                let d = tail.chars().next().and_then(|c| c.to_digit(10)).unwrap_or(0);
                if (1..=4).contains(&d) { return Some(format!("{s}:{nm}{d}")); }
            }
            None
        }
    }
}

/// Canonical bone role, dispatched on the template kind ("quadruped" clips/rigs use the
/// quadruped table, everything else the Mixamo/AdvancedSkeleton humanoid table).
pub fn canon_bone_kind(name: &str, kind: &str) -> Option<String> {
    if kind == "quadruped" { canon_bone_quadruped(name) } else { canon_bone(name) }
}

/// Canonical bone roles for quadruped clips/rigs (also used to auto-detect quadruped rigs for
/// clip retargeting and the built-in gait):
///   center: "hips", "head", "headtopend"
///   chains: "chain:spine", "chain:neck", "chain:tail", "chain:ear:l", "chain:ear:r"
///   limbs:  "<l|r>:f:shoulder|upper|lower|paw|toe" (front), "<l|r>:h:upper|lower|foot|toe" (hind)
/// Handles `.L`/`.R` suffixes, `Left…`/`Right…` anywhere, Quaternius names (`Back`=pelvis,
/// `BackLeg`=thigh, `BackUpperLeg`=shin, `BackLowerLeg`=hock/paw, `FrontUpperLeg`=humerus,
/// `FrontLowerLeg`=radius+paw) and Khronos Fox names (`b_LeftUpperArm_09`, `b_LeftLeg01_015`).
pub fn canon_bone_quadruped(name: &str) -> Option<String> {
    let raw = name.replace("mixamorig:", "").to_ascii_lowercase();
    let mut l = raw.clone();
    let mut side: Option<char> = None;
    if let Some(pos) = l.find("left") { side = Some('l'); l = format!("{}{}", &l[..pos], &l[pos + 4..]); }
    else if let Some(pos) = l.find("right") { side = Some('r'); l = format!("{}{}", &l[..pos], &l[pos + 5..]); }
    if side.is_none() {
        for (suf, s) in [(".l", 'l'), (".r", 'r'), ("_l", 'l'), ("_r", 'r'), ("-l", 'l'), ("-r", 'r')] {
            if l.ends_with(suf) && l.len() > suf.len() { side = Some(s); l.truncate(l.len() - suf.len()); break; }
        }
    }
    let clean: String = l.chars().filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-').collect();
    let clean = clean.trim_matches('_').to_string();
    let nodig: &str = match clean.rfind(|c: char| c == '_' || c == '-') {
        Some(pos) if pos + 1 < clean.len() && clean[pos + 1..].chars().all(|c| c.is_ascii_digit()) => &clean[..pos],
        _ => clean.as_str(),
    };
    let n0 = nodig.trim_matches('_');
    let n = n0.strip_prefix("b_").unwrap_or(n0);
    if n.is_empty() { return None; }
    if n == "headtopend" || n == "headtop" || n == "headend" || n == "headtop_end" || n == "head_end" || n == "headtip" {
        return Some("headtopend".into());
    }
    // Blender tip helpers (`FrontLowerLeg.L_end`, `Tail6_end`) and non-deform roots
    // (`Body` in Quaternius clips is the armature root bone, the pelvis is `Back`).
    if n.ends_with("end") || n == "root" || n == "rootjoint" || n == "body" || n == "armature" || n == "animalarmature" {
        return None;
    }
    match side {
        None => {
            if n == "hips" || n == "hip" || n == "pelvis" || n == "back" { Some("hips".into()) }
            else if n == "head" { Some("head".into()) }
            else if n == "neck" || n.starts_with("neck") { Some("chain:neck".into()) }
            else if n == "spine" || n.starts_with("spine") || n == "chest" || n == "torso" || n.starts_with("torso") || n == "backbone" { Some("chain:spine".into()) }
            else if n == "tail" || n.starts_with("tail") { Some("chain:tail".into()) }
            else { None }
        }
        Some(s) => {
            if n == "ear" || n.starts_with("ear") { return Some(format!("chain:ear:{s}")); }
            let has = |keys: &[&str]| keys.iter().any(|k| *k == n);
            let front_sh = ["frontshoulder", "shoulder", "scapula", "shoulderblade", "forelegshoulder"];
            let front_up = ["frontupperarm", "frontupperleg", "frontarm", "upperarm", "humerus", "foreupperleg", "forelegupper", "frontleg"];
            let front_lo = ["frontlowerarm", "frontlowerleg", "forearm", "lowerarm", "forelowerleg", "foreleglower", "frontforearm", "radius", "foreleg"];
            let front_pw = ["frontpaw", "frontfoot", "hand", "wrist", "paw", "metacarpus", "frontwrist", "forepaw", "forefoot"];
            let toe = ["fronttoe", "fronttoes", "toebase", "toe", "frontdigits", "digits", "hindtoe", "hindtoes", "backtoe", "foot02", "foot2"];
            let hind_up = ["hindupperleg", "hindthigh", "thigh", "backleg", "backthigh", "hindleg", "leg01", "leg1", "upperleg", "hindup"];
            let hind_lo = ["hindlowerleg", "hindshin", "shin", "calf", "backupperleg", "backshin", "leg02", "leg2", "lowerleg"];
            let hind_ft = ["hindfoot", "hindhock", "hock", "backlowerleg", "backfoot", "foot01", "foot1", "metatarsus", "paw", "hindpaw"];
            if has(&front_sh) { Some(format!("{s}:f:shoulder")) }
            else if has(&front_up) { Some(format!("{s}:f:upper")) }
            else if has(&front_lo) { Some(format!("{s}:f:lower")) }
            else if has(&front_pw) { Some(format!("{s}:f:paw")) }
            else if has(&toe) { Some(format!("{s}:{}", if n.contains("front") { "f:toe" } else { "h:toe" })) }
            else if has(&hind_up) { Some(format!("{s}:h:upper")) }
            else if has(&hind_lo) { Some(format!("{s}:h:lower")) }
            else if has(&hind_ft) { Some(format!("{s}:h:foot")) }
            else { None }
        }
    }
}

/// A rig is treated as a quadruped (quadruped canon table + built-in gait) when its joint names
/// contain both a front-leg *long* bone (shoulder/upper/lower) and a hind-leg *long* bone
/// (upper/lower/foot). Paws/toes alone are not enough, so humanoid rigs (LeftForeArm, LeftHand,
/// LeftToeBase, ...) are never mistaken for quadrupeds.
pub fn is_quadruped_rig(names: &[String]) -> bool {
    let mut front = false;
    let mut hind = false;
    for n in names {
        if let Some(k) = canon_bone_quadruped(n) {
            if k.contains(":f:upper") || k.contains(":f:lower") || k.contains(":f:shoulder") { front = true; }
            if k.contains(":h:upper") || k.contains(":h:lower") || k.contains(":h:foot") { hind = true; }
        }
    }
    front && hind
}

// ---------------------------------------------------------------------------------------------
// Clip sources: FBX (`fbx.rs` -> SampledClip) and glTF animations embedded in a GLB.
// ---------------------------------------------------------------------------------------------

struct GltfChannel {
    node: usize,
    path: u8, // 0 = rotation, 1 = translation, 2 = scale
    times: Vec<f32>,
    values: Vec<f32>,
    comps: usize,
    step: bool,
}

impl GltfChannel {
    fn sample(&self, t: f32) -> [f32; 4] {
        let n = self.times.len();
        let mut out = [0.0f32; 4];
        if n == 0 { return out; }
        let i1 = self.times.partition_point(|&x| x < t).min(n - 1);
        let i0 = i1.saturating_sub(1);
        let f = if i1 == i0 || self.step {
            0.0
        } else {
            ((t - self.times[i0]) / (self.times[i1] - self.times[i0]).max(1e-9)).clamp(0.0, 1.0)
        };
        let c = self.comps;
        let a = &self.values[i0 * c..i0 * c + c];
        let b = &self.values[i1 * c..i1 * c + c];
        if c == 4 && self.path == 0 {
            let qa = normalize_quat(Quat::from_xyzw(a[0], a[1], a[2], a[3]));
            let qb = normalize_quat(Quat::from_xyzw(b[0], b[1], b[2], b[3]));
            let q = if f <= 0.0 { qa } else if f >= 1.0 { qb } else { qa.slerp(qb, f) };
            out = [q.x, q.y, q.z, q.w];
        } else {
            for k in 0..c.min(4) {
                out[k] = a[k] + (b[k] - a[k]) * f;
            }
        }
        out
    }
}

fn normalize_quat(q: Quat) -> Quat {
    if q.length_squared() > 1e-12 { q.normalize() } else { Quat::IDENTITY }
}

/// glTF animation clip (`animations[]` in a GLB): rest pose from node TRS, one selected take.
struct GltfClip {
    name: String,
    takes: Vec<String>,
    bone_names: Vec<String>,
    parent: Vec<Option<usize>>,
    rest_local: Vec<Mat4>,
    world_rest: Vec<Mat4>,
    order: Vec<usize>,
    duration_s: f32,
    channels: Vec<GltfChannel>,
    translation_animated: Vec<bool>,
}

fn load_gltf_clip(path: &Path, clip_name: Option<&str>) -> Result<GltfClip, String> {
    let glb = load_glb(path)?;
    let doc = &glb.doc;
    let (parent, order) = hierarchy(doc);
    let nodes = doc.get("nodes").and_then(Value::as_array).cloned().unwrap_or_default();
    let n = nodes.len();
    let rest_local: Vec<Mat4> = nodes.iter().map(node_local_matrix).collect();
    let mut world_rest = vec![Mat4::IDENTITY; n];
    for &i in &order {
        world_rest[i] = match parent[i] { Some(p) => world_rest[p] * rest_local[i], None => rest_local[i] };
    }
    let bone_names: Vec<String> = nodes.iter().map(|nd| nd.get("name").and_then(Value::as_str).unwrap_or("").to_string()).collect();
    let anims = doc.get("animations").and_then(Value::as_array).cloned().unwrap_or_default();
    if anims.is_empty() {
        return Err(format!("{} has no glTF animations (clip GLB must contain animations[])", path.display()));
    }
    let takes: Vec<String> = anims.iter().enumerate()
        .map(|(i, a)| a.get("name").and_then(Value::as_str).map(|s| s.to_string()).unwrap_or_else(|| format!("anim{i}")))
        .collect();
    let sel = match clip_name {
        Some(want) => {
            let hit = takes.iter().position(|t| t.eq_ignore_ascii_case(want)
                || t.rsplit(|c| c == '|' || c == ':').next().map(|x| x.eq_ignore_ascii_case(want)).unwrap_or(false));
            match hit {
                Some(i) => i,
                None => return Err(format!("GLB has no animation '{}' (available clips: {})", want, takes.join(", "))),
            }
        }
        None => {
            if anims.len() > 1 {
                return Err(format!("GLB has {} animations ({}) - pass --clip <name> to choose one", anims.len(), takes.join(", ")));
            }
            0
        }
    };
    let an = &anims[sel];
    let samplers = an.get("samplers").and_then(Value::as_array).cloned().unwrap_or_default();
    let mut channels = Vec::new();
    let mut translation_animated = vec![false; n];
    let mut duration = 0.0f32;
    for ch in an.get("channels").and_then(Value::as_array).into_iter().flatten() {
        let (Some(si), Some(target)) = (ch.get("sampler").and_then(Value::as_u64), ch.get("target")) else { continue };
        let Some(node) = target.get("node").and_then(Value::as_u64) else { continue };
        let path = target.get("path").and_then(Value::as_str).unwrap_or("");
        let Some(smp) = samplers.get(si as usize) else { continue };
        let interp = smp.get("interpolation").and_then(Value::as_str).unwrap_or("LINEAR");
        if interp == "CUBICSPLINE" {
            return Err(format!("glTF animation '{}' uses CUBICSPLINE interpolation (only LINEAR/STEP supported)", takes[sel]));
        }
        let (Some(ia), Some(oa)) = (smp.get("input").and_then(Value::as_u64), smp.get("output").and_then(Value::as_u64)) else { continue };
        let (Ok(inp), Ok(out)) = (read_accessor(doc, &glb.bin, ia as usize), read_accessor(doc, &glb.bin, oa as usize)) else { continue };
        let path_code = match path { "rotation" => 0u8, "translation" => 1, "scale" => 2, _ => continue };
        let comps = out.components;
        if comps != if path_code == 0 { 4 } else { 3 } || inp.count == 0 || out.count == 0 { continue; }
        let nkeys = out.count.min(inp.count);
        let times: Vec<f32> = inp.values.iter().take(nkeys).copied().collect();
        let values: Vec<f32> = out.values.iter().take(nkeys * comps).copied().collect();
        if node as usize >= n { continue; }
        if path_code == 1 { translation_animated[node as usize] = true; }
        duration = duration.max(times[nkeys - 1]);
        channels.push(GltfChannel { node: node as usize, path: path_code, times, values, comps, step: interp == "STEP" });
    }
    Ok(GltfClip {
        name: takes[sel].clone(), takes, bone_names, parent, rest_local, world_rest, order,
        duration_s: duration.max(1e-3), channels, translation_animated,
    })
}

impl GltfClip {
    fn world_at(&self, t: f32) -> Vec<Mat4> {
        let n = self.rest_local.len();
        // (translation, rotation, scale) — note glam returns (scale, rotation, translation).
        let mut trs: Vec<(Vec3, Quat, Vec3)> = self.rest_local.iter().map(|m| {
            let (s, r, t) = m.to_scale_rotation_translation();
            (t, r, s)
        }).collect();
        for ch in &self.channels {
            if ch.node >= n { continue; }
            let v = ch.sample(t);
            match ch.path {
                0 => { let q = Quat::from_xyzw(v[0], v[1], v[2], v[3]); if q.length_squared() > 1e-12 { trs[ch.node].1 = q.normalize(); } }
                1 => trs[ch.node].0 = Vec3::new(v[0], v[1], v[2]),
                2 => trs[ch.node].2 = Vec3::new(v[0], v[1], v[2]),
                _ => {}
            }
        }
        let mut w = vec![Mat4::IDENTITY; n];
        for &i in &self.order {
            let l = Mat4::from_scale_rotation_translation(trs[i].2, trs[i].1, trs[i].0);
            w[i] = match self.parent[i] { Some(p) => w[p] * l, None => l };
        }
        w
    }
}

/// Clip sampled into per-frame world matrices, independent of the source format (FBX or glTF).
struct SampledClip {
    names: Vec<String>,
    parent: Vec<Option<usize>>,
    world_rest: Vec<Mat4>,
    frame_worlds: Vec<Vec<Mat4>>,
    translation_animated: Vec<bool>,
    duration_s: f32,
}

fn clip_sample_times(frames: usize, duration: f32) -> Vec<f32> {
    (0..frames).map(|f| if frames > 1 { f as f32 * duration / (frames as f32 - 1.0) } else { 0.0 }).collect()
}

fn sample_fbx(clip: &FbxClip, frames: usize) -> SampledClip {
    let duration = clip.duration_s.max(1e-3);
    SampledClip {
        names: clip.models.iter().map(|m| m.name.clone()).collect(),
        parent: clip.models.iter().map(|m| m.parent).collect(),
        world_rest: clip.world_rest.clone(),
        frame_worlds: clip_sample_times(frames, duration).iter().map(|&t| clip.world_matrices(t)).collect(),
        translation_animated: clip.models.iter().map(|m| m.has_translation_curve()).collect(),
        duration_s: duration,
    }
}

fn sample_gltf(clip: &GltfClip, frames: usize) -> SampledClip {
    let duration = clip.duration_s.max(1e-3);
    SampledClip {
        names: clip.bone_names.clone(),
        parent: clip.parent.clone(),
        world_rest: clip.world_rest.clone(),
        frame_worlds: clip_sample_times(frames, duration).iter().map(|&t| clip.world_at(t)).collect(),
        translation_animated: clip.translation_animated.clone(),
        duration_s: duration,
    }
}

struct Retargeted {
    frame_locals: Vec<Vec<Mat4>>,
    matched: Vec<(String, String, usize)>, // (clip bone, target joint, skin idx)
    unmatched_clip: Vec<String>,
    unmatched_target: Vec<String>,
    scale: f32,
    hips_skin_idx: Option<usize>,
    duration: f32,
    root_motion: Option<String>,
}

/// Retargets a sampled clip onto the rig. World-rotation deltas of each matched clip bone
/// (`D = R(W_clip(t)) * R(W_clip_rest)^-1`) are converted to local FK rotations:
///   Q_local = R_j^-1 * D_parent^-1 * D_j * R_j
/// where `R_j` is the target joint's own rest world rotation. Clip chain bones (spine, neck, tail,
/// ears for quadrupeds) are sampled by index onto the target chain; the root motion comes from
/// the highest translation-animated clip ancestor of the hips bone, scaled by hip height.
fn retarget_clip(
    clip: &SampledClip, frames: usize, joint_names: &[String], joints: &[usize], rest_local: &[Mat4],
    rest_world: &[Mat4], parent: &[Option<usize>], depth: &[usize], yaw: f32, kind: &str,
) -> Result<Retargeted, String> {
    // Change of basis between the clip's forward (+Z) frame and the target rig's own GLB frame.
    // With --yaw the renderer rotates the target by C = R_y(yaw) into canonical space, so clip
    // world deltas must be conjugated into the target frame: D_target = C^-1 * D_clip * C.
    let cq = Quat::from_rotation_y(yaw.to_radians());
    let cq_inv = cq.inverse();
    // --- target canonical key map ---
    let mut key_to_skin: BTreeMap<String, usize> = BTreeMap::new();
    let mut target_chains: BTreeMap<String, Vec<(usize, usize)>> = BTreeMap::new(); // chain -> [(depth, skin idx)]
    let mut spine_chain: Vec<(usize, usize)> = Vec::new();
    let mut target_hips: Option<usize> = None;
    for (k, name) in joint_names.iter().enumerate() {
        let Some(key) = canon_bone_kind(name, kind) else { continue };
        let d = depth.get(joints[k]).copied().unwrap_or(0);
        if key == "hips" && target_hips.map(|h| d < depth[joints[h]]).unwrap_or(true) {
            target_hips = Some(k);
        }
        if kind != "quadruped" && (key == "spine0" || key == "spine1" || key == "spine2" || key == "spineX") {
            spine_chain.push((d, k));
            continue;
        }
        if let Some(chain) = key.strip_prefix("chain:") {
            target_chains.entry(chain.to_string()).or_default().push((d, k));
            continue;
        }
        let e = key_to_skin.entry(key).or_insert(k);
        if d < depth[joints[*e]] {
            *e = k;
        }
    }
    if kind != "quadruped" {
        spine_chain.sort();
        for (i, key) in ["spine0", "spine1", "spine2"].iter().enumerate() {
            if spine_chain.is_empty() { break; }
            let n = spine_chain.len();
            let idx = if n == 1 { 0 } else { ((i * (n - 1)) as f32 / 2.0).round() as usize };
            key_to_skin.insert(key.to_string(), spine_chain[idx].1);
        }
    }
    for v in target_chains.values_mut() { v.sort(); }

    // --- pairing clip bones <-> target joints ---
    let mut pairs: Vec<(usize, usize, String, String)> = Vec::new(); // (clip idx, skin idx, clip name, target name)
    let mut unmatched_clip: Vec<String> = Vec::new();
    let mut used_target: std::collections::BTreeSet<usize> = std::collections::BTreeSet::new();
    if kind != "quadruped" {
        // Humanoid: every clip bone whose canonical key is mapped (shallowest target wins).
        for (fi, fname) in clip.names.iter().enumerate() {
            match canon_bone(fname).and_then(|key| key_to_skin.get(&key).map(|sk| (key, *sk))) {
                Some((_, sk)) => {
                    pairs.push((fi, sk, fname.clone(), joint_names[sk].clone()));
                    used_target.insert(sk);
                }
                None => unmatched_clip.push(fname.clone()),
            }
        }
    } else {
        let mut clip_singles: BTreeMap<String, usize> = BTreeMap::new();
        let mut clip_chains: BTreeMap<String, Vec<(usize, usize)>> = BTreeMap::new();
        for (fi, fname) in clip.names.iter().enumerate() {
            let Some(key) = canon_bone_quadruped(fname) else { continue };
            if let Some(chain) = key.strip_prefix("chain:") {
                let mut dd = 0usize;
                let mut cur = clip.parent[fi];
                while let Some(p) = cur { dd += 1; cur = clip.parent[p]; }
                clip_chains.entry(chain.to_string()).or_default().push((dd, fi));
            } else {
                clip_singles.entry(key).or_insert(fi);
            }
        }
        for (key, sk) in &key_to_skin {
            if let Some(&fi) = clip_singles.get(key) {
                pairs.push((fi, *sk, clip.names[fi].clone(), joint_names[*sk].clone()));
                used_target.insert(*sk);
            }
        }
        for (chain, tlist) in &target_chains {
            let Some(clist) = clip_chains.get(chain) else { continue };
            let mut clist = clist.clone();
            clist.sort();
            let (m, n) = (tlist.len(), clist.len());
            for (k, (_, sk)) in tlist.iter().enumerate() {
                let idx = if m == 1 { 0 } else { ((k * (n - 1)) as f32 / (m - 1) as f32).round() as usize };
                let fi = clist[idx].1;
                pairs.push((fi, *sk, clip.names[fi].clone(), joint_names[*sk].clone()));
                used_target.insert(*sk);
            }
        }
        for (fi, fname) in clip.names.iter().enumerate() {
            if !pairs.iter().any(|p| p.0 == fi) && canon_bone_quadruped(fname).is_some() {
                unmatched_clip.push(fname.clone());
            }
        }
    }
    if pairs.is_empty() {
        return Err(format!(
            "animation matched no bones of the rig by name (clip: {} bones e.g. {:?}, rig: {} joints)",
            clip.names.len(), &clip.names[..clip.names.len().min(10)], joint_names.len()
        ));
    }
    let matched_skin: std::collections::BTreeSet<usize> = pairs.iter().map(|p| p.1).collect();
    let matched_node: BTreeMap<usize, usize> = pairs.iter().map(|p| (joints[p.1], p.0)).collect(); // target node -> clip bone
    let mut unmatched_target: Vec<String> = (0..joint_names.len()).filter(|k| !matched_skin.contains(k)).map(|k| joint_names[k].clone()).collect();
    unmatched_target.sort();
    unmatched_target.dedup();

    // nearest matched target ancestor for each matched target joint
    let mut anc: Vec<Option<usize>> = vec![None; pairs.len()]; // index into pairs
    let pair_of_skin: BTreeMap<usize, usize> = pairs.iter().enumerate().map(|(i, p)| (p.1, i)).collect();
    for (i, p) in pairs.iter().enumerate() {
        let mut cur = parent[joints[p.1]];
        while let Some(node) = cur {
            if matched_node.contains_key(&node) {
                if let Some(sk) = joints.iter().position(|&j| j == node) {
                    if let Some(&pi) = pair_of_skin.get(&sk) { anc[i] = Some(pi); break; }
                }
            }
            cur = parent[node];
        }
    }
    let rest_rot = |node: usize| -> Quat { rest_world[node].to_scale_rotation_translation().1 };

    // hips pair + root motion node (highest translation-animated clip ancestor of the hips bone)
    let hips_pair = target_hips.and_then(|hs| pairs.iter().position(|p| p.1 == hs));
    let root_motion: Option<usize> = hips_pair.map(|hp| {
        let hf = pairs[hp].0;
        let mut best = hf;
        let mut cur = clip.parent[hf];
        while let Some(p) = cur {
            if clip.translation_animated.get(p).copied().unwrap_or(false) { best = p; }
            cur = clip.parent[p];
        }
        best
    });
    // vertical scale: hip height above the floor (lowest joint) in the clip vs the target rig
    let target_floor = joints.iter().map(|&j| rest_world[j].w_axis.y).fold(f32::INFINITY, f32::min);
    let clip_floor = clip.world_rest.iter().map(|m| m.w_axis.y).fold(f32::INFINITY, f32::min);
    let scale = if let Some(hp) = hips_pair {
        let th = rest_world[joints[pairs[hp].1]].w_axis.y - target_floor;
        let fh = clip.world_rest[pairs[hp].0].w_axis.y - clip_floor;
        if fh.abs() > 1e-4 && th > 1e-4 { th / fh } else { 1.0 }
    } else { 1.0 };

    let duration = clip.duration_s.max(1e-3);
    let mut frame_locals: Vec<Vec<Mat4>> = Vec::with_capacity(frames);
    for f in 0..frames {
        let wf = &clip.frame_worlds[f.min(clip.frame_worlds.len().saturating_sub(1))];
        // world delta rotation per matched pair: D = W_clip(t) * W_clip_rest^-1
        let d_world: Vec<Quat> = pairs.iter().map(|(fi, _, _, _)| {
            let q_now = wf[*fi].to_scale_rotation_translation().1;
            let q_rest = clip.world_rest[*fi].to_scale_rotation_translation().1;
            (cq_inv * (q_now * q_rest.inverse()) * cq).normalize()
        }).collect();
        let mut local_t = rest_local.to_vec();
        for (i, p) in pairs.iter().enumerate() {
            let ji = joints[p.1];
            let d_p = match anc[i] { Some(ai) => d_world[ai], None => Quat::IDENTITY };
            // Target world rotation must become  W_t(j) = D_j * W_rest(j), with W_t(p) = D_p * W_rest(p):
            //   W_p(t) * L_j(t) = D_j * W_j  =>  L_j(t) = W_p(t)^-1 * D_j * W_j
            //   L_j(t) = L_rest(j) * Q_j     =>  Q_j = R_j^-1 * (D_p^-1 * D_j) * R_j
            let r_j = rest_rot(ji);
            let q_local = (r_j.inverse() * d_p.inverse() * d_world[i] * r_j).normalize();
            local_t[ji] = rest_local[ji] * Mat4::from_quat(q_local);
        }
        // root translation (scaled to the target character's hip height)
        if let (Some(hp), Some(rn)) = (hips_pair, root_motion) {
            let ji = joints[pairs[hp].1];
            let dpos = cq_inv * ((wf[rn].w_axis.truncate() - clip.world_rest[rn].w_axis.truncate()) * scale);
            let r_p = match anc[hp] { Some(ai) => rest_rot(joints[pairs[ai].1]), None => Quat::IDENTITY };
            let off = r_p.inverse() * dpos;
            local_t[ji].w_axis.x += off.x;
            local_t[ji].w_axis.y += off.y;
            local_t[ji].w_axis.z += off.z;
        }
        frame_locals.push(local_t);
    }
    Ok(Retargeted {
        frame_locals,
        matched: pairs.iter().map(|p| (p.2.clone(), p.3.clone(), p.1)).collect(),
        unmatched_clip,
        unmatched_target,
        scale,
        hips_skin_idx: hips_pair.map(|i| pairs[i].1),
        duration,
        root_motion: root_motion.map(|i| clip.names[i].clone()),
    })
}

// ---------------------------------------------------------------------------------------------
// Built-in quadruped gait (no external clip needed): 4-beat lateral-sequence walk.
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum QuadRole {
    FrontUpper(bool),
    FrontLower(bool),
    HindUpper(bool),
    HindLower(bool),
    Hips,
    Spine,
    Neck,
    Head,
    Tail(usize),
}

impl QuadRole {
    fn kind(self) -> &'static str {
        match self {
            QuadRole::FrontUpper(_) => "front_upper",
            QuadRole::FrontLower(_) => "front_lower",
            QuadRole::HindUpper(_) => "hind_upper",
            QuadRole::HindLower(_) => "hind_lower",
            QuadRole::Hips => "hips",
            QuadRole::Spine => "spine",
            QuadRole::Neck => "neck",
            QuadRole::Head => "head",
            QuadRole::Tail(_) => "tail",
        }
    }
    fn side(self) -> &'static str {
        match self {
            QuadRole::Hips | QuadRole::Spine | QuadRole::Neck | QuadRole::Head | QuadRole::Tail(_) => "center",
            QuadRole::FrontUpper(l) | QuadRole::FrontLower(l) | QuadRole::HindUpper(l) | QuadRole::HindLower(l) => if l { "left" } else { "right" },
        }
    }
}

/// Quadruped gait role per joint, from the quadruped canonical keys. Empty for humanoid rigs.
fn pick_quad_roles(names: &[String]) -> Vec<(usize, QuadRole)> {
    if !is_quadruped_rig(names) {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut tail_i = 0usize;
    for (k, n) in names.iter().enumerate() {
        let Some(key) = canon_bone_quadruped(n) else { continue };
        let role = match key.as_str() {
            "hips" => Some(QuadRole::Hips),
            "chain:spine" => Some(QuadRole::Spine),
            "chain:neck" => Some(QuadRole::Neck),
            "head" => Some(QuadRole::Head),
            "chain:tail" => { tail_i += 1; Some(QuadRole::Tail(tail_i - 1)) }
            k if k.ends_with("f:upper") => Some(QuadRole::FrontUpper(k.starts_with('l'))),
            k if k.ends_with("f:lower") => Some(QuadRole::FrontLower(k.starts_with('l'))),
            k if k.ends_with("h:upper") => Some(QuadRole::HindUpper(k.starts_with('l'))),
            k if k.ends_with("h:lower") => Some(QuadRole::HindLower(k.starts_with('l'))),
            _ => None,
        };
        if let Some(r) = role {
            out.push((k, r));
        }
    }
    out
}

/// 4-beat lateral-sequence walk phases (fraction of the cycle where the leg is swinging forward):
/// hind-left 0.0 -> front-left 0.25 -> hind-right 0.5 -> front-right 0.75.
fn quad_angle(role: QuadRole, u: f32) -> (Vec3, f32) {
    let tau = std::f32::consts::TAU;
    // (upper swing: negative X rotation = leg forward, flex: 1 at mid forward-swing)
    let swing = |p: f32| (-(tau * (u - p)).sin(), 0.5 + 0.5 * (tau * (u - p)).cos());
    match role {
        QuadRole::FrontUpper(left) => (Vec3::X, 24.0 * swing(if left { 0.25 } else { 0.75 }).0),
        QuadRole::FrontLower(left) => (Vec3::X, 4.0 + 22.0 * swing(if left { 0.25 } else { 0.75 }).1),
        QuadRole::HindUpper(left) => (Vec3::X, 20.0 * swing(if left { 0.0 } else { 0.5 }).0),
        QuadRole::HindLower(left) => (Vec3::X, 3.0 + 20.0 * swing(if left { 0.0 } else { 0.5 }).1),
        QuadRole::Hips => (Vec3::X, 1.5 * (2.0 * tau * u).sin()),
        QuadRole::Spine => (Vec3::Y, 4.0 * (tau * u).sin()),
        QuadRole::Neck => (Vec3::X, -3.0 * (2.0 * tau * u + 0.6).sin()),
        QuadRole::Head => (Vec3::X, 2.5 * (2.0 * tau * u + 1.2).sin()),
        QuadRole::Tail(k) => (Vec3::Y, 9.0 * (tau * u - k as f32 * 0.7).sin()),
    }
}

fn quad_deltas(animated: &[(usize, QuadRole)], joints: &[usize], rest_world: &[Mat4], rot: Mat4, u: f32) -> Vec<Quat> {
    animated.iter().map(|(k, role)| {
        let ji = joints[*k];
        let inv = (rot * rest_world[ji]).inverse();
        let (axis, deg) = quad_angle(*role, u);
        let a = inv.transform_vector3(axis).normalize_or_zero();
        if deg.abs() > 1e-4 && a.length_squared() > 0.5 {
            Quat::from_axis_angle(a, deg.to_radians())
        } else {
            Quat::IDENTITY
        }
    }).collect()
}

struct FrameOut {
    geoms: Vec<PrimitiveGeometry>,
    max_stretch: f32,
    min_stretch: f32,
    max_elong: f32,
    edges: usize,
    gt2: usize,
    gt3: usize,
    moved: usize,
    aabb: Option<Aabb>,
    worst: Option<(f32, Vec3, [[(usize, f32); 4]; 2], [Vec3; 2], [Vec3; 2])>,
}

pub fn animate(
    input: &Path, out_dir: &Path, frames: usize, width: u32, height: u32, cols: u32,
    embed: Option<&Path>, yaw: f32, view: &str, mp4: Option<&Path>,
    fbx: Option<&Path>, fbx_take: Option<&str>, glb_clip: Option<&Path>, clip_name: Option<&str>,
    fail_on_stretch: Option<f32>,
) -> Result<Value, String> {
    let t0 = Instant::now();
    let frames = frames.max(2);
    if fbx.is_some() && glb_clip.is_some() {
        return Err("pass either --fbx or --glb as the clip source, not both".into());
    }
    fs::create_dir_all(out_dir).map_err(|e| format!("cannot create {}: {e}", out_dir.display()))?;
    let mut glb = load_glb(input)?;
    let doc = glb.doc.clone();
    let nodes = doc.get("nodes").and_then(Value::as_array).cloned().unwrap_or_default();
    let skins = doc.get("skins").and_then(Value::as_array).cloned().unwrap_or_default();
    if skins.is_empty() {
        return Err("input has no skin: animate needs a rigged GLB (run `rig-character finish` first)".into());
    }
    let skin = &skins[0];
    let joints: Vec<usize> = skin.get("joints").and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_u64).map(|x| x as usize).collect()).unwrap_or_default();
    let ibm_idx = skin.get("inverseBindMatrices").and_then(Value::as_u64).ok_or("skin has no inverseBindMatrices")? as usize;
    let ibm_data = read_accessor(&doc, &glb.bin, ibm_idx)?;
    if ibm_data.components != 16 || ibm_data.count != joints.len() {
        return Err("inverseBindMatrices count does not match skin joints".into());
    }
    let ibm: Vec<Mat4> = (0..joints.len()).map(|k| {
        let mut arr = [0.0f32; 16];
        arr.copy_from_slice(&ibm_data.values[k * 16..k * 16 + 16]);
        Mat4::from_cols_array(&arr)
    }).collect();
    let joint_names: Vec<String> = joints.iter().map(|ji| nodes.get(*ji).and_then(|n| n.get("name")).and_then(Value::as_str).unwrap_or("").to_string()).collect();

    // Hierarchy + rest transforms.
    let (parent, order) = hierarchy(&doc);
    let n_nodes = nodes.len();
    let rest_local: Vec<Mat4> = nodes.iter().map(node_local_matrix).collect();
    let mut rest_world = vec![Mat4::IDENTITY; n_nodes];
    let mut depth = vec![0usize; n_nodes];
    for &i in &order {
        rest_world[i] = match parent[i] {
            Some(p) => rest_world[p] * rest_local[i],
            None => rest_local[i],
        };
        depth[i] = parent[i].map(|p| depth[p] + 1).unwrap_or(0);
    }
    let rot = Mat4::from_rotation_y(yaw.to_radians());
    // Rig kind: quadruped (front + hind leg canonical keys present) uses the quadruped retarget
    // table and built-in gait; everything else the humanoid one.
    let kind = if is_quadruped_rig(&joint_names) { "quadruped" } else { "humanoid" };
    // --- pose source: external FBX clip (--fbx), glTF animation clip (--glb/--clip), or built-in cycle ---
    let fbx_clip: Option<FbxClip> = match fbx {
        Some(p) => Some(fbx::load_fbx(p, fbx_take)?),
        None => None,
    };
    let gltf_clip: Option<GltfClip> = match glb_clip {
        Some(p) => Some(load_gltf_clip(p, clip_name)?),
        None => None,
    };
    let has_clip = fbx_clip.is_some() || gltf_clip.is_some();
    let mut anim_name = ANIM_NAME.to_string();
    let mut anim_desc = "simple in-place walk cycle: pose 0 left-foot contact | 1 passing (right leg swings) | 2 right-foot contact | 3 passing (left leg swings); arms lowered from rest pose and swung opposite to the legs".to_string();
    let mut duration_s = POSE_COUNT as f32 * POSE_HOLD_S;
    let mut arm_lower_deg: Option<f32> = None;
    let mut fbx_info = Value::Null;
    let mut glb_info = Value::Null;
    let embed_joints: Vec<usize>; // skin indices that get rotation channels
    let mut hips_translation: Option<usize> = None; // skin index that also gets a translation channel
    let mut animated_roles: Vec<(usize, Role)> = Vec::new();
    let mut animated_quad: Vec<(usize, QuadRole)> = Vec::new();
    let frame_locals: Vec<Vec<Mat4>>;
    let frame_times: Vec<f32>;
    let frame_poses: Vec<Option<(usize, usize)>>;
    if let Some(clip) = &fbx_clip {
        let sampled = sample_fbx(clip, frames);
        let rt = retarget_clip(&sampled, frames, &joint_names, &joints, &rest_local, &rest_world, &parent, &depth, yaw, kind)?;
        duration_s = rt.duration;
        anim_name = format!("fbx:{}", clip.name);
        anim_desc = format!("retargeted FBX clip '{}': per-bone world-rotation deltas converted to local FK rotations, root translation scaled to the rig's hip height", clip.name);
        embed_joints = rt.matched.iter().map(|(_, _, sk)| *sk).collect();
        hips_translation = rt.hips_skin_idx;
        frame_times = clip_sample_times(frames, duration_s);
        frame_poses = vec![None; frames];
        fbx_info = json!({
            "source": fbx.map(|p| p.to_string_lossy().to_string()).unwrap_or_default(),
            "clip": clip.summary(),
            "duration_s": duration_s,
            "matched_bones": rt.matched.len(),
            "matched": rt.matched.iter().map(|(a, b, _)| json!({ "fbx": a, "joint": b })).collect::<Vec<_>>(),
            "unmatched_clip_bones": rt.unmatched_clip,
            "unmatched_fbx_bones": rt.unmatched_clip,
            "unmatched_rig_joints": rt.unmatched_target,
            "root_motion_bone": rt.root_motion,
            "root_motion_scale": round3(rt.scale)
        });
        frame_locals = rt.frame_locals;
    } else if let Some(clip) = &gltf_clip {
        let sampled = sample_gltf(clip, frames);
        let rt = retarget_clip(&sampled, frames, &joint_names, &joints, &rest_local, &rest_world, &parent, &depth, yaw, kind)?;
        duration_s = rt.duration;
        anim_name = format!("gltf:{}", clip.name);
        anim_desc = format!("retargeted glTF clip '{}' (from {}): per-bone world-rotation deltas converted to local FK rotations, root translation scaled to the rig's hip height", clip.name, glb_clip.map(|p| p.to_string_lossy().to_string()).unwrap_or_default());
        embed_joints = rt.matched.iter().map(|(_, _, sk)| *sk).collect();
        hips_translation = rt.hips_skin_idx;
        frame_times = clip_sample_times(frames, duration_s);
        frame_poses = vec![None; frames];
        glb_info = json!({
            "source": glb_clip.map(|p| p.to_string_lossy().to_string()).unwrap_or_default(),
            "clip": clip.name,
            "takes": clip.takes,
            "duration_s": clip.duration_s,
            "bone_count": clip.bone_names.len(),
            "channels": clip.channels.len(),
            "matched_bones": rt.matched.len(),
            "matched": rt.matched.iter().map(|(a, b, _)| json!({ "clip_bone": a, "joint": b })).collect::<Vec<_>>(),
            "unmatched_clip_bones": rt.unmatched_clip,
            "unmatched_rig_joints": rt.unmatched_target,
            "root_motion_bone": rt.root_motion,
            "root_motion_scale": round3(rt.scale)
        });
        frame_locals = rt.frame_locals;
    } else {
        let animated = pick_quad_roles(&joint_names);
        if !animated.is_empty() {
            // Built-in quadruped walk: 4-beat lateral gait, 1.2 s loop, in place.
            duration_s = POSE_COUNT as f32 * POSE_HOLD_S;
            anim_desc = "built-in in-place quadruped walk: 4-beat lateral sequence (hind-left, front-left, hind-right, front-right), knee/hock flex during the forward swing, spine sway, head bob, tail sway".to_string();
            animated_quad = animated.clone();
            embed_joints = animated.iter().map(|(k, _)| *k).collect();
            frame_times = (0..frames).map(|f| f as f32 * duration_s / frames as f32).collect();
            frame_poses = vec![None; frames];
            frame_locals = (0..frames).map(|f| {
                let u = f as f32 / frames as f32;
                let qs = quad_deltas(&animated, &joints, &rest_world, rot, u);
                let mut lt = rest_local.clone();
                for ((k, _), q) in animated.iter().zip(qs.iter()) {
                    let ji = joints[*k];
                    lt[ji] = rest_local[ji] * Mat4::from_quat(*q);
                }
                lt
            }).collect();
        } else {
            let animated = pick_roles(&joint_names, &depth, &joints);
            if animated.is_empty() {
                return Err("no animatable joints recognised in skin joint names".into());
            }
            // How far to lower the arms so the walk starts from a relaxed hang: T-pose rigs need ~75 deg,
            // A-pose rigs ~35 deg, and rigs whose arms already hang (chrono) ~0 deg.
            let arm_lower = {
                let arm_k = animated.iter().find(|(_, r)| matches!(r, Role::UpperArm(true))).map(|(k, _)| *k)
                    .or_else(|| animated.iter().find(|(_, r)| matches!(r, Role::UpperArm(_))).map(|(k, _)| *k));
                let mut lower = 72.0f32;
                if let Some(k) = arm_k {
                    let p_arm = rest_world[joints[k]].w_axis.truncate();
                    let side_l = joint_names[k].replace("mixamorig:", "").to_ascii_lowercase();
                    let want_left = side_l.contains("left") || side_l.contains("_l_") || side_l.ends_with("_l");
                    let distal = (0..joints.len()).find(|&j| {
                        let l = joint_names[j].replace("mixamorig:", "").to_ascii_lowercase();
                        let same_side = if want_left { l.contains("left") || l.contains("_l_") || l.ends_with("_l") } else { l.contains("right") || l.contains("_r_") || l.ends_with("_r") };
                        let finger = ["thumb", "index", "middle", "ring", "pinky", "finger", "metacarpal"].iter().any(|s| l.contains(s));
                        same_side && !finger && (l.contains("hand") || l.contains("wrist") || l.contains("forearm") || l.contains("lowerarm"))
                    });
                    if let Some(j) = distal {
                        let p_hand = rest_world[joints[j]].w_axis.truncate();
                        let v = p_hand - p_arm;
                        let len = v.length();
                        if len > 1e-3 {
                            let below = (-v.y / len).clamp(-1.0, 1.0).asin().to_degrees();
                            lower = ((90.0 - below) - 14.0).clamp(0.0, 80.0);
                        }
                    }
                }
                lower
            };
            arm_lower_deg = Some(arm_lower);
            animated_roles = animated.clone();
            embed_joints = animated.iter().map(|(k, _)| *k).collect();
            frame_times = (0..frames).map(|f| f as f32 * duration_s / frames as f32).collect();
            frame_poses = (0..frames).map(|f| { let (i0, i1, _) = phase_at(f, frames); Some((i0, i1)) }).collect();
            frame_locals = (0..frames).map(|f| {
                let (i0, i1, e) = phase_at(f, frames);
                let qs = deltas(&animated, &joints, &rest_world, rot, i0, i1, e, arm_lower);
                let mut lt = rest_local.clone();
                for ((k, _), q) in animated.iter().zip(qs.iter()) {
                    let ji = joints[*k];
                    lt[ji] = rest_local[ji] * Mat4::from_quat(*q);
                }
                lt
            }).collect();
        }
    }

    // Raw skinned primitives.
    let meshes = doc.get("meshes").and_then(Value::as_array).cloned().unwrap_or_default();
    let mut prims: Vec<RawPrim> = Vec::new();
    let mut unweighted = 0usize;
    let mut verts_total = 0usize;
    for nd in &nodes {
        if nd.get("mesh").is_none() || nd.get("skin").is_none() {
            continue;
        }
        let mi = nd["mesh"].as_u64().unwrap_or(0) as usize;
        let Some(mesh) = meshes.get(mi) else { continue };
        for (pi, prim) in mesh.get("primitives").and_then(Value::as_array).into_iter().flatten().enumerate() {
            if prim.get("mode").and_then(Value::as_u64).unwrap_or(4) != 4 {
                continue;
            }
            let attrs = prim.get("attributes");
            let (Some(pa), Some(ja), Some(wa)) = (
                attrs.and_then(|a| a.get("POSITION")).and_then(Value::as_u64),
                attrs.and_then(|a| a.get("JOINTS_0")).and_then(Value::as_u64),
                attrs.and_then(|a| a.get("WEIGHTS_0")).and_then(Value::as_u64),
            ) else {
                return Err(format!("mesh {mi} primitive {pi} is skinned but lacks JOINTS_0/WEIGHTS_0"));
            };
            let pd = read_accessor(&doc, &glb.bin, pa as usize)?;
            let jd = read_accessor(&doc, &glb.bin, ja as usize)?;
            let wd = read_accessor(&doc, &glb.bin, wa as usize)?;
            let n = pd.count;
            let pos: Vec<Vec3> = (0..n).map(|i| pd.get3(i)).collect();
            let nrm = match attrs.and_then(|a| a.get("NORMAL")).and_then(Value::as_u64) {
                Some(idx) => {
                    let nd = read_accessor(&doc, &glb.bin, idx as usize)?;
                    if nd.components == 3 { Some((0..n).map(|i| nd.get3(i)).collect()) } else { None }
                }
                None => None,
            };
            let mut jj = Vec::with_capacity(n);
            let mut ww = Vec::with_capacity(n);
            for i in 0..n {
                let mut j4 = [0u32; 4];
                let mut w4 = [0.0f32; 4];
                for k in 0..4 {
                    j4[k] = jd.values[i * 4 + k].round().max(0.0) as u32;
                    w4[k] = wd.values[i * 4 + k];
                }
                if w4.iter().sum::<f32>() < 1e-6 {
                    unweighted += 1;
                }
                jj.push(j4);
                ww.push(w4);
            }
            verts_total += n;
            let indices = match prim.get("indices").and_then(Value::as_u64) {
                Some(idx) => {
                    let ir = read_accessor(&doc, &glb.bin, idx as usize)?;
                    (0..ir.count).map(|i| ir.get_u32(i)).collect()
                }
                None => (0..n as u32).collect(),
            };
            prims.push(RawPrim { mesh_index: mi, primitive_index: pi, pos, nrm, joints: jj, weights: ww, indices });
        }
    }
    if prims.is_empty() {
        return Err("no skinned triangle primitives found".into());
    }

    // Rest-pose world positions (same LBS rule as glb::extract_geometry) and normalization.
    let rest_mat: Vec<Mat4> = (0..joints.len()).map(|k| rest_world[joints[k]] * ibm[k]).collect();
    let skin_vertex = |p: Vec3, j4: &[u32; 4], w4: &[f32; 4], mats: &[Mat4]| -> Vec3 {
        let mut out = Vec3::ZERO;
        for k in 0..4 {
            if w4[k].abs() > 1e-8 {
                if let Some(m) = mats.get(j4[k] as usize) {
                    out += m.transform_point3(p) * w4[k];
                }
            }
        }
        out
    };
    let rest_geo: Vec<PrimitiveGeometry> = prims.iter().map(|pr| {
        let positions = (0..pr.pos.len()).map(|v| rot.transform_point3(skin_vertex(pr.pos[v], &pr.joints[v], &pr.weights[v], &rest_mat))).collect();
        PrimitiveGeometry { mesh_index: pr.mesh_index, primitive_index: pr.primitive_index, positions, normals: None, indices: pr.indices.clone() }
    }).collect();
    let (norm, _inv, _aabb) = normalization(&rest_geo);
    let rest_norm: Vec<Vec<Vec3>> = rest_geo.iter().map(|g| g.positions.iter().map(|p| norm.transform_point3(*p)).collect()).collect();

    // Builds one animation frame (posed, normalized, yaw-corrected geometry + deformation metrics).
    let build_frame = |frame: usize, with_geoms: bool| -> FrameOut {
        let local_t = frame_locals[frame].clone();
        let mut world_t = vec![Mat4::IDENTITY; n_nodes];
        for &i in &order {
            world_t[i] = match parent[i] {
                Some(p) => world_t[p] * local_t[i],
                None => local_t[i],
            };
        }
        let skin_mats: Vec<Mat4> = (0..joints.len()).map(|k| world_t[joints[k]] * ibm[k]).collect();
        let inv_t: Vec<Mat4> = if with_geoms { skin_mats.iter().map(|m| m.inverse().transpose()).collect() } else { Vec::new() };
        let mut max_stretch = 0.0f32;
        let mut min_stretch = f32::INFINITY;
        let mut max_elong = 0.0f32;
        let mut edges = 0usize;
        let mut gt2 = 0usize;
        let mut gt3 = 0usize;
        let mut moved = 0usize;
        let mut mn = Vec3::splat(f32::INFINITY);
        let mut mx = Vec3::splat(f32::NEG_INFINITY);
        let mut worst: Option<(f32, Vec3, [[(usize, f32); 4]; 2], [Vec3; 2], [Vec3; 2])> = None;
        let mut geoms = Vec::with_capacity(if with_geoms { prims.len() } else { 0 });
        for (pi, pr) in prims.iter().enumerate() {
            let n = pr.pos.len();
            let mut positions = Vec::with_capacity(n);
            let mut normals = if with_geoms && pr.nrm.is_some() { Some(Vec::with_capacity(n)) } else { None };
            for v in 0..n {
                let world = skin_vertex(pr.pos[v], &pr.joints[v], &pr.weights[v], &skin_mats);
                let pn = norm.transform_point3(rot.transform_point3(world));
                mn = mn.min(pn);
                mx = mx.max(pn);
                if pn.distance_squared(rest_norm[pi][v]) > 1e-8 {
                    moved += 1;
                }
                positions.push(pn);
                if let (Some(out_n), Some(src_n)) = (normals.as_mut(), pr.nrm.as_ref()) {
                    let mut nn = Vec3::ZERO;
                    for k in 0..4 {
                        if pr.weights[v][k].abs() > 1e-8 {
                            if let Some(m) = inv_t.get(pr.joints[v][k] as usize) {
                                nn += rot.transform_vector3(m.transform_vector3(src_n[v])) * pr.weights[v][k];
                            }
                        }
                    }
                    out_n.push(nn.normalize_or_zero());
                }
            }
            let rest = &rest_norm[pi];
            for tri in pr.indices.chunks_exact(3) {
                let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                if a >= n || b >= n || c >= n { continue; }
                for (u, w) in [(a, b), (b, c), (c, a)] {
                    let rl = rest[u].distance(rest[w]);
                    // Ignore sub-4 mm micro edges (needle triangles) whose ratios are meaningless.
                    if rl < 0.004 { continue; }
                    let pl = positions[u].distance(positions[w]);
                    let ratio = pl / rl;
                    edges += 1;
                    max_stretch = max_stretch.max(ratio);
                    min_stretch = min_stretch.min(ratio);
                    max_elong = max_elong.max(pl - rl);
                    if ratio > 2.0 { gt2 += 1; }
                    if ratio > 3.0 { gt3 += 1; }
                    if worst.as_ref().map(|w| ratio > w.0).unwrap_or(true) {
                        let inf = |v: usize| -> [(usize, f32); 4] {
                            std::array::from_fn(|k| (pr.joints[v][k] as usize, pr.weights[v][k]))
                        };
                        worst = Some((ratio, (rest[u] + rest[w]) * 0.5, [inf(u), inf(w)], [rest[u], rest[w]], [positions[u], positions[w]]));
                    }
                }
            }
            if with_geoms {
                geoms.push(PrimitiveGeometry { mesh_index: pr.mesh_index, primitive_index: pr.primitive_index, positions, normals, indices: pr.indices.clone() });
            }
        }
        FrameOut { geoms, max_stretch, min_stretch, max_elong, edges, gt2, gt3, moved, aabb: if mn.is_finite() { Some(Aabb { min: mn, max: mx }) } else { None }, worst }
    };

    // Pass 1: metrics + union bounds over all frames.
    let mut per_frame = Vec::with_capacity(frames);
    let mut union: Option<Aabb> = None;
    for f in 0..frames {
        let fo = build_frame(f, false);
        if let Some(b) = fo.aabb {
            union = Some(match union {
                Some(u) => Aabb { min: u.min.min(b.min), max: u.max.max(b.max) },
                None => b,
            });
        }
        let worst_json = match fo.worst {
            Some((ratio, mid, inf, ra, pa)) => {
                let side = |arr: &[(usize, f32); 4]| -> Vec<Value> {
                    arr.iter().filter(|(_, w)| *w > 1e-4)
                        .map(|(j, w)| json!({ "joint": joint_names.get(*j).cloned().unwrap_or_default(), "weight": round3(*w) }))
                        .collect()
                };
                json!({
                    "stretch": round3(ratio), "at_rest_position": mid.to_array(),
                    "rest_a": ra[0].to_array(), "rest_b": ra[1].to_array(),
                    "posed_a": pa[0].to_array(), "posed_b": pa[1].to_array(),
                    "vertex_a": side(&inf[0]), "vertex_b": side(&inf[1])
                })
            }
            None => Value::Null,
        };
        let mut frj = json!({
            "frame": f,
            "max_edge_stretch": round3(fo.max_stretch), "min_edge_stretch": round3(fo.min_stretch),
            "max_elongation_m": round4(fo.max_elong),
            "edges_gt_2x": fo.gt2, "edges_gt_3x": fo.gt3, "edges": fo.edges,
            "vertices_moved_pct": round2(if verts_total > 0 { 100.0 * fo.moved as f32 / verts_total as f32 } else { 0.0 }),
            "worst_edge": worst_json
        });
        match frame_poses[f] {
            Some((i0, i1)) => {
                frj["pose_from"] = json!(i0);
                frj["pose_to"] = json!(i1);
            }
            None => {
                frj["time_s"] = json!(round3(frame_times[f]));
            }
        }
        per_frame.push(frj);
    }
    let ub = union.ok_or("no posed vertices")?;
    let pad = ub.size() * 0.04 + Vec3::splat(0.02);
    let view_box = Aabb { min: ub.min - pad, max: ub.max + pad };
    let view = match view { "front" | "side" | "top" | "q34" => view, _ => "q34" };
    let (cam, w, h) = view_camera(view, &view_box, width, height, 0.1);
    let opts = RenderOptions { width, height, grid: false, mesh_alpha: 255, ..RenderOptions::default() };

    // Pass 2: render frames + compose contact sheet.
    let mut rasters: Vec<image::RgbaImage> = Vec::with_capacity(frames);
    for f in 0..frames {
        let fo = build_frame(f, true);
        let mut fb = Framebuffer::new(w, h, opts.bg);
        render_mesh(&mut fb, &fo.geoms, Mat4::IDENTITY, &cam, &opts);
        let img = image::RgbaImage::from_raw(w, h, fb.color).ok_or("framebuffer size mismatch")?;
        let path = out_dir.join(format!("frame_{:03}.png", f));
        img.save(&path).map_err(|e| format!("cannot save {}: {e}", path.display()))?;
        rasters.push(img);
    }
    let cols = cols.max(1) as usize;
    let rows = (frames + cols - 1) / cols;
    let gap: u32 = 8;
    let sw = cols as u32 * w + (cols as u32 - 1) * gap;
    let sh = rows as u32 * h + (rows as u32 - 1) * gap;
    let mut sheet = image::RgbaImage::from_pixel(sw, sh, image::Rgba([22, 26, 34, 255]));
    for (i, img) in rasters.iter().enumerate() {
        let cx = (i % cols) as i64 * (w as i64 + gap as i64);
        let cy = (i / cols) as i64 * (h as i64 + gap as i64);
        image::imageops::overlay(&mut sheet, img, cx, cy);
    }
    let sheet_name = "contact_sheet.png";
    sheet.save(out_dir.join(sheet_name)).map_err(|e| format!("cannot save contact sheet: {e}"))?;

    // Optional: embed the clip as a glTF animation in a copy of the GLB.
    let mut embedded = Value::Null;
    if let Some(embed_path) = embed {
        let t_bytes: Vec<u8> = frame_times.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut channels: Vec<Value> = Vec::new();
        let mut samplers: Vec<Value> = Vec::new();
        let mut embedded_joints: Vec<String> = Vec::new();
        let mut input_acc: Option<usize> = None;
        let anim_name_embed = anim_name.clone();
        for &k in &embed_joints {
            let ji = joints[k];
            let nd = &nodes[ji];
            if nd.get("matrix").is_some() {
                continue; // rotation channels require TRS nodes
            }
            let mut out: Vec<f32> = Vec::with_capacity(frames * 4);
            for f in 0..frames {
                let (_, q, _) = frame_locals[f][ji].to_scale_rotation_translation();
                let q = q.normalize();
                out.extend_from_slice(&[q.x, q.y, q.z, q.w]);
            }
            let in_acc = *input_acc.get_or_insert_with(|| {
                append_accessor(&mut glb.doc, &mut glb.bin, &t_bytes, 5126, frames, "SCALAR", None, Some((vec![0.0], vec![duration_s])))
            });
            let out_acc = append_f32_accessor(&mut glb.doc, &mut glb.bin, &out, 4, None);
            let si = samplers.len();
            samplers.push(json!({ "input": in_acc, "output": out_acc, "interpolation": "LINEAR" }));
            channels.push(json!({ "sampler": si, "target": { "node": ji, "path": "rotation" } }));
            embedded_joints.push(joint_names[k].clone());
        }
        // Hips root translation channel (FBX clips carry root motion)
        if let Some(hk) = hips_translation {
            let ji = joints[hk];
            if nodes[ji].get("matrix").is_none() {
                let mut out: Vec<f32> = Vec::with_capacity(frames * 3);
                for f in 0..frames {
                    let t = frame_locals[f][ji].w_axis.truncate();
                    out.extend_from_slice(&[t.x, t.y, t.z]);
                }
                let in_acc = *input_acc.get_or_insert_with(|| {
                    append_accessor(&mut glb.doc, &mut glb.bin, &t_bytes, 5126, frames, "SCALAR", None, Some((vec![0.0], vec![duration_s])))
                });
                let out_acc = append_f32_accessor(&mut glb.doc, &mut glb.bin, &out, 3, None);
                let si = samplers.len();
                samplers.push(json!({ "input": in_acc, "output": out_acc, "interpolation": "LINEAR" }));
                channels.push(json!({ "sampler": si, "target": { "node": ji, "path": "translation" } }));
                embedded_joints.push(format!("{}:translation", joint_names[hk]));
            }
        }
        if let Some(bufs) = glb.doc["buffers"].as_array_mut() {
            if let Some(b) = bufs.first_mut() {
                b["byteLength"] = json!(glb.bin.len());
            }
        }
        if !glb.doc.get("animations").map(|a| a.is_array()).unwrap_or(false) {
            glb.doc["animations"] = json!([]);
        }
        let anim = json!({ "name": anim_name_embed, "channels": channels, "samplers": samplers });
        glb.doc["animations"].as_array_mut().unwrap().push(anim);
        write_glb(embed_path, &glb.doc, &glb.bin)?;
        embedded = json!({ "path": embed_path, "animation": anim_name, "duration_s": duration_s, "channels": channels.len(), "joints": embedded_joints });
    }

    // Optional: encode an MP4 video (H.264 all-I_PCM, self-contained).
    let fps = frames as f32 / duration_s;
    let mut video_json = Value::Null;
    if let Some(mp4_path) = mp4 {
        let (mw, mh, bytes) = video::write_mp4(mp4_path, &rasters, fps)?;
        video_json = json!({
            "mp4": mp4_path, "codec": "h264 (Constrained Baseline, all-I_PCM macroblocks)",
            "width": mw, "height": mh, "fps": round2(fps), "frame_count": frames,
            "duration_s": duration_s, "bytes": bytes
        });
    }

    // Quadruped paw ground-contact metrics (normalized/yaw space, ground plane at y = 0).
    let mut quadruped_json = Value::Null;
    if kind == "quadruped" {
        let mut paws: Vec<(usize, &'static str)> = Vec::new();
        // Track the most distal paw joint (toe if present, else paw/foot) so lifts of the paw are
        // measured at the toes rather than at the wrist/hock.
        for (limb, suffixes) in [
            ("front_left", ["l:f:toe", "l:f:paw"]), ("front_right", ["r:f:toe", "r:f:paw"]),
            ("hind_left", ["l:h:toe", "l:h:foot"]), ("hind_right", ["r:h:toe", "r:h:foot"]),
        ] {
            for suf in suffixes {
                if let Some(k) = joint_names.iter().position(|n| canon_bone_quadruped(n).map(|x| x == suf).unwrap_or(false)) {
                    paws.push((k, limb));
                    break;
                }
            }
        }
        if !paws.is_empty() {
            // per-frame joint world positions in normalized space
            let mut pos: Vec<Vec<Vec3>> = Vec::with_capacity(frames);
            for f in 0..frames {
                let local_t = &frame_locals[f];
                let mut world_t = vec![Mat4::IDENTITY; n_nodes];
                for &i in &order {
                    world_t[i] = match parent[i] { Some(p) => world_t[p] * local_t[i], None => local_t[i] };
                }
                pos.push(joints.iter().map(|&j| norm.transform_point3(rot.transform_point3(world_t[j].w_axis.truncate()))).collect());
            }
            let h = 2.0f32; // normalized character height
            let contact_band = 0.02 * h;
            let hips_k = joint_names.iter().position(|n| canon_bone_quadruped(n).map(|x| x == "hips").unwrap_or(false));
            let mut paw_json = Vec::new();
            let mut max_drop = 0.0f32;
            for (k, limb) in &paws {
                let rest_y = norm.transform_point3(rot.transform_point3(rest_world[joints[*k]].w_axis.truncate())).y;
                let (mut min_y, mut max_y) = (f32::INFINITY, f32::NEG_INFINITY);
                let (mut contact, mut drop, mut lift) = (0usize, 0.0f32, 0.0f32);
                let (mut slide_world, mut slide_body) = (0.0f32, 0.0f32);
                let mut sliding = false;
                let mut prev: Option<(Vec3, Vec3)> = None; // (world xz, hips-relative xz)
                for f in 0..frames {
                    let p = pos[f][*k];
                    min_y = min_y.min(p.y);
                    max_y = max_y.max(p.y);
                    drop = drop.max(rest_y - p.y);
                    lift = lift.max(p.y - rest_y);
                    let hips_off = hips_k.map(|hk| Vec3::new(pos[f][hk].x, 0.0, pos[f][hk].z)).unwrap_or(Vec3::ZERO);
                    let pw = Vec3::new(p.x, 0.0, p.z);
                    let pb = pw - hips_off;
                    if p.y <= rest_y + contact_band {
                        contact += 1;
                        if sliding {
                            if let Some((qw, qb)) = prev {
                                slide_world += (pw - qw).length();
                                slide_body += (pb - qb).length();
                            }
                        }
                    }
                    sliding = p.y <= rest_y + contact_band;
                    prev = Some((pw, pb));
                }
                max_drop = max_drop.max(drop.max(0.0));
                paw_json.push(json!({
                    "joint": joint_names[*k], "limb": limb,
                    "rest_height_m": round4(rest_y), "min_height_m": round4(min_y), "max_height_m": round4(max_y),
                    "max_drop_below_rest_m": round4(drop.max(0.0)), "max_lift_m": round4(lift.max(0.0)),
                    "contact_frames": contact,
                    "stance_slide_world_m": round4(slide_world), "stance_slide_body_m": round4(slide_body)
                }));
            }
            quadruped_json = json!({
                "gait": if has_clip { "clip" } else { "builtin_walk" },
                "paw_count": paw_json.len(),
                "max_drop_below_rest_m": round4(max_drop),
                "contact_band_m": round4(contact_band),
                "paws": paw_json,
                "note": "normalized character space (height 2.0, ground y=0); max_drop_below_rest_m = how far a paw goes below its rest-pose height (ground penetration); stance_slide_world_m = horizontal travel while in contact; stance_slide_body_m = travel relative to the hips"
            });
        }
    }

    // Aggregate metrics.
    let max_es = per_frame.iter().filter_map(|f| f.get("max_edge_stretch").and_then(Value::as_f64)).fold(0.0f64, f64::max);
    let min_es = per_frame.iter().filter_map(|f| f.get("min_edge_stretch").and_then(Value::as_f64)).fold(f64::INFINITY, f64::min);
    let max_elong = per_frame.iter().filter_map(|f| f.get("max_elongation_m").and_then(Value::as_f64)).fold(0.0f64, f64::max);
    let edges_total = per_frame.first().and_then(|f| f.get("edges")).and_then(Value::as_u64).unwrap_or(0) as f64;
    let gt3_total: f64 = per_frame.iter().filter_map(|f| f.get("edges_gt_3x").and_then(Value::as_f64)).sum();
    let gt2_total: f64 = per_frame.iter().filter_map(|f| f.get("edges_gt_2x").and_then(Value::as_f64)).sum();
    let gt2_pct = if edges_total > 0.0 { 100.0 * gt2_total / (edges_total * frames as f64) } else { 0.0 };
    let gt3_pct = if edges_total > 0.0 { 100.0 * gt3_total / (edges_total * frames as f64) } else { 0.0 };
    let gate = fail_on_stretch.map(|thr| {
        let passed = gt3_pct <= thr as f64;
        json!({ "fail_on_stretch_pct": thr, "edges_gt_3x_pct": round4(gt3_pct as f32), "passed": passed })
    });
    let gate_ok = gate.as_ref().and_then(|g| g.get("passed")).and_then(Value::as_bool).unwrap_or(true);
    let verdict = if unweighted == 0 && max_es < 3.0 {
        "ok: bounded edge stretch, no torn or left-behind vertices"
    } else if unweighted > 0 {
        "CHECK: unweighted vertices would stay behind at the origin - inspect contact sheet"
    } else {
        "CHECK: high edge stretch (>3x) - inspect contact sheet for weight bleed / detached parts"
    };
    let anim_joints: Vec<Value> = if !animated_quad.is_empty() {
        animated_quad.iter().map(|(k, role)| json!({
            "joint": joint_names[*k], "role": role.kind(), "side": role.side()
        })).collect()
    } else {
        animated_roles.iter().map(|(k, role)| json!({
            "joint": joint_names[*k], "role": role.kind(),
            "side": if matches!(role, Role::Spine | Role::Head) { "center" } else if role.left() { "left" } else { "right" }
        })).collect()
    };
    let mut result = json!({
        "ok": gate_ok,
        "kind": kind,
        "input": input.to_string_lossy(),
        "out": out_dir,
        "animation": anim_name,
        "description": anim_desc,
        "duration_s": duration_s,
        "pose_count": if has_clip || !animated_quad.is_empty() { Value::Null } else { json!(POSE_COUNT) },
        "frames": frames,
        "fps": round2(fps),
        "view": view,
        "camera": cam.meta(w, h),
        "animated_joints": anim_joints,
        "metrics": {
            "max_edge_stretch": round3(max_es as f32),
            "min_edge_stretch": if min_es.is_finite() { round3(min_es as f32) } else { 0.0 },
            "max_elongation_m": round4(max_elong as f32),
            "edges_per_frame": edges_total,
            "edges_gt_2x_pct": round4(gt2_pct as f32),
            "edges_gt_3x_pct": round4(gt3_pct as f32),
            "unweighted_vertices": unweighted,
            "vertices": verts_total,
            "verdict": verdict
        },
        "per_frame": per_frame,
        "contact_sheet": out_dir.join(sheet_name),
        "frames_dir": out_dir,
        "video": video_json,
        "embedded": embedded,
        "timings_s": { "animate": (Instant::now() - t0).as_secs_f64() },
    });
    if let Some(al) = arm_lower_deg {
        result["arm_lower_deg"] = json!(round2(al));
    }
    if let Some(g) = &gate {
        result["gate"] = g.clone();
    }
    if !fbx_info.is_null() {
        result["fbx"] = fbx_info;
    }
    if !glb_info.is_null() {
        result["glb"] = glb_info;
    }
    if !quadruped_json.is_null() {
        result["quadruped"] = quadruped_json;
    }
    Ok(result)
}

fn round2(v: f32) -> f64 { ((v as f64) * 100.0).round() / 100.0 }
fn round3(v: f32) -> f64 { ((v as f64) * 1000.0).round() / 1000.0 }
fn round4(v: f32) -> f64 { ((v as f64) * 10000.0).round() / 10000.0 }

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(name: &str) -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("tools").join("quad_fixtures").join(name)
    }

    #[test]
    fn quadruped_canon_maps_template_quaternius_and_fox_names() {
        let cases: &[(&str, Option<&str>)] = &[
            // quadruped_33 template names
            ("Hips", Some("hips")), ("Spine", Some("chain:spine")), ("Spine1", Some("chain:spine")), ("Chest", Some("chain:spine")),
            ("Neck", Some("chain:neck")), ("Head", Some("head")), ("HeadTop_End", Some("headtopend")),
            ("FrontShoulder.L", Some("l:f:shoulder")), ("FrontUpperArm.L", Some("l:f:upper")), ("FrontLowerArm.L", Some("l:f:lower")),
            ("FrontPaw.L", Some("l:f:paw")), ("FrontToe.L", Some("l:f:toe")), ("FrontToe.L_end", None),
            ("HindUpperLeg.L", Some("l:h:upper")), ("HindLowerLeg.L", Some("l:h:lower")), ("HindFoot.L", Some("l:h:foot")), ("HindToe.L", Some("l:h:toe")),
            ("Ear2.R", Some("chain:ear:r")), ("Tail4", Some("chain:tail")),
            // Quaternius names: Back = pelvis, BackLeg = thigh, BackUpperLeg = shin, BackLowerLeg = hock/paw
            ("Back", Some("hips")), ("Body", None), ("Torso", Some("chain:spine")), ("Torso3", Some("chain:spine")),
            ("Neck1", Some("chain:neck")), ("Head_end", Some("headtopend")),
            ("FrontShoulder.L", Some("l:f:shoulder")), ("FrontUpperLeg.L", Some("l:f:upper")), ("FrontLowerLeg.L", Some("l:f:lower")), ("FrontLowerLeg.L_end", None),
            ("BackShoulder.L", None), ("BackLeg.L", Some("l:h:upper")), ("BackUpperLeg.L", Some("l:h:lower")), ("BackLowerLeg.L", Some("l:h:foot")), ("BackLowerLeg.R_end", None),
            ("Ear1.L", Some("chain:ear:l")), ("Tail6", Some("chain:tail")),
            // Khronos Fox names
            ("b_Root_00", None), ("_rootJoint", None), ("b_Hip_01", Some("hips")), ("b_Spine01_02", Some("chain:spine")), ("b_Spine02_03", Some("chain:spine")),
            ("b_Neck_04", Some("chain:neck")), ("b_Head_05", Some("head")),
            ("b_LeftUpperArm_09", Some("l:f:upper")), ("b_LeftForeArm_010", Some("l:f:lower")), ("b_LeftHand_011", Some("l:f:paw")),
            ("b_RightUpperArm_06", Some("r:f:upper")), ("b_RightForeArm_07", Some("r:f:lower")), ("b_RightHand_08", Some("r:f:paw")),
            ("b_LeftLeg01_015", Some("l:h:upper")), ("b_LeftLeg02_016", Some("l:h:lower")), ("b_LeftFoot01_017", Some("l:h:foot")), ("b_LeftFoot02_018", Some("l:h:toe")),
            ("b_RightFoot02_022", Some("r:h:toe")), ("b_Tail01_012", Some("chain:tail")), ("b_Tail03_014", Some("chain:tail")),
        ];
        for (name, want) in cases {
            assert_eq!(canon_bone_quadruped(name).as_deref(), *want, "canon_bone_quadruped({name:?})");
        }
    }

    #[test]
    fn quadruped_detection_does_not_flag_humanoid_rigs() {
        let hum: Vec<String> = ["mixamorig:Hips", "mixamorig:Spine", "mixamorig:LeftUpLeg", "mixamorig:LeftLeg", "mixamorig:LeftFoot",
            "mixamorig:LeftToeBase", "mixamorig:LeftForeArm", "mixamorig:LeftHand", "LeftShoulder_012", "lowerarm01_L_014", "wrist_L_016"]
            .iter().map(|s| s.to_string()).collect();
        assert!(!is_quadruped_rig(&hum));
        let quad: Vec<String> = ["Hips", "Spine", "FrontUpperArm.L", "FrontLowerArm.L", "FrontPaw.L", "HindUpperLeg.L", "HindLowerLeg.L", "HindFoot.L", "HindToe.L", "Tail1"]
            .iter().map(|s| s.to_string()).collect();
        assert!(is_quadruped_rig(&quad));
        // canonical humanoid mapping must stay intact
        assert_eq!(canon_bone("mixamorig:LeftForeArm").as_deref(), Some("l:forearm"));
        assert_eq!(canon_bone("mixamorig:LeftHand").as_deref(), Some("l:hand"));
    }

    #[test]
    fn gltf_clip_loader_reads_khronos_fox_and_quaternius_takes() {
        let p = fixture("khronos_fox.glb");
        let err = load_gltf_clip(&p, None).err().expect("multi-clip GLB needs --clip");
        assert!(err.contains("Walk") && err.contains("Run") && err.contains("Survey"), "err: {err}");
        let c = load_gltf_clip(&p, Some("walk")).expect("Walk clip");
        assert!((c.duration_s - 0.708).abs() < 0.02, "duration {}", c.duration_s);
        assert_eq!(c.takes, vec!["Survey".to_string(), "Walk".to_string(), "Run".to_string()]);
        assert!(c.world_at(0.1).iter().flat_map(|m| m.to_cols_array()).all(|v| v.is_finite()));
        let bad = load_gltf_clip(&p, Some("Nope")).err().expect("unknown clip must fail");
        assert!(bad.contains("available clips"), "{bad}");
        // Quaternius takes are named AnimalArmature|<Clip>; the short clip name matches.
        let q = load_gltf_clip(&fixture("quaternius_fox.glb"), Some("Gallop")).expect("Gallop");
        assert_eq!(q.name, "AnimalArmature|Gallop");
        assert_eq!(q.takes.len(), 12);
    }
}
