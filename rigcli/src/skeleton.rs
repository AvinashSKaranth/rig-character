//! Skeleton templates, strict rig JSON schema, partial patch merging,
//! anatomical constraint checks, and named ROI bounding boxes.

use glam::Vec3;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Template {
    pub name: String,
    #[serde(default)]
    pub description: String,
    /// "humanoid" (default) or "quadruped". Selects the clip-retarget canonical bone table and
    /// the built-in procedural animation (walk cycle vs quadruped gait).
    #[serde(default = "default_kind")]
    pub kind: String,
    pub root: String,
    #[serde(default)]
    pub joint_count: usize,
    /// ROI clusters run by `verify` when `--roi` is not given (humanoids: left_hand,right_hand).
    #[serde(default)]
    pub default_rois: Vec<String>,
    /// Bone-length plausibility gate `[low_mult, low_slack, high_mult, high_slack]` used by
    /// check_rig / verify-rig. `None` = humanoid gate (high = expected*1.6 + 0.01,
    /// low = expected*0.45 - 0.01). Quadrupeds vary far more between species/breeds, so their
    /// templates widen it (e.g. `[0.25, 0.02, 3.5, 0.05]`).
    #[serde(default)]
    pub length_gate: Option<[f32; 4]>,
    #[serde(default)]
    pub symmetry_pairs: Vec<[String; 2]>,
    pub joints: Vec<TemplateJoint>,
}

fn default_kind() -> String { "humanoid".into() }

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TemplateJoint {
    pub name: String,
    pub parent: Option<String>,
    #[serde(default)]
    pub children: Vec<String>,
    #[serde(default)]
    pub chain: String,
    #[serde(default)]
    pub group: String,
    #[serde(default)]
    pub length_ratio: f32,
    #[serde(default)]
    pub reference_position: [f32; 3],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Rig {
    #[serde(default = "default_template")]
    pub template: String,
    #[serde(default = "default_units")]
    pub units: String,
    #[serde(default = "default_space")]
    pub space: String,
    pub joints: Vec<RigJoint>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RigJoint {
    pub name: String,
    pub position: [f32; 3],
    #[serde(default)]
    pub tail: Option<[f32; 3]>,
    #[serde(default)]
    pub direction: Option<[f32; 3]>,
    #[serde(default)]
    pub roll: Option<f32>,
    #[serde(default)]
    pub confidence: Option<f32>,
}

fn default_template() -> String { "mixamo_69".into() }
fn default_units() -> String { "meters".into() }
fn default_space() -> String { "normalized".into() }

impl Rig {
    pub fn map(&self) -> BTreeMap<String, &RigJoint> {
        self.joints.iter().map(|j| (j.name.clone(), j)).collect()
    }
    pub fn position(&self, name: &str) -> Option<Vec3> {
        self.joints.iter().find(|j| j.name == name).map(|j| Vec3::from_array(j.position))
    }
}

impl Template {
    pub fn map(&self) -> BTreeMap<String, &TemplateJoint> {
        self.joints.iter().map(|j| (j.name.clone(), j)).collect()
    }
    pub fn get(&self, name: &str) -> Option<&TemplateJoint> {
        self.joints.iter().find(|j| j.name == name)
    }
}

pub fn find_template(name: &str) -> Result<PathBuf, String> {
    let p = Path::new(name);
    if p.exists() {
        return Ok(p.to_path_buf());
    }
    let candidates = [
        PathBuf::from(name),
        PathBuf::from("templates").join(format!("{name}.json")),
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("templates").join(format!("{name}.json")),
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("templates").join(name),
    ];
    for c in candidates {
        if c.is_file() {
            return Ok(c);
        }
    }
    Err(format!("template '{name}' not found (searched templates/)"))
}

pub fn load_template(name: &str) -> Result<Template, String> {
    let text = match find_template(name) {
        Ok(path) => fs::read_to_string(&path).map_err(|e| format!("cannot read {}: {e}", path.display()))?,
        Err(_) => match name {
            "mixamo_65" => include_str!("../templates/mixamo_65.json").to_string(),
            "mixamo_69" => include_str!("../templates/mixamo_69.json").to_string(),
            "quadruped_33" => include_str!("../templates/quadruped_33.json").to_string(),
            _ => return Err(format!("template '{name}' not found (searched templates/ and embedded templates)")),
        },
    };
    let tpl: Template = serde_json::from_str(&text).map_err(|e| format!("invalid template '{name}': {e}"))?;
    let problems = template_problems(&tpl);
    if !problems.is_empty() {
        return Err(format!("template '{}' has {} structural problem(s): {}", tpl.name, problems.len(), problems.join("; ")));
    }
    Ok(tpl)
}

/// Structural contract every skeleton template must satisfy. These are the exact failure modes
/// that produce "rigged but broken" characters:
///  - duplicate joint names, missing parents/children, child->parent backlink mismatch
///  - not exactly one root, unreachable joints, cycles
///  - Neck / Head disconnected (Head not a descendant of a Neck joint, e.g. the old mixamo_65
///    bug where Neck had no children and Head was a second root -> neck/collar weights split
///    between Head and Spine2 and tore when the head moved)
///  - Head not under the spine chain; Left/Right symmetry pairs missing their partner
pub fn template_problems(tpl: &Template) -> Vec<String> {
    let mut problems = Vec::new();
    let mut by: BTreeMap<&str, &TemplateJoint> = BTreeMap::new();
    for j in &tpl.joints {
        if by.insert(j.name.as_str(), j).is_some() {
            problems.push(format!("duplicate joint name '{}'", j.name));
        }
    }
    // Lower-case name without "mixamorig:"; keeps `.`/`-` so side tags survive.
    let plain = |n: &str| -> String { n.replace("mixamorig:", "").to_ascii_lowercase() };
    // Side marker + stem (`FrontUpperArm.L` -> (l, "frontupperarm"), `LeftHand_011` -> (l, "hand"),
    // `mixamorig:LeftUpLeg` -> (l, "upleg"), `Hips` -> (None, "hips")).
    let split_side = |n: &str| -> (Option<char>, String) {
        let mut l = plain(n);
        let mut side = None;
        if let Some(r) = l.strip_prefix("left") { side = Some('l'); l = r.to_string(); }
        else if let Some(r) = l.strip_prefix("right") { side = Some('r'); l = r.to_string(); }
        for (suf, s) in [(".l", 'l'), (".r", 'r'), ("_l", 'l'), ("_r", 'r'), ("-l", 'l'), ("-r", 'r')] {
            if side.is_none() && l.ends_with(suf) && l.len() > suf.len() {
                side = Some(s);
                l.truncate(l.len() - suf.len());
                break;
            }
        }
        let stem = l.trim_end_matches(|c: char| c.is_ascii_digit() || c == '_' || c == '-' || c == '.').to_string();
        (side, stem)
    };
    let mut roots: Vec<&str> = Vec::new();
    for j in &tpl.joints {
        match &j.parent {
            None => roots.push(&j.name),
            Some(p) => match by.get(p.as_str()) {
                None => problems.push(format!("joint '{}' references missing parent '{}'", j.name, p)),
                Some(pj) => {
                    if !pj.children.iter().any(|c| c == &j.name) {
                        problems.push(format!("joint '{}' has parent '{}' but is not listed in its children", j.name, p));
                    }
                }
            },
        }
        for c in &j.children {
            match by.get(c.as_str()) {
                None => problems.push(format!("joint '{}' lists missing child '{}'", j.name, c)),
                Some(cj) => {
                    if cj.parent.as_deref() != Some(j.name.as_str()) {
                        problems.push(format!("joint '{}' lists child '{}' whose parent is {:?}", j.name, c, cj.parent));
                    }
                }
            }
        }
    }
    if roots.len() != 1 {
        problems.push(format!("expected exactly 1 root joint, found {}: {:?}", roots.len(), roots));
    }
    // reachability + cycle detection
    let mut state: BTreeMap<&str, u8> = BTreeMap::new(); // 1 = in stack, 2 = done
    fn walk<'a>(n: &'a str, by: &BTreeMap<&'a str, &'a TemplateJoint>, state: &mut BTreeMap<&'a str, u8>, problems: &mut Vec<String>) {
        match state.get(n).copied().unwrap_or(0) {
            1 => { problems.push(format!("cycle in joint hierarchy through '{}'", n)); return; }
            2 => return,
            _ => {}
        }
        state.insert(n, 1);
        if let Some(j) = by.get(n) {
            for c in &j.children {
                if by.contains_key(c.as_str()) {
                    walk(c.as_str(), by, state, problems);
                }
            }
        }
        state.insert(n, 2);
    }
    for r in &roots {
        walk(r, &by, &mut state, &mut problems);
    }
    let unreachable: Vec<&str> = by.keys().copied().filter(|n| !state.contains_key(*n)).collect();
    if !unreachable.is_empty() {
        problems.push(format!("{} joint(s) unreachable from the root: {:?}", unreachable.len(), &unreachable[..unreachable.len().min(6)]));
    }
    // ancestor helper (stems of all ancestors)
    let ancestry = |name: &str| -> Vec<String> {
        let mut out = Vec::new();
        let mut cur = by.get(name).and_then(|j| j.parent.as_deref());
        let mut guard = 0;
        while let Some(p) = cur {
            out.push(split_side(p).1);
            guard += 1;
            if guard > 128 { break; }
            cur = by.get(p).and_then(|j| j.parent.as_deref());
        }
        out
    };
    let is_spine = |a: &str| a.starts_with("spine") || a.starts_with("chest") || a.starts_with("torso") || a == "back";
    let necks: Vec<&str> = by.keys().copied().filter(|n| split_side(n).1.starts_with("neck")).collect();
    let heads: Vec<&str> = by.keys().copied().filter(|n| split_side(n).1 == "head").collect();
    if !necks.is_empty() && !heads.is_empty() {
        for h in &heads {
            let anc = ancestry(h);
            if !anc.iter().any(|a| a.starts_with("neck")) {
                problems.push(format!("Head joint '{}' is not a descendant of any Neck joint ({} found) - neck/collar weights would split between Head and its grandparent", h, necks.len()));
            }
            if !anc.iter().any(|a| is_spine(a)) {
                problems.push(format!("Head joint '{}' is not under the spine chain", h));
            }
        }
    }
    // Symmetry: every Left (`Left…`, `_L`, `.L`, `-L`) joint needs a Right counterpart with the
    // same stem, and every explicit symmetry_pairs entry must exist.
    let (mut missing_l, mut missing_r) = (Vec::new(), Vec::new());
    for name in by.keys() {
        let (side, stem) = split_side(name);
        match side {
            Some('l') => {
                let ok = by.keys().any(|n| { let (s, st) = split_side(n); s == Some('r') && st == stem });
                if !ok { missing_l.push((stem, *name)); }
            }
            Some('r') => {
                let ok = by.keys().any(|n| { let (s, st) = split_side(n); s == Some('l') && st == stem });
                if !ok { missing_r.push((stem, *name)); }
            }
            _ => {}
        }
    }
    for (_, name) in &missing_l {
        problems.push(format!("symmetry pair missing: '{}' has no Right counterpart", name));
    }
    for (_, name) in &missing_r {
        problems.push(format!("symmetry pair missing: '{}' has no Left counterpart", name));
    }
    for pair in &tpl.symmetry_pairs {
        for nm in pair {
            if !by.contains_key(nm.as_str()) {
                problems.push(format!("symmetry_pairs lists missing joint '{}'", nm));
            }
        }
    }
    if tpl.kind == "quadruped" {
        let has = |side: char, pred: &dyn Fn(&str) -> bool| by.keys().any(|n| { let (s, st) = split_side(n); s == Some(side) && pred(&st) });
        let front = |st: &str| st.contains("front") || st.contains("fore");
        let hind = |st: &str| st.contains("hind") || st.contains("backleg") || st.contains("thigh");
        let paw = |st: &str| st.contains("paw") || st.contains("foot") || st.contains("hoof");
        for (side, ch) in [('l', "Left"), ('r', "Right")] {
            if !has(side, &front) {
                problems.push(format!("quadruped template has no {ch} front-leg joints (names like FrontUpperArm.L / FrontPaw.L missing)"));
            }
            if !has(side, &hind) {
                problems.push(format!("quadruped template has no {ch} hind-leg joints (names like HindUpperLeg.L / HindFoot.L missing)"));
            }
            if !has(side, &paw) {
                problems.push(format!("quadruped template has no {ch} paw/foot joints"));
            }
        }
        if !by.keys().any(|n| split_side(n).1.contains("tail")) {
            problems.push("quadruped template has no tail joints".to_string());
        }
        if necks.is_empty() {
            problems.push("quadruped template has no Neck joint".to_string());
        }
    }
    problems
}

pub fn load_rig(path: &Path) -> Result<Rig, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    serde_json::from_str(&text).map_err(|e| format!("invalid rig JSON {}: {e}", path.display()))
}

pub fn rig_from_template_prior(tpl: &Template) -> Rig {
    Rig {
        template: tpl.name.clone(),
        units: "meters".into(),
        space: "normalized".into(),
        joints: tpl.joints.iter().map(|j| RigJoint {
            name: j.name.clone(),
            position: j.reference_position,
            tail: None,
            direction: None,
            roll: None,
            confidence: Some(0.5),
        }).collect(),
    }
}

/// Merge a partial patch (JSON with only changed joints/fields) onto a base rig.
pub fn apply_patch(base: &Rig, patch: &Value) -> Result<Rig, String> {
    let mut merged = serde_json::to_value(base).map_err(|e| e.to_string())?;
    let base_joints = merged["joints"].as_array().cloned().unwrap_or_default();
    let mut by_name: BTreeMap<String, Value> = base_joints.into_iter()
        .filter_map(|j| {
            j.get("name").and_then(Value::as_str).map(|n| (n.to_string(), j.clone()))
        })
        .collect();
    if let Some(patches) = patch.get("joints").and_then(Value::as_array) {
        for p in patches {
            let name = p.get("name").and_then(Value::as_str).ok_or("patch joint missing name")?;
            let entry = by_name.entry(name.to_string()).or_insert_with(|| json!({"name": name}));
            if let Some(obj) = p.as_object() {
                for (k, v) in obj {
                    if k == "name" { continue; }
                    entry[k.clone()] = v.clone();
                }
            }
        }
    }
    if let Some(t) = patch.get("template") { merged["template"] = t.clone(); }
    merged["joints"] = Value::Array(by_name.into_values().collect());
    serde_json::from_value(merged).map_err(|e| format!("merged rig invalid: {e}"))
}

/// Non-anatomical helper joints (e.g. a `_rootJoint` sitting at the ground origin) are listed
/// in rigs for hierarchy completeness, but they are not bones: they must not be drawn as
/// skeleton segments or receive skin weights.
pub fn is_root_helper(tpl: &Template, name: &str) -> bool {
    tpl.get(name).map(|t| t.group == "root").unwrap_or(false)
}

/// Joints that must not receive skin weights: non-anatomical roots and leaf facial landmarks
/// (eyes, HeadTop_End, jaw marker). The face and hair belong to Head; letting eye/landmark
/// helpers own them makes them dominate the face and deform incorrectly.
pub fn is_nondeforming_helper(tpl: &Template, name: &str) -> bool {
    match tpl.get(name) {
        Some(t) => {
            if t.group == "root" {
                return true;
            }
            if t.group == "head" && t.children.is_empty() {
                // The main Head bone deforms the head even when it is a leaf (no HeadTop_End
                // child, e.g. chrono_22); facial landmarks (eyes, HeadTop_End, jaw) do not.
                let base = name.trim_end_matches(|c: char| c.is_ascii_digit() || c == '_');
                return base != "Head";
            }
            false
        }
        None => false,
    }
}

/// The child that continues the same anatomical chain (Hips -> Spine, Spine2 -> Neck, Hand ->
/// Thumb1, ...). Falls back to the first listed child. Makes bone direction independent of the
/// order in which children happen to be listed in a template (e.g. alphabetical order must
/// never make Hips point sideways at LeftUpLeg).
pub fn primary_child<'a>(tpl: &'a Template, tj: &'a TemplateJoint) -> Option<&'a str> {
    tj.children.iter()
        .find(|c| tpl.get(c).map(|ct| ct.chain == tj.chain).unwrap_or(false))
        .or_else(|| tj.children.first())
        .map(|s| s.as_str())
}

/// Resolve the tail of a bone: explicit tail > primary child position > parent position >
/// direction*length > +Y*length.
pub fn joint_tail(rig: &Rig, tpl: &Template, name: &str) -> Vec3 {
    let head = rig.position(name).unwrap_or(Vec3::ZERO);
    if let Some(j) = rig.joints.iter().find(|j| j.name == name) {
        if let Some(t) = j.tail {
            return Vec3::from_array(t);
        }
    }
    if let Some(tj) = tpl.get(name) {
        if let Some(child) = primary_child(tpl, tj) {
            if let Some(cp) = rig.position(child) {
                if cp.distance(head) > 1e-5 {
                    return cp;
                }
            }
        }
        // Leaf bone (toe base, ear tip, tail tip, tip helper): continue away from the parent
        // instead of pointing back at it.
        if tj.children.is_empty() {
            if let Some(pp) = tj.parent.as_deref().and_then(|p| rig.position(p)) {
                let d = head - pp;
                if d.length() > 1e-5 {
                    return head + d * 0.5;
                }
            }
        }
        if let Some(parent) = tj.parent.as_deref() {
            if let Some(cp) = rig.position(parent) {
                if cp.distance(head) > 1e-5 {
                    return cp;
                }
            }
        }
        let len = tj.length_ratio * 2.0;
        if len > 1e-5 {
            let dir = rig.joints.iter().find(|j| j.name == name)
                .and_then(|j| j.direction)
                .map(Vec3::from_array)
                .unwrap_or(Vec3::Y);
            return head + dir.normalize_or_zero() * len;
        }
    }
    head + Vec3::Y * 0.02
}

#[derive(Debug, Serialize)]
pub struct RigCheckReport {
    pub template: String,
    pub expected_joints: usize,
    pub actual_joints: usize,
    pub missing_joints: Vec<String>,
    pub unknown_joints: Vec<String>,
    pub symmetry_pairs_checked: usize,
    pub max_symmetry_error: f32,
    pub mean_symmetry_error: f32,
    pub worst_symmetry_pair: Option<String>,
    pub bone_length_outliers: Vec<String>,
    pub mean_confidence: f32,
    pub low_confidence_joints: Vec<String>,
    pub passed: bool,
}

/// Bone-length plausibility test shared by check_rig (rig JSON) and verify-rig (exported GLB).
/// `ratio` and `expected` are both bone length / character height.
pub fn length_outlier(tpl: &Template, ratio: f32, expected: f32) -> bool {
    if expected <= 0.001 { return false; }
    match tpl.length_gate {
        Some([lm, ls, hm, hs]) => ratio > expected * hm + hs || ratio < expected * lm - ls,
        None => ratio > expected * 1.6 + 0.01 || ratio < expected * 0.45 - 0.01,
    }
}

pub fn check_rig(rig: &Rig, tpl: &Template, height: f32, asymmetric: bool) -> RigCheckReport {
    let map = rig.map();
    let missing: Vec<String> = tpl.joints.iter().filter(|j| !map.contains_key(&j.name)).map(|j| j.name.clone()).collect();
    let unknown: Vec<String> = rig.joints.iter().filter(|j| tpl.get(&j.name).is_none()).map(|j| j.name.clone()).collect();
    let mut sym_errs = Vec::new();
    let mut worst: Option<(f32, String)> = None;
    if !asymmetric {
        for pair in &tpl.symmetry_pairs {
            if let (Some(a), Some(b)) = (rig.position(&pair[0]), rig.position(&pair[1])) {
                let mirror = Vec3::new(-a.x, a.y, a.z);
                let e = mirror.distance(b) / height.max(1e-6);
                sym_errs.push(e);
                if worst.as_ref().map(|(w, _)| e > *w).unwrap_or(true) {
                    worst = Some((e, format!("{} <-> {}", pair[0], pair[1])));
                }
            }
        }
    }
    let mut outliers = Vec::new();
    for tj in &tpl.joints {
        if tj.group == "root" { continue; }
        let Some(h) = rig.position(&tj.name) else { continue };
        let Some(child) = primary_child(tpl, tj) else { continue };
        // End/tip helper bones (*_End, finger *4) carry no skin weights and vary
        // widely with hats, hair, hoods, and stylized proportions. Templates whose joint
        // names carry numeric suffixes (e.g. LeftToe_End_067) are compared by base name.
        let child_base = child.trim_end_matches(|c: char| c.is_ascii_digit() || c == '_');
        if child_base.ends_with("_End") || child_base.ends_with('4') { continue; }
        let Some(c) = rig.position(child) else { continue };
        let ratio = h.distance(c) / height.max(1e-6);
        let expected = tj.length_ratio;
        if length_outlier(tpl, ratio, expected) {
            outliers.push(format!("{}->{}: {:.4} vs expected {:.4}", tj.name, child, ratio, expected));
        }
    }
    let confs: Vec<f32> = rig.joints.iter().filter_map(|j| j.confidence).collect();
    let mean_conf = if confs.is_empty() { 1.0 } else { confs.iter().sum::<f32>() / confs.len() as f32 };
    let low_conf: Vec<String> = rig.joints.iter()
        .filter(|j| j.confidence.map(|c| c < 0.85).unwrap_or(false))
        .map(|j| j.name.clone()).collect();
    let max_sym = sym_errs.iter().copied().fold(0.0f32, f32::max);
    let mean_sym = if sym_errs.is_empty() { 0.0 } else { sym_errs.iter().sum::<f32>() / sym_errs.len() as f32 };
    let passed = missing.is_empty() && unknown.is_empty() && outliers.is_empty() && (asymmetric || max_sym < 0.02);
    RigCheckReport {
        template: tpl.name.clone(),
        expected_joints: tpl.joints.len(),
        actual_joints: rig.joints.len(),
        missing_joints: missing,
        unknown_joints: unknown,
        symmetry_pairs_checked: sym_errs.len(),
        max_symmetry_error: max_sym,
        mean_symmetry_error: mean_sym,
        worst_symmetry_pair: worst.map(|(_, s)| s),
        bone_length_outliers: outliers,
        mean_confidence: mean_conf,
        low_confidence_joints: low_conf,
        passed,
    }
}

/// Parse `--roi <name>` or `--roi x1,y1,z1,x2,y2,z2` into a 3D bounding box.
pub fn roi_bbox(rig: &Rig, spec: &str) -> Result<(Vec3, Vec3), String> {
    if let Some(nums) = spec.strip_prefix("bbox:").or_else(|| (spec.contains(',') && spec.split(',').count() == 6).then_some(spec)) {
        let v: Vec<f32> = nums.split(',').map(|s| s.trim().parse::<f32>().map_err(|_| format!("invalid bbox number '{s}'"))).collect::<Result<_, _>>()?;
        if v.len() != 6 { return Err("bbox needs 6 numbers".into()); }
        return Ok((Vec3::new(v[0], v[1], v[2]), Vec3::new(v[3], v[4], v[5])));
    }
    let short = spec.replace("mixamorig:", "").to_lowercase();
    let (prefix, side) = if let Some(rest) = short.strip_prefix("left_") { (rest, Some("Left")) }
        else if let Some(rest) = short.strip_prefix("right_") { (rest, Some("Right")) }
        else { (short.as_str(), None) };
    // Side tags vary across rigs: Mixamo `LeftHand`, Maya/AdvancedSkeleton `wrist_L_016` /
    // `finger2-1_L_021`, Blender-style quadruped `FrontPaw.L`. Match the word, `_L`/`.L`/`-L`.
    let on_side = |name: &str, s: &str| -> bool {
        if name.contains(s) { return true; }
        let l = name.to_ascii_lowercase();
        let left = l.contains("_l_") || l.ends_with("_l") || l.ends_with(".l") || l.ends_with("-l");
        let right = l.contains("_r_") || l.ends_with("_r") || l.ends_with(".r") || l.ends_with("-r");
        if s == "Left" { left } else { right }
    };
    // Substring keywords (case-insensitive) that identify each anatomical cluster.
    let has_any = |name: &str, keys: &[&str]| -> bool {
        let l = name.to_ascii_lowercase();
        keys.iter().any(|k| l.contains(k))
    };
    const HAND: &[&str] = &["hand", "thumb", "index", "middle", "ring", "pinky", "finger", "wrist"];
    const ARM: &[&str] = &["shoulder", "arm", "hand", "clavicle", "wrist"];
    const LEG: &[&str] = &["upleg", "leg", "foot", "toe", "ankle"];
    const HEAD: &[&str] = &["head", "neck", "jaw", "eye", "oris", "tongue"];
    // Quadruped clusters: paws (FrontPaw/FrontToe/HindFoot/HindToe/hoof), tail, ears.
    const PAW: &[&str] = &["paw", "hoof", "toe", "foot"];
    const FRONT_PAW: &[&str] = &["frontpaw", "fronttoe", "frontfoot", "forepaw", "forefoot"];
    const HIND_PAW: &[&str] = &["hindfoot", "hindtoe", "hindpaw", "backpaw", "backfoot", "backtoe"];
    let pick = |f: &dyn Fn(&str) -> bool| -> Vec<String> {
        rig.joints.iter().filter(|j| f(&j.name)).map(|j| j.name.clone()).collect()
    };
    let only_side = |side_opt: Option<&str>, f: &dyn Fn(&str) -> bool| -> Vec<String> {
        pick(&|n| side_opt.map(|s| on_side(n, s)).unwrap_or(true) && f(n))
    };
    let names: Vec<String> = match (prefix, side) {
        ("hand" | "palm" | "fingers", Some(s)) => rig.joints.iter()
            .filter(|j| on_side(&j.name, s) && has_any(&j.name, HAND))
            .map(|j| j.name.clone()).collect(),
        ("head", _) => rig.joints.iter().filter(|j| has_any(&j.name, HEAD) && !has_any(&j.name, HAND)).map(|j| j.name.clone()).collect(),
        ("muzzle" | "snout", side_opt) => only_side(side_opt, &|n| has_any(n, &["muzzle", "snout", "jaw", "nose", "headtop", "head_end"])),
        ("pelvis" | "hips", _) => rig.joints.iter().filter(|j| has_any(&j.name, &["hips", "spine", "upleg", "pelvis", "upperleg01", "root"])).map(|j| j.name.clone()).collect(),
        ("arm", Some(s)) => rig.joints.iter().filter(|j| on_side(&j.name, s) && has_any(&j.name, ARM)).map(|j| j.name.clone()).collect(),
        ("paws" | "paw" | "all_paws", side_opt) => only_side(side_opt, &|n| has_any(n, PAW)),
        ("front_paws" | "front_paw" | "fore_paws" | "fore_paw", side_opt) => only_side(side_opt, &|n| has_any(n, FRONT_PAW)),
        ("hind_paws" | "hind_paw" | "back_paws" | "back_paw", side_opt) => only_side(side_opt, &|n| has_any(n, HIND_PAW)),
        ("tail", _) => pick(&|n| n.to_ascii_lowercase().contains("tail")),
        ("ears" | "ear", side_opt) => only_side(side_opt, &|n| { let l = n.to_ascii_lowercase(); l.contains("ear") && !l.contains("forearm") }),
        ("foot" | "feet", Some(s)) => rig.joints.iter().filter(|j| on_side(&j.name, s) && has_any(&j.name, &["foot", "toe", "ankle"])).map(|j| j.name.clone()).collect(),
        ("feet", None) => rig.joints.iter().filter(|j| has_any(&j.name, &["foot", "toe", "ankle"])).map(|j| j.name.clone()).collect(),
        ("leg", Some(s)) => rig.joints.iter().filter(|j| on_side(&j.name, s) && has_any(&j.name, LEG)).map(|j| j.name.clone()).collect(),
        _ => {
            let needle = spec.replace('_', "");
            rig.joints.iter().filter(|j| j.name.contains(&needle) || j.name.ends_with(spec)).map(|j| j.name.clone()).collect()
        },
    };
    if names.is_empty() {
        return Err(format!("ROI '{spec}' matched no joints; use a named cluster or bbox:x1,y1,z1,x2,y2,z2"));
    }
    let mut mn = Vec3::splat(f32::INFINITY);
    let mut mx = Vec3::splat(f32::NEG_INFINITY);
    for n in &names {
        if let Some(p) = rig.position(n) {
            mn = mn.min(p);
            mx = mx.max(p);
        }
    }
    let pad = ((mx - mn).length() * 0.25).max(0.02);
    Ok((mn - Vec3::splat(pad), mx + Vec3::splat(pad)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quadruped_template_is_valid_and_embedded() {
        let t = load_template("quadruped_33").expect("embedded quadruped_33 must load");
        assert_eq!(t.kind, "quadruped");
        assert_eq!(t.joints.len(), 33);
        assert_eq!(t.symmetry_pairs.len(), 11);
        assert!(template_problems(&t).is_empty());
        assert_eq!(t.default_rois, vec!["paws".to_string(), "head".to_string()]);
        let h = load_template("mixamo_65").expect("mixamo_65");
        assert_eq!(h.kind, "humanoid");
        assert!(template_problems(&h).is_empty());
    }

    fn broken_quad(mutate: impl FnOnce(&mut Template)) -> Vec<String> {
        let mut t = load_template("quadruped_33").unwrap();
        mutate(&mut t);
        template_problems(&t)
    }

    #[test]
    fn quadruped_template_flags_missing_right_hind_leg() {
        let probs = broken_quad(|t| {
            let remove: Vec<String> = t.joints.iter().filter(|j| j.name.starts_with("Hind") && j.name.ends_with(".R")).map(|j| j.name.clone()).collect();
            t.joints.retain(|j| !remove.contains(&j.name));
            for j in &mut t.joints { j.children.retain(|c| !remove.contains(c)); }
        });
        assert!(probs.iter().any(|p| p.contains("no Right hind-leg joints")), "problems: {probs:?}");
        assert!(probs.iter().any(|p| p.contains("HindUpperLeg.L") && p.contains("no Right counterpart")), "problems: {probs:?}");
        assert!(probs.iter().any(|p| p.contains("symmetry_pairs lists missing joint 'HindFoot.R'")), "problems: {probs:?}");
    }

    #[test]
    fn quadruped_template_flags_missing_tail_and_broken_neck() {
        let probs = broken_quad(|t| {
            let remove: Vec<String> = t.joints.iter().filter(|j| j.name.starts_with("Tail")).map(|j| j.name.clone()).collect();
            t.joints.retain(|j| !remove.contains(&j.name));
            for j in &mut t.joints { j.children.retain(|c| !remove.contains(c)); }
            for j in &mut t.joints {
                if j.name == "Neck" { j.children.clear(); }
                if j.name == "Head" { j.parent = None; }
            }
        });
        assert!(probs.iter().any(|p| p.contains("no tail joints")), "problems: {probs:?}");
        assert!(probs.iter().any(|p| p.contains("not a descendant of any Neck joint")), "problems: {probs:?}");
        assert!(probs.iter().any(|p| p.contains("expected exactly 1 root joint")), "problems: {probs:?}");
        assert!(probs.iter().any(|p| p.contains("not under the spine chain")), "problems: {probs:?}");
    }

    #[test]
    fn quadruped_template_flags_missing_symmetry_counterpart() {
        let probs = broken_quad(|t| {
            t.joints.retain(|j| j.name != "Ear1.R");
            for j in &mut t.joints { j.children.retain(|c| c != "Ear1.R"); }
            // a one-sided joint with no Right partner must be flagged by the generic symmetry pass
            t.joints.push(TemplateJoint {
                name: "Antenna.L".into(), parent: Some("Head".into()), children: vec![],
                chain: "center".into(), group: "head".into(), length_ratio: 0.05, reference_position: [0.1, 1.95, 1.5],
            });
            if let Some(h) = t.joints.iter_mut().find(|j| j.name == "Head") { h.children.push("Antenna.L".into()); }
        });
        assert!(probs.iter().any(|p| p.contains("symmetry pair missing: 'Antenna.L' has no Right counterpart")), "problems: {probs:?}");
        assert!(probs.iter().any(|p| p.contains("symmetry_pairs lists missing joint 'Ear1.R'")), "problems: {probs:?}");
        assert!(probs.iter().any(|p| p.contains("joint 'Ear2.R' references missing parent 'Ear1.R'")), "problems: {probs:?}");
    }
}
