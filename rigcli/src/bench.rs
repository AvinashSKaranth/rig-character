//! Ground-truth extraction, rig accuracy scoring, and skin-weight comparison.
//! Implements the benchmark logic previously in tools/*.py with zero runtime deps.

use glam::{Mat4, Vec3};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::Path;

use crate::glb::{extract_geometry, load_glb, node_world_matrices, read_accessor, Aabb};


pub fn extract_truth(path: &Path) -> Result<Value, String> {
    let glb = load_glb(path)?;
    let geoms = extract_geometry(&glb)?;
    let aabb = Aabb::from_points(geoms.iter().flat_map(|g| g.positions.iter().copied()))
        .unwrap_or(Aabb { min: Vec3::ZERO, max: Vec3::ONE });
    let nodes = glb.doc.get("nodes").and_then(Value::as_array).cloned().unwrap_or_default();
    let world = node_world_matrices(&glb.doc);
    let parent: BTreeMap<u64, u64> = nodes.iter().enumerate()
        .flat_map(|(i, n)| n.get("children").and_then(Value::as_array).into_iter()
            .flatten().filter_map(move |c| c.as_u64().map(|ci| (ci, i as u64))))
        .collect();
    let mut verts = 0usize;
    let mut tris = 0usize;
    for g in &geoms {
        verts += g.positions.len();
        tris += g.indices.len() / 3;
    }
    let mut joints = Vec::new();
    for skin in glb.doc.get("skins").and_then(Value::as_array).unwrap_or(&vec![]) {
        for ji in skin.get("joints").and_then(Value::as_array).unwrap_or(&vec![]) {
            let Some(i) = ji.as_u64() else { continue };
            let i = i as usize;
            if i >= world.len() { continue; }
            let p = world[i].transform_point3(Vec3::ZERO);
            joints.push(json!({
                "index": i,
                "name": nodes[i].get("name").and_then(Value::as_str).unwrap_or(""),
                "parent": parent.get(&(i as u64))
                    .and_then(|pi| nodes.get(*pi as usize))
                    .and_then(|n| n.get("name")).and_then(Value::as_str),
                "position": p.to_array(),
            }));
        }
    }
    Ok(json!({
        "source": path.to_string_lossy(),
        "aabb_min": aabb.min.to_array(),
        "aabb_max": aabb.max.to_array(),
        "vertex_count": verts,
        "triangle_count": tris,
        "joints": joints,
    }))
}

fn vec3_of(v: &Value) -> Option<Vec3> {
    let a = v.as_array()?;
    Some(Vec3::new(a.get(0)?.as_f64()? as f32, a.get(1)?.as_f64()? as f32, a.get(2)?.as_f64()? as f32))
}

pub fn truth_positions(truth: &Value, meta: Option<&Value>) -> (BTreeMap<String, Vec3>, f32) {
    let min = vec3_of(&truth["aabb_min"]).unwrap_or(Vec3::ZERO);
    let max = vec3_of(&truth["aabb_max"]).unwrap_or(Vec3::ONE);
    let mut height = max.y - min.y;
    let norm = meta.and_then(|m| m.get("normalization_matrix").and_then(Value::as_array))
        .and_then(|a| {
            let arr: Option<[f32; 16]> = a.iter().map(|x| x.as_f64().map(|v| v as f32)).collect::<Option<Vec<_>>>()
                .map(|v| std::array::from_fn(|i| v[i]));
            arr.map(|a| Mat4::from_cols_array(&a))
        });
    if let Some(m) = norm {
        height *= m.x_axis.length();
    }
    let mut out = BTreeMap::new();
    for j in truth.get("joints").and_then(Value::as_array).unwrap_or(&vec![]) {
        let Some(name) = j.get("name").and_then(Value::as_str) else { continue };
        if let Some(p) = j.get("position").and_then(vec3_of) {
            out.insert(name.to_string(), norm.map(|m| m.transform_point3(p)).unwrap_or(p));
        }
    }
    (out, height.max(1e-6))
}

fn group_of(name: &str) -> &'static str {
    // Case-insensitive, works for Mixamo names (LeftHandThumb1) and Maya/AdvancedSkeleton-style
    // names (finger2-1_L_021, wrist_L_016, upperleg01_L, lowerarm01_L, ...).
    let s = name.replace("mixamorig:", "").to_ascii_lowercase();
    let has = |keys: &[&str]| keys.iter().any(|k| s.contains(k));
    if has(&["metacarpal"]) {
        return "hand";
    }
    if has(&["thumb", "index", "middle", "ring", "pinky", "finger"]) {
        return "finger";
    }
    if has(&["hand", "wrist"]) {
        return "hand";
    }
    if has(&["eye", "jaw", "head", "neck"]) {
        return "head";
    }
    if has(&["shoulder", "arm", "clavicle"]) {
        return "arm";
    }
    if has(&["upleg", "leg", "foot", "toe", "ankle", "paw", "hoof"]) {
        return "leg";
    }
    "torso"
}

pub fn score_rig(rig: &Value, truth: &Value, meta: Option<&Value>, prior: Option<&Value>) -> Value {
    let (tmap, height) = truth_positions(truth, meta);
    let mut entries: Vec<(String, f32, &'static str)> = Vec::new();
    for j in rig.get("joints").and_then(Value::as_array).unwrap_or(&vec![]) {
        let Some(name) = j.get("name").and_then(Value::as_str) else { continue };
        if let (Some(p), Some(t)) = (j.get("position").and_then(vec3_of), tmap.get(name)) {
            entries.push((name.to_string(), p.distance(*t), group_of(name)));
        }
    }
    let mut errs: Vec<f32> = entries.iter().map(|e| e.1).collect();
    errs.sort_by(|a, b| a.total_cmp(b));
    let n = errs.len();
    let mean = if n == 0 { 0.0 } else { errs.iter().sum::<f32>() / n as f32 };
    let median = if n == 0 { 0.0 } else { errs[n / 2] };
    let max = errs.last().copied().unwrap_or(0.0);
    let pct = |d: f32| d / height * 100.0;
    let mut groups: BTreeMap<&str, Vec<f32>> = BTreeMap::new();
    for (_, d, g) in &entries { groups.entry(g).or_default().push(pct(*d)); }
    let mut worst = entries.clone();
    worst.sort_by(|a, b| b.1.total_cmp(&a.1));
    let worst: Vec<Value> = worst.iter().take(15).map(|(name, d, g)| json!({
        "name": name, "error_m": (*d).round_meters(), "error_pct": round3(pct(*d)), "group": g
    })).collect();
    let major: Vec<f32> = entries.iter().filter(|e| e.2 != "finger").map(|e| pct(e.1)).collect();
    let fingers: Vec<f32> = entries.iter().filter(|e| e.2 == "finger").map(|e| pct(e.1)).collect();
    let avg = |v: &[f32]| if v.is_empty() { 0.0 } else { v.iter().sum::<f32>() / v.len() as f32 };
    let mut result = json!({
        "joints_scored": n,
        "height_m": height,
        "mean_m": mean,
        "median_pct": round3(pct(median)),
        "mean_pct": round3(pct(mean)),
        "max_pct": round3(pct(max)),
        "within_2pct": entries.iter().filter(|e| pct(e.1) <= 2.0).count(),
        "within_1pct": entries.iter().filter(|e| pct(e.1) <= 1.0).count(),
        "major_joints": {
            "count": major.len(),
            "mean_pct": round3(avg(&major)),
            "within_2pct": major.iter().filter(|x| **x <= 2.0).count()
        },
        "roi_finger_joints": {
            "count": fingers.len(),
            "mean_pct": round3(avg(&fingers)),
            "within_1pct": fingers.iter().filter(|x| **x <= 1.0).count()
        },
        "worst_joints": worst,
        "groups": groups.iter().map(|(k, v)| (k.to_string(), json!({
            "count": v.len(), "mean_pct": round3(avg(v)),
            "max_pct": round3(v.iter().copied().fold(0.0f32, f32::max))
        }))).collect::<serde_json::Map<_, _>>(),
    });
    if let Some(p) = prior {
        let pmap: BTreeMap<&str, Vec3> = p.get("joints").and_then(Value::as_array).into_iter().flatten()
            .filter_map(|j| Some((j.get("name")?.as_str()?, j.get("position").and_then(vec3_of)?))).collect();
        let perr: Vec<f32> = entries.iter().filter_map(|(name, _, _)| {
            let pp = pmap.get(name.as_str())?;
            let tt = tmap.get(name.as_str())?;
            Some(pp.distance(*tt))
        }).collect();
        let pm = avg(&perr) / height * 100.0;
        result["prior_mean_pct"] = json!(pm);
        result["improvement_over_prior_pct_points"] = json!(round3(pm - pct(mean)));
    }
    result
}

trait RoundMeters { fn round_meters(&self) -> f32; }
impl RoundMeters for f32 { fn round_meters(&self) -> f32 { (self * 100000.0).round() / 100000.0 } }
fn round3(v: f32) -> f32 { (v * 1000.0).round() / 1000.0 }

/// Compare skin weights of a candidate GLB against a ground-truth rigged GLB.
pub fn compare_weights(truth_path: &Path, cand_path: &Path) -> Result<Value, String> {
    fn collect(path: &Path) -> Result<(Vec<String>, BTreeMap<(usize, usize), (Vec<Vec<u16>>, Vec<Vec<f32>>)>), String> {
        let glb = load_glb(path)?;
        let nodes = glb.doc.get("nodes").and_then(Value::as_array).cloned().unwrap_or_default();
        let skin = glb.doc.get("skins").and_then(Value::as_array).and_then(|a| a.first())
            .ok_or("no skin found")?;
        let names: Vec<String> = skin.get("joints").and_then(Value::as_array).unwrap_or(&vec![])
            .iter().map(|j| nodes.get(j.as_u64().unwrap_or(0) as usize)
                .and_then(|n| n.get("name")).and_then(Value::as_str).unwrap_or("").to_string()).collect();
        let mut prims = BTreeMap::new();
        if let Some(meshes) = glb.doc.get("meshes").and_then(Value::as_array) {
            for (mi, mesh) in meshes.iter().enumerate() {
                for (pi, prim) in mesh.get("primitives").and_then(Value::as_array).unwrap_or(&vec![]).iter().enumerate() {
                    let Some(attrs) = prim.get("attributes") else { continue };
                    let (Some(ja), Some(wa)) = (attrs.get("JOINTS_0").and_then(Value::as_u64), attrs.get("WEIGHTS_0").and_then(Value::as_u64)) else { continue };
                    let jd = read_accessor(&glb.doc, &glb.bin, ja as usize)?;
                    let wd = read_accessor(&glb.doc, &glb.bin, wa as usize)?;
                    if jd.components != 4 || wd.components != 4 || jd.count != wd.count { continue; }
                    let j: Vec<Vec<u16>> = (0..jd.count).map(|i| (0..4).map(|k| jd.values[i * 4 + k].round().max(0.0) as u16).collect()).collect();
                    let w: Vec<Vec<f32>> = (0..wd.count).map(|i| (0..4).map(|k| wd.values[i * 4 + k]).collect()).collect();
                    prims.insert((mi, pi), (j, w));
                }
            }
        }
        Ok((names, prims))
    }
    let (tn, tp) = collect(truth_path)?;
    let (cn, cp) = collect(cand_path)?;
    let t_idx: BTreeMap<&str, usize> = tn.iter().enumerate().map(|(i, s)| (s.as_str(), i)).collect();
    let c_idx: BTreeMap<&str, usize> = cn.iter().enumerate().map(|(i, s)| (s.as_str(), i)).collect();
    let shared: Vec<&str> = t_idx.keys().copied().filter(|k| c_idx.contains_key(k)).collect();
    let mut l1s = Vec::new();
    let mut agrees = 0usize;
    let mut total = 0usize;
    let mut shared_vertices = 0usize;
    let mut shared_agrees = 0usize;
    for (key, (tj, tw)) in &tp {
        let Some((cj, cw)) = cp.get(key) else { continue };
        for r in 0..tw.len() {
            let mut tv = vec![0.0f32; tn.len()];
            let mut cv = vec![0.0f32; cn.len()];
            for k in 0..4 {
                let ti = tj[r][k] as usize;
                let ci = cj[r][k] as usize;
                if ti < tv.len() { tv[ti] += tw[r][k]; }
                if ci < cv.len() { cv[ci] += cw[r][k]; }
            }
            let l1: f32 = shared.iter().map(|n| (tv[t_idx[*n]] - cv[c_idx[*n]]).abs()).sum();
            l1s.push(l1);
            let ti_dom = tj[r][(0..4).max_by(|&a, &b| tw[r][a].total_cmp(&tw[r][b])).unwrap()] as usize;
            let ci_dom = cj[r][(0..4).max_by(|&a, &b| cw[r][a].total_cmp(&cw[r][b])).unwrap()] as usize;
            let t_dom = tn[ti_dom].as_str();
            let c_dom = cn[ci_dom].as_str();
            let ok = t_dom == c_dom;
            total += 1;
            if ok { agrees += 1; }
            if shared.contains(&t_dom) {
                shared_vertices += 1;
                if ok { shared_agrees += 1; }
            }
        }
    }
    l1s.sort_by(|a, b| a.total_cmp(b));
    let n = l1s.len();
    let mean = if n == 0 { 0.0 } else { l1s.iter().sum::<f32>() / n as f32 };
    Ok(json!({
        "ok": true,
        "truth": truth_path.to_string_lossy(),
        "candidate": cand_path.to_string_lossy(),
        "common_primitives": tp.keys().filter(|k| cp.contains_key(k)).count(),
        "vertices": n,
        "mean_l1_weight_error": round3(mean),
        "median_l1_weight_error": if n == 0 { 0.0 } else { l1s[n / 2] },
        "vertices_l1_under_0_2": l1s.iter().filter(|x| **x < 0.2).count(),
        "dominant_joint_agreement_pct": if total == 0 { 0.0 } else { round3(agrees as f32 / total as f32 * 100.0) },
        "dominant_agreement_on_shared_joints_pct": if shared_vertices == 0 { 0.0 } else { round3(shared_agrees as f32 / shared_vertices as f32 * 100.0) },
        "shared_joint_vertices": shared_vertices
    }))
}
