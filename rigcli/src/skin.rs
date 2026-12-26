//! Geodesic heat-diffusion-style automatic skin weighting and glTF 2.0 skin export.
//! Weights propagate along the mesh surface (not through empty space) so adjacent
//! fingers, inner thighs, and limbs do not bleed into each other.

use glam::{Mat4, Quat, Vec3};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BinaryHeap};
use std::cmp::Ordering;

use crate::glb::{append_f32_accessor, node_world_matrices, PrimitiveGeometry};
use crate::skeleton::{is_nondeforming_helper, joint_tail, Rig, Template};

pub struct WeldedMesh {
    pub coords: Vec<Vec3>,              // welded vertices in normalized space
    pub adj: Vec<Vec<(usize, f32)>>,    // adjacency with edge lengths
    pub vertex_to_weld: Vec<usize>,     // per-primitive vertex -> welded index
}

pub fn build_welded(geoms: &[PrimitiveGeometry], norm: Mat4) -> WeldedMesh {
    let mut welded: BTreeMap<[i64; 3], usize> = BTreeMap::new();
    let mut coords: Vec<Vec3> = Vec::new();
    let mut vertex_to_weld: Vec<usize> = Vec::new();
    let mut prim_offsets: Vec<usize> = Vec::new();
    for g in geoms {
        prim_offsets.push(vertex_to_weld.len());
        for p in &g.positions {
            let q = norm.transform_point3(*p);
            let key = [
                (q.x * 1e5).round() as i64,
                (q.y * 1e5).round() as i64,
                (q.z * 1e5).round() as i64,
            ];
            let idx = *welded.entry(key).or_insert_with(|| {
                let i = coords.len();
                coords.push(q);
                i
            });
            vertex_to_weld.push(idx);
        }
    }
    let mut adj = vec![Vec::new(); coords.len()];
    // Build adjacency per primitive using each primitive's own offset.
    for (pi, g) in geoms.iter().enumerate() {
        let off = prim_offsets[pi];
        for tri in g.indices.chunks_exact(3) {
            let i = vertex_to_weld[off + tri[0] as usize];
            let j = vertex_to_weld[off + tri[1] as usize];
            let k = vertex_to_weld[off + tri[2] as usize];
            add_edge(&mut adj, &coords, i, j);
            add_edge(&mut adj, &coords, j, k);
            add_edge(&mut adj, &coords, k, i);
        }
    }
    WeldedMesh { coords, adj, vertex_to_weld }
}

fn add_edge(adj: &mut [Vec<(usize, f32)>], coords: &[Vec3], a: usize, b: usize) {
    if a == b { return; }
    let d = coords[a].distance(coords[b]);
    if d < 1e-9 { return; }
    if !adj[a].iter().any(|(v, _)| *v == b) {
        adj[a].push((b, d));
        adj[b].push((a, d));
    }
}

#[derive(Copy, Clone, Debug)]
struct State { dist: f32, node: usize }
impl PartialEq for State { fn eq(&self, o: &Self) -> bool { self.dist.to_bits() == o.dist.to_bits() && self.node == o.node } }
impl Eq for State {}
impl PartialOrd for State {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> { Some(self.cmp(o)) }
}
impl Ord for State {
    fn cmp(&self, o: &Self) -> Ordering { o.dist.total_cmp(&self.dist).then_with(|| self.node.cmp(&o.node)) }
}

pub fn dist_to_segment(p: Vec3, a: Vec3, b: Vec3) -> f32 {
    let ab = b - a;
    let l2 = ab.length_squared();
    if l2 < 1e-12 { return p.distance(a); }
    let t = ((p - a).dot(ab) / l2).clamp(0.0, 1.0);
    p.distance(a + ab * t)
}

/// Geodesic distance from a bone's seed vertices to every reachable welded vertex.
fn geodesic_field(wm: &WeldedMesh, seeds: &[(usize, f32)], cutoff: f32) -> Vec<f32> {
    let n = wm.coords.len();
    let mut dist = vec![f32::INFINITY; n];
    let mut heap = BinaryHeap::new();
    for &(v, d0) in seeds {
        if d0 < dist[v] {
            dist[v] = d0;
            heap.push(State { dist: d0, node: v });
        }
    }
    while let Some(State { dist: d, node }) = heap.pop() {
        if d > dist[node] + 1e-7 || d >= cutoff { continue; }
        for &(nb, w) in &wm.adj[node] {
            // Mild crease penalty: crossing sharp surface bends is discouraged.
            let nd = d + w;
            if nd < dist[nb] && nd < cutoff {
                dist[nb] = nd;
                heap.push(State { dist: nd, node: nb });
            }
        }
    }
    dist
}

/// Compute up to 4 normalized skin weights per welded vertex.
pub fn compute_weights(wm: &WeldedMesh, rig: &Rig, tpl: &Template) -> Vec<Vec<(usize, f32)>> {
    let n = wm.coords.len();
    let joints: Vec<&str> = rig.joints.iter().map(|j| j.name.as_str()).collect();
    let mut fields: Vec<Vec<f32>> = Vec::with_capacity(joints.len());
    let mut sigmas: Vec<f32> = Vec::with_capacity(joints.len());
    let mut euclid_sigmas: Vec<f32> = Vec::with_capacity(joints.len());
    let mut segments: Vec<(Vec3, Vec3)> = Vec::with_capacity(joints.len());

    for (_bi, name) in joints.iter().enumerate() {
        if is_nondeforming_helper(tpl, name) {
            // Helper roots (_rootJoint at the ground origin) and leaf facial landmarks (eyes)
            // never receive skin weights; an infinite field keeps them out of every
            // vertex's candidate list.
            fields.push(vec![f32::INFINITY; n]);
            sigmas.push(1.0);
            euclid_sigmas.push(1.0);
            segments.push((Vec3::ZERO, Vec3::ZERO));
            continue;
        }
        let head = rig.position(name).unwrap_or(Vec3::ZERO);
        let tail = joint_tail(rig, tpl, name);
        let len = head.distance(tail);
        let is_tip = tpl.get(name).map(|t| t.children.is_empty()).unwrap_or(false);
        let lname = name.to_ascii_lowercase();
        let is_finger = ["finger", "thumb", "index", "middle", "ring", "pinky"].iter().any(|k| lname.contains(k));
        let is_hand = !is_finger && (lname.contains("hand") || lname.contains("wrist"));
        // Quadruped paws (FrontPaw / HindFoot / HindToe / FrontToe, or any joint in the "paw"
        // group): the toe bones are tiny and the paw is a compact blob, so give paw bones a
        // paw-sized seed region (like the palm kernel) and the toes a slightly smaller one so the
        // forearm/shin cannot claim the paw.
        let is_paw = tpl.kind == "quadruped" && !is_hand && (lname.contains("paw") || lname.contains("hoof"));
        let is_toe = tpl.kind == "quadruped" && !is_hand && !is_paw && (lname.contains("toe") || lname.contains("foot"));
        // The Hand bone is short (wrist -> thumb base), so its default kernel would only cover the
        // wrist crease and the forearm would claim half the palm/knuckles; strong wrist flexion
        // then tears the hand. Give hand bones a palm-sized seed region instead.
        let seed_radius = if is_hand || is_paw {
            (len * 1.2).clamp(0.035, 0.060)
        } else if is_toe {
            (len * 1.5).clamp(0.020, 0.040)
        } else if is_finger || is_tip {
            0.012
        } else {
            (len * 0.35).clamp(0.012, 0.040)
        };
        let cutoff = (len * 2.0 + 0.10).max(0.16);
        // Short bones (toes, fingers, neck, spine) still need a floor on their
        // influence radius, otherwise long neighboring bones steal their vertices.
        // Uniform spatial falloff (independent of bone length) prevents long
        // parent bones from overpowering short distal bones near shared joints.
        let sigma = if is_finger { 0.022 } else { 0.055 };
        let euc_sigma = if is_finger { 0.020 } else { 0.055 };
        let mut seeds: Vec<(usize, f32)> = Vec::new();
        for (vi, p) in wm.coords.iter().enumerate() {
            let d = dist_to_segment(*p, head, tail);
            if d <= seed_radius {
                seeds.push((vi, d * 0.25));
            }
        }
        if seeds.is_empty() {
            let mut best: Vec<(f32, usize)> = wm.coords.iter().enumerate()
                .map(|(vi, p)| (dist_to_segment(*p, head, tail), vi))
                .collect();
            best.sort_by(|a, b| a.0.total_cmp(&b.0));
            for (d, vi) in best.into_iter().take(6) {
                seeds.push((vi, d * 0.25));
            }
        }
        fields.push(geodesic_field(wm, &seeds, cutoff));
        sigmas.push(sigma);
        euclid_sigmas.push(euc_sigma);
        segments.push((head, tail));
    }

    let mut out = vec![Vec::new(); n];
    for vi in 0..n {
        let p = wm.coords[vi];
        let mut cand: Vec<(f32, usize)> = Vec::new();
        for bi in 0..joints.len() {
            let d = fields[bi][vi];
            if d.is_finite() {
                let s = sigmas[bi];
                let se = euclid_sigmas[bi];
                let de = dist_to_segment(p, segments[bi].0, segments[bi].1);
                let score = ((-((d / s) * (d / s))).exp() * (-((de / se) * (de / se))).exp()).powi(2);
                if score > 1e-5 {
                    cand.push((score, bi));
                }
            }
        }
        cand.sort_by(|a, b| b.0.total_cmp(&a.0));
        cand.truncate(4);
        let sum: f32 = cand.iter().map(|(w, _)| *w).sum();
        if sum <= 1e-8 {
            // Fallback: nearest joint by Euclidean segment distance (helper roots excluded).
            // Used for geometry far from every bone segment; known limitation: loose cloth and
            // held props far from their controlling bone may bind to the nearest limb.
            let mut best = (f32::INFINITY, 0usize);
            for (bi, name) in joints.iter().enumerate() {
                if is_nondeforming_helper(tpl, name) { continue; }
                let d = dist_to_segment(p, rig.position(name).unwrap_or(Vec3::ZERO), joint_tail(rig, tpl, name));
                if d < best.0 { best = (d, bi); }
            }
            out[vi] = vec![(best.1, 1.0)];
            continue;
        }
        let mut w: Vec<(usize, f32)> = cand.into_iter()
            .map(|(s, bi)| (bi, s / sum))
            .filter(|(_, v)| *v >= 0.005)
            .collect();
        let s2: f32 = w.iter().map(|(_, v)| *v).sum();
        for (_, v) in &mut w { *v /= s2; }
        out[vi] = w;
    }
    // Laplacian smoothing of the weight field along the surface graph: widens joint blends so
    // thick clothing (puffy sleeves, shoulders) bends smoothly under large rotations instead of
    // tearing along hard 1.0/1.0 weight boundaries.
    for _ in 0..SMOOTH_ITERS {
        let mut next = Vec::with_capacity(n);
        for vi in 0..n {
            let nb = &wm.adj[vi];
            if nb.is_empty() {
                next.push(out[vi].clone());
                continue;
            }
            let mut acc: Vec<(usize, f32)> = Vec::with_capacity(12);
            for &(u, _) in nb.iter() {
                for &(bi, w) in &out[u] {
                    if let Some(e) = acc.iter_mut().find(|e| e.0 == bi) { e.1 += w; } else { acc.push((bi, w)); }
                }
            }
            let inv = 1.0 / nb.len() as f32;
            let mut merged: Vec<(usize, f32)> = out[vi].iter().map(|&(bi, w)| (bi, (1.0 - SMOOTH_LAMBDA) * w)).collect();
            for (bi, w) in acc {
                let add = SMOOTH_LAMBDA * w * inv;
                if let Some(e) = merged.iter_mut().find(|e| e.0 == bi) { e.1 += add; } else { merged.push((bi, add)); }
            }
            merged.sort_by(|a, b| b.1.total_cmp(&a.1));
            merged.truncate(4);
            let sum: f32 = merged.iter().map(|e| e.1).sum();
            let mut w: Vec<(usize, f32)> = merged.into_iter().map(|(bi, v)| (bi, v / sum)).filter(|(_, v)| *v >= 0.005).collect();
            let s2: f32 = w.iter().map(|e| e.1).sum();
            for e in &mut w { e.1 /= s2; }
            next.push(w);
        }
        out = next;
    }
    out
}

const SMOOTH_ITERS: usize = 3;
const SMOOTH_LAMBDA: f32 = 0.4;

/// Add rig nodes, inverse bind matrices, JOINTS_0/WEIGHTS_0 attributes, and a skin
/// to the glTF document, preserving all original materials/textures/UVs.
pub fn attach_skin(
    doc: &mut Value,
    bin: &mut Vec<u8>,
    geoms: &[PrimitiveGeometry],
    norm: Mat4,
    inv: Mat4,
    rig: &Rig,
    tpl: &Template,
    method: &str,
    yaw: f32,
) -> Result<Value, String> {
    let wm = build_welded(geoms, norm);
    let weights = if method == "distance" {
        compute_weights_distance(&wm, rig, tpl)
    } else {
        compute_weights(&wm, rig, tpl)
    };

    // Replace any pre-existing skins: all mesh nodes will be bound to the new skin.
    doc["skins"] = json!([]);
    let tmap = tpl.map();
    let existing_count = doc["nodes"].as_array().ok_or("no nodes")?.len();
    let joint_indices: Vec<u32> = (0..rig.joints.len()).map(|i| (existing_count + i) as u32).collect();
    let index_of: BTreeMap<&str, usize> = rig.joints.iter().enumerate()
        .map(|(i, j)| (j.name.as_str(), existing_count + i)).collect();

    // Build joint nodes in original GLB coordinate space. Each joint's desired rest WORLD
    // transform is T(pos_orig) * R_bone (+Y along the bone, optional roll). Node transforms must
    // be relative to the PARENT JOINT's frame so that rotating a joint in an animation pivots
    // about that joint's head; nesting absolute positions under parents would make M_joint*IBM
    // look right at rest while every animated rotation swings children around the wrong pivot.
    //   local = W_parent^-1 * W_joint  =>  translation = R_parent^-1 * (pos_j - pos_p),
    //                                     rotation    = R_parent^-1 * R_j
    let rig_index: BTreeMap<&str, usize> = rig.joints.iter().enumerate().map(|(i, j)| (j.name.as_str(), i)).collect();
    let parent_rig: Vec<Option<usize>> = rig.joints.iter()
        .map(|j| tmap.get(&j.name).and_then(|t| t.parent.as_deref()).and_then(|p| rig_index.get(p)).copied())
        .collect();
    let pos_orig: Vec<Vec3> = rig.joints.iter().map(|j| inv.transform_point3(Vec3::from_array(j.position))).collect();
    let world_rot: Vec<Quat> = rig.joints.iter().enumerate().map(|(i, j)| {
        let tail_norm = joint_tail(rig, tpl, &j.name);
        let tail_orig = inv.transform_point3(tail_norm);
        let dir = (tail_orig - pos_orig[i]).normalize_or_zero();
        let rot = if dir.length_squared() > 0.5 { Quat::from_rotation_arc(Vec3::Y, dir) } else { Quat::IDENTITY };
        match j.roll {
            Some(roll) => rot * Quat::from_rotation_y(roll.to_radians()),
            None => rot,
        }
    }).collect();
    let mut new_nodes: Vec<Value> = Vec::with_capacity(rig.joints.len() + 1);
    for (i, j) in rig.joints.iter().enumerate() {
        let (t, r) = match parent_rig[i] {
            Some(p) => {
                let inv_p = world_rot[p].inverse();
                (inv_p * (pos_orig[i] - pos_orig[p]), (inv_p * world_rot[i]).normalize())
            }
            None => (pos_orig[i], world_rot[i]),
        };
        new_nodes.push(json!({
            "name": j.name,
            "translation": t.to_array(),
            "rotation": [r.x, r.y, r.z, r.w]
        }));
    }
    let mut roots: Vec<Value> = Vec::new();
    let mut child_links: Vec<(usize, usize)> = Vec::new();
    for i in 0..rig.joints.len() {
        match parent_rig[i] {
            Some(p) => child_links.push((existing_count + p, existing_count + i)),
            None => roots.push(json!(existing_count + i)),
        }
    }
    let armature_idx = existing_count + new_nodes.len();
    new_nodes.push(json!({ "name": "Armature", "children": roots }));

    {
        let nodes = doc["nodes"].as_array_mut().ok_or("no nodes")?;
        nodes.extend(new_nodes);
        for (p, c) in child_links {
            let obj = nodes[p].as_object_mut().ok_or("invalid node object")?;
            let children = obj.entry("children").or_insert_with(|| json!([]));
            children.as_array_mut().ok_or("invalid node children")?.push(json!(c));
        }
    }
    {
        let scene_idx = doc.get("scene").and_then(Value::as_u64).unwrap_or(0) as usize;
        let scenes = doc["scenes"].as_array_mut().ok_or("no scenes")?;
        let target = if scene_idx < scenes.len() { scene_idx } else { 0 };
        let scene_nodes = scenes.get_mut(target).ok_or("empty scenes")?;
        scene_nodes["nodes"].as_array_mut().unwrap().push(json!(armature_idx));
    }

    let world = node_world_matrices(doc);
    let mut ibm: Vec<f32> = Vec::with_capacity(rig.joints.len() * 16);
    for &ji in &joint_indices {
        let m = world[ji as usize].inverse();
        ibm.extend_from_slice(&m.to_cols_array());
    }
    let ibm_acc = append_f32_accessor(doc, bin, &ibm, 16, None);
    let skin_idx = doc["skins"].as_array().map(|a| a.len()).unwrap_or(0);
    let root_idx = index_of.get(tpl.root.as_str())
        .or_else(|| rig.joints.iter().find(|j| tmap.get(&j.name).and_then(|t| t.parent.as_deref()).is_none()).and_then(|j| index_of.get(j.name.as_str())))
        .or_else(|| rig.joints.first().and_then(|j| index_of.get(j.name.as_str())))
        .copied().unwrap_or(existing_count);
    {
        let skins = doc["skins"].as_array_mut().unwrap();
        skins.push(json!({
            "name": "RigCliSkin",
            "inverseBindMatrices": ibm_acc,
            "skeleton": root_idx,
            "joints": joint_indices
        }));
    }

    // Compute attribute accessors first (to avoid holding a mutable borrow on doc["meshes"]).
    // Skinned meshes are bound in WORLD space: glTF ignores the mesh node transform, so the
    // POSITION/NORMAL accessors must contain the world-rest geometry (the same space as the
    // joints and their inverse bind matrices). Raw accessor data can live in a different space
    // (e.g. mesh nodes under a 0.5-scale or rotated hierarchy); baking the world-rest positions
    // guarantees that skinning pivots about the actual joints.
    let mut attrs: Vec<(usize, usize, usize, usize, usize, Option<usize>)> = Vec::with_capacity(geoms.len());
    let mut global_v = 0usize;
    for g in geoms {
        let mut joints_out: Vec<u16> = Vec::with_capacity(g.positions.len() * 4);
        let mut weights_out: Vec<f32> = Vec::with_capacity(g.positions.len() * 4);
        for vi in 0..g.positions.len() {
            let wv = &weights[wm.vertex_to_weld[global_v + vi]];
            for k in 0..4 {
                if let Some((bi, w)) = wv.get(k) {
                    joints_out.push(*bi as u16);
                    weights_out.push(*w);
                } else {
                    joints_out.push(0);
                    weights_out.push(0.0);
                }
            }
        }
        global_v += g.positions.len();
        let j_bytes: Vec<u8> = joints_out.iter().flat_map(|v| v.to_le_bytes()).collect();
        let j_acc = crate::glb::append_accessor(doc, bin, &j_bytes, 5123, g.positions.len(), "VEC4", Some(34962), None);
        let w_acc = append_f32_accessor(doc, bin, &weights_out, 4, Some(34962));
        // Joint nodes live in the ORIGINAL (un-yawed) GLB world space; `geoms` may have been
        // rotated by --yaw for the visual pass, so undo that rotation before baking.
        let unyaw = glam::Mat4::from_rotation_y(-yaw.to_radians());
        let unyaw_n = glam::Mat3::from_mat4(unyaw);
        let to_world = |p: Vec3| -> [f32; 3] { let q = unyaw.transform_point3(p); [q.x, q.y, q.z] };
        let pos_flat: Vec<f32> = g.positions.iter().flat_map(|p| to_world(*p)).collect();
        let pos_acc = append_f32_accessor(doc, bin, &pos_flat, 3, Some(34962));
        let nrm_acc = g.normals.as_ref().map(|ns| {
            let nf: Vec<f32> = ns.iter().flat_map(|n| { let q = (unyaw_n * *n).normalize_or_zero(); [q.x, q.y, q.z] }).collect();
            append_f32_accessor(doc, bin, &nf, 3, Some(34962))
        });
        attrs.push((g.mesh_index, g.primitive_index, j_acc, w_acc, pos_acc, nrm_acc));
    }
    for (mi, pi, j_acc, w_acc, pos_acc, nrm_acc) in attrs {
        let prim = &mut doc["meshes"].as_array_mut().ok_or("no meshes")?[mi]["primitives"].as_array_mut().unwrap()[pi];
        prim["attributes"]["POSITION"] = json!(pos_acc);
        if let Some(na) = nrm_acc {
            prim["attributes"]["NORMAL"] = json!(na);
        }
        prim["attributes"]["JOINTS_0"] = json!(j_acc);
        prim["attributes"]["WEIGHTS_0"] = json!(w_acc);
    }
    for node in doc["nodes"].as_array_mut().unwrap().iter_mut() {
        if node.get("mesh").is_some() {
            node["skin"] = json!(skin_idx);
        }
    }
    Ok(json!({
        "skin_index": skin_idx,
        "joint_count": rig.joints.len(),
        "weighted_vertices": wm.coords.len(),
        "method": if method == "distance" { "euclidean" } else { "geodesic" }
    }))
}

fn compute_weights_distance(wm: &WeldedMesh, rig: &Rig, tpl: &Template) -> Vec<Vec<(usize, f32)>> {
    let joints: Vec<&str> = rig.joints.iter().map(|j| j.name.as_str()).collect();
    (0..wm.coords.len()).map(|vi| {
        let p = wm.coords[vi];
        let mut cand: Vec<(f32, usize)> = joints.iter().enumerate().map(|(bi, name)| {
            if is_nondeforming_helper(tpl, name) { return (0.0, bi); }
            let d = dist_to_segment(p, rig.position(name).unwrap_or(Vec3::ZERO), joint_tail(rig, tpl, name));
            ((-((d / 0.06) * (d / 0.06))).exp(), bi)
        }).collect();
        cand.sort_by(|a, b| b.0.total_cmp(&a.0));
        cand.truncate(4);
        let sum: f32 = cand.iter().map(|(w, _)| *w).sum();
        cand.into_iter().map(|(w, bi)| (bi, w / sum)).collect()
    }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::skeleton::{load_template, rig_from_template_prior};

    #[test]
    fn attach_skin_uses_template_root_even_when_rig_is_sorted() {
        let tpl = load_template("mixamo_65").unwrap();
        let mut rig = rig_from_template_prior(&tpl);
        // Simulate alphabetical reordering (e.g. from apply_patch's BTreeMap).
        rig.joints.sort_by(|a, b| a.name.cmp(&b.name));
        assert_ne!(rig.joints[0].name, tpl.root);

        let mut doc = json!({
            "asset": { "version": "2.0" },
            "scene": 0,
            "scenes": [{ "nodes": [0] }],
            "nodes": [{ "mesh": 0 }],
            "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 }, "indices": 1 }] }],
            "buffers": [{ "byteLength": 0 }],
            "bufferViews": [],
            "accessors": []
        });
        let mut bin = Vec::new();
        let geoms = vec![PrimitiveGeometry {
            mesh_index: 0,
            primitive_index: 0,
            positions: vec![Vec3::new(-0.2, 0.0, 0.0), Vec3::new(0.2, 0.0, 0.0), Vec3::new(0.0, 2.0, 0.0)],
            normals: None,
            indices: vec![0, 1, 2],
        }];
        attach_skin(&mut doc, &mut bin, &geoms, Mat4::IDENTITY, Mat4::IDENTITY, &rig, &tpl, "heat", 0.0)
            .expect("attach_skin");
        let skel_node = doc["skins"][0]["skeleton"].as_u64().unwrap() as usize;
        assert_eq!(doc["nodes"][skel_node]["name"].as_str(), Some(tpl.root.as_str()));
    }
}
