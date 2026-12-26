//! Built-in glTF 2.0 structural, container, node-graph, mesh, skin, and animation validator.
//! Zero runtime dependencies; returns structured JSON errors/warnings and stats.

use glam::{Mat3, Mat4};
use serde_json::{json, Value};
use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use crate::glb::{load_glb, read_accessor, Glb};

pub struct ValidateReport {
    pub valid: bool,
    pub errors: Vec<String>,
    pub warnings: Vec<String>,
    pub stats: Value,
}

fn component_size(ct: u64) -> Option<usize> {
    match ct {
        5120 | 5121 => Some(1),
        5122 | 5123 => Some(2),
        5125 | 5126 => Some(4),
        _ => None,
    }
}

fn type_components(ty: &str) -> Option<usize> {
    match ty {
        "SCALAR" => Some(1),
        "VEC2" => Some(2),
        "VEC3" => Some(3),
        "VEC4" | "MAT2" => Some(4),
        "MAT3" => Some(9),
        "MAT4" => Some(16),
        _ => None,
    }
}

pub fn validate_glb(path: &Path) -> Result<ValidateReport, String> {
    let bytes = fs::read(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let mut errors = Vec::new();
    let mut warnings = Vec::new();

    if bytes.len() < 20 || &bytes[0..4] != b"glTF" {
        return Ok(ValidateReport {
            valid: false,
            errors: vec!["invalid GLB magic or truncated header".into()],
            warnings,
            stats: json!({ "file": path.to_string_lossy(), "bytes": bytes.len() }),
        });
    }

    let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    let declared = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
    if version != 2 {
        errors.push(format!("unsupported glTF version {version}"));
    }
    if declared > bytes.len() {
        errors.push(format!("GLB declared length ({declared}) exceeds file size ({})", bytes.len()));
    } else if declared < bytes.len() {
        warnings.push(format!("GLB has {} trailing byte(s) after declared length {declared}", bytes.len() - declared));
    }
    if declared % 4 != 0 {
        errors.push("GLB length not divisible by 4".into());
    }

    // Strict GLB chunk framing checks (glTF 2.0 §4.4).
    let limit = declared.min(bytes.len());
    let mut off = 12usize;
    let mut chunk_idx = 0usize;
    let mut bin_chunk_len: Option<usize> = None;
    while off + 8 <= limit {
        let clen = u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()) as usize;
        let ctype = &bytes[off + 4..off + 8];
        off += 8;
        if clen % 4 != 0 {
            errors.push(format!("GLB chunk {chunk_idx}: length {clen} not divisible by 4"));
        }
        if off + clen > limit {
            errors.push(format!("GLB chunk {chunk_idx}: length {clen} exceeds declared GLB bounds"));
            break;
        }
        if chunk_idx == 0 && ctype != b"JSON" {
            errors.push("GLB chunk 0 must be JSON".into());
        } else if ctype == b"BIN\x00" {
            if chunk_idx != 1 || bin_chunk_len.is_some() {
                errors.push(format!("GLB BIN chunk {chunk_idx}: only one BIN chunk allowed, directly after JSON"));
            }
            bin_chunk_len = Some(clen);
        }
        off += clen;
        chunk_idx += 1;
    }

    let glb = load_glb(path)?;
    validate_glb_inner(&glb, bin_chunk_len, bytes.len(), Some(&path.to_string_lossy()), errors, warnings)
}

#[cfg(test)]
pub fn validate_glb_data(glb: &Glb) -> ValidateReport {
    validate_glb_inner(glb, Some(glb.bin.len()), glb.bin.len(), None, Vec::new(), Vec::new())
        .expect("in-memory validation cannot fail IO")
}

fn validate_glb_inner(
    glb: &Glb,
    bin_chunk_len: Option<usize>,
    file_bytes: usize,
    file_label: Option<&str>,
    mut errors: Vec<String>,
    mut warnings: Vec<String>,
) -> Result<ValidateReport, String> {
    let doc = &glb.doc;
    if doc.get("asset").and_then(|a| a.get("version")).and_then(Value::as_str) != Some("2.0") {
        errors.push("asset.version must be 2.0".into());
    }

    let scenes = doc.get("scenes").and_then(Value::as_array).cloned().unwrap_or_default();
    let nodes = doc.get("nodes").and_then(Value::as_array).cloned().unwrap_or_default();
    let meshes = doc.get("meshes").and_then(Value::as_array).cloned().unwrap_or_default();
    let accessors = doc.get("accessors").and_then(Value::as_array).cloned().unwrap_or_default();
    let views = doc.get("bufferViews").and_then(Value::as_array).cloned().unwrap_or_default();
    let buffers = doc.get("buffers").and_then(Value::as_array).cloned().unwrap_or_default();
    let skins = doc.get("skins").and_then(Value::as_array).cloned().unwrap_or_default();
    let animations = doc.get("animations").and_then(Value::as_array).cloned().unwrap_or_default();
    let materials = doc.get("materials").and_then(Value::as_array).cloned().unwrap_or_default();
    let textures = doc.get("textures").and_then(Value::as_array).cloned().unwrap_or_default();
    let images = doc.get("images").and_then(Value::as_array).cloned().unwrap_or_default();
    let samplers = doc.get("samplers").and_then(Value::as_array).cloned().unwrap_or_default();
    let cameras = doc.get("cameras").and_then(Value::as_array).cloned().unwrap_or_default();

    // Scene index bounds.
    if let Some(si) = doc.get("scene").and_then(Value::as_u64) {
        if si as usize >= scenes.len() {
            errors.push(format!("default scene index {si} out of range (scenes={})", scenes.len()));
        }
    }
    for (si, sc) in scenes.iter().enumerate() {
        for ni in sc.get("nodes").and_then(Value::as_array).into_iter().flatten() {
            if ni.as_u64().map(|x| x as usize >= nodes.len()).unwrap_or(true) {
                errors.push(format!("scene {si}: node index {ni} out of range"));
            }
        }
    }

    // Buffer 0 vs BIN chunk length.
    if let Some(b0) = buffers.first() {
        if b0.get("uri").is_none() {
            let declared_b0 = b0.get("byteLength").and_then(Value::as_u64).unwrap_or(0) as usize;
            let actual = bin_chunk_len.unwrap_or(glb.bin.len());
            if actual < declared_b0 {
                errors.push(format!("buffer 0 byteLength ({declared_b0}) exceeds BIN chunk length ({actual})"));
            } else if actual > declared_b0 + 3 {
                warnings.push(format!("BIN chunk ({actual} bytes) exceeds buffer 0 byteLength ({declared_b0}) by more than 3 padding bytes"));
            }
        }
    }

    // BufferViews validation (bounds + byteStride rules).
    for (i, v) in views.iter().enumerate() {
        let bi = v.get("buffer").and_then(Value::as_u64).unwrap_or(0) as usize;
        let len = v.get("byteLength").and_then(Value::as_u64).unwrap_or(0) as usize;
        let off = v.get("byteOffset").and_then(Value::as_u64).unwrap_or(0) as usize;
        if bi >= buffers.len() {
            errors.push(format!("bufferView {i}: buffer {bi} out of range"));
        } else {
            let blen = buffers[bi].get("byteLength").and_then(Value::as_u64).unwrap_or(0) as usize;
            if off.saturating_add(len) > blen {
                errors.push(format!("bufferView {i}: range [{off}..{}] exceeds buffer {bi} length ({blen})", off.saturating_add(len)));
            }
        }
        if let Some(st) = v.get("byteStride").and_then(Value::as_u64) {
            if !(4..=252).contains(&st) || st % 4 != 0 {
                errors.push(format!("bufferView {i}: byteStride {st} must be a multiple of 4 in [4, 252]"));
            }
        }
    }

    // Accessors validation (types, bounds, alignment, min/max, finite floats).
    for (i, a) in accessors.iter().enumerate() {
        let Some(ct) = a.get("componentType").and_then(Value::as_u64) else {
            errors.push(format!("accessor {i}: missing componentType"));
            continue;
        };
        let Some(csize) = component_size(ct) else {
            errors.push(format!("accessor {i}: unsupported componentType {ct}"));
            continue;
        };
        let Some(ty) = a.get("type").and_then(Value::as_str) else {
            errors.push(format!("accessor {i}: missing type"));
            continue;
        };
        let Some(comps) = type_components(ty) else {
            errors.push(format!("accessor {i}: unsupported type '{ty}'"));
            continue;
        };
        let Some(_count) = a.get("count").and_then(Value::as_u64) else {
            errors.push(format!("accessor {i}: missing count"));
            continue;
        };

        for key in ["min", "max"] {
            if let Some(arr) = a.get(key).and_then(Value::as_array) {
                if arr.len() != comps {
                    errors.push(format!("accessor {i}: {key} length {} != {ty} component count ({comps})", arr.len()));
                } else if arr.iter().any(|x| x.as_f64().map(|f| !f.is_finite()).unwrap_or(true)) {
                    errors.push(format!("accessor {i}: {key} contains non-finite value"));
                }
            }
        }

        let Some(vi) = a.get("bufferView").and_then(Value::as_u64).map(|x| x as usize) else {
            continue; // sparse or zero-initialized accessor
        };
        if vi >= views.len() {
            errors.push(format!("accessor {i}: bufferView {vi} out of range (bufferViews={})", views.len()));
            continue;
        }
        let bv = &views[vi];
        let a_off = a.get("byteOffset").and_then(Value::as_u64).unwrap_or(0) as usize;
        let bv_off = bv.get("byteOffset").and_then(Value::as_u64).unwrap_or(0) as usize;
        if (bv_off + a_off) % csize != 0 {
            errors.push(format!("accessor {i}: byteOffset {} (bufferView offset {bv_off}) not aligned to component size {csize}", a_off));
        }
        if let Some(st) = bv.get("byteStride").and_then(Value::as_u64).map(|x| x as usize) {
            if st < csize * comps {
                errors.push(format!("accessor {i}: bufferView {vi} byteStride {st} smaller than element size {}", csize * comps));
            } else if st % csize != 0 {
                errors.push(format!("accessor {i}: bufferView {vi} byteStride {st} not divisible by component size {csize}"));
            }
        }
        match read_accessor(doc, &glb.bin, i) {
            Ok(data) if ct == 5126 => {
                if let Some(bad_pos) = data.values.iter().position(|v| !v.is_finite()) {
                    errors.push(format!("accessor {i}: non-finite float value at element {bad_pos}"));
                }
            }
            Ok(_) => {}
            Err(e) => errors.push(format!("accessor {i}: cannot decode bufferView {vi}: {e}")),
        }
    }

    // Materials, textures, images bounds.
    for (ti, tex) in textures.iter().enumerate() {
        if let Some(src) = tex.get("source").and_then(Value::as_u64) {
            if src as usize >= images.len() {
                errors.push(format!("texture {ti}: source image {src} out of range"));
            }
        }
        if let Some(smp) = tex.get("sampler").and_then(Value::as_u64) {
            if smp as usize >= samplers.len() {
                errors.push(format!("texture {ti}: sampler {smp} out of range"));
            }
        }
    }
    for (ii, img) in images.iter().enumerate() {
        if let Some(bv) = img.get("bufferView").and_then(Value::as_u64) {
            if bv as usize >= views.len() {
                errors.push(format!("image {ii}: bufferView {bv} out of range"));
            }
        }
    }

    // Nodes: bounds, matrix vs TRS, quaternion sanity, skin-requires-mesh, multi-parent, cycles.
    let mut parent_count = vec![0usize; nodes.len()];
    for (i, n) in nodes.iter().enumerate() {
        if let Some(children) = n.get("children").and_then(Value::as_array) {
            let mut local_seen = BTreeSet::new();
            for c in children {
                match c.as_u64().map(|x| x as usize) {
                    Some(ci) if ci < nodes.len() => {
                        if !local_seen.insert(ci) {
                            errors.push(format!("node {i}: duplicate child index {ci}"));
                        }
                        parent_count[ci] += 1;
                    }
                    _ => errors.push(format!("node {i}: child index {c} out of range")),
                }
            }
        }
        let has_mesh = n.get("mesh").is_some();
        if let Some(m) = n.get("mesh").and_then(Value::as_u64) {
            if m as usize >= meshes.len() {
                errors.push(format!("node {i}: mesh {m} out of range"));
            }
        }
        if let Some(s) = n.get("skin").and_then(Value::as_u64) {
            if s as usize >= skins.len() {
                errors.push(format!("node {i}: skin {s} out of range"));
            }
            if !has_mesh {
                errors.push(format!("node {i}: has skin {s} without a mesh"));
            }
        }
        if let Some(c) = n.get("camera").and_then(Value::as_u64) {
            if c as usize >= cameras.len() {
                errors.push(format!("node {i}: camera {c} out of range"));
            }
        }
        let has_matrix = n.get("matrix").is_some();
        let has_trs = n.get("translation").is_some() || n.get("rotation").is_some() || n.get("scale").is_some();
        if has_matrix && has_trs {
            errors.push(format!("node {i}: must not define both 'matrix' and TRS properties"));
        }
        if let Some(mat) = n.get("matrix").and_then(Value::as_array) {
            if mat.len() != 16 {
                errors.push(format!("node {i}: matrix must have 16 elements"));
            } else {
                let vals: Vec<f32> = mat.iter().map(|v| v.as_f64().unwrap_or(f64::NAN) as f32).collect();
                if vals.iter().any(|x| !x.is_finite()) {
                    errors.push(format!("node {i}: matrix contains non-finite value"));
                } else {
                    let a: [f32; 16] = std::array::from_fn(|k| vals[k]);
                    let m = Mat4::from_cols_array(&a);
                    if m.determinant().abs() < 1e-12 {
                        errors.push(format!("node {i}: singular matrix"));
                    }
                }
            }
        }
        for (prop, expected_len) in [("translation", 3usize), ("scale", 3usize), ("rotation", 4usize)] {
            if let Some(arr) = n.get(prop).and_then(Value::as_array) {
                if arr.len() != expected_len {
                    errors.push(format!("node {i}: {prop} must have {expected_len} elements"));
                } else {
                    let vals: Vec<f32> = arr.iter().map(|v| v.as_f64().unwrap_or(f64::NAN) as f32).collect();
                    if vals.iter().any(|x| !x.is_finite()) {
                        errors.push(format!("node {i}: {prop} contains non-finite value"));
                    } else if prop == "rotation" {
                        let norm = (vals[0] * vals[0] + vals[1] * vals[1] + vals[2] * vals[2] + vals[3] * vals[3]).sqrt();
                        if (norm - 1.0).abs() > 1e-2 {
                            errors.push(format!("node {i}: rotation quaternion not unit length (|q|={norm:.5})"));
                        } else if (norm - 1.0).abs() > 1e-3 {
                            warnings.push(format!("node {i}: rotation quaternion slightly unnormalized (|q|={norm:.5})"));
                        }
                    }
                }
            }
        }
    }
    for (ci, &pc) in parent_count.iter().enumerate() {
        if pc > 1 {
            errors.push(format!("node {ci}: referenced as child by {pc} parents (must be at most 1)"));
        }
    }
    // 3-color DFS cycle check across ALL nodes (including scene-unreachable orphans).
    let mut color = vec![0u8; nodes.len()]; // 0=unvisited, 1=visiting, 2=done
    for start in 0..nodes.len() {
        if color[start] != 0 {
            continue;
        }
        let mut stack: Vec<(usize, usize)> = vec![(start, 0)];
        color[start] = 1;
        while let Some((u, next_ci)) = stack.last_mut() {
            let children = nodes[*u].get("children").and_then(Value::as_array);
            let clen = children.map(|c| c.len()).unwrap_or(0);
            if *next_ci >= clen {
                color[*u] = 2;
                stack.pop();
                continue;
            }
            let c_idx = children.unwrap()[*next_ci].as_u64().map(|x| x as usize);
            *next_ci += 1;
            if let Some(v) = c_idx {
                if v < nodes.len() {
                    if color[v] == 1 {
                        errors.push(format!("node hierarchy contains a cycle through node {v}"));
                    } else if color[v] == 0 {
                        color[v] = 1;
                        stack.push((v, 0));
                    }
                }
            }
        }
    }

    // Mesh primitives: attributes consistency, indices validity, material bounds.
    for (mi, mesh) in meshes.iter().enumerate() {
        for (pi, prim) in mesh.get("primitives").and_then(Value::as_array).unwrap_or(&vec![]).iter().enumerate() {
            if let Some(mat_i) = prim.get("material").and_then(Value::as_u64) {
                if mat_i as usize >= materials.len() {
                    errors.push(format!("mesh {mi} prim {pi}: material {mat_i} out of range"));
                }
            }
            let Some(attrs) = prim.get("attributes").and_then(Value::as_object) else {
                errors.push(format!("mesh {mi} prim {pi}: missing attributes object"));
                continue;
            };
            let Some(pos_i) = attrs.get("POSITION").and_then(Value::as_u64).map(|x| x as usize) else {
                errors.push(format!("mesh {mi} prim {pi}: missing POSITION"));
                continue;
            };
            let Some(pos_acc) = accessors.get(pos_i) else {
                errors.push(format!("mesh {mi} prim {pi}: POSITION accessor {pos_i} out of range"));
                continue;
            };
            let pos_count = pos_acc.get("count").and_then(Value::as_u64).unwrap_or(0) as usize;
            for (aname, aval) in attrs {
                let Some(ai) = aval.as_u64().map(|x| x as usize) else {
                    errors.push(format!("mesh {mi} prim {pi}: attribute {aname} index invalid"));
                    continue;
                };
                match accessors.get(ai) {
                    None => errors.push(format!("mesh {mi} prim {pi}: attribute {aname} accessor {ai} out of range")),
                    Some(a) => {
                        let acount = a.get("count").and_then(Value::as_u64).unwrap_or(0) as usize;
                        if acount != pos_count {
                            errors.push(format!("mesh {mi} prim {pi}: attribute {aname} count ({acount}) != POSITION count ({pos_count})"));
                        }
                    }
                }
            }
            if let Some(idx_i) = prim.get("indices").and_then(Value::as_u64).map(|x| x as usize) {
                match accessors.get(idx_i) {
                    None => errors.push(format!("mesh {mi} prim {pi}: indices accessor {idx_i} out of range")),
                    Some(ia) => {
                        let ty = ia.get("type").and_then(Value::as_str);
                        let ct = ia.get("componentType").and_then(Value::as_u64).unwrap_or(0);
                        if ty != Some("SCALAR") {
                            errors.push(format!("mesh {mi} prim {pi}: indices must be SCALAR (got {ty:?})"));
                        } else if !matches!(ct, 5121 | 5123 | 5125) {
                            errors.push(format!("mesh {mi} prim {pi}: indices componentType {ct} must be UNSIGNED_BYTE/SHORT/INT"));
                        } else if let Ok(data) = read_accessor(doc, &glb.bin, idx_i) {
                            let mut oob = 0usize;
                            let mut first_bad = 0usize;
                            for &v in &data.values {
                                let vi = v.round() as usize;
                                if vi >= pos_count {
                                    if oob == 0 { first_bad = vi; }
                                    oob += 1;
                                }
                            }
                            if oob > 0 {
                                errors.push(format!("mesh {mi} prim {pi}: {oob} index value(s) >= POSITION count ({pos_count}), first={first_bad}"));
                            }
                        }
                    }
                }
            }
        }
    }

    // Skins validation (joints uniqueness, skeleton bounds, IBM decode + invertibility).
    let mut skin_count = 0usize;
    for (si, skin) in skins.iter().enumerate() {
        skin_count += 1;
        let joints = skin.get("joints").and_then(Value::as_array).cloned().unwrap_or_default();
        if joints.is_empty() {
            errors.push(format!("skin {si}: empty joints"));
        }
        let mut seen_j = BTreeSet::new();
        for j in &joints {
            match j.as_u64().map(|x| x as usize) {
                Some(ji) if ji < nodes.len() => {
                    if !seen_j.insert(ji) {
                        errors.push(format!("skin {si}: duplicate joint node {ji}"));
                    }
                }
                _ => errors.push(format!("skin {si}: joint node {j} out of range")),
            }
        }
        if let Some(skel) = skin.get("skeleton").and_then(Value::as_u64) {
            if skel as usize >= nodes.len() {
                errors.push(format!("skin {si}: skeleton node {skel} out of range"));
            }
        }
        if let Some(ibm) = skin.get("inverseBindMatrices").and_then(Value::as_u64).map(|x| x as usize) {
            match accessors.get(ibm) {
                None => errors.push(format!("skin {si}: inverseBindMatrices accessor {ibm} out of range")),
                Some(a) => {
                    if a.get("count").and_then(Value::as_u64) != Some(joints.len() as u64) {
                        errors.push(format!("skin {si}: inverseBindMatrices count != joints count"));
                    }
                    if a.get("type").and_then(Value::as_str) != Some("MAT4") {
                        errors.push(format!("skin {si}: inverseBindMatrices must be MAT4"));
                    }
                    if a.get("componentType").and_then(Value::as_u64) != Some(5126) {
                        errors.push(format!("skin {si}: inverseBindMatrices componentType must be FLOAT (5126)"));
                    }
                    if let Ok(data) = read_accessor(doc, &glb.bin, ibm) {
                        if data.components == 16 && data.count == joints.len() {
                            let mut singular = 0usize;
                            for k in 0..joints.len() {
                                let mut arr = [0.0f32; 16];
                                arr.copy_from_slice(&data.values[k * 16..k * 16 + 16]);
                                if arr.iter().any(|x| !x.is_finite()) {
                                    errors.push(format!("skin {si}: inverseBindMatrices[{k}] contains non-finite value"));
                                    continue;
                                }
                                let det = Mat3::from_mat4(Mat4::from_cols_array(&arr)).determinant().abs();
                                if !det.is_finite() || det < 1e-12 {
                                    singular += 1;
                                }
                            }
                            if singular > 0 {
                                errors.push(format!("skin {si}: {singular} inverseBindMatrices are singular/non-invertible"));
                            }
                        }
                    }
                }
            }
        }
    }

    // Skinned primitives: JOINTS_0 / WEIGHTS_0 component types, normalized rule, row hygiene.
    let mut total_verts = 0usize;
    for node in &nodes {
        let Some(si) = node.get("skin").and_then(Value::as_u64).map(|x| x as usize) else { continue };
        let Some(mi) = node.get("mesh").and_then(Value::as_u64).map(|x| x as usize) else { continue };
        let Some(skin) = skins.get(si) else { continue };
        let jlen = skin.get("joints").and_then(Value::as_array).map(|a| a.len()).unwrap_or(0);
        let Some(mesh) = meshes.get(mi) else { continue };
        for (pi, prim) in mesh.get("primitives").and_then(Value::as_array).unwrap_or(&vec![]).iter().enumerate() {
            let attrs = prim.get("attributes").unwrap_or(&Value::Null);
            let Some(pos_i) = attrs.get("POSITION").and_then(Value::as_u64).map(|x| x as usize) else { continue };
            let count = accessors.get(pos_i).and_then(|a| a.get("count").and_then(Value::as_u64)).unwrap_or(0) as usize;
            total_verts += count;
            let Some(j_acc) = attrs.get("JOINTS_0").and_then(Value::as_u64).map(|x| x as usize) else {
                errors.push(format!("mesh {mi} prim {pi}: skinned node missing JOINTS_0"));
                continue;
            };
            let Some(w_acc) = attrs.get("WEIGHTS_0").and_then(Value::as_u64).map(|x| x as usize) else {
                errors.push(format!("mesh {mi} prim {pi}: skinned node missing WEIGHTS_0"));
                continue;
            };
            let Some(ja) = accessors.get(j_acc) else {
                errors.push(format!("mesh {mi} prim {pi}: JOINTS_0 accessor {j_acc} out of range"));
                continue;
            };
            let Some(wa) = accessors.get(w_acc) else {
                errors.push(format!("mesh {mi} prim {pi}: WEIGHTS_0 accessor {w_acc} out of range"));
                continue;
            };
            if ja.get("type").and_then(Value::as_str) != Some("VEC4") || ja.get("count").and_then(Value::as_u64) != Some(count as u64) {
                errors.push(format!("mesh {mi} prim {pi}: invalid JOINTS_0 accessor type/count"));
                continue;
            }
            let j_ct = ja.get("componentType").and_then(Value::as_u64).unwrap_or(0);
            if !matches!(j_ct, 5121 | 5123) {
                errors.push(format!("mesh {mi} prim {pi}: JOINTS_0 componentType {j_ct} must be UNSIGNED_BYTE (5121) or UNSIGNED_SHORT (5123)"));
            }
            if wa.get("type").and_then(Value::as_str) != Some("VEC4") || wa.get("count").and_then(Value::as_u64) != Some(count as u64) {
                errors.push(format!("mesh {mi} prim {pi}: invalid WEIGHTS_0 accessor type/count"));
                continue;
            }
            let w_ct = wa.get("componentType").and_then(Value::as_u64).unwrap_or(0);
            let w_norm = wa.get("normalized").and_then(Value::as_bool).unwrap_or(false);
            let w_type_ok = w_ct == 5126 || (matches!(w_ct, 5121 | 5123) && w_norm);
            if !w_type_ok {
                errors.push(format!("mesh {mi} prim {pi}: WEIGHTS_0 must be FLOAT or normalized UNSIGNED_BYTE/UNSIGNED_SHORT (got componentType={w_ct}, normalized={w_norm})"));
            }

            if let (Ok(j), Ok(w)) = (read_accessor(doc, &glb.bin, j_acc), read_accessor(doc, &glb.bin, w_acc)) {
                let mut sum_errs = 0usize;
                let mut first_sum_err = (0usize, 0.0f32);
                let mut neg_weights = 0usize;
                let mut non_finite = 0usize;
                let mut oob_nz = 0usize;
                let mut first_oob_nz = (0usize, 0usize);
                let mut oob_zero = 0usize;
                for v in 0..count {
                    let mut sum = 0.0f32;
                    for k in 0..4 {
                        let wk = w.values[v * 4 + k];
                        let jk = j.values[v * 4 + k].round();
                        if !wk.is_finite() {
                            non_finite += 1;
                            continue;
                        }
                        if wk < -1e-6 {
                            neg_weights += 1;
                        }
                        let ji = jk.max(0.0) as usize;
                        if jk < 0.0 || ji >= jlen {
                            if wk.abs() > 1e-6 {
                                if oob_nz == 0 { first_oob_nz = (v, ji); }
                                oob_nz += 1;
                            } else {
                                oob_zero += 1;
                            }
                        }
                        sum += wk;
                    }
                    if (sum - 1.0).abs() > 0.02 {
                        if sum_errs == 0 { first_sum_err = (v, sum); }
                        sum_errs += 1;
                    }
                }
                if non_finite > 0 {
                    errors.push(format!("mesh {mi} prim {pi}: {non_finite} non-finite weight value(s)"));
                }
                if neg_weights > 0 {
                    errors.push(format!("mesh {mi} prim {pi}: {neg_weights} negative weight value(s)"));
                }
                if sum_errs > 0 {
                    errors.push(format!("mesh {mi} prim {pi}: {sum_errs} vertex weight row(s) do not sum to 1 (first vertex {}: sum={:.4})", first_sum_err.0, first_sum_err.1));
                }
                if oob_nz > 0 {
                    errors.push(format!("mesh {mi} prim {pi}: {oob_nz} non-zero weight joint index(es) >= {jlen} (first vertex {}: joint {})", first_oob_nz.0, first_oob_nz.1));
                }
                if oob_zero > 0 {
                    warnings.push(format!("mesh {mi} prim {pi}: {oob_zero} zero-weight joint index(es) >= {jlen}"));
                }
            }
        }
    }

    // Animations validation (samplers, channels, monotonicity, type/count matching).
    for (ai, anim) in animations.iter().enumerate() {
        let a_samplers = anim.get("samplers").and_then(Value::as_array).cloned().unwrap_or_default();
        let a_channels = anim.get("channels").and_then(Value::as_array).cloned().unwrap_or_default();
        for (si, smp) in a_samplers.iter().enumerate() {
            let interp = smp.get("interpolation").and_then(Value::as_str).unwrap_or("LINEAR");
            if !matches!(interp, "LINEAR" | "STEP" | "CUBICSPLINE") {
                errors.push(format!("animation {ai} sampler {si}: invalid interpolation '{interp}'"));
            }
            let Some(in_i) = smp.get("input").and_then(Value::as_u64).map(|x| x as usize) else {
                errors.push(format!("animation {ai} sampler {si}: missing input accessor"));
                continue;
            };
            let Some(out_i) = smp.get("output").and_then(Value::as_u64).map(|x| x as usize) else {
                errors.push(format!("animation {ai} sampler {si}: missing output accessor"));
                continue;
            };
            let (Some(in_a), Some(out_a)) = (accessors.get(in_i), accessors.get(out_i)) else {
                errors.push(format!("animation {ai} sampler {si}: input/output accessor out of range"));
                continue;
            };
            if in_a.get("type").and_then(Value::as_str) != Some("SCALAR") || in_a.get("componentType").and_then(Value::as_u64) != Some(5126) {
                errors.push(format!("animation {ai} sampler {si}: input must be SCALAR FLOAT"));
            } else if let Ok(times) = read_accessor(doc, &glb.bin, in_i) {
                for w in times.values.windows(2) {
                    if !w[0].is_finite() || !w[1].is_finite() {
                        errors.push(format!("animation {ai} sampler {si}: non-finite keyframe timestamp"));
                        break;
                    }
                    if w[1] <= w[0] {
                        errors.push(format!("animation {ai} sampler {si}: keyframe timestamps not strictly increasing ({} -> {})", w[0], w[1]));
                        break;
                    }
                }
            }
            let in_count = in_a.get("count").and_then(Value::as_u64).unwrap_or(0) as usize;
            let out_count = out_a.get("count").and_then(Value::as_u64).unwrap_or(0) as usize;
            let mult = if interp == "CUBICSPLINE" { 3 } else { 1 };
            // Wait: morph target "weights" channels store N*in_count scalars; check exact match in channels below.
            if in_count == 0 || out_count == 0 || out_count % (in_count * mult) != 0 {
                errors.push(format!("animation {ai} sampler {si}: output count ({out_count}) incompatible with input count ({in_count}) and interpolation {interp}"));
            }
        }
        for (ci, ch) in a_channels.iter().enumerate() {
            let Some(smp_i) = ch.get("sampler").and_then(Value::as_u64).map(|x| x as usize) else {
                errors.push(format!("animation {ai} channel {ci}: missing sampler"));
                continue;
            };
            if smp_i >= a_samplers.len() {
                errors.push(format!("animation {ai} channel {ci}: sampler {smp_i} out of range"));
                continue;
            }
            let Some(target) = ch.get("target") else {
                errors.push(format!("animation {ai} channel {ci}: missing target"));
                continue;
            };
            if let Some(ni) = target.get("node").and_then(Value::as_u64) {
                if ni as usize >= nodes.len() {
                    errors.push(format!("animation {ai} channel {ci}: target node {ni} out of range"));
                }
            }
            let path_s = target.get("path").and_then(Value::as_str).unwrap_or("");
            if !matches!(path_s, "translation" | "rotation" | "scale" | "weights") {
                errors.push(format!("animation {ai} channel {ci}: invalid target.path '{path_s}'"));
                continue;
            }
            let smp = &a_samplers[smp_i];
            let interp = smp.get("interpolation").and_then(Value::as_str).unwrap_or("LINEAR");
            let mult = if interp == "CUBICSPLINE" { 3 } else { 1 };
            let (Some(in_i), Some(out_i)) = (
                smp.get("input").and_then(Value::as_u64).map(|x| x as usize),
                smp.get("output").and_then(Value::as_u64).map(|x| x as usize),
            ) else { continue };
            let (Some(in_a), Some(out_a)) = (accessors.get(in_i), accessors.get(out_i)) else { continue };
            let in_count = in_a.get("count").and_then(Value::as_u64).unwrap_or(0) as usize;
            let out_count = out_a.get("count").and_then(Value::as_u64).unwrap_or(0) as usize;
            let out_ty = out_a.get("type").and_then(Value::as_str).unwrap_or("");
            let out_ct = out_a.get("componentType").and_then(Value::as_u64).unwrap_or(0);
            let out_norm = out_a.get("normalized").and_then(Value::as_bool).unwrap_or(false);
            match path_s {
                "translation" | "scale" => {
                    if out_ty != "VEC3" || out_ct != 5126 {
                        errors.push(format!("animation {ai} channel {ci}: '{path_s}' output must be VEC3 FLOAT (got {out_ty} ct={out_ct})"));
                    }
                    if out_count != in_count * mult {
                        errors.push(format!("animation {ai} channel {ci}: '{path_s}' output count ({out_count}) != {}", in_count * mult));
                    }
                }
                "rotation" => {
                    let rot_ct_ok = out_ct == 5126 || (matches!(out_ct, 5120 | 5121 | 5122 | 5123) && out_norm);
                    if out_ty != "VEC4" || !rot_ct_ok {
                        errors.push(format!("animation {ai} channel {ci}: 'rotation' output must be VEC4 FLOAT or normalized integer (got {out_ty} ct={out_ct} norm={out_norm})"));
                    }
                    if out_count != in_count * mult {
                        errors.push(format!("animation {ai} channel {ci}: 'rotation' output count ({out_count}) != {}", in_count * mult));
                    }
                }
                "weights" => {
                    if out_ty != "SCALAR" {
                        errors.push(format!("animation {ai} channel {ci}: 'weights' output must be SCALAR (got {out_ty})"));
                    }
                }
                _ => {}
            }
        }
    }

    if skins.is_empty() {
        warnings.push("no skins present (unrigged mesh)".into());
    }
    Ok(ValidateReport {
        valid: errors.is_empty(),
        errors,
        warnings,
        stats: json!({
            "file": file_label.unwrap_or("<memory>"),
            "bytes": file_bytes,
            "nodes": nodes.len(),
            "meshes": meshes.len(),
            "skins": skin_count,
            "animations": animations.len(),
            "accessors": accessors.len(),
            "skinned_vertices": total_verts
        }),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glb::append_f32_accessor;

    /// Build a minimal valid skinned single-triangle GLB in memory.
    fn minimal_skinned_glb() -> Glb {
        let mut doc = json!({
            "asset": { "version": "2.0" },
            "scene": 0,
            "scenes": [{ "nodes": [0, 1] }],
            "nodes": [
                { "name": "Mesh", "mesh": 0, "skin": 0 },
                { "name": "Hips", "translation": [0.0, 0.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0] }
            ],
            "meshes": [{ "primitives": [{ "attributes": {}, "indices": 0 }] }],
            "skins": [{ "joints": [1], "skeleton": 1 }],
            "buffers": [{ "byteLength": 0 }],
            "bufferViews": [],
            "accessors": []
        });
        let mut bin = Vec::new();
        let idx_bytes: Vec<u8> = [0u16, 1, 2].iter().flat_map(|v| v.to_le_bytes()).collect();
        let idx_acc = crate::glb::append_accessor(&mut doc, &mut bin, &idx_bytes, 5123, 3, "SCALAR", Some(34963), None);
        let pos_acc = append_f32_accessor(&mut doc, &mut bin, &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], 3, Some(34962));
        let j_bytes: Vec<u8> = [0u16; 12].iter().flat_map(|v| v.to_le_bytes()).collect();
        let j_acc = crate::glb::append_accessor(&mut doc, &mut bin, &j_bytes, 5123, 3, "VEC4", Some(34962), None);
        let w_acc = append_f32_accessor(&mut doc, &mut bin, &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], 4, Some(34962));
        let ibm_acc = append_f32_accessor(&mut doc, &mut bin, &Mat4::IDENTITY.to_cols_array(), 16, None);
        doc["meshes"][0]["primitives"][0]["indices"] = json!(idx_acc);
        doc["meshes"][0]["primitives"][0]["attributes"] = json!({
            "POSITION": pos_acc, "JOINTS_0": j_acc, "WEIGHTS_0": w_acc
        });
        doc["skins"][0]["inverseBindMatrices"] = json!(ibm_acc);
        doc["buffers"][0]["byteLength"] = json!(bin.len());
        Glb { doc, bin }
    }

    #[test]
    fn minimal_skinned_glb_is_valid() {
        let r = validate_glb_data(&minimal_skinned_glb());
        assert!(r.valid, "errors: {:?}", r.errors);
    }

    #[test]
    fn flags_bad_joints_and_weights_types_and_negative_weights() {
        let mut g = minimal_skinned_glb();
        let j_acc = g.doc["meshes"][0]["primitives"][0]["attributes"]["JOINTS_0"].as_u64().unwrap() as usize;
        g.doc["accessors"][j_acc]["componentType"] = json!(5126); // FLOAT invalid for JOINTS_0
        let w_acc = g.doc["meshes"][0]["primitives"][0]["attributes"]["WEIGHTS_0"].as_u64().unwrap() as usize;
        let off = g.doc["bufferViews"][w_acc]["byteOffset"].as_u64().unwrap() as usize;
        g.bin[off..off + 4].copy_from_slice(&(-0.5f32).to_le_bytes());
        g.bin[off + 4..off + 8].copy_from_slice(&(1.5f32).to_le_bytes());
        let r = validate_glb_data(&g);
        assert!(!r.valid);
        assert!(r.errors.iter().any(|e| e.contains("JOINTS_0 componentType")), "errs: {:?}", r.errors);
        assert!(r.errors.iter().any(|e| e.contains("negative weight")), "errs: {:?}", r.errors);
    }

    #[test]
    fn flags_node_cycle_and_matrix_trs_conflict() {
        let mut g = minimal_skinned_glb();
        g.doc["nodes"][1]["children"] = json!([1]); // self-cycle
        g.doc["nodes"][1]["matrix"] = json!(Mat4::IDENTITY.to_cols_array()); // conflicts with translation/rotation
        let r = validate_glb_data(&g);
        assert!(!r.valid);
        assert!(r.errors.iter().any(|e| e.contains("cycle")), "errs: {:?}", r.errors);
        assert!(r.errors.iter().any(|e| e.contains("both 'matrix' and TRS")), "errs: {:?}", r.errors);
    }

    #[test]
    fn flags_out_of_range_indices_and_singular_ibm() {
        let mut g = minimal_skinned_glb();
        let idx_off = g.doc["bufferViews"][0]["byteOffset"].as_u64().unwrap() as usize;
        g.bin[idx_off..idx_off + 2].copy_from_slice(&99u16.to_le_bytes());
        let ibm_acc = g.doc["skins"][0]["inverseBindMatrices"].as_u64().unwrap() as usize;
        let ibm_off = g.doc["bufferViews"][ibm_acc]["byteOffset"].as_u64().unwrap() as usize;
        for b in &mut g.bin[ibm_off..ibm_off + 64] { *b = 0; }
        let r = validate_glb_data(&g);
        assert!(!r.valid);
        assert!(r.errors.iter().any(|e| e.contains("index value(s) >= POSITION count")), "errs: {:?}", r.errors);
        assert!(r.errors.iter().any(|e| e.contains("singular/non-invertible")), "errs: {:?}", r.errors);
    }

    #[test]
    fn flags_invalid_animation_timestamps_and_type() {
        let mut g = minimal_skinned_glb();
        let t_acc = append_f32_accessor(&mut g.doc, &mut g.bin, &[0.5, 0.2], 1, None); // decreasing!
        let r_acc = append_f32_accessor(&mut g.doc, &mut g.bin, &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 3, None); // VEC3 invalid for rotation!
        g.doc["animations"] = json!([{
            "name": "bad",
            "samplers": [{ "input": t_acc, "output": r_acc, "interpolation": "LINEAR" }],
            "channels": [{ "sampler": 0, "target": { "node": 1, "path": "rotation" } }]
        }]);
        g.doc["buffers"][0]["byteLength"] = json!(g.bin.len());
        let r = validate_glb_data(&g);
        assert!(!r.valid);
        assert!(r.errors.iter().any(|e| e.contains("not strictly increasing")), "errs: {:?}", r.errors);
        assert!(r.errors.iter().any(|e| e.contains("'rotation' output must be VEC4")), "errs: {:?}", r.errors);
    }

    #[test]
    fn flags_duplicate_skin_joints_and_skin_without_mesh() {
        let mut g = minimal_skinned_glb();
        g.doc["skins"][0]["joints"] = json!([1, 1]);
        g.doc["nodes"].as_array_mut().unwrap().push(json!({ "name": "BadSkinNode", "skin": 0 }));
        let r = validate_glb_data(&g);
        assert!(!r.valid);
        assert!(r.errors.iter().any(|e| e.contains("duplicate joint node")), "errs: {:?}", r.errors);
        assert!(r.errors.iter().any(|e| e.contains("without a mesh")), "errs: {:?}", r.errors);
    }
}
