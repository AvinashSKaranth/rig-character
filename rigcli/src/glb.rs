//! glTF 2.0 GLB loading, accessor decoding, node world transforms, and GLB writing.
//! Pure JSON + binary chunk handling keeps full fidelity of materials, textures,
//! UVs, extensions, and unknown fields when exporting a rigged GLB.

use glam::{Mat4, Quat, Vec3};
use serde_json::{json, Value};
use std::fs;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct Glb {
    pub doc: Value,
    pub bin: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct AccessorData {
    pub count: usize,
    pub components: usize,
    pub values: Vec<f32>,
}

impl AccessorData {
    pub fn get3(&self, i: usize) -> Vec3 {
        let o = i * self.components;
        Vec3::new(self.values[o], self.values.get(o + 1).copied().unwrap_or(0.0), self.values.get(o + 2).copied().unwrap_or(0.0))
    }
    pub fn get_u32(&self, i: usize) -> u32 {
        self.values[i].round().max(0.0) as u32
    }
}

pub fn load_glb(path: &Path) -> Result<Glb, String> {
    let bytes = fs::read(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    parse_glb(&bytes)
}

pub fn parse_glb(bytes: &[u8]) -> Result<Glb, String> {
    if bytes.len() < 20 {
        return Err("GLB too short".into());
    }
    let magic = &bytes[0..4];
    if magic != b"glTF" {
        return Err(format!("invalid GLB magic {:?}", magic));
    }
    let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    if version != 2 {
        return Err(format!("unsupported GLB version {version}"));
    }
    let total = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
    if total > bytes.len() {
        return Err(format!("GLB truncated: header says {total} bytes, file has {}", bytes.len()));
    }
    let mut off = 12usize;
    let mut doc: Option<Value> = None;
    let mut bin = Vec::new();
    while off + 8 <= total {
        let clen = u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()) as usize;
        let ctype = &bytes[off + 4..off + 8];
        off += 8;
        if off + clen > total {
            return Err("GLB chunk out of bounds".into());
        }
        let chunk = &bytes[off..off + clen];
        off += clen;
        match ctype {
            b"JSON" => {
                doc = Some(serde_json::from_slice(chunk).map_err(|e| format!("invalid glTF JSON: {e}"))?);
            }
            b"BIN\x00" => bin.extend_from_slice(chunk),
            _ => {} // unknown chunks ignored per spec
        }
    }
    Ok(Glb { doc: doc.ok_or("missing JSON chunk")?, bin })
}

pub fn write_glb(path: &Path, doc: &Value, bin: &[u8]) -> Result<(), String> {
    let mut doc = doc.clone();
    if let Some(bufs) = doc["buffers"].as_array_mut() {
        if let Some(b) = bufs.first_mut() {
            b["byteLength"] = json!(bin.len());
        }
    }
    let mut json_bytes = serde_json::to_vec(&doc).map_err(|e| format!("JSON serialization failed: {e}"))?;
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(b' ');
    }
    let mut bin_bytes = bin.to_vec();
    while bin_bytes.len() % 4 != 0 {
        bin_bytes.push(0);
    }
    let total = 12 + 8 + json_bytes.len() + if bin_bytes.is_empty() { 0 } else { 8 + bin_bytes.len() };
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(b"JSON");
    out.extend_from_slice(&json_bytes);
    if !bin_bytes.is_empty() {
        out.extend_from_slice(&(bin_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(b"BIN\x00");
        out.extend_from_slice(&bin_bytes);
    }
    if let Some(p) = path.parent() {
        fs::create_dir_all(p).map_err(|e| format!("cannot create {}: {e}", p.display()))?;
    }
    fs::write(path, out).map_err(|e| format!("cannot write {}: {e}", path.display()))
}

/// Decode a glTF accessor into flat f32 values (count x components).
pub fn read_accessor(doc: &Value, bin: &[u8], index: usize) -> Result<AccessorData, String> {
    let accessors = doc.get("accessors").and_then(Value::as_array).ok_or("no accessors")?;
    let a = accessors.get(index).ok_or(format!("accessor {index} out of range"))?;
    let views = doc.get("bufferViews").and_then(Value::as_array).ok_or("no bufferViews")?;
    let bv_idx = a.get("bufferView").and_then(Value::as_u64).ok_or(format!("accessor {index} has no bufferView"))? as usize;
    let bv = views.get(bv_idx).ok_or(format!("bufferView {bv_idx} out of range"))?;
    let count = a.get("count").and_then(Value::as_u64).ok_or("accessor missing count")? as usize;
    let dtype = a.get("componentType").and_then(Value::as_u64).ok_or("accessor missing componentType")?;
    let components = match a.get("type").and_then(Value::as_str) {
        Some("SCALAR") => 1,
        Some("VEC2") => 2,
        Some("VEC3") => 3,
        Some("VEC4") => 4,
        Some("MAT2") => 4,
        Some("MAT3") => 9,
        Some("MAT4") => 16,
        other => return Err(format!("unsupported accessor type {other:?}")),
    };
    let (elem_size, signed, float): (usize, bool, bool) = match dtype {
        5120 => (1, true, false),
        5121 => (1, false, false),
        5122 => (2, true, false),
        5123 => (2, false, false),
        5125 => (4, false, false),
        5126 => (4, true, true),
        other => return Err(format!("unsupported componentType {other}")),
    };
    let stride = bv.get("byteStride").and_then(Value::as_u64).map(|s| s as usize).unwrap_or(elem_size * components);
    if stride < elem_size * components {
        return Err("byteStride too small".into());
    }
    let base = bv.get("byteOffset").and_then(Value::as_u64).unwrap_or(0) as usize
        + a.get("byteOffset").and_then(Value::as_u64).unwrap_or(0) as usize;
    let required = if count == 0 { 0 } else { base + (count - 1) * stride + components * elem_size };
    if required > bin.len() || base > bin.len() {
        return Err(format!("accessor {index} reads beyond BIN chunk ({required} > {})", bin.len()));
    }
    let normalized = a.get("normalized").and_then(Value::as_bool).unwrap_or(false);
    let mut values = Vec::with_capacity(count * components);
    for i in 0..count {
        let row = base + i * stride;
        for c in 0..components {
            let p = row + c * elem_size;
            let v = match (float, elem_size, signed) {
                (true, 4, _) => f32::from_le_bytes(bin[p..p + 4].try_into().unwrap()),
                (false, 1, false) => bin[p] as f32,
                (false, 1, true) => (bin[p] as i8) as f32,
                (false, 2, false) => u16::from_le_bytes(bin[p..p + 2].try_into().unwrap()) as f32,
                (false, 2, true) => i16::from_le_bytes(bin[p..p + 2].try_into().unwrap()) as f32,
                (false, 4, false) => u32::from_le_bytes(bin[p..p + 4].try_into().unwrap()) as f32,
                (false, 4, true) => i32::from_le_bytes(bin[p..p + 4].try_into().unwrap()) as f32,
                _ => return Err("unsupported component encoding".into()),
            };
            let v = if normalized {
                match (elem_size, signed) {
                    (1, false) => v / 255.0,
                    (1, true) => (v / 127.0).max(-1.0),
                    (2, false) => v / 65535.0,
                    (2, true) => (v / 32767.0).max(-1.0),
                    _ => v,
                }
            } else {
                v
            };
            values.push(v);
        }
    }
    Ok(AccessorData { count, components, values })
}

pub fn node_local_matrix(n: &Value) -> Mat4 {
    if let Some(m) = n.get("matrix").and_then(Value::as_array) {
        let a: [f32; 16] = std::array::from_fn(|i| m.get(i).and_then(Value::as_f64).unwrap_or(0.0) as f32);
        return Mat4::from_cols_array(&a);
    }
    let t = n.get("translation").and_then(Value::as_array);
    let tr = Vec3::new(
        t.and_then(|v| v.get(0)).and_then(Value::as_f64).unwrap_or(0.0) as f32,
        t.and_then(|v| v.get(1)).and_then(Value::as_f64).unwrap_or(0.0) as f32,
        t.and_then(|v| v.get(2)).and_then(Value::as_f64).unwrap_or(0.0) as f32,
    );
    let r = n.get("rotation").and_then(Value::as_array);
    let q = match r {
        Some(v) if v.len() == 4 => Quat::from_xyzw(
            v[0].as_f64().unwrap_or(0.0) as f32,
            v[1].as_f64().unwrap_or(0.0) as f32,
            v[2].as_f64().unwrap_or(0.0) as f32,
            v[3].as_f64().unwrap_or(1.0) as f32,
        ),
        _ => Quat::IDENTITY,
    };
    let s = n.get("scale").and_then(Value::as_array);
    let sc = Vec3::new(
        s.and_then(|v| v.get(0)).and_then(Value::as_f64).unwrap_or(1.0) as f32,
        s.and_then(|v| v.get(1)).and_then(Value::as_f64).unwrap_or(1.0) as f32,
        s.and_then(|v| v.get(2)).and_then(Value::as_f64).unwrap_or(1.0) as f32,
    );
    Mat4::from_translation(tr) * Mat4::from_quat(q) * Mat4::from_scale(sc)
}

pub fn node_world_matrices(doc: &Value) -> Vec<Mat4> {
    let nodes = doc.get("nodes").and_then(Value::as_array).cloned().unwrap_or_default();
    let mut world = vec![Mat4::IDENTITY; nodes.len()];
    let mut visited = vec![false; nodes.len()];
    fn walk(idx: usize, parent: Mat4, nodes: &[Value], world: &mut [Mat4], visited: &mut [bool]) {
        if idx >= nodes.len() || visited[idx] {
            return;
        }
        visited[idx] = true;
        let m = parent * node_local_matrix(&nodes[idx]);
        world[idx] = m;
        if let Some(children) = nodes[idx].get("children").and_then(Value::as_array) {
            for c in children {
                if let Some(ci) = c.as_u64() {
                    walk(ci as usize, m, nodes, world, visited);
                }
            }
        }
    }
    if let Some(scenes) = doc.get("scenes").and_then(Value::as_array) {
        let scene_idx = doc.get("scene").and_then(Value::as_u64).unwrap_or(0) as usize;
        let roots: Vec<usize> = scenes
            .get(scene_idx)
            .or_else(|| scenes.first())
            .and_then(|s| s.get("nodes"))
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(Value::as_u64).map(|x| x as usize).collect())
            .unwrap_or_default();
        for r in roots {
            walk(r, Mat4::IDENTITY, &nodes, &mut world, &mut visited);
        }
    }
    // Any orphan nodes still get their local matrix.
    for i in 0..nodes.len() {
        if !visited[i] {
            world[i] = node_local_matrix(&nodes[i]);
        }
    }
    world
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Aabb {
    pub min: Vec3,
    pub max: Vec3,
}

impl Aabb {
    pub fn from_points(pts: impl Iterator<Item = Vec3>) -> Option<Self> {
        let mut min = Vec3::splat(f32::INFINITY);
        let mut max = Vec3::splat(f32::NEG_INFINITY);
        let mut any = false;
        for p in pts {
            any = true;
            min = min.min(p);
            max = max.max(p);
        }
        any.then_some(Self { min, max })
    }
    pub fn center(&self) -> Vec3 {
        (self.min + self.max) * 0.5
    }
    pub fn size(&self) -> Vec3 {
        self.max - self.min
    }
}

pub struct PrimitiveGeometry {
    pub mesh_index: usize,
    pub primitive_index: usize,
    pub positions: Vec<Vec3>, // world space (original GLB coordinates)
    pub normals: Option<Vec<Vec3>>,
    pub indices: Vec<u32>,
}

pub fn extract_geometry(glb: &Glb) -> Result<Vec<PrimitiveGeometry>, String> {
    let world = node_world_matrices(&glb.doc);
    let nodes = glb.doc.get("nodes").and_then(Value::as_array).ok_or("no nodes")?;
    let meshes = glb.doc.get("meshes").and_then(Value::as_array).cloned().unwrap_or_default();
    let mut out = Vec::new();
    for (node_index, node) in nodes.iter().enumerate() {
        let Some(mi) = node.get("mesh").and_then(Value::as_u64) else { continue };
        let mi = mi as usize;
        let Some(mesh) = meshes.get(mi) else { continue };
        let prims = mesh.get("primitives").and_then(Value::as_array).ok_or("mesh without primitives")?;
        for (primitive_index, prim) in prims.iter().enumerate() {
            if prim.get("mode").and_then(Value::as_u64).unwrap_or(4) != 4 {
                continue; // triangles only
            }
            let pos_acc = prim.get("attributes").and_then(|a| a.get("POSITION")).and_then(Value::as_u64)
                .ok_or("primitive missing POSITION")? as usize;
            let raw = read_accessor(&glb.doc, &glb.bin, pos_acc)?;
            if raw.components != 3 {
                return Err("POSITION accessor must be VEC3".into());
            }
            let m = world[node_index];
            let normal_matrix = m.inverse().transpose();
            // glTF 2.0 skinning: world_pos = sum_k w_k * (M_joint_k * IBM_k) * v_local,
            // i.e. the mesh node's own global transform cancels out for skinned nodes.
            let skin_id = nodes[node_index].get("skin").and_then(Value::as_u64).map(|s| s as usize);
            let skin = skin_id.and_then(|s| glb.doc.get("skins").and_then(Value::as_array).and_then(|a| a.get(s)));
            let joint_mats: Option<Vec<Mat4>> = skin.and_then(|s| {
                let joints = s.get("joints").and_then(Value::as_array)?;
                let ibm = s.get("inverseBindMatrices").and_then(Value::as_u64)? as usize;
                let ibm_data = read_accessor(&glb.doc, &glb.bin, ibm).ok()?;
                if ibm_data.components != 16 || ibm_data.count != joints.len() { return None; }
                Some(joints.iter().enumerate().map(|(k, j)| {
                    let ji = j.as_u64().unwrap_or(0) as usize;
                    let jm = world.get(ji).copied().unwrap_or(Mat4::IDENTITY);
                    let mut arr = [0.0f32; 16];
                    arr.copy_from_slice(&ibm_data.values[k * 16..k * 16 + 16]);
                    jm * Mat4::from_cols_array(&arr)
                }).collect())
            });
            let (j_acc, w_acc) = if joint_mats.is_some() {
                (
                    prim.get("attributes").and_then(|a| a.get("JOINTS_0")).and_then(Value::as_u64).map(|x| x as usize),
                    prim.get("attributes").and_then(|a| a.get("WEIGHTS_0")).and_then(Value::as_u64).map(|x| x as usize),
                )
            } else { (None, None) };
            let skin_data = match (joint_mats, j_acc, w_acc) {
                (Some(jm), Some(ja), Some(wa)) => {
                    match (read_accessor(&glb.doc, &glb.bin, ja), read_accessor(&glb.doc, &glb.bin, wa)) {
                        (Ok(jd), Ok(wd)) if jd.count == raw.count && wd.count == raw.count && jd.components == 4 && wd.components == 4 => {
                            Some((jm, jd, wd))
                        }
                        _ => None,
                    }
                }
                _ => None,
            };
            let positions: Vec<Vec3> = (0..raw.count).map(|i| {
                let p = raw.get3(i);
                match &skin_data {
                    Some((jm, jd, wd)) => {
                        let mut out = Vec3::ZERO;
                        let bo = i * 4;
                        for k in 0..4 {
                            let w = wd.values[bo + k];
                            if w.abs() > 1e-8 {
                                let ji = jd.values[bo + k].round().max(0.0) as usize;
                                if let Some(mat) = jm.get(ji) {
                                    out += mat.transform_point3(p) * w;
                                }
                            }
                        }
                        out
                    }
                    None => m.transform_point3(p),
                }
            }).collect();
            let normals = match prim.get("attributes").and_then(|a| a.get("NORMAL")).and_then(Value::as_u64) {
                Some(idx) => {
                    let nr = read_accessor(&glb.doc, &glb.bin, idx as usize)?;
                    if nr.components == 3 {
                        Some((0..nr.count).map(|i| {
                            let n = nr.get3(i);
                            match &skin_data {
                                Some((jm, jd, wd)) => {
                                    let bo = i * 4;
                                    let mut out = Vec3::ZERO;
                                    for k in 0..4 {
                                        let w = wd.values[bo + k];
                                        if w.abs() > 1e-8 {
                                            let ji = jd.values[bo + k].round().max(0.0) as usize;
                                            if let Some(mat) = jm.get(ji) {
                                                out += mat.inverse().transpose().transform_vector3(n) * w;
                                            }
                                        }
                                    }
                                    out.normalize_or_zero()
                                }
                                None => normal_matrix.transform_vector3(n).normalize_or_zero(),
                            }
                        }).collect())
                    } else {
                        None
                    }
                }
                None => None,
            };
            let indices = match prim.get("indices").and_then(Value::as_u64) {
                Some(idx) => {
                    let ir = read_accessor(&glb.doc, &glb.bin, idx as usize)?;
                    (0..ir.count).map(|i| ir.get_u32(i)).collect()
                }
                None => (0..raw.count as u32).collect(),
            };
            out.push(PrimitiveGeometry { mesh_index: mi, primitive_index, positions, normals, indices });
        }
    }
    Ok(out)
}

/// Returns the normalization transform mapping the input mesh into canonical space:
/// height = 2.0 m, feet on Y = 0, X/Z centered.
pub fn normalization(geom: &[PrimitiveGeometry]) -> (Mat4, Mat4, Aabb) {
    let aabb = Aabb::from_points(geom.iter().flat_map(|p| p.positions.iter().copied()))
        .unwrap_or(Aabb { min: Vec3::ZERO, max: Vec3::ONE });
    let h = aabb.size().y;
    let s = if h > 1e-6 { 2.0 / h } else { 1.0 };
    let t = Vec3::new(-aabb.center().x * s, -aabb.min.y * s, -aabb.center().z * s);
    let norm = Mat4::from_translation(t) * Mat4::from_scale(Vec3::splat(s));
    // Inverse of T(t)*S(s) is S(1/s)*T(-t)
    let inv = Mat4::from_scale(Vec3::splat(1.0 / s)) * Mat4::from_translation(-t);
    (norm, inv, aabb)
}

/// Append a new buffer view + accessor to the document and binary payload.
pub fn append_accessor(doc: &mut Value, bin: &mut Vec<u8>, data: &[u8], component_type: u32, count: usize, ty: &str, target: Option<u32>, min_max: Option<(Vec<f32>, Vec<f32>)>) -> usize {
    while bin.len() % 4 != 0 {
        bin.push(0);
    }
    let offset = bin.len();
    bin.extend_from_slice(data);
    let views = doc["bufferViews"].as_array_mut().expect("bufferViews");
    let bv_index = views.len();
    let mut bv = json!({ "buffer": 0, "byteOffset": offset, "byteLength": data.len() });
    if let Some(t) = target {
        bv["target"] = json!(t);
    }
    views.push(bv);
    let accessors = doc["accessors"].as_array_mut().expect("accessors");
    let acc_index = accessors.len();
    let mut acc = json!({
        "bufferView": bv_index,
        "componentType": component_type,
        "count": count,
        "type": ty
    });
    if let Some((min, max)) = min_max {
        acc["min"] = json!(min);
        acc["max"] = json!(max);
    }
    accessors.push(acc);
    acc_index
}

pub fn append_f32_accessor(doc: &mut Value, bin: &mut Vec<u8>, values: &[f32], components: usize, target: Option<u32>) -> usize {
    let count = values.len() / components;
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let min_max = if components == 3 && !values.is_empty() {
        let mut mn = [f32::INFINITY; 3];
        let mut mx = [f32::NEG_INFINITY; 3];
        for i in 0..count {
            for c in 0..3 {
                let v = values[i * 3 + c];
                mn[c] = mn[c].min(v);
                mx[c] = mx[c].max(v);
            }
        }
        Some((mn.to_vec(), mx.to_vec()))
    } else {
        None
    };
    append_accessor(doc, bin, &bytes, 5126, count, match components {
        1 => "SCALAR", 2 => "VEC2", 3 => "VEC3", 4 => "VEC4", 16 => "MAT4", _ => "VEC4"
    }, target, min_max)
}
