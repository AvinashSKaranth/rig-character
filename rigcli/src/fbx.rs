//! Minimal binary FBX (7.x) reader for skeleton rest poses and animation curves.
//! Supports what Mixamo-style clips need: LimbNode models with TRS properties, PreRotation /
//! PostRotation / RotationOrder, and AnimationCurveNode/AnimationCurve channels for
//! Lcl Translation / Lcl Rotation / Lcl Scaling. No FBX SDK dependency.

use glam::{Mat4, Quat, Vec3};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs;
use std::io::Read;
use std::path::Path;

const FBX_TICKS_PER_SEC: f64 = 46186158000.0;

#[derive(Debug, Clone)]
enum Prop {
    I(i64),
    F(f64),
    S(String),
    Raw,
    ArrF(Vec<f32>),
    ArrI(Vec<i64>),
    Other,
}

impl Prop {
    fn as_i64(&self) -> Option<i64> {
        match self {
            Prop::I(v) => Some(*v),
            _ => None,
        }
    }
    fn as_str(&self) -> Option<&str> {
        match self {
            Prop::S(s) => Some(s.as_str()),
            _ => None,
        }
    }
    fn as_f64(&self) -> Option<f64> {
        match self {
            Prop::F(v) => Some(*v),
            Prop::I(v) => Some(*v as f64),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
struct FNode {
    name: String,
    props: Vec<Prop>,
    children: Vec<FNode>,
}

fn read_u32(d: &[u8], o: usize) -> Result<u32, String> {
    d.get(o..o + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).ok_or_else(|| "FBX truncated".into())
}

fn read_prop(d: &[u8], o: &mut usize, version: u32) -> Result<Prop, String> {
    let t = *d.get(*o).ok_or("FBX truncated (prop type)")? as char;
    *o += 1;
    let need = |o: usize, n: usize| -> Result<(), String> { if o + n > d.len() { Err("FBX truncated (prop)".into()) } else { Ok(()) } };
    Ok(match t {
        'Y' => { need(*o, 2)?; let v = i16::from_le_bytes(d[*o..*o + 2].try_into().unwrap()) as i64; *o += 2; Prop::I(v) }
        'C' => { need(*o, 1)?; let v = d[*o] != 0; *o += 1; Prop::I(v as i64) }
        'I' => { need(*o, 4)?; let v = read_u32(d, *o)? as i32 as i64; *o += 4; Prop::I(v) }
        'F' => { need(*o, 4)?; let v = f32::from_le_bytes(d[*o..*o + 4].try_into().unwrap()) as f64; *o += 4; Prop::F(v) }
        'D' => { need(*o, 8)?; let v = f64::from_le_bytes(d[*o..*o + 8].try_into().unwrap()); *o += 8; Prop::F(v) }
        'L' => { need(*o, 8)?; let v = i64::from_le_bytes(d[*o..*o + 8].try_into().unwrap()); *o += 8; Prop::I(v) }
        'S' | 'R' => {
            let n = read_u32(d, *o)? as usize; *o += 4;
            need(*o, n)?;
            let bytes = &d[*o..*o + n];
            *o += n;
            if t == 'S' { Prop::S(String::from_utf8_lossy(bytes).into_owned()) } else { Prop::Raw }
        }
        'f' | 'd' | 'l' | 'i' | 'b' => {
            let n = read_u32(d, *o)? as usize;
            let enc = read_u32(d, *o + 4)?;
            let clen = read_u32(d, *o + 8)? as usize;
            *o += 12;
            need(*o, clen)?;
            let raw: Vec<u8> = if enc == 1 {
                let mut z = flate2::read::ZlibDecoder::new(&d[*o..*o + clen]);
                let mut out = Vec::new();
                z.read_to_end(&mut out).map_err(|e| format!("FBX zlib decode failed: {e}"))?;
                out
            } else {
                d[*o..*o + clen].to_vec()
            };
            *o += clen;
            match t {
                'f' => {
                    if raw.len() < n * 4 { return Err("FBX array truncated (f)".into()); }
                    Prop::ArrF((0..n).map(|i| f32::from_le_bytes(raw[i * 4..i * 4 + 4].try_into().unwrap())).collect())
                }
                'd' => {
                    if raw.len() < n * 8 { return Err("FBX array truncated (d)".into()); }
                    Prop::ArrF((0..n).map(|i| f64::from_le_bytes(raw[i * 8..i * 8 + 8].try_into().unwrap()) as f32).collect())
                }
                'l' => {
                    if raw.len() < n * 8 { return Err("FBX array truncated (l)".into()); }
                    Prop::ArrI((0..n).map(|i| i64::from_le_bytes(raw[i * 8..i * 8 + 8].try_into().unwrap())).collect())
                }
                'i' => {
                    if raw.len() < n * 4 { return Err("FBX array truncated (i)".into()); }
                    Prop::ArrI((0..n).map(|i| i32::from_le_bytes(raw[i * 4..i * 4 + 4].try_into().unwrap()) as i64).collect())
                }
                _ => Prop::Other,
            }
        }
        other => return Err(format!("unsupported FBX property type '{other}' (version {version})")),
    })
}

fn read_node(d: &[u8], o: &mut usize, version: u32, depth: usize) -> Result<Option<FNode>, String> {
    if depth > 64 {
        return Err("FBX nesting too deep".into());
    }
    let hdr = if version >= 7500 { 24 } else { 12 };
    if *o + hdr > d.len() {
        return Ok(None);
    }
    let (end, nprops) = if version >= 7500 {
        let end = (read_u32(d, *o)? as u64) | ((read_u32(d, *o + 4)? as u64) << 32);
        let nprops = (read_u32(d, *o + 8)? as u64) | ((read_u32(d, *o + 12)? as u64) << 32);
        (end as usize, nprops as usize)
    } else {
        (read_u32(d, *o)? as usize, read_u32(d, *o + 4)? as usize)
    };
    if end == 0 {
        *o += hdr; // null record: 13 bytes (12 header + 1 zero name length) — skip the trailing byte too
        if *o < d.len() {
            *o += 1;
        }
        return Ok(None);
    }
    if end > d.len() || end <= *o {
        return Err(format!("FBX node end offset out of range ({end})"));
    }
    *o += hdr;
    let nlen = *d.get(*o).ok_or("FBX truncated (name len)")? as usize;
    *o += 1;
    if *o + nlen > d.len() {
        return Err("FBX truncated (name)".into());
    }
    let name = String::from_utf8_lossy(&d[*o..*o + nlen]).into_owned();
    *o += nlen;
    let mut props = Vec::with_capacity(nprops);
    for _ in 0..nprops {
        props.push(read_prop(d, o, version)?);
    }
    let mut children = Vec::new();
    while *o < end {
        match read_node(d, o, version, depth + 1)? {
            Some(c) => children.push(c),
            None => break,
        }
    }
    *o = end;
    Ok(Some(FNode { name, props, children }))
}

fn child<'a>(n: &'a FNode, name: &str) -> Option<&'a FNode> {
    n.children.iter().find(|c| c.name == name)
}

/// P-record lookup in a Properties70 block.
fn prop70(n: &FNode, key: &str) -> Option<Vec<f64>> {
    let p70 = child(n, "Properties70")?;
    for p in &p70.children {
        if p.name == "P" && p.props.first().and_then(Prop::as_str) == Some(key) {
            let vals: Vec<f64> = p.props.iter().skip(4).filter_map(Prop::as_f64).collect();
            return Some(vals);
        }
    }
    None
}

fn vec3_from(v: Option<Vec<f64>>, default: [f32; 3]) -> Vec3 {
    match v {
        Some(a) if a.len() >= 3 => Vec3::new(a[0] as f32, a[1] as f32, a[2] as f32),
        _ => Vec3::from_array(default),
    }
}

/// Euler rotation (degrees) with FBX rotation order: 0=XYZ, 1=XZY, 2=YZX, 3=YXZ, 4=ZXY, 5=ZYX.
pub fn fbx_euler(deg: Vec3, order: i32) -> Quat {
    let rx = Quat::from_rotation_x(deg.x.to_radians());
    let ry = Quat::from_rotation_y(deg.y.to_radians());
    let rz = Quat::from_rotation_z(deg.z.to_radians());
    match order {
        0 => rz * ry * rx, // X then Y then Z
        1 => ry * rz * rx, // X then Z then Y
        2 => rx * rz * ry, // Y then Z then X
        3 => rz * rx * ry, // Y then X then Z
        4 => ry * rx * rz, // Z then X then Y
        _ => rx * ry * rz, // Z then Y then X
    }
}

#[derive(Debug, Clone)]
pub struct Curve {
    pub t: Vec<f32>, // seconds
    pub v: Vec<f32>,
}

impl Curve {
    pub fn sample(&self, time: f32) -> f32 {
        let n = self.t.len();
        if n == 0 {
            return 0.0;
        }
        if time <= self.t[0] {
            return self.v[0];
        }
        if time >= self.t[n - 1] {
            return self.v[n - 1];
        }
        // binary search for the segment
        let mut lo = 0usize;
        let mut hi = n - 1;
        while hi - lo > 1 {
            let mid = (lo + hi) / 2;
            if self.t[mid] <= time { lo = mid; } else { hi = mid; }
        }
        let dt = self.t[hi] - self.t[lo];
        if dt <= 1e-9 {
            return self.v[lo];
        }
        let f = (time - self.t[lo]) / dt;
        self.v[lo] + (self.v[hi] - self.v[lo]) * f
    }
}

#[derive(Debug, Clone)]
pub struct FbxModel {
    pub name: String,
    pub parent: Option<usize>,
    pub rest_t: Vec3,
    pub rest_r: Vec3,
    pub rest_s: Vec3,
    pub pre_rot: Vec3,
    pub post_rot: Vec3,
    pub rot_order: i32,
    pub rot_offset: Vec3,
    pub rot_pivot: Vec3,
    pub scale_offset: Vec3,
    pub scale_pivot: Vec3,
    t_curves: Option<[Curve; 3]>,
    r_curves: Option<[Curve; 3]>,
    s_curves: Option<[Curve; 3]>,
}

impl FbxModel {
    pub fn has_translation_curve(&self) -> bool {
        self.t_curves.is_some()
    }

    pub fn local_matrix(&self, time: Option<f32>) -> Mat4 {
        let t = match (&self.t_curves, time) {
            (Some(c), Some(tm)) => Vec3::new(c[0].sample(tm), c[1].sample(tm), c[2].sample(tm)),
            _ => self.rest_t,
        };
        let r = match (&self.r_curves, time) {
            (Some(c), Some(tm)) => Vec3::new(c[0].sample(tm), c[1].sample(tm), c[2].sample(tm)),
            _ => self.rest_r,
        };
        let s = match (&self.s_curves, time) {
            (Some(c), Some(tm)) => Vec3::new(c[0].sample(tm), c[1].sample(tm), c[2].sample(tm)),
            _ => self.rest_s,
        };
        let rpre = fbx_euler(self.pre_rot, 0);
        let rpost = fbx_euler(self.post_rot, 0);
        let rm = fbx_euler(r, self.rot_order);
        // FBX local transform:
        // T * Roff * Rp * Rpre * R * Rpost^-1 * Rp^-1 * Soff * Sp * S * Sp^-1
        let m = Mat4::from_translation(t)
            * Mat4::from_translation(self.rot_offset)
            * Mat4::from_translation(self.rot_pivot)
            * Mat4::from_quat(rpre)
            * Mat4::from_quat(rm)
            * Mat4::from_quat(rpost.inverse())
            * Mat4::from_translation(-self.rot_pivot)
            * Mat4::from_translation(self.scale_offset)
            * Mat4::from_translation(self.scale_pivot)
            * Mat4::from_scale(s)
            * Mat4::from_translation(-self.scale_pivot);
        m
    }
}

pub struct FbxClip {
    pub name: String,
    /// Selected animation take (`AnimationStack`) name, if the file has any.
    pub take: Option<String>,
    /// All animation take names found in the file.
    pub takes: Vec<String>,
    pub duration_s: f32,
    pub models: Vec<FbxModel>,
    /// preorder (parents before children)
    pub order: Vec<usize>,
    pub world_rest: Vec<Mat4>,
    pub units: f32,
}

impl FbxClip {
    pub fn world_matrices(&self, time: f32) -> Vec<Mat4> {
        let mut w = vec![Mat4::IDENTITY; self.models.len()];
        for &i in &self.order {
            let l = self.models[i].local_matrix(Some(time));
            w[i] = match self.models[i].parent {
                Some(p) => w[p] * l,
                None => l,
            };
        }
        w
    }
    pub fn root_index(&self) -> Option<usize> {
        self.order.iter().copied().find(|&i| self.models[i].parent.is_none())
    }
    pub fn summary(&self) -> Value {
        json!({
            "name": self.name, "take": self.take, "takes": self.takes, "duration_s": self.duration_s,
            "bone_count": self.models.len(),
            "animated_bones": self.models.iter().filter(|m| m.r_curves.is_some() || m.t_curves.is_some()).count(),
            "root": self.root_index().map(|i| self.models[i].name.clone()),
            "units": self.units
        })
    }
}

fn take_matches(stack: &str, take: &str) -> bool {
    let (s, t) = (stack.to_ascii_lowercase(), take.to_ascii_lowercase());
    if s == t { return true; }
    // Convenience: `--take Walking` also matches `DogArmature|Walking` / `DogArmature:Walking`.
    s.rsplit(|c| c == '|' || c == ':').next().map(|tail| tail.trim() == t).unwrap_or(false)
}

/// Load a binary FBX file: model hierarchy + rest transforms + animation curves.
/// Multi-take files (several `AnimationStack`s, e.g. Blender exports with Idle + Walking) require
/// `take` (or fail with the list of takes); `None` on a single-take file selects the only take.
pub fn load_fbx(path: &Path, take: Option<&str>) -> Result<FbxClip, String> {
    let d = fs::read(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    if d.len() < 27 || &d[0..21] != b"Kaydara FBX Binary  \x00" {
        return Err(format!("{}: not a binary FBX (ASCII FBX is not supported)", path.display()));
    }
    let version = read_u32(&d, 23)?;
    if version < 7000 {
        return Err(format!("unsupported FBX version {version} (need 7000+)"));
    }
    let mut o = 27usize;
    let mut top: Vec<FNode> = Vec::new();
    while o + 32 < d.len() {
        match read_node(&d, &mut o, version, 0)? {
            Some(n) => top.push(n),
            None => break,
        }
    }
    let objects = top.iter().find(|n| n.name == "Objects").ok_or("FBX has no Objects node")?;
    let conns = top.iter().find(|n| n.name == "Connections").ok_or("FBX has no Connections node")?;

    struct RawModel {
        id: i64,
        model: FbxModel,
    }
    let mut raw_models: Vec<RawModel> = Vec::new();
    struct RawCurve { id: i64, times: Vec<f32>, values: Vec<f32> }
    let mut raw_curves: Vec<RawCurve> = Vec::new();
    let mut cnode_names: BTreeMap<i64, String> = BTreeMap::new(); // AnimationCurveNode id -> name
    let mut raw_stacks: Vec<(i64, String)> = Vec::new(); // AnimationStack id -> take name
    let mut layer_ids: Vec<i64> = Vec::new();
    for c in &objects.children {
        match c.name.as_str() {
            "AnimationStack" => {
                let id = c.props.first().and_then(Prop::as_i64).ok_or("FBX AnimationStack without id")?;
                let raw_name = c.props.get(1).and_then(Prop::as_str).unwrap_or("");
                let nm = raw_name.split('\u{0}').next().unwrap_or("").to_string();
                raw_stacks.push((id, if nm.is_empty() { format!("take{}", raw_stacks.len() + 1) } else { nm }));
            }
            "AnimationLayer" => {
                if let Some(id) = c.props.first().and_then(Prop::as_i64) {
                    layer_ids.push(id);
                }
            }
            "Model" => {
                let id = c.props.first().and_then(Prop::as_i64).ok_or("FBX Model without id")?;
                let raw_name = c.props.get(1).and_then(Prop::as_str).unwrap_or("");
                let name = raw_name.split('\u{0}').next().unwrap_or("").to_string();
                let rest_t = vec3_from(prop70(c, "Lcl Translation"), [0.0, 0.0, 0.0]);
                let rest_r = vec3_from(prop70(c, "Lcl Rotation"), [0.0, 0.0, 0.0]);
                let rest_s = vec3_from(prop70(c, "Lcl Scaling"), [1.0, 1.0, 1.0]);
                let pre_rot = vec3_from(prop70(c, "PreRotation"), [0.0, 0.0, 0.0]);
                let post_rot = vec3_from(prop70(c, "PostRotation"), [0.0, 0.0, 0.0]);
                let rot_order = prop70(c, "RotationOrder").and_then(|v| v.first().copied()).unwrap_or(0.0) as i32;
                let rot_offset = vec3_from(prop70(c, "RotationOffset"), [0.0, 0.0, 0.0]);
                let rot_pivot = vec3_from(prop70(c, "RotationPivot"), [0.0, 0.0, 0.0]);
                let scale_offset = vec3_from(prop70(c, "ScalingOffset"), [0.0, 0.0, 0.0]);
                let scale_pivot = vec3_from(prop70(c, "ScalingPivot"), [0.0, 0.0, 0.0]);
                raw_models.push(RawModel {
                    id,
                    model: FbxModel {
                        name, parent: None, rest_t, rest_r, rest_s, pre_rot, post_rot, rot_order,
                        rot_offset, rot_pivot, scale_offset, scale_pivot,
                        t_curves: None, r_curves: None, s_curves: None,
                    },
                });
            }
            "AnimationCurve" => {
                let id = c.props.first().and_then(Prop::as_i64).ok_or("FBX AnimationCurve without id")?;
                let kt = child(c, "KeyTime").and_then(|k| k.props.first()).ok_or("FBX curve without KeyTime")?;
                let kv = child(c, "KeyValueFloat").and_then(|k| k.props.first()).ok_or("FBX curve without KeyValueFloat")?;
                let (times, values) = match (kt, kv) {
                    (Prop::ArrI(ti), Prop::ArrF(vf)) => {
                        let n = ti.len().min(vf.len());
                        ((0..n).map(|i| (ti[i] as f64 / FBX_TICKS_PER_SEC) as f32).collect(), vf[..n].to_vec())
                    }
                    _ => return Err("FBX curve has unexpected key array types".into()),
                };
                raw_curves.push(RawCurve { id, times, values });
            }
            "AnimationCurveNode" => {
                let id = c.props.first().and_then(Prop::as_i64).ok_or("FBX AnimationCurveNode without id")?;
                let nm = c.props.get(1).and_then(Prop::as_str).unwrap_or("").split('\u{0}').next().unwrap_or("").to_string();
                cnode_names.insert(id, nm);
            }
            _ => {}
        }
    }
    let model_ids: BTreeMap<i64, usize> = raw_models.iter().enumerate().map(|(i, m)| (m.id, i)).collect();
    let curve_ids: BTreeMap<i64, usize> = raw_curves.iter().enumerate().map(|(i, c)| (c.id, i)).collect();

    // Connections: (kind, child, parent, prop)
    let mut links: Vec<(String, i64, i64, String)> = Vec::new();
    for c in &conns.children {
        if c.name != "C" || c.props.len() < 3 {
            continue;
        }
        let kind = c.props[0].as_str().unwrap_or("").to_string();
        let (Some(ch), Some(par)) = (c.props[1].as_i64(), c.props[2].as_i64()) else { continue };
        let prop = c.props.get(3).and_then(Prop::as_str).unwrap_or("").to_string();
        links.push((kind, ch, par, prop));
    }
    // model hierarchy
    for (kind, ch, par, _) in &links {
        if kind == "OO" {
            if let (Some(&ci), Some(&pi)) = (model_ids.get(ch), model_ids.get(par)) {
                raw_models[ci].model.parent = Some(pi);
            }
        }
    }
    // Animation takes: AnimationStack <- AnimationLayer <- AnimationCurveNode.
    let stack_ids: BTreeMap<i64, String> = raw_stacks.iter().map(|(id, n)| (*id, n.clone())).collect();
    let layer_set: std::collections::BTreeSet<i64> = layer_ids.iter().copied().collect();
    let mut layer_stack: BTreeMap<i64, i64> = BTreeMap::new(); // layer id -> stack id
    let mut cnode_stack: BTreeMap<i64, i64> = BTreeMap::new(); // curvenode id -> stack id
    for (kind, ch, par, _) in &links {
        if kind == "OO" && layer_set.contains(ch) && stack_ids.contains_key(par) {
            layer_stack.insert(*ch, *par);
        }
    }
    for (kind, ch, par, _) in &links {
        if kind != "OO" || !cnode_names.contains_key(ch) {
            continue;
        }
        if let Some(sid) = layer_stack.get(par) {
            cnode_stack.insert(*ch, *sid);
        } else if stack_ids.contains_key(par) {
            cnode_stack.insert(*ch, *par);
        }
    }
    let take_names: Vec<String> = raw_stacks.iter().map(|(_, n)| n.clone()).collect();
    let selected_stack: Option<i64> = match take {
        Some(t) => match raw_stacks.iter().find(|(_, n)| take_matches(n, t)).map(|(id, _)| *id) {
            Some(id) => Some(id),
            None => return Err(format!(
                "FBX has no take '{}' (available takes: {})", t,
                if take_names.is_empty() { "none".to_string() } else { take_names.join(", ") }
            )),
        },
        None => {
            if raw_stacks.len() > 1 {
                return Err(format!(
                    "FBX contains {} animation takes ({}) - pass --take <name> to choose one",
                    raw_stacks.len(), take_names.join(", ")
                ));
            }
            raw_stacks.first().map(|(id, _)| *id)
        }
    };
    let selected_take: Option<String> = selected_stack.and_then(|id| stack_ids.get(&id).cloned());

    // curvenode -> (model, property)  and  curve -> (curvenode, axis)
    let mut cn_target: BTreeMap<i64, (i64, String)> = BTreeMap::new(); // cnode id -> (model id, prop)
    let mut cn_curves: BTreeMap<i64, BTreeMap<String, i64>> = BTreeMap::new(); // cnode id -> axis -> curve id
    for (kind, ch, par, prop) in &links {
        if kind != "OP" {
            continue;
        }
        if cnode_names.contains_key(ch) && model_ids.contains_key(par) {
            cn_target.insert(*ch, (*par, prop.clone()));
        } else if cnode_names.contains_key(par) && model_ids.contains_key(ch) {
            cn_target.insert(*par, (*ch, prop.clone()));
        }
        if cnode_names.contains_key(ch) && curve_ids.contains_key(par) {
            cn_curves.entry(*ch).or_default().insert(prop.clone(), *par);
        } else if cnode_names.contains_key(par) && curve_ids.contains_key(ch) {
            cn_curves.entry(*par).or_default().insert(prop.clone(), *ch);
        }
    }
    for (cn_id, (model_id, prop)) in &cn_target {
        // Curves belonging to another take are ignored (multi-take files).
        if let (Some(sid), Some(cs)) = (selected_stack, cnode_stack.get(cn_id)) {
            if *cs != sid {
                continue;
            }
        }
        let Some(&mi) = model_ids.get(model_id) else { continue };
        let Some(axes) = cn_curves.get(cn_id) else { continue };
        let axis_idx = |k: &str| -> Option<usize> {
            if let Some(curve_id) = axes.get(k) {
                return curve_ids.get(curve_id).copied();
            }
            None
        };
        let (Some(cx), Some(cy), Some(cz)) = (axis_idx("d|X"), axis_idx("d|Y"), axis_idx("d|Z")) else { continue };
        let arr = [0usize, 1, 2].map(|i| Curve {
            t: raw_curves[[cx, cy, cz][i]].times.clone(),
            v: raw_curves[[cx, cy, cz][i]].values.clone(),
        });
        match prop.as_str() {
            "Lcl Translation" => raw_models[mi].model.t_curves = Some(arr),
            "Lcl Rotation" => raw_models[mi].model.r_curves = Some(arr),
            "Lcl Scaling" => raw_models[mi].model.s_curves = Some(arr),
            _ => {}
        }
    }
    // Preorder traversal (parents first)
    let n = raw_models.len();
    let mut children_of: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut roots: Vec<usize> = Vec::new();
    for (i, m) in raw_models.iter().enumerate() {
        match m.model.parent {
            Some(p) => children_of[p].push(i),
            None => roots.push(i),
        }
    }
    let mut order = Vec::with_capacity(n);
    let mut stack: Vec<usize> = roots.iter().rev().copied().collect();
    let mut seen = vec![false; n];
    while let Some(i) = stack.pop() {
        if seen[i] { continue; }
        seen[i] = true;
        order.push(i);
        for &c in children_of[i].iter().rev() {
            stack.push(c);
        }
    }
    let models: Vec<FbxModel> = raw_models.into_iter().map(|m| m.model).collect();
    // duration = max key time over all curves
    let mut dur = 0.0f32;
    for m in &models {
        for c in [&m.t_curves, &m.r_curves, &m.s_curves].into_iter().flatten() {
            for ax in c {
                if let Some(&last) = ax.t.last() { dur = dur.max(last); }
            }
        }
    }
    let mut clip = FbxClip {
        name: path.file_stem().and_then(|s| s.to_str()).unwrap_or("fbx").to_string(),
        take: selected_take,
        takes: take_names,
        duration_s: dur,
        models,
        order,
        world_rest: Vec::new(),
        units: 1.0,
    };
    // rest world matrices
    let mut wr = vec![Mat4::IDENTITY; clip.models.len()];
    for &i in &clip.order {
        let l = clip.models[i].local_matrix(None);
        wr[i] = match clip.models[i].parent {
            Some(p) => wr[p] * l,
            None => l,
        };
    }
    clip.world_rest = wr;
    Ok(clip)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(name: &str) -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("tools").join("quad_fixtures").join(name)
    }

    #[test]
    fn multi_take_fbx_requires_and_selects_takes() {
        let p = fixture("quaternius_dog.fbx");
        let e = load_fbx(&p, None).err().expect("multi-take FBX without take must fail");
        assert!(e.contains("DogArmature|Idle") && e.contains("DogArmature|Walking") && e.contains("--take"), "{e}");
        let w = load_fbx(&p, Some("Walking")).expect("Walking take");
        assert_eq!(w.take.as_deref(), Some("DogArmature|Walking"));
        assert_eq!(w.takes, vec!["DogArmature|Idle".to_string(), "DogArmature|Walking".to_string()]);
        assert!(w.duration_s > 0.1, "duration {}", w.duration_s);
        assert!(w.models.iter().any(|m| m.r_curves.is_some()), "Walking take has rotation curves");
        let i = load_fbx(&p, Some("DogArmature|Idle")).expect("Idle take");
        assert_eq!(i.take.as_deref(), Some("DogArmature|Idle"));
        assert!(i.models.iter().any(|m| m.r_curves.is_some()), "Idle take has rotation curves");
        let e2 = load_fbx(&p, Some("bogus")).err().expect("unknown take must fail");
        assert!(e2.contains("no take 'bogus'") && e2.contains("DogArmature|Walking"), "{e2}");
    }

    #[test]
    fn single_take_fbx_still_loads_without_take_selection() {
        let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("animation").join("Ymca_Dance.fbx");
        if !p.is_file() { return; }
        let c = load_fbx(&p, None).expect("YMCA loads without --take");
        assert!(c.takes.len() <= 1, "takes {:?}", c.takes);
        assert!(c.models.iter().any(|m| m.r_curves.is_some()));
        assert!(c.duration_s > 3.0, "duration {}", c.duration_s);
    }
}
