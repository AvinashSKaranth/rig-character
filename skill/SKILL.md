---
name: rig-character
description: Rig unrigged humanoid or quadruped .glb characters using vision-guided orthographic coordinate-grid renders, a 50% transparency self-correction loop, and automatic geodesic skin weights via the standalone rig-character CLI.
---

# Vision-Guided 3D Character Auto-Rigging

You orchestrate `rig-character`, a standalone headless Rust binary (no Python, Node.js, GPU, or GUI
required), to place a Mixamo-compatible humanoid skeleton inside an unrigged `.glb` mesh using
**visual ground truth** rather than blind coordinate guesses. All stdout is JSON; diagnostics go
to stderr; failures exit non-zero with `{"ok": false, "error": ...}`.

## 0. Runtime (cross-platform)

Use the OS-aware launcher in `skill/bin/`:
- **Windows:** `skill\bin\rig-character.cmd <command> ...` (or `skill\bin\rig-character.exe`)
- **macOS / Linux:** `skill/bin/rig-character <command> ...` (chmod +x if needed)

The launcher picks the prebuilt binary for your OS/arch from `skill/bin/`, or falls back to
RIG_CHARACTER env var, `rigcli/target/release/rig-character`, or `cargo build --release` from `rigcli/`.
The Mixamo `mixamo_65` / `mixamo_69` humanoid templates and the `quadruped_33` animal template
are compiled into every binary.

## 0.25 Identify the best skeleton template (before `prepare`)

Do **not** blindly default to `mixamo_65`. Run `rig-character inspect character/<input>.glb` first, check
whether the asset already has a skin (`skins`, `joint_count`, `joint_names`), and inspect the initial
silhouette/hands (use `rig-character render` or a quick `prepare` pass) to pick the best template:

| Character / asset | Best template | Why |
| --- | --- | --- |
| Humanoid with spread/individual fingers (Mixamo animations) | `mixamo_65` (embedded) | Standard 65-bone Mixamo hierarchy (5 fingers × 3 + end tips), best default for retargeting |
| Humanoid needing eyes, extra neck joint, or jaw | `mixamo_69` (embedded) | Adds `Neck1`, `LeftEye`, `RightEye`, `Jaw` over `mixamo_65` |
| Stylized/simple humanoid without fingers (mitten hands, low-poly) | Custom lightweight template (e.g. `rigcli/templates/chrono_22.json`-style) | Avoids 40 phantom finger bones inside a fused hand |
| Four-legged mammal (dog, wolf, fox, cat, horse) | `quadruped_33` (embedded) | 33-bone quadruped hierarchy (`paws,head` ROIs, species-tolerant `length_gate`, 4-beat gait) |
| Existing rig convention to preserve / match (e.g. AdvancedSkeleton) | Custom template JSON matching that hierarchy | Preserves exact bone names/proportions; validated automatically on load by `template_problems` |
| Unusual body plan (avian wings, multi-limbed, tailed biped) | Custom template JSON | State the limitation explicitly if no template fits; validate the JSON via `verify-rig --template <file>` |

State the chosen template and why (body plan, hand shape, existing skin, target animation clips) before running `verify` / `finish`.

## 0.5 Orientation: models that do not face +Z

Normalization only scales/centres; it never rotates. If the first grid render shows a side or
back profile, the asset faces ±X. Pass `--yaw <degrees>` to `prepare`, `render`, `verify`,
`overlay`, and `finish` (same value everywhere) to rotate the geometry about +Y before
normalizing:

- Model faces **+X** (front view shows its left/right profile facing screen-right, side view
  is face-on): **`--yaw -90`** (e.g. `judy_alvarez_...glb`).
- Model faces **-X**: `--yaw 90`. Model faces **-Z** (back): `--yaw 180`.

Hands are rarely identical between assets — read the zoomed hand ROI before placing fingers:
- T-pose palm-down, spread fingers (Judy): thumb toward +Z, fingers fan across Z.
- T-pose gauntlet *fist* (knight): thumb up, fingers curled side-by-side across Z inside the
  glove; lay finger chains through the curled finger mass, don't force a flat hand.
- A-pose arms down (business man): arm chain runs diagonally down-out (front view) and forward
  (side view); fingers point down/outward, so read finger joints from the **top** ROI view and
  their heights from the front ROI view.

## 1. Self-check + Prepare: inspect + prior + coordinate-grid views

Run the built-in pre-flight check first (fast, read-only, no files written):

```bash
rig-character selfcheck character/<input>.glb
```

It verifies: normalization matrix/inverse round-trip, positive finite scale, normalized AABB
(height = 2.0 m, feet on Y = 0, centered X/Z), per-view world→pixel framing of every vertex
(front/top/side must be in-frame, in front of the camera, and fill ≥50% of the canvas),
pixel→world→pixel round-trip, end-to-end rendered pixel occupancy, and — for already-rigged
inputs — inverse-bind invertibility, rest-pose consistency, and weight-row validity.
`"ok": false` exits non-zero; fix the failing check before rendering anything.

Then prepare the views:

```bash
rig-character prepare character/<input>.glb --work work/<name> --template mixamo_65
```

Writes `work/<name>/prior_rig.json` and renders `work/<name>/grid/{front,top,side}.png` + `meta.json`.
Use `--grid-step 0.05` for full body (default auto), `--views front,top,side`, and `--no-normalize`
only when the input is already in canonical meters (e.g. `swat.glb` benchmark).

**Built-in framing guard (first-time-right):** `render`, `overlay`, `prepare`, and `verify`
all run `verify_framing` on every view *before* writing PNGs. The camera bbox is always computed
from the same normalized vertices that are rendered, and each view records a `framing` report in
`meta.json` (`fill_x`, `fill_y`, `min_depth`, `max_roundtrip_error_px`). If any vertex projects
off-canvas, lands behind the camera, or the subject collapses below 50% canvas fill (e.g. a
coordinate-space mismatch like original-scale bbox vs normalized vertices), the CLI exits
non-zero with a `framing check [<view>]` error instead of emitting a bad image.

### Coordinate contract (CRITICAL — read `grid/meta.json` for exact camera bases)
- Canonical: `+Y` up, `+Z` forward (face direction), `+X` character's left, height `2.0 m`, feet on `Y=0`.
- **Front**: `H:+X V:+Y` — screen right is character's left.
- **Side**: `H:+Z V:+Y` — screen right is the direction the character faces. Narrow canvas matching depth.
- **Top**: `H:+X V:-Z` — **horizontal `+X` matches Front**, but **screen UP is `-Z`** and screen DOWN is `+Z`.
- Every grid cell has horizontal/vertical lines plus a diagonal forming connected right-angle
  triangles. Intersection labels are `in_plane_1,in_plane_2` in **world meters**.
- Views are auto-framed to their own silhouette aspect with uniform pixels-per-meter.
  **Always read the numeric labels**, never infer scale from pixel distances across views.

## 2. Visual inference (Front + Side + Top)

Open `grid/front.png`, `grid/side.png`, `grid/top.png`. Do **not** copy the prior blindly — it fails
badly on stylized proportions (measured **13.7% mean error** on `character.glb`).

For every joint in `prior_rig.json`:
1. Read `X,Y` from **Front**; read `Z` from **Top** and **Side** (cross-check both).
2. Top sign rule: a joint **below** the yellow `Z=0` axis has **positive Z**.
3. Bone joints sit at the **center of the limb cross-section**, not the silhouette edge.
4. Set `position: [x, y, z]` in grid world space and assign `confidence` (`0.0`–`1.0`).
   Anything `< 0.85` (especially fingers) triggers a mandatory zoomed ROI pass.

**Anatomical rules learned from benchmark:**
- Hips = pelvis volume center; UpLeg = hip sockets; Leg = knee crease; Foot = ankle center;
  ToeBase = ball of foot.
- Shoulder = clavicle near sternum; Arm = shoulder ball; ForeArm = elbow center; Hand = wrist center.
- Spine chain follows torso centerline, but **read its Z from Side view** — hoodies, backpacks, and
  asymmetric gear shift the torso center forward/backward.
- **Tip bones** (`*_End`, finger `*4`, `HeadTop_End`) carry no skin weights and may sit slightly
  outside the mesh (hats/hoods). Don't force them inside the silhouette.
- Left/Right pairs mirror in `X` unless `--asymmetric` is passed.

Write `work/<name>/rig.json` (full rig) or a **patch JSON** with only changed joints:
```json
{"joints": [{"name": "mixamorig:LeftForeArm", "position": [0.461, 1.446, -0.055], "confidence": 0.92}]}
```
Patches merge by joint name; correction passes stay tiny (`rig-character overlay --base work/<name>/rig.json --skeleton <patch.json>`).

## 3. Verify: 50% transparency + mandatory hand ROI + benchmark

```bash
rig-character verify character/<input>.glb --rig work/<name>/rig.json --work work/<name> \
  --template mixamo_65 --roi left_hand,right_hand --contact-sheet
```

Renders `verify/overlay_{front,top,side}.png` (mesh at 50% alpha, color-coded bones: cyan Left,
orange Right, green Center; occluded segments dimmed, internal bones visible), plus zoomed ROI
passes (`roi_*/overlay_*.png`, `0.01 m` grid for hands). **Top ROI is primary for fingers** —
in T/A-pose fingers overlap in Front view.

Also runs `check_rig` (symmetry, bone-length ratios, missing/unknown joints) and, if
`tools/<stem>_truth.json` or `--truth <file>` exists, prints a full accuracy benchmark.

Inspect `verify/contact_sheet.png` and every `roi_*/overlay_*.png` for centered bone octahedra,
elbow/knee crease alignment, and finger joints inside each individual finger. Emit a patch for
misaligned joints and repeat `verify`. **Max 4 passes** (BRD default); stop when major joints
≤2% of height, ROI finger joints ≤1%, and `rig_check_passed: true`.

**ROI lesson from `character.glb`:** leaving the 40 finger joints at the swat-derived prior gave
**16.4% mean finger error**; one zoomed Top-ROI inference pass cut it to **0.42%**, and a second
patch (thumb Z sign + Spine2 Z from Side) reached **0.15%**.

## 4. Finish: geodesic skin weights + export + validate

```bash
rig-character finish character/<input>.glb --rig work/<name>/rig.json \
  --out work/<name>/<name>_rigged.glb --template mixamo_65
```

Runs `bind --method heat` (geodesic surface weights, ≤4 normalized influences, valid `skin` +
`inverseBindMatrices` + `JOINTS_0`/`WEIGHTS_0`) and `validate`. Original textures, materials,
UVs, and node hierarchy are preserved; deterministic byte-identical output.

## 4.4 Verify-rig: structural skeleton checklist (run before shipping)

```bash
rig-character verify-rig work/<name>/<name>_rigged.glb --rig work/<name>/rig.json --template <tpl>
```

Audits the exported skeleton and fails (non-zero exit, `issues[]` with code + message) on:
`template_hierarchy` (template must be one tree with parent↔child backlinks, single root,
Neck→…→Head under the spine chain, Left/Right pairs present — templates are also validated at
load time by every command), `skin_definition` (IBM count/invertibility), `joint_hierarchy`
(single root, all joints reachable, parents match the template, no missing joints),
`bone_layout` (joints inside the mesh bounds, bone lengths vs template ratios, tip helpers
skipped), `mesh_joint_space` (dominant vertices cluster around their bone and joints lie inside
the skinned mesh: catches vertex accessors in the wrong coordinate space), `weights`
(unweighted vertices, sums ≠ 1, bad joint indices), `rest_pose` (informational) and `rig_json`
(missing/unknown joints, bone-length outliers when `--rig` given). For `kind: "quadruped"`
templates `template_hierarchy` also requires both sides' front/hind legs, paws, tail and a `Neck`
joint; `length_gate` in the template JSON widens the bone-length gate for species differences
(`quadruped_33`: `[0.25, 0.02, 3.5, 0.05]`).

## 4.5 Animate: walk-cycle smoke test

```bash
rig-character animate work/<name>/<name>_rigged.glb --out work/<name>/anim --frames 24 --width 512 --height 512 --cols 6 \
  [--mp4 work/<name>/anim/walk.mp4] [--yaw -90] [--view q34|front|side|top] [--embed work/<name>/<name>_rigged.glb] \
  [--fbx <clip.fbx> [--take <name>] | --glb <clip.glb> --clip <name>] [--fail-on-stretch <pct>]
```

**Clip sources.** `--glb <clip.glb> --clip <name>` plays a glTF animation embedded in a GLB (e.g.
`--glb tools/quad_fixtures/quaternius_husky.glb --clip Walk`, or the Khronos fox `Walk`/`Run`/
`Survey`); the JSON `glb` block lists `takes`, `matched` (`clip_bone` → `joint`), unmatched clip
bones and rig joints. `--fbx <clip.fbx>` plays a binary FBX 7.x clip; if the file has several
animation takes, `--take <name>` is required (`--take Walking` also matches
`DogArmature|Walking`). With neither, a built-in loop is generated: humanoid walk for humanoid
rigs, **4-beat quadruped walk** (hind-left → front-left → hind-right → front-right, knee/hock flex,
spine sway, head bob, tail sway) when the rig has front + hind leg joints (`"kind": "quadruped"`).
`--fail-on-stretch <pct>` exits non-zero when `edges_gt_3x_pct` exceeds the threshold (`ok:false`,
`gate` in the JSON).

**Real animation test (`--fbx <clip.fbx>`) — preferred smoke test.** Applies a binary FBX 7.x
clip (e.g. `animation/Ymca_Dance.fbx`) to the rig: Mixamo/AdvancedSkeleton bone names are mapped
to the rig's joints, FBX world-rotation deltas are retargeted to local FK rotations (conjugated
by `--yaw` for non-+Z-facing models), Hips root motion is scaled to the rig's hip height, and
`--frames` samples across the clip into a contact sheet. No MP4 needed:

```bash
rig-character animate work/<name>/<name>_rigged.glb --fbx animation/Ymca_Dance.fbx \
  --out work/<name>/anim_ymca --frames 24 --width 384 --height 512 --cols 6 --yaw -90
```

Any warping in the contact sheet (fans at hands/shoulders, slabs from the torso, cloth stuck to
a limb) means the rig is not deforming correctly — check the JSON `fbx.matched` mapping first,
then `metrics.worst_edge` / `per_frame[].worst_edge` (rest position + weights of the two vertices
at the worst-stretched edge) to locate the offending joint weights. Verified fixes worth
knowing: skinned vertices must be baked in world-rest space (glTF ignores the mesh node
transform); custom/Mixamo templates must form ONE hierarchy with child→parent backlinks (a
missing Neck→Head link splits collar weights between `Head` and `Spine2` and tears the neck);
exported joint nodes need parent-relative transforms; FBX deltas need conjugation by the joint's
own rest world rotation and by `--yaw`.

**Built-in walk cycle** (no `--fbx`): FK-poses the rigged GLB with a 1.2 s in-place walk loop
(left/right contact + passing, arms lowered from the rest pose and swung opposite to the legs),
renders PNG frames + contact sheet, encodes an **MP4** with `--mp4` (self-contained H.264 I_PCM +
MP4 muxer) and `--embed` writes the clip into the GLB as a glTF animation (`walk`, 8 rotation
channels). JSON reports `matched_bones`/`fbx` info or `animated_joints`/`arm_lower_deg`,
per-frame metrics, `video` and `metrics.verdict`:

- `max_edge_stretch` / `edges_gt_2x_pct` / `edges_gt_3x_pct` — edges (≥4 mm rest) stretched by
  LBS. Small isolated peaks at 4 mm crease edges are normal; broad `edges_gt_3x` or a large
  `max_elongation_m` means weights are torn between bones.
- `unweighted_vertices` must be 0; `edges_gt_3x_pct` near 0 and `max_elongation_m` ≈ 0.1–0.2 m
  indicate clean deformation.
- Quadruped rigs additionally report `quadruped.paws[]` (measured at the toe joints):
  `rest_height_m`, `max_drop_below_rest_m` (paw going lower than its rest height = ground
  penetration), `max_lift_m`, `contact_frames`, `stance_slide_world_m`, `stance_slide_body_m`.

Read the contact sheet: every joint must bend at its anatomical pivot (elbow/knee/hip/shoulder),
no limb or clothing panel may stretch into a membrane, and held props/cloth must stay attached.
Known failure modes of the geodesic weight solver that this check exposes: loose oversized
clothing around limbs (jacket sleeves), long capes claimed by arm/leg bones, and held props
whose far end falls back to the nearest limb bone.

## 4.6 Quadruped workflow (`quadruped_33`)

Quadrupeds use the same commands with `--template quadruped_33` (33 joints: `Hips → Spine →
Spine1 → Chest → Neck → Head → HeadTop_End`; per side `FrontShoulder → FrontUpperArm →
FrontLowerArm → FrontPaw → FrontToe` under `Chest` and `HindUpperLeg → HindLowerLeg → HindFoot →
HindToe` under `Hips`; `Tail1..4`; `Ear1/Ear2` per side). `kind: "quadruped"`, default ROIs
`paws,head`, wide `length_gate`.

- **Views:** the **side view is the primary inference view** (front sees the muzzle and chest
  head-on, top sees the back). Read `Z` (body length) and `Y` from side, `X` from front/top.
  Standing rest pose, +Z facing (fixtures both face +Z).
- **Anatomy:** `Hips` = pelvis top/croup, `Chest` = withers (last spine joint before the neck),
  `Neck` = base of neck, `Head` = skull centre behind the ears, `HeadTop_End` = nose tip (tip
  helper, not skinned); `FrontShoulder` = top of shoulder blade (withers side), `FrontUpperArm` =
  shoulder joint, `FrontLowerArm` = elbow, `FrontPaw` = wrist/carpus (above the paw), `FrontToe` =
  toe base; `HindUpperLeg` = hip socket, `HindLowerLeg` = knee/stifle, `HindFoot` = hock,
  `HindToe` = toe base; tail bones follow the tail centreline; ears point up/outward.
- **ROI:** `--roi paws` (default with `head`) zooms all four paws at the 0.01 m grid; named
  clusters `front_paws`, `hind_paws`, `left_paws`, `tail`, `ears` are available.
- **Verifier:** `verify-rig` + load-time template validation cover the quadruped invariants
  (single root, backlinks, Neck→Head under the spine chain, both sides' legs/paws, tail, symmetry).
- **Fixtures:** `tools/quad_fixtures/` holds the vendored CC0 / CC-BY-4.0 test assets (see
  `SOURCES.md`, `THIRD_PARTY_NOTICES.md`); `tools/strip_rig.py` makes unrigged meshes,
  `tools/quad_map_truth.py` maps a fixture rest skeleton to `quadruped_33` (rig + truth JSON).
- **Animation:** `--glb tools/quad_fixtures/<animal>.glb --clip Walk|Gallop|Run|Idle` retargets
  quadruped clips (template-aware canonical mapping: Quaternius `.L/.R` names — `BackLeg`=thigh,
  `BackUpperLeg`=shin, `BackLowerLeg`=hock/paw — and Khronos `b_LeftUpperArm_09` names; spine /
  neck / tail / ear chains sampled by index); `--fbx animal.fbx --take Walking` for multi-take FBX.

```bash
rig-character prepare work/quad_husky/husky_unrigged.glb --work work/quad_husky --template quadruped_33
rig-character verify  work/quad_husky/husky_unrigged.glb --rig work/quad_husky/rig.json --work work/quad_husky \
               --template quadruped_33 --truth tools/quaternius_husky_quad_truth.json --contact-sheet
rig-character finish  work/quad_husky/husky_unrigged.glb --rig work/quad_husky/rig.json \
               --out work/quad_husky/husky_rigged.glb --template quadruped_33
rig-character verify-rig work/quad_husky/husky_rigged.glb --rig work/quad_husky/rig.json --template quadruped_33
rig-character animate work/quad_husky/husky_rigged.glb --glb tools/quad_fixtures/quaternius_husky.glb \
               --clip Walk --out work/quad_husky/anim_clip_walk --view side --fail-on-stretch 1.0
```

## 5. Benchmark / skill improvement

```bash
rig-character truth  character/<input>.glb --out tools/<name>_truth.json
rig-character benchmark --rig work/<name>/rig.json --truth tools/<name>_truth.json \
  [--meta work/<name>/verify/meta.json] [--prior work/<name>/prior_rig.json]
rig-character compare-weights character/<input>.glb work/<name>/<name>_rigged.glb
```

`benchmark` reports mean/median/max error as % of height, 25 major vs 40 finger joints,
per-region errors, and the 15 worst joints — use those to refine grid density, ROI framing,
and prompt guidance. Template reference priors were calibrated from `swat.glb`, so treat swat
as calibration and `character.glb` / `chrono.glb` as held-out benchmarks.

## Low-level CLI reference

```
rig-character selfcheck <input.glb> [--width 1024] [--height 1024] [--yaw <deg>]
rig-character verify-rig <rigged.glb> [--rig <rig.json>] [--template <name|file>]
rig-character inspect  <input.glb> [--out <meta.json>]
# --yaw <deg> is accepted by selfcheck / render / overlay / prepare / verify / finish (default 0)
rig-character prepare  <input.glb> --work <dir> --template <tpl> [--yaw -90] [--grid-step 0.05]
rig-character init-rig --template mixamo_69 --out <rig.json>
rig-character render   <input.glb> --template <tpl> --views front,top,side --grid tri-right --grid-step 0.05 --out <dir> [--roi <name|bbox:...>]
rig-character overlay  <input.glb> --skeleton <rig_or_patch.json> [--base <rig.json>] --alpha 0.5 --out <dir> [--contact-sheet] [--asymmetric]
rig-character bind     <input.glb> --skeleton <rig.json> --out <rigged.glb> [--asymmetric]
rig-character validate <rigged.glb>
rig-character animate  <rigged.glb> --out <dir> [--fbx <clip.fbx> [--take <name>] | --glb <clip.glb> --clip <name>] [--frames 24] [--cols 6] [--mp4 <walk.mp4>] [--embed <rigged.glb>] [--yaw <deg>] [--view q34|front|side|top] [--fail-on-stretch <pct>]
# templates: mixamo_65, mixamo_69 (embedded humanoids), quadruped_33 (embedded quadruped), custom JSON files
# verify --roi defaults to the template's default_rois (left_hand,right_hand | paws,head)
```
