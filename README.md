# Vision-Guided 3D Character Auto-Rigging

Implementation of the BRD in [`input.md`](input.md): a single standalone Rust binary (`rig-character`)
driven by an Agent Skill (`skill/SKILL.md`) that infers a Mixamo-compatible humanoid skeleton
from orthographic coordinate-grid renders and self-corrects with a 50% transparency overlay loop.

**Zero runtime dependencies** — no Python, Node.js, GPU, display server, or GUI required.

## Install

Install the agent skill directly from GitHub with [`skills`](https://github.com/vercel-labs/skills):

```bash
# Install into the current project (auto-detects supported agents)
npx skills add AvinashSKaranth/rig-character

# Install globally for specific agents without prompts
npx skills add AvinashSKaranth/rig-character --skill rig-character -g -a claude-code -y

# Preview available skills without installing
npx skills add AvinashSKaranth/rig-character --list
```

> **Note:** The skill bundles prebuilt `rig-character` binaries for Windows (`x86_64`) and Linux
> (`x86_64`, static musl) inside `skill/bin/`. On macOS, build once with `cd rigcli && cargo build --release`
> and copy the binary to `skill/bin/rig-character-macos-$(uname -m | sed s/arm64/aarch64/)`.

## How to use

### With an AI agent (skill)

Once installed, ask your shell- and vision-enabled agent to rig an unrigged `.glb`:

```text
Use the rig-character skill to rig character/hero.glb and save the output to work/hero/hero_rigged.glb.
```

The agent follows `skill/SKILL.md`:
1. Runs `rig-character selfcheck` and `inspect`, then selects the best skeleton template (`mixamo_65`, `mixamo_69`, `quadruped_33`, or a custom template JSON) based on body plan and hand shape.
2. Renders orthographic coordinate-grid views (`front`, `top`, `side`) with `prepare` (adding `--yaw` if the model does not face `+Z`).
3. Reads the numeric grid coordinates, writes `rig.json`, and runs `verify` for 50% transparency overlays + zoomed ROI passes (hands/fingers or paws/head).
4. Iterates with patch overlays (`overlay --base rig.json --skeleton patch.json`) until joints align, then runs `finish`, `verify-rig`, `validate`, and an `animate` smoke test.

### Direct CLI usage

See [Quick start (no Python)](#quick-start-no-python) below.

## Layout

| Path | Purpose |
| --- | --- |
| `rigcli/` | Rust CLI crate (all low-level + orchestration + benchmark commands) |
| `rigcli/templates/` | `mixamo_65.json` / `mixamo_69.json` / `quadruped_33.json` (compiled into the binary) + `chrono_22.json`, `suit_74.json`, `business_man_63.json` |
| `skill/SKILL.md` | Runnable Agent Skill instructions (coordinate contract, visual loop, ROI rules, quadruped workflow) |
| `skill/bin/` | Embedded binaries + OS-aware launchers (`rig-character`, `rig-character.cmd`, `rig-character.exe`) |
| `tools/quad_fixtures/` | Vendored quadruped test fixtures (3 GLBs + 1 FBX, CC0 / CC-BY-4.0) with `SOURCES.md`; `THIRD_PARTY_NOTICES.md` at the root |
| `tools/*.py` | Optional reference/development scripts (not needed to run the skill): `gen_quadruped_template.py` (`quadruped_33` calibration), `make_template.py` (humanoid templates), `quad_map_truth.py` (fixture → truth/rig), `strip_rig.py` (strip skin/animations). `tools/*_truth.json` are benchmark ground truths |
| `.gitignore` | Ignores `animation/` (Mixamo FBX library), `work/` (generated outputs), `rigcli/target/`, Python caches |
| `work/`, `bench/` | Benchmark runs and generated outputs (`work/quad_fox`, `work/quad_husky`) |
| `docs/quadruped-plan.md` | Quadruped research notes + implementation plan |

## Cross-platform binaries (`skill/bin/`)

| File | Platform | Notes |
| --- | --- | --- |
| `rig-character-windows-x86_64.exe` | Windows x86_64 | Prebuilt, static MSVC |
| `rig-character-linux-x86_64` | Linux x86_64 | Prebuilt, static musl (`7F 45 4C 46` ELF) |
| `rig-character-macos-aarch64` / `rig-character-macos-x86_64` | macOS | Build on a Mac (Apple SDK required for cross-compiling) |
| `rig-character` | macOS / Linux | POSIX launcher: `RIG_CHARACTER` → platform binary → `cargo build` |
| `rig-character.cmd` | Windows | CMD launcher: `RIG_CHARACTER` → platform binary → `cargo build` |

To add a macOS binary, run on the target Mac:
```bash
cd rigcli && cargo build --release
cp target/release/rig-character ../skill/bin/rig-character-macos-$(uname -m | sed s/arm64/aarch64/)
```
(`uname -m` returns `arm64` for Apple Silicon → `aarch64`, or `x86_64` for Intel.)

The Rust source uses only `std` + portable crates (`clap`, `glam`, `serde_json`, `tiny-skia`,
`image`) — no OS-specific APIs. All binary logic, templates, and benchmark scoring are compiled
in, so a single binary works anywhere on its platform.

## Built-in framing guard & `selfcheck`

A camera-framing bug was found while rigging `chrono.glb`: the camera AABB was computed from
original-scale positions while vertices were transformed into normalized space (height 2.0 m), so
small assets rendered as a collapsed, cropped sliver. The fix is enforced inside the CLI so it
fails on the first run instead of producing bad images:

- `render_views` computes the framing AABB from the **normalized** vertices it actually draws
  (ROI views frame their ROI box and bound-check its corners).
- `verify_framing` runs on every view **before** any PNG is written: camera basis orthonormality
  and handedness, finite projections, every point in front of the eye, every point inside the
  canvas (±1.5 px), pixel→world→pixel round-trip ≤ 0.05 px, and ≥50% canvas fill on full-body
  views. Failure returns a `framing check [<view>]` error and a non-zero exit.
- Each rendered view embeds its `framing` report (`fill_x`, `fill_y`, `min_depth`,
  `max_roundtrip_error_px`) in `meta.json`.
- `rig-character selfcheck <input.glb>` runs the whole pre-flight: normalization inverse, positive scale,
  normalized AABB (height 2.0, feet Y=0, centered X/Z), per-view framing, end-to-end rendered
  pixel occupancy, and skin sanity (IBM invertibility, rest-pose consistency, weight rows) for
  already-rigged inputs. `"ok": false` exits non-zero. Unit tests in `render.rs` (`cargo test`)
  reproduce the original coordinate-space mismatch and assert the guard rejects it.

## Structural rig verifier (`rig-character verify-rig`) + template validation

Every failure mode found while rigging the sample characters is now an automatic check, so a
broken skeleton/rig is flagged as an issue instead of shipping silently:

```bash
rig-character verify-rig work/<name>/<name>_rigged.glb [--rig work/<name>/rig.json] [--template <name|file>]
```

JSON result: `{ ok, failed, checks: [{name, ok, detail}], issues: [{code, message}], next }`;
non-zero exit on any failed check. Checks:

| Check | What it flags |
| --- | --- |
| `template_hierarchy` | broken template: duplicate names, missing parents/children, child↔parent backlink mismatch, not exactly one root, unreachable joints / cycles, **`Head` not a descendant of a `Neck` joint or the spine chain** (the mixamo_65 bug), missing Left/Right symmetry partners (`Left…`, `_L`, `.L`, `-L`, `Right…`); for `kind: "quadruped"` templates additionally: Left/Right front-leg joints, Left/Right hind-leg joints, Left/Right paws, tail joints and a `Neck` joint must exist |
| `skin_definition` | missing skin, IBM count ≠ joints, non-invertible inverse bind matrices |
| `joint_hierarchy` | exported joint nodes form >1 root hierarchy or contain unreachable joints/cycles; joint parents differ from the template; template joints missing from the skin |
| `bone_layout` | joints outside the mesh bounds; bone lengths outside template proportions (skips leaf tip helpers like `HeadTop_End`, `*_End`, finger `*4`); the gate is per template (`length_gate: [low_mult, low_slack, high_mult, high_slack]`, humanoid default *1.6/+0.01 and *0.45/−0.01, `quadruped_33` uses a wider species-tolerant gate) |
| `mesh_joint_space` | **skinned vertices in a different coordinate space than the joints** (unbaked accessors): dominant-vertex centroid too far from its bone segment, or joints outside the skinned mesh bounds |
| `weights` | unweighted vertices, weight rows not summing to 1, negative weights, joint indices out of range |
| `rest_pose` | informational `M_joint × IBM` deviation (posed exports may differ) |
| `rig_json` | with `--rig`: missing/unknown joints and bone-length outliers vs the template |

Additionally, **`load_template` enforces the template contract everywhere**: `init-rig`,
`prepare`, `verify`, `finish`, `overlay`, `bind` and `verify-rig` all fail with the list of
structural problems if a template has a broken hierarchy (e.g. `template 'mixamo_65' has 3
structural problem(s): expected exactly 1 root joint, found 2: ["mixamorig:Hips",
"mixamorig:Head"]; Head joint is not a descendant of any Neck joint; ...`).

Verified against synthetic breakages: a template with the old `Neck`/`Head` link removed →
`template_hierarchy` fails (and every template-using command errors); a rigged GLB whose
POSITION accessors were scaled 2× (vertex-space mismatch) → `mesh_joint_space` + `bone_layout`
fail; a rigged GLB with absolute joint translations nested under parents (old hierarchy bug) →
`bone_layout` flags joints outside the mesh and implausible bone lengths. All seven shipped rigs
(suit, chrono, business_man, knight, judy, character, swat) pass `verify-rig` with 0 issues.

## Animation smoke tests (`rig-character animate`)

Rest-pose overlay is not enough to prove a rig works: joints can sit perfectly on the mesh while
skin weights, the exported node hierarchy or the vertex coordinate space break as soon as
anything moves. `rig-character animate` applies an animation to a rigged GLB with CPU linear blend
skinning, renders PNG frames + a contact sheet (and optionally an MP4), and measures per-frame
**edge stretch** (edges ≥4 mm rest length: max stretch, % edges >2× / >3×, max elongation in
metres, vertex movement, unweighted vertices).

**Real FBX clips — `--fbx <clip.fbx>`** (e.g. `animation/Ymca_Dance.fbx`; binary FBX 7.x, read by
a built-in parser, no FBX SDK): Mixamo/AdvancedSkeleton bone names are mapped onto the rig's
joints, each matched bone's FBX world-rotation delta is converted to a local FK rotation
(`Q = R_j⁻¹ · D_parent⁻¹ · D_j · R_j`, conjugated by `--yaw` so +X-facing models keep their own
frame), and Hips root translation is scaled by hip-height ratio. 24 frames are sampled across the
clip and rendered into `contact_sheet.png`. Use it to see whether a rig warps under real motion:

```bash
rig-character animate work/<name>/<name>_rigged.glb --fbx animation/Ymca_Dance.fbx \
  --out work/<name>/anim_ymca --frames 24 --width 384 --height 512 --cols 6 --yaw -90
```

**Built-in walk cycle** (default, no FBX): 1.2 s loop (left-foot contact → passing → right-foot
contact → passing; arms automatically lowered from the rest pose to a relaxed hang — T-pose rigs
≈75°, A-pose ≈30°, already-hanging arms ≈0° — and swung opposite to the legs; counter-rotating
shoulders, slight lean, head bob). `--mp4 <file>` encodes an MP4; `--embed <glb>` writes the clip
into the GLB as a glTF animation (`walk`, or `fbx:<name>` with rotation + Hips translation channels).

**MP4 output is dependency-free**: `rigcli/src/video.rs` contains a minimal H.264 Constrained
Baseline encoder (every frame an IDR picture made of I_PCM macroblocks, BT.601 YUV 4:2:0) and an
ISO BMFF (MP4) muxer. Decoded with ffmpeg/OpenCV at 24 frames @ 20 fps, worst mean pixel error
vs the rendered PNGs is 1.3/255 (YUV 4:2:0 rounding only). Frames whose size is not a multiple
of 16 are edge-padded to the next macroblock boundary (e.g. 507 → 512 rows).

**Bugs this feature caught (all fixed):**

1. *Wrong joint pivots* — `attach_skin` nested child joints under their parent while giving them
   absolute translations. Rest pose still rendered (`M_joint × IBM = I`) and validate/selfcheck
   passed, but every animated rotation swung children around the wrong pivot. Joint nodes now
   store parent-relative transforms (`local = W_parent⁻¹ · W_joint`).
2. *Skinned vertex space* — glTF ignores the mesh node transform for skinned meshes, yet the
   exported POSITION accessors still held raw mesh-local data. For assets whose mesh nodes sit
   under scaled/rotated hierarchies (Judy: 0.5× Sketchfab hierarchy; business man: 0.1× + 180°
   yaw), vertices lived in a different space than the world-space joints/IBMs, so rotations
   pivoted at the wrong point — Judy's raised hands exploded into fans and business_man's jacket
   sleeves tore open. `finish` now bakes world-rest POSITION/NORMAL accessors (un-yawed) into
   the exported skinned mesh, so skinning pivots exactly at the joints for any input hierarchy.
3. *FBX retargeting* — the local FK delta must be conjugated with the joint's own rest world
   rotation (`R_j⁻¹ (D_parent⁻¹ D_j) R_j`), and with `--yaw` the FBX world deltas must be
   converted into the target model's frame (`C⁻¹ D C`). Both were wrong at first (Judy's
   spine collapsed onto one bone; her arms bent sideways).
4. *Skin weights* — vertices on the back of the hand were 50/50 forearm/hand because the Hand
   bone kernel was tiny; hand bones now seed a palm-sized region, and a 3-iteration Laplacian
   weight smoothing pass widens joint blends (shoulder/elbow/knee) so thick clothing bends
   smoothly instead of tearing. Weight agreement with the reference rigs improved:
   suit 0.575 L1 / 72.5%, character 0.490 / 79.5% shared, swat 0.714 / 64.8%.
5. *Broken `mixamo_65` template link* — `Neck` had no children and `Head` had `parent: null`
   (the Neck→Head link was lost when the 65-joint template was trimmed from swat), so the rig
   exported with two roots (`Hips`, `Head`), `Neck` got a tiny tip kernel, and neck/collar/scarf
   geometry was split directly between `Head` and `Spine2`. Under the YMCA clip (head turns vs
   torso) Judy's scarf tore across her face. The template now links `Neck → Head`
   (`length_ratio` 0.048) and all five templates pass a hierarchy consistency check (single
   root, parent/child backlinks).

**Clip sources.** `--fbx <clip.fbx> [--take <name>]` for binary FBX (`--take` selects one
`AnimationStack` in multi-take files — e.g. Blender exports with `Idle` + `Walking`; without it a
multi-take file fails with the list of takes); `--glb <clip.glb> --clip <name>` for glTF animations
embedded in a GLB (the Khronos sample Fox `Survey`/`Walk`/`Run` and the Quaternius animal clips
`AnimalArmature|Walk`, `Gallop`, `Idle`, …); or no clip for the built-in cycle (humanoid walk, or a
**quadruped 4-beat lateral walk** when the rig has front + hind leg joints). `--fail-on-stretch <pct>`
makes the command exit non-zero when the `% edges > 3×` metric exceeds the threshold (`ok: false`,
`gate` object in the JSON). Quadruped rigs also get a `quadruped` block with per-paw ground-contact
metrics (`max_drop_below_rest_m`, `max_lift_m`, `contact_frames`, `stance_slide_world_m`,
`stance_slide_body_m`).

### YMCA Dance FBX check results (`--fbx animation/Ymca_Dance.fbx`, 24 frames over 4.5 s, contact sheet only)

| Asset | Matched bones | Edges >3× | Max elongation | Read |
| --- | ---: | ---: | ---: | --- |
| `male_character_in_suit.glb` | 63 | 0.41% | 0.09 m | clean full YMCA dance (arms overhead, hands to head, lean, crouch) |
| `business_man_model__rigged__free.glb` | 43 | 0.36% | 0.11 m | clean dance on the body+finger subset (spine/neck helper segments skipped) |
| `judy_alvarez_…glb` | 63 | 1.17% | 0.11 m | clean after the vertex-space + Neck→Head template fix; hands, head and scarf intact |
| `knight_medieval_character_t-pose.glb` | 63 | 2.82% | 0.40 m | body/joints dance correctly; **cape** is claimed by arm/leg bones and stretches |
| `chrono.glb` | 22 | 3.91% | 0.80 m | body dances; **swords/coat** are partly bound to legs and bend with them |

Known limitation surfaced by the animation check: the geodesic weight solver is calibrated for
local weights, so long-range attachments (a cape, held swords, a loose coat) are claimed by the
nearest limb bone and deform when that limb moves. This needs dedicated cloth/prop bones or a
long-range propagation pass; the built-in walk cycle produces comparable numbers
(`work/<name>/anim/walk.mp4`: suit 0.24%, judy 0.63%, knight 0.78%, chrono 0.77%,
business_man 1.21% edges >3×).

## Quadruped support (`quadruped_33` template + glTF clip retargeting)

The same CLI, verifier and animation pipeline now work for four-legged characters. Full research
notes and the plan are in [`docs/quadruped-plan.md`](docs/quadruped-plan.md); sources and licenses
of every fixture are in [`tools/quad_fixtures/SOURCES.md`](tools/quad_fixtures/SOURCES.md) and
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

**Where the quadruped clips come from** (Mixamo has no quadrupeds — humanoid only):

| Fixture | License | Contents | Used as |
| --- | --- | --- | --- |
| `tools/quad_fixtures/khronos_fox.glb` | model CC0; rig+anim **CC-BY-4.0** (attribution in `THIRD_PARTY_NOTICES.md`) | 24 joints, 3 embedded clips: `Survey` 3.42 s, `Walk` 0.71 s, `Run` 1.16 s | GT skeleton (22 scored joints) + unrigged test mesh + clips |
| `tools/quad_fixtures/quaternius_fox.glb` | **CC0** (Quaternius) | 12 clips (`Walk`, `Gallop`, `Idle`, …), 27 matched deform bones | `quadruped_33` calibration + cross-species clips |
| `tools/quad_fixtures/quaternius_husky.glb` | **CC0** | 12 clips, denser mesh (3900 verts) | second canine: GT skeleton (27 scored joints) + clips |
| `tools/quad_fixtures/quaternius_horse.glb` | **CC0** | 12 clips, long-legged proportions | proportion stress fixture |
| `tools/quad_fixtures/quaternius_dog.fbx` | **CC0** (Animal Pack Vol. 2) | binary FBX with 2 takes (`DogArmature|Idle`, `DogArmature|Walking`) | FBX multi-take selection test — bones are generic `Bone.001…`, so it cannot be name-retargeted |

(Truebones ZOO is paid / no-resale and MANN Dog mocap is CC BY-NC — neither is vendored.)

**Template `quadruped_33`** (embedded in the binary, calibrated on the Quaternius fox rest pose,
height 2.0, facing +Z): `Hips → Spine → Spine1 → Chest → Neck → Head → HeadTop_End` (7);
`FrontShoulder/FrontUpperArm/FrontLowerArm/FrontPaw/FrontToe` ×2 (10);
`HindUpperLeg/HindLowerLeg/HindFoot/HindToe` ×2 (8); `Tail1..4` (4); `Ear1/Ear2` ×2 (4). 11
symmetry pairs, `kind: "quadruped"`, `default_rois: ["paws", "head"]`, species-tolerant
`length_gate: [0.25, 0.02, 3.5, 0.05]`.

```bash
# unrigged quadruped mesh (fixture with skin/animations stripped by tools/strip_rig.py)
rig-character prepare work/quad_fox/fox_unrigged.glb --work work/quad_fox --template quadruped_33
# write work/quad_fox/rig.json, then:
rig-character verify  work/quad_fox/fox_unrigged.glb --rig work/quad_fox/rig.json --work work/quad_fox \
               --template quadruped_33 --truth tools/khronos_fox_quad_truth.json --contact-sheet
rig-character finish  work/quad_fox/fox_unrigged.glb --rig work/quad_fox/rig.json \
               --out work/quad_fox/fox_rigged.glb --template quadruped_33
rig-character verify-rig work/quad_fox/fox_rigged.glb --rig work/quad_fox/rig.json --template quadruped_33
# animation smoke tests: built-in quadruped walk, glTF clips, or FBX with a take
rig-character animate work/quad_husky/husky_rigged.glb --out work/quad_husky/anim_walk --view side
rig-character animate work/quad_husky/husky_rigged.glb --glb tools/quad_fixtures/quaternius_husky.glb \
               --clip Walk --out work/quad_husky/anim_clip_walk --view side
rig-character animate work/quad_husky/husky_rigged.glb --glb tools/quad_fixtures/khronos_fox.glb \
               --clip Walk --out work/quad_husky/anim_khronos_walk --view side
```

**What changed under the hood**

- *Templates*: optional `kind` ("humanoid" | "quadruped"), `default_rois`, `length_gate`;
  `template_problems` learns `.L/.R`/`_L`/`-L` symmetry markers, `chest/torso/back` spine tokens and
  quadruped invariants (both sides' front/hind legs, paws, tail, Neck). Leaf bones (toe tips, ear
  tips) now point away from their parent instead of back at it.
- *ROI*: clusters `paws`, `front_paws`, `hind_paws`, `tail`, `ears`, `muzzle` and `.L/.R` side
  tags; `verify --roi` defaults to the template's `default_rois` (`paws,head` for `quadruped_33`,
  `left_hand,right_hand` for humanoids); paw ROIs use the 0.01 m grid step.
- *Skinning*: paw/toe bones seed paw-sized regions (`FrontPaw`/`HindFoot` like the palm kernel;
  `FrontToe`/`HindToe` slightly smaller). The rest of the geodesic solver is unchanged.
- *Clip retargeting*: FBX and glTF clips are sampled to per-frame world matrices and share one
  retargeting core (`Q_local = R_j⁻¹ · D_parent⁻¹ · D_j · R_j`). A template-aware quadruped canonical
  table maps Mixamo-style `.L/.R`, Quaternius (note: `BackLeg`=thigh, `BackUpperLeg`=shin,
  `BackLowerLeg`=hock/paw; `Body` is skipped and used as root motion) and Khronos Fox names
  (`b_LeftUpperArm_09`, `b_LeftLeg01_015`, …); spine/neck/tail/ear chains are sampled by index onto
  the target chain; root motion comes from the highest translation-animated ancestor of the hips.
  Quadruped rigs are auto-detected from joint names, so humanoid rigs keep the old mapping.
- *Built-in gait*: 4-beat lateral-sequence walk (hind-left → front-left → hind-right → front-right),
  knee/hock flex during the forward swing, spine sway, head bob, tail sway.
- *Metrics*: the edge-stretch metrics are unchanged; quadruped rigs add per-paw contact metrics
  (stats measured at the toe joints) and `--fail-on-stretch <pct>` turns the `% >3×` metric into a
  non-zero exit gate.

**Auto-rig results** (`rig.json` = fixture rest skeleton mapped onto the 33 template joints via
`tools/quad_map_truth.py`, mirror-symmetrised; truth = the raw mapped source joints, so the
benchmark shows the cost of symmetrisation):

| Asset | Verts / tris | Rig check | Benchmark (prior → rig) | Scored joints | Validate | `verify-rig` |
| --- | --- | --- | --- | --- | --- | --- |
| Khronos Fox | 1728 / 576 | passed, symmetry error 0.0003 | 11.84% → **0.000%** | 22/22 within 1% | 0 / 0 | ok, 0 issues |
| Quaternius Husky | 3900 / 1920 | passed, symmetry error 0.0 | 26.06% → **0.769%** (max 4.26% `Tail4`, 19/27 within 1%) | 27 | 0 / 0 | ok, 0 issues |

**Animation results** (24 frames, side view 384×512, contact sheets in `work/quad_*/anim_*/`):

| Rig | Clip | Matched | Max stretch | Edges >3× | Max elong. | Paws: drop / lift / contact frames |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Husky | built-in quadruped walk | — | 1.55× | 0% | 0.06 m | ≤0.024 m / 0.09–0.33 m / 17, 17, 7, 7 |
| Husky | Quaternius Husky `Walk` | 27 | 2.06× | 0% | 0.13 m | ≤0.040 m / 0.10–0.14 m / 15, 15, 16, 16 |
| Husky | Quaternius Husky `Gallop` | 27 | 2.33× | 0% | 0.17 m | ≤0.097 m / 0.27–0.34 m / 11, 5, 8, 8 |
| Husky | Quaternius Husky `Idle` | 27 | 1.75× | 0% | 0.02 m | ≤0.004 m / 0 m / 24, 24, 24, 24 |
| Husky | Quaternius Fox `Walk` (cross-species) | 27 | 2.13× | 0% | 0.12 m | ≤0.045 m / 0.11–0.15 m / 15, 13, 17, 17 |
| Husky | Khronos Fox `Walk` | 24 | 2.19× | 0% | 0.10 m | ≤0.117 m / 0.26–0.48 m / 15, 13, 8, 15 |
| Husky | Khronos Fox `Run` | 24 | 2.80× | 0% | 0.18 m | ≤0.109 m / 0.36–0.92 m / 5, 8, 5, 6 |
| Khronos Fox | built-in quadruped walk | — | 6.24× | 0.15% | 0.16 m | ≤0.016 m / 0.18–0.21 m / 7, 7, 9, 9 |
| Khronos Fox | Khronos Fox `Walk` | 24 | 10.17× | 0.40% | 0.26 m | ≤0.025 m / 0.25–0.39 m / 10, 9, 8, 14 |
| Khronos Fox | Khronos Fox `Run` | 24 | 11.08× | 0.68% | 0.41 m | ≤0.076 m / 0.61–0.89 m / 5, 4, 6, 5 |
| Khronos Fox | Khronos Fox `Survey` | 24 | 1.54× | 0% | 0.10 m | idle |
| Khronos Fox | Quaternius Fox `Walk` | 27 | 9.20× | 0.40% | 0.28 m | ≤0.058 m / 0.23–0.24 m / 6, 7, 11, 11 |
| Khronos Fox | Quaternius Fox `Gallop` | 27 | 10.81× | 0.34% | 0.32 m | ≤0.090 m / 0.52–0.78 m / 11, 2, 1, 3 |
| Khronos Fox | Quaternius Fox `Idle` | 27 | 1.25× | 0% | 0.02 m | idle |

The Husky (3900 verts) is clean on every clip, including clips transferred across species and
across skeleton conventions (Quaternius 50-joint ↔ Khronos 24-joint). The Khronos Fox fixture is a
576-triangle mesh whose belly is a single strip of long triangles between the legs; the worst edges
sit there (weights split between `HindUpperLeg.L/R` + `Hips`), which is why the stretch numbers are
higher while the contact sheets still show a normal walk (no detached geometry). Widening the
quadruped Euclidean/geodesic kernel sigmas and a left/right weight gate were both tested and made
this edge *worse* (17×), so they were reverted. The embedded glTF clip
(`--embed work/quad_husky/husky_embedded.glb`) validates 0/0 and passes `verify-rig`.

**FBX takes:** `quaternius_dog.fbx` has two `AnimationStack`s: without `--take` animate fails with
`FBX contains 2 animation takes (DogArmature|Idle, DogArmature|Walking) - pass --take <name> to
choose one`; `--take Walking` (or the full `DogArmature|Walking`) selects it. The file's deform
bones are unnamed Blender bones (`Bone`, `Bone.001`, …), so retargeting stops with a clear
"matched no bones" error — it is kept as the FBX take-selection test, not as a clip source.

Synthetic breakage tests: a husky rig with POSITION accessors scaled 2× fails `mesh_joint_space`
(+ `bone_layout`); `quadruped_33` with the Right hind leg removed fails `template_hierarchy`
(`no Right hind-leg joints`, 4 missing symmetry counterparts) and every command that loads the
template errors; unit tests cover canon mapping (template / Quaternius / Fox names), humanoid vs
quadruped detection, glTF clip loading, FBX take selection and broken quadruped templates.

## Why a deterministic CPU rasterizer

The BRD asks for headless `wgpu` rendering with a software fallback. After researching headless
`wgpu` offscreen options, we chose a **pure-CPU deterministic orthographic rasterizer**:

- No display server, GPU adapter, Lavapipe/SwiftShader, or driver issues in CI.
- Bit-for-bit identical PNGs across runs and platforms (BRD determinism requirement).
- Z-buffered flat/Gouraud shading, wireframe, two-pass 50% alpha overlay with depth-aware
  occlusion dimming, connected right-angle triangle grid, embedded 5×7 numeric font.
- 3 full-body views in ~0.08–0.1 s for a 19.5k-triangle mesh (BRD target < 2 s/render).

2D grid lines/labels use `tiny-skia`; GLB parsing/writing uses `serde_json` over raw JSON and BIN
chunks so all original textures, materials, UVs, and extensions survive re-export untouched.

## Skinning

`rig-character finish --method heat` uses a geodesic surface-distance kernel: multi-source Dijkstra on
the welded mesh graph from each bone's seed vertices, combined with a Euclidean segment gate and
uniform spatial falloff (so short distal bones aren't overpowered by long parent bones). Top 4
influences per vertex, normalized to 1.0. `inverseBindMatrices` follow glTF 2.0's exact rule
`jointMatrix(j) = inverse(M_mesh_node) * M_joint(j) * IBM(j)`. Exported joint nodes carry
parent-relative transforms, and skinned POSITION/NORMAL accessors are baked into world-rest
space, so the skeleton animates with exact pivots (`rig-character animate`). Hand bones seed a
palm-sized region and the weight field gets 3 Laplacian smoothing iterations along the surface
graph to widen joint blends for thick clothing.

Helper joints (`group: "root"` such as `_rootJoint` at the ground origin, and leaf facial
landmarks such as `LeftEye`, `RightEye`, `HeadTop_End`, `Jaw`) are never skinned, never drawn as
skeleton segments, and excluded from bone-length checks. Bone direction always follows the
same-chain primary child (`Hips -> Spine`, `Spine2 -> Neck`, `Hand -> Thumb1`), so alphabetical
child order can never point a pelvis bone sideways at a leg. Contact sheets are composed at
native resolution (front, top centred, side) with a small gap — no upscaling of wide views.

## Build

```powershell
cd rigcli
cargo build --release
```
Linux static cross-build from Windows:
```powershell
rustup target add x86_64-unknown-linux-musl
$env:CARGO_TARGET_X86_64_UNKNOWN_LINUX_MUSL_LINKER = "$env:USERPROFILE\.rustup\toolchains\stable-x86_64-pc-windows-msvc\lib\rustlib\x86_64-pc-windows-msvc\bin\rust-lld.exe"
$env:RUSTFLAGS = "-C linker-flavor=ld.lld -C link-self-contained=yes -C target-feature=+crt-static"
cargo build --release --target x86_64-unknown-linux-musl
```

## Quick start (no Python)

```bash
# macOS / Linux
BIN=skill/bin/rig-character
# Windows (PowerShell): $BIN = ".\skill\bin\rig-character.cmd"

$BIN selfcheck character/character.glb
$BIN prepare character/character.glb --work work/demo --template mixamo_65
# Read work/demo/grid/{front,top,side}.png, write work/demo/rig.json
$BIN verify character/character.glb --rig work/demo/rig.json --work work/demo --template mixamo_65 --contact-sheet
$BIN finish character/character.glb --rig work/demo/rig.json --out work/demo/rigged.glb --template mixamo_65
```

See `skill/SKILL.md` for the full coordinate contract and visual inference rules.

## Benchmark results

All three supplied GLBs are already rigged, providing ground truth for calibration and held-out
evaluation. Template reference priors were calibrated from `swat.glb`, so `character.glb` (83-joint
stylized hoodie character) is the held-out benchmark.

### Skeleton conformance (vision-guided loop on `character.glb`, 65 shared Mixamo joints)

| Pass | Description | Mean error (% height) | Major joints (25) | Finger joints (40) | Within 1% |
| --- | --- | ---: | ---: | ---: | ---: |
| Prior | Template proportional prior | 13.73% | — | — | — |
| 1 | Visual major joints from 0.05 m grid | 10.28% | 0.43% | 16.44% | 24/65 |
| 2 | Zoomed hand ROI top-down finger inference | 0.43% | 0.43% | 0.42% | 56/65 |
| 3 | Thumb Z sign + Spine2 Z correction | **0.24%** | **0.38%** | **0.15%** | **65/65** |

BRD targets: ≤2% major joints, ≤1% ROI finger joints, ≤3 correction iterations for 90% of meshes
(converged in 3 passes here). Max single-joint error: 0.93% (`Toe_End`, a non-skinned tip bone).

### Calibration on `swat.glb` (69 joints, `--no-normalize`)

Visual major-joint pass from the 0.05 m grid: mean **0.34%**, max **0.88%** (`HeadTop_End` tip),
all 69 joints within 1%.

### Weight quality vs ground truth (`rig-character compare-weights`)

| Asset | Mean L1 weight error | Dominant-joint agreement (shared joints) |
| --- | ---: | ---: |
| `character.glb` | 0.490 | 79.5% |
| `swat.glb` | 0.714 | 64.8% |
| `male_character_in_suit.glb` | 0.575 | 72.5% |

### `chrono.glb` (22-joint swordsman) and `male_character_in_suit.glb` (74-joint T-pose)

Both use custom templates generated from their own skeleton hierarchies with Mixamo-proportional
neutral priors (`rigcli/templates/chrono_22.json`, `rigcli/templates/suit_74.json`).

| Asset | Pass | Mean error (% height) | Max | Within 1% |
| --- | --- | ---: | ---: | ---: |
| `chrono.glb` (22 joints) | 1: full-body + 0.02 m zoom grid reads | 0.427% | 2.21% (`LeftForeArm`) | 21/22 |
| `chrono.glb` | 2: overlay-guided correction | **0.185%** | **0.33%** | **22/22** |
| `male_character_in_suit.glb` (74 joints) | 1: 0.05/0.02/0.01 m grid + hand ROI reads | **0.058%** | 0.83% (`_rootJoint`), 0.20% worst bone | **74/74** |

### Batch: different hand directions & high-resolution assets

| Asset | Verts / tris | Rig / template | Result |
| --- | --- | --- | --- |
| `business_man_model__rigged__free.glb` | 26k / 47k | A-pose, facing +Z, source 213-joint facial rig → `business_man_63.json` body+fingers subset | Pass 1 **0.839%** → Pass 2 **0.345%** mean, median 0.275%, max 1.25% (`foot`), 61/63 within 1%, 63/63 within 2%, `rig_check_passed: true`; exported GLB validates 0/0 |
| `knight_medieval_character_t-pose.glb` | 240k / 398k | unrigged T-pose, built-in `mixamo_65` | Hands are loosely closed gauntlet fists (thumb up, fingers curled across Z): finger chains follow the curled mass. `rig_check_passed: true`, validate 0/0, 240k verts skinned |
| `judy_alvarez_cyberpunk_2077_t-pose_3d_model.glb` | 539k / 992k | unrigged T-pose **facing +X** → canonicalized with `--yaw -90`; built-in `mixamo_65` | Palm-down spread hands; fingertip bones land on mesh fingertips. `rig_check_passed: true`, validate 0/0, 539k verts skinned; verify ≈1 s, finish ≈6 s |

Cross-asset fixes made while running this batch:

- **`--yaw <degrees>`** on `render` / `overlay` / `prepare` / `verify` / `finish`: rotates the
  geometry about +Y before normalization (e.g. `--yaw -90` for a +X-facing model such as Judy).
  The rig JSON, overlays, and exported joints stay in the original GLB space when finishing.
- **`skin_rest_pose` in `selfcheck` is informational**: glTF does not require node rest
  transforms to equal the bind pose (`business_man` is an AdvancedSkeleton/Daz-style rig whose
  root-space transform is 0.1-scale; the mesh renders in its bind A-pose fine). Hard failures
  remain for non-invertible IBMs and invalid weight rows.
- **ROI cluster names**: `left_hand` / `left_arm` / `left_leg` etc. now also match `_L`/`_R`
  side tags and generic names (`wrist_L`, `finger2-1_L`), not only Mixamo's `LeftHand...`.
- **Benchmark groups** are case-insensitive and understand `finger*`, `wrist`, `upperleg*`,
  `lowerarm*`, `clavicle`, `shoulder*` naming.
- Custom templates calibrate `length_ratio` from the asset's own rest-pose proportions so the
  bone-length gate compares against the skeleton's real segmentation.

### Performance & validity

- Multi-view grid render (1024 max dim, 19.5k tris): **0.08–0.10 s** (target < 2 s)
- Geodesic bind (12.5k verts × 69 bones): **0.09 s** (target < 5 s)
- `rig-character validate`: 0 errors, 0 warnings; byte-identical repeat runs.

## Scope / limitations

- Humanoid skeletons: built-in Mixamo 65/69 templates plus custom templates (e.g. `chrono_22`,
  `suit_74`) with arbitrary joint names. Quadrupeds: one canine template (`quadruped_33`) covers
  dogs, wolves, foxes (and, with the wide `length_gate`, horses — untested end-to-end). Other body
  plans (avian wings, six-limbed, tails with spade/bone tips) are not covered yet. No facial
  blendshapes, cloth/hair physics, or GUI.
- Quadruped clip sources are glTF animations (`--glb/--clip`) or named FBX clips (`--fbx/--take`);
  the free Quaternius FBX pack (Animal Pack Vol. 2) has unnamed bones and cannot be retargeted by
  name. The Khronos Fox fixture's low-poly belly strip produces the high edge-stretch outliers
  noted above.
- Facing is assumed `+Z` after normalization; unusual orientations need `--no-normalize`.
- The Agent Skill requires a shell-enabled multimodal agent that can read PNG images; `rig-character`
  automates all deterministic steps, while joint inference is performed by the agent.
