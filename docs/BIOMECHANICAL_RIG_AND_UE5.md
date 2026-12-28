# Biomechanical Hand Rig & Staged UE5 / Blender Pipeline

This repository uses a **code-driven staged architecture (Option 3)** so one shared
biomechanical motion engine drives both the **live interactive browser stage** and
future **offline cinematic MP4 renders** on an RTX 5090 (Unreal Engine 5 or Blender):

```text
MIDI (.mid)
  └─ web/src/lib/pianoFingering.ts     (Viterbi phrase fingering, 1.1s anticipation,
                                         6-DOF wrist/forearm, tendon enslaving, 4-phase press)
        ├── Stage 1 (Live Web):
        │     web/src/lib/handRigMesh.ts   (25-bone WebXR GLBs + anatomical vertex colors
        │                                   + 10 knuckle/pad morph targets + ink contour)
        │     web/src/lib/raccoonScene.ts  (Unified Three.js grand piano + 3D raccoon planes
        │                                   + twisted 3D tuxedo sleeves + 3D French cuffs)
        └── Stage 2 (Offline UE5 / Blender):
              web/src/lib/biomechExport.ts -> scripts/export_biomech_motion.mjs
              -> *.biomech.json (60 fps)
              -> scripts/ue5_import_piano_motion.py (UE5 Z-up cm conversion + MRQ scaffold)
```

## Stage 1 — Live Interactive Three.js Rig

1. **Phrase-Level Viterbi Fingering (`pianoFingering.ts`):**
   - Groups simultaneous onsets (`<= 45 ms`) and solves a beam-DP (`beam = 16`) across
     consecutive clusters optimizing span ergonomics, black-key placement, continuity,
     and smooth **thumb-under / finger-over** passagework (`crossingUnder = true`).
2. **Multi-Bar Anticipatory Kinematic Cascade (`0.0 s` → `1.1 s` lookahead):**
   - Torso shift/yaw leads leaps `0.15–1.1 s` ahead; head glances ahead `0.30–0.65 s` early.
   - Clavicle/shoulder shifts (`shoulderShiftL/R`) and phrase breathing (`torsoBreathY`)
     follow register reach and energy.
   - Elbow flare (`elbowFlare`) leads register leaps and thumb-under crossings.
   - Released wrists travel along convex elliptical arcs arriving `~50 ms` before onset.
3. **6-DOF Forearm, Wrist, Palm & Tendon Physics:**
   - **Taubman forearm rotation (`forearmRoll`):** subtle pronation/supination toward thumb
     or pinky, twisting the 3D sleeve, cuff, and wrist bone progressively.
   - **2nd-order damped wrist cushion (`wristFlex` + `wristDrop`):** yields ~30–40 ms after
     keybed impact and floats gently on release.
   - **Transverse palmar arch (`palmCup`):** gently cups ring/pinky metacarpals for chords.
   - **Non-linear escapement key resistance:** distinct velocity curve around 56–74% travel.
   - **Inter-finger tendon enslaving (*juncturae tendinum*):** idle fingers sympathetically
     flex adjacent to pressing digits (strongest around ring finger; zero on thumb).
   - **Hard invariants:** rigid phalanx lengths, zero backward bending (`q1, q2, q3 >= 0`),
     bounded MCP abduction, and strict left-to-right non-crossing corridors.
4. **Code-Driven 3D Hand Mesh Enhancement (`handRigMesh.ts`):**
   - Restores MIT-licensed 25-bone `SkinnedMesh` human hands (`left.glb` / `right.glb`).
   - Computes bind-pose dorsal axis dynamically away from thumb CMC (mirror-safe).
   - Procedurally generates `COLOR_0` anatomical shading (MCP knuckle crowns, inter-knuckle
     valleys, PIP/DIP creases, dorsal extensor tendons, ivory fingernails + cuticle rims,
     and palmar hollow AO).
   - Procedurally generates **10 morph targets**:
     - `0..4` (`curl_0..4` → `knuckleProminence`): MCP/PIP/DIP condyle & extensor tendon pull.
     - `5..9` (`pad_0..4` → `padSquash`): palmar fingertip pulp compression & lateral bulge.
   - Shares the skeleton and morph weights with a welded-normal `BackSide` charcoal ink contour.

## Stage 2 — Exporting Motion for Unreal Engine 5 (or Blender)

### 1. Export a 60 fps `*.biomech.json` clip

```bash
node scripts/export_biomech_motion.mjs path/to/song.mid \
  --out outputs/song.biomech.json \
  --fps 60
```

The command validates every frame and exits non-zero if any hard invariant (`backBends`,
`abdViol`, `tipCross`, `pipCross`) fails.

### 2. Inspect offline (no UE5 installation needed)

```bash
python scripts/ue5_import_piano_motion.py --inspect outputs/song.biomech.json
```

### 3. Coordinate Conversion Reference

| Axis | Three.js (`piano-cover.biomech.v1`) | Unreal Engine 5 (`Z-up LH cm`) |
| :--- | :--- | :--- |
| Scale | `1.0` = 1 white key (`0.0235 m`) | `2.35 cm` per white key |
| Bass → Treble | `+X` | `+Y` (Right) |
| Toward Piano | `-Z` | `+X` (Forward) |
| Up | `+Y` | `+Z` (Up) |

### 4. Rendering Cinematically in UE5 on RTX 5090

1. Install Unreal Engine 5.4+ (Linux/Windows) and create a project with **Movie Render Queue**
   and **Control Rig** plugins enabled.
2. Import a sculpted/groomed 3D raccoon pianist skeletal mesh (with 25-bone hands and morph
   targets `knuckle_0..4`, `pad_0..4`) plus an 88-key grand piano actor (`A0..C8` pivots).
3. Run:
   ```bash
   UnrealEditor-Cmd <Project.uproject> \
     -ExecutePythonScript="scripts/ue5_import_piano_motion.py --clip outputs/song.biomech.json --sequence /Game/Recitals/Seq_Cover --render-out outputs/ue5_frames"
   ```
4. Encode the rendered image sequence with the existing cover audio (`ffmpeg` / `imageio-ffmpeg`)
   into a 1080p60 MP4 and upload it to Cloudflare R2 alongside the live WebGL stage.
