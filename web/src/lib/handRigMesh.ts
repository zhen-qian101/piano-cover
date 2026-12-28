/**
 * Code-driven anatomical 3D hand rig enhancer for MIT-licensed WebXR `SkinnedMesh`
 * human hands (`left.glb` / `right.glb`, 25 bones, 1,360 vertices).
 *
 * Procedurally adds:
 * 1. Bind-pose-exact anatomical vertex colors (`COLOR_0`): MCP knuckle crowns &
 *    inter-knuckle valleys, PIP/DIP dorsal joint creases, dorsal extensor tendon
 *    rays, warm-ivory fingernails with cuticle rims, and palmar/web AO shading.
 * 2. 10 code-driven morph targets (`morphAttributes.position`):
 *    - `[0..4]` (`curl_0..curl_4`, ordered strictly left->right `FingerIndex 0..4`):
 *      MCP knuckle protrusion, PIP/DIP condyle prominence, and dorsal tendon pull.
 *    - `[5..9]` (`pad_0..pad_4`): palmar fingertip pulp compression & lateral bulge
 *      when pressed against the keybed.
 * 3. Matte wax-crayon `MeshLambertMaterial` + welded-normal live-skinned charcoal
 *    `BackSide` ink contour sharing the exact skeleton and morph weights.
 */

import * as THREE from "three";
import type { HandSide } from "./pianoFingering";

export interface EnhancedHandRig {
  handMesh: THREE.SkinnedMesh;
  contourMesh: THREE.SkinnedMesh;
  morphCount: number;
}

const FINGER_NAMES_BY_HAND: Record<HandSide, readonly [string, string, string, string, string]> = {
  LH: ["pinky-finger", "ring-finger", "middle-finger", "index-finger", "thumb"],
  RH: ["thumb", "index-finger", "middle-finger", "ring-finger", "pinky-finger"],
};

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function gauss(distSq: number, sigma: number): number {
  return Math.exp(-distSq / (2 * sigma * sigma));
}

/**
 * Project point `p` onto segment `[a, b]`; returns closest parameter `t` in [0,1]
 * and squared distance `distSq`.
 */
function distToSegment(
  p: THREE.Vector3,
  a: THREE.Vector3,
  b: THREE.Vector3,
): { t: number; distSq: number } {
  const abx = b.x - a.x;
  const aby = b.y - a.y;
  const abz = b.z - a.z;
  const lenSq = abx * abx + aby * aby + abz * abz;
  if (lenSq < 1e-10) {
    const dx = p.x - a.x;
    const dy = p.y - a.y;
    const dz = p.z - a.z;
    return { t: 0, distSq: dx * dx + dy * dy + dz * dz };
  }
  const t = clamp01(((p.x - a.x) * abx + (p.y - a.y) * aby + (p.z - a.z) * abz) / lenSq);
  const dx = p.x - (a.x + abx * t);
  const dy = p.y - (a.y + aby * t);
  const dz = p.z - (a.z + abz * t);
  return { t, distSq: dx * dx + dy * dy + dz * dz };
}

/**
 * Compute welded smooth vertex normals averaged across coincident UV-seam vertices
 * so `BackSide` ink contour extrusion never splits open along mesh seams.
 */
function computeWeldedNormals(geo: THREE.BufferGeometry): Float32Array {
  const pos = geo.getAttribute("position") as THREE.BufferAttribute;
  const nrm = geo.getAttribute("normal") as THREE.BufferAttribute;
  const count = pos.count;
  const buckets = new Map<string, number[]>();

  for (let i = 0; i < count; i++) {
    const key = `${Math.round(pos.getX(i) * 20000)},${Math.round(pos.getY(i) * 20000)},${Math.round(pos.getZ(i) * 20000)}`;
    let list = buckets.get(key);
    if (!list) {
      list = [];
      buckets.set(key, list);
    }
    list.push(i);
  }

  const out = new Float32Array(count * 3);
  for (const list of buckets.values()) {
    let nx = 0;
    let ny = 0;
    let nz = 0;
    for (const i of list) {
      nx += nrm.getX(i);
      ny += nrm.getY(i);
      nz += nrm.getZ(i);
    }
    const l = Math.hypot(nx, ny, nz) || 1;
    nx /= l;
    ny /= l;
    nz /= l;
    for (const i of list) {
      out[i * 3] = nx;
      out[i * 3 + 1] = ny;
      out[i * 3 + 2] = nz;
    }
  }
  return out;
}

/**
 * Upgrade a raw WebXR `SkinnedMesh` hand in place with code-driven anatomical
 * vertex shading, 10 knuckle/pad morph targets, matte wax-crayon Lambert shading,
 * and a linked live-skinned charcoal ink contour.
 */
export function enhanceWebXrHandMesh(
  handMesh: THREE.SkinnedMesh,
  side: HandSide,
  skinTex: THREE.Texture,
): EnhancedHandRig {
  const geo = handMesh.geometry;
  if (!geo.getAttribute("normal")) geo.computeVertexNormals();
  const pos = geo.getAttribute("position") as THREE.BufferAttribute;
  const vCount = pos.count;
  const weldedNrm = computeWeldedNormals(geo);

  // 1. Recover exact bind-pose joint world positions from skeleton inverseBindMatrices
  const bp = new Map<string, THREE.Vector3>();
  const invMat = new THREE.Matrix4();
  const skel = handMesh.skeleton;
  for (let i = 0; i < skel.bones.length; i++) {
    const bone = skel.bones[i];
    if (!bone.name || !skel.boneInverses[i]) continue;
    invMat.copy(skel.boneInverses[i]).invert();
    bp.set(bone.name, new THREE.Vector3().setFromMatrixPosition(invMat));
  }

  const wrist = bp.get("wrist") ?? new THREE.Vector3();
  const idxMcp = bp.get("index-finger-phalanx-proximal") ?? wrist;
  const midMcp = bp.get("middle-finger-phalanx-proximal") ?? wrist;
  const pkyMcp = bp.get("pinky-finger-phalanx-proximal") ?? wrist;
  const thumbCmc = bp.get("thumb-metacarpal") ?? wrist;

  // Compute palm dorsal normal strictly away from thumb CMC (palmar side on both hands!)
  const palmFwd = new THREE.Vector3().subVectors(midMcp, wrist).normalize();
  const palmLat = new THREE.Vector3().subVectors(pkyMcp, idxMcp).normalize();
  const dorsalAxis = new THREE.Vector3().crossVectors(palmFwd, palmLat).normalize();
  const thumbVec = new THREE.Vector3().subVectors(thumbCmc, midMcp);
  if (dorsalAxis.dot(thumbVec) > 0) {
    dorsalAxis.negate();
  }

  // Per-finger bind-pose landmarks ordered strictly left->right `FingerIndex 0..4`
  const fingerNames = FINGER_NAMES_BY_HAND[side];
  interface FingerLandmarks {
    isThumb: boolean;
    meta: THREE.Vector3;
    mcp: THREE.Vector3;
    pip: THREE.Vector3;
    dip: THREE.Vector3;
    tip: THREE.Vector3;
    axisDistal: THREE.Vector3;
    sideAxis: THREE.Vector3;
  }
  const fingers: FingerLandmarks[] = fingerNames.map((name) => {
    const isThumb = name === "thumb";
    const meta = bp.get(`${name}-metacarpal`) ?? wrist;
    const mcp = bp.get(`${name}-phalanx-proximal`) ?? meta;
    const pip = isThumb ? (bp.get("thumb-phalanx-distal") ?? mcp) : (bp.get(`${name}-phalanx-intermediate`) ?? mcp);
    const dip = isThumb ? (bp.get("thumb-phalanx-distal") ?? pip) : (bp.get(`${name}-phalanx-distal`) ?? pip);
    const tip = bp.get(`${name}-tip`) ?? dip;
    const axisDistal = new THREE.Vector3().subVectors(tip, dip);
    if (axisDistal.lengthSq() < 1e-8) axisDistal.subVectors(tip, pip);
    axisDistal.normalize();
    const sideAxis = new THREE.Vector3().crossVectors(axisDistal, dorsalAxis).normalize();
    return { isThumb, meta, mcp, pip, dip, tip, axisDistal, sideAxis };
  });

  // 2. Build anatomical vertex color map (`COLOR_0`) + 10 code-driven morph targets
  const colors = new Float32Array(vCount * 3);
  const morphArrays: Float32Array[] = [];
  for (let m = 0; m < 10; m++) {
    const arr = new Float32Array(vCount * 3);
    for (let i = 0; i < vCount; i++) {
      arr[i * 3] = pos.getX(i);
      arr[i * 3 + 1] = pos.getY(i);
      arr[i * 3 + 2] = pos.getZ(i);
    }
    morphArrays.push(arr);
  }

  const vp = new THREE.Vector3();
  const vn = new THREE.Vector3();
  const palmCenter = wrist.clone().lerp(midMcp, 0.56);
  const palmHollowCenter = palmCenter.clone().addScaledVector(dorsalAxis, -0.012);

  for (let i = 0; i < vCount; i++) {
    const vx = pos.getX(i);
    const vy = pos.getY(i);
    const vz = pos.getZ(i);
    vp.set(vx, vy, vz);
    const nx = weldedNrm[i * 3];
    const ny = weldedNrm[i * 3 + 1];
    const nz = weldedNrm[i * 3 + 2];
    vn.set(nx, ny, nz);

    const dorsalDot = vn.dot(dorsalAxis);
    const isDorsal = clamp01((dorsalDot + 0.08) / 0.55);
    const isPalmar = clamp01((-dorsalDot + 0.08) / 0.55);

    // Start bright neutral white so hand_crayon_skin.webp retains warm peach tone
    let r = 1.0;
    let g = 1.0;
    let b = 1.0;

    // Gentle palmar hollow ambient occlusion (adds 3D palm depth from Overhead/Side)
    const hollowW = gauss(vp.distanceToSquared(palmHollowCenter), 0.028) * isPalmar;
    r *= 1.0 - 0.14 * hollowW;
    g *= 1.0 - 0.22 * hollowW;
    b *= 1.0 - 0.25 * hollowW;

    // Inter-finger web darkening between adjacent MCP knuckles
    for (let fi = 0; fi < 4; fi++) {
      const a = fingers[fi];
      const c = fingers[fi + 1];
      if (a.isThumb || c.isThumb) continue;
      const webPt = a.mcp.clone().lerp(c.mcp, 0.5);
      const webW = gauss(vp.distanceToSquared(webPt), 0.0085);
      r *= 1.0 - 0.12 * webW;
      g *= 1.0 - 0.19 * webW;
      b *= 1.0 - 0.22 * webW;
    }

    for (let fi = 0; fi < 5; fi++) {
      const fl = fingers[fi];
      const curlArr = morphArrays[fi];
      const padArr = morphArrays[5 + fi];

      // A. MCP knuckle bony crown + warm rose-terracotta blush + curl morph protrusion
      const mcpDistSq = vp.distanceToSquared(fl.mcp);
      const mcpW = gauss(mcpDistSq, fl.isThumb ? 0.011 : 0.0095) * isDorsal;
      if (mcpW > 0.01) {
        // Warm terracotta ring around knuckle, slightly brighter apex
        const apex = gauss(mcpDistSq, 0.0045) * isDorsal;
        r = r * (1 - mcpW * 0.42) + 0.96 * mcpW * 0.42 + apex * 0.05;
        g = g * (1 - mcpW * 0.42) + 0.78 * mcpW * 0.42 + apex * 0.04;
        b = b * (1 - mcpW * 0.42) + 0.69 * mcpW * 0.42 + apex * 0.03;

        const disp = (fl.isThumb ? 0.0014 : 0.0024) * mcpW;
        curlArr[i * 3] += nx * disp;
        curlArr[i * 3 + 1] += ny * disp;
        curlArr[i * 3 + 2] += nz * disp;
      }

      // B. Dorsal extensor tendon ray (wrist -> MCP) for non-thumb fingers
      if (!fl.isThumb) {
        const seg = distToSegment(vp, wrist, fl.mcp);
        if (seg.t > 0.15 && seg.t < 0.96 && dorsalDot > 0.25) {
          const tendonW = gauss(seg.distSq, 0.0042) * isDorsal * Math.sin(seg.t * Math.PI);
          const flankW = (gauss(seg.distSq, 0.0095) - tendonW) * isDorsal * Math.sin(seg.t * Math.PI);
          r += tendonW * 0.045 - Math.max(0, flankW) * 0.055;
          g += tendonW * 0.03 - Math.max(0, flankW) * 0.07;
          b += tendonW * 0.02 - Math.max(0, flankW) * 0.075;

          const td = 0.0008 * tendonW;
          curlArr[i * 3] += nx * td;
          curlArr[i * 3 + 1] += ny * td;
          curlArr[i * 3 + 2] += nz * td;
        }
      }

      // C. PIP joint dorsal crease & condyle prominence
      const pipDistSq = vp.distanceToSquared(fl.pip);
      const pipW = gauss(pipDistSq, 0.0068) * isDorsal;
      if (pipW > 0.01) {
        // Subtle warm-sienna joint crease line
        r = r * (1 - pipW * 0.45) + 0.8 * pipW * 0.45;
        g = g * (1 - pipW * 0.45) + 0.63 * pipW * 0.45;
        b = b * (1 - pipW * 0.45) + 0.55 * pipW * 0.45;

        const pd = 0.0012 * pipW;
        curlArr[i * 3] += nx * pd;
        curlArr[i * 3 + 1] += ny * pd;
        curlArr[i * 3 + 2] += nz * pd;
      }

      // D. DIP joint dorsal crease & mild prominence
      if (!fl.isThumb) {
        const dipDistSq = vp.distanceToSquared(fl.dip);
        const dipW = gauss(dipDistSq, 0.0052) * isDorsal;
        if (dipW > 0.01) {
          r = r * (1 - dipW * 0.38) + 0.82 * dipW * 0.38;
          g = g * (1 - dipW * 0.38) + 0.65 * dipW * 0.38;
          b = b * (1 - dipW * 0.38) + 0.57 * dipW * 0.38;

          const dd = 0.0007 * dipW;
          curlArr[i * 3] += nx * dd;
          curlArr[i * 3 + 1] += ny * dd;
          curlArr[i * 3 + 2] += nz * dd;
        }
      }

      // E. Crisp warm-ivory fingernail plate on dorsal distal tip
      const distSeg = distToSegment(vp, fl.dip, fl.tip);
      const radialOk = distSeg.distSq < (fl.isThumb ? 0.012 : 0.0085) * (fl.isThumb ? 0.012 : 0.0085);
      if (radialOk && distSeg.t >= 0.28 && distSeg.t <= 0.98 && dorsalDot > 0.32) {
        const cuticle = distSeg.t < 0.42 ? 1.0 - (distSeg.t - 0.28) / 0.14 : 0;
        const nailBlend = clamp01((dorsalDot - 0.32) / 0.28) * clamp01((0.98 - distSeg.t) / 0.16);
        if (cuticle > 0.05) {
          r = r * (1 - cuticle * 0.4) + 0.84 * cuticle * 0.4;
          g = g * (1 - cuticle * 0.4) + 0.68 * cuticle * 0.4;
          b = b * (1 - cuticle * 0.4) + 0.59 * cuticle * 0.4;
        } else {
          r = r * (1 - nailBlend) + 1.0 * nailBlend;
          g = g * (1 - nailBlend) + 0.97 * nailBlend;
          b = b * (1 - nailBlend) + 0.92 * nailBlend;
        }
      }

      // F. Distal fingertip pulp pad compression morph (squash inward on keybed + lateral bulge)
      if (distSeg.t >= 0.25 && distSeg.distSq < 0.014 * 0.014) {
        const padT = Math.sin(clamp01((distSeg.t - 0.25) / 0.75) * Math.PI);
        const squash = padT * isPalmar;
        if (squash > 0.02) {
          const inDisp = -0.0015 * squash;
          padArr[i * 3] += nx * inDisp;
          padArr[i * 3 + 1] += ny * inDisp;
          padArr[i * 3 + 2] += nz * inDisp;
        }
        // Subtle sideways pulp spread when pressed
        const latProj = (vp.x - fl.dip.x) * fl.sideAxis.x + (vp.y - fl.dip.y) * fl.sideAxis.y + (vp.z - fl.dip.z) * fl.sideAxis.z;
        const latSign = latProj >= 0 ? 1 : -1;
        const latW = padT * clamp01(1.0 - Math.abs(dorsalDot)) * 0.00085;
        padArr[i * 3] += fl.sideAxis.x * latSign * latW;
        padArr[i * 3 + 1] += fl.sideAxis.y * latSign * latW;
        padArr[i * 3 + 2] += fl.sideAxis.z * latSign * latW;
      }
    }

    colors[i * 3] = clamp01(r);
    colors[i * 3 + 1] = clamp01(g);
    colors[i * 3 + 2] = clamp01(b);
  }

  geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
  geo.morphAttributes.position = morphArrays.map((arr) => new THREE.BufferAttribute(arr, 3));
  geo.morphTargetsRelative = false;

  // 3. Warm matte wax-crayon material matching storybook raccoon palette
  handMesh.material = new THREE.MeshLambertMaterial({
    map: skinTex,
    vertexColors: true,
    color: 0xffefe3,
    emissive: new THREE.Color(0x4a2a1c),
    emissiveIntensity: 0.26,
  });
  handMesh.castShadow = true;
  handMesh.receiveShadow = true;
  handMesh.frustumCulled = false;
  handMesh.updateMorphTargets();

  // 4. Welded-normal live-skinned charcoal ink contour sharing skeleton & morphs
  const contourGeo = geo.clone();
  contourGeo.deleteAttribute("color");
  const cPos = contourGeo.getAttribute("position") as THREE.BufferAttribute;
  const contourExtrude = 0.00068;
  for (let i = 0; i < vCount; i++) {
    cPos.setXYZ(
      i,
      cPos.getX(i) + weldedNrm[i * 3] * contourExtrude,
      cPos.getY(i) + weldedNrm[i * 3 + 1] * contourExtrude,
      cPos.getZ(i) + weldedNrm[i * 3 + 2] * contourExtrude,
    );
  }
  cPos.needsUpdate = true;
  contourGeo.morphAttributes.position = morphArrays.map((srcArr) => {
    const outArr = new Float32Array(vCount * 3);
    for (let i = 0; i < vCount; i++) {
      outArr[i * 3] = srcArr[i * 3] + weldedNrm[i * 3] * contourExtrude;
      outArr[i * 3 + 1] = srcArr[i * 3 + 1] + weldedNrm[i * 3 + 1] * contourExtrude;
      outArr[i * 3 + 2] = srcArr[i * 3 + 2] + weldedNrm[i * 3 + 2] * contourExtrude;
    }
    return new THREE.BufferAttribute(outArr, 3);
  });
  contourGeo.morphTargetsRelative = false;

  const contourMat = new THREE.MeshBasicMaterial({
    color: 0x2b1d17,
    side: THREE.BackSide,
  });
  const contourMesh = new THREE.SkinnedMesh(contourGeo, contourMat);
  contourMesh.bind(handMesh.skeleton, handMesh.bindMatrix);
  contourMesh.morphTargetInfluences = handMesh.morphTargetInfluences;
  contourMesh.morphTargetDictionary = handMesh.morphTargetDictionary;
  contourMesh.castShadow = false;
  contourMesh.receiveShadow = false;
  contourMesh.frustumCulled = false;
  handMesh.parent?.add(contourMesh);

  return { handMesh, contourMesh, morphCount: morphArrays.length };
}
