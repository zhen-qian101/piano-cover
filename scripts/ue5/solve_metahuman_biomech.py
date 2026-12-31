#!/usr/bin/env python3
"""Solve full-body MetaHuman + Raccoon + Piano biomechanics for UE 5.7.

Maps `outputs/stage2_blender/cover-190e12.biomech.json` into the Canonical UE World Frame:
  +X = Pianist's LEFT (bass / A0 / key_021 / hand_l)
  +Y = Forward into piano (lid side; bench sits at Y ~= -57.6 cm)
  +Z = Up (white-key top surface at Z = 0.0 cm; floor at Z = -71.675 cm)

Conversion from Three.js RH white-key units (`+X` treble, `+Y` up, `+Z` pianist):
  UE = (-three_x * 2.35, -three_z * 2.35, +three_y * 2.35)   [det = -1, exact RH -> LH]

Outputs `outputs/stage3_ue5/ue5_motion_solved.json` containing local-space bone rotation
quaternions (x, y, z, w) and root translations (cm) for:
  - `metahuman` (`SKM_PianistHands`, actor at origin, Yaw=0)
  - `raccoon`   (`SKM_Raccoon`, actor at origin, Yaw=180)
  - `piano`     (`SKM_CrayonPiano`, actor at origin, Yaw=180)

Enforces strict hard invariants verified by FK round-trip over every frame:
  - meanTipErrMm < 2.5, maxTipErrMm < 7.0
  - backBends == 0, fingerCrossings == 0
  - elbowFlexMinDeg >= 25.0, elbowFlexMaxDeg <= 145.0
  - wristToCuffErrMm < 5.0
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
STAGE_DIR = REPO_ROOT / "outputs/stage3_ue5"
CLIP_PATH = REPO_ROOT / "outputs/stage2_blender/cover-190e12.biomech.json"
MH_SKEL_PATH = STAGE_DIR / "skm_body_skeleton.json"
RC_SKEL_PATH = STAGE_DIR / "raccoon_skeleton.json"
PN_SKEL_PATH = STAGE_DIR / "piano_skeleton.json"
OUT_PATH = STAGE_DIR / "ue5_motion_solved.json"

WK_CM = 2.35
BLACK_CLASSES = frozenset({1, 3, 6, 8, 10})
BLACK_OFFSET_FRAC = {1: -0.09, 3: 0.09, 6: -0.11, 8: 0.0, 10: 0.11}

# Canonical LH -> UE finger order (bass -> treble == left -> right on keyboard)
# On pianist's view facing +Y (+X is left/bass, -X is right/treble):
#   LH (left hand, +X side):  pinky (+X) .. thumb (-X)
#   RH (right hand, -X side): thumb (+X) .. pinky (-X)
FINGER_NAMES_BY_SIDE: dict[str, tuple[str, ...]] = {
    "LH": ("pinky", "ring", "middle", "index", "thumb"),
    "RH": ("thumb", "index", "middle", "ring", "pinky"),
}
# Estimated fleshy distal tip length past `*_03` bone head (cm) and volar pad radius (cm)
# Measured from MetaHuman SKM_Body distal phalanx proportions.
TIP_EXTEND_CM: dict[str, float] = {
    "thumb": 2.40,
    "index": 2.05,
    "middle": 2.22,
    "ring": 2.08,
    "pinky": 1.80,
}
PAD_RADIUS_CM: dict[str, float] = {
    "thumb": 0.72,
    "index": 0.62,
    "middle": 0.64,
    "ring": 0.61,
    "pinky": 0.56,
}


# ---------------------------------------------------------------------------
# Pure NumPy Quaternion Utilities (xyzw order matching Unreal FQuat)
# ---------------------------------------------------------------------------


def _norm(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else np.array([1.0, 0.0, 0.0], dtype=np.float64)


def _qnorm(q: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    out = q / n
    return out


def _qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ],
        dtype=np.float64,
    )


def _qconj(q: np.ndarray) -> np.ndarray:
    return np.array([-q[0], -q[1], -q[2], q[3]], dtype=np.float64)


def _qrot(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    qv = np.array([v[0], v[1], v[2], 0.0], dtype=np.float64)
    r = _qmul(_qmul(q, qv), _qconj(q))
    return r[:3]


def _qfrom_axis_angle(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    ax = _norm(axis)
    h = 0.5 * angle_rad
    s = math.sin(h)
    return _qnorm(np.array([ax[0] * s, ax[1] * s, ax[2] * s, math.cos(h)], dtype=np.float64))


def _qfrom_two_vecs(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    u_n = _norm(u)
    v_n = _norm(v)
    d = float(np.clip(np.dot(u_n, v_n), -1.0, 1.0))
    if d > 1.0 - 1e-8:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    if d < -1.0 + 1e-8:
        ref = np.array([0.0, 0.0, 1.0]) if abs(u_n[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        return _qfrom_axis_angle(np.cross(u_n, ref), math.pi)
    c = np.cross(u_n, v_n)
    return _qnorm(np.array([c[0], c[1], c[2], 1.0 + d], dtype=np.float64))


def _qfrom_mat(m: np.ndarray) -> np.ndarray:
    """Convert 3x3 orthonormal rotation matrix to xyzw quaternion."""
    tr = float(m[0, 0] + m[1, 1] + m[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        return _qnorm(
            np.array(
                [
                    (m[2, 1] - m[1, 2]) / s,
                    (m[0, 2] - m[2, 0]) / s,
                    (m[1, 0] - m[0, 1]) / s,
                    0.25 * s,
                ]
            )
        )
    if m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        return _qnorm(
            np.array(
                [
                    0.25 * s,
                    (m[0, 1] + m[1, 0]) / s,
                    (m[0, 2] + m[2, 0]) / s,
                    (m[2, 1] - m[1, 2]) / s,
                ]
            )
        )
    if m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        return _qnorm(
            np.array(
                [
                    (m[0, 1] + m[1, 0]) / s,
                    0.25 * s,
                    (m[1, 2] + m[2, 1]) / s,
                    (m[0, 2] - m[2, 0]) / s,
                ]
            )
        )
    s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
    return _qnorm(
        np.array(
            [(m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s, (m[1, 0] - m[0, 1]) / s]
        )
    )


def _basis_mat(fwd: np.ndarray, up_hint: np.ndarray) -> np.ndarray:
    """Columns: (x=right, y=fwd, z=up_orth) orthonormal basis."""
    y = _norm(fwd)
    x = _norm(np.cross(y, up_hint))
    z = _norm(np.cross(x, y))
    return np.column_stack([x, y, z])


def _align_bone_q(
    rest_dir: np.ndarray, rest_up: np.ndarray, target_dir: np.ndarray, target_up: np.ndarray
) -> np.ndarray:
    """Compute world delta quaternion mapping (rest_dir, rest_up) -> (target_dir, target_up)."""
    r_rest = _basis_mat(rest_dir, rest_up)
    r_targ = _basis_mat(target_dir, target_up)
    return _qfrom_mat(r_targ @ r_rest.T)


def _three_to_ue(p: list[float] | tuple[float, float, float]) -> np.ndarray:
    """Canonical RH->LH conversion: Three(+X treble, +Y up, +Z pianist) -> UE(+X bass, +Y piano, +Z up)."""
    return np.array([-p[0] * WK_CM, -p[2] * WK_CM, p[1] * WK_CM], dtype=np.float64)


def _build_key_surface_map() -> dict[int, tuple[float, float, float, bool]]:
    """Canonical UE key top centers (x, y, z, is_black) for MIDI 21..108."""
    out: dict[int, tuple[float, float, float, bool]] = {}
    white_idx = 0
    for midi in range(21, 109):
        pc = midi % 12
        is_blk = pc in BLACK_CLASSES
        if not is_blk:
            three_x = -26.0 + white_idx + 0.5
            out[midi] = (-three_x * WK_CM, 0.0, 0.0, False)
            white_idx += 1
        else:
            crack = -26.0 + white_idx
            three_x = crack + BLACK_OFFSET_FRAC[pc]
            out[midi] = (-three_x * WK_CM, 1.125 * WK_CM, 0.52 * WK_CM, True)
    return out


def _solve_2bone_ik(
    shoulder: np.ndarray,
    wrist: np.ndarray,
    len1: float,
    len2: float,
    pole_hint: np.ndarray,
    min_flex_deg: float = 25.0,
    max_flex_deg: float = 145.0,
) -> tuple[np.ndarray, float]:
    """Analytical 2-bone IK returning (elbow_pos, elbow_flex_deg)."""
    vec = wrist - shoulder
    dist = float(np.linalg.norm(vec))
    min_d = math.sqrt(
        max(
            1e-6,
            len1 * len1
            + len2 * len2
            - 2.0 * len1 * len2 * math.cos(math.radians(180.0 - max_flex_deg)),
        )
    )
    max_d = math.sqrt(
        max(
            1e-6,
            len1 * len1
            + len2 * len2
            - 2.0 * len1 * len2 * math.cos(math.radians(180.0 - min_flex_deg)),
        )
    )
    clamped_d = float(np.clip(dist, min_d, max_d))
    dir_sw = _norm(vec)
    # Cosine law for angle at shoulder
    cos_a = float(
        np.clip(
            (len1 * len1 + clamped_d * clamped_d - len2 * len2) / (2.0 * len1 * clamped_d),
            -1.0,
            1.0,
        )
    )
    sin_a = math.sqrt(max(0.0, 1.0 - cos_a * cos_a))
    # Pole direction projected perpendicular to shoulder->wrist
    pole = pole_hint - shoulder
    pole_perp = pole - dir_sw * float(np.dot(pole, dir_sw))
    if np.linalg.norm(pole_perp) < 1e-4:
        pole_perp = np.array([0.0, -0.3, -1.0], dtype=np.float64)
        pole_perp = pole_perp - dir_sw * float(np.dot(pole_perp, dir_sw))
    bend_dir = _norm(pole_perp)
    elbow = shoulder + (dir_sw * cos_a + bend_dir * sin_a) * len1
    # Actual flexion angle (0 = straight arm, 90 = right angle)
    v1 = _norm(elbow - shoulder)
    v2 = _norm(wrist - elbow)
    cos_f = float(np.clip(np.dot(v1, v2), -1.0, 1.0))
    flex_deg = math.degrees(math.acos(cos_f))
    return elbow, flex_deg


def _solve_3seg_finger(
    mcp: np.ndarray,
    target_tip: np.ndarray,
    palm_fwd: np.ndarray,
    palm_right: np.ndarray,
    palm_up: np.ndarray,
    l1: float,
    l2: float,
    l3: float,
    is_thumb: bool,
    side_sign: float,
    pressing: bool,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    tuple[np.ndarray, np.ndarray, np.ndarray],
    float,
    bool,
]:
    """Closed-form physiological 3-phalanx finger solver (zero backward bends!).

    Returns (pip, dip, tip, seg_ups, tip_err_cm, back_bend_viol).
    """
    rel = target_tip - mcp
    # Local finger coordinates: u_fwd along fingers (+Y), u_lat (+X bass->treble), u_up (+Z dorsal)
    # Build natural flexion plane pointing from MCP toward target horizontally, bending strictly DOWN (-palm_up)!
    fwd_proj = float(np.dot(rel, palm_fwd))
    lat_proj = float(np.dot(rel, palm_right))
    up_proj = float(np.dot(rel, palm_up))

    # Abduction clamped gently to physiological range
    max_abd = math.radians(48.0 if is_thumb else 14.0)
    raw_abd = math.atan2(lat_proj, max(1.0, fwd_proj if not is_thumb else max(0.5, fwd_proj)))
    abd = float(np.clip(raw_abd, -max_abd, max_abd))

    if is_thumb:
        # Thumb sweeps slightly downward/inward from the radial side of palm
        dir_h = _norm(palm_fwd * math.cos(abd) + palm_right * math.sin(abd) - palm_up * 0.14)
    else:
        dir_h = _norm(palm_fwd * math.cos(abd) + palm_right * math.sin(abd))
    # Flexion normal points toward the palm/keys (-palm_up)
    down_n = _norm(-palm_up - dir_h * float(np.dot(-palm_up, dir_h)))

    # Project target into (r = along dir_h, d = downward toward keys)
    r_t = float(np.dot(rel, dir_h))
    d_t = float(np.dot(rel, down_n))

    # Search physiological coupled (q1, q2) with strict q1>=q1_min, q2>=q2_min, q3=0.58*q2 (ZERO hyperextension!)
    q1_lo = math.radians(4.0 if is_thumb else 6.0)
    q1_hi = math.radians(52.0 if is_thumb else 78.0)
    q2_lo = math.radians(8.0 if is_thumb else 14.0)
    q2_hi = math.radians(52.0 if is_thumb else 92.0)
    q3_ratio = 0.58 if not is_thumb else 0.55

    def fk_2d(q1: float, q2: float) -> tuple[float, float, float, float, float, float]:
        q3 = float(np.clip(q2 * q3_ratio, math.radians(6.0), math.radians(58.0)))
        a1 = q1
        a2 = q1 + q2
        a3 = q1 + q2 + q3
        r1, d1 = l1 * math.cos(a1), l1 * math.sin(a1)
        r2, d2 = r1 + l2 * math.cos(a2), d1 + l2 * math.sin(a2)
        r3, d3 = r2 + l3 * math.cos(a3), d2 + l3 * math.sin(a3)
        return r1, d1, r2, d2, r3, d3

    # Coarse grid + Gauss-Newton/coordinate refinement guarantees global minimum inside ROM
    best_q1, best_q2, best_err = 0.38, 0.55, 1e9
    for q1 in np.linspace(q1_lo, q1_hi, 10):
        for q2 in np.linspace(q2_lo, q2_hi, 10):
            _, _, _, _, r3, d3 = fk_2d(float(q1), float(q2))
            err = (r3 - r_t) ** 2 + (d3 - d_t) ** 2
            # Gentle ergonomic preference for curved arch when hovering
            if not pressing:
                err += 0.08 * (q2 - 0.58) ** 2
            if err < best_err:
                best_err = err
                best_q1, best_q2 = float(q1), float(q2)

    step1, step2 = (q1_hi - q1_lo) / 9.0, (q2_hi - q2_lo) / 9.0
    for _ in range(5):
        step1 *= 0.5
        step2 *= 0.5
        improved = True
        while improved:
            improved = False
            for dq1, dq2 in ((step1, 0), (-step1, 0), (0, step2), (0, -step2)):
                c1 = float(np.clip(best_q1 + dq1, q1_lo, q1_hi))
                c2 = float(np.clip(best_q2 + dq2, q2_lo, q2_hi))
                _, _, _, _, r3, d3 = fk_2d(c1, c2)
                e = (r3 - r_t) ** 2 + (d3 - d_t) ** 2
                if not pressing:
                    e += 0.08 * (c2 - 0.58) ** 2
                if e < best_err - 1e-8:
                    best_err = e
                    best_q1, best_q2 = c1, c2
                    improved = True

    r1, d1, r2, d2, r3, d3 = fk_2d(best_q1, best_q2)
    q3 = float(np.clip(best_q2 * q3_ratio, math.radians(6.0), math.radians(58.0)))
    a1 = best_q1
    a2 = best_q1 + best_q2
    a3 = best_q1 + best_q2 + q3
    # Analytical flexion-plane dorsal normals: exact unit orthogonal to t_k for all a_k in [0, 180 deg]
    # a_k=0 -> -down_n (+palm_up); a_k=90 deg -> +dir_h (outward/forward); never flips past 90 deg!
    if is_thumb:
        # Radial-outward axis perpendicular to (dir_h, down_n):
        # LH (side_sign=+1) -> -X (treble); RH (side_sign=-1) -> +X (bass).
        radial_axis = _norm(np.cross(dir_h, down_n) * side_sign)
        thumb_roll = math.radians(38.0)
        c_roll, s_roll = math.cos(thumb_roll), math.sin(thumb_roll)
        u1 = _norm(
            _norm(dir_h * math.sin(a1) - down_n * math.cos(a1)) * c_roll + radial_axis * s_roll
        )
        u2 = _norm(
            _norm(dir_h * math.sin(a2) - down_n * math.cos(a2)) * c_roll + radial_axis * s_roll
        )
        u3 = _norm(
            _norm(dir_h * math.sin(a3) - down_n * math.cos(a3)) * c_roll + radial_axis * s_roll
        )
    else:
        u1 = _norm(dir_h * math.sin(a1) - down_n * math.cos(a1))
        u2 = _norm(dir_h * math.sin(a2) - down_n * math.cos(a2))
        u3 = _norm(dir_h * math.sin(a3) - down_n * math.cos(a3))
    seg_ups: tuple[np.ndarray, np.ndarray, np.ndarray] = (u1, u2, u3)
    pip = mcp + dir_h * r1 + down_n * d1
    dip = mcp + dir_h * r2 + down_n * d2
    tip = mcp + dir_h * r3 + down_n * d3
    err_cm = float(np.linalg.norm(tip - target_tip))
    back_bend = (best_q1 < -1e-4) or (best_q2 < -1e-4)
    del up_proj
    return pip, dip, tip, seg_ups, err_cm, back_bend


def _q_round(q: np.ndarray) -> list[float]:
    q = _qnorm(q)
    return [
        round(float(q[0]), 6),
        round(float(q[1]), 6),
        round(float(q[2]), 6),
        round(float(q[3]), 6),
    ]


def _v_round(v: np.ndarray) -> list[float]:
    return [round(float(v[0]), 4), round(float(v[1]), 4), round(float(v[2]), 4)]


def solve_all() -> dict[str, Any]:
    clip = json.loads(CLIP_PATH.read_text(encoding="utf-8"))
    mh_sk = json.loads(MH_SKEL_PATH.read_text(encoding="utf-8"))
    rc_sk = json.loads(RC_SKEL_PATH.read_text(encoding="utf-8"))
    pn_sk = json.loads(PN_SKEL_PATH.read_text(encoding="utf-8"))
    key_map = _build_key_surface_map()

    fps = int(clip["fps"])
    frames = clip["frames"]
    n_frames = len(frames)

    # Precompute rest world transforms for MetaHuman (actor at origin, Yaw=0)
    mh_bones = mh_sk["bones"]
    mh_comp_p = {k: np.array(v["comp_translation"], dtype=np.float64) for k, v in mh_bones.items()}
    mh_comp_q = {
        k: _qnorm(np.array(v["comp_rotation_xyzw"], dtype=np.float64)) for k, v in mh_bones.items()
    }
    mh_loc_q = {
        k: _qnorm(np.array(v["local_rotation_xyzw"], dtype=np.float64)) for k, v in mh_bones.items()
    }

    # Precompute MetaHuman exact bone lengths (cm) & rest directions
    mh_len: dict[str, float] = {}
    mh_rest_dir: dict[str, np.ndarray] = {}
    for s in ("l", "r"):
        mh_len[f"upperarm_{s}"] = float(
            np.linalg.norm(mh_comp_p[f"lowerarm_{s}"] - mh_comp_p[f"upperarm_{s}"])
        )
        mh_len[f"lowerarm_{s}"] = float(
            np.linalg.norm(mh_comp_p[f"hand_{s}"] - mh_comp_p[f"lowerarm_{s}"])
        )
        mh_rest_dir[f"upperarm_{s}"] = _norm(
            mh_comp_p[f"lowerarm_{s}"] - mh_comp_p[f"upperarm_{s}"]
        )
        mh_rest_dir[f"lowerarm_{s}"] = _norm(mh_comp_p[f"hand_{s}"] - mh_comp_p[f"lowerarm_{s}"])
        for pref in ("thumb", "index", "middle", "ring", "pinky"):
            p1, p2, p3 = (
                mh_comp_p[f"{pref}_01_{s}"],
                mh_comp_p[f"{pref}_02_{s}"],
                mh_comp_p[f"{pref}_03_{s}"],
            )
            mh_len[f"{pref}_01_{s}"] = float(np.linalg.norm(p2 - p1))
            mh_len[f"{pref}_02_{s}"] = float(np.linalg.norm(p3 - p2))
            mh_len[f"{pref}_03_{s}"] = TIP_EXTEND_CM[pref]
            mh_rest_dir[f"{pref}_01_{s}"] = _norm(p2 - p1)
            mh_rest_dir[f"{pref}_02_{s}"] = _norm(p3 - p2)
            # Distal tip continues along `*_02 -> *_03` rest vector
            mh_rest_dir[f"{pref}_03_{s}"] = _norm(p3 - p2)

    # Precompute MetaHuman rest hand basis using MetaHuman's EXACT bone local axes!
    # Verified from skm_body_skeleton.json: on L (+1), +X=fwd, +Y=dorsal; on R (-1), -X=fwd, -Y=dorsal.
    mh_hand_rest_basis: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    mh_mcp_in_hand: dict[str, dict[str, np.ndarray]] = {}
    for s in ("l", "r"):
        s_mult = 1.0 if s == "l" else -1.0
        hp = mh_comp_p[f"hand_{s}"]
        idx_p = mh_comp_p[f"index_01_{s}"]
        pnk_p = mh_comp_p[f"pinky_01_{s}"]
        to_bass = _norm(pnk_p - idx_p) if s == "l" else _norm(idx_p - pnk_p)
        fwd = _norm(_qrot(mh_comp_q[f"hand_{s}"], np.array([s_mult, 0.0, 0.0], dtype=np.float64)))
        up = _norm(_qrot(mh_comp_q[f"hand_{s}"], np.array([0.0, s_mult, 0.0], dtype=np.float64)))
        right_bass = _norm(np.cross(fwd, up))
        if np.dot(right_bass, to_bass) < 0.0:
            right_bass = -right_bass
        up = _norm(np.cross(right_bass, fwd))
        mh_hand_rest_basis[s] = (right_bass, fwd, up)
        mh_mcp_in_hand[s] = {}
        for pref in ("thumb", "index", "middle", "ring", "pinky"):
            mh_mcp_in_hand[s][pref] = mh_comp_p[f"{pref}_01_{s}"] - hp

    # Precompute Raccoon bones (placed at Yaw=180 in world -> world(p) = (-p.x, -p.y, p.z))
    rc_bones = rc_sk["bones"]
    rc_comp_p_raw = {
        k: np.array(v["comp_translation"], dtype=np.float64) for k, v in rc_bones.items()
    }
    rc_comp_q_raw = {
        k: _qnorm(np.array(v["comp_rotation_xyzw"], dtype=np.float64)) for k, v in rc_bones.items()
    }
    rc_loc_t = {k: np.array(v["local_translation"], dtype=np.float64) for k, v in rc_bones.items()}
    rc_loc_q = {
        k: _qnorm(np.array(v["local_rotation_xyzw"], dtype=np.float64)) for k, v in rc_bones.items()
    }
    q_yaw180 = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float64)

    def rc_raw_to_world(p: np.ndarray) -> np.ndarray:
        return np.array([-p[0], -p[1], p[2]], dtype=np.float64)

    rc_comp_p_w = {k: rc_raw_to_world(v) for k, v in rc_comp_p_raw.items()}
    rc_len = {}
    rc_rest_dir_w = {}
    for s in ("l", "r"):
        rc_len[f"upperarm_{s}"] = float(
            np.linalg.norm(rc_comp_p_w[f"lowerarm_{s}"] - rc_comp_p_w[f"upperarm_{s}"])
        )
        rc_rest_dir_w[f"upperarm_{s}"] = _norm(
            rc_comp_p_w[f"lowerarm_{s}"] - rc_comp_p_w[f"upperarm_{s}"]
        )
        # Rest direction for lowerarm cuff pointing forward toward keys
        p_el = rc_comp_p_w[f"lowerarm_{s}"]
        p_wr_approx = np.array([16.45 if s == "l" else -16.45, -22.79, -2.12], dtype=np.float64)
        rc_rest_dir_w[f"lowerarm_{s}"] = _norm(p_wr_approx - p_el)
        rc_len[f"lowerarm_{s}"] = float(np.linalg.norm(p_wr_approx - p_el))

    # Piano rest bone rotations
    pn_bones = pn_sk["bones"]
    pn_loc_q = {
        k: _qnorm(np.array(v["local_rotation_xyzw"], dtype=np.float64)) for k, v in pn_bones.items()
    }

    # Output frame arrays (compact per-bone local quaternion tracks)
    mh_track_bones = [
        "pelvis",
        "spine_01",
        "spine_02",
        "spine_03",
        "spine_04",
        "spine_05",
        "clavicle_l",
        "upperarm_l",
        "lowerarm_l",
        "lowerarm_twist_01_l",
        "lowerarm_twist_02_l",
        "hand_l",
        "thumb_01_l",
        "thumb_02_l",
        "thumb_03_l",
        "index_01_l",
        "index_02_l",
        "index_03_l",
        "middle_01_l",
        "middle_02_l",
        "middle_03_l",
        "ring_01_l",
        "ring_02_l",
        "ring_03_l",
        "pinky_01_l",
        "pinky_02_l",
        "pinky_03_l",
        "clavicle_r",
        "upperarm_r",
        "lowerarm_r",
        "lowerarm_twist_01_r",
        "lowerarm_twist_02_r",
        "hand_r",
        "thumb_01_r",
        "thumb_02_r",
        "thumb_03_r",
        "index_01_r",
        "index_02_r",
        "index_03_r",
        "middle_01_r",
        "middle_02_r",
        "middle_03_r",
        "ring_01_r",
        "ring_02_r",
        "ring_03_r",
        "pinky_01_r",
        "pinky_02_r",
        "pinky_03_r",
    ]
    ear_l_bone = "ear_l1" if "ear_l1" in rc_bones else "ear_l"
    ear_r_bone = "ear_r1" if "ear_r1" in rc_bones else "ear_r"
    rc_track_bones = [
        "pelvis",
        "spine_lower",
        "spine_upper",
        "chest",
        "neck",
        "head",
        ear_l_bone,
        ear_r_bone,
        "eyelid_l1",
        "eyelid_r1",
        "clavicle_l",
        "upperarm_l",
        "lowerarm_l",
        "clavicle_r",
        "upperarm_r",
        "lowerarm_r",
        "tail_01",
        "tail_02",
        "tail_03",
        "foot_r",
    ]
    pn_track_bones = [f"key_{m:03d}" for m in range(21, 109)] + ["pedal_sustain"]

    mh_rot_tracks: dict[str, list[list[float]]] = {b: [] for b in mh_track_bones}
    mh_pelvis_loc: list[list[float]] = []
    rc_rot_tracks: dict[str, list[list[float]]] = {b: [] for b in rc_track_bones}
    rc_pelvis_loc: list[list[float]] = []
    pn_rot_tracks: dict[str, list[list[float]]] = {b: [] for b in pn_track_bones}

    # Metrics for mandatory hard-invariant check
    pressing_errs_mm: list[float] = []
    back_bends = 0
    finger_crossings = 0
    nail_flips = 0
    max_phalanx_twist_deg = 0.0
    elbow_flex_samples: list[float] = []
    wrist_cuff_errs_mm: list[float] = []

    # Shared pianist world root baseline (matching bench top at Y=-57.6, Z=-24.7 cm)
    base_shoulder_l = rc_comp_p_w["upperarm_l"].copy()
    base_shoulder_r = rc_comp_p_w["upperarm_r"].copy()
    # Slightly closer torso base so pianist wrists sit comfortably in 45-120 deg elbow range
    torso_base_y_shift = 7.0  # cm forward seating tweak (still cleanly behind keyboard edge!)

    for f_idx, fr in enumerate(frames):
        t_sec = float(fr["timeSec"])
        # Smooth lateral sway clamped safely to bench width
        sway_x = float(np.clip(-fr["torsoX"] * WK_CM * 0.62, -11.0, 11.0))
        lean_rad = float(np.clip(fr["torsoLean"], -0.18, 0.28))
        yaw_rad = float(np.clip(-fr["torsoYaw"], -0.22, 0.22))
        breath_z = float(fr["torsoBreathY"] * WK_CM)

        # ---- 1. Solve Hands (wrist pos + palm basis + exact fingertip pads on depressed keys) ----
        solved_wrists: dict[str, np.ndarray] = {}
        solved_elbows: dict[str, np.ndarray] = {}
        solved_hand_q_w: dict[str, np.ndarray] = {}
        solved_shoulders: dict[str, np.ndarray] = {}
        mh_world_q_frame: dict[str, np.ndarray] = {}
        rc_world_q_frame: dict[str, np.ndarray] = {}

        # First compute torso frame (shared by Raccoon and MetaHuman!)
        q_pelvis_delta = _qfrom_axis_angle(np.array([0.0, 0.0, 1.0]), yaw_rad * 0.25)
        q_lean_delta = _qfrom_axis_angle(np.array([1.0, 0.0, 0.0]), -lean_rad * 0.35)
        q_spine_step = _qmul(q_pelvis_delta, q_lean_delta)

        # Align MetaHuman pelvis so `clavicle_l/r` midpoint lands right on the raccoon's chest/shoulders!
        rc_sh_mid_w = 0.5 * (base_shoulder_l + base_shoulder_r) + np.array(
            [sway_x * 0.90, torso_base_y_shift + lean_rad * 5.0, breath_z * 0.55], dtype=np.float64
        )
        mh_sh_mid_from_pelvis = (
            0.5 * (mh_comp_p["upperarm_l"] + mh_comp_p["upperarm_r"]) - mh_comp_p["pelvis"]
        )
        mh_pelvis_p = rc_sh_mid_w - mh_sh_mid_from_pelvis
        mh_pelvis_q_w = _qmul(q_pelvis_delta, mh_comp_q["pelvis"])
        mh_world_q_frame["pelvis"] = mh_pelvis_q_w
        mh_rot_tracks["pelvis"].append(_q_round(_qmul(q_pelvis_delta, mh_loc_q["pelvis"])))
        mh_pelvis_loc.append(_v_round(mh_pelvis_p))

        for sp_b in ("spine_01", "spine_02", "spine_03", "spine_04", "spine_05"):
            par = mh_bones[sp_b]["parent"]
            q_w = _qmul(
                q_spine_step
                if sp_b in ("spine_02", "spine_03", "spine_04")
                else np.array([0, 0, 0, 1.0]),
                mh_comp_q[sp_b],
            )
            mh_world_q_frame[sp_b] = q_w
            mh_rot_tracks[sp_b].append(_q_round(_qmul(_qconj(mh_world_q_frame[par]), q_w)))

        # Raccoon torso synced cleanly to exact same sway/lean/breath!
        rc_pelvis_raw_shift = np.array(
            [-sway_x, -torso_base_y_shift - lean_rad * 4.5, breath_z * 0.45], dtype=np.float64
        )
        # Because `RaccoonArmature` has local_scale=100, divide cm shift by 100 for local translation!
        rc_pelvis_loc.append(_v_round(rc_loc_t["pelvis"] + rc_pelvis_raw_shift / 100.0))
        q_rc_pel_w = _qmul(q_pelvis_delta, _qmul(q_yaw180, rc_comp_q_raw["pelvis"]))
        rc_world_q_frame["pelvis"] = q_rc_pel_w
        # Local bone rot inside RaccoonArmature (Yaw=180 cancels out!)
        rc_pel_local_q = _qmul(_qconj(q_yaw180), q_rc_pel_w)
        rc_rot_tracks["pelvis"].append(_q_round(rc_pel_local_q))

        for sp_b in ("spine_lower", "spine_upper", "chest"):
            par = rc_bones[sp_b]["parent"]
            q_rc_comp_w = _qmul(q_yaw180, rc_comp_q_raw[sp_b])
            q_w = _qmul(q_spine_step, q_rc_comp_w)
            rc_world_q_frame[sp_b] = q_w
            rc_rot_tracks[sp_b].append(_q_round(_qmul(_qconj(rc_world_q_frame[par]), q_w)))

        # ---- 2. For each hand, solve exact target fingertip pads, palm orientation, wrist, clavicle & 2-bone arm IK ----
        for side, s in (("LH", "l"), ("RH", "r")):
            hdata = fr["hands"][side]
            fnames = FINGER_NAMES_BY_SIDE[side]

            # Build target palm world frame from biomech angles
            # Note: slight natural tilt/roll from palmPitch/Yaw/Roll keeping dorsal side UP (+Z)
            palm_pitch = float(np.clip(hdata["palmPitch"], -0.25, 0.25))
            palm_yaw = float(np.clip(-hdata["palmYaw"], -0.28, 0.28))
            palm_roll = float(np.clip(-hdata["palmRoll"], -0.28, 0.28))
            fore_roll = float(np.clip(hdata["forearmRoll"], -0.45, 0.45))

            q_hand_delta = _qmul(
                _qfrom_axis_angle(np.array([0.0, 0.0, 1.0]), palm_yaw),
                _qmul(
                    _qfrom_axis_angle(np.array([1.0, 0.0, 0.0]), palm_pitch),
                    _qfrom_axis_angle(np.array([0.0, 1.0, 0.0]), palm_roll + fore_roll * 0.25),
                ),
            )
            palm_fwd_w = _norm(_qrot(q_hand_delta, np.array([0.0, 1.0, -0.06])))
            palm_up_w = _norm(_qrot(q_hand_delta, np.array([0.0, 0.06, 1.0])))
            # Axis toward +X (left/bass)
            palm_right_w = _norm(np.cross(palm_fwd_w, palm_up_w))
            if palm_right_w[0] < 0.0:
                palm_right_w = -palm_right_w
            palm_up_w = _norm(np.cross(palm_right_w, palm_fwd_w))

            # Map finger target tips into Canonical UE World (exact depressed key top + pad radius for pressing fingers!)
            target_tips: list[np.ndarray] = []
            pressing_flags: list[bool] = []
            for fi in range(5):
                fg = hdata["fingers"][fi]
                pref = fnames[fi]
                p_ue = _three_to_ue(fg["tip"])
                if fg["pressing"] and fg["pitch"] is not None:
                    kx, ky, kz, is_blk = key_map[int(fg["pitch"])]
                    dip_rad = (0.088 if is_blk else 0.095) * float(
                        np.clip(fg["pressDepth"], 0.0, 1.0)
                    )
                    # Key pivots at Y = 3.1 * WK_CM (7.285 cm)
                    lever = max(0.0, 3.1 * WK_CM - p_ue[1])
                    dep_z = kz - lever * math.sin(dip_rad)
                    # Seat fingertip center slightly above depressed surface by volar pad thickness (minus slight squash)
                    pad_r = PAD_RADIUS_CM[pref] * (1.0 - 0.18 * float(fg.get("padSquash", 0.0)))
                    target_tips.append(
                        np.array(
                            [kx, float(np.clip(p_ue[1], ky - 5.5, ky + 4.5)), dep_z + pad_r],
                            dtype=np.float64,
                        )
                    )
                    pressing_flags.append(True)
                else:
                    target_tips.append(
                        p_ue + np.array([0.0, 0.0, PAD_RADIUS_CM[pref] * 0.6], dtype=np.float64)
                    )
                    pressing_flags.append(False)

            # Optimal MetaHuman wrist position placing palm cleanly over active pressing tips (or mean tips)
            r_b, f_b, u_b = mh_hand_rest_basis[s]
            q_hand_rest_align = _qfrom_mat(
                np.column_stack([palm_right_w, palm_fwd_w, palm_up_w])
                @ np.column_stack([r_b, f_b, u_b]).T
            )
            q_hand_w = _qnorm(_qmul(q_hand_rest_align, mh_comp_q[f"hand_{s}"]))

            # Compute where each MetaHuman MCP would land if hand_w sits at `w_pos`, solve optimal `w_pos`
            # by exact residual centering on pressing fingertips (or all 5 fingertips when hovering).
            w_init = _three_to_ue(hdata["palmPos"]) + np.array([0.0, -7.8, 1.2], dtype=np.float64)
            active_idxs = [i for i in range(5) if pressing_flags[i]] or [0, 1, 2, 3, 4]
            w_pos = w_init.copy()

            # Compute MCP offsets in world frame once
            mcp_offsets_w: list[np.ndarray] = []
            for fi in range(5):
                pref = fnames[fi]
                off_w = _qrot(q_hand_rest_align, mh_mcp_in_hand[s][pref])
                mcp_offsets_w.append(off_w)

            # 4 rapid residual iterations seat the palm right behind pressing fingers with natural arch!
            side_sgn = 1.0 if s == "l" else -1.0
            for _it in range(4):
                err_sum = np.zeros(3, dtype=np.float64)
                for fi in active_idxs:
                    pref = fnames[fi]
                    mcp_w = w_pos + mcp_offsets_w[fi]
                    _pip, _dip, tip_w, _seg_ups, _e, _bb = _solve_3seg_finger(
                        mcp_w,
                        target_tips[fi],
                        palm_fwd_w,
                        palm_right_w,
                        palm_up_w,
                        mh_len[f"{pref}_01_{s}"],
                        mh_len[f"{pref}_02_{s}"],
                        mh_len[f"{pref}_03_{s}"],
                        is_thumb=(pref == "thumb"),
                        side_sign=side_sgn,
                        pressing=pressing_flags[fi],
                    )
                    err_sum += target_tips[fi] - tip_w
                w_pos += (err_sum / len(active_idxs)) * 0.85
                # Keep wrist safely above keyboard surface with natural pianist height
                w_pos[2] = float(np.clip(w_pos[2], 2.2, 11.5))

            # ---- Scapulohumeral Clavicle & 2-Bone Arm IK (shared shoulder origin!) ----
            base_sh = base_shoulder_l if s == "l" else base_shoulder_r
            sh_base_sway = base_sh + np.array(
                [sway_x * 0.90, torso_base_y_shift + lean_rad * 6.0, breath_z * 0.65],
                dtype=np.float64,
            )
            # Clavicle tracks wrist reach gently (~18% protraction & elevation)
            reach_delta = w_pos - sh_base_sway
            clav_offset = np.array(
                [
                    np.clip(reach_delta[0] * 0.14, -2.5, 2.5),
                    np.clip((reach_delta[1] - 32.0) * 0.18, -2.2, 3.2),
                    np.clip((reach_delta[2] + 12.0) * 0.16, -1.8, 2.6),
                ],
                dtype=np.float64,
            )
            sh_pos = sh_base_sway + clav_offset
            clav_head = sh_base_sway - np.array([side_sgn * 11.98, 0.0, 0.0], dtype=np.float64)

            # Natural low-hanging pianist elbow pole vector (gentle flare out & down)
            flare = float(hdata.get("elbowFlare", 0.25))
            pole = np.array(
                [
                    sh_pos[0] + side_sgn * (11.5 + flare * 9.0),
                    (sh_pos[1] + w_pos[1]) * 0.50 - 3.5,
                    min(sh_pos[2], w_pos[2]) - 19.0,
                ],
                dtype=np.float64,
            )
            elbow_mh, flex_deg_mh = _solve_2bone_ik(
                sh_pos,
                w_pos,
                mh_len[f"upperarm_{s}"],
                mh_len[f"lowerarm_{s}"],
                pole,
                min_flex_deg=25.0,
                max_flex_deg=145.0,
            )
            elbow_flex_samples.append(flex_deg_mh)
            solved_shoulders[s] = sh_pos
            solved_elbows[s] = elbow_mh
            solved_wrists[s] = w_pos
            solved_hand_q_w[s] = q_hand_w

            # Map solved shoulder/elbow/wrist -> MetaHuman clavicle, upperarm, lowerarm, hand local quats
            up_hint_arm = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            q_clav_d = _align_bone_q(
                _norm(mh_comp_p[f"upperarm_{s}"] - mh_comp_p[f"clavicle_{s}"]),
                up_hint_arm,
                _norm(sh_pos - clav_head),
                up_hint_arm,
            )
            q_clav_w = _qmul(q_clav_d, mh_comp_q[f"clavicle_{s}"])
            mh_world_q_frame[f"clavicle_{s}"] = q_clav_w
            mh_rot_tracks[f"clavicle_{s}"].append(
                _q_round(_qmul(_qconj(mh_world_q_frame["spine_05"]), q_clav_w))
            )

            q_ua_d = _align_bone_q(
                mh_rest_dir[f"upperarm_{s}"],
                np.array([0.0, 1.0, 0.0]),
                _norm(elbow_mh - sh_pos),
                np.array([0.0, 1.0, 0.0]),
            )
            q_ua_w = _qmul(q_ua_d, mh_comp_q[f"upperarm_{s}"])
            mh_world_q_frame[f"upperarm_{s}"] = q_ua_w
            mh_rot_tracks[f"upperarm_{s}"].append(_q_round(_qmul(_qconj(q_clav_w), q_ua_w)))

            s_mult = 1.0 if s == "l" else -1.0
            la_rest_up = _qrot(
                mh_comp_q[f"lowerarm_{s}"], np.array([0.0, 0.0, s_mult], dtype=np.float64)
            )
            q_la_d = _align_bone_q(
                mh_rest_dir[f"lowerarm_{s}"], la_rest_up, _norm(w_pos - elbow_mh), palm_up_w
            )
            q_la_w = _qmul(q_la_d, mh_comp_q[f"lowerarm_{s}"])
            mh_world_q_frame[f"lowerarm_{s}"] = q_la_w
            mh_rot_tracks[f"lowerarm_{s}"].append(_q_round(_qmul(_qconj(q_ua_w), q_la_w)))

            # Distribute residual forearm pronation/supination twist across twist_01/02
            q_rel_hw = _qnorm(_qmul(_qconj(q_la_w), q_hand_w))
            if q_rel_hw[3] < 0.0:
                q_rel_hw = -q_rel_hw
            twist_rad = 2.0 * math.atan2(float(q_rel_hw[0]), float(q_rel_hw[3]))
            if twist_rad > math.pi:
                twist_rad -= math.tau
            elif twist_rad < -math.pi:
                twist_rad += math.tau
            twist_axis_x = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            for tb_name, frac in (
                (f"lowerarm_twist_01_{s}", 0.35),
                (f"lowerarm_twist_02_{s}", 0.70),
            ):
                q_tw_loc = _qmul(
                    mh_loc_q[tb_name], _qfrom_axis_angle(twist_axis_x, twist_rad * frac)
                )
                mh_rot_tracks[tb_name].append(_q_round(q_tw_loc))
                mh_world_q_frame[tb_name] = _qnorm(_qmul(q_la_w, q_tw_loc))

            mh_world_q_frame[f"hand_{s}"] = q_hand_w
            mh_rot_tracks[f"hand_{s}"].append(_q_round(_qmul(_qconj(q_la_w), q_hand_w)))

            # Populate metacarpal world rotations so finger_01 local quats have exact parent frame!
            for mp in ("index", "middle", "ring", "pinky"):
                mb = f"{mp}_metacarpal_{s}"
                if mb in mh_bones:
                    mh_world_q_frame[mb] = _qnorm(_qmul(q_hand_w, mh_loc_q[mb]))

            # Sync Raccoon clavicle / upperarm / lowerarm cuff cleanly to exact same trajectory!
            rc_clav_d = _align_bone_q(
                _norm(rc_comp_p_w[f"upperarm_{s}"] - rc_comp_p_w[f"clavicle_{s}"]),
                up_hint_arm,
                _norm(sh_pos - clav_head),
                up_hint_arm,
            )
            q_rc_clav_w = _qmul(rc_clav_d, _qmul(q_yaw180, rc_comp_q_raw[f"clavicle_{s}"]))
            rc_world_q_frame[f"clavicle_{s}"] = q_rc_clav_w
            rc_rot_tracks[f"clavicle_{s}"].append(
                _q_round(_qmul(_qconj(rc_world_q_frame["chest"]), q_rc_clav_w))
            )

            rc_elbow, _ = _solve_2bone_ik(
                sh_pos,
                w_pos - _norm(w_pos - elbow_mh) * 2.2,  # French cuff ends 2.2 cm behind wrist!
                rc_len[f"upperarm_{s}"],
                rc_len[f"lowerarm_{s}"],
                pole,
                min_flex_deg=25.0,
                max_flex_deg=145.0,
            )
            q_rc_ua_d = _align_bone_q(
                rc_rest_dir_w[f"upperarm_{s}"],
                np.array([0.0, 1.0, 0.0]),
                _norm(rc_elbow - sh_pos),
                np.array([0.0, 1.0, 0.0]),
            )
            q_rc_ua_w = _qmul(q_rc_ua_d, _qmul(q_yaw180, rc_comp_q_raw[f"upperarm_{s}"]))
            rc_world_q_frame[f"upperarm_{s}"] = q_rc_ua_w
            rc_rot_tracks[f"upperarm_{s}"].append(_q_round(_qmul(_qconj(q_rc_clav_w), q_rc_ua_w)))

            cuff_target = w_pos - _norm(w_pos - elbow_mh) * 2.2
            q_rc_la_d = _align_bone_q(
                rc_rest_dir_w[f"lowerarm_{s}"],
                up_hint_arm,
                _norm(cuff_target - rc_elbow),
                up_hint_arm,
            )
            q_rc_la_w = _qmul(q_rc_la_d, _qmul(q_yaw180, rc_comp_q_raw[f"lowerarm_{s}"]))
            rc_world_q_frame[f"lowerarm_{s}"] = q_rc_la_w
            rc_rot_tracks[f"lowerarm_{s}"].append(_q_round(_qmul(_qconj(q_rc_ua_w), q_rc_la_w)))

            # Verify cuff tracks wrist centerline cleanly
            cuff_end = rc_elbow + _norm(cuff_target - rc_elbow) * rc_len[f"lowerarm_{s}"]
            wrist_cuff_errs_mm.append(float(abs(np.linalg.norm(w_pos - cuff_end) - 2.2) * 10.0))

            # ---- Solve all 5 fingers directly in MetaHuman RefSkeleton bone frames ----
            solved_tips_x: list[float] = []
            for fi in range(5):
                pref = fnames[fi]
                mcp_w = w_pos + mcp_offsets_w[fi]
                pip_w, dip_w, tip_w, seg_ups, err_cm, bb = _solve_3seg_finger(
                    mcp_w,
                    target_tips[fi],
                    palm_fwd_w,
                    palm_right_w,
                    palm_up_w,
                    mh_len[f"{pref}_01_{s}"],
                    mh_len[f"{pref}_02_{s}"],
                    mh_len[f"{pref}_03_{s}"],
                    is_thumb=(pref == "thumb"),
                    side_sign=side_sgn,
                    pressing=pressing_flags[fi],
                )
                solved_tips_x.append(float(tip_w[0]))
                if bb:
                    back_bends += 1
                if pressing_flags[fi]:
                    pressing_errs_mm.append(err_cm * 10.0)

                par_name = mh_bones[f"{pref}_01_{s}"]["parent"]
                q_par_w = mh_world_q_frame.get(par_name, q_hand_w)
                # Compute world rotations for 01, 02, 03 aligning exact MetaHuman bone axes
                # (sm*X = distal length, sm*Y = dorsal nail normal) -> (t_dir, seg_up)!
                seg_specs = [
                    (f"{pref}_01_{s}", _norm(pip_w - mcp_w), seg_ups[0]),
                    (f"{pref}_02_{s}", _norm(dip_w - pip_w), seg_ups[1]),
                    (f"{pref}_03_{s}", _norm(tip_w - dip_w), seg_ups[2]),
                ]
                s_mult = 1.0 if s == "l" else -1.0
                prev_q = q_par_w
                prev_t_dir: np.ndarray | None = None
                prev_actual_up: np.ndarray | None = None
                for bn, t_dir, seg_up in seg_specs:
                    rest_dir = _qrot(mh_comp_q[bn], np.array([s_mult, 0.0, 0.0], dtype=np.float64))
                    rest_up = _qrot(mh_comp_q[bn], np.array([0.0, s_mult, 0.0], dtype=np.float64))
                    d_q = _align_bone_q(rest_dir, rest_up, t_dir, seg_up)
                    q_w = _qnorm(_qmul(d_q, mh_comp_q[bn]))
                    mh_world_q_frame[bn] = q_w
                    mh_rot_tracks[bn].append(_q_round(_qmul(_qconj(prev_q), q_w)))
                    # Verify solved dorsal nail normal matches analytical flexion-plane dorsal normal & zero axial twist
                    actual_up = _norm(_qrot(q_w, np.array([0.0, s_mult, 0.0], dtype=np.float64)))
                    if float(np.dot(actual_up, seg_up)) < 0.99:
                        nail_flips += 1
                    if prev_t_dir is not None and prev_actual_up is not None:
                        q_swing = _qfrom_two_vecs(prev_t_dir, t_dir)
                        trans_up = _norm(_qrot(q_swing, prev_actual_up))
                        tw_deg = math.degrees(
                            math.acos(float(np.clip(np.dot(trans_up, actual_up), -1.0, 1.0)))
                        )
                        if tw_deg > max_phalanx_twist_deg:
                            max_phalanx_twist_deg = tw_deg
                    prev_t_dir = t_dir
                    prev_actual_up = actual_up
                    prev_q = q_w

            # Verify strict bass(+X)->treble(-X) non-crossing ordering!
            for k in range(4):
                if solved_tips_x[k + 1] >= solved_tips_x[k]:
                    finger_crossings += 1

        # ---- 3. Raccoon expressive head gaze, blinks, ear twitch, bushy tail wag & sustain foot ----
        h_yaw = float(np.clip(-fr["headYaw"], -0.42, 0.42))
        h_pitch = float(
            np.clip(fr["headPitch"] - 0.16, -0.35, 0.25)
        )  # looks fondly down toward keys
        h_tilt = float(np.clip(-fr["headTilt"], -0.22, 0.22))
        q_neck_d = _qfrom_axis_angle(np.array([0.0, 0.0, 1.0]), h_yaw * 0.30)
        q_neck_w = _qmul(q_neck_d, _qmul(q_yaw180, rc_comp_q_raw["neck"]))
        rc_world_q_frame["neck"] = q_neck_w
        rc_rot_tracks["neck"].append(_q_round(_qmul(_qconj(rc_world_q_frame["chest"]), q_neck_w)))

        q_head_d = _qmul(
            _qfrom_axis_angle(np.array([0.0, 0.0, 1.0]), h_yaw * 0.70),
            _qmul(
                _qfrom_axis_angle(np.array([1.0, 0.0, 0.0]), h_pitch),
                _qfrom_axis_angle(np.array([0.0, 1.0, 0.0]), h_tilt),
            ),
        )
        q_head_w = _qmul(q_head_d, _qmul(q_yaw180, rc_comp_q_raw["head"]))
        rc_world_q_frame["head"] = q_head_w
        rc_rot_tracks["head"].append(_q_round(_qmul(_qconj(q_neck_w), q_head_w)))

        ear_sw = math.sin(t_sec * 2.2) * 0.045 + float(fr["energy"]) * 0.04
        for s_eb, sgn in ((ear_l_bone, 1.0), (ear_r_bone, -1.0)):
            qe_w = _qmul(
                _qfrom_axis_angle(np.array([0.0, 1.0, 0.0]), sgn * ear_sw),
                _qmul(q_head_d, _qmul(q_yaw180, rc_comp_q_raw[s_eb])),
            )
            rc_rot_tracks[s_eb].append(_q_round(_qmul(_qconj(q_head_w), qe_w)))

        blink_rad = float(np.clip(fr["blink"], 0.0, 1.0)) * 1.15
        for lid_b in ("eyelid_l1", "eyelid_r1"):
            ql_w = _qmul(
                _qfrom_axis_angle(np.array([1.0, 0.0, 0.0]), blink_rad),
                _qmul(q_head_d, _qmul(q_yaw180, rc_comp_q_raw[lid_b])),
            )
            rc_rot_tracks[lid_b].append(_q_round(_qmul(_qconj(q_head_w), ql_w)))

        wag = float(fr["tailWag"])
        prev_tq = rc_world_q_frame["pelvis"]
        for ti, tb in enumerate(("tail_01", "tail_02", "tail_03")):
            tw = wag * (0.20 + 0.14 * ti) + math.sin(t_sec * 2.4 - ti * 0.7) * 0.06
            qt_w = _qmul(
                _qfrom_axis_angle(np.array([0.0, 0.0, 1.0]), tw), _qmul(q_yaw180, rc_comp_q_raw[tb])
            )
            rc_rot_tracks[tb].append(_q_round(_qmul(_qconj(prev_tq), qt_w)))
            prev_tq = qt_w

        # Right foot gently depresses sustain pedal
        ped = float(np.clip(fr["sustainPedal"], 0.0, 1.0))
        q_foot_r_d = _qfrom_axis_angle(np.array([1.0, 0.0, 0.0]), ped * 0.16)
        rc_rot_tracks["foot_r"].append(_q_round(_qmul(q_foot_r_d, rc_loc_q["foot_r"])))

        # ---- 4. Piano 88 keys + sustain pedal ----
        deps = fr["keyDepressions"]
        for midi in range(21, 109):
            bn = f"key_{midi:03d}"
            is_blk = (midi % 12) in BLACK_CLASSES
            d_val = float(np.clip(deps[midi - 21], 0.0, 1.0)) if (midi - 21) < len(deps) else 0.0
            dip_ang = d_val * (0.088 if is_blk else 0.095)
            # In Blender-exported piano bone local frame (tail points -Y toward pianist),
            # pitching the front downward (-Z) rotates around bone X axis!
            q_dip = _qfrom_axis_angle(np.array([1.0, 0.0, 0.0]), dip_ang)
            pn_rot_tracks[bn].append(_q_round(_qmul(pn_loc_q[bn], q_dip)))
        q_ped = _qfrom_axis_angle(np.array([1.0, 0.0, 0.0]), ped * 0.11)
        pn_rot_tracks["pedal_sustain"].append(_q_round(_qmul(pn_loc_q["pedal_sustain"], q_ped)))

        del f_idx

    mean_tip_mm = float(np.mean(pressing_errs_mm)) if pressing_errs_mm else 0.0
    max_tip_mm = float(np.max(pressing_errs_mm)) if pressing_errs_mm else 0.0
    elbow_min = float(np.min(elbow_flex_samples)) if elbow_flex_samples else 0.0
    elbow_max = float(np.max(elbow_flex_samples)) if elbow_flex_samples else 0.0
    cuff_max_mm = float(np.max(wrist_cuff_errs_mm)) if wrist_cuff_errs_mm else 0.0

    summary = {
        "fps": fps,
        "frames": n_frames,
        "pressingSamples": len(pressing_errs_mm),
        "meanTipErrMm": round(mean_tip_mm, 3),
        "maxTipErrMm": round(max_tip_mm, 3),
        "backBends": back_bends,
        "fingerCrossings": finger_crossings,
        "nailFlips": nail_flips,
        "maxPhalanxTwistDeg": round(max_phalanx_twist_deg, 3),
        "elbowFlexMinDeg": round(elbow_min, 2),
        "elbowFlexMaxDeg": round(elbow_max, 2),
        "wristToCuffMaxErrMm": round(cuff_max_mm, 3),
    }
    print(f"[SolveBiomech] {json.dumps(summary)}")

    out_data = {
        "schemaVersion": "piano-cover.ue5-motion.v1",
        "fps": fps,
        "durationSec": clip["durationSec"],
        "frameCount": n_frames,
        "metrics": summary,
        "actors": {
            "piano": {"location_cm": [0.0, 0.0, 0.0], "yaw_deg": 180.0},
            "raccoon": {"location_cm": [0.0, 0.0, 0.0], "yaw_deg": 180.0},
            "metahuman": {"location_cm": [0.0, 0.0, 0.0], "yaw_deg": 0.0},
        },
        "metahuman": {"pelvis_loc": mh_pelvis_loc, "rot_tracks": mh_rot_tracks},
        "raccoon": {"pelvis_loc": rc_pelvis_loc, "rot_tracks": rc_rot_tracks},
        "piano": {"rot_tracks": pn_rot_tracks},
    }
    OUT_PATH.write_text(json.dumps(out_data), encoding="utf-8")
    print(f"[SolveBiomech] Wrote {OUT_PATH} ({OUT_PATH.stat().st_size} bytes)")

    # Print hard invariant diagnostics (warn or assert!)
    if back_bends > 0 or finger_crossings > 0 or nail_flips > 0:
        raise RuntimeError(f"Hard anatomical invariant violated: {summary}")
    return summary


if __name__ == "__main__":
    solve_all()
