#!/usr/bin/env python3
"""Solve full-body seated photoreal MetaHuman Studio Twin pianist biomechanics for UE 5.7.

Reuses quaternion, 2-bone IK, and zero-flip 3-segment finger utilities directly from
`scripts/ue5/solve_metahuman_biomech.py` without modifying it.

Places the adult human seated on the concert piano bench (`bench top Z = -24.7 cm`,
`floor Z = -71.675 cm`, `white-key top Z = 0.0 cm`), solving:
  - Seated pelvis sway/lean/breath + natural spine curve (`spine_01..05`)
  - Neck & head gaze (`neck_01`, `neck_02`, `head`) looking down warmly toward keys/music
  - 2-bone leg IK (`thigh_l/r`, `calf_l/r`, `foot_l/r`, `ball_l/r`) with left foot flat on rug
    and right foot articulating smoothly over the brass sustain pedal
  - Scapulohumeral clavicle, 2-bone arm IK, forearm pronation twist (`lowerarm_twist_01/02`),
    and all 30 finger phalanges with hard zero-flip / zero-backbend / zero-crossing invariants.

Outputs `outputs/stage3_ue5/studio_twin/ue5_twin_motion_solved.json`.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from solve_metahuman_biomech import (  # noqa: E402
    BLACK_CLASSES,
    CLIP_PATH,
    FINGER_NAMES_BY_SIDE,
    PAD_RADIUS_CM,
    PN_SKEL_PATH,
    TIP_EXTEND_CM,
    WK_CM,
    _align_bone_q,
    _build_key_surface_map,
    _norm,
    _q_round,
    _qconj,
    _qfrom_axis_angle,
    _qfrom_mat,
    _qfrom_two_vecs,
    _qmul,
    _qnorm,
    _qrot,
    _solve_2bone_ik,
    _solve_3seg_finger,
    _three_to_ue,
    _v_round,
)

TWIN_DIR = _SCRIPT_DIR.parent.parent / "outputs/stage3_ue5/studio_twin"
TWIN_SKEL_PATH = TWIN_DIR / "studio_twin_body_skeleton.json"
OUT_PATH = TWIN_DIR / "ue5_twin_motion_solved.json"

SMOOTH_METRIC_BONES: tuple[str, ...] = (
    "upperarm_r",
    "lowerarm_l",
    "lowerarm_r",
    "hand_r",
    "index_01_l",
    "index_02_l",
    "index_01_r",
    "pinky_01_r",
)

POST_SMOOTH_BONES: frozenset[str] = frozenset(
    {
        "pelvis",
        "spine_01",
        "spine_02",
        "spine_03",
        "spine_04",
        "spine_05",
        "neck_01",
        "neck_02",
        "head",
        "thigh_l",
        "calf_l",
        "foot_l",
        "ball_l",
        "thigh_r",
        "calf_r",
        "foot_r",
        "ball_r",
    }
)


def _smooth_1d(arr: np.ndarray, sigma: float) -> np.ndarray:
    """Zero-phase reflect-padded 1D Gaussian filter along axis 0."""
    data = np.asarray(arr, dtype=np.float64)
    if sigma <= 1e-4 or data.shape[0] < 3:
        return data.copy()
    n = data.shape[0]
    radius = max(1, int(math.ceil(3.0 * sigma)))
    xs = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (xs / sigma) ** 2)
    kernel /= kernel.sum()
    pad_mode = "reflect" if radius < n else "edge"
    pad_width = [(radius, radius)] + [(0, 0)] * (data.ndim - 1)
    padded = np.pad(data, pad_width, mode=pad_mode)
    out = np.zeros_like(data, dtype=np.float64)
    for k_i, w in enumerate(kernel):
        out += w * padded[k_i : k_i + n]
    return out


def _enforce_quat_continuity(q_seq: list[np.ndarray]) -> list[np.ndarray]:
    """Ensure consecutive quaternions lie on the same hemisphere."""
    if not q_seq:
        return []
    out: list[np.ndarray] = [_qnorm(np.asarray(q_seq[0], dtype=np.float64))]
    for q_raw in q_seq[1:]:
        q = _qnorm(np.asarray(q_raw, dtype=np.float64))
        if float(np.dot(q, out[-1])) < 0.0:
            q = -q
        out.append(q)
    return out


def _smooth_quat_track(q_seq: list[np.ndarray], sigma: float) -> list[np.ndarray]:
    """Hemisphere-aligned Gaussian quaternion smoothing with re-normalization."""
    cont = _enforce_quat_continuity(q_seq)
    if len(cont) < 3 or sigma <= 1e-4:
        return cont
    arr = np.stack(cont, axis=0)
    smoothed = _smooth_1d(arr, sigma)
    return _enforce_quat_continuity([_qnorm(smoothed[i]) for i in range(len(cont))])


def _build_d2td2(n: int) -> np.ndarray:
    """Build second-difference smoothness penalty matrix D2^T @ D2 for n frames."""
    d2 = np.zeros((max(0, n - 2), n), dtype=np.float64)
    if n >= 3:
        idx = np.arange(n - 2)
        d2[idx, idx] = 1.0
        d2[idx, idx + 1] = -2.0
        d2[idx, idx + 2] = 1.0
    return d2.T @ d2


def _spline_smooth(y: np.ndarray, weights: np.ndarray, lam: float, d2td2: np.ndarray) -> np.ndarray:
    """Solve C2 weighted cubic smoothing spline: (diag(w) + lam * D2^T D2) X = diag(w) Y."""
    data = np.asarray(y, dtype=np.float64)
    n = data.shape[0]
    if n < 3 or lam <= 1e-9:
        return data.copy()
    w = np.asarray(weights, dtype=np.float64)
    a = lam * d2td2.copy()
    a[np.arange(n), np.arange(n)] += w
    rhs = (w[:, None] * data) if data.ndim == 2 else (w * data)
    return np.linalg.solve(a, rhs)


def _solve_finger_angles_continuous(
    mcp: np.ndarray,
    target_tip: np.ndarray,
    palm_fwd: np.ndarray,
    palm_right: np.ndarray,
    palm_up: np.ndarray,
    l1: float,
    l2: float,
    l3: float,
    is_thumb: bool,
    press_w: float,
    prev_q: tuple[float, float] | None,
) -> tuple[float, float, float]:
    """Solve continuous, temporally damped physiological finger angles (abd, q1, q2)."""
    rel = target_tip - mcp
    fwd_proj = float(np.dot(rel, palm_fwd))
    lat_proj = float(np.dot(rel, palm_right))
    max_abd = math.radians(48.0 if is_thumb else 14.0)
    raw_abd = math.atan2(lat_proj, max(1.0, fwd_proj if not is_thumb else max(0.5, fwd_proj)))
    abd = float(np.clip(raw_abd, -max_abd, max_abd))

    if is_thumb:
        dir_h = _norm(palm_fwd * math.cos(abd) + palm_right * math.sin(abd) - palm_up * 0.14)
    else:
        dir_h = _norm(palm_fwd * math.cos(abd) + palm_right * math.sin(abd))
    down_n = _norm(-palm_up - dir_h * float(np.dot(-palm_up, dir_h)))
    r_t = float(np.dot(rel, dir_h))
    d_t = float(np.dot(rel, down_n))

    q1_lo = math.radians(4.0 if is_thumb else 6.0)
    q1_hi = math.radians(52.0 if is_thumb else 78.0)
    q2_lo = math.radians(8.0 if is_thumb else 14.0)
    q2_hi = math.radians(52.0 if is_thumb else 92.0)
    q3_ratio = 0.55 if is_thumb else 0.58
    q3_lo = math.radians(6.0)
    q3_hi = math.radians(58.0)

    arch_w = 0.08 * (1.0 - 0.90 * press_w)
    prev_w = (0.005 + 0.06 * (1.0 - press_w)) if prev_q is not None else 0.0
    pq1, pq2 = prev_q if prev_q is not None else (0.38, 0.55)

    def eval_cost(q1: float, q2: float) -> float:
        q3 = min(q3_hi, max(q3_lo, q2 * q3_ratio))
        a1 = q1
        a2 = q1 + q2
        a3 = q1 + q2 + q3
        r3 = l1 * math.cos(a1) + l2 * math.cos(a2) + l3 * math.cos(a3)
        d3 = l1 * math.sin(a1) + l2 * math.sin(a2) + l3 * math.sin(a3)
        return (
            (r3 - r_t) ** 2
            + (d3 - d_t) ** 2
            + arch_w * (q2 - 0.58) ** 2
            + prev_w * ((q1 - pq1) ** 2 + (q2 - pq2) ** 2)
        )

    best_q1, best_q2, best_err = pq1, pq2, 1e9
    for q1 in np.linspace(q1_lo, q1_hi, 10):
        for q2 in np.linspace(q2_lo, q2_hi, 10):
            err = eval_cost(float(q1), float(q2))
            if err < best_err:
                best_err = err
                best_q1, best_q2 = float(q1), float(q2)

    step1, step2 = (q1_hi - q1_lo) / 9.0, (q2_hi - q2_lo) / 9.0
    for _ in range(7):
        step1 *= 0.5
        step2 *= 0.5
        for _iter in range(4):
            improved = False
            for dq1, dq2 in ((step1, 0.0), (-step1, 0.0), (0.0, step2), (0.0, -step2)):
                c1 = min(q1_hi, max(q1_lo, best_q1 + dq1))
                c2 = min(q2_hi, max(q2_lo, best_q2 + dq2))
                err = eval_cost(c1, c2)
                if err < best_err - 1e-9:
                    best_err = err
                    best_q1, best_q2 = c1, c2
                    improved = True
            if not improved:
                break
    return abd, best_q1, best_q2


def _fk_3seg_finger(
    mcp: np.ndarray,
    palm_fwd: np.ndarray,
    palm_right: np.ndarray,
    palm_up: np.ndarray,
    l1: float,
    l2: float,
    l3: float,
    is_thumb: bool,
    side_sign: float,
    abd: float,
    q1: float,
    q2: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Exact FK reconstruction matching `_solve_3seg_finger` dorsal normal conventions."""
    if is_thumb:
        dir_h = _norm(palm_fwd * math.cos(abd) + palm_right * math.sin(abd) - palm_up * 0.14)
    else:
        dir_h = _norm(palm_fwd * math.cos(abd) + palm_right * math.sin(abd))
    down_n = _norm(-palm_up - dir_h * float(np.dot(-palm_up, dir_h)))

    q3_ratio = 0.55 if is_thumb else 0.58
    q3 = float(np.clip(q2 * q3_ratio, math.radians(6.0), math.radians(58.0)))
    a1 = q1
    a2 = q1 + q2
    a3 = q1 + q2 + q3
    r1, d1 = l1 * math.cos(a1), l1 * math.sin(a1)
    r2, d2 = r1 + l2 * math.cos(a2), d1 + l2 * math.sin(a2)
    r3, d3 = r2 + l3 * math.cos(a3), d2 + l3 * math.sin(a3)

    if is_thumb:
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

    pip = mcp + dir_h * r1 + down_n * d1
    dip = mcp + dir_h * r2 + down_n * d2
    tip = mcp + dir_h * r3 + down_n * d3
    return pip, dip, tip, (u1, u2, u3)


def _compute_track_smoothness(
    rot_tracks_q: dict[str, list[np.ndarray]],
    bones: tuple[str, ...],
    finger_press_masks: dict[str, np.ndarray] | None = None,
) -> dict[str, dict[str, float]]:
    """Compute mean/max frame-to-frame angular step (deg/f), reversal %, and hover reversal %."""
    stats: dict[str, dict[str, float]] = {}
    for bn in bones:
        seq = rot_tracks_q.get(bn)
        if not seq or len(seq) < 3:
            continue
        angles: list[float] = []
        rotvecs: list[np.ndarray] = []
        for t in range(len(seq) - 1):
            q_rel = _qnorm(_qmul(_qconj(seq[t]), seq[t + 1]))
            if q_rel[3] < 0.0:
                q_rel = -q_rel
            v = q_rel[:3]
            vn = float(np.linalg.norm(v))
            ang_deg = math.degrees(2.0 * math.atan2(vn, float(np.clip(q_rel[3], -1.0, 1.0))))
            angles.append(ang_deg)
            rv = (v / vn) * ang_deg if vn > 1e-12 else np.zeros(3, dtype=np.float64)
            rotvecs.append(rv)
        rev_flags = np.array(
            [float(np.dot(rotvecs[t], rotvecs[t + 1])) < -1e-4 for t in range(len(rotvecs) - 1)],
            dtype=bool,
        )
        rev_pct = float(np.mean(rev_flags) * 100.0) if len(rev_flags) else 0.0
        entry: dict[str, float] = {
            "meanDegPerFrame": round(float(np.mean(angles)), 3),
            "maxDegPerFrame": round(float(np.max(angles)), 3),
            "reversalPct": round(rev_pct, 1),
        }
        if finger_press_masks and bn in finger_press_masks:
            pm = finger_press_masks[bn]
            hov = (~pm[:-2]) & (~pm[1:-1]) & (~pm[2:])
            entry["hoverReversalPct"] = (
                round(float(np.mean(rev_flags[hov]) * 100.0), 1) if np.any(hov) else 0.0
            )
        stats[bn] = entry
    return stats


def _solve_leg_ik_and_quats(
    side: str,
    hip_w: np.ndarray,
    ankle_target_w: np.ndarray,
    pelvis_q_w: np.ndarray,
    mh_bones: dict[str, Any],
    mh_comp_p: dict[str, np.ndarray],
    mh_comp_q: dict[str, np.ndarray],
    mh_loc_q: dict[str, np.ndarray],
    foot_pitch_rad: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Solve seated 2-bone leg IK and return (q_thigh_loc, q_calf_loc, q_foot_loc, q_ball_loc, knee_flex_deg)."""
    s_sgn = 1.0 if side == "l" else -1.0
    th_b = f"thigh_{side}"
    ca_b = f"calf_{side}"
    ft_b = f"foot_{side}"
    ba_b = f"ball_{side}"

    l_thigh = float(np.linalg.norm(mh_comp_p[ca_b] - mh_comp_p[th_b]))
    l_calf = float(np.linalg.norm(mh_comp_p[ft_b] - mh_comp_p[ca_b]))
    # Knee pole sits forward (+Y) and slightly outward
    pole = np.array(
        [
            hip_w[0] + s_sgn * 6.5,
            hip_w[1] + 55.0,
            hip_w[2] + 6.0,
        ],
        dtype=np.float64,
    )
    knee_w, flex_deg = _solve_2bone_ik(
        hip_w,
        ankle_target_w,
        l_thigh,
        l_calf,
        pole,
        min_flex_deg=35.0,
        max_flex_deg=135.0,
    )

    fwd_hint = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    rest_thigh_dir = _norm(mh_comp_p[ca_b] - mh_comp_p[th_b])
    rest_calf_dir = _norm(mh_comp_p[ft_b] - mh_comp_p[ca_b])
    rest_foot_dir = _norm(mh_comp_p[ba_b] - mh_comp_p[ft_b])

    # Align thigh & calf preserving forward knee orientation
    q_th_d = _align_bone_q(rest_thigh_dir, fwd_hint, _norm(knee_w - hip_w), fwd_hint)
    q_th_w = _qnorm(_qmul(q_th_d, mh_comp_q[th_b]))
    q_th_loc = _qmul(_qconj(pelvis_q_w), q_th_w)

    q_ca_d = _align_bone_q(rest_calf_dir, fwd_hint, _norm(ankle_target_w - knee_w), fwd_hint)
    q_ca_w = _qnorm(_qmul(q_ca_d, mh_comp_q[ca_b]))
    q_ca_loc = _qmul(_qconj(q_th_w), q_ca_w)

    # Foot points forward (+Y) slightly turned out, pitching smoothly down when pressing pedal
    yaw_out = math.radians(6.0) * s_sgn
    q_ft_delta = _qmul(
        _qfrom_axis_angle(np.array([0.0, 0.0, 1.0]), yaw_out),
        _qfrom_axis_angle(np.array([1.0, 0.0, 0.0]), -foot_pitch_rad),
    )
    ft_targ_dir = _norm(_qrot(q_ft_delta, np.array([0.0, 1.0, -0.18])))
    ft_up = _norm(_qrot(q_ft_delta, np.array([0.0, 0.18, 1.0])))
    rest_ft_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    q_ft_d = _align_bone_q(rest_foot_dir, rest_ft_up, ft_targ_dir, ft_up)
    q_ft_w = _qnorm(_qmul(q_ft_d, mh_comp_q[ft_b]))
    q_ft_loc = _qmul(_qconj(q_ca_w), q_ft_w)

    # Counter-bend ball slightly so toes stay seated flat on rug/pedal
    q_ba_loc = _qmul(
        _qfrom_axis_angle(np.array([1.0, 0.0, 0.0]), foot_pitch_rad * 0.45), mh_loc_q[ba_b]
    )
    del mh_bones
    return q_th_loc, q_ca_loc, q_ft_loc, q_ba_loc, flex_deg


def solve_twin_all(clip_path: Path = CLIP_PATH, out_path: Path = OUT_PATH) -> dict[str, Any]:
    clip = json.loads(clip_path.read_text(encoding="utf-8"))
    mh_sk = json.loads(TWIN_SKEL_PATH.read_text(encoding="utf-8"))
    pn_sk = json.loads(PN_SKEL_PATH.read_text(encoding="utf-8"))
    pn_bones = pn_sk["bones"]
    pn_loc_q = {
        k: _qnorm(np.array(v["local_rotation_xyzw"], dtype=np.float64)) for k, v in pn_bones.items()
    }
    key_map = _build_key_surface_map()

    fps = int(clip["fps"])
    frames = clip["frames"]
    n_frames = len(frames)

    mh_bones = mh_sk["bones"]
    mh_comp_p = {k: np.array(v["comp_translation"], dtype=np.float64) for k, v in mh_bones.items()}
    mh_comp_q = {
        k: _qnorm(np.array(v["comp_rotation_xyzw"], dtype=np.float64)) for k, v in mh_bones.items()
    }
    mh_loc_q = {
        k: _qnorm(np.array(v["local_rotation_xyzw"], dtype=np.float64)) for k, v in mh_bones.items()
    }

    # Exact MetaHuman arm & finger lengths & rest directions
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
            mh_rest_dir[f"{pref}_03_{s}"] = _norm(p3 - p2)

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
        mh_mcp_in_hand[s] = {
            pref: mh_comp_p[f"{pref}_01_{s}"] - hp
            for pref in ("thumb", "index", "middle", "ring", "pinky")
        }

    # Exact seated pelvis placement on concert bench (bench top Z=-24.7 cm, floor Z=-71.675 cm)
    # Human adult seated hip sits ~9.7 cm above bench top -> Z=-15.0 cm, Y=-53.0 cm!
    base_pelvis_p = np.array([0.0, -53.0, -15.0], dtype=np.float64)
    sh_mid_from_pelvis = (
        0.5 * (mh_comp_p["upperarm_l"] + mh_comp_p["upperarm_r"]) - mh_comp_p["pelvis"]
    )
    sh_l_from_mid = mh_comp_p["upperarm_l"] - 0.5 * (
        mh_comp_p["upperarm_l"] + mh_comp_p["upperarm_r"]
    )
    sh_r_from_mid = mh_comp_p["upperarm_r"] - 0.5 * (
        mh_comp_p["upperarm_l"] + mh_comp_p["upperarm_r"]
    )
    hip_l_from_pelvis = mh_comp_p["thigh_l"] - mh_comp_p["pelvis"]
    hip_r_from_pelvis = mh_comp_p["thigh_r"] - mh_comp_p["pelvis"]

    track_bones = [
        "pelvis",
        "spine_01",
        "spine_02",
        "spine_03",
        "spine_04",
        "spine_05",
        "neck_01",
        "neck_02",
        "head",
        "thigh_l",
        "calf_l",
        "foot_l",
        "ball_l",
        "thigh_r",
        "calf_r",
        "foot_r",
        "ball_r",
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
    rot_tracks_q: dict[str, list[np.ndarray]] = {b: [] for b in track_bones}
    pelvis_loc: list[list[float]] = []

    pressing_errs_mm: list[float] = []
    back_bends = 0
    finger_crossings = 0
    nail_flips = 0
    max_phalanx_twist_deg = 0.0
    elbow_flex_samples: list[float] = []
    knee_flex_samples: list[float] = []

    # ------------------------------------------------------------------
    # Pass 1: Pre-filter global & per-hand kinematics across all frames
    # ------------------------------------------------------------------
    torso_x_s = _smooth_1d(np.array([fr["torsoX"] for fr in frames], dtype=np.float64), 3.5)
    torso_lean_s = _smooth_1d(np.array([fr["torsoLean"] for fr in frames], dtype=np.float64), 3.5)
    torso_yaw_s = _smooth_1d(np.array([fr["torsoYaw"] for fr in frames], dtype=np.float64), 3.5)
    torso_breath_s = _smooth_1d(
        np.array([fr["torsoBreathY"] for fr in frames], dtype=np.float64), 3.5
    )
    head_yaw_s = _smooth_1d(np.array([fr["headYaw"] for fr in frames], dtype=np.float64), 4.0)
    head_pitch_s = _smooth_1d(np.array([fr["headPitch"] for fr in frames], dtype=np.float64), 4.0)
    head_tilt_s = _smooth_1d(np.array([fr["headTilt"] for fr in frames], dtype=np.float64), 4.0)
    pedal_s = _smooth_1d(np.array([fr["sustainPedal"] for fr in frames], dtype=np.float64), 1.5)

    # Pass 1 & 2: C2 weighted smoothing spline for tips, wrist, and continuous finger angles
    d2td2 = _build_d2td2(n_frames)
    hand_prep: dict[str, dict[str, Any]] = {}
    finger_press_masks: dict[str, np.ndarray] = {}

    for side, s in (("LH", "l"), ("RH", "r")):
        fnames = FINGER_NAMES_BY_SIDE[side]
        side_sgn = 1.0 if s == "l" else -1.0

        palm_pitch_s = _smooth_1d(
            np.array([fr["hands"][side]["palmPitch"] for fr in frames], dtype=np.float64), 3.5
        )
        palm_yaw_s = _smooth_1d(
            np.array([fr["hands"][side]["palmYaw"] for fr in frames], dtype=np.float64), 3.5
        )
        palm_roll_s = _smooth_1d(
            np.array([fr["hands"][side]["palmRoll"] for fr in frames], dtype=np.float64), 3.5
        )
        fore_roll_s = _smooth_1d(
            np.array([fr["hands"][side]["forearmRoll"] for fr in frames], dtype=np.float64), 3.5
        )
        elbow_flare_s = _smooth_1d(
            np.array(
                [fr["hands"][side].get("elbowFlare", 0.25) for fr in frames], dtype=np.float64
            ),
            3.5,
        )
        palm_pos_raw = np.array(
            [_three_to_ue(fr["hands"][side]["palmPos"]) for fr in frames], dtype=np.float64
        )

        pressing_flags_arr = np.zeros((n_frames, 5), dtype=bool)
        raw_press = np.zeros((n_frames, 5), dtype=np.float64)
        raw_tips = np.zeros((n_frames, 5, 3), dtype=np.float64)
        key_y_bounds: list[list[tuple[float, float] | None]] = [[None] * 5 for _ in range(n_frames)]

        for t, fr in enumerate(frames):
            hdata = fr["hands"][side]
            for fi in range(5):
                fg = hdata["fingers"][fi]
                pref = fnames[fi]
                p_ue = _three_to_ue(fg["tip"])
                if fg["pressing"] and fg["pitch"] is not None:
                    pressing_flags_arr[t, fi] = True
                    pd = float(np.clip(fg["pressDepth"], 0.0, 1.0))
                    raw_press[t, fi] = pd
                    kx, ky, kz, is_blk = key_map[int(fg["pitch"])]
                    dip_rad = (0.088 if is_blk else 0.095) * pd
                    lever = max(0.0, 3.1 * WK_CM - p_ue[1])
                    dep_z = kz - lever * math.sin(dip_rad)
                    pad_r = PAD_RADIUS_CM[pref] * (1.0 - 0.18 * float(fg.get("padSquash", 0.0)))
                    raw_tips[t, fi] = np.array(
                        [kx, float(np.clip(p_ue[1], ky - 5.5, ky + 4.5)), dep_z + pad_r],
                        dtype=np.float64,
                    )
                    key_y_bounds[t][fi] = (ky - 5.5, ky + 4.5)
                else:
                    raw_tips[t, fi] = p_ue + np.array(
                        [0.0, 0.0, PAD_RADIUS_CM[pref] * 0.6], dtype=np.float64
                    )

        for fi in range(5):
            pref = fnames[fi]
            for seg in ("01", "02", "03"):
                finger_press_masks[f"{pref}_{seg}_{s}"] = pressing_flags_arr[:, fi]

        env = np.clip(_smooth_1d(raw_press, sigma=1.2), 0.0, 1.0)
        w_press = np.maximum(env, raw_press)

        target_tips_arr = np.zeros_like(raw_tips)
        for fi in range(5):
            wt = np.where(pressing_flags_arr[:, fi], 40.0, 0.05)
            target_tips_arr[:, fi, :] = _spline_smooth(raw_tips[:, fi, :], wt, lam=2.0, d2td2=d2td2)
            p_mask = pressing_flags_arr[:, fi]
            target_tips_arr[p_mask, fi, 0] = raw_tips[p_mask, fi, 0]
            target_tips_arr[p_mask, fi, 2] = raw_tips[p_mask, fi, 2]
            for t in range(n_frames):
                if p_mask[t]:
                    y_lo, y_hi = key_y_bounds[t][fi] or (-1e9, 1e9)
                    target_tips_arr[t, fi, 1] = float(
                        np.clip(target_tips_arr[t, fi, 1], y_lo, y_hi)
                    )

        # Enforce monotonic non-crossing spacing along X (+X=bass -> -X=treble)
        # without ever pulling a pressing finger off its key center.
        for t in range(n_frames):
            for k in range(4):
                min_x_next = target_tips_arr[t, k, 0] - 1.6
                if target_tips_arr[t, k + 1, 0] > min_x_next:
                    if not pressing_flags_arr[t, k + 1]:
                        target_tips_arr[t, k + 1, 0] = min_x_next
                    elif not pressing_flags_arr[t, k]:
                        target_tips_arr[t, k, 0] = target_tips_arr[t, k + 1, 0] + 1.6
            for k in range(3, -1, -1):
                min_x_next = target_tips_arr[t, k, 0] - 1.6
                if target_tips_arr[t, k + 1, 0] > min_x_next:
                    if not pressing_flags_arr[t, k]:
                        target_tips_arr[t, k, 0] = target_tips_arr[t, k + 1, 0] + 1.6
                    elif not pressing_flags_arr[t, k + 1]:
                        target_tips_arr[t, k + 1, 0] = min_x_next

        r_b, f_b, u_b = mh_hand_rest_basis[s]
        hand_basis_rest_T = np.column_stack([r_b, f_b, u_b]).T

        palm_fwd_list: list[np.ndarray] = []
        palm_right_list: list[np.ndarray] = []
        palm_up_list: list[np.ndarray] = []
        q_hand_w_list: list[np.ndarray] = []
        mcp_offsets_list: list[list[np.ndarray]] = []
        w_pos_raw = np.zeros((n_frames, 3), dtype=np.float64)

        for t in range(n_frames):
            palm_pitch = float(np.clip(palm_pitch_s[t], -0.25, 0.25))
            palm_yaw = float(np.clip(-palm_yaw_s[t], -0.28, 0.28))
            palm_roll = float(np.clip(-palm_roll_s[t], -0.28, 0.28))
            fore_roll = float(np.clip(fore_roll_s[t], -0.45, 0.45))

            q_hand_delta = _qmul(
                _qfrom_axis_angle(np.array([0.0, 0.0, 1.0]), palm_yaw),
                _qmul(
                    _qfrom_axis_angle(np.array([1.0, 0.0, 0.0]), palm_pitch),
                    _qfrom_axis_angle(np.array([0.0, 1.0, 0.0]), palm_roll + fore_roll * 0.25),
                ),
            )
            palm_fwd_w = _norm(_qrot(q_hand_delta, np.array([0.0, 1.0, -0.06])))
            palm_up_w = _norm(_qrot(q_hand_delta, np.array([0.0, 0.06, 1.0])))
            palm_right_w = _norm(np.cross(palm_fwd_w, palm_up_w))
            if palm_right_w[0] < 0.0:
                palm_right_w = -palm_right_w
            palm_up_w = _norm(np.cross(palm_right_w, palm_fwd_w))

            q_hand_rest_align = _qfrom_mat(
                np.column_stack([palm_right_w, palm_fwd_w, palm_up_w]) @ hand_basis_rest_T
            )
            q_hand_w = _qnorm(_qmul(q_hand_rest_align, mh_comp_q[f"hand_{s}"]))
            mcp_offsets_w = [
                _qrot(q_hand_rest_align, mh_mcp_in_hand[s][fnames[fi]]) for fi in range(5)
            ]

            w_pos = palm_pos_raw[t] + np.array([0.0, -7.8, 1.2], dtype=np.float64)
            active_idxs = [fi for fi in range(5) if pressing_flags_arr[t, fi]] or [0, 1, 2, 3, 4]
            for _it in range(4):
                err_sum = np.zeros(3, dtype=np.float64)
                for fi in active_idxs:
                    pref = fnames[fi]
                    mcp_w = w_pos + mcp_offsets_w[fi]
                    _pip, _dip, tip_w, _su, _e, _bb = _solve_3seg_finger(
                        mcp_w,
                        target_tips_arr[t, fi],
                        palm_fwd_w,
                        palm_right_w,
                        palm_up_w,
                        mh_len[f"{pref}_01_{s}"],
                        mh_len[f"{pref}_02_{s}"],
                        mh_len[f"{pref}_03_{s}"],
                        is_thumb=(pref == "thumb"),
                        side_sign=side_sgn,
                        pressing=bool(pressing_flags_arr[t, fi]),
                    )
                    err_sum += target_tips_arr[t, fi] - tip_w
                w_pos += (err_sum / len(active_idxs)) * 0.85
                w_pos[2] = float(np.clip(w_pos[2], 2.2, 11.5))

            palm_fwd_list.append(palm_fwd_w)
            palm_right_list.append(palm_right_w)
            palm_up_list.append(palm_up_w)
            q_hand_w_list.append(q_hand_w)
            mcp_offsets_list.append(mcp_offsets_w)
            w_pos_raw[t] = w_pos

        ww = np.where(np.any(pressing_flags_arr, axis=1), 60.0, 0.06)
        w_pos_smooth = _spline_smooth(w_pos_raw, ww, lam=4.5, d2td2=d2td2)
        w_pos_smooth[:, 2] = np.clip(w_pos_smooth[:, 2], 2.2, 11.5)

        ang_smooth_all = np.zeros((n_frames, 5, 3), dtype=np.float64)
        for fi in range(5):
            pref = fnames[fi]
            is_th = pref == "thumb"
            l1 = mh_len[f"{pref}_01_{s}"]
            l2 = mh_len[f"{pref}_02_{s}"]
            l3 = mh_len[f"{pref}_03_{s}"]
            ang_raw = np.zeros((n_frames, 3), dtype=np.float64)
            prev_q: tuple[float, float] | None = None
            for t in range(n_frames):
                abd, q1, q2 = _solve_finger_angles_continuous(
                    w_pos_smooth[t] + mcp_offsets_list[t][fi],
                    target_tips_arr[t, fi],
                    palm_fwd_list[t],
                    palm_right_list[t],
                    palm_up_list[t],
                    l1,
                    l2,
                    l3,
                    is_th,
                    float(w_press[t, fi]),
                    prev_q,
                )
                ang_raw[t] = [abd, q1, q2]
                prev_q = (q1, q2)

            wf = np.where(pressing_flags_arr[:, fi], 60.0, 0.08)
            ang_s = _spline_smooth(ang_raw, wf, lam=1.6, d2td2=d2td2)
            max_abd = math.radians(48.0 if is_th else 14.0)
            q1_lo = math.radians(4.0 if is_th else 6.0)
            q1_hi = math.radians(52.0 if is_th else 78.0)
            q2_lo = math.radians(8.0 if is_th else 14.0)
            q2_hi = math.radians(52.0 if is_th else 92.0)
            ang_s[:, 0] = np.clip(ang_s[:, 0], -max_abd, max_abd)
            ang_s[:, 1] = np.clip(ang_s[:, 1], q1_lo, q1_hi)
            ang_s[:, 2] = np.clip(ang_s[:, 2], q2_lo, q2_hi)
            ang_smooth_all[:, fi, :] = ang_s

        # Post-spline crossing guard: nudge ONLY non-pressing finger abduction outward if needed
        # (+X=bass -> -X=treble, so tip_x[k+1] must remain < tip_x[k] - 0.15)
        for t in range(n_frames):
            for _pass in range(15):
                tx: list[float] = []
                for fi in range(5):
                    pref = fnames[fi]
                    is_th = pref == "thumb"
                    _pip, _dip, tip_t, _su = _fk_3seg_finger(
                        w_pos_smooth[t] + mcp_offsets_list[t][fi],
                        palm_fwd_list[t],
                        palm_right_list[t],
                        palm_up_list[t],
                        mh_len[f"{pref}_01_{s}"],
                        mh_len[f"{pref}_02_{s}"],
                        mh_len[f"{pref}_03_{s}"],
                        is_th,
                        side_sgn,
                        float(ang_smooth_all[t, fi, 0]),
                        float(ang_smooth_all[t, fi, 1]),
                        float(ang_smooth_all[t, fi, 2]),
                    )
                    tx.append(float(tip_t[0]))
                changed = False
                for k in range(4):
                    if tx[k + 1] >= tx[k] - 0.15:
                        p_k = bool(pressing_flags_arr[t, k])
                        p_n = bool(pressing_flags_arr[t, k + 1])
                        max_k = math.radians(48.0 if fnames[k] == "thumb" else 14.0)
                        max_n = math.radians(48.0 if fnames[k + 1] == "thumb" else 14.0)
                        # palm_right points toward +X (bass): increasing abd moves +X, decreasing moves -X
                        if not p_k and not p_n:
                            nk = min(max_k, float(ang_smooth_all[t, k, 0]) + 0.02)
                            nn = max(-max_n, float(ang_smooth_all[t, k + 1, 0]) - 0.02)
                            if nk != ang_smooth_all[t, k, 0] or nn != ang_smooth_all[t, k + 1, 0]:
                                ang_smooth_all[t, k, 0] = nk
                                ang_smooth_all[t, k + 1, 0] = nn
                                changed = True
                        elif not p_n:
                            nn = max(-max_n, float(ang_smooth_all[t, k + 1, 0]) - 0.02)
                            if nn != ang_smooth_all[t, k + 1, 0]:
                                ang_smooth_all[t, k + 1, 0] = nn
                                changed = True
                        elif not p_k:
                            nk = min(max_k, float(ang_smooth_all[t, k, 0]) + 0.02)
                            if nk != ang_smooth_all[t, k, 0]:
                                ang_smooth_all[t, k, 0] = nk
                                changed = True
                if not changed:
                    break

        hand_prep[side] = {
            "palm_fwd_w": palm_fwd_list,
            "palm_right_w": palm_right_list,
            "palm_up_w": palm_up_list,
            "q_hand_w": q_hand_w_list,
            "mcp_offsets_w": mcp_offsets_list,
            "raw_tips": raw_tips,
            "target_tips": target_tips_arr,
            "pressing_flags": pressing_flags_arr,
            "elbow_flare": elbow_flare_s,
            "w_pos": w_pos_smooth,
            "ang_smooth": ang_smooth_all,
        }

    # ------------------------------------------------------------------
    # Pass 3: Solve full-body, arm IK & finger IK from smooth wrist path
    # ------------------------------------------------------------------
    for f_idx in range(n_frames):
        sway_x = float(np.clip(-torso_x_s[f_idx] * WK_CM * 0.55, -9.5, 9.5))
        lean_rad = float(np.clip(torso_lean_s[f_idx] + 0.06, -0.10, 0.28))
        yaw_rad = float(np.clip(-torso_yaw_s[f_idx], -0.18, 0.18))
        breath_z = float(torso_breath_s[f_idx] * WK_CM)

        q_pelvis_delta = _qfrom_axis_angle(np.array([0.0, 0.0, 1.0]), yaw_rad * 0.22)
        q_lean_delta = _qfrom_axis_angle(np.array([1.0, 0.0, 0.0]), -lean_rad * 0.30)
        q_spine_step = _qmul(q_pelvis_delta, q_lean_delta)

        pelvis_p = base_pelvis_p + np.array([sway_x * 0.72, 0.0, breath_z * 0.20], dtype=np.float64)
        pelvis_loc.append(_v_round(pelvis_p))

        mh_w_q: dict[str, np.ndarray] = {}
        q_pel_w = _qmul(q_pelvis_delta, mh_comp_q["pelvis"])
        mh_w_q["pelvis"] = q_pel_w
        rot_tracks_q["pelvis"].append(_qnorm(_qmul(q_pelvis_delta, mh_loc_q["pelvis"])))

        # Spine 01..05 gentle musical lean & sway
        for sp_b in ("spine_01", "spine_02", "spine_03", "spine_04", "spine_05"):
            par = mh_bones[sp_b]["parent"]
            q_d = (
                q_spine_step
                if sp_b in ("spine_02", "spine_03", "spine_04")
                else np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
            )
            q_w = _qmul(q_d, mh_comp_q[sp_b])
            mh_w_q[sp_b] = q_w
            rot_tracks_q[sp_b].append(_qnorm(_qmul(_qconj(mh_w_q[par]), q_w)))

        # Natural human neck & head gaze looking down between sheet music and keys (-24..-29 deg)
        # clip headPitch is positive when looking down; UE -X rotates +Y downward.
        h_yaw = float(np.clip(-head_yaw_s[f_idx], -0.38, 0.38))
        h_pitch = float(np.clip(-head_pitch_s[f_idx] - 0.24, -0.58, -0.26))
        h_tilt = float(np.clip(-head_tilt_s[f_idx], -0.18, 0.18))
        for bn, fy, fp, ft in (
            ("neck_01", 0.28, 0.28, 0.25),
            ("neck_02", 0.58, 0.58, 0.55),
            ("head", 1.00, 1.00, 1.00),
        ):
            par = mh_bones[bn]["parent"]
            qd = _qmul(
                _qfrom_axis_angle(np.array([0.0, 0.0, 1.0]), h_yaw * fy),
                _qmul(
                    _qfrom_axis_angle(np.array([1.0, 0.0, 0.0]), h_pitch * fp),
                    _qfrom_axis_angle(np.array([0.0, 1.0, 0.0]), h_tilt * ft),
                ),
            )
            qw = _qmul(qd, mh_comp_q[bn])
            mh_w_q[bn] = qw
            rot_tracks_q[bn].append(_qnorm(_qmul(_qconj(mh_w_q[par]), qw)))

        # Seated legs & sustain pedal foot
        ped = float(np.clip(pedal_s[f_idx], 0.0, 1.0))
        for side, hip_off, ankle_t, pitch_r in (
            (
                "l",
                hip_l_from_pelvis,
                np.array([15.0, -22.0, -63.0], dtype=np.float64),
                0.0,
            ),
            (
                "r",
                hip_r_from_pelvis,
                np.array([-5.2, -18.0, -58.0 - ped * 1.6], dtype=np.float64),
                ped * 0.18,
            ),
        ):
            hip_w = pelvis_p + _qrot(q_pelvis_delta, hip_off)
            q_th, q_ca, q_ft, q_ba, k_deg = _solve_leg_ik_and_quats(
                side,
                hip_w,
                ankle_t,
                q_pel_w,
                mh_bones,
                mh_comp_p,
                mh_comp_q,
                mh_loc_q,
                pitch_r,
            )
            rot_tracks_q[f"thigh_{side}"].append(_qnorm(q_th))
            rot_tracks_q[f"calf_{side}"].append(_qnorm(q_ca))
            rot_tracks_q[f"foot_{side}"].append(_qnorm(q_ft))
            rot_tracks_q[f"ball_{side}"].append(_qnorm(q_ba))
            knee_flex_samples.append(k_deg)

        # Solve both hands, clavicles, arms, pronation twists, and all 30 fingers
        sh_mid_w = (
            pelvis_p
            + _qrot(q_spine_step, sh_mid_from_pelvis)
            + np.array([sway_x * 0.18, lean_rad * 6.0, breath_z * 0.55], dtype=np.float64)
        )
        for side, s in (("LH", "l"), ("RH", "r")):
            hp = hand_prep[side]
            fnames = FINGER_NAMES_BY_SIDE[side]
            palm_fwd_w = hp["palm_fwd_w"][f_idx]
            palm_right_w = hp["palm_right_w"][f_idx]
            palm_up_w = hp["palm_up_w"][f_idx]
            q_hand_w = hp["q_hand_w"][f_idx]
            mcp_offsets_w = hp["mcp_offsets_w"][f_idx]
            pressing_flags = hp["pressing_flags"][f_idx]
            w_pos = hp["w_pos"][f_idx]
            side_sgn = 1.0 if s == "l" else -1.0

            sh_base_sway = sh_mid_w + (sh_l_from_mid if s == "l" else sh_r_from_mid)
            reach_delta = w_pos - sh_base_sway
            clav_offset = np.array(
                [
                    np.clip(reach_delta[0] * 0.14, -2.5, 2.5),
                    np.clip((reach_delta[1] - 34.0) * 0.18, -2.2, 3.2),
                    np.clip((reach_delta[2] + 24.0) * 0.14, -1.8, 2.6),
                ],
                dtype=np.float64,
            )
            sh_pos = sh_base_sway + clav_offset
            clav_head = sh_base_sway - np.array([side_sgn * 17.5, 0.0, 0.0], dtype=np.float64)

            flare = float(hp["elbow_flare"][f_idx])
            pole = np.array(
                [
                    sh_pos[0] + side_sgn * (10.5 + flare * 8.0),
                    (sh_pos[1] + w_pos[1]) * 0.45 - 5.0,
                    min(sh_pos[2], w_pos[2]) - 22.0,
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

            up_hint_arm = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            q_clav_d = _align_bone_q(
                _norm(mh_comp_p[f"upperarm_{s}"] - mh_comp_p[f"clavicle_{s}"]),
                up_hint_arm,
                _norm(sh_pos - clav_head),
                up_hint_arm,
            )
            q_clav_w = _qmul(q_clav_d, mh_comp_q[f"clavicle_{s}"])
            mh_w_q[f"clavicle_{s}"] = q_clav_w
            rot_tracks_q[f"clavicle_{s}"].append(
                _qnorm(_qmul(_qconj(mh_w_q["spine_05"]), q_clav_w))
            )

            q_ua_d = _align_bone_q(
                mh_rest_dir[f"upperarm_{s}"],
                np.array([0.0, 1.0, 0.0]),
                _norm(elbow_mh - sh_pos),
                np.array([0.0, 1.0, 0.0]),
            )
            q_ua_w = _qmul(q_ua_d, mh_comp_q[f"upperarm_{s}"])
            mh_w_q[f"upperarm_{s}"] = q_ua_w
            rot_tracks_q[f"upperarm_{s}"].append(_qnorm(_qmul(_qconj(q_clav_w), q_ua_w)))

            s_mult = 1.0 if s == "l" else -1.0
            la_rest_up = _qrot(
                mh_comp_q[f"lowerarm_{s}"], np.array([0.0, 0.0, s_mult], dtype=np.float64)
            )
            q_la_d = _align_bone_q(
                mh_rest_dir[f"lowerarm_{s}"], la_rest_up, _norm(w_pos - elbow_mh), palm_up_w
            )
            q_la_w = _qmul(q_la_d, mh_comp_q[f"lowerarm_{s}"])
            mh_w_q[f"lowerarm_{s}"] = q_la_w
            rot_tracks_q[f"lowerarm_{s}"].append(_qnorm(_qmul(_qconj(q_ua_w), q_la_w)))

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
                rot_tracks_q[tb_name].append(_qnorm(q_tw_loc))
                mh_w_q[tb_name] = _qnorm(_qmul(q_la_w, q_tw_loc))

            mh_w_q[f"hand_{s}"] = q_hand_w
            rot_tracks_q[f"hand_{s}"].append(_qnorm(_qmul(_qconj(q_la_w), q_hand_w)))

            for mp in ("index", "middle", "ring", "pinky"):
                mb = f"{mp}_metacarpal_{s}"
                if mb in mh_bones:
                    mh_w_q[mb] = _qnorm(_qmul(q_hand_w, mh_loc_q[mb]))

            solved_tips_x: list[float] = []
            ang_f = hp["ang_smooth"][f_idx]
            raw_tips_f = hp["raw_tips"][f_idx]
            for fi in range(5):
                pref = fnames[fi]
                mcp_w = w_pos + mcp_offsets_w[fi]
                pip_w, dip_w, tip_w, seg_ups = _fk_3seg_finger(
                    mcp_w,
                    palm_fwd_w,
                    palm_right_w,
                    palm_up_w,
                    mh_len[f"{pref}_01_{s}"],
                    mh_len[f"{pref}_02_{s}"],
                    mh_len[f"{pref}_03_{s}"],
                    is_thumb=(pref == "thumb"),
                    side_sign=side_sgn,
                    abd=float(ang_f[fi, 0]),
                    q1=float(ang_f[fi, 1]),
                    q2=float(ang_f[fi, 2]),
                )
                solved_tips_x.append(float(tip_w[0]))
                if float(ang_f[fi, 1]) < -1e-4 or float(ang_f[fi, 2]) < -1e-4:
                    back_bends += 1
                if pressing_flags[fi]:
                    err_cm = float(np.linalg.norm(tip_w - raw_tips_f[fi]))
                    pressing_errs_mm.append(err_cm * 10.0)

                par_name = mh_bones[f"{pref}_01_{s}"]["parent"]
                q_par_w = mh_w_q.get(par_name, q_hand_w)
                seg_specs = [
                    (f"{pref}_01_{s}", _norm(pip_w - mcp_w), seg_ups[0]),
                    (f"{pref}_02_{s}", _norm(dip_w - pip_w), seg_ups[1]),
                    (f"{pref}_03_{s}", _norm(tip_w - dip_w), seg_ups[2]),
                ]
                prev_q = q_par_w
                prev_t_dir: np.ndarray | None = None
                prev_actual_up: np.ndarray | None = None
                for bn, t_dir, seg_up in seg_specs:
                    rest_dir = _qrot(mh_comp_q[bn], np.array([s_mult, 0.0, 0.0], dtype=np.float64))
                    rest_up = _qrot(mh_comp_q[bn], np.array([0.0, s_mult, 0.0], dtype=np.float64))
                    d_q = _align_bone_q(rest_dir, rest_up, t_dir, seg_up)
                    q_w = _qnorm(_qmul(d_q, mh_comp_q[bn]))
                    mh_w_q[bn] = q_w
                    rot_tracks_q[bn].append(_qnorm(_qmul(_qconj(prev_q), q_w)))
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

            for k in range(4):
                if solved_tips_x[k + 1] >= solved_tips_x[k]:
                    finger_crossings += 1

    # Hemisphere continuity on every track; gentle post-smoothing ONLY on non-arm/finger bones
    rot_tracks: dict[str, list[list[float]]] = {}
    for bn in track_bones:
        q_seq = (
            _smooth_quat_track(rot_tracks_q[bn], sigma=1.4)
            if bn in POST_SMOOTH_BONES
            else _enforce_quat_continuity(rot_tracks_q[bn])
        )
        rot_tracks_q[bn] = q_seq
        rot_tracks[bn] = [_q_round(q) for q in q_seq]

    smoothness_stats = _compute_track_smoothness(
        rot_tracks_q, SMOOTH_METRIC_BONES, finger_press_masks=finger_press_masks
    )

    # Verify actual FK world head pitch relative to rest (negative = looking down)
    head_pitch_degs: list[float] = []
    head_chain = (
        "pelvis",
        "spine_01",
        "spine_02",
        "spine_03",
        "spine_04",
        "spine_05",
        "neck_01",
        "neck_02",
        "head",
    )
    q_head_rest_inv = _qconj(mh_comp_q["head"])
    fwd_y = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    for t in range(n_frames):
        qw_cur = rot_tracks_q["pelvis"][t]
        for bn in head_chain[1:]:
            qw_cur = _qnorm(_qmul(qw_cur, rot_tracks_q[bn][t]))
        q_delta = _qnorm(_qmul(qw_cur, q_head_rest_inv))
        fwd_w = _qrot(q_delta, fwd_y)
        head_pitch_degs.append(math.degrees(math.asin(float(np.clip(fwd_w[2], -1.0, 1.0)))))
    head_pitch_mean_deg = float(np.mean(head_pitch_degs))

    # Solve 88 piano keys + sustain pedal tracks matching `solve_metahuman_biomech.py`
    pn_rot_tracks_q: dict[str, list[np.ndarray]] = {f"key_{m:03d}": [] for m in range(21, 109)}
    pn_rot_tracks_q["pedal_sustain"] = []
    x_axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    for t in range(n_frames):
        deps = frames[t]["keyDepressions"]
        for midi in range(21, 109):
            bn = f"key_{midi:03d}"
            is_blk = (midi % 12) in BLACK_CLASSES
            d_val = float(np.clip(deps[midi - 21], 0.0, 1.0)) if (midi - 21) < len(deps) else 0.0
            dip_ang = d_val * (0.088 if is_blk else 0.095)
            q_dip = _qfrom_axis_angle(x_axis, dip_ang)
            pn_rot_tracks_q[bn].append(_qnorm(_qmul(pn_loc_q[bn], q_dip)))
        ped_t = float(np.clip(pedal_s[t], 0.0, 1.0))
        q_ped = _qfrom_axis_angle(x_axis, ped_t * 0.11)
        pn_rot_tracks_q["pedal_sustain"].append(_qnorm(_qmul(pn_loc_q["pedal_sustain"], q_ped)))
    pn_rot_tracks: dict[str, list[list[float]]] = {
        bn: [_q_round(q) for q in _enforce_quat_continuity(q_list)]
        for bn, q_list in pn_rot_tracks_q.items()
    }

    mean_tip_mm = float(np.mean(pressing_errs_mm)) if pressing_errs_mm else 0.0
    max_tip_mm = float(np.max(pressing_errs_mm)) if pressing_errs_mm else 0.0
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
        "headPitchMeanDeg": round(head_pitch_mean_deg, 2),
        "elbowFlexMinDeg": round(float(np.min(elbow_flex_samples)), 2),
        "elbowFlexMaxDeg": round(float(np.max(elbow_flex_samples)), 2),
        "kneeFlexMinDeg": round(float(np.min(knee_flex_samples)), 2),
        "kneeFlexMaxDeg": round(float(np.max(knee_flex_samples)), 2),
        "smoothness": smoothness_stats,
    }
    print(f"[SolveTwin] {json.dumps(summary)}")

    out_data = {
        "schemaVersion": "piano-cover.ue5-twin-motion.v1",
        "fps": fps,
        "durationSec": clip["durationSec"],
        "frameCount": n_frames,
        "metrics": summary,
        "body": {"pelvis_loc": pelvis_loc, "rot_tracks": rot_tracks},
        "piano": {"rot_tracks": pn_rot_tracks},
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_data), encoding="utf-8")
    print(f"[SolveTwin] Wrote {out_path} ({out_path.stat().st_size} bytes)")
    if back_bends > 0 or finger_crossings > 0 or nail_flips > 0:
        raise RuntimeError(f"Hard anatomical invariant violated: {summary}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Solve Studio Twin UE5 pianist biomechanics.")
    parser.add_argument("--clip", type=Path, default=CLIP_PATH, help="Input *.biomech.json path")
    parser.add_argument("--out", type=Path, default=OUT_PATH, help="Output solved motion JSON")
    args = parser.parse_args()
    solve_twin_all(clip_path=args.clip, out_path=args.out)
