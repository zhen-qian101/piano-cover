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


def solve_twin_all() -> dict[str, Any]:
    clip = json.loads(CLIP_PATH.read_text(encoding="utf-8"))
    mh_sk = json.loads(TWIN_SKEL_PATH.read_text(encoding="utf-8"))
    _pn_sk = json.loads(PN_SKEL_PATH.read_text(encoding="utf-8"))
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
    rot_tracks: dict[str, list[list[float]]] = {b: [] for b in track_bones}
    pelvis_loc: list[list[float]] = []

    pressing_errs_mm: list[float] = []
    back_bends = 0
    finger_crossings = 0
    nail_flips = 0
    max_phalanx_twist_deg = 0.0
    elbow_flex_samples: list[float] = []
    knee_flex_samples: list[float] = []

    for f_idx, fr in enumerate(frames):
        sway_x = float(np.clip(-fr["torsoX"] * WK_CM * 0.55, -9.5, 9.5))
        lean_rad = float(np.clip(fr["torsoLean"] + 0.06, -0.10, 0.28))
        yaw_rad = float(np.clip(-fr["torsoYaw"], -0.18, 0.18))
        breath_z = float(fr["torsoBreathY"] * WK_CM)

        q_pelvis_delta = _qfrom_axis_angle(np.array([0.0, 0.0, 1.0]), yaw_rad * 0.22)
        q_lean_delta = _qfrom_axis_angle(np.array([1.0, 0.0, 0.0]), -lean_rad * 0.30)
        q_spine_step = _qmul(q_pelvis_delta, q_lean_delta)

        pelvis_p = base_pelvis_p + np.array([sway_x * 0.72, 0.0, breath_z * 0.20], dtype=np.float64)
        pelvis_loc.append(_v_round(pelvis_p))

        mh_w_q: dict[str, np.ndarray] = {}
        q_pel_w = _qmul(q_pelvis_delta, mh_comp_q["pelvis"])
        mh_w_q["pelvis"] = q_pel_w
        rot_tracks["pelvis"].append(_q_round(_qmul(q_pelvis_delta, mh_loc_q["pelvis"])))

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
            rot_tracks[sp_b].append(_q_round(_qmul(_qconj(mh_w_q[par]), q_w)))

        # Natural human neck & head gaze (40% distributed across neck_01/02, 60% on head)
        h_yaw = float(np.clip(-fr["headYaw"], -0.38, 0.38))
        h_pitch = float(np.clip(fr["headPitch"] - 0.36, -0.52, 0.12))  # ~20-26 deg toward keys!
        h_tilt = float(np.clip(-fr["headTilt"], -0.18, 0.18))
        for bn, fy, fp, ft in (
            ("neck_01", 0.18, 0.20, 0.15),
            ("neck_02", 0.22, 0.20, 0.20),
            ("head", 0.60, 0.60, 0.65),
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
            rot_tracks[bn].append(_q_round(_qmul(_qconj(mh_w_q[par]), qw)))

        # Seated legs & sustain pedal foot
        ped = float(np.clip(fr["sustainPedal"], 0.0, 1.0))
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
            rot_tracks[f"thigh_{side}"].append(_q_round(q_th))
            rot_tracks[f"calf_{side}"].append(_q_round(q_ca))
            rot_tracks[f"foot_{side}"].append(_q_round(q_ft))
            rot_tracks[f"ball_{side}"].append(_q_round(q_ba))
            knee_flex_samples.append(k_deg)

        # Solve both hands, clavicles, arms, pronation twists, and all 30 fingers
        sh_mid_w = (
            pelvis_p
            + _qrot(q_spine_step, sh_mid_from_pelvis)
            + np.array([sway_x * 0.18, lean_rad * 6.0, breath_z * 0.55], dtype=np.float64)
        )
        for side, s in (("LH", "l"), ("RH", "r")):
            hdata = fr["hands"][side]
            fnames = FINGER_NAMES_BY_SIDE[side]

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
            palm_right_w = _norm(np.cross(palm_fwd_w, palm_up_w))
            if palm_right_w[0] < 0.0:
                palm_right_w = -palm_right_w
            palm_up_w = _norm(np.cross(palm_right_w, palm_fwd_w))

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
                    lever = max(0.0, 3.1 * WK_CM - p_ue[1])
                    dep_z = kz - lever * math.sin(dip_rad)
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

            r_b, f_b, u_b = mh_hand_rest_basis[s]
            q_hand_rest_align = _qfrom_mat(
                np.column_stack([palm_right_w, palm_fwd_w, palm_up_w])
                @ np.column_stack([r_b, f_b, u_b]).T
            )
            q_hand_w = _qnorm(_qmul(q_hand_rest_align, mh_comp_q[f"hand_{s}"]))

            w_init = _three_to_ue(hdata["palmPos"]) + np.array([0.0, -7.8, 1.2], dtype=np.float64)
            active_idxs = [i for i in range(5) if pressing_flags[i]] or [0, 1, 2, 3, 4]
            w_pos = w_init.copy()
            mcp_offsets_w = [
                _qrot(q_hand_rest_align, mh_mcp_in_hand[s][fnames[fi]]) for fi in range(5)
            ]

            side_sgn = 1.0 if s == "l" else -1.0
            for _it in range(4):
                err_sum = np.zeros(3, dtype=np.float64)
                for fi in active_idxs:
                    pref = fnames[fi]
                    mcp_w = w_pos + mcp_offsets_w[fi]
                    _pip, _dip, tip_w, _su, _e, _bb = _solve_3seg_finger(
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
                w_pos[2] = float(np.clip(w_pos[2], 2.2, 11.5))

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

            flare = float(hdata.get("elbowFlare", 0.25))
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
            rot_tracks[f"clavicle_{s}"].append(
                _q_round(_qmul(_qconj(mh_w_q["spine_05"]), q_clav_w))
            )

            q_ua_d = _align_bone_q(
                mh_rest_dir[f"upperarm_{s}"],
                np.array([0.0, 1.0, 0.0]),
                _norm(elbow_mh - sh_pos),
                np.array([0.0, 1.0, 0.0]),
            )
            q_ua_w = _qmul(q_ua_d, mh_comp_q[f"upperarm_{s}"])
            mh_w_q[f"upperarm_{s}"] = q_ua_w
            rot_tracks[f"upperarm_{s}"].append(_q_round(_qmul(_qconj(q_clav_w), q_ua_w)))

            s_mult = 1.0 if s == "l" else -1.0
            la_rest_up = _qrot(
                mh_comp_q[f"lowerarm_{s}"], np.array([0.0, 0.0, s_mult], dtype=np.float64)
            )
            q_la_d = _align_bone_q(
                mh_rest_dir[f"lowerarm_{s}"], la_rest_up, _norm(w_pos - elbow_mh), palm_up_w
            )
            q_la_w = _qmul(q_la_d, mh_comp_q[f"lowerarm_{s}"])
            mh_w_q[f"lowerarm_{s}"] = q_la_w
            rot_tracks[f"lowerarm_{s}"].append(_q_round(_qmul(_qconj(q_ua_w), q_la_w)))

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
                rot_tracks[tb_name].append(_q_round(q_tw_loc))
                mh_w_q[tb_name] = _qnorm(_qmul(q_la_w, q_tw_loc))

            mh_w_q[f"hand_{s}"] = q_hand_w
            rot_tracks[f"hand_{s}"].append(_q_round(_qmul(_qconj(q_la_w), q_hand_w)))

            for mp in ("index", "middle", "ring", "pinky"):
                mb = f"{mp}_metacarpal_{s}"
                if mb in mh_bones:
                    mh_w_q[mb] = _qnorm(_qmul(q_hand_w, mh_loc_q[mb]))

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
                    rot_tracks[bn].append(_q_round(_qmul(_qconj(prev_q), q_w)))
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

        del f_idx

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
        "elbowFlexMinDeg": round(float(np.min(elbow_flex_samples)), 2),
        "elbowFlexMaxDeg": round(float(np.max(elbow_flex_samples)), 2),
        "kneeFlexMinDeg": round(float(np.min(knee_flex_samples)), 2),
        "kneeFlexMaxDeg": round(float(np.max(knee_flex_samples)), 2),
    }
    print(f"[SolveTwin] {json.dumps(summary)}")

    out_data = {
        "schemaVersion": "piano-cover.ue5-twin-motion.v1",
        "fps": fps,
        "durationSec": clip["durationSec"],
        "frameCount": n_frames,
        "metrics": summary,
        "body": {"pelvis_loc": pelvis_loc, "rot_tracks": rot_tracks},
    }
    OUT_PATH.write_text(json.dumps(out_data), encoding="utf-8")
    print(f"[SolveTwin] Wrote {OUT_PATH} ({OUT_PATH.stat().st_size} bytes)")
    if back_bends > 0 or finger_crossings > 0 or nail_flips > 0:
        raise RuntimeError(f"Hard anatomical invariant violated: {summary}")
    return summary


if __name__ == "__main__":
    solve_twin_all()
