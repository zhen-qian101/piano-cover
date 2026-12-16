"""Headless 1080p60 HDR GPU falling-notes piano visualizer (`ModernGL` + EGL + GLSL).

Features:
- Linear `RGBA16F` HDR framebuffer with 4-level Dual Kawase optical bloom pyramid.
- Bevelled SDF neon-glass note capsules with 5-voice luminance/color choreography,
  velocity-scaled incandescent cores, darker ebony-note tint, and hit-line flare beams.
- Glossy lacquered-ebony fallboard reflection directly above the keys.
- Sculpted 3D 88-key keyboard using authentic acoustic sharp offsets matching the web app,
  plus ±2.5-key inverse-distance additive LED light spill.
- Velocity-triggered ember/spark/wisp particle system + continuous CC64 sustain shimmer mist.
- Frame-synced 60 Hz WAV audio-reactive lighting (`sub_bass`, `vocal_mid`, `onset_flux`).
- ACES filmic tonemapping + 1-LSB triangular blue-noise dithering (zero gradient banding).
- Baked Pillow CJK/serif editorial HUD fading subtly after intro so visuals take center stage.

Strictly lazy-imports `moderngl` so offline tests / CPU environments never fail.
"""

from __future__ import annotations

import math
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw, ImageFont

from piano_cover.ingest.media import resolve_ffmpeg
from piano_cover.models import NoteEvent, PianoArrangement

BLACK_CLASSES = frozenset({1, 3, 6, 8, 10})
# Exact authentic acoustic-piano offset fractions matching web InteractivePianoRibbon.tsx.
BLACK_OFFSET_FRAC: dict[int, float] = {
    1: -0.09,
    3: 0.09,
    6: -0.11,
    8: 0.0,
    10: 0.11,
}
WHITE_KEY_COUNT = 52
BLACK_WIDTH_RATIO = 0.62


@dataclass(frozen=True)
class VideoPreset:
    """Color, bloom, tilt, and particle palette for the HDR GPU piano visualizer."""

    name: str
    bg_top: tuple[float, float, float]
    bg_bot: tuple[float, float, float]
    grid_color: tuple[float, float, float]
    mist_color: tuple[float, float, float]
    vocal_color: tuple[float, float, float]
    vocal_hdr: float
    rh_harm_color: tuple[float, float, float]
    rh_harm_hdr: float
    rh_fill_color: tuple[float, float, float]
    rh_fill_hdr: float
    lh_accomp_color: tuple[float, float, float]
    lh_accomp_hdr: float
    lh_bass_color: tuple[float, float, float]
    lh_bass_hdr: float
    bloom_intensity: float
    bloom_spread: float
    spark_rate: float
    tilt_amount: float
    beam_strength: float
    text_rgb: tuple[int, int, int]
    muted_rgb: tuple[int, int, int]
    accent_rgb: tuple[int, int, int]


VIDEO_PRESETS: dict[str, VideoPreset] = {
    "obsidian-gold": VideoPreset(
        name="obsidian-gold",
        bg_top=(0.0010, 0.0011, 0.0017),
        bg_bot=(0.0036, 0.0032, 0.0040),
        grid_color=(0.022, 0.018, 0.012),
        mist_color=(0.95, 0.68, 0.24),
        vocal_color=(0.98, 0.64, 0.16),
        vocal_hdr=1.45,
        rh_harm_color=(0.76, 0.56, 0.30),
        rh_harm_hdr=0.72,
        rh_fill_color=(0.95, 0.74, 0.38),
        rh_fill_hdr=0.95,
        lh_accomp_color=(0.14, 0.24, 0.44),
        lh_accomp_hdr=0.58,
        lh_bass_color=(0.09, 0.18, 0.38),
        lh_bass_hdr=0.72,
        bloom_intensity=0.52,
        bloom_spread=1.35,
        spark_rate=1.35,
        tilt_amount=0.0,
        beam_strength=0.45,
        text_rgb=(245, 240, 230),
        muted_rgb=(155, 148, 136),
        accent_rgb=(246, 206, 128),
    ),
    "aurora-embers": VideoPreset(
        name="aurora-embers",
        bg_top=(0.0008, 0.0013, 0.0040),
        bg_bot=(0.0034, 0.0016, 0.0095),
        grid_color=(0.016, 0.024, 0.052),
        mist_color=(0.08, 0.55, 1.00),
        vocal_color=(0.04, 0.78, 1.00),
        vocal_hdr=1.65,
        rh_harm_color=(0.03, 0.46, 0.85),
        rh_harm_hdr=0.88,
        rh_fill_color=(0.18, 0.90, 1.00),
        rh_fill_hdr=1.15,
        lh_accomp_color=(0.44, 0.08, 0.95),
        lh_accomp_hdr=0.95,
        lh_bass_color=(0.88, 0.06, 0.42),
        lh_bass_hdr=1.15,
        bloom_intensity=0.68,
        bloom_spread=1.55,
        spark_rate=2.1,
        tilt_amount=0.13,
        beam_strength=0.65,
        text_rgb=(240, 248, 255),
        muted_rgb=(140, 160, 190),
        accent_rgb=(56, 232, 255),
    ),
    "nocturne-amber": VideoPreset(
        name="nocturne-amber",
        bg_top=(0.0018, 0.0011, 0.0008),
        bg_bot=(0.0052, 0.0030, 0.0018),
        grid_color=(0.025, 0.016, 0.010),
        mist_color=(1.00, 0.50, 0.14),
        vocal_color=(1.00, 0.48, 0.10),
        vocal_hdr=1.42,
        rh_harm_color=(0.82, 0.36, 0.18),
        rh_harm_hdr=0.76,
        rh_fill_color=(1.00, 0.64, 0.24),
        rh_fill_hdr=0.96,
        lh_accomp_color=(0.06, 0.24, 0.40),
        lh_accomp_hdr=0.62,
        lh_bass_color=(0.04, 0.15, 0.30),
        lh_bass_hdr=0.74,
        bloom_intensity=0.58,
        bloom_spread=1.45,
        spark_rate=1.25,
        tilt_amount=0.0,
        beam_strength=0.36,
        text_rgb=(250, 242, 228),
        muted_rgb=(168, 150, 130),
        accent_rgb=(255, 178, 72),
    ),
}


@dataclass(frozen=True)
class KeyRect:
    """Horizontal normalized `[0, 1]` geometry of a single piano key."""

    midi: int
    is_black: bool
    x0: float
    x1: float
    cx: float


def build_88_key_geometry() -> dict[int, KeyRect]:
    """Return normalized horizontal layout `[0, 1]` for MIDI 21..108 with authentic offsets."""
    white_w = 1.0 / float(WHITE_KEY_COUNT)
    black_w = white_w * BLACK_WIDTH_RATIO
    rects: dict[int, KeyRect] = {}
    white_idx = 0
    for midi in range(21, 109):
        pc = midi % 12
        if pc not in BLACK_CLASSES:
            x0 = white_idx * white_w
            x1 = x0 + white_w
            rects[midi] = KeyRect(midi=midi, is_black=False, x0=x0, x1=x1, cx=0.5 * (x0 + x1))
            white_idx += 1
        else:
            crack = white_idx * white_w
            off = BLACK_OFFSET_FRAC.get(pc, 0.0) * white_w
            cx = crack + off
            rects[midi] = KeyRect(
                midi=midi,
                is_black=True,
                x0=cx - 0.5 * black_w,
                x1=cx + 0.5 * black_w,
                cx=cx,
            )
    return rects


def extract_audio_reactive_features(
    wav_path: Path,
    fps: int,
    n_frames: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract smooth frame-synced `(sub_bass, vocal_mid, onset_flux)` envelopes in `[0, 1]`."""
    zeros = np.zeros(n_frames, dtype=np.float32)
    if not Path(wav_path).is_file() or n_frames <= 0:
        return zeros, zeros, zeros

    try:
        from scipy.signal import butter, sosfilt

        data, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
        mono = np.mean(data, axis=1)
        if len(mono) < 256:
            return zeros, zeros, zeros

        lp = butter(2, 160.0, btype="low", fs=sr, output="sos")
        bp = butter(2, [250.0, 2600.0], btype="band", fs=sr, output="sos")
        sub_sig = sosfilt(lp, mono)
        mid_sig = sosfilt(bp, mono)

        hop = max(1, int(round(sr / float(fps))))
        sub_env = np.zeros(n_frames, dtype=np.float32)
        mid_env = np.zeros(n_frames, dtype=np.float32)
        for i in range(n_frames):
            s0 = i * hop
            s1 = min(len(mono), s0 + hop)
            if s1 > s0:
                sub_env[i] = float(np.sqrt(np.mean(sub_sig[s0:s1] ** 2)))
                mid_env[i] = float(np.sqrt(np.mean(mid_sig[s0:s1] ** 2)))

        def _norm_smooth(arr: np.ndarray) -> np.ndarray:
            p95 = float(np.percentile(arr, 95)) if np.any(arr > 0) else 1.0
            normed = np.clip(arr / max(1e-6, p95), 0.0, 1.35)
            out = np.zeros_like(normed)
            cur = 0.0
            for idx, v in enumerate(normed):
                cur = (0.55 * cur + 0.45 * v) if v > cur else (0.82 * cur + 0.18 * v)
                out[idx] = cur
            return np.clip(out, 0.0, 1.0).astype(np.float32)

        sub_out = _norm_smooth(sub_env)
        mid_out = _norm_smooth(mid_env)
        flux = np.maximum(0.0, np.diff(mid_out, prepend=0.0))
        flux_p95 = float(np.percentile(flux, 98)) if np.any(flux > 0) else 1.0
        flux_out = np.clip(flux / max(1e-6, flux_p95), 0.0, 1.0).astype(np.float32)
        return sub_out, mid_out, flux_out
    except Exception:
        return zeros, zeros, zeros


def _voice_color_and_hdr(
    note: NoteEvent, preset: VideoPreset
) -> tuple[tuple[float, float, float], float, float]:
    """Return `(rgb, hdr_gain, spark_weight)` for a single note's voice role."""
    role = note.voice
    if role == "vocal_lead" or (role is None and note.hand == "RH" and note.velocity >= 88):
        return preset.vocal_color, preset.vocal_hdr, 1.0
    if role == "rh_fill":
        return preset.rh_fill_color, preset.rh_fill_hdr, 0.55
    if role == "rh_harmony" or (role is None and note.hand == "RH"):
        return preset.rh_harm_color, preset.rh_harm_hdr, 0.35
    if role == "lh_bass" or (role is None and note.hand == "LH" and note.pitch < 48):
        return preset.lh_bass_color, preset.lh_bass_hdr, 0.30
    return preset.lh_accomp_color, preset.lh_accomp_hdr, 0.18


def _pedal_depth_curve(arrangement: PianoArrangement, fps: int, n_frames: int) -> np.ndarray:
    curve = np.zeros(n_frames, dtype=np.float32)
    for p in arrangement.pedal_events:
        i0 = max(0, int(round(p.start * fps)))
        i1 = min(n_frames, int(round(p.end * fps)) + 1)
        if i1 > i0:
            curve[i0:i1] = np.maximum(curve[i0:i1], float(p.value) / 127.0)
    # Smooth damper rise/fall for silky visual mist.
    out = np.zeros_like(curve)
    cur = 0.0
    for i, v in enumerate(curve):
        cur = (0.68 * cur + 0.32 * v) if v > cur else (0.86 * cur + 0.14 * v)
        out[i] = cur
    return out


def _load_font(candidates: list[str], size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path_str in candidates:
        if Path(path_str).is_file():
            try:
                return ImageFont.truetype(path_str, size)
            except Exception:
                continue
    return ImageFont.load_default()


def _build_hud_rgba(
    width: int,
    height: int,
    title: str,
    subtitle: str,
    meta_line: str,
    preset: VideoPreset,
) -> np.ndarray:
    """Bake crisp transparent RGBA serif/CJK editorial header texture via Pillow."""
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    scale = width / 1920.0
    pad_x = int(round(72 * scale))
    top_y = int(round(46 * scale))

    serif_cands = [
        "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
        "/usr/share/fonts/noto-cjk/NotoSerifCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSerifCJK-Regular.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
    ]
    mono_cands = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    ]
    cjk_cands = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        *serif_cands,
    ]

    has_cjk = any("\u4e00" <= ch <= "\u9fff" for ch in title + subtitle)
    title_font = _load_font(cjk_cands if has_cjk else serif_cands, max(20, int(round(44 * scale))))
    sub_font = _load_font(cjk_cands if has_cjk else serif_cands, max(12, int(round(20 * scale))))
    meta_font = _load_font(mono_cands, max(11, int(round(16 * scale))))

    # Subtle top gradient scrim for clean readability against bright falling notes.
    scrim_h = int(round(165 * scale))
    scrim = np.zeros((scrim_h, width, 4), dtype=np.uint8)
    alpha_ramp = (np.linspace(1.0, 0.0, scrim_h, dtype=np.float32) ** 1.8) * 145.0
    scrim[:, :, 0] = 6
    scrim[:, :, 1] = 6
    scrim[:, :, 2] = 10
    scrim[:, :, 3] = alpha_ramp[:, None].astype(np.uint8)
    img.paste(Image.fromarray(scrim, "RGBA"), (0, 0), Image.fromarray(scrim, "RGBA"))

    tr, tg, tb = preset.text_rgb
    mr, mg, mb = preset.muted_rgb
    ar, ag, ab = preset.accent_rgb

    draw.text((pad_x, top_y), title, font=title_font, fill=(tr, tg, tb, 245))
    draw.text(
        (pad_x, top_y + int(round(56 * scale))), subtitle, font=sub_font, fill=(mr, mg, mb, 215)
    )

    # Right-aligned mono key/tempo metadata + delicate accent rule.
    meta_w = draw.textlength(meta_line, font=meta_font)
    draw.text(
        (width - pad_x - meta_w, top_y + int(round(14 * scale))),
        meta_line,
        font=meta_font,
        fill=(ar, ag, ab, 235),
    )
    rule_y = top_y + int(round(92 * scale))
    draw.line(
        [(pad_x, rule_y), (width - pad_x, rule_y)],
        fill=(tr, tg, tb, 38),
        width=max(1, int(round(scale))),
    )
    return np.asarray(img, dtype=np.uint8)


def _probe_video_encoder(ffmpeg_bin: str) -> list[str]:
    """Use `h264_nvenc` if driver/API matches; otherwise fall back cleanly to tuned `libx264`."""
    try:
        probe = subprocess.run(
            [
                ffmpeg_bin,
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=c=black:s=256x256:d=0.1",
                "-c:v",
                "h264_nvenc",
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            timeout=10,
        )
        if probe.returncode == 0:
            return [
                "-c:v",
                "h264_nvenc",
                "-preset",
                "p5",
                "-rc",
                "vbr",
                "-cq",
                "23",
                "-b:v",
                "1200k",
                "-maxrate",
                "1800k",
                "-bufsize",
                "3600k",
                "-pix_fmt",
                "yuv420p",
            ]
    except Exception:
        pass
    return [
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "21",
        "-maxrate",
        "1400k",
        "-bufsize",
        "2800k",
        "-x264-params",
        "aq-mode=3:aq-strength=1.1:deblock=-1,-1",
        "-pix_fmt",
        "yuv420p",
    ]


# ---------------- GLSL 330 Core Shaders ----------------

_QUAD_VERT = """
#version 330 core
in vec2 in_pos;
out vec2 v_uv;
void main() {
    v_uv = in_pos * 0.5 + 0.5;
    gl_Position = vec4(in_pos, 0.0, 1.0);
}
"""

_BG_FRAG = """
#version 330 core
in vec2 v_uv;
out vec4 f_color;
uniform vec3 u_bg_top;
uniform vec3 u_bg_bot;
uniform vec3 u_grid;
uniform vec3 u_mist;
uniform float u_hit_y;
uniform float u_sub_rms;
uniform float u_mid_rms;
uniform float u_pedal;
uniform float u_time;
uniform float u_tilt;
uniform float u_c_xs[8];

void main() {
    vec2 uv = v_uv;
    // Deep concert-hall vertical gradient + subtle audio-reactive breathing glow.
    float grad = smoothstep(0.0, 1.0, 1.0 - uv.y);
    vec3 col = mix(u_bg_top, u_bg_bot, grad);

    // Subtle aurora / acoustic halo centered behind the hit line.
    float dx = (uv.x - 0.5) * 1.6;
    float dy = (uv.y - u_hit_y) * 2.8;
    float radial = exp(-(dx * dx * 1.4 + dy * dy * 2.4));
    col += u_mist * radial * (0.008 + 0.016 * u_sub_rms + 0.012 * u_mid_rms);

    // Subtle drifting horizon sheen scaled by sustain pedal depth.
    float mist_band = exp(-pow((uv.y - u_hit_y) * 20.0, 2.0));
    float shimmer = 0.85 + 0.15 * sin(uv.x * 26.0 + u_time * 1.3) * sin(uv.x * 13.0 - u_time * 0.7);
    col += u_mist * mist_band * shimmer * (0.012 + 0.040 * u_pedal + 0.018 * u_sub_rms);

    // C-octave vertical architectural hairlines above hit line (matches tilt).
    if (uv.y > u_hit_y) {
        float h = (uv.y - u_hit_y) / max(0.05, 1.0 - u_hit_y);
        float px = (uv.x - 0.5) / mix(1.0, max(0.55, 1.0 - u_tilt * 1.8), h) + 0.5;
        float line_a = 0.0;
        for (int i = 0; i < 8; i++) {
            float d = abs(px - u_c_xs[i]);
            line_a = max(line_a, smoothstep(0.0012, 0.0, d));
        }
        col += u_grid * line_a * (0.28 + 0.22 * (1.0 - h)) * smoothstep(1.0, 0.85, uv.y);
    }

    // Deep glossy fallboard band below hit line.
    if (uv.y < u_hit_y) {
        col *= mix(0.32, 0.85, smoothstep(0.165, u_hit_y, uv.y));
    }

    // Gentle side vignette.
    float vig = 1.0 - 0.45 * pow(abs(uv.x - 0.5) * 2.0, 2.1);
    f_color = vec4(col * vig, 1.0);
}
"""

_NOTE_VERT = """
#version 330 core
in vec2 in_pos;        // unit quad [-1, 1]
in vec4 in_rect;       // x0, y0, x1, y1 in normalized [0,1] (y=0 bottom, y=1 top)
in vec4 in_col_hdr;    // rgb, hdr_gain
in vec4 in_meta;       // active(0..1), vel(0..1), is_black(0/1), role_beam(0..1)

uniform float u_hit_y;
uniform float u_tilt;
uniform float u_reflect; // 0 = normal notes, 1 = mirrored fallboard reflection
uniform float u_refl_bot;

out vec2 v_local;
out vec2 v_size;
out vec3 v_col;
out float v_hdr;
out float v_active;
out float v_vel;
out float v_is_black;
out float v_uv_y;
out float v_beam;

void main() {
    vec2 t = in_pos * 0.5 + 0.5;
    float x = mix(in_rect.x, in_rect.z, t.x);
    float y = mix(in_rect.y, in_rect.w, t.y);
    float w = max(1e-4, in_rect.z - in_rect.x);
    float h = max(1e-4, in_rect.w - in_rect.y);

    if (u_reflect > 0.5) {
        // Mirror vertically into glossy fallboard strip below hit line.
        float dist = max(0.0, y - u_hit_y);
        float y_mir = u_hit_y - dist * 0.42;
        y = clamp(y_mir, u_refl_bot, u_hit_y);
        v_uv_y = y;
    } else {
        float h_norm = clamp((y - u_hit_y) / max(0.05, 1.0 - u_hit_y), 0.0, 1.2);
        float persp = mix(1.0, max(0.55, 1.0 - u_tilt * 1.8), h_norm);
        x = (x - 0.5) * persp + 0.5;
        v_uv_y = y;
    }

    v_local = in_pos;
    v_size = vec2(w, h);
    v_col = in_col_hdr.rgb;
    v_hdr = in_col_hdr.a;
    v_active = in_meta.x;
    v_vel = in_meta.y;
    v_is_black = in_meta.z;
    v_beam = in_meta.w;

    gl_Position = vec4(x * 2.0 - 1.0, y * 2.0 - 1.0, 0.0, 1.0);
}
"""

_NOTE_FRAG = """
#version 330 core
in vec2 v_local;
in vec2 v_size;
in vec3 v_col;
in float v_hdr;
in float v_active;
in float v_vel;
in float v_is_black;
in float v_uv_y;
in float v_beam;

uniform float u_aspect;
uniform float u_hit_y;
uniform float u_reflect;
uniform float u_refl_bot;
uniform float u_beam_strength;

out vec4 f_color;

float sdRoundRect(vec2 p, vec2 b, float r) {
    vec2 q = abs(p) - b + vec2(r);
    return length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - r;
}

void main() {
    // Aspect-correct SDF rounded glass capsule.
    vec2 half_sz = vec2(v_size.x * u_aspect * 0.5, v_size.y * 0.5);
    vec2 p = v_local * half_sz;
    float radius = min(half_sz.x * 0.58, min(half_sz.y * 0.65, 0.0068));
    float d = sdRoundRect(p, half_sz, radius);
    if (d > 0.0012) discard;

    float aa = smoothstep(0.0012, -0.0007, d);
    float edge_glow = exp(-max(0.0, -d) * 260.0);

    // Cylindrical glass bevel shading across width + rich jewel hue core.
    float bevel = 1.0 - 0.48 * pow(abs(v_local.x), 1.9);
    float spine = exp(-pow(v_local.x * 3.1, 2.0));
    // Leading-edge (bottom strike tip) warm incandescent ramp.
    float tip = smoothstep(0.35, -1.0, v_local.y);
    float black_tint = mix(1.0, 0.72, v_is_black);

    float vel_gain = mix(0.45, 1.25, v_vel);
    float core_boost = 0.78 + v_active * 0.72 + tip * 0.42;
    vec3 base = v_col * black_tint * bevel * v_hdr * vel_gain * core_boost;

    // Subtle saturated glass rim + gentle spine highlight (preserves deep jewel hues!).
    vec3 spec = mix(v_col, vec3(1.0), 0.30) * (0.20 * spine + 0.26 * edge_glow + 0.48 * v_active * tip) * v_hdr * 0.65;
    vec3 col = base + spec;

    if (u_reflect > 0.5) {
        float fade = smoothstep(u_refl_bot, u_hit_y, v_uv_y);
        col *= fade * fade * 0.42;
        f_color = vec4(col, aa * fade * 0.48);
        return;
    }

    // Soft top-fade entering frame.
    float top_fade = smoothstep(1.0, 0.92, v_uv_y);
    f_color = vec4(col * top_fade, aa * top_fade);
}
"""

_BEAM_FRAG = """
#version 330 core
in vec2 v_local;
in vec2 v_size;
in vec3 v_col;
in float v_hdr;
in float v_active;
in float v_vel;
in float v_is_black;
in float v_uv_y;
in float v_beam;
out vec4 f_color;
void main() {
    float hx = exp(-pow(v_local.x * 2.5, 2.0));
    float vy = smoothstep(1.0, -1.0, v_local.y);
    float vy_fade = pow(vy, 2.2);
    vec3 col = mix(v_col, vec3(1.0), 0.25) * hx * vy_fade * v_hdr * v_beam * (0.45 + 0.85 * v_vel);
    f_color = vec4(col, hx * vy_fade);
}
"""

_PARTICLE_VERT = """
#version 330 core
in vec2 in_pos;
in vec4 in_pxy_sz_life; // x, y, size, life(0..1)
in vec4 in_col_hdr;     // rgb, hdr
out vec2 v_local;
out vec3 v_col;
out float v_hdr;
out float v_life;
uniform float u_aspect;
void main() {
    v_local = in_pos;
    float sz = in_pxy_sz_life.z;
    vec2 pos = in_pxy_sz_life.xy + vec2(in_pos.x * sz / u_aspect, in_pos.y * sz);
    v_col = in_col_hdr.rgb;
    v_hdr = in_col_hdr.a;
    v_life = in_pxy_sz_life.w;
    gl_Position = vec4(pos * 2.0 - 1.0, 0.0, 1.0);
}
"""

_PARTICLE_FRAG = """
#version 330 core
in vec2 v_local;
in vec3 v_col;
in float v_hdr;
in float v_life;
out vec4 f_color;
void main() {
    float r2 = dot(v_local, v_local);
    if (r2 > 1.0) discard;
    float glow = exp(-r2 * 4.5);
    float core = exp(-r2 * 18.0);
    // Cool spark from white-hot core toward rich accent hue as life fades.
    vec3 spark_col = mix(v_col, vec3(1.0, 0.98, 0.94), v_life * 0.72 * core);
    vec3 out_c = spark_col * (glow + core * 1.4) * v_hdr * pow(v_life, 1.15);
    f_color = vec4(out_c, glow * v_life);
}
"""

_KAWASE_DOWN_FRAG = """
#version 330 core
in vec2 v_uv;
out vec4 f_color;
uniform sampler2D u_tex;
uniform vec2 u_halfpixel;
uniform float u_offset;
uniform float u_thresh;
vec3 softThresh(vec3 c) {
    float l = max(c.r, max(c.g, c.b));
    float w = max(0.0, l - u_thresh) / max(1e-4, l);
    return c * w;
}
void main() {
    vec2 o = u_halfpixel * u_offset;
    vec3 sum = softThresh(texture(u_tex, v_uv).rgb) * 4.0;
    sum += softThresh(texture(u_tex, v_uv - o).rgb);
    sum += softThresh(texture(u_tex, v_uv + o).rgb);
    sum += softThresh(texture(u_tex, v_uv + vec2(o.x, -o.y)).rgb);
    sum += softThresh(texture(u_tex, v_uv - vec2(o.x, -o.y)).rgb);
    f_color = vec4(sum / 8.0, 1.0);
}
"""

_KAWASE_UP_FRAG = """
#version 330 core
in vec2 v_uv;
out vec4 f_color;
uniform sampler2D u_tex;
uniform vec2 u_halfpixel;
uniform float u_offset;
void main() {
    vec2 o = u_halfpixel * u_offset;
    vec3 sum = texture(u_tex, v_uv + vec2(-o.x * 2.0, 0.0)).rgb;
    sum += texture(u_tex, v_uv + vec2(-o.x, o.y)).rgb * 2.0;
    sum += texture(u_tex, v_uv + vec2(0.0, o.y * 2.0)).rgb;
    sum += texture(u_tex, v_uv + vec2(o.x, o.y)).rgb * 2.0;
    sum += texture(u_tex, v_uv + vec2(o.x * 2.0, 0.0)).rgb;
    sum += texture(u_tex, v_uv + vec2(o.x, -o.y)).rgb * 2.0;
    sum += texture(u_tex, v_uv + vec2(0.0, -o.y * 2.0)).rgb;
    sum += texture(u_tex, v_uv + vec2(-o.x, -o.y)).rgb * 2.0;
    f_color = vec4(sum / 12.0, 1.0);
}
"""

_KEY_VERT = """
#version 330 core
in vec2 in_pos;
in vec4 in_rect;       // x0, y0, x1, y1
in vec4 in_spill_hdr;  // rgb, active(0..1)
in vec4 in_meta;       // is_black(0/1), vel(0..1), spill_amt(0..1), unused
out vec2 v_local;
out vec3 v_col;
out float v_active;
out float v_is_black;
out float v_vel;
out float v_spill;
void main() {
    vec2 t = in_pos * 0.5 + 0.5;
    vec2 p = mix(in_rect.xy, in_rect.zw, t);
    v_local = in_pos;
    v_col = in_spill_hdr.rgb;
    v_active = in_spill_hdr.a;
    v_is_black = in_meta.x;
    v_vel = in_meta.y;
    v_spill = in_meta.z;
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
"""

_KEY_FRAG = """
#version 330 core
in vec2 v_local;
in vec3 v_col;
in float v_active;
in float v_is_black;
in float v_vel;
in float v_spill;
out vec4 f_color;
void main() {
    // 3D sculpted keybed shading (true linear-space ivory & jet-black Steinway ebony!) + LED spill.
    if (v_is_black < 0.5) {
        float crack = smoothstep(0.985, 0.89, abs(v_local.x));
        float top_shade = mix(0.42, 0.76, smoothstep(-1.0, 0.85, v_local.y));
        float bottom_lip = smoothstep(-0.98, -0.78, v_local.y);
        float press_dip = 1.0 - 0.24 * v_active;
        vec3 ivory = vec3(0.68, 0.66, 0.62) * top_shade * (0.62 + 0.38 * bottom_lip) * press_dip * crack;
        // Rich colored additive LED light spill from active or neighboring keys.
        float spill_grad = smoothstep(-0.65, 1.0, v_local.y);
        vec3 lit = v_col * (v_active * (0.55 + 0.65 * v_vel) * mix(0.28, 1.05, spill_grad) + v_spill * 0.24 * spill_grad);
        float cap = smoothstep(0.84, 0.98, v_local.y) * v_active;
        f_color = vec4(ivory + lit + mix(v_col, vec3(1.0), 0.35) * cap * 0.95, 1.0);
    } else {
        // True jet-black lacquered ebony with crisp beveled highlight ridge.
        float side_bev = smoothstep(0.98, 0.70, abs(v_local.x));
        float face = smoothstep(-1.0, 0.85, v_local.y);
        vec3 ebony = vec3(0.0018, 0.0018, 0.0024) + vec3(0.006, 0.006, 0.008) * side_bev * face;
        float top_spec = smoothstep(0.84, 0.97, v_local.y) * 0.012;
        vec3 lit = v_col * (v_active * (0.72 + 0.75 * v_vel) * mix(0.25, 1.05, face) + v_spill * 0.16 * face);
        f_color = vec4(ebony + top_spec + lit, 1.0);
    }
}
"""

_COMP_FRAG = """
#version 330 core
in vec2 v_uv;
out vec4 f_color;
uniform sampler2D u_scene;
uniform sampler2D u_bloom;
uniform sampler2D u_hud;
uniform float u_bloom_intensity;
uniform float u_hud_alpha;
uniform float u_progress;
uniform float u_hit_y;
uniform vec3 u_accent;
uniform float u_pedal;
uniform vec2 u_res;

vec3 acesFilm(vec3 x) {
    float a = 2.51, b = 0.03, c = 2.43, d = 0.59, e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

// Triangular 1-LSB pseudo blue-noise hash to kill dark H.264 banding.
float triDither(vec2 px) {
    float r1 = fract(sin(dot(px, vec2(12.9898, 78.233))) * 43758.5453);
    float r2 = fract(sin(dot(px, vec2(39.3468, 11.135))) * 24634.6345);
    return (r1 + r2 - 1.0) / 255.0;
}

void main() {
    vec3 hdr = texture(u_scene, v_uv).rgb + texture(u_bloom, v_uv).rgb * u_bloom_intensity;

    // Luminous razor-thin LED hit line separating fallboard reflection & keys.
    float hit_line = exp(-pow((v_uv.y - u_hit_y) * u_res.y * 0.65, 2.0));
    hdr += mix(u_accent, vec3(1.0), 0.30) * hit_line * (0.14 + 0.28 * u_pedal);

    // Subtle bottom timeline progress bar (1.5px razor edge).
    if (v_uv.y < 0.0032) {
        vec3 bar_col = (v_uv.x <= u_progress) ? u_accent * 0.9 : vec3(0.06);
        hdr = mix(hdr, bar_col, 0.92);
    }

    vec3 mapped = pow(acesFilm(hdr), vec3(1.0 / 2.2));
    // Composite baked Pillow editorial HUD (flip Y because PIL origin is top-left).
    vec4 hud = texture(u_hud, vec2(v_uv.x, 1.0 - v_uv.y));
    float ha = hud.a * u_hud_alpha;
    vec3 final_rgb = mix(mapped, hud.rgb, ha) + triDither(v_uv * u_res);
    f_color = vec4(clamp(final_rgb, 0.0, 1.0), 1.0);
}
"""


def render_gpu_piano_video(
    arrangement: PianoArrangement,
    wav_path: Path,
    mp4_path: Path,
    poster_path: Path | None = None,
    preview_frame_path: Path | None = None,
    title: str = "",
    subtitle: str = "",
    preset_name: str = "obsidian-gold",
    width: int = 1920,
    height: int = 1080,
    fps: int = 60,
    lookahead_sec: float = 3.2,
) -> dict[str, object]:
    """Render a 1080p60 HDR glowing falling-notes piano video via headless `ModernGL` EGL."""
    # Ensure NVIDIA EGL ICD is chosen ahead of Mesa renderD128 on headless workstations.
    nv_icd = Path("/usr/share/glvnd/egl_vendor.d/10_nvidia.json")
    if nv_icd.is_file() and "__EGL_VENDOR_LIBRARY_FILENAMES" not in os.environ:
        os.environ["__EGL_VENDOR_LIBRARY_FILENAMES"] = str(nv_icd)

    import moderngl

    ffmpeg_bin = resolve_ffmpeg()
    if not ffmpeg_bin:
        raise RuntimeError("GPU video rendering requires ffmpeg (or imageio-ffmpeg).")

    preset = VIDEO_PRESETS.get(preset_name, VIDEO_PRESETS["obsidian-gold"])
    wav_path = Path(wav_path)
    mp4_path = Path(mp4_path)
    mp4_path.parent.mkdir(parents=True, exist_ok=True)

    info = sf.info(str(wav_path))
    duration_sec = max(1.0, float(info.duration))
    n_frames = max(2, int(round(duration_sec * fps)))

    ctx = moderngl.create_standalone_context(backend="egl")
    gl_renderer = str(ctx.info.get("GL_RENDERER", "unknown"))

    try:
        # Layout constants in normalized [0, 1] bottom-left OpenGL coordinates.
        kb_h = 0.165
        refl_h = 0.082
        refl_bot = kb_h
        hit_y = kb_h + refl_h
        note_span_y = 1.0 - hit_y
        aspect = float(width) / float(height)

        key_rects = build_88_key_geometry()
        c_xs = [key_rects[m].x0 for m in (24, 36, 48, 60, 72, 84, 96, 108)]

        all_notes = sorted(
            [*arrangement.rh_notes, *arrangement.lh_notes], key=lambda n: (n.start, n.pitch)
        )
        # Precompute static arrays for ultra-fast per-frame slicing.
        n_total = len(all_notes)
        n_start = np.array([n.start for n in all_notes], dtype=np.float32)
        n_end = np.array([n.end for n in all_notes], dtype=np.float32)
        n_pitch = np.array([n.pitch for n in all_notes], dtype=np.int32)
        n_vel = np.array([n.velocity / 127.0 for n in all_notes], dtype=np.float32)
        n_x0 = np.array([key_rects[n.pitch].x0 for n in all_notes], dtype=np.float32)
        n_x1 = np.array([key_rects[n.pitch].x1 for n in all_notes], dtype=np.float32)
        n_cx = np.array([key_rects[n.pitch].cx for n in all_notes], dtype=np.float32)
        n_is_black = np.array(
            [1.0 if key_rects[n.pitch].is_black else 0.0 for n in all_notes], dtype=np.float32
        )
        n_col = np.zeros((n_total, 3), dtype=np.float32)
        n_hdr = np.zeros(n_total, dtype=np.float32)
        n_spark = np.zeros(n_total, dtype=np.float32)
        for i, nt in enumerate(all_notes):
            rgb, hg, sp = _voice_color_and_hdr(nt, preset)
            n_col[i] = rgb
            n_hdr[i] = hg
            n_spark[i] = sp

        # Audio-reactive features & smoothed CC64 sustain curve.
        sub_rms, mid_rms, onset_flux = extract_audio_reactive_features(wav_path, fps, n_frames)
        pedal_curve = _pedal_depth_curve(arrangement, fps, n_frames)

        # Pick climax frame for poster/preview (highest concurrent vocal/mid energy inside middle 80%).
        lo_f, hi_f = int(n_frames * 0.12), max(int(n_frames * 0.12) + 1, int(n_frames * 0.88))
        score_f = mid_rms[lo_f:hi_f] + 0.5 * sub_rms[lo_f:hi_f] + 0.35 * pedal_curve[lo_f:hi_f]
        poster_frame = lo_f + int(np.argmax(score_f)) if len(score_f) else n_frames // 2

        # Bake transparent Pillow HUD once.
        meta_line = f"{arrangement.key_signature} · {arrangement.tempo_bpm:.0f} BPM · {arrangement.time_signature}"
        hud_rgba = _build_hud_rgba(
            width,
            height,
            title or arrangement.metadata.title,
            subtitle or arrangement.metadata.artist,
            meta_line,
            preset,
        )
        hud_tex = ctx.texture((width, height), 4, hud_rgba.tobytes())
        hud_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)

        # Compile GLSL programs.
        quad_vbo = ctx.buffer(
            np.array([-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0], dtype="f4").tobytes()
        )
        prog_bg = ctx.program(vertex_shader=_QUAD_VERT, fragment_shader=_BG_FRAG)
        prog_note = ctx.program(vertex_shader=_NOTE_VERT, fragment_shader=_NOTE_FRAG)
        prog_beam = ctx.program(vertex_shader=_NOTE_VERT, fragment_shader=_BEAM_FRAG)
        prog_part = ctx.program(vertex_shader=_PARTICLE_VERT, fragment_shader=_PARTICLE_FRAG)
        prog_down = ctx.program(vertex_shader=_QUAD_VERT, fragment_shader=_KAWASE_DOWN_FRAG)
        prog_up = ctx.program(vertex_shader=_QUAD_VERT, fragment_shader=_KAWASE_UP_FRAG)
        prog_key = ctx.program(vertex_shader=_KEY_VERT, fragment_shader=_KEY_FRAG)
        prog_comp = ctx.program(vertex_shader=_QUAD_VERT, fragment_shader=_COMP_FRAG)

        vao_bg = ctx.simple_vertex_array(prog_bg, quad_vbo, "in_pos")
        vao_down = ctx.simple_vertex_array(prog_down, quad_vbo, "in_pos")
        vao_up = ctx.simple_vertex_array(prog_up, quad_vbo, "in_pos")
        vao_comp = ctx.simple_vertex_array(prog_comp, quad_vbo, "in_pos")

        # Instance buffers (pre-allocated generous capacities).
        max_notes_vis = 1024
        note_inst_buf = ctx.buffer(reserve=max_notes_vis * 12 * 4, dynamic=True)
        vao_note = ctx.vertex_array(
            prog_note,
            [
                (quad_vbo, "2f", "in_pos"),
                (note_inst_buf, "4f 4f 4f /i", "in_rect", "in_col_hdr", "in_meta"),
            ],
        )
        vao_beam = ctx.vertex_array(
            prog_beam,
            [
                (quad_vbo, "2f", "in_pos"),
                (note_inst_buf, "4f 4f 4f /i", "in_rect", "in_col_hdr", "in_meta"),
            ],
        )

        max_particles = 2800
        part_inst_buf = ctx.buffer(reserve=max_particles * 8 * 4, dynamic=True)
        vao_part = ctx.vertex_array(
            prog_part,
            [
                (quad_vbo, "2f", "in_pos"),
                (part_inst_buf, "4f 4f /i", "in_pxy_sz_life", "in_col_hdr"),
            ],
        )

        key_inst_buf = ctx.buffer(reserve=88 * 12 * 4, dynamic=True)
        vao_key = ctx.vertex_array(
            prog_key,
            [
                (quad_vbo, "2f", "in_pos"),
                (key_inst_buf, "4f 4f 4f /i", "in_rect", "in_spill_hdr", "in_meta"),
            ],
        )

        # HDR scene FBO + 4-level Dual Kawase bloom pyramid (RGBA16F) + final RGBA8 output FBO.
        scene_tex = ctx.texture((width, height), 4, dtype="f2")
        scene_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        scene_tex.repeat_x = False
        scene_tex.repeat_y = False
        fbo_scene = ctx.framebuffer(color_attachments=[scene_tex])

        bloom_sizes = [
            (max(2, width // (2**lvl)), max(2, height // (2**lvl))) for lvl in range(1, 5)
        ]
        bloom_texs = []
        bloom_fbos = []
        for bw, bh in bloom_sizes:
            bt = ctx.texture((bw, bh), 4, dtype="f2")
            bt.filter = (moderngl.LINEAR, moderngl.LINEAR)
            bt.repeat_x = False
            bt.repeat_y = False
            bloom_texs.append(bt)
            bloom_fbos.append(ctx.framebuffer(color_attachments=[bt]))

        out_tex = ctx.texture((width, height), 4, dtype="f1")
        fbo_out = ctx.framebuffer(color_attachments=[out_tex])

        # Static shader uniforms.
        prog_bg["u_bg_top"].value = preset.bg_top
        prog_bg["u_bg_bot"].value = preset.bg_bot
        prog_bg["u_grid"].value = preset.grid_color
        prog_bg["u_mist"].value = preset.mist_color
        prog_bg["u_hit_y"].value = hit_y
        prog_bg["u_tilt"].value = preset.tilt_amount
        prog_bg["u_c_xs"].value = c_xs

        prog_note["u_hit_y"].value = hit_y
        prog_note["u_tilt"].value = preset.tilt_amount
        prog_note["u_refl_bot"].value = refl_bot
        prog_note["u_aspect"].value = aspect

        prog_beam["u_hit_y"].value = hit_y
        prog_beam["u_tilt"].value = preset.tilt_amount
        prog_beam["u_refl_bot"].value = refl_bot
        prog_beam["u_reflect"].value = 0.0

        prog_part["u_aspect"].value = aspect

        prog_comp["u_scene"].value = 0
        prog_comp["u_bloom"].value = 1
        prog_comp["u_hud"].value = 2
        prog_comp["u_bloom_intensity"].value = preset.bloom_intensity
        prog_comp["u_hit_y"].value = hit_y
        prog_comp["u_accent"].value = tuple(c / 255.0 for c in preset.accent_rgb)
        prog_comp["u_res"].value = (float(width), float(height))

        # Vectorized particle ring buffer (ember sparks + floating wisps).
        rng = np.random.default_rng(20261217)
        p_pos = np.zeros((max_particles, 2), dtype=np.float32)
        p_vel = np.zeros((max_particles, 2), dtype=np.float32)
        p_life = np.zeros(max_particles, dtype=np.float32)
        p_max_life = np.ones(max_particles, dtype=np.float32)
        p_size = np.zeros(max_particles, dtype=np.float32)
        p_col = np.zeros((max_particles, 3), dtype=np.float32)
        p_hdr = np.zeros(max_particles, dtype=np.float32)
        p_cursor = 0

        def spawn_sparks(
            cx: float, rgb: np.ndarray, hdr_g: float, vel_n: float, count: int
        ) -> None:
            nonlocal p_cursor
            for _ in range(count):
                idx = p_cursor % max_particles
                p_cursor += 1
                p_pos[idx, 0] = cx + float(rng.uniform(-0.008, 0.008))
                p_pos[idx, 1] = hit_y + float(rng.uniform(-0.004, 0.008))
                angle = float(rng.uniform(0.28 * math.pi, 0.72 * math.pi))
                spd = float(rng.uniform(0.055, 0.24)) * (0.65 + 0.75 * vel_n)
                p_vel[idx, 0] = math.cos(angle) * spd * 0.65
                p_vel[idx, 1] = math.sin(angle) * spd
                ml = float(rng.uniform(0.38, 1.15))
                p_max_life[idx] = ml
                p_life[idx] = ml
                p_size[idx] = float(rng.uniform(0.0045, 0.0155)) * (0.8 + 0.45 * vel_n)
                p_col[idx] = rgb
                p_hdr[idx] = hdr_g * float(rng.uniform(0.75, 1.35))

        # Precompute static ordered white/black key lists (white first, black on top).
        white_midis = [m for m in range(21, 109) if m % 12 not in BLACK_CLASSES]
        black_midis = [m for m in range(21, 109) if m % 12 in BLACK_CLASSES]
        ordered_midis = white_midis + black_midis
        key_arr_static = np.zeros((88, 12), dtype=np.float32)
        for ki, m in enumerate(ordered_midis):
            kr = key_rects[m]
            key_arr_static[ki, 0] = kr.x0
            key_arr_static[ki, 1] = (kb_h * 0.36) if kr.is_black else 0.0
            key_arr_static[ki, 2] = kr.x1
            key_arr_static[ki, 3] = kb_h - 0.002
            key_arr_static[ki, 8] = 1.0 if kr.is_black else 0.0

        # Launch single-pass FFmpeg encoder.
        enc_args = _probe_video_encoder(ffmpeg_bin)
        encoder_used = enc_args[enc_args.index("-c:v") + 1]
        cmd = [
            ffmpeg_bin,
            "-y",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgba",
            "-s",
            f"{width}x{height}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-i",
            str(wav_path),
            *enc_args,
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            "-movflags",
            "+faststart",
            str(mp4_path),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdin is not None

        dt = 1.0 / float(fps)
        triggered = np.zeros(n_total, dtype=bool)
        key_afterglow = np.zeros(109, dtype=np.float32)
        key_glow_col = np.zeros((109, 3), dtype=np.float32)
        key_vel_mem = np.zeros(109, dtype=np.float32)
        poster_saved = False

        try:
            for f_idx in range(n_frames):
                t = f_idx * dt
                sub_v = float(sub_rms[f_idx])
                mid_v = float(mid_rms[f_idx])
                flux_v = float(onset_flux[f_idx])
                ped_v = float(pedal_curve[f_idx])

                # Visible notes in [t - 0.02, t + lookahead_sec].
                vis_mask = (n_end >= t - 0.02) & (n_start <= t + lookahead_sec)
                vis_idx = np.flatnonzero(vis_mask)
                if len(vis_idx) > max_notes_vis:
                    vis_idx = vis_idx[:max_notes_vis]

                # Update key state & spawn velocity-triggered sparks on note-on.
                decay_k = float(0.84 + 0.08 * ped_v)
                key_afterglow *= decay_k
                active_now = np.zeros(109, dtype=bool)
                for i in vis_idx:
                    if n_start[i] <= t <= n_end[i]:
                        p = int(n_pitch[i])
                        active_now[p] = True
                        key_afterglow[p] = 1.0
                        key_glow_col[p] = n_col[i]
                        key_vel_mem[p] = max(key_vel_mem[p] * 0.7, float(n_vel[i]))
                        if not triggered[i]:
                            triggered[i] = True
                            cnt = int(
                                round(
                                    (5.0 + 18.0 * float(n_vel[i]))
                                    * float(n_spark[i])
                                    * preset.spark_rate
                                )
                            )
                            if cnt > 0:
                                spawn_sparks(
                                    float(n_cx[i]), n_col[i], float(n_hdr[i]), float(n_vel[i]), cnt
                                )

                # Advance live particles with gentle curl-noise drift & buoyancy.
                alive = p_life > 0.0
                if np.any(alive):
                    p_life[alive] -= dt
                    swirl = np.sin(p_pos[alive, 1] * 22.0 + t * 3.1) * (0.045 + 0.04 * flux_v)
                    p_vel[alive, 0] = p_vel[alive, 0] * 0.965 + swirl * dt
                    p_vel[alive, 1] = p_vel[alive, 1] * 0.978 + 0.032 * dt
                    p_pos[alive] += p_vel[alive] * dt

                # Build instance arrays for falling notes & vertical flare beams.
                n_vis = len(vis_idx)
                note_data = np.zeros((n_vis, 12), dtype=np.float32)
                beam_rows: list[np.ndarray] = []
                for k, i in enumerate(vis_idx):
                    pad = 0.0007
                    y0 = hit_y + max(0.0, (float(n_start[i]) - t) / lookahead_sec) * note_span_y
                    y1 = (
                        hit_y
                        + min(lookahead_sec, float(n_end[i]) - t) / lookahead_sec * note_span_y
                    )
                    if y1 - y0 < 0.005:
                        y1 = y0 + 0.005
                    act = 1.0 if (n_start[i] <= t <= n_end[i]) else 0.0
                    note_data[k, 0] = float(n_x0[i]) + pad
                    note_data[k, 1] = y0
                    note_data[k, 2] = float(n_x1[i]) - pad
                    note_data[k, 3] = y1
                    note_data[k, 4:7] = n_col[i]
                    note_data[k, 7] = n_hdr[i]
                    note_data[k, 8] = act
                    note_data[k, 9] = n_vel[i]
                    note_data[k, 10] = n_is_black[i]
                    note_data[k, 11] = preset.beam_strength * float(n_spark[i])
                    if act > 0.5 and (n_spark[i] >= 0.45 or n_vel[i] >= 0.72):
                        bx0 = float(n_cx[i]) - 0.014
                        bx1 = float(n_cx[i]) + 0.014
                        brow = note_data[k].copy()
                        brow[0], brow[1], brow[2], brow[3] = (
                            bx0,
                            hit_y,
                            bx1,
                            hit_y + 0.30 + 0.24 * float(n_vel[i]),
                        )
                        beam_rows.append(brow)

                # --- PASS 1: HDR Scene Background ---
                fbo_scene.use()
                ctx.disable(moderngl.BLEND)
                prog_bg["u_sub_rms"].value = sub_v
                prog_bg["u_mid_rms"].value = mid_v
                prog_bg["u_pedal"].value = ped_v
                prog_bg["u_time"].value = t
                vao_bg.render(moderngl.TRIANGLE_STRIP)

                ctx.enable(moderngl.BLEND)
                if n_vis > 0:
                    note_inst_buf.write(note_data.tobytes())
                    # --- PASS 2A: Mirrored Fallboard Reflection ---
                    ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE)
                    prog_note["u_reflect"].value = 1.0
                    vao_note.render(moderngl.TRIANGLE_STRIP, instances=n_vis)

                    # --- PASS 2B: Active Vertical Impact Flare Beams ---
                    if beam_rows:
                        beam_np = np.stack(beam_rows, axis=0)
                        note_inst_buf.write(beam_np.tobytes())
                        vao_beam.render(moderngl.TRIANGLE_STRIP, instances=len(beam_rows))
                        note_inst_buf.write(note_data.tobytes())

                    # --- PASS 2C: SDF Bevelled Neon-Glass Note Capsules ---
                    ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
                    prog_note["u_reflect"].value = 0.0
                    vao_note.render(moderngl.TRIANGLE_STRIP, instances=n_vis)

                # --- PASS 3: Additive GPU Ember/Spark Particles ---
                alive_idx = np.flatnonzero(p_life > 0.0)
                if len(alive_idx) > 0:
                    part_data = np.zeros((len(alive_idx), 8), dtype=np.float32)
                    part_data[:, 0:2] = p_pos[alive_idx]
                    part_data[:, 2] = p_size[alive_idx]
                    part_data[:, 3] = np.clip(p_life[alive_idx] / p_max_life[alive_idx], 0.0, 1.0)
                    part_data[:, 4:7] = p_col[alive_idx]
                    part_data[:, 7] = p_hdr[alive_idx]
                    part_inst_buf.write(part_data.tobytes())
                    ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE)
                    vao_part.render(moderngl.TRIANGLE_STRIP, instances=len(alive_idx))

                # --- PASS 4: 4-Level Dual Kawase HDR Bloom Pyramid ---
                ctx.disable(moderngl.BLEND)
                src_tex = scene_tex
                for lvl, (bfbo, (bw, bh)) in enumerate(zip(bloom_fbos, bloom_sizes, strict=True)):
                    bfbo.use()
                    src_tex.use(0)
                    prog_down["u_tex"].value = 0
                    prog_down["u_halfpixel"].value = (0.5 / float(bw), 0.5 / float(bh))
                    prog_down["u_offset"].value = preset.bloom_spread * (1.0 + 0.15 * lvl)
                    prog_down["u_thresh"].value = 0.24 if lvl == 0 else 0.0
                    vao_down.render(moderngl.TRIANGLE_STRIP)
                    src_tex = bloom_texs[lvl]
                for lvl in range(len(bloom_fbos) - 2, -1, -1):
                    bloom_fbos[lvl].use()
                    bloom_texs[lvl + 1].use(0)
                    bw, bh = bloom_sizes[lvl]
                    prog_up["u_tex"].value = 0
                    prog_up["u_halfpixel"].value = (0.5 / float(bw), 0.5 / float(bh))
                    prog_up["u_offset"].value = preset.bloom_spread * 1.15
                    vao_up.render(moderngl.TRIANGLE_STRIP)

                # --- PASS 5: Sculpted 3D 88-Key Keyboard + ±2.5-Key Additive LED Spill ---
                fbo_scene.use()
                key_data = key_arr_static.copy()
                # Compute inverse-distance additive LED spill from glowing keys.
                glow_pitches = np.flatnonzero(key_afterglow > 0.04)
                for ki, m in enumerate(ordered_midis):
                    act_val = float(key_afterglow[m])
                    spill_rgb = key_glow_col[m] * act_val
                    spill_amt = 0.0
                    if len(glow_pitches) > 0:
                        dists = np.abs(glow_pitches - m)
                        near = glow_pitches[dists <= 4]
                        if len(near) > 0:
                            w = key_afterglow[near] / (1.0 + 0.65 * np.abs(near - m))
                            tot_w = float(np.sum(w))
                            if act_val < 0.05 and tot_w > 0.0:
                                spill_rgb = np.sum(key_glow_col[near] * w[:, None], axis=0) / tot_w
                            spill_amt = min(1.0, tot_w * 0.65)
                    key_data[ki, 4:7] = spill_rgb
                    key_data[ki, 7] = act_val
                    key_data[ki, 9] = float(key_vel_mem[m])
                    key_data[ki, 10] = spill_amt
                key_inst_buf.write(key_data.tobytes())
                vao_key.render(moderngl.TRIANGLE_STRIP, instances=88)

                # --- PASS 6: ACES Filmic Tonemap + Blue-Noise Dither + Editorial HUD ---
                fbo_out.use()
                scene_tex.use(0)
                bloom_texs[0].use(1)
                hud_tex.use(2)
                # Keep full HUD opacity on intro (0–3.5s), outro (last 3.5s), and poster; else subtle 42%.
                is_poster = f_idx == poster_frame
                if is_poster or t <= 3.2 or t >= duration_sec - 3.2:
                    hud_alpha = 1.0
                elif t <= 4.5:
                    hud_alpha = 1.0 - 0.58 * ((t - 3.2) / 1.3)
                else:
                    hud_alpha = 0.42
                prog_comp["u_hud_alpha"].value = hud_alpha
                prog_comp["u_progress"].value = t / duration_sec
                prog_comp["u_pedal"].value = ped_v
                vao_comp.render(moderngl.TRIANGLE_STRIP)

                raw_bytes = fbo_out.read(components=4, alignment=1)
                # OpenGL origin is bottom-left; flip rows cleanly for FFmpeg & Pillow.
                frame_rgba = np.frombuffer(raw_bytes, dtype=np.uint8).reshape((height, width, 4))[
                    ::-1
                ]
                proc.stdin.write(np.ascontiguousarray(frame_rgba).tobytes())

                if is_poster and not poster_saved:
                    poster_saved = True
                    img_post = Image.fromarray(frame_rgba[:, :, :3], "RGB")
                    if poster_path is not None:
                        Path(poster_path).parent.mkdir(parents=True, exist_ok=True)
                        img_post.save(str(poster_path), optimize=True)
                    if preview_frame_path is not None:
                        Path(preview_frame_path).parent.mkdir(parents=True, exist_ok=True)
                        img_post.save(str(preview_frame_path), optimize=True)
        finally:
            proc.stdin.close()
        stderr_out = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"FFmpeg video encode failed ({rc}): {stderr_out[-600:]}")

        return {
            "backend": f"moderngl-egl ({gl_renderer})",
            "encoder": encoder_used,
            "preset": preset.name,
            "width": width,
            "height": height,
            "fps": fps,
            "frames": n_frames,
            "duration_sec": round(duration_sec, 2),
            "mp4_bytes": mp4_path.stat().st_size,
            "poster_frame": poster_frame,
        }
    finally:
        ctx.release()
