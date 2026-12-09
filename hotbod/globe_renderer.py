"""
Shared hardware-accelerated (ModernGL) 3D displaced-Earth renderer supporting
both single-globe and synchronized side-by-side dual-globe motion amplification
videos with per-pixel analytic normals, dashed R0 reference circle, live station
markers, and GPU-composited HUD.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import moderngl
import numpy as np
from PIL import Image

from .geo import EARTH_RADIUS_M, build_earth_composite_texture

FONT_SANS = "/usr/share/fonts/noto/NotoSans-Regular.ttf"
FONT_SANS_BOLD = "/usr/share/fonts/noto/NotoSans-Bold.ttf"
FONT_MONO = "/usr/share/fonts/TTF/JetBrainsMonoNerdFont-Regular.ttf"
FONT_MONO_BOLD = "/usr/share/fonts/TTF/JetBrainsMonoNerdFont-Bold.ttf"


def build_uv_sphere(n_lon: int = 320, n_lat: int = 160) -> tuple[np.ndarray, np.ndarray]:
    u_vals = np.linspace(0.0, 1.0, n_lon + 1, dtype=np.float32)
    v_vals = np.linspace(0.0005, 0.9995, n_lat + 1, dtype=np.float32)
    vv, uu = np.meshgrid(v_vals, u_vals, indexing="ij")

    lon = (uu * 2.0 - 1.0) * math.pi
    theta = vv * math.pi
    st = np.sin(theta)
    nx = st * np.cos(lon)
    ny = st * np.sin(lon)
    nz = np.cos(theta)

    verts = np.stack([uu, vv, nx, ny, nz], axis=-1).reshape(-1, 5).astype(np.float32)

    r = np.arange(n_lat, dtype=np.uint32)
    c = np.arange(n_lon, dtype=np.uint32)
    rr, cc = np.meshgrid(r, c, indexing="ij")
    stride = n_lon + 1
    i00 = rr * stride + cc
    i10 = (rr + 1) * stride + cc
    i01 = rr * stride + (cc + 1)
    i11 = (rr + 1) * stride + (cc + 1)

    tri1 = np.stack([i00, i10, i01], axis=-1)
    tri2 = np.stack([i01, i10, i11], axis=-1)
    indices = np.concatenate([tri1.reshape(-1, 3), tri2.reshape(-1, 3)], axis=0).astype(np.uint32)
    return verts, indices


def perspective(fovy_deg: float, aspect: float, znear: float, zfar: float) -> np.ndarray:
    f = 1.0 / math.tan(math.radians(fovy_deg) * 0.5)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = (zfar + znear) / (znear - zfar)
    m[2, 3] = (2.0 * zfar * znear) / (znear - zfar)
    m[3, 2] = -1.0
    return m


def look_at(eye: np.ndarray, center: np.ndarray, up: np.ndarray) -> np.ndarray:
    f = center - eye
    f = f / np.linalg.norm(f)
    s = np.cross(f, up)
    s = s / np.linalg.norm(s)
    u = np.cross(s, f)
    m = np.eye(4, dtype=np.float32)
    m[0, :3] = s
    m[1, :3] = u
    m[2, :3] = -f
    m[0, 3] = -np.dot(s, eye)
    m[1, 3] = -np.dot(u, eye)
    m[2, 3] = np.dot(f, eye)
    return m


def build_reference_ring(eye: np.ndarray, n_seg: int = 256, half_w: float = 0.0052) -> np.ndarray:
    d = float(np.linalg.norm(eye))
    n = eye / d
    center = n * (1.0 / d)
    radius = math.sqrt(max(1.0 - 1.0 / (d * d), 1e-6))

    up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    if abs(float(np.dot(n, up))) > 0.98:
        up = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    u = np.cross(up, n)
    u /= np.linalg.norm(u)
    v = np.cross(n, u)

    angs = np.linspace(0.0, 2.0 * math.pi, n_seg + 1, dtype=np.float32)
    radial = np.cos(angs)[:, None] * u[None, :] + np.sin(angs)[:, None] * v[None, :]
    p_in = center[None, :] + (radius - half_w) * radial
    p_out = center[None, :] + (radius + half_w) * radial

    out = np.empty((2 * (n_seg + 1), 5), dtype=np.float32)
    out[0::2, :3] = p_in
    out[0::2, 3] = angs
    out[0::2, 4] = -1.0
    out[1::2, :3] = p_out
    out[1::2, 3] = angs
    out[1::2, 4] = 1.0
    return out


BG_VERT = """
#version 330 core
in vec2 in_pos;
out vec2 v_uv;
void main() {
    v_uv = in_pos * 0.5 + 0.5;
    gl_Position = vec4(in_pos, 0.9999, 1.0);
}
"""

BG_FRAG = """
#version 330 core
in vec2 v_uv;
uniform float u_aspect;
uniform int u_dual;
out vec4 f_color;

float hash21(vec2 p) {
    p = fract(p * vec2(234.34, 435.345));
    p += dot(p, p + 34.23);
    return fract(p.x * p.y);
}

void main() {
    vec2 ndc = v_uv * 2.0 - 1.0;
    vec3 col = vec3(0.009, 0.014, 0.025);
    if (u_dual == 1) {
        vec2 d1 = (ndc - vec2(-0.50, 0.02)) * vec2(u_aspect, 1.0);
        vec2 d2 = (ndc - vec2( 0.50, 0.02)) * vec2(u_aspect, 1.0);
        col += vec3(0.026, 0.068, 0.125) * exp(-dot(d1, d1) * 4.5);
        col += vec3(0.048, 0.052, 0.115) * exp(-dot(d2, d2) * 4.5);
    } else {
        vec2 d = (ndc - vec2(0.0, 0.04)) * vec2(u_aspect, 1.0);
        col += vec3(0.032, 0.080, 0.140) * exp(-dot(d, d) * 3.8);
    }

    vec2 cell = floor(v_uv * vec2(480.0, 270.0));
    float h = hash21(cell);
    if (h > 0.9945) {
        vec2 f = fract(v_uv * vec2(480.0, 270.0)) - 0.5;
        float star = smoothstep(0.35, 0.0, length(f)) * ((h - 0.9945) / 0.0055);
        col += vec3(0.65, 0.78, 0.95) * star * 0.42;
    }
    f_color = vec4(col, 1.0);
}
"""

EARTH_VERT = """
#version 330 core
in vec2 in_uv;
in vec3 in_normal;

uniform sampler2D u_disp_tex;
uniform mat4 u_mvp;
uniform float u_amp_per_m;
uniform float u_max_h;

out vec2 v_uv;
out vec3 v_unit_n;
out vec3 v_world_pos;

float soft_h(float disp_m) {
    float raw = disp_m * u_amp_per_m;
    return u_max_h * tanh(raw / max(u_max_h, 1e-4));
}

void main() {
    float disp_m = texture(u_disp_tex, in_uv).r;
    float h = soft_h(disp_m);
    vec3 pos = in_normal * (1.0 + h);
    v_uv = in_uv;
    v_unit_n = in_normal;
    v_world_pos = pos;
    gl_Position = u_mvp * vec4(pos, 1.0);
}
"""

EARTH_FRAG = """
#version 330 core
in vec2 v_uv;
in vec3 v_unit_n;
in vec3 v_world_pos;

uniform sampler2D u_disp_tex;
uniform sampler2D u_earth_tex;
uniform vec2 u_disp_texel;
uniform float u_amp_per_m;
uniform float u_max_h;
uniform float u_color_scale;
uniform vec3 u_cam_pos;
uniform vec3 u_light_dir;
uniform vec3 u_rim_dir;
uniform vec3 u_marker_xyz;
uniform float u_marker_mode;   // 0=off, 1=moon sub-point, 2=epicenter pulse
uniform float u_elapsed_s;
uniform int u_palette;         // 0=amber/cyan, 1=magenta/teal (anomaly)

out vec4 f_color;

float soft_h(float disp_m) {
    float raw = disp_m * u_amp_per_m;
    return u_max_h * tanh(raw / max(u_max_h, 1e-4));
}

void main() {
    vec3 n_hat = normalize(v_unit_n);
    vec4 earth = texture(u_earth_tex, v_uv);
    float relief = earth.r;
    float land = earth.g;
    float coast = earth.b;
    float grat = earth.a;

    float disp_c = texture(u_disp_tex, v_uv).r;
    float h_c = soft_h(disp_c);

    float du = u_disp_texel.x;
    float dv = u_disp_texel.y;
    float h_u1 = soft_h(texture(u_disp_tex, v_uv + vec2(du, 0.0)).r);
    float h_u0 = soft_h(texture(u_disp_tex, v_uv - vec2(du, 0.0)).r);
    float h_v1 = soft_h(texture(u_disp_tex, vec2(v_uv.x, clamp(v_uv.y + dv, 0.002, 0.998))).r);
    float h_v0 = soft_h(texture(u_disp_tex, vec2(v_uv.x, clamp(v_uv.y - dv, 0.002, 0.998))).r);

    float dh_dphi = (h_u1 - h_u0) / (2.0 * du * 6.2831853);
    float dh_dtheta = (h_v1 - h_v0) / (2.0 * dv * 3.14159265);

    float sin_th = sqrt(max(1.0 - n_hat.z * n_hat.z, 1e-6));
    vec3 e_phi = normalize(vec3(-n_hat.y, n_hat.x, 0.00001));
    vec3 e_theta = cross(e_phi, n_hat);

    float inv_r = 1.25 / max(1.0 + h_c, 0.5);
    float polar_fade = smoothstep(0.03, 0.14, sin_th);
    vec3 N = normalize(
        n_hat
        - (dh_dtheta * inv_r) * e_theta
        - (dh_dphi * inv_r / max(sin_th, 0.10)) * polar_fade * e_phi
    );

    // Terrain micro-bump
    float r_u1 = texture(u_earth_tex, v_uv + vec2(1.0/2048.0, 0.0)).r;
    float r_u0 = texture(u_earth_tex, v_uv - vec2(1.0/2048.0, 0.0)).r;
    float r_v1 = texture(u_earth_tex, v_uv + vec2(0.0, 1.0/1024.0)).r;
    float r_v0 = texture(u_earth_tex, v_uv - vec2(0.0, 1.0/1024.0)).r;
    N = normalize(N - (r_u1 - r_u0) * 0.48 * e_phi - (r_v1 - r_v0) * 0.48 * e_theta);

    vec3 ocean_col = mix(vec3(0.018, 0.048, 0.098), vec3(0.050, 0.112, 0.192), smoothstep(0.24, 0.54, relief));
    vec3 land_col  = mix(vec3(0.088, 0.102, 0.126), vec3(0.235, 0.248, 0.268), smoothstep(0.48, 0.90, relief));
    vec3 albedo = mix(ocean_col, land_col, land);

    float s = disp_c / max(u_color_scale, 1e-9);
    float mag = clamp(abs(s), 0.0, 1.8);
    float blend_w = smoothstep(0.06, 1.05, mag);

    vec3 up_col, dn_col;
    if (u_palette == 1) {
        // Anomaly palette: hot coral-magenta (+excess/soft) vs cool electric-mint/cyan (-deficit/stiff)
        up_col = mix(vec3(0.92, 0.20, 0.48), vec3(1.00, 0.62, 0.34), smoothstep(0.35, 1.40, mag));
        dn_col = mix(vec3(0.04, 0.56, 0.88), vec3(0.24, 0.96, 0.86), smoothstep(0.35, 1.40, mag));
    } else {
        up_col = mix(vec3(0.92, 0.36, 0.08), vec3(1.00, 0.74, 0.26), smoothstep(0.35, 1.40, mag));
        dn_col = mix(vec3(0.02, 0.42, 0.94), vec3(0.26, 0.88, 1.00), smoothstep(0.35, 1.40, mag));
    }
    vec3 wave_col = (s >= 0.0) ? up_col : dn_col;
    albedo = mix(albedo, wave_col, blend_w * 0.48);

    // Keep bending graticule & crisp coastlines readable over the brightest bulges
    albedo = mix(albedo, vec3(0.36, 0.52, 0.68), grat * 0.26);
    albedo = mix(albedo, vec3(0.84, 0.91, 0.98), coast * 0.72);

    vec3 V = normalize(u_cam_pos - v_world_pos);
    vec3 L = normalize(u_light_dir);
    vec3 L_rim = normalize(u_rim_dir);

    float ndl = max(dot(N, L), 0.0);
    float wrap_diff = max((dot(N, L) + 0.16) / 1.16, 0.0);
    float fill = max(dot(N, normalize(-L + vec3(0.0, 0.0, 0.5))), 0.0) * 0.12;

    vec3 H = normalize(L + V);
    float spec_pow = mix(42.0, 22.0, land);
    float spec_str = mix(0.50, 0.22, land) + blend_w * 0.26;
    float spec = pow(max(dot(N, H), 0.0), spec_pow) * spec_str * smoothstep(0.0, 0.16, ndl);

    vec3 H2 = normalize(L_rim + V);
    float spec2 = pow(max(dot(N, H2), 0.0), 22.0) * 0.24;

    float fresnel = pow(1.0 - max(dot(N, V), 0.0), 3.6);
    vec3 atmo = mix(vec3(0.14, 0.48, 0.92), wave_col, blend_w * 0.55) * fresnel * 0.58;
    vec3 wave_emit = wave_col * (blend_w * blend_w * 0.22);

    vec3 col = albedo * (0.14 + 1.08 * wrap_diff + fill) + vec3(0.96, 0.98, 1.0) * spec + vec3(0.42, 0.78, 1.0) * spec2 + atmo + wave_emit;

    if (u_marker_mode > 0.5) {
        vec3 mdir = normalize(u_marker_xyz);
        float ang = acos(clamp(dot(n_hat, mdir), -1.0, 1.0));
        if (u_marker_mode < 1.5) {
            // Sub-lunar point (gold circle) & anti-lunar point (soft ring)
            float sub_pin = smoothstep(0.028, 0.012, ang);
            float sub_ring = smoothstep(0.010, 0.002, abs(ang - 0.055));
            float anti_ang = acos(clamp(dot(n_hat, -mdir), -1.0, 1.0));
            float anti_ring = smoothstep(0.010, 0.002, abs(anti_ang - 0.048));
            col = mix(col, vec3(1.0, 0.95, 0.65), clamp(sub_pin * 0.9 + sub_ring * 0.85, 0.0, 1.0));
            col = mix(col, vec3(0.95, 0.82, 0.48), anti_ring * 0.55);
        } else if (u_elapsed_s >= 0.0) {
            float pin = smoothstep(0.018, 0.008, ang);
            float ring = smoothstep(0.008, 0.002, abs(ang - 0.032));
            col = mix(col, vec3(1.0, 0.92, 0.55), clamp(pin * 0.95 + ring * 0.85, 0.0, 1.0));
        }
    }

    col = col / (col + vec3(0.85));
    col = pow(max(col, vec3(0.0)), vec3(1.0 / 2.05));
    f_color = vec4(col, 1.0);
}
"""

RING_VERT = """
#version 330 core
in vec3 in_pos;
in float in_ang;
in float in_side;
uniform mat4 u_mvp;
out float v_ang;
out float v_side;
void main() {
    v_ang = in_ang;
    v_side = in_side;
    gl_Position = u_mvp * vec4(in_pos, 1.0);
}
"""

RING_FRAG = """
#version 330 core
in float v_ang;
in float v_side;
out vec4 f_color;
void main() {
    float edge = 1.0 - smoothstep(0.45, 1.0, abs(v_side));
    float dash = smoothstep(-0.20, 0.20, sin(v_ang * 72.0));
    float alpha = edge * mix(0.06, 0.58, dash);
    f_color = vec4(0.70, 0.86, 1.0, alpha);
}
"""

STA_VERT = """
#version 330 core
in vec3 in_pos;
in float in_disp;
uniform mat4 u_mvp;
uniform float u_color_scale;
out float v_s;
void main() {
    v_s = in_disp / max(u_color_scale, 1e-9);
    gl_Position = u_mvp * vec4(in_pos, 1.0);
    float mag = clamp(abs(v_s), 0.0, 1.5);
    gl_PointSize = 3.5 + 3.5 * smoothstep(0.15, 1.1, mag);
}
"""

STA_FRAG = """
#version 330 core
in float v_s;
uniform int u_palette;
out vec4 f_color;
void main() {
    vec2 p = gl_PointCoord * 2.0 - 1.0;
    float r = length(p);
    if (r > 1.0) discard;
    float core = smoothstep(1.0, 0.25, r);
    float mag = clamp(abs(v_s), 0.0, 1.5);
    vec3 idle = vec3(0.74, 0.82, 0.90);
    vec3 pos_c = (u_palette == 1) ? vec3(1.0, 0.58, 0.72) : vec3(1.0, 0.88, 0.45);
    vec3 neg_c = (u_palette == 1) ? vec3(0.32, 0.98, 0.88) : vec3(0.38, 0.95, 1.0);
    vec3 active = (v_s >= 0.0) ? pos_c : neg_c;
    vec3 col = mix(idle, active, smoothstep(0.10, 0.70, mag));
    float alpha = core * mix(0.55, 0.98, smoothstep(0.10, 0.70, mag));
    f_color = vec4(col, alpha);
}
"""

HUD_VERT = """
#version 330 core
in vec2 in_pos;
out vec2 v_uv;
void main() {
    v_uv = vec2(in_pos.x * 0.5 + 0.5, 0.5 - in_pos.y * 0.5);
    gl_Position = vec4(in_pos, 0.0, 1.0);
}
"""

HUD_FRAG = """
#version 330 core
in vec2 v_uv;
uniform sampler2D u_hud_tex;
out vec4 f_color;
void main() {
    f_color = texture(u_hud_tex, v_uv);
}
"""


@dataclass
class GlobePassSpec:
    viewport: tuple[int, int, int, int]   # (x, y, w, h)
    grid_m: np.ndarray                    # (G_LAT, G_LON) float32 meters
    amp_factor: float                     # amplification multiplier
    max_h: float                          # smooth tanh ceiling in R_E
    color_scale_m: float                  # meters for full color saturation
    cam_lon: float
    cam_lat: float
    cam_dist: float = 4.60
    y_shift_ndc: float = -0.04
    palette: int = 0
    marker_xyz: tuple[float, float, float] = (1.0, 0.0, 0.0)
    marker_mode: float = 0.0
    elapsed_s: float = 0.0
    sta_xyz: np.ndarray | None = None     # (N, 3) float32
    sta_lon: np.ndarray | None = None     # (N,)
    sta_lat: np.ndarray | None = None     # (N,)
    sta_val_m: np.ndarray | None = None   # (N,) float32


class GlobeRenderer:
    """Reusable hardware-accelerated ModernGL renderer for single or dual displaced globes."""

    def __init__(self, width: int = 1920, height: int = 1080, g_lon: int = 360, g_lat: int = 180, dual: bool = False) -> None:
        self.W = width
        self.H = height
        self.g_lon = g_lon
        self.g_lat = g_lat

        self.ctx = moderngl.create_standalone_context(backend="egl")
        self.ctx.enable(moderngl.DEPTH_TEST | moderngl.BLEND | moderngl.PROGRAM_POINT_SIZE)
        self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA

        color_ms = self.ctx.renderbuffer((width, height), components=4, samples=4)
        depth_ms = self.ctx.depth_renderbuffer((width, height), samples=4)
        self.fbo_ms = self.ctx.framebuffer(color_attachments=[color_ms], depth_attachment=depth_ms)

        color_res = self.ctx.texture((width, height), 4)
        self.fbo_res = self.ctx.framebuffer(color_attachments=[color_res])

        self.bg_prog = self.ctx.program(vertex_shader=BG_VERT, fragment_shader=BG_FRAG)
        self.earth_prog = self.ctx.program(vertex_shader=EARTH_VERT, fragment_shader=EARTH_FRAG)
        self.ring_prog = self.ctx.program(vertex_shader=RING_VERT, fragment_shader=RING_FRAG)
        self.sta_prog = self.ctx.program(vertex_shader=STA_VERT, fragment_shader=STA_FRAG)
        self.hud_prog = self.ctx.program(vertex_shader=HUD_VERT, fragment_shader=HUD_FRAG)

        quad = np.array([-1, -1, 1, -1, -1, 1, -1, 1, 1, -1, 1, 1], dtype=np.float32)
        quad_vbo = self.ctx.buffer(quad.tobytes())
        self.bg_vao = self.ctx.vertex_array(self.bg_prog, [(quad_vbo, "2f", "in_pos")])
        self.hud_vao = self.ctx.vertex_array(self.hud_prog, [(quad_vbo, "2f", "in_pos")])

        verts, indices = build_uv_sphere(320, 160)
        self.earth_vao = self.ctx.vertex_array(
            self.earth_prog,
            [(self.ctx.buffer(verts.tobytes()), "2f 3f", "in_uv", "in_normal")],
            self.ctx.buffer(indices.tobytes()),
        )

        earth_img = build_earth_composite_texture()
        self.earth_tex = self.ctx.texture(earth_img.size, 4, earth_img.tobytes())
        self.earth_tex.build_mipmaps()
        self.earth_tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        self.earth_tex.repeat_x = True
        self.earth_tex.repeat_y = False

        self.disp_tex = self.ctx.texture((g_lon, g_lat), 1, dtype="f4")
        self.disp_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.disp_tex.repeat_x = True
        self.disp_tex.repeat_y = False

        self.ring_vbo = self.ctx.buffer(reserve=2 * 257 * 5 * 4)
        self.ring_vao = self.ctx.vertex_array(self.ring_prog, [(self.ring_vbo, "3f 1f 1f", "in_pos", "in_ang", "in_side")])

        self.sta_vbo = self.ctx.buffer(reserve=4096 * 4 * 4)
        self.sta_vao = self.ctx.vertex_array(self.sta_prog, [(self.sta_vbo, "3f 1f", "in_pos", "in_disp")])

        self.hud_tex: moderngl.Texture | None = None

        self.bg_prog["u_aspect"].value = width / height
        self.bg_prog["u_dual"].value = 1 if dual else 0
        self.earth_prog["u_disp_tex"].value = 0
        self.earth_prog["u_earth_tex"].value = 1
        self.earth_prog["u_disp_texel"].value = (1.0 / g_lon, 1.0 / g_lat)
        self.hud_prog["u_hud_tex"].value = 2

    def set_static_hud(self, hud_rgba: Image.Image) -> None:
        if self.hud_tex is not None:
            self.hud_tex.release()
        self.hud_tex = self.ctx.texture(hud_rgba.size, 4, hud_rgba.tobytes())
        self.hud_tex.filter = (moderngl.NEAREST, moderngl.NEAREST)

    def render_frame(self, passes: list[GlobePassSpec]) -> np.ndarray:
        self.fbo_ms.use()
        self.ctx.viewport = (0, 0, self.W, self.H)
        self.ctx.clear(0.0, 0.0, 0.0, 1.0)

        # 1. Fullscreen deep-space backdrop
        self.ctx.disable(moderngl.DEPTH_TEST)
        self.bg_vao.render(moderngl.TRIANGLES)

        # 2. Render each globe viewport
        for p in passes:
            vx, vy, vw, vh = p.viewport
            self.ctx.viewport = (vx, vy, vw, vh)

            self.disp_tex.write(np.ascontiguousarray(p.grid_m, dtype=np.float32).tobytes())
            amp_per_m = p.amp_factor / EARTH_RADIUS_M

            lon_r, lat_r = math.radians(p.cam_lon), math.radians(p.cam_lat)
            eye = np.array([
                p.cam_dist * math.cos(lat_r) * math.cos(lon_r),
                p.cam_dist * math.cos(lat_r) * math.sin(lon_r),
                p.cam_dist * math.sin(lat_r),
            ], dtype=np.float32)

            proj = perspective(34.0, vw / vh, 0.1, 20.0)
            proj[1, 2] += p.y_shift_ndc
            view = look_at(eye, np.zeros(3, dtype=np.float32), np.array([0.0, 0.0, 1.0], dtype=np.float32))
            mvp = proj @ view
            mvp_bytes = mvp.T.astype(np.float32).tobytes()

            cam_fwd = -eye / np.linalg.norm(eye)
            cam_right = np.cross(cam_fwd, np.array([0.0, 0.0, 1.0], dtype=np.float32))
            cam_right /= np.linalg.norm(cam_right)
            cam_up = np.cross(cam_right, cam_fwd)
            light_dir = -cam_fwd * 0.42 + cam_right * 0.80 + cam_up * 0.40
            light_dir /= np.linalg.norm(light_dir)
            rim_dir = cam_fwd * 0.28 - cam_right * 0.85 - cam_up * 0.35
            rim_dir /= np.linalg.norm(rim_dir)

            # Displaced Earth
            self.ctx.enable(moderngl.DEPTH_TEST)
            self.disp_tex.use(0)
            self.earth_tex.use(1)
            self.earth_prog["u_mvp"].write(mvp_bytes)
            self.earth_prog["u_amp_per_m"].value = float(amp_per_m)
            self.earth_prog["u_max_h"].value = float(p.max_h)
            self.earth_prog["u_color_scale"].value = float(p.color_scale_m)
            self.earth_prog["u_cam_pos"].value = tuple(float(x) for x in eye)
            self.earth_prog["u_light_dir"].value = tuple(float(x) for x in light_dir)
            self.earth_prog["u_rim_dir"].value = tuple(float(x) for x in rim_dir)
            self.earth_prog["u_marker_xyz"].value = tuple(float(x) for x in p.marker_xyz)
            self.earth_prog["u_marker_mode"].value = float(p.marker_mode)
            self.earth_prog["u_elapsed_s"].value = float(p.elapsed_s)
            self.earth_prog["u_palette"].value = int(p.palette)
            self.earth_vao.render(moderngl.TRIANGLES)

            # Stations riding on the displaced crust
            if p.sta_xyz is not None and p.sta_lon is not None and p.sta_lat is not None and p.sta_val_m is not None:
                n_sta = len(p.sta_xyz)
                su = np.clip(((p.sta_lon + 180.0) / 360.0) * (self.g_lon - 1), 0, self.g_lon - 1).astype(int)
                sv = np.clip(((90.0 - p.sta_lat) / 180.0) * (self.g_lat - 1), 0, self.g_lat - 1).astype(int)
                sta_h = p.max_h * np.tanh((p.grid_m[sv, su] * amp_per_m) / max(p.max_h, 1e-4))
                sta_pos = p.sta_xyz * (1.006 + sta_h)[:, None]
                buf = np.concatenate([sta_pos.astype(np.float32), p.sta_val_m[:, None].astype(np.float32)], axis=-1)
                self.sta_vbo.write(buf.tobytes())
                self.sta_prog["u_mvp"].write(mvp_bytes)
                self.sta_prog["u_color_scale"].value = float(p.color_scale_m)
                self.sta_prog["u_palette"].value = int(p.palette)
                self.sta_vao.render(moderngl.POINTS, vertices=n_sta)

            # Undeformed R0 reference ribbon
            self.ctx.disable(moderngl.DEPTH_TEST)
            self.ring_vbo.write(build_reference_ring(eye).tobytes())
            self.ring_prog["u_mvp"].write(mvp_bytes)
            self.ring_vao.render(moderngl.TRIANGLE_STRIP)

        # 3. Fullscreen static HUD on GPU
        if self.hud_tex is not None:
            self.ctx.viewport = (0, 0, self.W, self.H)
            self.ctx.disable(moderngl.DEPTH_TEST)
            self.hud_tex.use(2)
            self.hud_vao.render(moderngl.TRIANGLES)

        self.ctx.copy_framebuffer(self.fbo_res, self.fbo_ms)
        raw = self.fbo_res.read(components=3, alignment=1)
        return np.frombuffer(raw, dtype=np.uint8).reshape(self.H, self.W, 3)[::-1].copy()
