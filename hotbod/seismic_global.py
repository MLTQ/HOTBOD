#!/usr/bin/env python3
"""
HOTBOD Module 0: Global Motion-Amplified Earth (Earthquake Ringing).

Pulls ~300 global EarthScope LHZ broadband stations for a major earthquake,
calibrates counts -> physical vertical displacement (m), solves weighted
biharmonic-regularized spherical harmonics (L=24), and renders a 1080p 60fps
3D motion-amplified wobbling Earth video.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import pymseed
import requests
from PIL import Image, ImageDraw, ImageFont

from .geo import DATA_DIR, OUTPUT_DIR, cached_sh_grid_basis, real_sh_matrix, unit_xyz
from .globe_renderer import (
    FONT_MONO,
    FONT_MONO_BOLD,
    FONT_SANS,
    FONT_SANS_BOLD,
    GlobePassSpec,
    GlobeRenderer,
)
from .seismic_tomo import cosine_bandpass_integrate, parse_utc

DEFAULT_EVENT = {
    "id": "us6000qw60",
    "name": "2025 Kamchatka Peninsula",
    "magnitude": 8.8,
    "lat": 52.49,
    "lon": 160.24,
    "origin_utc": "2025-07-29T23:24:52Z",
}

GLOBAL_NETS = {
    "IU", "II", "GE", "G", "IC", "AU", "GT", "CU", "NZ", "MN", "DK", "NO",
    "C", "C1", "AF", "TW", "JP", "KR", "KZ", "AI", "BL", "BX", "CA", "CH",
    "CZ", "EC", "FR", "GR", "HT", "HV", "IV", "KO", "MX", "NL", "OE", "PL",
    "PM", "PR", "RO", "SJ", "SL", "TH", "TR", "WM", "CN", "US",
}

CACHE_DIR = DATA_DIR / "global_quake"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def fetch_and_solve_global(event: dict[str, Any], duration_min: float = 150.0, l_max: int = 24) -> dict[str, Any]:
    solved = CACHE_DIR / f"{event['id']}_L{l_max}.npz"
    if solved.exists():
        return dict(np.load(solved))

    origin_t = parse_utc(event["origin_utc"])
    trim_s = 180.0
    t_fetch_0 = origin_t - 4.0 * 60.0 - trim_s
    t_fetch_1 = t_fetch_0 + duration_min * 60.0 + 2.0 * trim_s
    fmt = lambda ts: dt.datetime.fromtimestamp(ts, tz=dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    s0, s1 = fmt(t_fetch_0), fmt(t_fetch_1)

    meta_p = CACHE_DIR / f"{event['id']}_stations.txt"
    if not meta_p.exists():
        r = requests.get(
            "https://service.earthscope.org/fdsnws/station/1/query",
            params={"channel": "LHZ", "starttime": s0, "endtime": s1, "level": "channel", "format": "text"},
            timeout=60,
        )
        r.raise_for_status()
        meta_p.write_text(r.text, encoding="utf-8")

    loc_rank = {"00": 0, "": 1, "--": 1, "10": 2, "01": 3}
    best: dict[tuple[str, str], tuple[int, dict[str, Any]]] = {}
    for line in meta_p.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        p = line.split("|")
        if len(p) < 15:
            continue
        try:
            lat, lon, scale, sr = float(p[4]), float(p[5]), float(p[11]), float(p[14])
            units = p[13].strip().upper()
        except ValueError:
            continue
        if units != "M/S" or not (1e3 < abs(scale) < 1e13) or not (0.9 <= sr <= 1.1):
            continue
        net, sta, loc, cha = p[0].strip(), p[1].strip(), p[2].strip(), p[3].strip()
        rank = loc_rank.get(loc, 10)
        rec = {"net": net, "sta": sta, "loc": loc if loc else "--", "cha": cha, "lat": lat, "lon": lon, "scale": scale}
        if (net, sta) not in best or rank < best[(net, sta)][0]:
            best[(net, sta)] = (rank, rec)

    all_s = [v[1] for v in best.values()]
    pri = sorted([s for s in all_s if s["net"] in GLOBAL_NETS], key=lambda s: (s["net"], s["sta"]))
    reg = sorted([s for s in all_s if s["net"] not in GLOBAL_NETS], key=lambda s: (s["net"], s["sta"]))
    sel, sel_xyz = [], []
    for group, deg, cap in [(pri, 0.6, 480), (reg, 2.0, 620)]:
        cl = math.cos(math.radians(deg))
        for s in group:
            if len(sel) >= cap:
                break
            v = unit_xyz(s["lat"], s["lon"])
            if sel_xyz and float(np.max(np.dot(np.asarray(sel_xyz), v))) > cl:
                continue
            sel.append(s)
            sel_xyz.append(v)

    traces: dict[tuple[str, str], list[tuple[float, float, np.ndarray]]] = {}
    for b in range(0, len(sel), 90):
        chunk = sel[b : b + 90]
        cp = CACHE_DIR / f"{event['id']}_b{b:04d}.mseed"
        if not cp.exists():
            body = "\n".join(f"{s['net']} {s['sta']} {s['loc']} {s['cha']} {s0} {s1}" for s in chunk) + "\n"
            r = requests.post("https://service.earthscope.org/fdsnws/dataselect/1/query", data=body.encode(), headers={"Content-Type": "text/plain"}, timeout=120)
            cp.write_bytes(b"" if r.status_code == 204 else r.content)
        raw = cp.read_bytes()
        if not raw:
            continue
        for tid in pymseed.MS3TraceList.from_buffer(raw, unpack_data=True):
            parts = tid.sourceid.split(":")[-1].split("_")
            if len(parts) >= 2:
                segs = traces.setdefault((parts[0], parts[1]), [])
                for seg in tid:
                    if seg.samplecnt > 0 and seg.samprate > 0:
                        segs.append((float(seg.starttime_seconds), float(seg.samprate), np.array(seg.np_datasamples, dtype=np.float64, copy=True)))

    n_full = int(round(t_fetch_1 - t_fetch_0))
    grid_t = t_fetch_0 + np.arange(n_full, dtype=np.float64)
    edge = np.ones(n_full, dtype=np.float64)
    w = 0.5 * (1.0 - np.cos(np.pi * np.arange(150) / 150))
    edge[:150] = w
    edge[-150:] = w[::-1]

    meta_ok, vels = [], []
    for s in sel:
        segs = traces.get((s["net"], s["sta"]))
        if not segs:
            continue
        segs.sort(key=lambda x: x[0])
        buf = np.full(n_full, np.nan, dtype=np.float64)
        for st_s, sr, data in segs:
            seg_t = st_s + np.arange(len(data), dtype=np.float64) / sr
            i0 = max(0, int(math.ceil(seg_t[0] - t_fetch_0)))
            i1 = min(n_full, int(math.floor(seg_t[-1] - t_fetch_0)) + 1)
            if i1 > i0:
                buf[i0:i1] = np.interp(grid_t[i0:i1], seg_t, data)
        valid = np.isfinite(buf)
        if float(np.mean(valid)) < 0.94:
            continue
        if not np.all(valid):
            idx = np.arange(n_full)
            buf = np.interp(idx, idx[valid], buf[valid])
        if np.std(buf) < 1e-3:
            continue
        buf = buf - np.median(buf)
        x = np.linspace(-1.0, 1.0, n_full)
        buf = (buf - (np.dot(buf, x) / np.dot(x, x)) * x) * edge
        meta_ok.append(s)
        vels.append(buf / s["scale"])

    disp_full = cosine_bandpass_integrate(np.asarray(vels), 1.0, 0.0025, 0.0035, 0.0150, 0.0195)
    t_trim = int(trim_s)
    disp = disp_full[:, t_trim:-t_trim]
    t_start = t_fetch_0 + trim_s
    o_idx = int(round(origin_t - t_start))

    epi_xyz = unit_xyz(event["lat"], event["lon"])
    lats = np.array([s["lat"] for s in meta_ok])
    lons = np.array([s["lon"] for s in meta_ok])
    epi_deg = np.degrees(np.arccos(np.clip(unit_xyz(lats, lons) @ epi_xyz, -1.0, 1.0)))
    pre_rms = np.sqrt(np.mean(disp[:, : max(30, o_idx - 20)] ** 2, axis=1))
    peak = np.max(np.abs(disp), axis=1)
    crest = peak / (np.sqrt(np.mean(disp**2, axis=1)) + 1e-12)
    exp_pk = np.array([
        float(np.median(peak[(np.abs(epi_deg - d) <= 22.0) & (pre_rms < 5e-4) & (peak > 1e-4) & (peak < 0.5)]))
        if np.sum((np.abs(epi_deg - d) <= 22.0) & (pre_rms < 5e-4) & (peak > 1e-4) & (peak < 0.5)) >= 5
        else float(np.median(peak))
        for d in epi_deg
    ])
    keep = (pre_rms < 3.5e-4) & (peak > 0.12 * exp_pk) & (peak < 4.5 * exp_pk) & (peak < 0.35) & (crest < 14.0)
    lats, lons, disp = lats[keep], lons[keep], disp[keep]
    codes = np.array([f"{m['net']}.{m['sta']}" for m, k in zip(meta_ok, keep) if k])

    xyz = unit_xyz(lats, lons)
    ang = np.arccos(np.clip(xyz @ xyz.T, -1.0, 1.0))
    weights = 1.0 / np.sum(np.exp(-0.5 * (ang / math.radians(7.0)) ** 2), axis=1)
    weights /= np.mean(weights)
    A, deg = real_sh_matrix(lats, lons, l_max)
    Aw = A * weights[:, None]
    reg_v = 1.5e-3 + 2.0e-6 * ((deg * (deg + 1.0)) ** 2)
    reg_v[0] = 3.75e-4
    coeffs = np.linalg.solve((A.T @ Aw) / len(lats) + np.diag(reg_v), Aw.T / len(lats)) @ disp

    payload = {
        "event_json": json.dumps(event),
        "t_start": np.float64(t_start),
        "origin_t": np.float64(origin_t),
        "l_max": np.int32(l_max),
        "sta_lat": lats.astype(np.float32),
        "sta_lon": lons.astype(np.float32),
        "sta_code": codes,
        "sta_disp": disp.astype(np.float32),
        "coeffs": coeffs.astype(np.float32),
    }
    np.savez_compressed(solved, **payload)
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description="HOTBOD Global Motion-Amplified Earthquake Video")
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--fps", type=int, default=60)
    ap.add_argument("--speedup", type=float, default=150.0)
    ap.add_argument("--amp", type=float, default=220_000_000.0)
    ap.add_argument("--output", type=str, default=str(OUTPUT_DIR / "hotbod_global_quake.mp4"))
    args = ap.parse_args()

    sol = fetch_and_solve_global(DEFAULT_EVENT)
    event = json.loads(str(sol["event_json"]))
    t_start, origin_t, l_max = float(sol["t_start"]), float(sol["origin_t"]), int(sol["l_max"])
    coeffs, sta_disp = sol["coeffs"].astype(np.float32), sol["sta_disp"].astype(np.float32)
    sta_lat, sta_lon = sol["sta_lat"].astype(np.float64), sol["sta_lon"].astype(np.float64)
    sta_xyz = unit_xyz(sta_lat, sta_lon).astype(np.float32)
    epi_xyz = unit_xyz(event["lat"], event["lon"])

    G_LAT, G_LON = 180, 360
    B_grid = cached_sh_grid_basis(G_LAT, G_LON, l_max)
    total_earth_s = min(146.0 * 60.0, float(coeffs.shape[1] - 2))
    n_frames = int(round((total_earth_s / args.speedup) * args.fps))

    renderer = GlobeRenderer(args.width, args.height, G_LON, G_LAT, dual=False)
    hud = Image.new("RGBA", (args.width, args.height), (0, 0, 0, 0))
    d = ImageDraw.Draw(hud)
    d.text((52, 36), "HOTBOD · GLOBAL EARTH MOTION AMPLIFICATION", font=ImageFont.truetype(FONT_SANS_BOLD, 28), fill=(240, 246, 255, 248))
    d.text((52, 72), f"M{event['magnitude']:.1f} {event['name']} · {len(sta_lat)} EarthScope LHZ Stations · ×{args.amp:,.0f} Gain", font=ImageFont.truetype(FONT_SANS, 16), fill=(156, 180, 210, 232))
    renderer.set_static_hud(hud)

    ffmpeg_bin = "/usr/bin/ffmpeg" if Path("/usr/bin/ffmpeg").exists() else "ffmpeg"
    out_mp4 = Path(args.output)
    proc = subprocess.Popen(
        [ffmpeg_bin, "-y", "-loglevel", "error", "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{args.width}x{args.height}", "-r", str(args.fps), "-i", "-",
         "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_mp4)],
        stdin=subprocess.PIPE,
    )
    assert proc.stdin is not None
    for f in range(n_frames):
        u = f / max(n_frames - 1, 1)
        t_rel = u * total_earth_s
        k0 = int(t_rel)
        fr = float(t_rel - k0)
        c_t = coeffs[:, k0] * (1.0 - fr) + coeffs[:, k0 + 1] * fr
        s_t = sta_disp[:, k0] * (1.0 - fr) + sta_disp[:, k0 + 1] * fr
        grid = (B_grid @ c_t).reshape(G_LAT, G_LON).astype(np.float32)
        cam_lon = 154.0 - 358.0 * u
        cam_lat = 36.0 * math.cos(u * math.pi * 1.4)
        rgb = renderer.render_frame([GlobePassSpec(
            viewport=(0, 0, args.width, args.height), grid_m=grid, amp_factor=args.amp, max_h=0.30,
            color_scale_m=0.0026, cam_lon=cam_lon, cam_lat=cam_lat, cam_dist=4.60, y_shift_ndc=-0.04,
            marker_xyz=tuple(float(x) for x in epi_xyz), marker_mode=2.0, elapsed_s=float(t_start + t_rel - origin_t),
            sta_xyz=sta_xyz, sta_lon=sta_lon, sta_lat=sta_lat, sta_val_m=s_t,
        )])
        proc.stdin.write(rgb.tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("FFmpeg failed")
    print(f"Saved {out_mp4}")


if __name__ == "__main__":
    main()
