#!/usr/bin/env python3
"""
HOTBOD Module 1: Solid Earth Body Tide vs. Measured GPS M2+O1 Tidal Residual
("Superglue on a Balloon").

Downloads 5-minute kinematic vertical (Z) GPS time series from the Nevada Geodetic
Laboratory (NGL IGS20/kenv, 2025 full-year archive), extracts the pure lunar M2
(12.4206 h) and O1 (25.8193 h) unmodeled tidal residuals (after NGL's 1D IERS body
tide + FES2014b ocean tide loading models), fits a smooth global spherical harmonic
anomaly field, and renders a synchronized side-by-side dual-globe 1080p 60fps
Motion-Amplified Earth video.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import gzip
import io
import math
import subprocess
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFont

from .geo import (
    DATA_DIR,
    OUTPUT_DIR,
    cached_sh_grid_basis,
    moon_sun_ecef,
    real_sh_matrix,
    solid_earth_body_tide_m,
    unit_xyz,
)
from .globe_renderer import (
    FONT_MONO,
    FONT_MONO_BOLD,
    FONT_SANS,
    FONT_SANS_BOLD,
    GlobePassSpec,
    GlobeRenderer,
)

NGL_HOLDINGS_URL = "https://geodesy.unr.edu/NGLStationPages/DataHoldings.txt"
NGL_KENV_URL = "https://geodesy.unr.edu/gps_timeseries/IGS20/kenv/{sta}/{sta}.{year}.kenv.zip"

J2000_UNIX = dt.datetime(2000, 1, 1, 12, 0, 0, tzinfo=dt.timezone.utc).timestamp()

# Purely lunar & reference tidal periods (hours)
W_M2 = 2.0 * math.pi / (12.4206012 * 3600.0)
W_S2 = 2.0 * math.pi / (12.0000000 * 3600.0)
W_N2 = 2.0 * math.pi / (12.6583475 * 3600.0)
W_O1 = 2.0 * math.pi / (25.8193417 * 3600.0)
W_K1 = 2.0 * math.pi / (23.9344696 * 3600.0)
W_P1 = 2.0 * math.pi / (24.0658902 * 3600.0)
W_SA = 2.0 * math.pi / (365.25 * 86400.0)
W_SSA = 2.0 * math.pi / (182.625 * 86400.0)

CACHE_DIR = DATA_DIR / "ngl_tide"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
SOLVED_PATH = CACHE_DIR / "ngl_2025_m2_o1_residuals.npz"


def select_global_ngl_stations(target_n: int = 190) -> list[dict[str, Any]]:
    holdings_path = CACHE_DIR / "DataHoldings.txt"
    if not holdings_path.exists():
        print("Downloading NGL global GPS station catalog...")
        r = requests.get(NGL_HOLDINGS_URL, timeout=60)
        r.raise_for_status()
        holdings_path.write_text(r.text, encoding="utf-8")

    candidates: list[dict[str, Any]] = []
    for line in holdings_path.read_text(encoding="utf-8").splitlines()[1:]:
        p = line.split()
        if len(p) < 11:
            continue
        sta = p[0]
        try:
            lat = float(p[1])
            lon = float(p[2])
            if lon > 180.0:
                lon -= 360.0
            dtbeg = p[7]
            dtend = p[8]
            numsol = int(p[10])
        except ValueError:
            continue
        # High-uptime stations spanning all of 2025
        if dtbeg <= "2024-06-01" and dtend >= "2026-01-15" and numsol >= 1200:
            candidates.append({"sta": sta, "lat": lat, "lon": lon, "numsol": numsol})

    # Prefer longest-running, most reliable reference stations first
    candidates.sort(key=lambda s: (-s["numsol"], s["sta"]))
    print(f"Eligible high-uptime 2025 NGL GPS stations: {len(candidates)}")

    selected: list[dict[str, Any]] = []
    sel_xyz: list[np.ndarray] = []

    def add_pass(min_deg: float, cap: int) -> None:
        cos_lim = math.cos(math.radians(min_deg))
        for s in candidates:
            if len(selected) >= cap:
                break
            v = unit_xyz(s["lat"], s["lon"])
            if sel_xyz:
                if float(np.max(np.dot(np.asarray(sel_xyz), v))) > cos_lim:
                    continue
            selected.append(s)
            sel_xyz.append(v)

    # First pass: global uniform backbone (~7 deg spacing)
    add_pass(min_deg=7.0, cap=int(target_n * 0.72))
    # Second pass: enrich continents (~3.5 deg spacing)
    add_pass(min_deg=3.5, cap=target_n)
    print(f"Selected {len(selected)} spatially balanced global GPS stations")
    return selected


def fetch_and_fit_station(sta_info: dict[str, Any], year: int = 2025, day_stride: int = 2) -> dict[str, Any] | None:
    """Download 2025 5-min kenv zip (cached) and solve 6-constituent tidal harmonics."""
    sta = sta_info["sta"]
    zip_path = CACHE_DIR / f"{sta}.{year}.kenv.zip"
    try:
        if not zip_path.exists():
            url = NGL_KENV_URL.format(sta=sta, year=year)
            r = requests.get(url, timeout=40)
            if r.status_code != 200 or len(r.content) < 50_000:
                return None
            zip_path.write_bytes(r.content)

        z = zipfile.ZipFile(zip_path)
        members = sorted(z.namelist())[::day_stride]
        if len(members) < 40:
            return None

        ts_list: list[float] = []
        vs_list: list[float] = []
        for m in members:
            raw = gzip.decompress(z.read(m)).decode("ascii", errors="ignore")
            for line in raw.splitlines()[1:]:
                p = line.split()
                if len(p) >= 14:
                    ts_list.append(float(p[1]))
                    vs_list.append(float(p[10]))  # v-ref (meters)

        if len(ts_list) < 15_000:
            return None

        ts = np.asarray(ts_list, dtype=np.float64)
        vs = np.asarray(vs_list, dtype=np.float64)

        # Robust 4.5-sigma MAD despiking (removes storms, antenna jumps, bad epochs)
        med = float(np.median(vs))
        mad = float(np.median(np.abs(vs - med))) * 1.4826 + 1e-6
        ok = np.abs(vs - med) < 4.5 * mad
        if int(np.sum(ok)) < 15_000:
            return None
        ts = ts[ok]
        vs = vs[ok] - med

        # Simultaneous least squares: offset + trend + annual/semiannual + M2, S2, N2, O1, K1, P1
        t_norm = (ts - np.mean(ts)) / (180.0 * 86400.0)
        A = np.column_stack([
            np.ones_like(ts),
            t_norm,
            np.cos(W_SA * ts), np.sin(W_SA * ts),
            np.cos(W_SSA * ts), np.sin(W_SSA * ts),
            np.cos(W_M2 * ts), np.sin(W_M2 * ts),   # indices 6, 7
            np.cos(W_S2 * ts), np.sin(W_S2 * ts),
            np.cos(W_N2 * ts), np.sin(W_N2 * ts),
            np.cos(W_O1 * ts), np.sin(W_O1 * ts),   # indices 12, 13
            np.cos(W_K1 * ts), np.sin(W_K1 * ts),
            np.cos(W_P1 * ts), np.sin(W_P1 * ts),
        ])
        coef, *_ = np.linalg.lstsq(A, vs, rcond=None)
        resid_std = float(np.std(vs - A @ coef))
        # Formal harmonic uncertainty accounting for mild 5-min temporal correlation (~sqrt(3))
        sig_m = resid_std * math.sqrt(6.0 / len(ts))

        m2_c, m2_s = float(coef[6]), float(coef[7])
        o1_c, o1_s = float(coef[12]), float(coef[13])
        m2_amp = math.hypot(m2_c, m2_s)
        o1_amp = math.hypot(o1_c, o1_s)

        # Physical QC: reject broken/corrupted stations
        if sig_m > 0.00045 or m2_amp > 0.006 or o1_amp > 0.006:
            return None

        return {
            "sta": sta,
            "lat": sta_info["lat"],
            "lon": sta_info["lon"],
            "n_epochs": len(ts),
            "sig_m": sig_m,
            "m2_c": m2_c,
            "m2_s": m2_s,
            "o1_c": o1_c,
            "o1_s": o1_s,
        }
    except Exception:
        return None


def solve_global_gps_residuals(target_n: int = 190, l_max: int = 10) -> dict[str, Any]:
    if SOLVED_PATH.exists():
        print(f"Using cached GPS M2+O1 tidal residual solution: {SOLVED_PATH}")
        return dict(np.load(SOLVED_PATH))

    stations = select_global_ngl_stations(target_n=target_n)
    print(f"Downloading & solving 2025 5-min NGL GPS kenv archives across 16 threads...")
    t0 = time.time()
    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        futs = [pool.submit(fetch_and_fit_station, s) for s in stations]
        for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            res = fut.result()
            if res is not None:
                results.append(res)
            if i % 30 == 0 or i == len(stations):
                print(f"  Processed {i}/{len(stations)} stations ({len(results)} clean) in {time.time()-t0:.1f}s", flush=True)

    results.sort(key=lambda r: r["sta"])
    n = len(results)
    if n < 20:
        raise RuntimeError(f"Too few clean GPS stations solved ({n})")

    lats = np.array([r["lat"] for r in results], dtype=np.float64)
    lons = np.array([r["lon"] for r in results], dtype=np.float64)
    sigs = np.array([r["sig_m"] for r in results], dtype=np.float64)
    total_epochs = int(sum(r["n_epochs"] for r in results))

    # Pack 4 static harmonic components [N, 4]
    Y = np.column_stack([
        [r["m2_c"] for r in results],
        [r["m2_s"] for r in results],
        [r["o1_c"] for r in results],
        [r["o1_s"] for r in results],
    ])

    m2_amps_mm = np.hypot(Y[:, 0], Y[:, 1]) * 1000.0
    o1_amps_mm = np.hypot(Y[:, 2], Y[:, 3]) * 1000.0
    print(
        f"Solved {n} global GPS stations ({total_epochs:,} 5-min epochs)! "
        f"M2 residual: median={np.median(m2_amps_mm):.2f} mm, p90={np.percentile(m2_amps_mm, 90):.2f} mm, "
        f"max={np.max(m2_amps_mm):.2f} mm | median formal sig={np.median(sigs)*1000:.2f} mm | "
        f"O1 median={np.median(o1_amps_mm):.2f} mm"
    )

    # Spherical density + precision weights for clean global SH interpolation
    xyz = unit_xyz(lats, lons)
    ang = np.arccos(np.clip(xyz @ xyz.T, -1.0, 1.0))
    sigma_ang = math.radians(11.0)
    density = np.sum(np.exp(-0.5 * (ang / sigma_ang) ** 2), axis=1)
    prec_w = 1.0 / (sigs**2 + (0.00015**2))
    weights = (1.0 / density) * prec_w
    weights /= np.mean(weights)

    A, deg = real_sh_matrix(lats, lons, l_max)
    Aw = A * weights[:, None]
    ata = (A.T @ Aw) / float(n)
    reg = 8.0e-3 + 6.0e-5 * ((deg * (deg + 1.0)) ** 2)
    reg[0] = 2.0e-3

    # Solve 4 harmonic spherical harmonic vectors at once -> shape ((l_max+1)^2, 4)
    sh_4 = np.linalg.solve(ata + np.diag(reg), (Aw.T @ Y) / float(n))

    recon = A @ sh_4
    corr = float(np.corrcoef(Y.ravel(), recon.ravel())[0, 1])
    print(f"Global SH fit (L={l_max}) of M2+O1 GPS tidal residuals: corr={corr:.3f}")

    payload = {
        "l_max": np.int32(l_max),
        "total_epochs": np.int64(total_epochs),
        "sta_code": np.array([r["sta"] for r in results]),
        "sta_lat": lats.astype(np.float32),
        "sta_lon": lons.astype(np.float32),
        "sta_sig_m": sigs.astype(np.float32),
        "sta_harm4": Y.astype(np.float32),
        "sh_harm4": sh_4.astype(np.float32),
    }
    np.savez_compressed(SOLVED_PATH, **payload)
    return payload


def build_dual_hud(
    W: int,
    H: int,
    n_sta: int,
    total_epochs: int,
    amp_tide: float,
    amp_resid: float,
    speedup: float,
    t0_unix: float,
    dur_hours: float,
    tide_curve_cm: np.ndarray,
    resid_curve_mm: np.ndarray,
    ref_label: str,
) -> tuple[Image.Image, dict[str, int]]:
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)

    f_title = ImageFont.truetype(FONT_SANS_BOLD, 28)
    f_sub = ImageFont.truetype(FONT_SANS, 16)
    f_panel = ImageFont.truetype(FONT_SANS_BOLD, 20)
    f_badge = ImageFont.truetype(FONT_MONO_BOLD, 15)
    f_mono_sm = ImageFont.truetype(FONT_MONO, 13)

    # Top-left master title
    d.text((48, 28), "HOTBOD · SOLID EARTH BODY TIDE & RESIDUAL", font=f_title, fill=(240, 246, 255, 248))
    d.text(
        (48, 63),
        f"Lunar/Solar 1D Body Tide vs. Measured M₂+O₁ GPS Residual ({n_sta} Global NGL Stations · {total_epochs/1e6:.1f}M 5-min Epochs)",
        font=f_sub,
        fill=(152, 176, 206, 232),
    )

    # Subtle vertical center divider between the two globes
    d.line([(W // 2, 108), (W // 2, H - 148)], fill=(64, 90, 126, 95), width=1)

    # Left globe header + badge
    lx = 52
    d.text((lx, 106), "1. SOLID EARTH BODY TIDE (1D IERS MODEL)", font=f_panel, fill=(255, 206, 122, 245))
    b1 = f"GAIN ×{amp_tide:,.0f}  (10 cm → {amp_tide*0.1/1000:.0f} km)  ·  ◎ Sub-Lunar Point"
    bb1 = d.textbbox((lx + 12, 139), b1, font=f_badge)
    d.rounded_rectangle([lx, 133, bb1[2] + 14, bb1[3] + 7], radius=5, fill=(20, 32, 48, 210), outline=(255, 185, 86, 175), width=1)
    d.text((lx + 12, 139), b1, font=f_badge, fill=(255, 205, 118, 250))

    # Right globe header + badge
    rx = W // 2 + 44
    d.text((rx, 106), "2. MEASURED M₂+O₁ GPS RESIDUAL (\"SUPERGLUE\" ANOMALY)", font=f_panel, fill=(255, 140, 182, 245))
    b2 = f"GAIN ×{amp_resid:,.0f}  (1 mm → {amp_resid*0.001/1000:.0f} km · {amp_resid/amp_tide:.0f}× MORE GAIN)"
    bb2 = d.textbbox((rx + 12, 139), b2, font=f_badge)
    d.rounded_rectangle([rx, 133, bb2[2] + 14, bb2[3] + 7], radius=5, fill=(32, 20, 42, 210), outline=(245, 105, 165, 180), width=1)
    d.text((rx + 12, 139), b2, font=f_badge, fill=(255, 152, 194, 250))

    # Mini legends below globes
    d.text((lx, H - 156), "┄  Undeformed Earth (R₀ = 6,371 km)   ·   Amber = Outward Bulge (±25 cm)   Cyan = Trough", font=f_mono_sm, fill=(148, 178, 210, 205))
    d.text((rx, H - 156), "Dots = Real NGL GPS Stations   ·   Magenta = +Residual (+1.2 mm)   Teal = -Residual (-1.2 mm)", font=f_mono_sm, fill=(178, 162, 204, 205))

    # Bottom dual-trace timeline panel
    tl_x0, tl_x1 = 52, W - 52
    tl_y0, tl_y1 = H - 118, H - 36
    d.rounded_rectangle([tl_x0 - 12, tl_y0 - 10, tl_x1 + 12, tl_y1 + 14], radius=8, fill=(10, 16, 28, 198), outline=(72, 98, 134, 125), width=1)

    mid_y = (tl_y0 + tl_y1) * 0.50
    tl_w = tl_x1 - tl_x0
    tl_h = tl_y1 - tl_y0
    d.line([(tl_x0, mid_y), (tl_x1, mid_y)], fill=(70, 94, 124, 110), width=1)

    n_pts = len(tide_curve_cm)
    xs = np.linspace(tl_x0, tl_x1, n_pts)
    t_max = max(float(np.max(np.abs(tide_curve_cm))), 1.0)
    r_max = max(float(np.max(np.abs(resid_curve_mm))), 0.1)

    pts_t = [(float(x), float(mid_y - (v / t_max) * (tl_h * 0.42))) for x, v in zip(xs, tide_curve_cm)]
    pts_r = [(float(x), float(mid_y - (v / r_max) * (tl_h * 0.40))) for x, v in zip(xs, resid_curve_mm)]
    d.line(pts_t, fill=(255, 192, 96, 210), width=2)
    d.line(pts_r, fill=(245, 108, 172, 225), width=2)

    # 12-hour tick marks
    for h in range(0, int(dur_hours) + 1, 12):
        mx = tl_x0 + (h / dur_hours) * tl_w
        d.line([(mx, tl_y0 - 2), (mx, tl_y1 + 2)], fill=(120, 148, 184, 85), width=1)
        d.text((mx + 4, tl_y0 - 8), f"+{h:02d}h", font=f_mono_sm, fill=(138, 166, 200, 190))

    d.text((tl_x0, tl_y1 - 2), f"TRACE AT {ref_label}:   ── 1D Body Tide (±{t_max:.0f} cm)   ── Measured M₂+O₁ GPS Residual (±{r_max:.2f} mm)", font=f_mono_sm, fill=(168, 192, 220, 215))

    return img, {"tl_x0": tl_x0, "tl_x1": tl_x1, "tl_y0": tl_y0, "tl_y1": tl_y1}


def render_body_tide_video(args: argparse.Namespace) -> None:
    sol = solve_global_gps_residuals(target_n=args.stations, l_max=args.l_max)
    l_max = int(sol["l_max"])
    sta_lat = sol["sta_lat"].astype(np.float64)
    sta_lon = sol["sta_lon"].astype(np.float64)
    sta_code = sol["sta_code"]
    sta_harm4 = sol["sta_harm4"].astype(np.float64)  # (N, 4)
    sh_harm4 = sol["sh_harm4"].astype(np.float32)    # (n_coef, 4)
    total_epochs = int(sol["total_epochs"])

    G_LAT, G_LON = 180, 360
    B_grid = cached_sh_grid_basis(G_LAT, G_LON, l_max)  # (64800, 121)

    # Precompute the 4 static residual grids (M2_cos, M2_sin, O1_cos, O1_sin)
    # -> per-frame residual grid is just 4 scalar multiplies (<0.2 ms!)
    G_4 = (B_grid @ sh_harm4).reshape(G_LAT, G_LON, 4).astype(np.float32)

    # Precompute unit sphere grid vectors for instant analytical 1D IERS solid Earth tide
    lats_g = np.linspace(90.0 - 90.0 / G_LAT, -90.0 + 90.0 / G_LAT, G_LAT)
    lons_g = np.linspace(-180.0 + 180.0 / G_LON, 180.0 - 180.0 / G_LON, G_LON)
    glat, glon = np.meshgrid(lats_g, lons_g, indexing="ij")
    grid_xyz = unit_xyz(glat, glon)  # (180, 360, 3)

    sta_xyz = unit_xyz(sta_lat, sta_lon).astype(np.float32)

    # Window: 72 hours (3 full days around July 10, 2025 Full Moon Spring Tide!)
    t0_unix = dt.datetime(2025, 7, 10, 0, 0, 0, tzinfo=dt.timezone.utc).timestamp()
    dur_s = args.hours * 3600.0
    total_video_s = dur_s / args.speedup
    n_frames = int(round(total_video_s * args.fps))

    # Pick a clean strong-residual reference station for the bottom waveform strip
    m2_amps = np.hypot(sta_harm4[:, 0], sta_harm4[:, 1])
    ref_idx = int(np.argsort(m2_amps)[int(len(m2_amps) * 0.85)])
    ref_label = f"{sta_code[ref_idx]} ({sta_lat[ref_idx]:+.1f}°, {sta_lon[ref_idx]:+.1f}°)"
    ref_xyz = sta_xyz[ref_idx : ref_idx + 1]

    # Sample reference curves across the 72h window
    t_curve = np.linspace(t0_unix, t0_unix + dur_s, 600)
    tide_curve_cm = np.array([float(solid_earth_body_tide_m(ref_xyz, float(t))[0]) * 100.0 for t in t_curve])
    tj_c = t_curve - J2000_UNIX
    resid_curve_mm = (
        sta_harm4[ref_idx, 0] * np.cos(W_M2 * tj_c)
        + sta_harm4[ref_idx, 1] * np.sin(W_M2 * tj_c)
        + sta_harm4[ref_idx, 2] * np.cos(W_O1 * tj_c)
        + sta_harm4[ref_idx, 3] * np.sin(W_O1 * tj_c)
    ) * 1000.0

    W, H = args.width, args.height
    renderer = GlobeRenderer(width=W, height=H, g_lon=G_LON, g_lat=G_LAT, dual=True)
    hud_img, tl = build_dual_hud(
        W, H, len(sta_xyz), total_epochs,
        args.amp_tide, args.amp_resid, args.speedup,
        t0_unix, args.hours, tide_curve_cm, resid_curve_mm, ref_label,
    )
    renderer.set_static_hud(hud_img)

    f_clock = ImageFont.truetype(FONT_MONO_BOLD, 24)
    f_mono = ImageFont.truetype(FONT_MONO, 15)

    print(
        f"Rendering Dual-Globe Body Tide vs. M2+O1 GPS Residual: "
        f"{args.hours:.0f}h @ {args.speedup:.0f}x -> {total_video_s:.1f}s ({n_frames} frames @ {args.fps} fps)"
    )

    def make_frame(fidx: int) -> np.ndarray:
        u = fidx / max(n_frames - 1, 1)
        t_unix = t0_unix + u * dur_s
        t_j2000 = t_unix - J2000_UNIX

        # Left globe: real-time 1D IERS Solid Earth Body Tide (meters)
        tide_grid = solid_earth_body_tide_m(grid_xyz, t_unix).astype(np.float32)
        moon_dir, _, _, _ = moon_sun_ecef(t_unix)

        # Right globe: real measured NGL GPS M2 + O1 residual field (meters)
        c_m2, s_m2 = math.cos(W_M2 * t_j2000), math.sin(W_M2 * t_j2000)
        c_o1, s_o1 = math.cos(W_O1 * t_j2000), math.sin(W_O1 * t_j2000)
        resid_grid = (
            G_4[:, :, 0] * c_m2
            + G_4[:, :, 1] * s_m2
            + G_4[:, :, 2] * c_o1
            + G_4[:, :, 3] * s_o1
        ).astype(np.float32)
        sta_resid_m = (
            sta_harm4[:, 0] * c_m2
            + sta_harm4[:, 1] * s_m2
            + sta_harm4[:, 2] * c_o1
            + sta_harm4[:, 3] * s_o1
        ).astype(np.float32)

        # Slow stately camera orbit (300 deg over full clip, starting centered on North America / Atlantic)
        cam_lon = -95.0 + 300.0 * u
        cam_lat = 24.0 * math.cos(u * math.pi * 1.5) + 6.0

        left_spec = GlobePassSpec(
            viewport=(0, 0, W // 2, H),
            grid_m=tide_grid,
            amp_factor=args.amp_tide,
            max_h=0.22,
            color_scale_m=0.22,
            cam_lon=cam_lon,
            cam_lat=cam_lat,
            cam_dist=5.45,
            y_shift_ndc=0.015,
            palette=0,
            marker_xyz=(float(moon_dir[0]), float(moon_dir[1]), float(moon_dir[2])),
            marker_mode=1.0,
        )
        right_spec = GlobePassSpec(
            viewport=(W // 2, 0, W // 2, H),
            grid_m=resid_grid,
            amp_factor=args.amp_resid,
            max_h=0.26,
            color_scale_m=0.00085,  # 0.85 mm full saturation
            cam_lon=cam_lon,
            cam_lat=cam_lat,
            cam_dist=5.45,
            y_shift_ndc=0.015,
            palette=1,
            sta_xyz=sta_xyz,
            sta_lon=sta_lon,
            sta_lat=sta_lat,
            sta_val_m=sta_resid_m,
        )
        rgb = renderer.render_frame([left_spec, right_spec])

        # Fast ROI dynamic top-right clock + playhead
        utc_dt = dt.datetime.fromtimestamp(t_unix, tz=dt.timezone.utc)
        roi_w, roi_h = 560, 74
        roi_x0, roi_y0 = W - 48 - roi_w, 26
        tile = Image.new("RGBA", (roi_w, roi_h), (0, 0, 0, 0))
        td = ImageDraw.Draw(tile)
        cs = utc_dt.strftime("%Y-%m-%d  %H:%M UTC")
        cw = td.textlength(cs, font=f_clock)
        td.text((roi_w - cw, 2), cs, font=f_clock, fill=(238, 245, 255, 248))
        es = f"T +{u * args.hours:05.1f} h   ·   {args.speedup:,.0f}× REAL TIME"
        ew = td.textlength(es, font=f_mono)
        td.text((roi_w - ew, 34), es, font=f_mono, fill=(255, 202, 114, 240))

        ta = np.asarray(tile, dtype=np.uint8)
        a = ta[:, :, 3:4].astype(np.uint16)
        dst = rgb[roi_y0 : roi_y0 + roi_h, roi_x0 : roi_x0 + roi_w].astype(np.uint16)
        rgb[roi_y0 : roi_y0 + roi_h, roi_x0 : roi_x0 + roi_w] = ((dst * (255 - a) + ta[:, :, :3].astype(np.uint16) * a + 127) // 255).astype(np.uint8)

        px = int(round(tl["tl_x0"] + u * (tl["tl_x1"] - tl["tl_x0"])))
        rgb[tl["tl_y0"] - 6 : tl["tl_y1"] + 4, max(0, px - 1) : min(W, px + 2)] = (255, 232, 155)
        return rgb

    if args.stills:
        out_dir = OUTPUT_DIR / "tide_stills"
        out_dir.mkdir(parents=True, exist_ok=True)
        for frac in [0.05, 0.25, 0.55, 0.85]:
            fidx = int(round(frac * (n_frames - 1)))
            p = out_dir / f"tide_still_{int(frac*100):02d}.png"
            Image.fromarray(make_frame(fidx)).save(p)
            print(f"Saved {p}")
        return

    out_mp4 = Path(args.output)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_bin = "/usr/bin/ffmpeg" if Path("/usr/bin/ffmpeg").exists() else "ffmpeg"
    cmd = [
        ffmpeg_bin, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}", "-r", str(args.fps), "-i", "-",
        "-c:v", "libx264", "-preset", "medium", "-crf", "17",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    t_r0 = time.time()
    for f in range(n_frames):
        proc.stdin.write(make_frame(f).tobytes())
        if (f + 1) % 300 == 0 or f == n_frames - 1:
            el = time.time() - t_r0
            print(f"  Frame {f+1:4d}/{n_frames} ({100*(f+1)/n_frames:5.1f}%) | {(f+1)/max(el,1e-6):5.1f} fps | {el:.1f}s", flush=True)
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"FFmpeg exited with code {rc}")
    print(f"Done! Written {out_mp4} ({out_mp4.stat().st_size/1e6:.1f} MB) in {time.time()-t_r0:.1f}s")


def main() -> None:
    ap = argparse.ArgumentParser(description="HOTBOD Solid Earth Body Tide & GPS M2+O1 Residual Video")
    ap.add_argument("--stations", type=int, default=180, help="Target global NGL GPS stations")
    ap.add_argument("--l-max", type=int, default=10, help="Spherical harmonic degree for residual fit")
    ap.add_argument("--hours", type=float, default=72.0, help="Hours of Earth rotation/tides to simulate")
    ap.add_argument("--speedup", type=float, default=7200.0, help="Time-lapse speedup (7200x = 2h/s)")
    ap.add_argument("--fps", type=int, default=60)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--amp-tide", type=float, default=3_500_000.0)
    ap.add_argument("--amp-resid", type=float, default=950_000_000.0)
    ap.add_argument("--stills", action="store_true")
    ap.add_argument("--output", type=str, default=str(OUTPUT_DIR / "hotbod_body_tide.mp4"))
    args = ap.parse_args()
    render_body_tide_video(args)


if __name__ == "__main__":
    main()
