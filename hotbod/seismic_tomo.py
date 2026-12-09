#!/usr/bin/env python3
"""
HOTBOD Module 2: Dense Continental Seismic Wavefront "Superglue & Soft-Spot"
Tomography & Zoomed Motion-Amplified 3D Wavefront Video (North America).

Pulls ~400+ dense EarthScope LHZ broadband stations across North America for the
2025 Kamchatka Peninsula M8.8 earthquake, measures:
  (A) Eikonal Rayleigh-wave phase/group velocity anomaly (dc/c: rigid "superglue"
      cratons & batholiths vs. slow/soft volcanic provinces & sedimentary basins)
  (B) Local crustal amplification anomaly (dB relative to geometric spreading)
and renders both a 2-panel tomography map (`output/hotbod_us_tomography.png`) and
a zoomed 1080p 60fps 3D motion-amplified wavefront video over North America.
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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pymseed
import requests
from PIL import Image, ImageDraw, ImageFont
from scipy import interpolate, signal

from .geo import ASSETS_DIR, DATA_DIR, EARTH_RADIUS_M, OUTPUT_DIR, unit_xyz
from .globe_renderer import (
    FONT_MONO,
    FONT_MONO_BOLD,
    FONT_SANS,
    FONT_SANS_BOLD,
    GlobePassSpec,
    GlobeRenderer,
)

EVENT = {
    "id": "us6000qw60",
    "name": "2025 Kamchatka Peninsula M8.8",
    "lat": 52.49,
    "lon": 160.24,
    "origin_utc": "2025-07-29T23:24:52Z",
}

FETCH_START = "2025-07-29T23:20:00Z"
FETCH_END = "2025-07-30T00:30:00Z"
TRIM_SEC = 120

CACHE_DIR = DATA_DIR / "na_tomo"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
SOLVED_PATH = CACHE_DIR / "na_kamchatka_tomo.npz"


def parse_utc(s: str) -> float:
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def cosine_bandpass_integrate(vel: np.ndarray, dt_s: float, f1: float, f2: float, f3: float, f4: float) -> np.ndarray:
    n = vel.shape[-1]
    nfft = 1 << (n - 1).bit_length()
    if nfft < n * 2:
        nfft *= 2
    freqs = np.fft.rfftfreq(nfft, d=dt_s)
    spec = np.fft.rfft(vel, n=nfft, axis=-1)
    taper = np.zeros_like(freqs)
    lo = (freqs >= f1) & (freqs < f2)
    mid = (freqs >= f2) & (freqs <= f3)
    hi = (freqs > f3) & (freqs <= f4)
    taper[lo] = 0.5 * (1.0 - np.cos(np.pi * (freqs[lo] - f1) / (f2 - f1)))
    taper[mid] = 1.0
    taper[hi] = 0.5 * (1.0 + np.cos(np.pi * (freqs[hi] - f3) / (f4 - f3)))
    inv_iw = np.zeros_like(freqs, dtype=np.complex128)
    nz = freqs > 0
    inv_iw[nz] = 1.0 / (1j * 2.0 * np.pi * freqs[nz])
    return np.fft.irfft(spec * (taper * inv_iw), n=nfft, axis=-1)[..., :n]


def fetch_na_stations() -> list[dict[str, Any]]:
    meta_path = CACHE_DIR / "na_lhz_stations.txt"
    if not meta_path.exists():
        print("Fetching dense North America EarthScope LHZ station catalog...")
        r = requests.get(
            "https://service.earthscope.org/fdsnws/station/1/query",
            params={
                "channel": "LHZ",
                "minlatitude": "22",
                "maxlatitude": "70",
                "minlongitude": "-170",
                "maxlongitude": "-60",
                "starttime": FETCH_START.rstrip("Z"),
                "endtime": FETCH_END.rstrip("Z"),
                "level": "channel",
                "format": "text",
            },
            timeout=60,
        )
        r.raise_for_status()
        meta_path.write_text(r.text, encoding="utf-8")

    loc_rank = {"00": 0, "": 1, "--": 1, "10": 2, "01": 3}
    best: dict[tuple[str, str], tuple[int, dict[str, Any]]] = {}
    for line in meta_path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        p = line.split("|")
        if len(p) < 15:
            continue
        net, sta, loc, cha = p[0].strip(), p[1].strip(), p[2].strip(), p[3].strip()
        try:
            lat, lon, scale, sr = float(p[4]), float(p[5]), float(p[11]), float(p[14])
            units = p[13].strip().upper()
        except ValueError:
            continue
        if units != "M/S" or not (1e3 < abs(scale) < 1e13) or not (0.9 <= sr <= 1.1):
            continue
        rank = loc_rank.get(loc, 10)
        key = (net, sta)
        rec = {"net": net, "sta": sta, "loc": loc if loc else "--", "cha": cha, "lat": lat, "lon": lon, "scale": scale}
        if key not in best or rank < best[key][0]:
            best[key] = (rank, rec)

    all_sta = sorted([v[1] for v in best.values()], key=lambda s: (s["net"], s["sta"]))
    # Spatially thin dense urban clusters (min 0.65 deg ~ 72 km) for clean continental coverage
    selected: list[dict[str, Any]] = []
    sel_xyz: list[np.ndarray] = []
    cos_lim = math.cos(math.radians(0.65))
    for s in all_sta:
        v = unit_xyz(s["lat"], s["lon"])
        if sel_xyz and float(np.max(np.dot(np.asarray(sel_xyz), v))) > cos_lim:
            continue
        selected.append(s)
        sel_xyz.append(v)
    print(f"Selected {len(selected)} dense North American LHZ stations (from {len(all_sta)})")
    return selected


def fetch_and_solve_tomo() -> dict[str, Any]:
    if SOLVED_PATH.exists():
        print(f"Using cached North America tomography dataset: {SOLVED_PATH}")
        return dict(np.load(SOLVED_PATH))

    stations = fetch_na_stations()
    traces: dict[tuple[str, str], list[tuple[float, float, np.ndarray]]] = {}
    batch_size = 100
    for b in range(0, len(stations), batch_size):
        chunk = stations[b : b + batch_size]
        cpath = CACHE_DIR / f"na_batch_{b:04d}.mseed"
        if not cpath.exists():
            body = "\n".join(
                f"{s['net']} {s['sta']} {s['loc']} {s['cha']} {FETCH_START.rstrip('Z')} {FETCH_END.rstrip('Z')}"
                for s in chunk
            ) + "\n"
            print(f"Downloading North America miniSEED batch {b//batch_size + 1}/{(len(stations)+batch_size-1)//batch_size}...")
            r = requests.post(
                "https://service.earthscope.org/fdsnws/dataselect/1/query",
                data=body.encode("utf-8"),
                headers={"Content-Type": "text/plain"},
                timeout=120,
            )
            cpath.write_bytes(b"" if r.status_code == 204 else r.content)
        raw = cpath.read_bytes()
        if not raw:
            continue
        tl = pymseed.MS3TraceList.from_buffer(raw, unpack_data=True)
        for tid in tl:
            parts = tid.sourceid.split(":")[-1].split("_")
            if len(parts) < 2:
                continue
            segs = traces.setdefault((parts[0], parts[1]), [])
            for seg in tid:
                if seg.samplecnt > 0 and seg.samprate > 0:
                    segs.append((float(seg.starttime_seconds), float(seg.samprate), np.array(seg.np_datasamples, dtype=np.float64, copy=True)))

    t0 = parse_utc(FETCH_START)
    t1 = parse_utc(FETCH_END)
    n_full = int(round(t1 - t0))
    grid_t = t0 + np.arange(n_full, dtype=np.float64)
    origin_t = parse_utc(EVENT["origin_utc"])

    edge = np.ones(n_full, dtype=np.float64)
    ramp = 100
    w = 0.5 * (1.0 - np.cos(np.pi * np.arange(ramp) / ramp))
    edge[:ramp] = w
    edge[-ramp:] = w[::-1]

    meta_ok: list[dict[str, Any]] = []
    vel_list: list[np.ndarray] = []
    for s in stations:
        segs = traces.get((s["net"], s["sta"]))
        if not segs:
            continue
        segs.sort(key=lambda x: x[0])
        buf = np.full(n_full, np.nan, dtype=np.float64)
        for st_s, sr, data in segs:
            seg_t = st_s + np.arange(len(data), dtype=np.float64) / sr
            i0 = max(0, int(math.ceil(seg_t[0] - t0)))
            i1 = min(n_full, int(math.floor(seg_t[-1] - t0)) + 1)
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
        vel_list.append(buf / s["scale"])

    vel_arr = np.asarray(vel_list, dtype=np.float64)
    # Crustal/upper-mantle Rayleigh band: 32–90 s (sensitive to 20–90 km crust/lithosphere!)
    disp_full = cosine_bandpass_integrate(vel_arr, 1.0, f1=0.008, f2=0.011, f3=0.031, f4=0.040)
    # Narrower 45s band for crisp Eikonal group-arrival tomography
    disp_45_full = cosine_bandpass_integrate(vel_arr, 1.0, f1=0.015, f2=0.019, f3=0.026, f4=0.032)

    disp = disp_full[:, TRIM_SEC:-TRIM_SEC]
    disp_45 = disp_45_full[:, TRIM_SEC:-TRIM_SEC]
    t_start_clean = t0 + TRIM_SEC
    o_idx = int(round(origin_t - t_start_clean))

    epi_xyz = unit_xyz(EVENT["lat"], EVENT["lon"])
    lats = np.array([s["lat"] for s in meta_ok], dtype=np.float64)
    lons = np.array([s["lon"] for s in meta_ok], dtype=np.float64)
    sxyz = unit_xyz(lats, lons)
    dist_km = np.arccos(np.clip(sxyz @ epi_xyz, -1.0, 1.0)) * (EARTH_RADIUS_M / 1000.0)

    # QC on pre-event quietness and smooth distance-amplitude trend
    pre_rms = np.sqrt(np.mean(disp[:, : max(30, o_idx - 20)] ** 2, axis=1))
    peak = np.max(np.abs(disp), axis=1)
    log_p = np.log10(np.clip(peak, 1e-9, 1.0))

    # Fit smooth distance attenuation law (log10 A vs dist_km) robustly
    good_pre = (pre_rms < 4e-4) & (peak > 2e-4) & (peak < 0.4)
    poly_a = np.polyfit(dist_km[good_pre], log_p[good_pre], deg=2)
    exp_peak = 10.0 ** np.polyval(poly_a, dist_km)
    amp_ratio = peak / exp_peak

    keep = good_pre & (amp_ratio > 0.20) & (amp_ratio < 4.5)
    lats, lons, dist_km = lats[keep], lons[keep], dist_km[keep]
    sxyz = sxyz[keep]
    disp = disp[keep]
    disp_45 = disp_45[keep]
    codes = np.array([f"{m['net']}.{m['sta']}" for m, k in zip(meta_ok, keep) if k])
    peak = peak[keep]
    exp_peak = exp_peak[keep]
    amp_db = 20.0 * np.log10(peak / exp_peak)

    # Measure Rayleigh R1 arrival time at ~45s using analytic envelope peak inside physical velocity window [2.8, 4.6 km/s]
    n_sta, n_t = disp_45.shape
    t_after_o = np.arange(n_t, dtype=np.float64) - o_idx
    env = np.abs(signal.hilbert(disp_45, axis=1))
    # Smooth envelope with 45s Gaussian to stabilize group arrival centroid
    ker_x = np.arange(-90, 91)
    ker = np.exp(-0.5 * (ker_x / 28.0) ** 2)
    ker /= np.sum(ker)
    env_sm = np.apply_along_axis(lambda a: np.convolve(a, ker, mode="same"), 1, env)

    tau_s = np.zeros(n_sta, dtype=np.float64)
    for i in range(n_sta):
        t_lo = dist_km[i] / 4.45
        t_hi = dist_km[i] / 2.95
        mask = (t_after_o >= t_lo) & (t_after_o <= t_hi)
        idxs = np.where(mask)[0]
        if len(idxs) < 10:
            tau_s[i] = dist_km[i] / 3.85
            continue
        sub = env_sm[i, idxs]
        # Top-20% energy centroid around peak for sub-second robustness
        pk = float(np.max(sub))
        w_sub = np.maximum(sub - 0.72 * pk, 0.0) ** 2
        tau_s[i] = float(np.sum(t_after_o[idxs] * w_sub) / max(np.sum(w_sub), 1e-12))

    # Mean continental reference velocity c0 & arrival-time residuals (negative = FAST / RIGID!)
    c0 = float(np.median(dist_km / tau_s))
    dtau_s = tau_s - dist_km / c0

    # Reject arrival-time outliers (> 45s from linear trend)
    ok_tau = np.abs(dtau_s) < 45.0
    lats, lons, dist_km, sxyz = lats[ok_tau], lons[ok_tau], dist_km[ok_tau], sxyz[ok_tau]
    disp, disp_45, codes = disp[ok_tau], disp_45[ok_tau], codes[ok_tau]
    tau_s, dtau_s, amp_db = tau_s[ok_tau], dtau_s[ok_tau], amp_db[ok_tau]

    print(
        f"Clean North America tomography stations: {len(lats)} | "
        f"Mean 45s Rayleigh group velocity c0 = {c0:.3f} km/s | "
        f"Arrival residual std = {np.std(dtau_s):.1f} s | "
        f"Amplification std = {np.std(amp_db):.2f} dB"
    )

    payload = {
        "t_start": np.float64(t_start_clean),
        "origin_t": np.float64(origin_t),
        "c0_kms": np.float64(c0),
        "sta_lat": lats.astype(np.float32),
        "sta_lon": lons.astype(np.float32),
        "sta_code": codes,
        "dist_km": dist_km.astype(np.float32),
        "tau_s": tau_s.astype(np.float32),
        "dtau_s": dtau_s.astype(np.float32),
        "amp_db": amp_db.astype(np.float32),
        "sta_disp": disp.astype(np.float32),
    }
    np.savez_compressed(SOLVED_PATH, **payload)
    return payload


def compute_eikonal_maps(sol: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Fit smooth 2D thin-plate splines over CONUS/North America to compute:
      - dc_pct: Eikonal local wave speed anomaly (%) from |grad tau| = 1 / c(x,y)
      - amp_grid_db: Smooth local crustal amplification anomaly (dB)
      - coverage_mask: True where within 450 km of at least one real station
    """
    lats = sol["sta_lat"].astype(np.float64)
    lons = sol["sta_lon"].astype(np.float64)
    tau_s = sol["tau_s"].astype(np.float64)
    amp_db = sol["amp_db"].astype(np.float64)
    c0 = float(sol["c0_kms"])

    # CONUS + Southern Canada map grid (where station density is highest!)
    glat_1d = np.linspace(25.0, 54.0, 145)
    glon_1d = np.linspace(-128.0, -66.0, 260)
    glon, glat = np.meshgrid(glon_1d, glat_1d)

    # Local km coordinates centered at (40N, -98W) for exact Eikonal gradient
    lat0, lon0 = 40.0, -98.0
    km_per_lat = 111.13
    def to_km(la: np.ndarray, lo: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        y = (la - lat0) * km_per_lat
        x = (lo - lon0) * km_per_lat * np.cos(np.radians(la))
        return x, y

    sx, sy = to_km(lats, lons)
    gx, gy = to_km(glat, glon)

    # Smooth RBF thin-plate interpolation in normalized 1000-km units so smoothing
    # acts at proper continental scale (~350-450 km) without overfitting single-station picks.
    # Fit the smooth residual dtau = tau - dist/c0, then reconstruct total tau = dist/c0 + dtau_smooth.
    scale_km = 1000.0
    pts = np.column_stack([sx / scale_km, sy / scale_km])
    gpts = np.column_stack([gx.ravel() / scale_km, gy.ravel() / scale_km])

    epi_xyz = unit_xyz(EVENT["lat"], EVENT["lon"])
    g_xyz = unit_xyz(glat.ravel(), glon.ravel())
    g_dist_km = (np.arccos(np.clip(g_xyz @ epi_xyz, -1.0, 1.0)) * (EARTH_RADIUS_M / 1000.0)).reshape(glat.shape)

    dtau_s = tau_s - sol["dist_km"].astype(np.float64) / c0
    rbf_dtau = interpolate.RBFInterpolator(pts, dtau_s, kernel="thin_plate_spline", smoothing=12.0)
    dtau_grid = rbf_dtau(gpts).reshape(glat.shape)
    tau_grid = g_dist_km / c0 + dtau_grid

    rbf_amp = interpolate.RBFInterpolator(pts, amp_db, kernel="thin_plate_spline", smoothing=8.0)
    amp_grid = rbf_amp(gpts).reshape(glat.shape)

    # Eikonal gradient |grad tau| = 1 / c(x, y) using finite differences in local km
    # Note gx varies slightly with lat; compute dtau/dx and dtau/dy properly
    dy_km = (glat_1d[1] - glat_1d[0]) * km_per_lat
    dx_km = (glon_1d[1] - glon_1d[0]) * km_per_lat * np.cos(np.radians(glat))
    dtau_dy, dtau_dx_raw = np.gradient(tau_grid)
    dtau_dy /= dy_km
    dtau_dx = dtau_dx_raw / dx_km
    slowness = np.hypot(dtau_dx, dtau_dy)
    c_local = 1.0 / np.clip(slowness, 0.16, 0.42)
    dc_pct = ((c_local - c0) / c0) * 100.0

    # Coverage mask: distance to nearest real station <= 420 km
    d2 = (gx.ravel()[:, None] - sx[None, :]) ** 2 + (gy.ravel()[:, None] - sy[None, :]) ** 2
    min_dist_km = np.sqrt(np.min(d2, axis=1)).reshape(glat.shape)
    cov_mask = min_dist_km <= 420.0

    return glon, glat, dc_pct, amp_grid, cov_mask


def save_tomography_map(sol: dict[str, Any]) -> Path:
    glon, glat, dc_pct, amp_grid, cov_mask = compute_eikonal_maps(sol)
    lats = sol["sta_lat"]
    lons = sol["sta_lon"]
    c0 = float(sol["c0_kms"])

    geo = json.loads((ASSETS_DIR / "ne_110m_countries.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 2, figsize=(19.2, 8.6), dpi=120, facecolor="#090e18")
    fig.subplots_adjust(left=0.045, right=0.965, top=0.84, bottom=0.11, wspace=0.12)

    fig.suptitle(
        "HOTBOD · SEISMIC \"SUPERGLUE & SOFT-SPOT\" TOMOGRAPHY OF NORTH AMERICA",
        color="#eef4ff", fontsize=20, fontweight="bold", y=0.955,
    )
    fig.text(
        0.5, 0.905,
        f"2025 Kamchatka M8.8 Rayleigh Wave Pass (~45 s crustal/upper-mantle band) · {len(lats)} EarthScope LHZ Stations · Reference c₀ = {c0:.2f} km/s",
        color="#9db4d0", fontsize=12, ha="center",
    )

    landmarks = [
        ("Yellowstone /\nSnake River", -111.5, 44.2, "#ffb36b"),
        ("Basin &\nRange", -116.5, 39.0, "#ff9e75"),
        ("Central\nValley", -120.2, 36.6, "#ffb36b"),
        ("Midcontinent /\nCraton", -94.5, 44.5, "#6ce5ff"),
        ("Appalachians", -80.5, 38.0, "#8ad8ff"),
    ]

    panels = [
        (
            axes[0],
            np.where(cov_mask, dc_pct, np.nan),
            "A. EIKONAL WAVE SPEED ANOMALY (δc/c)",
            "Cyan/Blue = FAST / RIGID (\"Superglue\": craton, dense basement)  ·  Red/Amber = SLOW / SOFT (magma, rift, basin)",
            "RdYlBu",
            (-10.0, 10.0),
            "Rayleigh Speed Anomaly δc/c (%)",
        ),
        (
            axes[1],
            np.where(cov_mask, amp_grid, np.nan),
            "B. LOCAL CRUSTAL AMPLIFICATION ANOMALY (dB)",
            "Warm = AMPLIFIED SOFT RESONANCE (sedimentary basins / hot crust)  ·  Cool = STIFF BEDROCK SUPPRESSION",
            "RdYlBu_r",
            (-6.0, 6.0),
            "Relative Vertical Deflection (dB)",
        ),
    ]

    for ax, field, title, sub, cmap_name, (vmin, vmax), cbar_label in panels:
        ax.set_facecolor("#0d1524")
        im = ax.pcolormesh(glon, glat, field, cmap=cmap_name, vmin=vmin, vmax=vmax, shading="auto")

        # Draw Natural Earth coastlines & borders
        for feat in geo.get("features", []):
            geom = feat.get("geometry") or {}
            coords = geom.get("coordinates", [])
            polys = [coords] if geom.get("type") == "Polygon" else (coords if geom.get("type") == "MultiPolygon" else [])
            for poly in polys:
                if poly:
                    arr = np.asarray(poly[0])
                    ax.plot(arr[:, 0], arr[:, 1], color="#d6e4f5", lw=0.85, alpha=0.72)

        # Station pins inside CONUS box
        in_box = (lats >= 25) & (lats <= 54) & (lons >= -128) & (lons <= -66)
        ax.scatter(lons[in_box], lats[in_box], s=9, c="#ffffff", edgecolors="#0b101b", linewidths=0.4, alpha=0.68, zorder=5)

        for lbl, lx, ly, col in landmarks:
            ax.text(
                lx, ly, lbl, color=col, fontsize=8.5, fontweight="bold", ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#080d17", edgecolor=col, alpha=0.75, lw=0.7),
                zorder=6,
            )

        ax.set_xlim(-127.5, -66.5)
        ax.set_ylim(25.2, 53.5)
        ax.set_title(title, color="#f0f6ff", fontsize=13.5, fontweight="bold", pad=18, loc="left")
        ax.text(0.0, 1.015, sub, transform=ax.transAxes, color="#9ab3d0", fontsize=8.8)
        ax.tick_params(colors="#8ba4c4", labelsize=9)
        ax.set_xlabel("Longitude (°)", color="#8ba4c4", fontsize=9.5)
        ax.set_ylabel("Latitude (°)", color="#8ba4c4", fontsize=9.5)
        for sp in ax.spines.values():
            sp.set_color("#334864")

        cb = fig.colorbar(im, ax=ax, orientation="horizontal", pad=0.10, fraction=0.045, aspect=36)
        cb.set_label(cbar_label, color="#cfe0f5", fontsize=10)
        cb.ax.tick_params(colors="#9ab4d0", labelsize=9)
        cb.outline.set_edgecolor("#334864")

    out_png = OUTPUT_DIR / "hotbod_us_tomography.png"
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved North America tomography map: {out_png}")
    return out_png


def render_na_wavefront_video(sol: dict[str, Any], args: argparse.Namespace) -> Path:
    """
    Zoomed 1920x1080 60fps 3D Motion-Amplified Wavefront Video over North America!
    Shows Kamchatka M8.8 Rayleigh waves sweeping directly across Alaska, Cascadia,
    California, Yellowstone, the Rockies, and the Canadian Shield using local Gaussian
    spherical wavefield interpolation so crisp regional wave bending & basin bulges shine!
    """
    t_start = float(sol["t_start"])
    origin_t = float(sol["origin_t"])
    lats = sol["sta_lat"].astype(np.float64)
    lons = sol["sta_lon"].astype(np.float64)
    disp = sol["sta_disp"].astype(np.float32)  # (N_sta, T)
    n_sta, n_t = disp.shape

    # Precompute smooth localized Gaussian RBF interpolation operator from 400+ NA stations -> 360x180 grid
    G_LAT, G_LON = 180, 360
    glat_1d = np.linspace(90.0 - 90.0 / G_LAT, -90.0 + 90.0 / G_LAT, G_LAT)
    glon_1d = np.linspace(-180.0 + 180.0 / G_LON, 180.0 - 180.0 / G_LON, G_LON)
    glat, glon = np.meshgrid(glat_1d, glon_1d, indexing="ij")

    # Only evaluate active North America + surrounding mask pixels (fast!)
    active = (glat >= 14.0) & (glat <= 74.0) & (glon >= -176.0) & (glon <= -50.0)
    act_xyz = unit_xyz(glat[active], glon[active])  # (M, 3)
    sta_xyz = unit_xyz(lats, lons)                  # (N, 3)

    # Regularized Gaussian kernel interpolation on the sphere (sigma = 4.2 deg ~ 460 km)
    sigma_r = math.radians(4.2)
    ang_ss = np.arccos(np.clip(sta_xyz @ sta_xyz.T, -1.0, 1.0))
    K_ss = np.exp(-0.5 * (ang_ss / sigma_r) ** 2)
    K_inv = np.linalg.inv(K_ss + 0.18 * np.eye(n_sta))

    ang_gs = np.arccos(np.clip(act_xyz @ sta_xyz.T, -1.0, 1.0))
    K_gs = np.exp(-0.5 * (ang_gs / sigma_r) ** 2)
    # Taper gently to zero > 9 deg away from any station so oceans outside array stay calm
    min_ang = np.min(ang_gs, axis=1)
    taper = np.clip((math.radians(10.0) - min_ang) / math.radians(4.5), 0.0, 1.0)
    W_op = ((K_gs @ K_inv) * taper[:, None]).astype(np.float32)  # (M, N_sta)

    # Video window: T+10 min to T+48 min (38 min of crisp Rayleigh wave sweep across North America)
    o_rel = origin_t - t_start
    t_rel_0 = max(0.0, o_rel + 10.0 * 60.0)
    t_rel_1 = min(float(n_t - 2), o_rel + 48.0 * 60.0)
    dur_earth_s = t_rel_1 - t_rel_0
    total_vid_s = dur_earth_s / args.speedup
    n_frames = int(round(total_vid_s * args.fps))

    W, H = args.width, args.height
    renderer = GlobeRenderer(width=W, height=H, g_lon=G_LON, g_lat=G_LAT, dual=False)

    # Static HUD
    hud = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(hud)
    f_title = ImageFont.truetype(FONT_SANS_BOLD, 28)
    f_sub = ImageFont.truetype(FONT_SANS, 16)
    f_badge = ImageFont.truetype(FONT_MONO_BOLD, 15)
    f_mono_sm = ImageFont.truetype(FONT_MONO, 13)

    d.text((48, 32), "HOTBOD · NORTH AMERICA WAVEFRONT PASS", font=f_title, fill=(240, 246, 255, 248))
    d.text((48, 68), f"{EVENT['name']}  ·  {n_sta} Dense EarthScope LHZ Stations  ·  32–90 s Crustal Rayleigh Band", font=f_sub, fill=(154, 178, 208, 232))
    btxt = f"DEFLECTION GAIN  ×{args.amp:,.0f}  (1 mm → {args.amp/1e6:.0f} km)"
    bb = d.textbbox((62, 105), btxt, font=f_badge)
    d.rounded_rectangle([48, 98, bb[2] + 16, bb[3] + 8], radius=6, fill=(20, 32, 48, 212), outline=(255, 185, 86, 180), width=1)
    d.text((62, 105), btxt, font=f_badge, fill=(255, 202, 114, 250))

    # Bottom energy strip
    tl_x0, tl_x1, tl_y0, tl_y1 = 52, W - 52, H - 108, H - 40
    d.rounded_rectangle([tl_x0 - 12, tl_y0 - 10, tl_x1 + 12, tl_y1 + 18], radius=8, fill=(10, 16, 28, 198), outline=(72, 98, 134, 125), width=1)
    i0_w, i1_w = int(t_rel_0), int(t_rel_1)
    rms_na = np.sqrt(np.mean(disp[:, i0_w:i1_w] ** 2, axis=0)) * 1000.0
    xs = np.linspace(tl_x0, tl_x1, len(rms_na))
    mid_y = tl_y0 + (tl_y1 - tl_y0) * 0.48
    rmax = max(float(np.max(rms_na)), 0.1)
    env_h = (rms_na / rmax) * ((tl_y1 - tl_y0) * 0.40)
    poly = [(float(x), float(mid_y - e)) for x, e in zip(xs, env_h)] + [(float(x), float(mid_y + e)) for x, e in zip(xs[::-1], env_h[::-1])]
    d.polygon(poly, fill=(255, 172, 78, 85))
    d.line([(float(x), float(mid_y - e)) for x, e in zip(xs, env_h)], fill=(255, 198, 108, 210), width=1)
    d.text((tl_x0, tl_y1 + 1), "NORTH AMERICA ARRAY RMS WAVE ENERGY (ALASKA → CASCADIA → CALIFORNIA → YELLOWSTONE → CRATON → EAST COAST)", font=f_mono_sm, fill=(154, 180, 210, 210))

    renderer.set_static_hud(hud)

    f_clock = ImageFont.truetype(FONT_MONO_BOLD, 24)
    f_mono = ImageFont.truetype(FONT_MONO, 15)
    epi_xyz = unit_xyz(EVENT["lat"], EVENT["lon"])
    grid_buf = np.zeros((G_LAT, G_LON), dtype=np.float32)

    print(f"Rendering zoomed North America wavefront video: {dur_earth_s/60:.1f} min @ {args.speedup:.0f}x -> {total_vid_s:.1f}s ({n_frames} frames)")

    def make_frame(fidx: int) -> np.ndarray:
        u = fidx / max(n_frames - 1, 1)
        t_rel = t_rel_0 + u * dur_earth_s
        t_sec = t_start + t_rel
        k0 = int(math.floor(t_rel))
        k1 = min(k0 + 1, n_t - 1)
        fr = float(t_rel - k0)
        s_t = disp[:, k0] * (1.0 - fr) + disp[:, k1] * fr

        grid_buf.fill(0.0)
        grid_buf[active] = W_op @ s_t
        peak_mm = float(np.max(np.abs(grid_buf))) * 1000.0

        # Smooth zoomed glide from Alaska/Cascadia southeast across CONUS!
        s_ease = u * u * (3.0 - 2.0 * u)
        cam_lon = -124.0 + 34.0 * s_ease
        cam_lat = 48.0 - 11.0 * s_ease

        spec = GlobePassSpec(
            viewport=(0, 0, W, H),
            grid_m=grid_buf,
            amp_factor=args.amp,
            max_h=0.22,
            color_scale_m=0.00095,
            cam_lon=cam_lon,
            cam_lat=cam_lat,
            cam_dist=3.95,   # Crisp continental zoom with clean HUD margin
            y_shift_ndc=-0.04,
            palette=0,
            marker_xyz=(float(epi_xyz[0]), float(epi_xyz[1]), float(epi_xyz[2])),
            marker_mode=2.0,
            elapsed_s=float(t_sec - origin_t),
            sta_xyz=sta_xyz.astype(np.float32),
            sta_lon=lons,
            sta_lat=lats,
            sta_val_m=s_t,
        )
        rgb = renderer.render_frame([spec])

        # Dynamic clock + peak + playhead
        utc_dt = dt.datetime.fromtimestamp(t_sec, tz=dt.timezone.utc)
        el = t_sec - origin_t
        mm, ss = divmod(int(el), 60)
        roi_w, roi_h = 560, 86
        roi_x0, roi_y0 = W - 48 - roi_w, 28
        tile = Image.new("RGBA", (roi_w, roi_h), (0, 0, 0, 0))
        td = ImageDraw.Draw(tile)
        cs = utc_dt.strftime("%Y-%m-%d  %H:%M:%S UTC")
        td.text((roi_w - td.textlength(cs, font=f_clock), 2), cs, font=f_clock, fill=(238, 245, 255, 248))
        es = f"T +00:{mm:02d}:{ss:02d}   ·   {args.speedup:.0f}× REAL TIME"
        td.text((roi_w - td.textlength(es, font=f_mono), 34), es, font=f_mono, fill=(255, 202, 114, 240))
        ps = f"ARRAY PEAK  {peak_mm:5.2f} mm ({peak_mm * args.amp / 1e6:5.0f} km amplified)"
        td.text((roi_w - td.textlength(ps, font=f_mono_sm), 60), ps, font=f_mono_sm, fill=(168, 206, 240, 225))
        ta = np.asarray(tile, dtype=np.uint8)
        a = ta[:, :, 3:4].astype(np.uint16)
        dst = rgb[roi_y0 : roi_y0 + roi_h, roi_x0 : roi_x0 + roi_w].astype(np.uint16)
        rgb[roi_y0 : roi_y0 + roi_h, roi_x0 : roi_x0 + roi_w] = ((dst * (255 - a) + ta[:, :, :3].astype(np.uint16) * a + 127) // 255).astype(np.uint8)

        px = int(round(tl_x0 + u * (tl_x1 - tl_x0)))
        rgb[tl_y0 - 6 : tl_y1 + 4, max(0, px - 1) : min(W, px + 2)] = (255, 232, 155)
        return rgb

    if args.stills:
        sdir = OUTPUT_DIR / "na_stills"
        sdir.mkdir(parents=True, exist_ok=True)
        for frac in [0.15, 0.35, 0.55, 0.78]:
            p = sdir / f"na_still_{int(frac*100):02d}.png"
            Image.fromarray(make_frame(int(round(frac * (n_frames - 1))))).save(p)
            print(f"Saved {p}")
        return sdir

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
    return out_mp4


def main() -> None:
    ap = argparse.ArgumentParser(description="HOTBOD North America Seismic Superglue & Soft-Spot Tomography")
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--fps", type=int, default=60)
    ap.add_argument("--speedup", type=float, default=75.0, help="Earth seconds per video second")
    ap.add_argument("--amp", type=float, default=420_000_000.0, help="Deflection gain (1mm -> 420km)")
    ap.add_argument("--stills", action="store_true")
    ap.add_argument("--map-only", action="store_true")
    ap.add_argument("--output", type=str, default=str(OUTPUT_DIR / "hotbod_seismic_superglue_us.mp4"))
    args = ap.parse_args()

    sol = fetch_and_solve_tomo()
    save_tomography_map(sol)
    if not args.map_only:
        render_na_wavefront_video(sol, args)


if __name__ == "__main__":
    main()
