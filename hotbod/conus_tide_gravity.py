#!/usr/bin/env python3
"""
HOTBOD Dense CONUS GPS M2 Tidal Residual + NOAA 4 km Isostatic Gravity Anomaly.

1. Pulls ~260 dense CONUS NGL 5-minute kinematic vertical (Z) GPS stations (2025 archive),
   extracts purely lunar M2 (12.4206 h) & O1 (25.8193 h) unmodeled tidal residuals
   (after 1D IERS + FES2014b), and interpolates onto the CONUS explorer grid.
2. Downloads the official NOAA NCEI 4 km Contiguous U.S. Isostatic Residual Gravity
   grid (`isores.bin`, 4.0 MB), analytically projects it from Clarke-1866 Albers Equal-Area
   onto WGS84 lat/lon, and extracts exact gravity anomalies (mGal) at every pixel & station.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import requests
from scipy import interpolate

from .body_tide import NGL_HOLDINGS_URL, fetch_and_fit_station
from .geo import DATA_DIR, unit_xyz

CACHE_DIR = DATA_DIR / "conus_tide_grav"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

ISORES_URL = "https://www.ngdc.noaa.gov/mgg/gravity/1999/data/grids/isores/isores.bin"
ISORES_W, ISORES_H = 1300, 772
ISORES_GT = (-2574000.0, 4000.0, 0.0, 5627000.0, 0.0, -4000.0)


def albers_forward_clrk66(lat_deg: np.ndarray, lon_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Exact analytical forward projection for NOAA NCEI `isores` Albers Equal-Area Conic:
      +proj=aea +lat_0=0 +lon_0=-96 +lat_1=29.5 +lat_2=45.5 +ellps=clrk66 +units=m
    (Snyder, USGS Professional Paper 1395, eqs. 14-1 to 14-15.)
    """
    a = 6378206.4
    b = 6356583.8
    e2 = 1.0 - (b * b) / (a * a)
    e = math.sqrt(e2)

    def q_fn(phi: np.ndarray | float) -> np.ndarray | float:
        sp = np.sin(phi)
        return (1.0 - e2) * (sp / (1.0 - e2 * sp * sp) - (1.0 / (2.0 * e)) * np.log((1.0 - e * sp) / (1.0 + e * sp)))

    def m_fn(phi: float) -> float:
        sp = math.sin(phi)
        return math.cos(phi) / math.sqrt(1.0 - e2 * sp * sp)

    phi0 = math.radians(0.0)
    lam0 = math.radians(-96.0)
    phi1 = math.radians(29.5)
    phi2 = math.radians(45.5)

    m1, m2 = m_fn(phi1), m_fn(phi2)
    q0, q1, q2 = float(q_fn(phi0)), float(q_fn(phi1)), float(q_fn(phi2))
    n = (m1 * m1 - m2 * m2) / (q2 - q1)
    C = m1 * m1 + n * q1
    rho0 = a * math.sqrt(C - n * q0) / n

    phi = np.radians(lat_deg)
    lam = np.radians(lon_deg)
    q = q_fn(phi)
    rho = a * np.sqrt(np.maximum(C - n * q, 0.0)) / n
    theta = n * (lam - lam0)
    x = rho * np.sin(theta)
    y = rho0 - rho * np.cos(theta)
    return x, y


def load_conus_isostatic_gravity(glat_1d: np.ndarray, glon_1d: np.ndarray) -> np.ndarray:
    """Download NOAA 4 km isores.bin and sample onto regular (glat_1d, glon_1d) grid in mGal."""
    bin_path = CACHE_DIR / "isores.bin"
    if not bin_path.exists():
        print("Downloading NOAA NCEI 4 km CONUS Isostatic Residual Gravity (isores.bin, 4.0 MB)...")
        r = requests.get(ISORES_URL, timeout=60)
        r.raise_for_status()
        bin_path.write_bytes(r.content)

    # int32 little-endian, scale 0.01 mGal, south_to_north row order, missing = 999999.99
    raw = np.fromfile(bin_path, dtype="<i4").reshape(ISORES_H, ISORES_W)
    grid_mgal = raw[::-1, :].astype(np.float32) * 0.01
    grid_mgal[np.abs(grid_mgal - 999999.99) < 1.0] = np.nan

    glon, glat = np.meshgrid(glon_1d, glat_1d)
    x, y = albers_forward_clrk66(glat, glon)
    # Convert Albers meters -> source pixel coordinates
    col = (x - ISORES_GT[0]) / ISORES_GT[1] - 0.5
    row = (y - ISORES_GT[3]) / ISORES_GT[5] - 0.5

    out = np.full(glat.shape, np.nan, dtype=np.float32)
    valid = (col >= 0) & (col < ISORES_W - 1) & (row >= 0) & (row < ISORES_H - 1)
    c0 = np.floor(col[valid]).astype(int)
    r0 = np.floor(row[valid]).astype(int)
    fc = col[valid] - c0
    fr = row[valid] - r0

    v00 = grid_mgal[r0, c0]
    v01 = grid_mgal[r0, c0 + 1]
    v10 = grid_mgal[r0 + 1, c0]
    v11 = grid_mgal[r0 + 1, c0 + 1]
    val = (1 - fr) * ((1 - fc) * v00 + fc * v01) + fr * ((1 - fc) * v10 + fc * v11)
    out[valid] = val

    ok_pct = 100.0 * float(np.mean(np.isfinite(out)))
    print(
        f"Sampled NOAA 4 km Isostatic Residual Gravity: {ok_pct:.1f}% grid valid | "
        f"range [{np.nanmin(out):+.1f}, {np.nanmax(out):+.1f}] mGal"
    )
    return out


def solve_conus_gps_m2(glat_1d: np.ndarray, glon_1d: np.ndarray, target_n: int = 240) -> dict[str, Any]:
    out_path = CACHE_DIR / f"conus_gps_m2_N{target_n}.npz"
    if out_path.exists():
        print(f"Using cached CONUS GPS M2 + Gravity dataset: {out_path}")
        d = np.load(out_path, allow_pickle=True)
        return {k: d[k] for k in d.files}

    holdings_path = DATA_DIR / "ngl_tide" / "DataHoldings.txt"
    if not holdings_path.exists():
        holdings_path.parent.mkdir(parents=True, exist_ok=True)
        r = requests.get(NGL_HOLDINGS_URL, timeout=60)
        r.raise_for_status()
        holdings_path.write_text(r.text, encoding="utf-8")

    cands: list[dict[str, Any]] = []
    for line in holdings_path.read_text(encoding="utf-8").splitlines()[1:]:
        p = line.split()
        if len(p) < 11:
            continue
        try:
            lat, lon, numsol = float(p[1]), float(p[2]), int(p[10])
            if lon > 180.0:
                lon -= 360.0
            dtbeg, dtend = p[7], p[8]
        except ValueError:
            continue
        if (24.5 <= lat <= 50.5) and (-126.0 <= lon <= -66.0) and dtbeg <= "2024-06-01" and dtend >= "2026-01-15" and numsol >= 1400:
            cands.append({"sta": p[0], "lat": lat, "lon": lon, "numsol": numsol})

    cands.sort(key=lambda s: (-s["numsol"], s["sta"]))
    selected: list[dict[str, Any]] = []
    sel_xyz: list[np.ndarray] = []

    def add_pass(min_deg: float, cap: int, bbox: tuple[float, float, float, float] | None = None) -> None:
        cl = math.cos(math.radians(min_deg))
        for s in cands:
            if len(selected) >= cap:
                break
            if bbox is not None:
                la0, la1, lo0, lo1 = bbox
                if not (la0 <= s["lat"] <= la1 and lo0 <= s["lon"] <= lo1):
                    continue
            v = unit_xyz(s["lat"], s["lon"])
            if sel_xyz and float(np.max(np.dot(np.asarray(sel_xyz), v))) > cl:
                continue
            selected.append(s)
            sel_xyz.append(v)

    # Pass 1: uniform CONUS grid (1.6 deg spacing)
    add_pass(min_deg=1.6, cap=int(target_n * 0.82))
    # Pass 2: enrich Los Angeles urban calibration testbed!
    add_pass(min_deg=0.18, cap=int(target_n * 0.92), bbox=(33.4, 34.5, -118.9, -117.5))
    # Pass 3: fill remaining CONUS gaps (1.1 deg)
    add_pass(min_deg=1.1, cap=target_n)

    print(f"Solving 2025 5-min NGL GPS M2+O1 residuals for {len(selected)} CONUS stations across 16 threads...")
    t0 = time.time()
    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        futs = [pool.submit(fetch_and_fit_station, s, 2025, 3) for s in selected]
        for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            r = fut.result()
            if r is not None:
                results.append(r)
            if i % 40 == 0 or i == len(selected):
                print(f"  GPS {i:3d}/{len(selected)} ({len(results)} clean) | {time.time()-t0:.1f}s", flush=True)

    results.sort(key=lambda r: r["sta"])
    lats = np.array([r["lat"] for r in results], dtype=np.float64)
    lons = np.array([r["lon"] for r in results], dtype=np.float64)
    m2_amp_mm = np.array([math.hypot(r["m2_c"], r["m2_s"]) * 1000.0 for r in results], dtype=np.float64)
    m2_ph_deg = np.array([math.degrees(math.atan2(r["m2_s"], r["m2_c"])) for r in results], dtype=np.float64)
    o1_amp_mm = np.array([math.hypot(r["o1_c"], r["o1_s"]) * 1000.0 for r in results], dtype=np.float64)
    sig_mm = np.array([r["sig_m"] * 1000.0 for r in results], dtype=np.float64)
    snr_m2 = m2_amp_mm / np.maximum(sig_mm, 0.08)

    # Interpolate M2 residual amplitude onto the CONUS grid (in normalized 1000-km coords)
    glon, glat = np.meshgrid(glon_1d, glat_1d)
    lat0, lon0 = 39.5, -98.0
    sx = (lons - lon0) * 111.13 * np.cos(np.radians(lats)) / 1000.0
    sy = (lats - lat0) * 111.13 / 1000.0
    gx = (glon - lon0) * 111.13 * np.cos(np.radians(glat)) / 1000.0
    gy = (glat - lat0) * 111.13 / 1000.0

    pts = np.column_stack([sx, sy])
    gpts = np.column_stack([gx.ravel(), gy.ravel()])
    m2_grid_mm = np.clip(
        interpolate.RBFInterpolator(pts, m2_amp_mm, kernel="thin_plate_spline", smoothing=3.5)(gpts).reshape(glat.shape),
        0.0, 4.5,
    ).astype(np.float32)

    # Also load official NOAA 4 km Isostatic Residual Gravity on the exact same grid!
    grav_mgal = load_conus_isostatic_gravity(glat_1d, glon_1d)

    gps_records = [
        {
            "sta": r["sta"],
            "lat": round(r["lat"], 4),
            "lon": round(r["lon"], 4),
            "m2_amp_mm": round(float(m2_amp_mm[i]), 2),
            "m2_phase_deg": round(float(m2_ph_deg[i]), 1),
            "o1_amp_mm": round(float(o1_amp_mm[i]), 2),
            "sig_mm": round(float(sig_mm[i]), 2),
            "snr_m2": round(float(snr_m2[i]), 1),
            "n_epochs": int(r["n_epochs"]),
        }
        for i, r in enumerate(results)
    ]

    print(
        f"CONUS GPS M2 solved: {len(results)} stations | "
        f"median M2={np.median(m2_amp_mm):.2f} mm, max={np.max(m2_amp_mm):.2f} mm | "
        f"stations >3sigma = {int(np.sum(snr_m2 >= 3.0))}"
    )

    payload = {
        "gps_json": json.dumps(gps_records),
        "glat_1d": glat_1d.astype(np.float32),
        "glon_1d": glon_1d.astype(np.float32),
        "m2_grid_mm": m2_grid_mm,
        "grav_mgal": grav_mgal,
    }
    np.savez_compressed(out_path, **payload)
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description="HOTBOD CONUS GPS M2 + NOAA Isostatic Gravity")
    ap.add_argument("--stations", type=int, default=240)
    args = ap.parse_args()
    glat_1d = np.linspace(25.0, 50.0, 126)
    glon_1d = np.linspace(-125.5, -66.5, 237)
    solve_conus_gps_m2(glat_1d, glon_1d, target_n=args.stations)


if __name__ == "__main__":
    main()
