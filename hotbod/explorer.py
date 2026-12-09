#!/usr/bin/env python3
"""
HOTBOD Interactive Zoomable Flat-Map Anomaly Explorer.

Fuses all four real geophysical modalities into a single self-contained interactive
dark-mode web application (`output/explorer/index.html` + `hotbod_data.json`):
  1. Multi-quake azimuthally stacked CONUS seismic errors (dc/c, dA, t-stat, azimuthal scatter)
  2. Dense CONUS NGL 5-minute GPS M2 tidal residuals ("superglue on a balloon")
  3. Official NOAA NCEI 4 km CONUS Isostatic Residual Gravity Anomaly
  4. Los Angeles urban calibration testbed (SCEDC HHZ ambient-noise velocity + known LA Metro subway tunnels)
"""

from __future__ import annotations

import argparse
import http.server
import json
import math
import socketserver
from pathlib import Path
from typing import Any

import numpy as np

from .ambient_noise import run_la_ambient_noise
from .conus_tide_gravity import solve_conus_gps_m2
from .geo import OUTPUT_DIR
from .multiquake_stack import run_multiquake_stack

EXPLORER_DIR = OUTPUT_DIR / "explorer"


def robust_zscore(arr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    vals = arr[mask & np.isfinite(arr)]
    if len(vals) < 10:
        return np.zeros_like(arr, dtype=np.float32)
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med))) * 1.4826 + 1e-6
    z = (arr - med) / mad
    z = np.where(np.isfinite(z), np.clip(z, -4.5, 4.5), 0.0)
    return z.astype(np.float32)


def pack_grid(arr: np.ndarray, mask: np.ndarray | None = None, decimals: int = 2) -> list[list[float | None]]:
    out = []
    for r in range(arr.shape[0]):
        row = []
        for c in range(arr.shape[1]):
            v = float(arr[r, c])
            if (mask is not None and not bool(mask[r, c])) or not math.isfinite(v):
                row.append(None)
            else:
                row.append(round(v, decimals))
        out.append(row)
    return out


def build_explorer_bundle(n_quakes: int = 24, n_gps: int = 240) -> Path:
    EXPLORER_DIR.mkdir(parents=True, exist_ok=True)

    mq = run_multiquake_stack(n_quakes=n_quakes)
    glat_1d = mq["glat_1d"].astype(np.float64)
    glon_1d = mq["glon_1d"].astype(np.float64)
    cov_mask = mq["cov_mask"].astype(bool)

    cg = solve_conus_gps_m2(glat_1d, glon_1d, target_n=n_gps)
    la = run_la_ambient_noise()

    dc_med = mq["dc_med"].astype(np.float32)
    dc_tstat = mq["dc_tstat"].astype(np.float32)
    amp_med = mq["amp_med"].astype(np.float32)
    amp_tstat = mq["amp_tstat"].astype(np.float32)
    scatter = mq["scatter_grid"].astype(np.float32)
    m2_mm = cg["m2_grid_mm"].astype(np.float32)
    grav_mgal = cg["grav_mgal"].astype(np.float32)

    # Normalized z-score grids for real-time weighted Joint HOTBOD Anomaly blending in the browser
    z_speed = robust_zscore(dc_med, cov_mask)          # + = fast/rigid ("superglue"), - = slow/soft
    z_amp = robust_zscore(amp_med, cov_mask)           # + = amplified soft basin, - = stiff suppression
    z_tide = robust_zscore(m2_mm, cov_mask)            # + = large unmodeled M2 tidal residual
    z_grav = robust_zscore(grav_mgal, cov_mask)        # + = dense mafic/ore/rift, - = low-density basin/void
    z_scatter = robust_zscore(scatter, cov_mask)       # + = sharp lateral boundary / directional scatter

    # Enrich each seismic station with co-located GPS M2 residual & NOAA gravity value
    sta_list = json.loads(str(mq["stations_json"]))
    gps_list = json.loads(str(cg["gps_json"]))
    la_stations = json.loads(str(la["stations_json"]))
    la_rays = json.loads(str(la["rays_json"]))
    la_tunnels = json.loads(str(la["tunnels_json"]))

    def sample_grid(grid: np.ndarray, lat: float, lon: float) -> float | None:
        i = int(round((lat - glat_1d[0]) / (glat_1d[1] - glat_1d[0])))
        j = int(round((lon - glon_1d[0]) / (glon_1d[1] - glon_1d[0])))
        if 0 <= i < grid.shape[0] and 0 <= j < grid.shape[1]:
            v = float(grid[i, j])
            return round(v, 2) if math.isfinite(v) else None
        return None

    for s in sta_list:
        g_val = sample_grid(grav_mgal, s["lat"], s["lon"])
        m2_val = sample_grid(m2_mm, s["lat"], s["lon"])
        zs = sample_grid(z_speed, s["lat"], s["lon"]) or 0.0
        za = sample_grid(z_amp, s["lat"], s["lon"]) or 0.0
        zt = sample_grid(z_tide, s["lat"], s["lon"]) or 0.0
        zg = sample_grid(z_grav, s["lat"], s["lon"]) or 0.0
        s["grav_mgal"] = g_val
        s["m2_mm"] = m2_val
        # Rigid/Dense index (+ = dense/fast/stiff "superglue", - = soft/slow/low-density)
        s["hotbod_rigid_z"] = round(0.35 * zs - 0.25 * za + 0.30 * zg + 0.10 * zt, 2)
        s["hotbod_abs_z"] = round(math.sqrt(0.35 * zs * zs + 0.25 * za * za + 0.25 * zg * zg + 0.15 * zt * zt), 2)

    # Top statistically significant multi-modal anomaly hotspots across CONUS
    top_anomalies = sorted(sta_list, key=lambda s: -abs(s["hotbod_rigid_z"]))[:14]
    leaderboard = [
        {
            "code": s["code"],
            "lat": s["lat"],
            "lon": s["lon"],
            "score": s["hotbod_rigid_z"],
            "kind": "RIGID / DENSE" if s["hotbod_rigid_z"] >= 0 else "SOFT / LOW-DENSITY",
            "dc_pct": s["dc_pct"],
            "amp_db": s["amp_mean_db"],
            "grav_mgal": s["grav_mgal"],
            "m2_mm": s["m2_mm"],
            "n_quakes": s["n_quakes"],
        }
        for s in top_anomalies
    ]

    bundle = {
        "meta": {
            "n_quakes": int(mq["n_quakes"]),
            "n_seismic_stations": len(sta_list),
            "n_raypaths": int(sum(s["n_quakes"] for s in sta_list)),
            "n_gps_stations": len(gps_list),
            "n_gps_3sigma": int(sum(1 for g in gps_list if g["snr_m2"] >= 3.0)),
            "n_la_stations": len(la_stations),
            "n_la_rays": len(la_rays),
            "quakes": json.loads(str(mq["quakes_json"])),
        },
        "conus_grid": {
            "lat_min": float(glat_1d[0]),
            "lat_max": float(glat_1d[-1]),
            "lon_min": float(glon_1d[0]),
            "lon_max": float(glon_1d[-1]),
            "rows": int(len(glat_1d)),
            "cols": int(len(glon_1d)),
            "dc_pct": pack_grid(dc_med, cov_mask, 2),
            "dc_tstat": pack_grid(dc_tstat, cov_mask, 2),
            "amp_db": pack_grid(amp_med, cov_mask, 2),
            "amp_tstat": pack_grid(amp_tstat, cov_mask, 2),
            "scatter_s": pack_grid(scatter, cov_mask, 2),
            "m2_mm": pack_grid(m2_mm, cov_mask, 2),
            "grav_mgal": pack_grid(grav_mgal, None, 1),
            "z_speed": pack_grid(z_speed, cov_mask, 2),
            "z_amp": pack_grid(z_amp, cov_mask, 2),
            "z_tide": pack_grid(z_tide, cov_mask, 2),
            "z_grav": pack_grid(z_grav, None, 2),
            "z_scatter": pack_grid(z_scatter, cov_mask, 2),
        },
        "la_grid": {
            "lat_min": float(la["la_lat_1d"][0]),
            "lat_max": float(la["la_lat_1d"][-1]),
            "lon_min": float(la["la_lon_1d"][0]),
            "lon_max": float(la["la_lon_1d"][-1]),
            "rows": int(len(la["la_lat_1d"])),
            "cols": int(len(la["la_lon_1d"])),
            "v_kms": pack_grid(la["v_grid_kms"], None, 2),
        },
        "seismic_stations": sta_list,
        "gps_stations": gps_list,
        "la_stations": la_stations,
        "la_rays": la_rays,
        "la_tunnels": la_tunnels,
        "leaderboard": leaderboard,
    }

    data_path = EXPLORER_DIR / "hotbod_data.json"
    data_path.write_text(json.dumps(bundle, separators=(",", ":")), encoding="utf-8")
    html_path = EXPLORER_DIR / "index.html"
    html_path.write_text(INDEX_HTML, encoding="utf-8")
    print(f"Built HOTBOD Explorer bundle: {html_path} (data: {data_path.stat().st_size / 1e6:.2f} MB)")
    return EXPLORER_DIR


INDEX_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>HOTBOD · Multi-Modal Subsurface Anomaly Explorer</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
  :root {
    --bg: #070b13;
    --panel: rgba(11, 17, 29, 0.92);
    --border: rgba(88, 122, 166, 0.28);
    --text: #e6eefc;
    --muted: #8ca5c6;
    --accent: #f6b655;
    --cyan: #3ee2ff;
    --magenta: #f45ca0;
    --mono: ui-monospace, "JetBrains Mono", "Fira Code", Menlo, monospace;
    --sans: "Inter", "Noto Sans", system-ui, -apple-system, sans-serif;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body { height: 100%; width: 100%; background: var(--bg); color: var(--text); font-family: var(--sans); overflow: hidden; }
  #map { position: absolute; inset: 0; background: #070c16; }

  .panel {
    position: absolute; z-index: 1000;
    background: var(--panel); backdrop-filter: blur(10px);
    border: 1px solid var(--border); border-radius: 10px;
    box-shadow: 0 10px 34px rgba(0, 0, 0, 0.55);
  }
  #left-dock {
    top: 14px; left: 14px; bottom: 14px; width: 332px;
    display: flex; flex-direction: column; overflow: hidden;
  }
  .dock-header {
    padding: 14px 16px 12px; border-bottom: 1px solid var(--border);
  }
  .brand { font-size: 18px; font-weight: 800; letter-spacing: 0.08em; color: #f5f9ff; }
  .brand span { color: var(--accent); }
  .subtitle { font-size: 11px; color: var(--muted); margin-top: 3px; line-height: 1.35; }
  .stats-row {
    display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; margin-top: 10px;
  }
  .stat-chip {
    background: rgba(20, 32, 52, 0.72); border: 1px solid rgba(90, 126, 172, 0.22);
    border-radius: 6px; padding: 6px 7px; text-align: center;
  }
  .stat-val { font-family: var(--mono); font-size: 13px; font-weight: 700; color: var(--cyan); }
  .stat-lbl { font-size: 9.5px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; margin-top: 2px; }

  .dock-scroll { flex: 1; overflow-y: auto; padding: 12px 14px; }
  .dock-scroll::-webkit-scrollbar { width: 5px; }
  .dock-scroll::-webkit-scrollbar-thumb { background: rgba(120, 152, 192, 0.3); border-radius: 4px; }

  .sec-title {
    font-size: 10.5px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.09em;
    color: var(--accent); margin: 12px 0 7px;
  }
  .sec-title:first-child { margin-top: 0; }

  .layer-btn {
    width: 100%; text-align: left; padding: 8px 10px; margin-bottom: 5px;
    background: rgba(18, 28, 45, 0.65); border: 1px solid rgba(86, 118, 160, 0.22);
    border-radius: 7px; color: var(--text); cursor: pointer; transition: all 0.14s;
    display: flex; justify-content: space-between; align-items: center;
  }
  .layer-btn:hover { background: rgba(30, 46, 72, 0.85); border-color: rgba(126, 168, 224, 0.45); }
  .layer-btn.active {
    background: rgba(34, 56, 86, 0.92); border-color: var(--accent);
    box-shadow: inset 3px 0 0 var(--accent);
  }
  .layer-name { font-size: 12.5px; font-weight: 600; }
  .layer-tag { font-family: var(--mono); font-size: 10px; color: var(--muted); }

  .mode-pills { display: grid; grid-template-columns: repeat(3, 1fr); gap: 5px; margin: 6px 0 8px; }
  .pill {
    padding: 5px 4px; font-size: 10px; font-weight: 700; text-align: center;
    background: rgba(18, 28, 45, 0.7); border: 1px solid var(--border); border-radius: 6px;
    color: var(--muted); cursor: pointer;
  }
  .pill.active { background: rgba(246, 182, 85, 0.16); border-color: var(--accent); color: var(--accent); }

  .slider-row { margin: 7px 0; }
  .slider-hdr { display: flex; justify-content: space-between; font-size: 11px; color: #c4d7f0; margin-bottom: 3px; }
  .slider-hdr span.val { font-family: var(--mono); color: var(--cyan); }
  input[type=range] { width: 100%; accent-color: var(--accent); cursor: pointer; height: 4px; }

  .check-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; margin-top: 4px; }
  .check-lbl {
    display: flex; align-items: center; gap: 6px; font-size: 11.5px; color: #c8daf0;
    background: rgba(18, 28, 45, 0.55); border: 1px solid rgba(86, 118, 160, 0.2);
    border-radius: 6px; padding: 6px 8px; cursor: pointer;
  }
  .check-lbl input { accent-color: var(--cyan); }

  .fly-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 5px; }
  .fly-btn {
    padding: 6px 7px; font-size: 11px; font-weight: 600;
    background: rgba(20, 34, 54, 0.75); border: 1px solid rgba(90, 126, 172, 0.25);
    border-radius: 6px; color: #d4e4f8; cursor: pointer; text-align: left;
  }
  .fly-btn:hover { border-color: var(--cyan); color: #fff; }

  #right-drawer {
    top: 14px; right: 14px; bottom: 72px; width: 356px;
    display: flex; flex-direction: column; overflow: hidden;
  }
  .drawer-head {
    padding: 12px 14px; border-bottom: 1px solid var(--border);
    display: flex; justify-content: space-between; align-items: center;
  }
  .drawer-title { font-size: 13px; font-weight: 700; letter-spacing: 0.05em; text-transform: uppercase; color: var(--cyan); }
  .drawer-reset {
    font-size: 10.5px; color: var(--muted); background: none; border: 1px solid var(--border);
    border-radius: 5px; padding: 3px 7px; cursor: pointer;
  }
  .drawer-reset:hover { color: #fff; border-color: var(--cyan); }
  #inspector-body { flex: 1; overflow-y: auto; padding: 12px 14px; font-size: 12px; }
  #inspector-body::-webkit-scrollbar { width: 5px; }
  #inspector-body::-webkit-scrollbar-thumb { background: rgba(120, 152, 192, 0.3); border-radius: 4px; }

  .anom-card {
    padding: 8px 10px; margin-bottom: 6px; border-radius: 7px; cursor: pointer;
    background: rgba(18, 28, 45, 0.65); border: 1px solid rgba(86, 118, 160, 0.22);
    transition: border-color 0.14s;
  }
  .anom-card:hover { border-color: var(--accent); background: rgba(26, 40, 64, 0.85); }
  .anom-top { display: flex; justify-content: space-between; align-items: center; }
  .anom-code { font-family: var(--mono); font-weight: 700; font-size: 12.5px; }
  .badge { font-family: var(--mono); font-size: 10px; padding: 2px 6px; border-radius: 4px; font-weight: 700; }
  .badge-rigid { background: rgba(56, 200, 255, 0.18); color: #6ce6ff; border: 1px solid rgba(56, 200, 255, 0.4); }
  .badge-soft { background: rgba(255, 116, 72, 0.18); color: #ff9a68; border: 1px solid rgba(255, 116, 72, 0.4); }
  .anom-sub { font-family: var(--mono); font-size: 10.5px; color: var(--muted); margin-top: 4px; }

  .kv-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; margin: 8px 0; }
  .kv { background: rgba(18, 28, 45, 0.72); border: 1px solid rgba(86, 118, 160, 0.2); border-radius: 6px; padding: 7px 9px; }
  .kv-k { font-size: 10px; color: var(--muted); text-transform: uppercase; }
  .kv-v { font-family: var(--mono); font-size: 13.5px; font-weight: 700; color: #f2f7ff; margin-top: 2px; }

  #polar-canvas { width: 100%; height: 220px; display: block; background: rgba(8, 14, 24, 0.85); border: 1px solid var(--border); border-radius: 8px; margin-top: 8px; }

  .res-box {
    margin-top: 10px; padding: 9px 10px; border-radius: 7px;
    background: rgba(16, 26, 44, 0.85); border: 1px solid rgba(246, 182, 85, 0.35);
    font-size: 11px; line-height: 1.45; color: #cbdcf2;
  }
  .res-box b { color: var(--accent); }

  #legend-bar {
    bottom: 14px; right: 14px; width: 356px; padding: 9px 14px;
  }
  .leg-title { font-size: 11px; font-weight: 700; color: #e2eeff; display: flex; justify-content: space-between; }
  .leg-grad { height: 10px; border-radius: 4px; margin: 5px 0 3px; border: 1px solid rgba(255,255,255,0.18); }
  .leg-labels { display: flex; justify-content: space-between; font-family: var(--mono); font-size: 10px; color: var(--muted); }

  .leaflet-bottom.leaflet-left { left: 356px; bottom: 12px; }
  .leaflet-control-zoom a {
    background: var(--panel) !important; color: var(--text) !important;
    border-color: var(--border) !important;
  }
  .leaflet-control-attribution { background: rgba(7,11,19,0.75) !important; color: #6e85a4 !important; font-size: 10px !important; }
  .leaflet-control-attribution a { color: #8cb2db !important; }
</style>
</head>
<body>
<div id="map"></div>

<div id="left-dock" class="panel">
  <div class="dock-header">
    <div class="brand">HOT<span>BOD</span> EXPLORER</div>
    <div class="subtitle">Over-Constrained Multi-Modal Subsurface Anomaly &amp; Tidal Residual Workbench</div>
    <div class="stats-row">
      <div class="stat-chip"><div class="stat-val" id="st-quakes">--</div><div class="stat-lbl">Quakes</div></div>
      <div class="stat-chip"><div class="stat-val" id="st-rays">--</div><div class="stat-lbl">Raypaths</div></div>
      <div class="stat-chip"><div class="stat-val" id="st-gps">--</div><div class="stat-lbl">GPS M₂</div></div>
    </div>
  </div>
  <div class="dock-scroll">
    <div class="sec-title">Primary Anomaly Layer</div>
    <button class="layer-btn active" data-layer="joint">
      <span class="layer-name">HOTBOD Joint Anomaly Index</span><span class="layer-tag">MULTI-MODAL Z</span>
    </button>
    <button class="layer-btn" data-layer="dc_pct">
      <span class="layer-name">Multi-Quake Wave Speed (δc/c)</span><span class="layer-tag">EIKONAL %</span>
    </button>
    <button class="layer-btn" data-layer="amp_db">
      <span class="layer-name">Multi-Quake Site Amplification</span><span class="layer-tag">RESONANCE dB</span>
    </button>
    <button class="layer-btn" data-layer="scatter_s">
      <span class="layer-name">Azimuthal Boundary Scatter</span><span class="layer-tag">σ(δτ) SEC</span>
    </button>
    <button class="layer-btn" data-layer="m2_mm">
      <span class="layer-name">GPS M₂ Tidal Residual</span><span class="layer-tag">SUPERGLUE mm</span>
    </button>
    <button class="layer-btn" data-layer="grav_mgal">
      <span class="layer-name">NOAA 4 km Isostatic Gravity</span><span class="layer-tag">DENSITY mGal</span>
    </button>
    <button class="layer-btn" data-layer="la_urban">
      <span class="layer-name">LA Urban Ambient Velocity</span><span class="layer-tag">2–7 s km/s</span>
    </button>

    <div id="joint-controls">
      <div class="sec-title">Joint Anomaly Target Filter</div>
      <div class="mode-pills">
        <div class="pill active" data-mode="signed">RIGID vs SOFT</div>
        <div class="pill" data-mode="rigid">DENSE / RIGID</div>
        <div class="pill" data-mode="abs">ANY |ERROR|</div>
      </div>
      <div class="slider-row">
        <div class="slider-hdr"><span>Seismic Wave Speed (δc/c)</span><span class="val" id="v-ws">0.35</span></div>
        <input type="range" id="w-speed" min="0" max="1" step="0.05" value="0.35" />
      </div>
      <div class="slider-row">
        <div class="slider-hdr"><span>Site Amplification (-dB = Stiff)</span><span class="val" id="v-wa">0.25</span></div>
        <input type="range" id="w-amp" min="0" max="1" step="0.05" value="0.25" />
      </div>
      <div class="slider-row">
        <div class="slider-hdr"><span>GPS M₂ Body-Tide Residual</span><span class="val" id="v-wt">0.15</span></div>
        <input type="range" id="w-tide" min="0" max="1" step="0.05" value="0.15" />
      </div>
      <div class="slider-row">
        <div class="slider-hdr"><span>NOAA Isostatic Gravity</span><span class="val" id="v-wg">0.35</span></div>
        <input type="range" id="w-grav" min="0" max="1" step="0.05" value="0.35" />
      </div>
    </div>

    <div class="sec-title">Display &amp; Confidence Gate</div>
    <div class="slider-row">
      <div class="slider-hdr"><span>Layer Opacity</span><span class="val" id="v-op">78%</span></div>
      <input type="range" id="s-opacity" min="0.15" max="1" step="0.05" value="0.78" />
    </div>
    <div class="slider-row">
      <div class="slider-hdr"><span>Min Anomaly Threshold (|z| or σ)</span><span class="val" id="v-sig">0.0 σ</span></div>
      <input type="range" id="s-sigma" min="0" max="2.5" step="0.1" value="0.0" />
    </div>

    <div class="sec-title">Sensor &amp; Truth Overlays</div>
    <div class="check-grid">
      <label class="check-lbl"><input type="checkbox" id="chk-seis" checked /> Seismic (LHZ)</label>
      <label class="check-lbl"><input type="checkbox" id="chk-gps" checked /> GPS (M₂ Z)</label>
      <label class="check-lbl"><input type="checkbox" id="chk-tunnels" checked /> LA Subways</label>
      <label class="check-lbl"><input type="checkbox" id="chk-rays" /> LA Noise Rays</label>
    </div>

    <div class="sec-title">Calibration &amp; Target Jump</div>
    <div class="fly-grid">
      <button class="fly-btn" onclick="flyTo(39.0, -96.5, 4)">Full CONUS</button>
      <button class="fly-btn" onclick="flyTo(43.5, -93.0, 6)">Midcontinent Rift</button>
      <button class="fly-btn" onclick="flyTo(44.4, -110.6, 6)">Yellowstone</button>
      <button class="fly-btn" onclick="flyLA()">LA Subway Truth</button>
      <button class="fly-btn" onclick="flyTo(37.2, -119.5, 6)">Sierra / Central V.</button>
      <button class="fly-btn" onclick="flyTo(35.8, -89.8, 6)">New Madrid / Gulf</button>
    </div>
  </div>
</div>

<div id="right-drawer" class="panel">
  <div class="drawer-head">
    <div class="drawer-title" id="drawer-title">Top Multi-Modal Anomalies</div>
    <button class="drawer-reset" onclick="showLeaderboard()">Top List</button>
  </div>
  <div id="inspector-body">Loading real geophysical datasets...</div>
</div>

<div id="legend-bar" class="panel">
  <div class="leg-title"><span id="leg-name">HOTBOD Joint Anomaly</span><span id="leg-unit" style="font-family:var(--mono);color:var(--accent);">Z-SCORE</span></div>
  <div class="leg-grad" id="leg-grad"></div>
  <div class="leg-labels"><span id="leg-lo">-2.5</span><span id="leg-mid">0</span><span id="leg-hi">+2.5</span></div>
</div>

<script>
let DATA = null;
let activeLayer = 'joint';
let jointMode = 'signed';
let rasterOverlay = null;
let laRasterOverlay = null;

const map = L.map('map', { zoomControl: false, preferCanvas: true }).setView([39.0, -97.0], 4);
L.control.zoom({ position: 'bottomleft' }).addTo(map);
L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}', {
  maxZoom: 16,
  attribution: 'Tiles &copy; Esri · Data: EarthScope, SCEDC, NGL, NOAA NCEI'
}).addTo(map);
L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Reference/MapServer/tile/{z}/{y}/{x}', {
  maxZoom: 16,
  pane: 'overlayPane',
  opacity: 0.72
}).addTo(map);

const grpSeis = L.layerGroup().addTo(map);
const grpGps = L.layerGroup().addTo(map);
const grpTunnels = L.layerGroup().addTo(map);
const grpRays = L.layerGroup();
const grpLaSta = L.layerGroup().addTo(map);

// Color ramps: diverging blue-cyan (rigid/fast/dense) <-> dark-neutral <-> orange-red (soft/slow/low-density)
function cmapDiverging(t) {
  // t in [-1, +1]: -1 = soft/red-amber, 0 = transparent/slate, +1 = rigid/cyan-blue
  t = Math.max(-1, Math.min(1, t));
  const a = Math.pow(Math.abs(t), 0.72);
  if (t >= 0) {
    return [Math.round(18 + 30 * t), Math.round(155 + 95 * t), Math.round(220 + 35 * t), Math.round(225 * a)];
  } else {
    const m = -t;
    return [Math.round(235 + 20 * m), Math.round(145 - 95 * m), Math.round(45 - 20 * m), Math.round(225 * a)];
  }
}

function cmapHot(t) {
  // t in [0, 1]: dark -> magenta -> amber -> white-gold
  t = Math.max(0, Math.min(1, t));
  const a = Math.pow(t, 0.75);
  let r, g, b;
  if (t < 0.5) {
    const u = t * 2;
    r = 95 + 150 * u; g = 28 + 52 * u; b = 155 + 25 * u;
  } else {
    const u = (t - 0.5) * 2;
    r = 245 + 10 * u; g = 80 + 150 * u; b = 180 - 110 * u;
  }
  return [Math.round(r), Math.round(g), Math.round(b), Math.round(225 * a)];
}

function renderConusCanvas() {
  if (!DATA) return;
  const g = DATA.conus_grid;
  const rows = g.rows, cols = g.cols;
  const cvs = document.createElement('canvas');
  cvs.width = cols; cvs.height = rows;
  const ctx = cvs.getContext('2d');
  const img = ctx.createImageData(cols, rows);
  const d = img.data;

  const ws = parseFloat(document.getElementById('w-speed').value);
  const wa = parseFloat(document.getElementById('w-amp').value);
  const wt = parseFloat(document.getElementById('w-tide').value);
  const wg = parseFloat(document.getElementById('w-grav').value);
  const wSum = Math.max(ws + wa + wt + wg, 0.01);
  const sigMin = parseFloat(document.getElementById('s-sigma').value);

  for (let r = 0; r < rows; r++) {
    const srcR = rows - 1 - r; // north at top of canvas
    for (let c = 0; c < cols; c++) {
      let rgba = [0, 0, 0, 0];
      if (activeLayer === 'joint') {
        const zs = g.z_speed[srcR][c];
        const za = g.z_amp[srcR][c];
        const zt = g.z_tide[srcR][c];
        const zg = g.z_grav[srcR][c];
        if (zs !== null || zg !== null) {
          const vs = zs ?? 0, va = za ?? 0, vt = zt ?? 0, vg = zg ?? 0;
          if (jointMode === 'abs') {
            const sc = Math.sqrt((ws*vs*vs + wa*va*va + wt*vt*vt + wg*vg*vg) / wSum);
            if (sc >= sigMin) rgba = cmapHot(sc / 2.6);
          } else {
            // Rigid/Dense positive: +speed, -amp, +grav, +tide_anomaly_sign
            const sc = (ws * vs - wa * va + wg * vg + wt * vt * 0.5) / wSum;
            if (jointMode === 'rigid') {
              if (sc >= sigMin) rgba = cmapDiverging(sc / 2.2);
            } else {
              if (Math.abs(sc) >= sigMin) rgba = cmapDiverging(sc / 2.2);
            }
          }
        }
      } else if (activeLayer === 'dc_pct') {
        const v = g.dc_pct[srcR][c];
        const ts = Math.abs(g.dc_tstat[srcR][c] ?? 0);
        if (v !== null && ts >= sigMin) rgba = cmapDiverging(v / 3.2);
      } else if (activeLayer === 'amp_db') {
        const v = g.amp_db[srcR][c];
        const ts = Math.abs(g.amp_tstat[srcR][c] ?? 0);
        if (v !== null && ts >= sigMin) rgba = cmapDiverging(-v / 4.5); // warm = amplified soft basin!
      } else if (activeLayer === 'scatter_s') {
        const v = g.scatter_s[srcR][c];
        const z = g.z_scatter[srcR][c] ?? 0;
        if (v !== null && Math.abs(z) >= sigMin) rgba = cmapHot((v - 3.0) / 10.0);
      } else if (activeLayer === 'm2_mm') {
        const v = g.m2_mm[srcR][c];
        const z = g.z_tide[srcR][c] ?? 0;
        if (v !== null && Math.abs(z) >= sigMin) rgba = cmapHot((v - 0.25) / 1.35);
      } else if (activeLayer === 'grav_mgal') {
        const v = g.grav_mgal[srcR][c];
        const z = g.z_grav[srcR][c] ?? 0;
        if (v !== null && Math.abs(z) >= sigMin) rgba = cmapDiverging(v / 48.0);
      }
      const idx = (r * cols + c) * 4;
      d[idx] = rgba[0]; d[idx+1] = rgba[1]; d[idx+2] = rgba[2]; d[idx+3] = rgba[3];
    }
  }
  ctx.putImageData(img, 0, 0);

  const bounds = [[g.lat_min, g.lon_min], [g.lat_max, g.lon_max]];
  const op = parseFloat(document.getElementById('s-opacity').value);
  const url = cvs.toDataURL();
  if (rasterOverlay) map.removeLayer(rasterOverlay);
  if (activeLayer !== 'la_urban') {
    rasterOverlay = L.imageOverlay(url, bounds, { opacity: op, interactive: false }).addTo(map);
  }
  renderLaCanvas(op);
  updateLegend();
}

function renderLaCanvas(op) {
  const lg = DATA.la_grid;
  const rows = lg.rows, cols = lg.cols;
  const cvs = document.createElement('canvas');
  cvs.width = cols; cvs.height = rows;
  const ctx = cvs.getContext('2d');
  const img = ctx.createImageData(cols, rows);
  const d = img.data;
  for (let r = 0; r < rows; r++) {
    const srcR = rows - 1 - r;
    for (let c = 0; c < cols; c++) {
      const v = lg.v_kms[srcR][c];
      let rgba = [0, 0, 0, 0];
      if (v !== null) {
        // 0.95 km/s (deep soft LA basin) -> warm red; 1.55 km/s (hard crystalline mountain margins) -> cyan
        rgba = cmapDiverging((v - 1.25) / 0.30);
      }
      const idx = (r * cols + c) * 4;
      d[idx] = rgba[0]; d[idx+1] = rgba[1]; d[idx+2] = rgba[2]; d[idx+3] = rgba[3];
    }
  }
  ctx.putImageData(img, 0, 0);
  if (laRasterOverlay) map.removeLayer(laRasterOverlay);
  if (activeLayer === 'la_urban') {
    laRasterOverlay = L.imageOverlay(cvs.toDataURL(), [[lg.lat_min, lg.lon_min], [lg.lat_max, lg.lon_max]], { opacity: op, interactive: false }).addTo(map);
  }
}

function updateLegend() {
  const nameEl = document.getElementById('leg-name');
  const unitEl = document.getElementById('leg-unit');
  const gradEl = document.getElementById('leg-grad');
  const loEl = document.getElementById('leg-lo');
  const midEl = document.getElementById('leg-mid');
  const hiEl = document.getElementById('leg-hi');
  const divGrad = 'linear-gradient(90deg, #ff3c18 0%, #f5922e 26%, rgba(30,45,68,0.4) 50%, #16b8f2 74%, #3ef0ff 100%)';
  const hotGrad = 'linear-gradient(90deg, #1b1630 0%, #9b269c 40%, #f55c82 70%, #ffd875 100%)';

  const specs = {
    joint: jointMode === 'abs'
      ? ['HOTBOD Total |Anomaly|', 'RMS Z-SCORE', hotGrad, '0.0 σ', '1.3 σ', '2.6+ σ']
      : ['HOTBOD Joint Index', 'Z-SCORE', divGrad, '-2.2 (Soft/Low-ρ)', '0', '+2.2 (Rigid/Dense)'],
    dc_pct: ['Multi-Quake Speed Error (δc/c)', '% vs REF', divGrad, '-3.2% (Slow/Soft)', '0%', '+3.2% (Fast/Rigid)'],
    amp_db: ['Multi-Quake Site Amplification', 'RESONANCE dB', divGrad, '+4.5 dB (Soft Basin)', '0 dB', '-4.5 dB (Stiff Rock)'],
    scatter_s: ['Azimuthal Arrival Scatter', 'σ(δτ) SEC', hotGrad, '3 s (Uniform)', '8 s', '13+ s (Sharp Edge)'],
    m2_mm: ['GPS M₂ Body-Tide Residual', 'AMPLITUDE mm', hotGrad, '0.25 mm', '0.9 mm', '1.6+ mm'],
    grav_mgal: ['NOAA 4 km Isostatic Gravity', 'mGal', divGrad, '-48 (Low-ρ Basin)', '0', '+48 (Dense Rift/Ore)'],
    la_urban: ['LA Ambient Rayleigh Velocity', '1.8–7.1 s km/s', divGrad, '0.95 km/s (Soft Basin)', '1.25', '1.55+ km/s (Hard Rock)'],
  };
  const s = specs[activeLayer];
  nameEl.textContent = s[0]; unitEl.textContent = s[1]; gradEl.style.background = s[2];
  loEl.textContent = s[3]; midEl.textContent = s[4]; hiEl.textContent = s[5];
}

function flyTo(lat, lon, zoom) {
  map.flyTo([lat, lon], zoom, { duration: 1.0 });
}

function flyLA() {
  setActiveLayer('la_urban');
  document.getElementById('chk-tunnels').checked = true;
  document.getElementById('chk-rays').checked = true;
  if (!map.hasLayer(grpTunnels)) map.addLayer(grpTunnels);
  if (!map.hasLayer(grpRays)) map.addLayer(grpRays);
  map.flyTo([34.045, -118.29], 11, { duration: 1.1 });
}

function setActiveLayer(layer) {
  activeLayer = layer;
  document.querySelectorAll('.layer-btn').forEach(b => b.classList.toggle('active', b.dataset.layer === layer));
  document.getElementById('joint-controls').style.display = (layer === 'joint') ? 'block' : 'none';
  renderConusCanvas();
}

function drawAzimuthPolar(obs) {
  const cvs = document.getElementById('polar-canvas');
  if (!cvs) return;
  const dpr = window.devicePixelRatio || 1;
  const W = cvs.clientWidth, H = cvs.clientHeight;
  cvs.width = W * dpr; cvs.height = H * dpr;
  const ctx = cvs.getContext('2d');
  ctx.scale(dpr, dpr);

  const cx = W / 2, cy = H / 2 + 4, R = Math.min(W, H) * 0.37;
  ctx.clearRect(0, 0, W, H);

  // Rings: inner = -15s (fast/early), middle = 0s (model), outer = +15s (slow/late)
  [0.38, 0.69, 1.0].forEach((f, idx) => {
    ctx.beginPath(); ctx.arc(cx, cy, R * f, 0, Math.PI * 2);
    ctx.strokeStyle = idx === 1 ? 'rgba(246,182,85,0.45)' : 'rgba(110,145,188,0.25)';
    ctx.setLineDash(idx === 1 ? [4, 3] : []);
    ctx.lineWidth = idx === 1 ? 1.4 : 1;
    ctx.stroke();
  });
  ctx.setLineDash([]);
  // Compass axes
  ctx.strokeStyle = 'rgba(110,145,188,0.22)';
  ctx.beginPath(); ctx.moveTo(cx - R, cy); ctx.lineTo(cx + R, cy); ctx.moveTo(cx, cy - R); ctx.lineTo(cx, cy + R); ctx.stroke();

  ctx.fillStyle = '#8aa8cc'; ctx.font = '600 10px monospace'; ctx.textAlign = 'center';
  ctx.fillText('N', cx, cy - R - 6); ctx.fillText('S', cx, cy + R + 12);
  ctx.fillText('E', cx + R + 10, cy + 3); ctx.fillText('W', cx - R - 10, cy + 3);

  // Plot every earthquake's arrival error along its back-azimuth
  obs.forEach(o => {
    const ang = (o.baz - 90) * Math.PI / 180;
    const norm = Math.max(-1, Math.min(1, o.dtau / 16.0));
    const r = R * (0.69 + norm * 0.31); // inside dashed ring = EARLY/FAST, outside = LATE/SLOW
    const x = cx + r * Math.cos(ang), y = cy + r * Math.sin(ang);
    ctx.beginPath(); ctx.moveTo(cx + R*0.69*Math.cos(ang), cy + R*0.69*Math.sin(ang)); ctx.lineTo(x, y);
    ctx.strokeStyle = o.dtau < 0 ? 'rgba(62,226,255,0.65)' : 'rgba(255,122,74,0.65)';
    ctx.lineWidth = 1.6; ctx.stroke();

    ctx.beginPath(); ctx.arc(x, y, 3.8, 0, Math.PI * 2);
    ctx.fillStyle = o.dtau < 0 ? '#4ceeff' : '#ff8a4c';
    ctx.fill();
  });

  ctx.fillStyle = '#5ceeff'; ctx.font = '600 10px monospace'; ctx.textAlign = 'left';
  ctx.fillText('● Inside: Early (Fast)', 8, 14);
  ctx.fillStyle = '#ff9460'; ctx.textAlign = 'right';
  ctx.fillText('● Outside: Late (Slow)', W - 8, 14);
}

function inspectSeismic(s) {
  document.getElementById('drawer-title').textContent = `SEISMIC · ${s.code}`;
  const isRigid = s.hotbod_rigid_z >= 0;
  document.getElementById('inspector-body').innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
      <span style="font-family:var(--mono);color:var(--muted);">${s.lat.toFixed(3)}°, ${s.lon.toFixed(3)}°</span>
      <span class="badge ${isRigid ? 'badge-rigid' : 'badge-soft'}">${isRigid ? 'RIGID / DENSE' : 'SOFT / LOW-ρ'} (${s.hotbod_rigid_z >= 0 ? '+' : ''}${s.hotbod_rigid_z}σ)</span>
    </div>
    <div class="kv-grid">
      <div class="kv"><div class="kv-k">Earthquakes Stacked</div><div class="kv-v">${s.n_quakes} quakes</div></div>
      <div class="kv"><div class="kv-k">Phase Speed δc/c</div><div class="kv-v" style="color:${s.dc_pct>=0?'#5ceeff':'#ff9460'}">${s.dc_pct>=0?'+':''}${s.dc_pct}%</div></div>
      <div class="kv"><div class="kv-k">Mean Arrival Error</div><div class="kv-v">${s.dtau_mean_s>=0?'+':''}${s.dtau_mean_s} ± ${s.dtau_std_s} s</div></div>
      <div class="kv"><div class="kv-k">Site Amplification</div><div class="kv-v">${s.amp_mean_db>=0?'+':''}${s.amp_mean_db} dB (${s.amp_tstat>=0?'+':''}${s.amp_tstat}σ)</div></div>
      <div class="kv"><div class="kv-k">NOAA Gravity</div><div class="kv-v">${s.grav_mgal !== null ? (s.grav_mgal>=0?'+':'')+s.grav_mgal+' mGal' : 'N/A'}</div></div>
      <div class="kv"><div class="kv-k">Local GPS M₂ Tide</div><div class="kv-v">${s.m2_mm !== null ? s.m2_mm+' mm' : 'N/A'}</div></div>
    </div>
    <div class="sec-title" style="margin-top:8px;">Azimuthal Prediction Error Polar Rose (${s.n_quakes} Quakes)</div>
    <canvas id="polar-canvas"></canvas>
    <div class="res-box">
      <b>Resolution Budget (50 s Rayleigh):</b> Wavelength λ ≈ 190 km (resolves ~60–100 km cratons, rifts, batholiths &amp; mineral belts).
      Directional scatter <b>σ = ${s.az_scatter_s} s</b> flags sharp lateral boundaries.
      For <b>30 m tunnel / silo</b> scale, zoom to the <b>LA Subway Truth</b> testbed where higher-frequency local waves &amp; urban DAS scaling are shown.
    </div>
  `;
  requestAnimationFrame(() => drawAzimuthPolar(s.obs));
}

function inspectGps(g) {
  document.getElementById('drawer-title').textContent = `GPS BODY-TIDE · ${g.sta}`;
  document.getElementById('inspector-body').innerHTML = `
    <div style="font-family:var(--mono);color:var(--muted);margin-bottom:8px;">${g.lat.toFixed(4)}°, ${g.lon.toFixed(4)}° · ${g.n_epochs.toLocaleString()} 5-min epochs (2025)</div>
    <div class="kv-grid">
      <div class="kv"><div class="kv-k">M₂ Lunar Residual</div><div class="kv-v" style="color:var(--magenta);">${g.m2_amp_mm} ± ${g.sig_mm} mm</div></div>
      <div class="kv"><div class="kv-k">Detection SNR</div><div class="kv-v" style="color:${g.snr_m2>=3?'#5ceeff':'#c0d0e8'}">${g.snr_m2} σ</div></div>
      <div class="kv"><div class="kv-k">M₂ Phase Lag</div><div class="kv-v">${g.m2_phase_deg}°</div></div>
      <div class="kv"><div class="kv-k">O₁ Diurnal Residual</div><div class="kv-v">${g.o1_amp_mm} mm</div></div>
    </div>
    <div class="res-box">
      <b>Superglue-on-a-Balloon Residual:</b> Extracted directly from NGL IGS20 5-minute kinematic vertical (Z) GPS after 1D IERS body tide + FES2014b ocean loading removal.
      Pure lunar M₂ (12.4206 h) is decoupled from GPS orbital/solar artifacts.
    </div>
  `;
}

function inspectLaStation(s) {
  document.getElementById('drawer-title').textContent = `LA URBAN · ${s.code}`;
  document.getElementById('inspector-body').innerHTML = `
    <div style="font-family:var(--mono);color:var(--muted);margin-bottom:8px;">${s.lat.toFixed(4)}°, ${s.lon.toFixed(4)}° · SCEDC 100 Hz HHZ</div>
    <div class="kv-grid">
      <div class="kv"><div class="kv-k">Shallow Speed (2–7 s)</div><div class="kv-v" style="color:${s.v_shallow_kms>1.9?'#5ceeff':'#ff9460'}">${s.v_shallow_kms} km/s</div></div>
      <div class="kv"><div class="kv-k">Nearest Subway Tunnel</div><div class="kv-v" style="color:var(--accent);">${s.tunnel_dist_km} km</div></div>
      <div class="kv"><div class="kv-k">Urban HF Site (0.8–4 Hz)</div><div class="kv-v">${s.hf_site_db>=0?'+':''}${s.hf_site_db} dB</div></div>
      <div class="kv"><div class="kv-k">Ambient Noise Pairs</div><div class="kv-v">${s.n_rays} rays</div></div>
    </div>
    <div class="res-box">
      <b>Subway Tunnel / Silo Calibration Physics:</b><br/>
      • <b>2–7 s ambient noise</b> (shown): λ ≈ 3–12 km → resolves the <b>LA sedimentary basin</b> vs. Santa Monica Mtns hard rock.<br/>
      • <b>1–4 Hz urban band</b>: λ ≈ 150–600 m → resolves fault zones &amp; shallow basins.<br/>
      • <b>10–50 m subway tunnel / silo</b>: requires <b>15–50 Hz</b> waves (λ ≈ 10–40 m) with <b>&lt; 25 m sensor spacing</b> (e.g. dark telecom fiber DAS right along the street!).
    </div>
  `;
}

function showLeaderboard() {
  if (!DATA) return;
  document.getElementById('drawer-title').textContent = 'Top Multi-Modal Anomalies';
  const html = DATA.leaderboard.map(a => `
    <div class="anom-card" onclick="jumpStation('${a.code}')">
      <div class="anom-top">
        <span class="anom-code">${a.code}</span>
        <span class="badge ${a.score >= 0 ? 'badge-rigid' : 'badge-soft'}">${a.kind} ${a.score >= 0 ? '+' : ''}${a.score}σ</span>
      </div>
      <div class="anom-sub">δc/c ${a.dc_pct>=0?'+':''}${a.dc_pct}% · Amp ${a.amp_db>=0?'+':''}${a.amp_db} dB · Grav ${a.grav_mgal ?? '--'} mGal · M₂ ${a.m2_mm ?? '--'} mm</div>
    </div>
  `).join('');
  document.getElementById('inspector-body').innerHTML =
    `<div style="font-size:11px;color:var(--muted);margin-bottom:8px;">Click any ranked anomaly or map pin to inspect its multi-quake azimuthal error rose and tidal/gravity metrics.</div>` + html;
}

function jumpStation(code) {
  const s = DATA.seismic_stations.find(x => x.code === code);
  if (!s) return;
  map.flyTo([s.lat, s.lon], 7, { duration: 0.9 });
  inspectSeismic(s);
}

async function init() {
  const res = await fetch('hotbod_data.json');
  DATA = await res.json();

  document.getElementById('st-quakes').textContent = DATA.meta.n_quakes;
  document.getElementById('st-rays').textContent = DATA.meta.n_raypaths.toLocaleString();
  document.getElementById('st-gps').textContent = DATA.meta.n_gps_stations;

  // Populate seismic station pins
  DATA.seismic_stations.forEach(s => {
    const col = s.hotbod_rigid_z >= 0 ? '#52e6ff' : '#ff8c4c';
    const r = 4.2 + Math.min(Math.abs(s.hotbod_rigid_z) * 1.4, 4.0);
    L.circleMarker([s.lat, s.lon], {
      radius: r, color: '#08101c', weight: 1.2, fillColor: col, fillOpacity: 0.88
    }).bindTooltip(`<b>${s.code}</b> · ${s.n_quakes} quakes · δc/c ${s.dc_pct>=0?'+':''}${s.dc_pct}% · Joint ${s.hotbod_rigid_z>=0?'+':''}${s.hotbod_rigid_z}σ`)
      .on('click', () => inspectSeismic(s))
      .addTo(grpSeis);
  });

  // Populate GPS M2 pins
  DATA.gps_stations.forEach(g => {
    const hi = g.snr_m2 >= 3.0;
    L.circleMarker([g.lat, g.lon], {
      radius: hi ? 4.2 : 2.8, color: '#14091b', weight: 1,
      fillColor: hi ? '#ff5da2' : '#9478a8', fillOpacity: hi ? 0.90 : 0.55
    }).bindTooltip(`<b>GPS ${g.sta}</b> · M₂ ${g.m2_amp_mm}±${g.sig_mm} mm (${g.snr_m2}σ)`)
      .on('click', () => inspectGps(g))
      .addTo(grpGps);
  });

  // Populate LA Metro Subway Ground-Truth Tunnels
  L.geoJSON(DATA.la_tunnels, {
    style: { color: '#ffe14d', weight: 3.5, opacity: 0.92, dashArray: '7, 4' },
    onEachFeature: (feat, layer) => layer.bindTooltip(`<b>SUBWAY TUNNEL TRUTH:</b> ${feat.properties.name}`)
  }).addTo(grpTunnels);

  // Populate LA ambient noise rays
  DATA.la_rays.forEach(r => {
    const col = r.v_kms >= 1.25 ? '#3ee2ff' : '#ff7b47';
    L.polyline([[r.lat1, r.lon1], [r.lat2, r.lon2]], { color: col, weight: 1.5, opacity: 0.45 })
      .bindTooltip(`Ambient Noise Ray ${r.s1}↔${r.s2}: <b>${r.v_kms} km/s</b> (${r.dist_km} km, SNR ${r.snr})`)
      .addTo(grpRays);
  });

  // Populate LA urban stations
  DATA.la_stations.forEach(s => {
    L.circleMarker([s.lat, s.lon], {
      radius: 5.5, color: '#07101c', weight: 1.5,
      fillColor: s.v_shallow_kms >= 1.25 ? '#4cf2ff' : '#ff7842', fillOpacity: 0.95
    }).bindTooltip(`<b>${s.code}</b> · v=${s.v_shallow_kms} km/s · Tunnel dist: ${s.tunnel_dist_km} km`)
      .on('click', () => inspectLaStation(s))
      .addTo(grpLaSta);
  });

  renderConusCanvas();
  showLeaderboard();
}

// Wire controls
document.querySelectorAll('.layer-btn').forEach(b => b.addEventListener('click', () => setActiveLayer(b.dataset.layer)));
document.querySelectorAll('.pill').forEach(p => p.addEventListener('click', () => {
  jointMode = p.dataset.mode;
  document.querySelectorAll('.pill').forEach(x => x.classList.toggle('active', x === p));
  renderConusCanvas();
}));

[['w-speed','v-ws'], ['w-amp','v-wa'], ['w-tide','v-wt'], ['w-grav','v-wg']].forEach(([id, vid]) => {
  document.getElementById(id).addEventListener('input', e => {
    document.getElementById(vid).textContent = parseFloat(e.target.value).toFixed(2);
    renderConusCanvas();
  });
});
document.getElementById('s-opacity').addEventListener('input', e => {
  document.getElementById('v-op').textContent = Math.round(parseFloat(e.target.value)*100) + '%';
  renderConusCanvas();
});
document.getElementById('s-sigma').addEventListener('input', e => {
  document.getElementById('v-sig').textContent = parseFloat(e.target.value).toFixed(1) + ' σ';
  renderConusCanvas();
});

const toggleMap = [
  ['chk-seis', grpSeis], ['chk-gps', grpGps], ['chk-tunnels', grpTunnels], ['chk-rays', grpRays]
];
toggleMap.forEach(([id, grp]) => {
  document.getElementById(id).addEventListener('change', e => {
    if (e.target.checked) map.addLayer(grp); else map.removeLayer(grp);
  });
});

init();
</script>
</body>
</html>
"""


def serve_explorer(port: int = 8765) -> None:
    handler = lambda *a, **kw: http.server.SimpleHTTPRequestHandler(*a, directory=str(EXPLORER_DIR), **kw)
    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.TCPServer(("127.0.0.1", port), handler) as httpd:
        print(f"HOTBOD Explorer live at http://127.0.0.1:{port}  (Ctrl+C to stop)", flush=True)
        httpd.serve_forever()


def main() -> None:
    ap = argparse.ArgumentParser(description="Build & serve the interactive HOTBOD flat-map anomaly explorer")
    ap.add_argument("--n-quakes", type=int, default=24)
    ap.add_argument("--n-gps", type=int, default=240)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--build-only", action="store_true")
    args = ap.parse_args()

    build_explorer_bundle(n_quakes=args.n_quakes, n_gps=args.n_gps)
    if not args.build_only:
        serve_explorer(port=args.port)


if __name__ == "__main__":
    main()
