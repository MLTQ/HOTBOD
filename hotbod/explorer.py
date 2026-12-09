#!/usr/bin/env python3
"""
HOTBOD v0.3 High-Fidelity Multi-Region Interactive Flat-Map Anomaly Explorer.

Exports per-region high-resolution bundles (`region_conus.json`, `region_germany.json`,
`region_china.json`, `la_urban.json`) plus a self-contained dark-mode interactive web app
(`output/explorer/index.html`) featuring:
  - One-click region switching: USA (CONUS), Germany & Central Europe, China & East Asia
  - Dual-band 3D Depth Slicing (18-40s Shallow Crust vs 40-90s Deep Lithosphere)
  - Native High-Res NOAA 4 km Isostatic Gravity + 60 km High-Pass Local Gravity Residual
  - Dense NGL 5-minute GPS M2 Body-Tide Residuals
  - Automated Multi-Modal Target Cueing (T-01..T-12 reticles) & Cave/Karst/Ore/Subway Truth
  - Azimuthal Multi-Quake Error Polar Rose on every seismic station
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
from .das_imperial import process_imperial_valley_das
from .das_ridgecrest import fetch_ridgecrest_das
from .fusion_metric import compute_fused_void_index, robust_z
from .geo import OUTPUT_DIR
from .insar import build_insar_explorer_assets, sample_statewide_insar_onto_grid
from .regional_engine import REGIONS, solve_region

EXPLORER_DIR = OUTPUT_DIR / "explorer"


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


def export_region_json(region_key: str) -> dict[str, Any]:
    sol = solve_region(region_key)
    spec = REGIONS[region_key]
    glat_1d = sol["glat_1d"].astype(np.float64)
    glon_1d = sol["glon_1d"].astype(np.float64)
    cov_mask = sol["cov_mask"].astype(bool)
    has_grav = bool(sol["has_gravity"])

    stations = json.loads(str(sol["stations_json"]))
    gps = json.loads(str(sol["gps_json"]))
    targets = json.loads(str(sol["targets_json"]))
    landmarks = json.loads(str(sol["landmarks_json"]))

    # Sample live 100m California Sentinel-1 InSAR onto the California grid for 5-modality VDI fusion!
    has_insar = region_key == "california"
    z_insar = None
    if has_insar:
        insar_disp, insar_hp = sample_statewide_insar_onto_grid(glat_1d, glon_1d)
        # Negative high-pass InSAR (subsidence bowl) -> negative z_insar -> positive void evidence in VDI!
        z_insar = robust_z(0.60 * insar_hp + 0.40 * insar_disp, cov_mask)

    # Compute unified HOTBOD Fused Void & Deflection Error Index (VDI) + Multi-Modal Concordance C(x)
    vdi_grid, conc_grid = compute_fused_void_index(
        sol["z_speed"].astype(np.float32),
        sol["z_amp"].astype(np.float32),
        sol["z_tide"].astype(np.float32),
        sol["z_scatter"].astype(np.float32),
        sol["z_grav"].astype(np.float32) if has_grav else None,
    )
    if z_insar is not None:
        # Blend orbital InSAR subsidence-bowl evidence where radar pixels exist!
        insar_ok = np.isfinite(insar_hp)
        vdi_grid = np.where(insar_ok, 0.72 * vdi_grid + 0.28 * (-z_insar), vdi_grid).astype(np.float32)
    # Enrich targets with concordance % and VDI polarity
    for t in targets:
        gi = int(np.clip(round((t["lat"] - glat_1d[0]) / (glat_1d[1] - glat_1d[0])), 0, len(glat_1d) - 1))
        gj = int(np.clip(round((t["lon"] - glon_1d[0]) / (glon_1d[1] - glon_1d[0])), 0, len(glon_1d) - 1))
        t["vdi"] = round(float(vdi_grid[gi, gj]), 2)
        t["concordance"] = round(float(conc_grid[gi, gj]) * 100.0, 0)

    payload = {
        "key": region_key,
        "name": spec.name,
        "center": [round(0.5 * (spec.lat_min + spec.lat_max), 3), round(0.5 * (spec.lon_min + spec.lon_max), 3)],
        "default_zoom": spec.default_zoom,
        "has_gravity": has_grav,
        "has_insar": has_insar,
        "meta": {
            "n_quakes": int(sol["n_quakes"]),
            "n_shallow_quakes": int(sol["n_shallow_quakes"]),
            "n_seismic_stations": len(stations),
            "n_raypaths": int(sum(s["n_quakes"] for s in stations)),
            "n_gps_stations": len(gps),
            "n_gps_3sigma": int(sum(1 for g in gps if g["snr_m2"] >= 3.0)),
            "n_targets": len(targets),
        },
        "grid": {
            "lat_min": float(glat_1d[0]),
            "lat_max": float(glat_1d[-1]),
            "lon_min": float(glon_1d[0]),
            "lon_max": float(glon_1d[-1]),
            "rows": int(len(glat_1d)),
            "cols": int(len(glon_1d)),
            "vdi": pack_grid(vdi_grid, cov_mask, 2),
            "concordance": pack_grid(conc_grid, cov_mask, 2),
            "dc_pct": pack_grid(sol["dc_med"], cov_mask, 2),
            "sh_dc_pct": pack_grid(sol["sh_dc_med"], cov_mask, 2),
            "crust_slice": pack_grid(sol["crust_slice"], cov_mask, 2),
            "dc_tstat": pack_grid(sol["dc_tstat"], cov_mask, 2),
            "amp_db": pack_grid(sol["amp_med"], cov_mask, 2),
            "amp_tstat": pack_grid(sol["amp_tstat"], cov_mask, 2),
            "scatter_s": pack_grid(sol["scatter_grid"], cov_mask, 2),
            "m2_mm": pack_grid(sol["m2_grid_mm"], cov_mask, 2),
            "grav_mgal": pack_grid(sol["grav_mgal"], None, 1) if has_grav else None,
            "grav_hp_mgal": pack_grid(sol["grav_hp_mgal"], None, 1) if has_grav else None,
            "z_speed": pack_grid(sol["z_speed"], cov_mask, 2),
            "z_amp": pack_grid(sol["z_amp"], cov_mask, 2),
            "z_tide": pack_grid(sol["z_tide"], cov_mask, 2),
            "z_grav": pack_grid(sol["z_grav"], None, 2) if has_grav else None,
            "z_insar": pack_grid(z_insar, cov_mask, 2) if z_insar is not None else None,
            "z_scatter": pack_grid(sol["z_scatter"], cov_mask, 2),
        },
        "seismic_stations": stations,
        "gps_stations": gps,
        "targets": targets,
        "landmarks": landmarks,
    }
    out_p = EXPLORER_DIR / f"region_{region_key}.json"
    out_p.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(f"Exported {out_p.name} ({out_p.stat().st_size / 1e6:.2f} MB)")
    return {"key": region_key, "name": spec.name, "meta": payload["meta"]}


def build_explorer_bundle(regions: list[str] | None = None) -> Path:
    EXPLORER_DIR.mkdir(parents=True, exist_ok=True)
    reg_keys = regions or ["conus", "california", "germany", "china"]

    manifest_regions = []
    for rk in reg_keys:
        manifest_regions.append(export_region_json(rk))

    # Export LA urban ambient-noise + subway-tunnel truth overlay
    la = run_la_ambient_noise()
    la_payload = {
        "la_grid": {
            "lat_min": float(la["la_lat_1d"][0]),
            "lat_max": float(la["la_lat_1d"][-1]),
            "lon_min": float(la["la_lon_1d"][0]),
            "lon_max": float(la["la_lon_1d"][-1]),
            "rows": int(len(la["la_lat_1d"])),
            "cols": int(len(la["la_lon_1d"])),
            "v_kms": pack_grid(la["v_grid_kms"], None, 2),
        },
        "la_stations": json.loads(str(la["stations_json"])),
        "la_rays": json.loads(str(la["rays_json"])),
        "la_tunnels": json.loads(str(la["tunnels_json"])),
    }
    (EXPLORER_DIR / "la_urban.json").write_text(json.dumps(la_payload, separators=(",", ":")), encoding="utf-8")

    # Export real Caltech Ridgecrest 16m Dark-Fiber DAS dataset
    das = fetch_ridgecrest_das(stride=2)
    das_payload = {
        "dx_m": float(das["dx_m"]),
        "length_km": float(das["length_km"]),
        "n_channels": int(das["n_channels"]),
        "channels": json.loads(str(das["channels_json"])),
        "targets": json.loads(str(das["targets_json"])),
    }
    (EXPLORER_DIR / "das_ridgecrest.json").write_text(json.dumps(das_payload, separators=(",", ":")), encoding="utf-8")

    # Export real LBNL Imperial Valley 4m-native Dark-Fiber DAS dataset
    iv = process_imperial_valley_das(ch_stride=4)
    iv_payload = {
        "dx_m": float(iv["dx_m"]),
        "native_dx_m": float(iv["native_dx_m"]),
        "length_km": float(iv["length_km"]),
        "n_channels": int(iv["n_channels"]),
        "channels": json.loads(str(iv["channels_json"])),
        "targets": json.loads(str(iv["targets_json"])),
    }
    (EXPLORER_DIR / "das_imperial.json").write_text(json.dumps(iv_payload, separators=(",", ":")), encoding="utf-8")

    # Export live orbital Sentinel-1 InSAR assets (statewide CA + 100m LA & Ridgecrest patches + bowls)
    build_insar_explorer_assets()

    (EXPLORER_DIR / "manifest.json").write_text(json.dumps({"regions": manifest_regions}, indent=2), encoding="utf-8")
    (EXPLORER_DIR / "index.html").write_text(INDEX_HTML, encoding="utf-8")
    print(f"HOTBOD v0.6 Multi-Region + Dual DAS + 100m Sentinel-1 InSAR Explorer built at {EXPLORER_DIR / 'index.html'}")
    return EXPLORER_DIR


INDEX_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>HOTBOD v0.6 · Fused VDI + Dual Dark-Fiber DAS + 100m Orbital Sentinel-1 InSAR</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
  :root {
    --bg: #070b13;
    --panel: rgba(11, 17, 29, 0.93);
    --border: rgba(88, 122, 166, 0.30);
    --text: #e6eefc;
    --muted: #8ca5c6;
    --accent: #f6b655;
    --cyan: #3ee2ff;
    --magenta: #f45ca0;
    --green: #42e89c;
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
    box-shadow: 0 10px 34px rgba(0, 0, 0, 0.58);
  }
  #region-bar {
    top: 14px; left: 50%; transform: translateX(-50%);
    display: flex; flex-wrap: wrap; justify-content: center; gap: 5px;
    padding: 6px 8px; align-items: center; max-width: calc(100vw - 728px);
  }
  .reg-btn {
    padding: 5px 9px; font-size: 10.5px; font-weight: 700; letter-spacing: 0.03em;
    background: rgba(18, 28, 45, 0.75); border: 1px solid var(--border);
    border-radius: 6px; color: var(--muted); cursor: pointer; transition: all 0.14s; white-space: nowrap;
  }
  .reg-btn:hover { color: #fff; border-color: var(--cyan); }
  .reg-btn.active {
    background: rgba(246, 182, 85, 0.18); border-color: var(--accent); color: var(--accent);
  }

  #left-dock {
    top: 14px; left: 14px; bottom: 14px; width: 336px;
    display: flex; flex-direction: column; overflow: hidden;
  }
  .dock-header { padding: 12px 15px 10px; border-bottom: 1px solid var(--border); }
  .brand { font-size: 18px; font-weight: 800; letter-spacing: 0.08em; color: #f5f9ff; }
  .brand span { color: var(--accent); }
  .subtitle { font-size: 10.5px; color: var(--muted); margin-top: 2px; }
  .stats-row { display: grid; grid-template-columns: repeat(4, 1fr); gap: 5px; margin-top: 9px; }
  .stat-chip {
    background: rgba(20, 32, 52, 0.72); border: 1px solid rgba(90, 126, 172, 0.22);
    border-radius: 6px; padding: 5px 4px; text-align: center;
  }
  .stat-val { font-family: var(--mono); font-size: 12px; font-weight: 700; color: var(--cyan); }
  .stat-lbl { font-size: 8.8px; color: var(--muted); text-transform: uppercase; margin-top: 1px; }

  .dock-scroll { flex: 1; overflow-y: auto; padding: 11px 14px; }
  .dock-scroll::-webkit-scrollbar { width: 5px; }
  .dock-scroll::-webkit-scrollbar-thumb { background: rgba(120, 152, 192, 0.3); border-radius: 4px; }

  .sec-title {
    font-size: 10px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.09em;
    color: var(--accent); margin: 11px 0 6px;
  }
  .sec-title:first-child { margin-top: 0; }

  .layer-btn {
    width: 100%; text-align: left; padding: 7px 9px; margin-bottom: 4px;
    background: rgba(18, 28, 45, 0.65); border: 1px solid rgba(86, 118, 160, 0.22);
    border-radius: 6px; color: var(--text); cursor: pointer; transition: all 0.14s;
    display: flex; justify-content: space-between; align-items: center;
  }
  .layer-btn:hover { background: rgba(30, 46, 72, 0.85); border-color: rgba(126, 168, 224, 0.45); }
  .layer-btn.active {
    background: rgba(34, 56, 86, 0.92); border-color: var(--accent);
    box-shadow: inset 3px 0 0 var(--accent);
  }
  .layer-btn.disabled { opacity: 0.36; pointer-events: none; }
  .layer-name { font-size: 12px; font-weight: 600; }
  .layer-tag { font-family: var(--mono); font-size: 9.5px; color: var(--muted); }

  .mode-pills { display: grid; grid-template-columns: repeat(3, 1fr); gap: 5px; margin: 5px 0 7px; }
  .pill {
    padding: 5px 4px; font-size: 9.5px; font-weight: 700; text-align: center;
    background: rgba(18, 28, 45, 0.7); border: 1px solid var(--border); border-radius: 6px;
    color: var(--muted); cursor: pointer;
  }
  .pill.active { background: rgba(246, 182, 85, 0.16); border-color: var(--accent); color: var(--accent); }

  .slider-row { margin: 6px 0; }
  .slider-hdr { display: flex; justify-content: space-between; font-size: 10.8px; color: #c4d7f0; margin-bottom: 2px; }
  .slider-hdr span.val { font-family: var(--mono); color: var(--cyan); }
  input[type=range] { width: 100%; accent-color: var(--accent); cursor: pointer; height: 4px; }

  .check-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 5px; margin-top: 4px; }
  .check-lbl {
    display: flex; align-items: center; gap: 5px; font-size: 11px; color: #c8daf0;
    background: rgba(18, 28, 45, 0.55); border: 1px solid rgba(86, 118, 160, 0.2);
    border-radius: 6px; padding: 5px 7px; cursor: pointer;
  }
  .check-lbl input { accent-color: var(--cyan); }

  #right-drawer {
    top: 14px; right: 14px; bottom: 72px; width: 360px;
    display: flex; flex-direction: column; overflow: hidden;
  }
  .drawer-head {
    padding: 11px 14px; border-bottom: 1px solid var(--border);
    display: flex; justify-content: space-between; align-items: center;
  }
  .drawer-title { font-size: 12.5px; font-weight: 700; letter-spacing: 0.05em; text-transform: uppercase; color: var(--cyan); }
  .drawer-reset {
    font-size: 10px; color: var(--muted); background: none; border: 1px solid var(--border);
    border-radius: 5px; padding: 3px 7px; cursor: pointer;
  }
  .drawer-reset:hover { color: #fff; border-color: var(--cyan); }
  #inspector-body { flex: 1; overflow-y: auto; padding: 11px 13px; font-size: 12px; }
  #inspector-body::-webkit-scrollbar { width: 5px; }
  #inspector-body::-webkit-scrollbar-thumb { background: rgba(120, 152, 192, 0.3); border-radius: 4px; }

  .anom-card {
    padding: 8px 10px; margin-bottom: 6px; border-radius: 7px; cursor: pointer;
    background: rgba(18, 28, 45, 0.65); border: 1px solid rgba(86, 118, 160, 0.22);
  }
  .anom-card:hover { border-color: var(--accent); background: rgba(26, 40, 64, 0.85); }
  .anom-top { display: flex; justify-content: space-between; align-items: center; }
  .anom-code { font-family: var(--mono); font-weight: 700; font-size: 12px; }
  .badge { font-family: var(--mono); font-size: 9.5px; padding: 2px 6px; border-radius: 4px; font-weight: 700; }
  .badge-rigid { background: rgba(56, 200, 255, 0.18); color: #6ce6ff; border: 1px solid rgba(56, 200, 255, 0.4); }
  .badge-soft { background: rgba(255, 116, 72, 0.18); color: #ff9a68; border: 1px solid rgba(255, 116, 72, 0.4); }
  .anom-sub { font-family: var(--mono); font-size: 10px; color: var(--muted); margin-top: 3px; }
  .anom-ref { font-size: 10.5px; color: var(--green); margin-top: 3px; }

  .kv-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; margin: 7px 0; }
  .kv { background: rgba(18, 28, 45, 0.72); border: 1px solid rgba(86, 118, 160, 0.2); border-radius: 6px; padding: 6px 8px; }
  .kv-k { font-size: 9.5px; color: var(--muted); text-transform: uppercase; }
  .kv-v { font-family: var(--mono); font-size: 13px; font-weight: 700; color: #f2f7ff; margin-top: 2px; }

  #polar-canvas { width: 100%; height: 215px; display: block; background: rgba(8, 14, 24, 0.85); border: 1px solid var(--border); border-radius: 8px; margin-top: 7px; }

  .res-box {
    margin-top: 9px; padding: 8px 10px; border-radius: 7px;
    background: rgba(16, 26, 44, 0.85); border: 1px solid rgba(246, 182, 85, 0.35);
    font-size: 11px; line-height: 1.42; color: #cbdcf2;
  }
  .res-box b { color: var(--accent); }

  #legend-bar { bottom: 14px; right: 14px; width: 360px; padding: 8px 13px; }
  .leg-title { font-size: 11px; font-weight: 700; color: #e2eeff; display: flex; justify-content: space-between; }
  .leg-grad { height: 10px; border-radius: 4px; margin: 5px 0 3px; border: 1px solid rgba(255,255,255,0.18); }
  .leg-labels { display: flex; justify-content: space-between; font-family: var(--mono); font-size: 10px; color: var(--muted); }

  .target-icon {
    background: none; border: none;
    font-family: var(--mono); font-size: 10px; font-weight: 800; text-align: center;
    text-shadow: 0 0 6px #000, 0 0 3px #000;
  }
  .target-ring {
    width: 24px; height: 24px; border-radius: 50%; margin: 0 auto 1px;
    border: 2px solid #ffe46b; box-shadow: 0 0 10px rgba(255, 224, 90, 0.55);
    display: flex; align-items: center; justify-content: center;
  }
  .target-ring.soft { border-color: #ff7e47; box-shadow: 0 0 10px rgba(255, 118, 60, 0.55); }
  .target-ring.rigid { border-color: #4ceeff; box-shadow: 0 0 10px rgba(62, 226, 255, 0.55); }
  .target-dot { width: 5px; height: 5px; border-radius: 50%; background: #fff; }

  .leaflet-bottom.leaflet-left { left: 360px; bottom: 12px; }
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

<div id="region-bar" class="panel">
  <button class="reg-btn active" data-region="conus">USA (CONUS)</button>
  <button class="reg-btn" data-region="california" style="color:#6ceeff;border-color:rgba(62,226,255,0.45);">CALIFORNIA HD</button>
  <button class="reg-btn" data-region="germany">GERMANY / EU</button>
  <button class="reg-btn" data-region="china">CHINA / E. ASIA</button>
  <button class="reg-btn" id="btn-la-jump" style="color:#ffe14d;border-color:rgba(255,225,77,0.4);">LA SUBWAY</button>
  <button class="reg-btn" id="btn-das-jump" style="color:#ff78b8;border-color:rgba(244,92,160,0.55);">RIDGECREST 16m DAS</button>
  <button class="reg-btn" id="btn-iv-jump" style="color:#52f2b4;border-color:rgba(66,232,156,0.55);">IMPERIAL 4m DAS</button>
  <button class="reg-btn" id="btn-insar-jump" style="color:#ff944d;border-color:rgba(255,148,77,0.6);">100m ORBITAL InSAR</button>
</div>

<div id="left-dock" class="panel">
  <div class="dock-header">
    <div class="brand">HOT<span>BOD</span> <span style="font-size:11px;color:var(--cyan);font-weight:600;">v0.6</span></div>
    <div class="subtitle" id="reg-subtitle">Loading high-fidelity multi-region data...</div>
    <div class="stats-row">
      <div class="stat-chip"><div class="stat-val" id="st-quakes">--</div><div class="stat-lbl">Quakes</div></div>
      <div class="stat-chip"><div class="stat-val" id="st-rays">--</div><div class="stat-lbl">Raypaths</div></div>
      <div class="stat-chip"><div class="stat-val" id="st-gps">--</div><div class="stat-lbl">GPS M₂</div></div>
      <div class="stat-chip"><div class="stat-val" id="st-targets">--</div><div class="stat-lbl">Targets</div></div>
    </div>
  </div>
  <div class="dock-scroll">
    <div class="sec-title">Primary Geophysical Layer</div>
    <button class="layer-btn active" data-layer="joint">
      <span class="layer-name">Fused Void &amp; Deflection Index</span><span class="layer-tag">VDI · CONCORD</span>
    </button>
    <button class="layer-btn" data-layer="sh_dc_pct">
      <span class="layer-name">Shallow Crust Speed (18–40 s)</span><span class="layer-tag">10–30 km %</span>
    </button>
    <button class="layer-btn" data-layer="dc_pct">
      <span class="layer-name">Deep Lithosphere Speed (40–90 s)</span><span class="layer-tag">35–100 km %</span>
    </button>
    <button class="layer-btn" data-layer="crust_slice">
      <span class="layer-name">3D Upper-Crust Depth Slice</span><span class="layer-tag">SHAL − DEEP</span>
    </button>
    <button class="layer-btn" data-layer="amp_db">
      <span class="layer-name">Multi-Quake Site Amplification</span><span class="layer-tag">RESONANCE dB</span>
    </button>
    <button class="layer-btn" data-layer="scatter_s">
      <span class="layer-name">Azimuthal Boundary Scatter</span><span class="layer-tag">σ(δτ) SEC</span>
    </button>
    <button class="layer-btn" data-layer="m2_mm">
      <span class="layer-name">GPS M₂ Body-Tide Residual</span><span class="layer-tag">SUPERGLUE mm</span>
    </button>
    <button class="layer-btn" data-layer="grav_hp_mgal" id="btn-grav-hp">
      <span class="layer-name">60 km High-Pass Local Gravity</span><span class="layer-tag">SHARP BODIES</span>
    </button>
    <button class="layer-btn" data-layer="grav_mgal" id="btn-grav-full">
      <span class="layer-name">NOAA 4 km Isostatic Gravity</span><span class="layer-tag">FULL mGal</span>
    </button>
    <button class="layer-btn" data-layer="insar_hp" id="btn-insar-hp">
      <span class="layer-name">Sentinel-1 InSAR Local Bowls</span><span class="layer-tag">100 m HIGH-PASS</span>
    </button>
    <button class="layer-btn" data-layer="insar_full" id="btn-insar-full">
      <span class="layer-name">Sentinel-1 InSAR Deflection</span><span class="layer-tag">2015–2026 mm</span>
    </button>
    <button class="layer-btn" data-layer="la_urban" id="btn-la-layer">
      <span class="layer-name">LA Urban Ambient Velocity</span><span class="layer-tag">2–7 s km/s</span>
    </button>

    <div id="joint-controls">
      <div class="sec-title">Joint Anomaly Target Filter</div>
      <div class="mode-pills">
        <div class="pill active" data-mode="signed">RIGID vs SOFT</div>
        <div class="pill" data-mode="rigid">DENSE / RIGID</div>
        <div class="pill" data-mode="soft">SOFT / CAVITY</div>
      </div>
      <div class="slider-row">
        <div class="slider-hdr"><span>Seismic Wave Speed (Shal+Deep)</span><span class="val" id="v-ws">0.35</span></div>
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
      <div class="slider-row" id="row-w-grav">
        <div class="slider-hdr"><span>High-Pass + Isostatic Gravity</span><span class="val" id="v-wg">0.35</span></div>
        <input type="range" id="w-grav" min="0" max="1" step="0.05" value="0.35" />
      </div>
      <div class="slider-row" id="row-w-insar">
        <div class="slider-hdr"><span>Sentinel-1 Orbital InSAR (100m)</span><span class="val" id="v-wi">0.30</span></div>
        <input type="range" id="w-insar" min="0" max="1" step="0.05" value="0.30" />
      </div>
    </div>

    <div class="sec-title">Display &amp; Concordance Gate</div>
    <div class="slider-row">
      <div class="slider-hdr"><span>Layer Opacity</span><span class="val" id="v-op">78%</span></div>
      <input type="range" id="s-opacity" min="0.15" max="1" step="0.05" value="0.78" />
    </div>
    <div class="slider-row">
      <div class="slider-hdr"><span>Min Anomaly Threshold (|VDI| or σ)</span><span class="val" id="v-sig">0.0 σ</span></div>
      <input type="range" id="s-sigma" min="0" max="2.5" step="0.1" value="0.0" />
    </div>
    <div class="slider-row">
      <div class="slider-hdr"><span>Min Multi-Modal Concordance</span><span class="val" id="v-conc">0%</span></div>
      <input type="range" id="s-conc" min="0" max="85" step="5" value="0" />
    </div>

    <div class="sec-title">Targets, Sensors &amp; Ground Truth</div>
    <div class="check-grid">
      <label class="check-lbl"><input type="checkbox" id="chk-targets" checked /> Target Reticles</label>
      <label class="check-lbl"><input type="checkbox" id="chk-landmarks" checked /> Caves &amp; Ore Truth</label>
      <label class="check-lbl"><input type="checkbox" id="chk-seis" checked /> Seismic (LHZ)</label>
      <label class="check-lbl"><input type="checkbox" id="chk-gps" checked /> GPS (M₂ Z)</label>
      <label class="check-lbl"><input type="checkbox" id="chk-tunnels" checked /> LA Subways</label>
      <label class="check-lbl"><input type="checkbox" id="chk-rays" /> LA Noise Rays</label>
      <label class="check-lbl"><input type="checkbox" id="chk-das" checked /> DAS Fibers</label>
      <label class="check-lbl"><input type="checkbox" id="chk-insar-bowls" checked /> InSAR Bowls</label>
    </div>
  </div>
</div>

<div id="right-drawer" class="panel">
  <div class="drawer-head">
    <div class="drawer-title" id="drawer-title">Cued Multi-Modal Targets</div>
    <button class="drawer-reset" onclick="showTargetsList()">All Targets</button>
  </div>
  <div id="inspector-body">Loading high-fidelity anomaly targets...</div>
</div>

<div id="legend-bar" class="panel">
  <div class="leg-title"><span id="leg-name">HOTBOD Joint Anomaly</span><span id="leg-unit" style="font-family:var(--mono);color:var(--accent);">Z-SCORE</span></div>
  <div class="leg-grad" id="leg-grad"></div>
  <div class="leg-labels"><span id="leg-lo">-2.2</span><span id="leg-mid">0</span><span id="leg-hi">+2.2</span></div>
</div>

<script>
const regionCache = {};
let LA_DATA = null;
let DAS_DATA = null;
let IV_DATA = null;
let INSAR_DATA = null;
let REG = null;
let activeRegion = 'conus';
let activeLayer = 'joint';
let jointMode = 'signed';
let rasterOverlay = null;
let laRasterOverlay = null;
let insarOverlays = [];

const map = L.map('map', { zoomControl: false, preferCanvas: true }).setView([38.5, -96.5], 4);
L.control.zoom({ position: 'bottomleft' }).addTo(map);
L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}', {
  maxZoom: 16,
  attribution: 'Tiles &copy; Esri · Data: EarthScope, BGR, GEOFON, SCEDC/LBNL DAS, NGL, NOAA, CA DWR/TRE ALTAMIRA Sentinel-1 InSAR'
}).addTo(map);
L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Reference/MapServer/tile/{z}/{y}/{x}', {
  maxZoom: 16, pane: 'overlayPane', opacity: 0.72
}).addTo(map);

const grpTargets = L.layerGroup().addTo(map);
const grpLandmarks = L.layerGroup().addTo(map);
const grpSeis = L.layerGroup().addTo(map);
const grpGps = L.layerGroup().addTo(map);
const grpTunnels = L.layerGroup().addTo(map);
const grpRays = L.layerGroup();
const grpLaSta = L.layerGroup().addTo(map);
const grpDas = L.layerGroup().addTo(map);
const grpInsarBowls = L.layerGroup().addTo(map);

function cmapDiverging(t) {
  t = Math.max(-1, Math.min(1, t));
  const a = Math.pow(Math.abs(t), 0.72);
  if (t >= 0) return [Math.round(18 + 30 * t), Math.round(155 + 95 * t), Math.round(220 + 35 * t), Math.round(228 * a)];
  const m = -t;
  return [Math.round(235 + 20 * m), Math.round(145 - 95 * m), Math.round(45 - 20 * m), Math.round(228 * a)];
}

function cmapHot(t) {
  t = Math.max(0, Math.min(1, t));
  const a = Math.pow(t, 0.75);
  let r, g, b;
  if (t < 0.5) { const u = t * 2; r = 95 + 150 * u; g = 28 + 52 * u; b = 155 + 25 * u; }
  else { const u = (t - 0.5) * 2; r = 245 + 10 * u; g = 80 + 150 * u; b = 180 - 110 * u; }
  return [Math.round(r), Math.round(g), Math.round(b), Math.round(228 * a)];
}

function renderActiveCanvas() {
  if (!REG) return;
  const g = REG.grid;
  const rows = g.rows, cols = g.cols;
  const cvs = document.createElement('canvas');
  cvs.width = cols; cvs.height = rows;
  const ctx = cvs.getContext('2d');
  const img = ctx.createImageData(cols, rows);
  const d = img.data;

  const ws = parseFloat(document.getElementById('w-speed').value);
  const wa = parseFloat(document.getElementById('w-amp').value);
  const wt = parseFloat(document.getElementById('w-tide').value);
  const wg = REG.has_gravity ? parseFloat(document.getElementById('w-grav').value) : 0.0;
  const wi = REG.has_insar ? parseFloat(document.getElementById('w-insar').value) : 0.0;
  const sigMin = parseFloat(document.getElementById('s-sigma').value);
  const concMin = parseFloat(document.getElementById('s-conc').value) / 100.0;

  for (let r = 0; r < rows; r++) {
    const srcR = rows - 1 - r;
    for (let c = 0; c < cols; c++) {
      let rgba = [0, 0, 0, 0];
      if (activeLayer === 'joint') {
        const zs = g.z_speed[srcR][c], za = g.z_amp[srcR][c], zt = g.z_tide[srcR][c];
        const zg = g.z_grav ? g.z_grav[srcR][c] : null;
        const zi = g.z_insar ? g.z_insar[srcR][c] : null;
        const zsc = g.z_scatter[srcR][c] ?? 0;
        if (zs !== null || zg !== null) {
          // Real-time 5-modality concordance-gated Fused Deflection Error (VDI):
          // Positive e = CAVE / VOID / SOFT (-speed, +amp, -grav, -insar, +tide)
          const e_vel = -(zs ?? 0), e_def = (za ?? 0), e_grv = -(zg ?? 0), e_ins = -(zi ?? 0);
          const pol = Math.sign(e_vel + e_def) || 1;
          const e_tid = Math.max(0, zt ?? 0) * pol;
          const wi_loc = (zi !== null && zi !== 0) ? wi : 0.0;
          const wSum = Math.max(ws + wa + wt + wg + wi_loc, 0.01);
          const e_bar = (ws*e_vel + wa*e_def + wg*e_grv + wt*e_tid + wi_loc*e_ins) / wSum;
          const sgn = Math.sign(e_bar) || 1;
          let agW = ws*(0.5+0.5*Math.tanh(e_vel*sgn*1.4)) + wa*(0.5+0.5*Math.tanh(e_def*sgn*1.4)) + wt*(0.5+0.5*Math.tanh(e_tid*sgn*1.4));
          if (wg > 0) agW += wg*(0.5+0.5*Math.tanh(e_grv*sgn*1.4));
          if (wi_loc > 0) agW += wi_loc*(0.5+0.5*Math.tanh(e_ins*sgn*1.4));
          const conc = agW / wSum;
          const vdi = e_bar * (0.35 + 0.65 * conc) * (1.0 + 0.25 * Math.max(0, Math.min(3, zsc)));
          if (conc >= concMin) {
            const plotVal = -vdi;
            if (jointMode === 'rigid') { if (plotVal >= sigMin) rgba = cmapDiverging(plotVal / 1.8); }
            else if (jointMode === 'soft') { if (vdi >= sigMin) rgba = cmapDiverging(plotVal / 1.8); }
            else { if (Math.abs(vdi) >= sigMin) rgba = cmapDiverging(plotVal / 1.8); }
          }
        }
      } else if (activeLayer === 'dc_pct') {
        const v = g.dc_pct[srcR][c], ts = Math.abs(g.dc_tstat[srcR][c] ?? 0);
        if (v !== null && ts >= sigMin) rgba = cmapDiverging(v / 3.5);
      } else if (activeLayer === 'sh_dc_pct') {
        const v = g.sh_dc_pct[srcR][c], ts = Math.abs(g.dc_tstat[srcR][c] ?? 0);
        if (v !== null && ts >= sigMin) rgba = cmapDiverging(v / 4.0);
      } else if (activeLayer === 'crust_slice') {
        const v = g.crust_slice[srcR][c];
        if (v !== null && Math.abs(v) >= sigMin * 1.2) rgba = cmapDiverging(v / 3.5);
      } else if (activeLayer === 'amp_db') {
        const v = g.amp_db[srcR][c], ts = Math.abs(g.amp_tstat[srcR][c] ?? 0);
        if (v !== null && ts >= sigMin) rgba = cmapDiverging(-v / 4.2);
      } else if (activeLayer === 'scatter_s') {
        const v = g.scatter_s[srcR][c], z = g.z_scatter[srcR][c] ?? 0;
        if (v !== null && Math.abs(z) >= sigMin) rgba = cmapHot((v - 2.5) / 9.5);
      } else if (activeLayer === 'm2_mm') {
        const v = g.m2_mm[srcR][c], z = g.z_tide[srcR][c] ?? 0;
        if (v !== null && Math.abs(z) >= sigMin) rgba = cmapHot((v - 0.20) / 1.35);
      } else if (activeLayer === 'grav_mgal' && g.grav_mgal) {
        const v = g.grav_mgal[srcR][c], z = g.z_grav[srcR][c] ?? 0;
        if (v !== null && Math.abs(z) >= sigMin) rgba = cmapDiverging(v / 45.0);
      } else if (activeLayer === 'grav_hp_mgal' && g.grav_hp_mgal) {
        const v = g.grav_hp_mgal[srcR][c];
        if (v !== null && Math.abs(v) >= sigMin * 8.0) rgba = cmapDiverging(v / 26.0);
      }
      const idx = (r * cols + c) * 4;
      d[idx] = rgba[0]; d[idx+1] = rgba[1]; d[idx+2] = rgba[2]; d[idx+3] = rgba[3];
    }
  }
  ctx.putImageData(img, 0, 0);

  const op = parseFloat(document.getElementById('s-opacity').value);
  if (rasterOverlay) map.removeLayer(rasterOverlay);
  const isInsar = (activeLayer === 'insar_hp' || activeLayer === 'insar_full');
  if (activeLayer !== 'la_urban' && !isInsar) {
    rasterOverlay = L.imageOverlay(cvs.toDataURL(), [[g.lat_min, g.lon_min], [g.lat_max, g.lon_max]], { opacity: op, interactive: false }).addTo(map);
  }
  renderLaCanvas(op);
  renderInsarOverlays(op);
  updateLegend();
}

function renderInsarOverlays(op) {
  insarOverlays.forEach(ov => map.removeLayer(ov));
  insarOverlays = [];
  if (!INSAR_DATA) return;
  if (activeLayer !== 'insar_hp' && activeLayer !== 'insar_full') return;
  const field = (activeLayer === 'insar_hp') ? 'hp_png' : 'full_png';
  // Stack statewide California 1024x1024 + native 100m LA & Ridgecrest patches!
  ['ca_state', 'la_100m', 'ridgecrest_100m'].forEach(k => {
    const p = INSAR_DATA.patches[k];
    if (!p) return;
    const ov = L.imageOverlay(p[field], p.bounds, { opacity: op, interactive: false }).addTo(map);
    insarOverlays.push(ov);
  });
}

function renderLaCanvas(op) {
  if (!LA_DATA) return;
  if (laRasterOverlay) map.removeLayer(laRasterOverlay);
  if (activeLayer !== 'la_urban') return;
  const lg = LA_DATA.la_grid;
  const cvs = document.createElement('canvas');
  cvs.width = lg.cols; cvs.height = lg.rows;
  const ctx = cvs.getContext('2d');
  const img = ctx.createImageData(lg.cols, lg.rows);
  const d = img.data;
  for (let r = 0; r < lg.rows; r++) {
    const srcR = lg.rows - 1 - r;
    for (let c = 0; c < lg.cols; c++) {
      const v = lg.v_kms[srcR][c];
      const rgba = v !== null ? cmapDiverging((v - 1.25) / 0.30) : [0,0,0,0];
      const idx = (r * lg.cols + c) * 4;
      d[idx] = rgba[0]; d[idx+1] = rgba[1]; d[idx+2] = rgba[2]; d[idx+3] = rgba[3];
    }
  }
  ctx.putImageData(img, 0, 0);
  laRasterOverlay = L.imageOverlay(cvs.toDataURL(), [[lg.lat_min, lg.lon_min], [lg.lat_max, lg.lon_max]], { opacity: op, interactive: false }).addTo(map);
}

function updateLegend() {
  const divG = 'linear-gradient(90deg, #ff3c18 0%, #f5922e 26%, rgba(30,45,68,0.4) 50%, #16b8f2 74%, #3ef0ff 100%)';
  const hotG = 'linear-gradient(90deg, #1b1630 0%, #9b269c 40%, #f55c82 70%, #ffd875 100%)';
  const mapS = {
    joint: ['HOTBOD Joint Anomaly', 'FUSED Z', divG, '-2.0 (Soft/Cavity)', '0', '+2.0 (Rigid/Dense)'],
    sh_dc_pct: ['Shallow Crust Speed (18–40 s)', '10–30 km %', divG, '-4% (Soft Crust)', '0%', '+4% (Rigid Rock)'],
    dc_pct: ['Deep Lithosphere Speed (40–90 s)', '35–100 km %', divG, '-3.5% (Slow/Hot)', '0%', '+3.5% (Fast Craton)'],
    crust_slice: ['3D Upper-Crust Depth Slice', 'SHAL − DEEP %', divG, '-3.5% (Shallow Soft)', '0%', '+3.5% (Shallow Dense)'],
    amp_db: ['Multi-Quake Site Amplification', 'RESONANCE dB', divG, '+4.2 dB (Soft Basin)', '0 dB', '-4.2 dB (Stiff Rock)'],
    scatter_s: ['Azimuthal Boundary Scatter', 'σ(δτ) SEC', hotG, '2.5 s', '7 s', '12+ s (Sharp Edge)'],
    m2_mm: ['GPS M₂ Body-Tide Residual', 'AMPLITUDE mm', hotG, '0.2 mm', '0.9 mm', '1.6+ mm'],
    grav_hp_mgal: ['60 km High-Pass Local Gravity', 'LOCAL mGal', divG, '-26 (Low-ρ Void/Basin)', '0', '+26 (Dense Intrusion)'],
    grav_mgal: ['NOAA 4 km Isostatic Gravity', 'FULL mGal', divG, '-45 (Basin/Caldera)', '0', '+45 (Rift/Ore Belt)'],
    insar_hp: ['Sentinel-1 InSAR Local Bowls', '100 m HIGH-PASS mm', divG, '-120 mm (Local Bowl)', '0 mm', '+120 mm (Local Uplift)'],
    insar_full: ['Sentinel-1 InSAR Vertical (2015–26)', 'TOTAL mm', divG, '-600 mm (Subsidence)', '0 mm', '+600 mm (Uplift)'],
    la_urban: ['LA Ambient Rayleigh Velocity', '1.8–7.1 s km/s', divG, '0.95 (Soft Basin)', '1.25', '1.55+ (Hard Rock)'],
  };
  const s = mapS[activeLayer] || mapS.joint;
  document.getElementById('leg-name').textContent = s[0];
  document.getElementById('leg-unit').textContent = s[1];
  document.getElementById('leg-grad').style.background = s[2];
  document.getElementById('leg-lo').textContent = s[3];
  document.getElementById('leg-mid').textContent = s[4];
  document.getElementById('leg-hi').textContent = s[5];
}

function setActiveLayer(layer) {
  activeLayer = layer;
  document.querySelectorAll('.layer-btn').forEach(b => b.classList.toggle('active', b.dataset.layer === layer));
  document.getElementById('joint-controls').style.display = (layer === 'joint') ? 'block' : 'none';
  renderActiveCanvas();
}

function drawAzimuthPolar(obs) {
  const cvs = document.getElementById('polar-canvas');
  if (!cvs) return;
  const dpr = window.devicePixelRatio || 1;
  const W = cvs.clientWidth, H = cvs.clientHeight;
  cvs.width = W * dpr; cvs.height = H * dpr;
  const ctx = cvs.getContext('2d');
  ctx.scale(dpr, dpr);
  const cx = W / 2, cy = H / 2 + 6, R = Math.min(W, H) * 0.36;
  ctx.clearRect(0, 0, W, H);

  [0.38, 0.69, 1.0].forEach((f, idx) => {
    ctx.beginPath(); ctx.arc(cx, cy, R * f, 0, Math.PI * 2);
    ctx.strokeStyle = idx === 1 ? 'rgba(246,182,85,0.48)' : 'rgba(110,145,188,0.25)';
    ctx.setLineDash(idx === 1 ? [4, 3] : []); ctx.lineWidth = idx === 1 ? 1.4 : 1; ctx.stroke();
  });
  ctx.setLineDash([]);
  ctx.strokeStyle = 'rgba(110,145,188,0.22)';
  ctx.beginPath(); ctx.moveTo(cx - R, cy); ctx.lineTo(cx + R, cy); ctx.moveTo(cx, cy - R); ctx.lineTo(cx, cy + R); ctx.stroke();

  ctx.fillStyle = '#8aa8cc'; ctx.font = '600 10px monospace'; ctx.textAlign = 'center';
  ctx.fillText('N', cx, cy - R - 5); ctx.fillText('S', cx, cy + R + 12);
  ctx.fillText('E', cx + R + 10, cy + 3); ctx.fillText('W', cx - R - 10, cy + 3);

  obs.forEach(o => {
    const ang = (o.baz - 90) * Math.PI / 180;
    const norm = Math.max(-1, Math.min(1, o.dtau / 16.0));
    const r = R * (0.69 + norm * 0.31);
    const x = cx + r * Math.cos(ang), y = cy + r * Math.sin(ang);
    ctx.beginPath(); ctx.moveTo(cx + R*0.69*Math.cos(ang), cy + R*0.69*Math.sin(ang)); ctx.lineTo(x, y);
    ctx.strokeStyle = o.dtau < 0 ? 'rgba(62,226,255,0.68)' : 'rgba(255,122,74,0.68)';
    ctx.lineWidth = 1.6; ctx.stroke();
    ctx.beginPath(); ctx.arc(x, y, 3.6, 0, Math.PI * 2);
    ctx.fillStyle = o.dtau < 0 ? '#4ceeff' : '#ff8a4c'; ctx.fill();
  });

  ctx.fillStyle = '#5ceeff'; ctx.font = '600 10px monospace'; ctx.textAlign = 'left';
  ctx.fillText('● Inside: Early (Fast)', 8, 14);
  ctx.fillStyle = '#ff9460'; ctx.textAlign = 'right';
  ctx.fillText('● Outside: Late (Slow)', W - 8, 14);
}

function inspectTarget(t) {
  document.getElementById('drawer-title').textContent = `CUED TARGET · ${t.id}`;
  const isRigid = t.score >= 0;
  document.getElementById('inspector-body').innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
      <span style="font-family:var(--mono);color:var(--muted);">${t.lat.toFixed(3)}°, ${t.lon.toFixed(3)}°</span>
      <span class="badge ${isRigid ? 'badge-rigid' : 'badge-soft'}">${t.kind} (${t.score>=0?'+':''}${t.score}σ)</span>
    </div>
    ${t.nearest_ref ? `<div style="font-size:11.5px;color:var(--green);margin-bottom:8px;">Near Truth Ref: <b>${t.nearest_ref}</b></div>` : ''}
    <div class="kv-grid">
      <div class="kv"><div class="kv-k">Shallow Speed (18–40s)</div><div class="kv-v" style="color:${t.dc_shallow_pct>=0?'#5ceeff':'#ff9460'}">${t.dc_shallow_pct>=0?'+':''}${t.dc_shallow_pct}%</div></div>
      <div class="kv"><div class="kv-k">Deep Speed (40–90s)</div><div class="kv-v">${t.dc_deep_pct>=0?'+':''}${t.dc_deep_pct}%</div></div>
      <div class="kv"><div class="kv-k">Site Amplification</div><div class="kv-v">${t.amp_db>=0?'+':''}${t.amp_db} dB</div></div>
      <div class="kv"><div class="kv-k">GPS M₂ Residual</div><div class="kv-v" style="color:var(--magenta);">${t.m2_mm} mm</div></div>
      ${t.grav_hp_mgal !== null ? `<div class="kv" style="grid-column:1 / span 2;"><div class="kv-k">60 km High-Pass Local Gravity</div><div class="kv-v">${t.grav_hp_mgal>=0?'+':''}${t.grav_hp_mgal} mGal</div></div>` : ''}
    </div>
    <div class="res-box">
      <b>Target Interpretation:</b> ${isRigid
        ? 'Co-located fast upper-crustal wave speed + stiff bedrock response' + (t.grav_hp_mgal > 5 ? ' + dense positive gravity high — classic signature of a buried mafic/crystalline intrusion, batholith, or dense ore province.' : ' — rigid crystalline basement / craton block.')
        : 'Co-located slow upper-crustal velocity + amplified soft-site resonance' + (t.grav_hp_mgal < -5 ? ' + negative local gravity low — classic signature of a deep sedimentary basin, porous karst/cave platform, caldera, or fractured zone.' : ' — low-rigidity sedimentary, volcanic, or faulted crust.')
      }<br/><br/>
      <b>Follow-up Collection to Cave / Bunker Scale (10–100 m):</b> Deploy a local >15 Hz geophone/DAS array or microgravity traverse over this regional cue to push half-wavelength resolution from ~25 km down to ~15 m.
    </div>
  `;
}

function inspectSeismic(s) {
  document.getElementById('drawer-title').textContent = `SEISMIC · ${s.code}`;
  const isRigid = s.hotbod_rigid_z >= 0;
  document.getElementById('inspector-body').innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
      <span style="font-family:var(--mono);color:var(--muted);">${s.lat.toFixed(3)}°, ${s.lon.toFixed(3)}°</span>
      <span class="badge ${isRigid ? 'badge-rigid' : 'badge-soft'}">${isRigid ? 'RIGID / DENSE' : 'SOFT / LOW-ρ'} (${s.hotbod_rigid_z>=0?'+':''}${s.hotbod_rigid_z}σ)</span>
    </div>
    <div class="kv-grid">
      <div class="kv"><div class="kv-k">Earthquakes Stacked</div><div class="kv-v">${s.n_quakes} quakes</div></div>
      <div class="kv"><div class="kv-k">Shallow / Deep δc/c</div><div class="kv-v">${s.sh_dc_pct>=0?'+':''}${s.sh_dc_pct}% / ${s.dc_pct>=0?'+':''}${s.dc_pct}%</div></div>
      <div class="kv"><div class="kv-k">Mean Arrival Error</div><div class="kv-v">${s.dtau_mean_s>=0?'+':''}${s.dtau_mean_s} ± ${s.dtau_std_s} s</div></div>
      <div class="kv"><div class="kv-k">Site Amplification</div><div class="kv-v">${s.amp_mean_db>=0?'+':''}${s.amp_mean_db} dB</div></div>
      <div class="kv"><div class="kv-k">High-Pass Gravity</div><div class="kv-v">${s.grav_hp_mgal !== null ? (s.grav_hp_mgal>=0?'+':'')+s.grav_hp_mgal+' mGal' : 'N/A'}</div></div>
      <div class="kv"><div class="kv-k">GPS M₂ Tide</div><div class="kv-v">${s.m2_mm} mm</div></div>
    </div>
    <div class="sec-title" style="margin-top:6px;">Azimuthal Prediction Error Polar Rose (${s.n_quakes} Quakes)</div>
    <canvas id="polar-canvas"></canvas>
  `;
  requestAnimationFrame(() => drawAzimuthPolar(s.obs));
}

function inspectGps(g) {
  document.getElementById('drawer-title').textContent = `GPS BODY-TIDE · ${g.sta}`;
  document.getElementById('inspector-body').innerHTML = `
    <div style="font-family:var(--mono);color:var(--muted);margin-bottom:8px;">${g.lat.toFixed(4)}°, ${g.lon.toFixed(4)}° · ${g.n_epochs.toLocaleString()} 5-min epochs</div>
    <div class="kv-grid">
      <div class="kv"><div class="kv-k">M₂ Lunar Residual</div><div class="kv-v" style="color:var(--magenta);">${g.m2_amp_mm} ± ${g.sig_mm} mm</div></div>
      <div class="kv"><div class="kv-k">Detection SNR</div><div class="kv-v" style="color:${g.snr_m2>=3?'#5ceeff':'#c0d0e8'}">${g.snr_m2} σ</div></div>
      <div class="kv"><div class="kv-k">M₂ Phase Lag</div><div class="kv-v">${g.m2_phase_deg}°</div></div>
      <div class="kv"><div class="kv-k">O₁ Diurnal Residual</div><div class="kv-v">${g.o1_amp_mm} mm</div></div>
    </div>
    <div class="res-box"><b>Superglue-on-a-Balloon Residual:</b> Pure lunar M₂ (12.4206 h) deviation from 1D IERS + FES2014b tide models, decoupled from GPS satellite orbit repeat periods.</div>
  `;
}

function inspectLaStation(s) {
  document.getElementById('drawer-title').textContent = `LA URBAN · ${s.code}`;
  document.getElementById('inspector-body').innerHTML = `
    <div style="font-family:var(--mono);color:var(--muted);margin-bottom:8px;">${s.lat.toFixed(4)}°, ${s.lon.toFixed(4)}° · SCEDC 100 Hz HHZ</div>
    <div class="kv-grid">
      <div class="kv"><div class="kv-k">Shallow Speed (2–7 s)</div><div class="kv-v" style="color:${s.v_shallow_kms>=1.25?'#5ceeff':'#ff9460'}">${s.v_shallow_kms} km/s</div></div>
      <div class="kv"><div class="kv-k">Nearest Subway Tunnel</div><div class="kv-v" style="color:var(--accent);">${s.tunnel_dist_km} km</div></div>
      <div class="kv"><div class="kv-k">Urban HF Site (0.8–4 Hz)</div><div class="kv-v">${s.hf_site_db>=0?'+':''}${s.hf_site_db} dB</div></div>
      <div class="kv"><div class="kv-k">Ambient Noise Pairs</div><div class="kv-v">${s.n_rays} rays</div></div>
    </div>
    <div class="res-box"><b>Urban Calibration Scale:</b> 2–7 s ambient noise resolves the LA sedimentary basin (~1–5 km). Resolving a 15–50 m subway tunnel or bunker directly requires 15–50 Hz local arrays / dark-fiber DAS (&lt;25 m spacing).</div>
  `;
}

function drawDasWaveform(samples) {
  const cvs = document.getElementById('das-wave-canvas');
  if (!cvs || !samples) return;
  const dpr = window.devicePixelRatio || 1;
  const W = cvs.clientWidth, H = cvs.clientHeight;
  cvs.width = W * dpr; cvs.height = H * dpr;
  const ctx = cvs.getContext('2d');
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, W, H);
  ctx.strokeStyle = 'rgba(110,145,188,0.22)';
  ctx.beginPath(); ctx.moveTo(0, H/2); ctx.lineTo(W, H/2); ctx.stroke();
  ctx.beginPath();
  samples.forEach((v, i) => {
    const x = (i / (samples.length - 1)) * W;
    const y = H/2 - v * (H * 0.42);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.strokeStyle = '#ff6fb4';
  ctx.lineWidth = 1.4;
  ctx.stroke();
}

function inspectDasChannel(ch) {
  document.getElementById('drawer-title').textContent = `16m DARK-FIBER DAS · CH ${ch.ch}`;
  document.getElementById('inspector-body').innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
      <span style="font-family:var(--mono);color:var(--muted);">${ch.lat.toFixed(5)}°, ${ch.lon.toFixed(5)}° · ${(ch.dist_m/1000).toFixed(2)} km</span>
      <span class="badge ${ch.anom_z >= 0.7 ? 'badge-soft' : 'badge-rigid'}">ANOM ${ch.anom_z>=0?'+':''}${ch.anom_z}σ</span>
    </div>
    <div class="kv-grid">
      <div class="kv"><div class="kv-k">8–18 Hz (10–35m Shallow)</div><div class="kv-v" style="color:#ff6fb4;">${ch.hf_db>=0?'+':''}${ch.hf_db} dB</div></div>
      <div class="kv"><div class="kv-k">3–8 Hz (30–100m Depth)</div><div class="kv-v" style="color:#ffb84d;">${ch.mf_db>=0?'+':''}${ch.mf_db} dB</div></div>
      <div class="kv"><div class="kv-k">1–3 Hz (100–300m Depth)</div><div class="kv-v" style="color:#5ceeff;">${ch.lf_db>=0?'+':''}${ch.lf_db} dB</div></div>
      <div class="kv"><div class="kv-k">Lateral Scattering</div><div class="kv-v">${ch.scatter}</div></div>
    </div>
    <div class="sec-title" style="margin-top:6px;">Real 250 Hz Fiber Strain (M5.8 Lone Pine EQ, 3–8 Hz)</div>
    <canvas id="das-wave-canvas" style="width:100%;height:96px;display:block;background:rgba(8,14,24,0.85);border:1px solid var(--border);border-radius:7px;"></canvas>
    <div class="sec-title" style="margin-top:8px;">Full 9.1 km Dark-Fiber Wavefield Waterfall</div>
    <a href="ridgecrest_das_waterfall.png" target="_blank" title="Open full-resolution DAS waterfall">
      <img src="ridgecrest_das_waterfall.png" style="width:100%;border-radius:7px;border:1px solid var(--border);margin-top:3px;" />
    </a>
    <div class="res-box">
      <b>Real Meter-Scale Subsurface Imaging:</b> Caltech/SCEDC 9.1 km dark telecom fiber (<b>16 m spacing, 250 Hz</b>). At 8–18 Hz, surface-wave half-wavelength drops to <b>10–35 m</b> — directly resolving individual buried fault strands, alluvial channels, and shallow voids (see sharp trapped-wave streak at <b>4.65 km</b>!).
    </div>
  `;
  requestAnimationFrame(() => drawDasWaveform(ch.wave));
}

function showDasOverview() {
  if (!DAS_DATA) return;
  const best = DAS_DATA.channels.reduce((a, b) => (b.anom_z > a.anom_z ? b : a), DAS_DATA.channels[0]);
  inspectDasChannel(best);
}

function inspectImperialChannel(ch) {
  document.getElementById('drawer-title').textContent = `4m IMPERIAL DAS · CH ${ch.ch}`;
  document.getElementById('inspector-body').innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
      <span style="font-family:var(--mono);color:var(--muted);">${ch.lat.toFixed(5)}°, ${ch.lon.toFixed(5)}° · ${(ch.dist_m/1000).toFixed(2)} km</span>
      <span class="badge ${ch.vdi >= 0.4 ? 'badge-soft' : 'badge-rigid'}">VDI ${ch.vdi>=0?'+':''}${ch.vdi}σ · ${ch.concordance}% AGREE</span>
    </div>
    <div class="kv-grid">
      <div class="kv"><div class="kv-k">15–38 Hz (5–25m Shallow!)</div><div class="kv-v" style="color:#ff6fb4;">${ch.hf_db>=0?'+':''}${ch.hf_db} dB</div></div>
      <div class="kv"><div class="kv-k">6–15 Hz (20–60m Depth)</div><div class="kv-v" style="color:#ffb84d;">${ch.mf_db>=0?'+':''}${ch.mf_db} dB</div></div>
      <div class="kv"><div class="kv-k">2D f-k Back-Scatter</div><div class="kv-v" style="color:#52f2b4;">${ch.fk_back}</div></div>
      <div class="kv"><div class="kv-k">Lateral Incoherence</div><div class="kv-v">${ch.scatter}</div></div>
    </div>
    <div class="sec-title" style="margin-top:6px;">Real 500 Hz Silixa iDAS Strain (Brawley EQ, 6–15 Hz)</div>
    <canvas id="das-wave-canvas" style="width:100%;height:96px;display:block;background:rgba(8,14,24,0.85);border:1px solid var(--border);border-radius:7px;"></canvas>
    <div class="sec-title" style="margin-top:8px;">Full 27.4 km Imperial Valley 4m Wavefield &amp; Fused VDI</div>
    <a href="imperial_das_waterfall.png" target="_blank" title="Open full-resolution Imperial Valley DAS waterfall">
      <img src="imperial_das_waterfall.png" style="width:100%;border-radius:7px;border:1px solid var(--border);margin-top:3px;" />
    </a>
    <div class="res-box">
      <b>LBNL 4m Dark-Fiber Void &amp; Conduit Physics:</b> 6,912 native channels (4 m spacing, 500 Hz) across 27.4 km from Calipatria → Brawley → Imperial. Fuses <b>15–38 Hz</b> shallow resonance (λ ≈ 5–25 m), <b>HF−LF depth ratio</b>, <b>2D f-k back-scattering</b>, and <b>lateral incoherence</b> into one concordance-gated VDI score.
    </div>
  `;
  requestAnimationFrame(() => drawDasWaveform(ch.wave));
}

function showImperialOverview() {
  if (!IV_DATA) return;
  const best = IV_DATA.channels.reduce((a, b) => (b.vdi > a.vdi ? b : a), IV_DATA.channels[0]);
  inspectImperialChannel(best);
}

function showTargetsList() {
  if (!REG) return;
  document.getElementById('drawer-title').textContent = `Cued Targets · ${REG.name}`;
  const cards = REG.targets.map(t => `
    <div class="anom-card" onclick="flyTarget('${t.id}')">
      <div class="anom-top">
        <span class="anom-code">◎ ${t.id} <span style="color:var(--muted);font-weight:400;">(${t.lat.toFixed(1)}°, ${t.lon.toFixed(1)}°)</span></span>
        <span class="badge ${t.score>=0?'badge-rigid':'badge-soft'}">${t.kind} ${t.concordance ? t.concordance+'%' : ''}</span>
      </div>
      <div class="anom-sub">VDI ${t.vdi>=0?'+':''}${t.vdi}σ · Shal ${t.dc_shallow_pct>=0?'+':''}${t.dc_shallow_pct}% · Amp ${t.amp_db>=0?'+':''}${t.amp_db} dB · M₂ ${t.m2_mm} mm${t.grav_hp_mgal!==null?` · Δg ${t.grav_hp_mgal>=0?'+':''}${t.grav_hp_mgal}`:''}</div>
      ${t.nearest_ref ? `<div class="anom-ref">▸ ${t.nearest_ref}</div>` : ''}
    </div>
  `).join('');
  document.getElementById('inspector-body').innerHTML =
    `<div style="font-size:10.8px;color:var(--muted);margin-bottom:7px;">Concordance-gated multi-modal anomaly targets (+VDI = Cave/Void/Soft, −VDI = Dense/Rigid). Click any target or sensor pin to inspect.</div>` + cards;
}

function flyTarget(tid) {
  const t = REG.targets.find(x => x.id === tid);
  if (!t) return;
  map.flyTo([t.lat, t.lon], Math.max(REG.default_zoom + 2, 7), { duration: 0.9 });
  inspectTarget(t);
}

async function loadRegion(key, doFly = true) {
  activeRegion = key;
  document.querySelectorAll('.reg-btn[data-region]').forEach(b => b.classList.toggle('active', b.dataset.region === key));
  if (!regionCache[key]) {
    document.getElementById('reg-subtitle').textContent = `Loading ${key.toUpperCase()} dataset...`;
    const r = await fetch(`region_${key}.json`);
    regionCache[key] = await r.json();
  }
  REG = regionCache[key];

  document.getElementById('reg-subtitle').textContent = `${REG.name} · Dual-Band Seismic + GPS M₂${REG.has_gravity ? ' + 4 km Gravity' : ''}${REG.has_insar ? ' + 100m InSAR' : ''}`;
  document.getElementById('st-quakes').textContent = REG.meta.n_quakes;
  document.getElementById('st-rays').textContent = REG.meta.n_raypaths.toLocaleString();
  document.getElementById('st-gps').textContent = REG.meta.n_gps_stations;
  document.getElementById('st-targets').textContent = REG.meta.n_targets;

  document.getElementById('btn-grav-hp').classList.toggle('disabled', !REG.has_gravity);
  document.getElementById('btn-grav-full').classList.toggle('disabled', !REG.has_gravity);
  document.getElementById('row-w-grav').style.display = REG.has_gravity ? 'block' : 'none';
  document.getElementById('row-w-insar').style.display = REG.has_insar ? 'block' : 'none';
  if (!REG.has_gravity && (activeLayer === 'grav_mgal' || activeLayer === 'grav_hp_mgal')) {
    activeLayer = 'joint';
    document.querySelectorAll('.layer-btn').forEach(b => b.classList.toggle('active', b.dataset.layer === 'joint'));
  }

  // Rebuild region vector layers
  grpTargets.clearLayers(); grpLandmarks.clearLayers(); grpSeis.clearLayers(); grpGps.clearLayers();

  REG.targets.forEach(t => {
    const cls = t.score >= 0 ? 'rigid' : 'soft';
    const icon = L.divIcon({
      className: 'target-icon', iconSize: [44, 38], iconAnchor: [22, 14],
      html: `<div class="target-ring ${cls}"><div class="target-dot"></div></div><div style="color:${t.score>=0?'#6ceeff':'#ff9c66'}">${t.id}</div>`
    });
    L.marker([t.lat, t.lon], { icon })
      .bindTooltip(`<b>${t.id} · ${t.kind} (${t.score>=0?'+':''}${t.score}σ)</b>${t.nearest_ref?'<br/>'+t.nearest_ref:''}`)
      .on('click', () => inspectTarget(t))
      .addTo(grpTargets);
  });

  const lmColors = { cave: '#42e89c', ore: '#ffd452', volcanic: '#ff5c72', basin: '#b28cff', bunker_ref: '#ffffff' };
  REG.landmarks.forEach(lm => {
    const col = lmColors[lm.kind] || '#cccccc';
    L.circleMarker([lm.lat, lm.lon], {
      radius: 6, color: '#050911', weight: 1.5, fillColor: col, fillOpacity: 0.92
    }).bindTooltip(`<b>[${lm.kind.toUpperCase()} TRUTH] ${lm.name}</b><br/>${lm.note}`)
      .addTo(grpLandmarks);
  });

  REG.seismic_stations.forEach(s => {
    const col = s.hotbod_rigid_z >= 0 ? '#52e6ff' : '#ff8c4c';
    L.circleMarker([s.lat, s.lon], {
      radius: 3.6 + Math.min(Math.abs(s.hotbod_rigid_z), 3.0),
      color: '#08101c', weight: 1, fillColor: col, fillOpacity: 0.85
    }).bindTooltip(`<b>${s.code}</b> · ${s.n_quakes} quakes · Shal ${s.sh_dc_pct>=0?'+':''}${s.sh_dc_pct}% · Deep ${s.dc_pct>=0?'+':''}${s.dc_pct}%`)
      .on('click', () => inspectSeismic(s))
      .addTo(grpSeis);
  });

  REG.gps_stations.forEach(g => {
    const hi = g.snr_m2 >= 3.0;
    L.circleMarker([g.lat, g.lon], {
      radius: hi ? 3.8 : 2.5, color: '#14091b', weight: 0.8,
      fillColor: hi ? '#ff5da2' : '#9478a8', fillOpacity: hi ? 0.88 : 0.50
    }).bindTooltip(`<b>GPS ${g.sta}</b> · M₂ ${g.m2_amp_mm}±${g.sig_mm} mm (${g.snr_m2}σ)`)
      .on('click', () => inspectGps(g))
      .addTo(grpGps);
  });

  if (doFly) map.flyTo(REG.center, REG.default_zoom, { duration: 1.0 });
  renderActiveCanvas();
  showTargetsList();
}

function inspectInsarBowl(b) {
  document.getElementById('drawer-title').textContent = `ORBITAL InSAR · ${b.id}`;
  document.getElementById('inspector-body').innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
      <span style="font-family:var(--mono);color:var(--muted);">${b.lat.toFixed(5)}°, ${b.lon.toFixed(5)}°</span>
      <span class="badge badge-soft">SUBSIDENCE BOWL</span>
    </div>
    <div class="kv-grid">
      <div class="kv"><div class="kv-k">High-Pass Local Bowl</div><div class="kv-v" style="color:#ff7a4c;">${b.hp_mm} mm</div></div>
      <div class="kv"><div class="kv-k">Total Vertical (2015–26)</div><div class="kv-v">${b.total_mm} mm</div></div>
      <div class="kv"><div class="kv-k">Mean Vertical Rate</div><div class="kv-v">${b.rate_mmyr} mm/yr</div></div>
      <div class="kv"><div class="kv-k">Orbital Pixel Scale</div><div class="kv-v" style="color:var(--cyan);">~100 m</div></div>
    </div>
    <div class="res-box">
      <b>Sentinel-1 Orbital Radar Deflection (CA DWR / TRE ALTAMIRA):</b> Isolated by removing regional background slope with a high-pass filter. Localized downward bowls reveal differential compaction, fault-bounded blocks, subsurface extraction, or shallow cavity flexure — directly from orbit without ground sensors.
    </div>
  `;
}

async function init() {
  const laRes = await fetch('la_urban.json');
  LA_DATA = await laRes.json();

  L.geoJSON(LA_DATA.la_tunnels, {
    style: { color: '#ffe14d', weight: 3.5, opacity: 0.92, dashArray: '7, 4' },
    onEachFeature: (feat, layer) => layer.bindTooltip(`<b>SUBWAY TUNNEL TRUTH:</b> ${feat.properties.name}`)
  }).addTo(grpTunnels);

  LA_DATA.la_rays.forEach(r => {
    const col = r.v_kms >= 1.25 ? '#3ee2ff' : '#ff7b47';
    L.polyline([[r.lat1, r.lon1], [r.lat2, r.lon2]], { color: col, weight: 1.4, opacity: 0.42 })
      .bindTooltip(`Ambient Noise Ray ${r.s1}↔${r.s2}: <b>${r.v_kms} km/s</b> (${r.dist_km} km, SNR ${r.snr})`)
      .addTo(grpRays);
  });

  LA_DATA.la_stations.forEach(s => {
    L.circleMarker([s.lat, s.lon], {
      radius: 5, color: '#07101c', weight: 1.4,
      fillColor: s.v_shallow_kms >= 1.25 ? '#4cf2ff' : '#ff7842', fillOpacity: 0.95
    }).bindTooltip(`<b>${s.code}</b> · v=${s.v_shallow_kms} km/s · Tunnel dist: ${s.tunnel_dist_km} km`)
      .on('click', () => inspectLaStation(s))
      .addTo(grpLaSta);
  });

  const dasRes = await fetch('das_ridgecrest.json');
  DAS_DATA = await dasRes.json();
  const chs = DAS_DATA.channels;
  for (let i = 0; i < chs.length - 1; i++) {
    const c0 = chs[i], c1 = chs[i + 1];
    const z = c0.anom_z;
    const col = z > 1.0 ? '#ff4da6' : (z > 0.3 ? '#ffa64d' : (z < -0.5 ? '#3ee2ff' : '#80a8d8'));
    L.polyline([[c0.lat, c0.lon], [c1.lat, c1.lon]], { color: col, weight: 6, opacity: 0.92 })
      .bindTooltip(`<b>16m DAS Ch ${c0.ch}</b> (${(c0.dist_m/1000).toFixed(2)} km)<br/>8–18 Hz: ${c0.hf_db>=0?'+':''}${c0.hf_db} dB · Scatter: ${c0.scatter} · Anom: ${z>=0?'+':''}${z}σ`)
      .on('click', () => inspectDasChannel(c0))
      .addTo(grpDas);
  }
  DAS_DATA.targets.forEach(t => {
    const icon = L.divIcon({
      className: 'target-icon', iconSize: [52, 38], iconAnchor: [26, 14],
      html: `<div class="target-ring soft" style="border-color:#ff52a8;"><div class="target-dot"></div></div><div style="color:#ff86c4">${t.id}</div>`
    });
    L.marker([t.lat, t.lon], { icon })
      .bindTooltip(`<b>${t.id} (METER-SCALE DAS HIT)</b><br/>${(t.dist_m/1000).toFixed(2)} km · 8–18 Hz ${t.hf_db>=0?'+':''}${t.hf_db} dB · Scatter ${t.scatter}`)
      .on('click', () => {
        const nearest = chs.reduce((a, b) => Math.abs(b.dist_m - t.dist_m) < Math.abs(a.dist_m - t.dist_m) ? b : a, chs[0]);
        inspectDasChannel(nearest);
      })
      .addTo(grpDas);
  });

  const ivRes = await fetch('das_imperial.json');
  IV_DATA = await ivRes.json();
  const ivc = IV_DATA.channels;
  for (let i = 0; i < ivc.length - 1; i++) {
    const c0 = ivc[i], c1 = ivc[i + 1];
    const z = c0.vdi;
    const col = z > 0.7 ? '#ff4da6' : (z > 0.25 ? '#ffa64d' : (z < -0.35 ? '#3ee2ff' : '#52e8a8'));
    L.polyline([[c0.lat, c0.lon], [c1.lat, c1.lon]], { color: col, weight: 6, opacity: 0.92 })
      .bindTooltip(`<b>4m Imperial DAS Ch ${c0.ch}</b> (${(c0.dist_m/1000).toFixed(2)} km)<br/>VDI: ${z>=0?'+':''}${z}σ (${c0.concordance}% agree) · 15–38 Hz: ${c0.hf_db>=0?'+':''}${c0.hf_db} dB · f-k: ${c0.fk_back}`)
      .on('click', () => inspectImperialChannel(c0))
      .addTo(grpDas);
  }
  IV_DATA.targets.forEach(t => {
    const icon = L.divIcon({
      className: 'target-icon', iconSize: [52, 38], iconAnchor: [26, 14],
      html: `<div class="target-ring soft" style="border-color:#52f2b4;"><div class="target-dot"></div></div><div style="color:#72f8c4">${t.id}</div>`
    });
    L.marker([t.lat, t.lon], { icon })
      .bindTooltip(`<b>${t.id} (4m DAS FUSED VDI)</b><br/>${(t.dist_m/1000).toFixed(2)} km · VDI +${t.vdi}σ (${t.concordance}% agree) · 15–38 Hz ${t.hf_db>=0?'+':''}${t.hf_db} dB`)
      .on('click', () => {
        const nearest = ivc.reduce((a, b) => Math.abs(b.dist_m - t.dist_m) < Math.abs(a.dist_m - t.dist_m) ? b : a, ivc[0]);
        inspectImperialChannel(nearest);
      })
      .addTo(grpDas);
  });

  const insarRes = await fetch('insar_manifest.json');
  INSAR_DATA = await insarRes.json();
  INSAR_DATA.bowls.forEach(b => {
    const icon = L.divIcon({
      className: 'target-icon', iconSize: [58, 36], iconAnchor: [29, 13],
      html: `<div class="target-ring soft" style="border-color:#ff944d;width:20px;height:20px;"><div class="target-dot"></div></div><div style="color:#ffae70;font-size:9px;">${b.id}</div>`
    });
    L.marker([b.lat, b.lon], { icon })
      .bindTooltip(`<b>${b.id} · 100m Orbital Sentinel-1 InSAR Bowl</b><br/>Local High-Pass: <b>${b.hp_mm} mm</b> · Total (2015–26): ${b.total_mm} mm (${b.rate_mmyr} mm/yr)`)
      .on('click', () => inspectInsarBowl(b))
      .addTo(grpInsarBowls);
  });

  await loadRegion('conus', false);
}

// Wire controls
document.querySelectorAll('.reg-btn[data-region]').forEach(b => b.addEventListener('click', () => loadRegion(b.dataset.region, true)));
document.getElementById('btn-la-jump').addEventListener('click', async () => {
  if (activeRegion !== 'california') await loadRegion('california', false);
  setActiveLayer('la_urban');
  document.getElementById('chk-tunnels').checked = true;
  document.getElementById('chk-rays').checked = true;
  if (!map.hasLayer(grpTunnels)) map.addLayer(grpTunnels);
  if (!map.hasLayer(grpRays)) map.addLayer(grpRays);
  map.flyTo([34.045, -118.29], 11, { duration: 1.0 });
});
document.getElementById('btn-das-jump').addEventListener('click', async () => {
  if (activeRegion !== 'california') await loadRegion('california', false);
  setActiveLayer('insar_full');
  map.flyTo([35.651, -117.715], 12, { duration: 1.0 });
  showDasOverview();
});
document.getElementById('btn-iv-jump').addEventListener('click', async () => {
  if (activeRegion !== 'california') await loadRegion('california', false);
  setActiveLayer('grav_hp_mgal');
  map.flyTo([32.990, -115.535], 11, { duration: 1.0 });
  showImperialOverview();
});
document.getElementById('btn-insar-jump').addEventListener('click', async () => {
  if (activeRegion !== 'california') await loadRegion('california', false);
  setActiveLayer('insar_hp');
  document.getElementById('chk-tunnels').checked = true;
  document.getElementById('chk-insar-bowls').checked = true;
  if (!map.hasLayer(grpTunnels)) map.addLayer(grpTunnels);
  if (!map.hasLayer(grpInsarBowls)) map.addLayer(grpInsarBowls);
  map.flyTo([34.02, -118.25], 11, { duration: 1.0 });
  if (INSAR_DATA && INSAR_DATA.bowls && INSAR_DATA.bowls.length) {
    const laFirst = INSAR_DATA.bowls.find(b => b.id.startsWith('LA-SAR')) || INSAR_DATA.bowls[0];
    inspectInsarBowl(laFirst);
  }
});

document.querySelectorAll('.layer-btn').forEach(b => b.addEventListener('click', () => setActiveLayer(b.dataset.layer)));
document.querySelectorAll('.pill').forEach(p => p.addEventListener('click', () => {
  jointMode = p.dataset.mode;
  document.querySelectorAll('.pill').forEach(x => x.classList.toggle('active', x === p));
  renderActiveCanvas();
}));

[['w-speed','v-ws'], ['w-amp','v-wa'], ['w-tide','v-wt'], ['w-grav','v-wg'], ['w-insar','v-wi']].forEach(([id, vid]) => {
  document.getElementById(id).addEventListener('input', e => {
    document.getElementById(vid).textContent = parseFloat(e.target.value).toFixed(2);
    renderActiveCanvas();
  });
});
document.getElementById('s-opacity').addEventListener('input', e => {
  document.getElementById('v-op').textContent = Math.round(parseFloat(e.target.value)*100) + '%';
  renderActiveCanvas();
});
document.getElementById('s-sigma').addEventListener('input', e => {
  document.getElementById('v-sig').textContent = parseFloat(e.target.value).toFixed(1) + ' σ';
  renderActiveCanvas();
});
document.getElementById('s-conc').addEventListener('input', e => {
  document.getElementById('v-conc').textContent = parseInt(e.target.value, 10) + '%';
  renderActiveCanvas();
});

[
  ['chk-targets', grpTargets], ['chk-landmarks', grpLandmarks],
  ['chk-seis', grpSeis], ['chk-gps', grpGps],
  ['chk-tunnels', grpTunnels], ['chk-rays', grpRays],
  ['chk-das', grpDas], ['chk-insar-bowls', grpInsarBowls]
].forEach(([id, grp]) => {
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
        print(f"HOTBOD v0.6 Explorer live at http://127.0.0.1:{port}  (Ctrl+C to stop)", flush=True)
        httpd.serve_forever()


def main() -> None:
    ap = argparse.ArgumentParser(description="Build & serve the HOTBOD v0.6 Multi-Region + DAS + Sentinel-1 InSAR Explorer")
    ap.add_argument("--regions", nargs="+", default=["conus", "california", "germany", "china"], choices=list(REGIONS.keys()))
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--build-only", action="store_true")
    args = ap.parse_args()

    build_explorer_bundle(regions=args.regions)
    if not args.build_only:
        serve_explorer(port=args.port)


if __name__ == "__main__":
    main()
