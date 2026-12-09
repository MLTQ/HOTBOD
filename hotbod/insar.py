#!/usr/bin/env python3
"""
HOTBOD Orbital Sentinel-1 InSAR Vertical Deflection Engine.

1. Live California Statewide + Native 100-Meter Sentinel-1 InSAR (2015–2026):
   Streams calibrated float32 vertical displacement GeoTIFFs directly from the
   California DWR / TRE ALTAMIRA ArcGIS ImageServer (`EPSG:4326`, native ~100 m
   pixel spacing, zero authentication required):
     - Statewide California vertical deflection (1024x1024, mm) + 8 km high-pass
       localized subsidence bowl & fault-step residual (for direct fusion into VDI!)
     - Native 100-meter zoom patches directly beneath our 3 ground calibration arrays:
         * Greater Los Angeles (over LA Metro subway tunnels & SCEDC ambient array)
         * Ridgecrest / Indian Wells Valley (over 16m Caltech dark-fiber DAS)
         * Imperial Valley / Brawley (over 4m LBNL dark-fiber DAS)
     - Automatic localized subsidence bowl / differential flexure cueing (`SAR-01..SAR-10`)

2. Global COMET-LiCS Sentinel-1 InSAR Puller (Tracks 1–175 Worldwide, Zero Auth):
   Pulls unwrapped Sentinel-1 interferograms (`geo.unw.tif`) & coherence (`geo.cc.tif`)
   from `https://gws-access.jasmin.ac.uk/public/nceo_geohazards/LiCSAR_products/`
   and converts C-band phase (lambda = 55.46 mm) to mm of line-of-sight deflection.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import requests
from PIL import Image, ImageFile
from scipy import ndimage

ImageFile.LOAD_TRUNCATED_IMAGES = True

from .geo import DATA_DIR, OUTPUT_DIR

CA_INSAR_URL = (
    "https://gis.water.ca.gov/arcgisimg/rest/services/SAR/"
    "Vertical_Displacement_PROVISIONAL_Total_Since_20150613_20260701/ImageServer/exportImage"
)
LICS_BASE_URL = "https://gws-access.jasmin.ac.uk/public/nceo_geohazards/LiCSAR_products"
FT_TO_MM = 304.8
S1_WAVELENGTH_MM = 55.46576  # Sentinel-1 C-band radar wavelength

CACHE_DIR = DATA_DIR / "insar"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
EXPLORER_DIR = OUTPUT_DIR / "explorer"

# Native ~100m zoom patches co-registered directly beneath our ground arrays!
PATCH_SPECS: dict[str, dict[str, Any]] = {
    "ca_state": {
        "name": "California Statewide Sentinel-1 InSAR (2015–2026)",
        "bbox": (-124.42, 32.32, -115.41, 42.25),  # (lon_min, lat_min, lon_max, lat_max)
        "size": (1024, 1024),
        "hp_sigma_px": 9.0,    # ~8 km local high-pass bowl detector
        "full_scale_mm": 600.0,
        "hp_scale_mm": 120.0,
    },
    "la_100m": {
        "name": "Los Angeles 100 m Sentinel-1 InSAR (Subway Calibration)",
        "bbox": (-118.58, 33.68, -117.85, 34.28),
        "size": (660, 660),    # ~100 m native pixel resolution!
        "hp_sigma_px": 14.0,   # ~1.4 km ultra-local bowl / fault detector!
        "full_scale_mm": 90.0,
        "hp_scale_mm": 35.0,
    },
    "ridgecrest_100m": {
        "name": "Ridgecrest 100 m Sentinel-1 InSAR (Over 16m DAS)",
        "bbox": (-117.92, 35.48, -117.48, 35.80),
        "size": (420, 360),
        "hp_sigma_px": 10.0,
        "full_scale_mm": 120.0,
        "hp_scale_mm": 40.0,
    },
    "imperial_100m": {
        "name": "Imperial Valley 100 m Sentinel-1 InSAR (Over 4m DAS)",
        "bbox": (-115.72, 32.72, -115.41, 33.22),
        "size": (360, 520),
        "hp_sigma_px": 12.0,
        "full_scale_mm": 110.0,
        "hp_scale_mm": 35.0,
    },
}


def fetch_ca_insar_grid(key: str) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float, float]]:
    """
    Download (cached) float32 Sentinel-1 vertical displacement (mm) and its high-pass
    local residual (mm) for patch `key`. Row 0 = north (lat_max), Row H-1 = south (lat_min).
    """
    spec = PATCH_SPECS[key]
    lon0, lat0, lon1, lat1 = spec["bbox"]
    w, h = spec["size"]
    cache_p = CACHE_DIR / f"insar_{key}_{w}x{h}.npz"

    if cache_p.exists():
        d = np.load(cache_p)
        return d["disp_mm"].astype(np.float32), d["hp_mm"].astype(np.float32), spec["bbox"]

    print(f"Downloading live Sentinel-1 InSAR float32 grid ({key}: {w}x{h}) from CA DWR ImageServer...")
    r = requests.get(
        CA_INSAR_URL,
        params={
            "bbox": f"{lon0},{lat0},{lon1},{lat1}",
            "bboxSR": 4326,
            "imageSR": 4326,
            "size": f"{w},{h}",
            "format": "tiff",
            "pixelType": "F32",
            "noData": "-9999",
            "f": "image",
        },
        timeout=60,
    )
    r.raise_for_status()
    im = Image.open(io.BytesIO(r.content))
    arr_ft = np.array(im, dtype=np.float32)
    # Physical service range is [-8.03, +1.56] ft; mask ArcGIS NoData & sentinel fill values
    arr_ft[(arr_ft < -9.0) | (arr_ft > 2.2) | (np.abs(arr_ft) < 1e-6)] = np.nan
    disp_mm = (arr_ft * FT_TO_MM).astype(np.float32)

    # Compute masked Gaussian high-pass residual (strips broad regional tilt/aquifer slope,
    # preserving sharp localized subsidence bowls, fault-step boundaries, and flexure!)
    valid = np.isfinite(disp_mm)
    filled = np.where(valid, disp_mm, 0.0)
    w_m = valid.astype(np.float32)
    sig = float(spec["hp_sigma_px"])
    smooth = ndimage.gaussian_filter(filled, sigma=sig) / np.maximum(ndimage.gaussian_filter(w_m, sigma=sig), 1e-4)
    hp_mm = np.where(valid, disp_mm - smooth, np.nan).astype(np.float32)

    np.savez_compressed(cache_p, disp_mm=disp_mm, hp_mm=hp_mm)
    print(
        f"  [{key}] valid={100*float(np.mean(valid)):.1f}% | "
        f"total [{np.nanmin(disp_mm):+.0f}, {np.nanmax(disp_mm):+.0f}] mm | "
        f"high-pass [{np.nanmin(hp_mm):+.0f}, {np.nanmax(hp_mm):+.0f}] mm"
    )
    return disp_mm, hp_mm, spec["bbox"]


def render_diverging_rgba_png(arr_mm: np.ndarray, scale_mm: float, out_path: Path, min_abs_mm: float = 0.0) -> None:
    """
    Encode float32 vertical deflection (mm) into a crisp transparent RGBA PNG overlay:
      - Negative (subsidence / downward bowl / cavity collapse): vivid amber -> hot crimson-magenta
      - Positive (uplift / inflation): cool cerulean -> electric cyan
      - Zero / NaN: transparent
    """
    h, w = arr_mm.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    valid = np.isfinite(arr_mm) & (np.abs(arr_mm) >= min_abs_mm)
    if not np.any(valid):
        Image.fromarray(rgba, mode="RGBA").save(out_path)
        return

    t = np.clip(arr_mm / max(scale_mm, 1e-3), -1.0, 1.0)
    a = np.where(valid, np.power(np.abs(t), 0.68) * 232.0, 0.0)

    pos = valid & (t >= 0)
    neg = valid & (t < 0)

    # Uplift (+): electric cyan
    tp = t[pos]
    rgba[pos, 0] = np.clip(18 + 38 * tp, 0, 255).astype(np.uint8)
    rgba[pos, 1] = np.clip(150 + 100 * tp, 0, 255).astype(np.uint8)
    rgba[pos, 2] = np.clip(225 + 30 * tp, 0, 255).astype(np.uint8)
    rgba[pos, 3] = np.clip(a[pos], 0, 255).astype(np.uint8)

    # Subsidence / downward bowl (-): warm orange -> hot magenta-red
    tn = -t[neg]
    rgba[neg, 0] = np.clip(242 + 13 * tn, 0, 255).astype(np.uint8)
    rgba[neg, 1] = np.clip(158 - 122 * tn, 0, 255).astype(np.uint8)
    rgba[neg, 2] = np.clip(40 + 82 * (tn ** 2), 0, 255).astype(np.uint8)
    rgba[neg, 3] = np.clip(a[neg], 0, 255).astype(np.uint8)

    Image.fromarray(rgba, mode="RGBA").save(out_path)


def detect_insar_bowls(
    hp_mm: np.ndarray,
    disp_mm: np.ndarray,
    bbox: tuple[float, float, float, float],
    prefix: str,
    max_hits: int = 8,
    min_drop_mm: float = 22.0,
    min_sep_deg: float = 0.04,
) -> list[dict[str, Any]]:
    """Detect sharpest localized negative InSAR subsidence / flexure bowls (downward peaks in hp_mm)."""
    lon0, lat0, lon1, lat1 = bbox
    h, w = hp_mm.shape
    neg = np.where(np.isfinite(hp_mm), -hp_mm, -9999.0)  # positive = downward bowl!
    # Mild 2-px smooth to avoid single-pixel radar speckle
    neg_sm = ndimage.gaussian_filter(np.where(neg > -9000, neg, 0.0), sigma=1.8)
    neg_sm = np.where(np.isfinite(hp_mm), neg_sm, -9999.0)

    loc_pk = (neg_sm == ndimage.maximum_filter(neg_sm, size=15)) & (neg_sm >= min_drop_mm)
    rr, cc = np.where(loc_pk)
    order = np.argsort(-neg_sm[rr, cc])

    hits: list[dict[str, Any]] = []
    for idx in order:
        if len(hits) >= max_hits:
            break
        r, c = int(rr[idx]), int(cc[idx])
        lat = lat1 - (r + 0.5) / h * (lat1 - lat0)
        lon = lon0 + (c + 0.5) / w * (lon1 - lon0)
        if any(math.hypot(lat - x["lat"], lon - x["lon"]) < min_sep_deg for x in hits):
            continue
        hits.append({
            "id": f"{prefix}-{len(hits)+1:02d}",
            "lat": round(lat, 5),
            "lon": round(lon, 5),
            "hp_mm": round(float(hp_mm[r, c]), 1),
            "total_mm": round(float(disp_mm[r, c]), 1),
            "rate_mmyr": round(float(disp_mm[r, c]) / 11.05, 1),
        })
    return hits


def sample_statewide_insar_onto_grid(glat_1d: np.ndarray, glon_1d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sample statewide California Sentinel-1 InSAR (total & high-pass mm) onto a regular lat/lon grid."""
    disp_mm, hp_mm, (lon0, lat0, lon1, lat1) = fetch_ca_insar_grid("ca_state")
    h, w = disp_mm.shape
    glon, glat = np.meshgrid(glon_1d, glat_1d)
    col = ((glon - lon0) / (lon1 - lon0)) * (w - 1)
    row = ((lat1 - glat) / (lat1 - lat0)) * (h - 1)

    out_disp = np.full(glat.shape, np.nan, dtype=np.float32)
    out_hp = np.full(glat.shape, np.nan, dtype=np.float32)
    ok = (col >= 0) & (col < w - 1) & (row >= 0) & (row < h - 1)
    r0 = np.round(row[ok]).astype(int)
    c0 = np.round(col[ok]).astype(int)
    out_disp[ok] = disp_mm[r0, c0]
    out_hp[ok] = hp_mm[r0, c0]
    return out_disp, out_hp


def build_insar_explorer_assets() -> dict[str, Any]:
    """Download all CA statewide + 100m zoom patches, render crisp RGBA PNGs, and detect localized bowls."""
    EXPLORER_DIR.mkdir(parents=True, exist_ok=True)
    patches_meta: dict[str, Any] = {}
    all_bowls: list[dict[str, Any]] = []

    for key, spec in PATCH_SPECS.items():
        disp_mm, hp_mm, bbox = fetch_ca_insar_grid(key)
        lon0, lat0, lon1, lat1 = bbox

        full_png = f"insar_{key}_full.png"
        hp_png = f"insar_{key}_hp.png"
        render_diverging_rgba_png(disp_mm, spec["full_scale_mm"], EXPLORER_DIR / full_png)
        render_diverging_rgba_png(hp_mm, spec["hp_scale_mm"], EXPLORER_DIR / hp_png, min_abs_mm=4.0)

        patches_meta[key] = {
            "name": spec["name"],
            "bounds": [[lat0, lon0], [lat1, lon1]],
            "full_png": full_png,
            "hp_png": hp_png,
            "full_scale_mm": spec["full_scale_mm"],
            "hp_scale_mm": spec["hp_scale_mm"],
            "min_mm": round(float(np.nanmin(disp_mm)), 1),
            "max_mm": round(float(np.nanmax(disp_mm)), 1),
        }

        if key == "la_100m":
            all_bowls.extend(detect_insar_bowls(hp_mm, disp_mm, bbox, "LA-SAR", max_hits=6, min_drop_mm=20.0, min_sep_deg=0.045))
        elif key == "ca_state":
            all_bowls.extend(detect_insar_bowls(hp_mm, disp_mm, bbox, "CA-SAR", max_hits=8, min_drop_mm=140.0, min_sep_deg=0.45))

    manifest = {"patches": patches_meta, "bowls": all_bowls}
    (EXPLORER_DIR / "insar_manifest.json").write_text(json.dumps(manifest, separators=(",", ":")), encoding="utf-8")
    print(f"Built orbital Sentinel-1 InSAR Explorer assets ({len(patches_meta)} patches, {len(all_bowls)} localized bowls detected)")
    return manifest


def fetch_comet_lics_frame(frame_id: str) -> Path:
    """
    Zero-auth global Sentinel-1 InSAR puller for ANY COMET-LiCS frame worldwide
    (e.g., `170A_04675_131008`). Downloads the latest unwrapped interferogram
    (`geo.unw.tif`) & coherence (`geo.cc.tif`) and converts radians -> mm LOS deflection.
    """
    track = str(int(frame_id[:3]))
    ifg_dir_url = f"{LICS_BASE_URL}/{track}/{frame_id}/interferograms/"
    print(f"Listing global COMET-LiCS interferograms at {ifg_dir_url}...")
    r = requests.get(ifg_dir_url, timeout=30)
    r.raise_for_status()
    pairs = sorted(set(re.findall(r'href="(\d{8}_\d{8})/?"', r.text)))
    if not pairs:
        raise RuntimeError(f"No interferogram pairs found for frame {frame_id}")

    latest = pairs[-1]
    # JASMIN serves each pair as an HTML pointer file listing direct .public URLs
    unw_url = f"{ifg_dir_url}{latest}/{latest}.geo.unw.tif"
    r_pair = requests.get(f"{ifg_dir_url}{latest}", timeout=30)
    if r_pair.ok:
        m = re.search(r"href=['\"]([^'\"]+\.geo\.unw\.tif)['\"]", r_pair.text)
        if m:
            unw_url = m.group(1)
            if not unw_url.startswith("http"):
                unw_url = f"{ifg_dir_url}{latest}/{unw_url}"

    out_dir = CACHE_DIR / "lics" / frame_id
    out_dir.mkdir(parents=True, exist_ok=True)
    tif_p = out_dir / f"{latest}.geo.unw.tif"
    if not tif_p.exists():
        print(f"Downloading unwrapped Sentinel-1 interferogram {latest} ({unw_url})...")
        r2 = requests.get(unw_url, timeout=90)
        r2.raise_for_status()
        tif_p.write_bytes(r2.content)

    # Convert unwrapped phase (radians) -> mm line-of-sight deflection: d_los = -lambda / (4*pi) * phi
    arr_rad = np.array(Image.open(tif_p), dtype=np.float32)
    arr_rad[(arr_rad == 0) | ~np.isfinite(arr_rad) | (np.abs(arr_rad) > 1e4)] = np.nan
    arr_mm = (-S1_WAVELENGTH_MM / (4.0 * math.pi)) * arr_rad
    print(
        f"COMET-LiCS {frame_id} ({latest}): shape={arr_mm.shape} | "
        f"valid={100.0 * np.isfinite(arr_mm).mean():.1f}% | "
        f"LOS deflection range [{np.nanpercentile(arr_mm, 1):+.1f}, {np.nanpercentile(arr_mm, 99):+.1f}] mm (1-99%)"
    )
    return tif_p


def main() -> None:
    ap = argparse.ArgumentParser(description="HOTBOD Orbital Sentinel-1 InSAR Engine")
    ap.add_argument("--lics-frame", type=str, default=None, help="Optional global COMET-LiCS frame ID to pull (e.g. 170A_04675_131008)")
    args = ap.parse_args()
    build_insar_explorer_assets()
    if args.lics_frame:
        fetch_comet_lics_frame(args.lics_frame)


if __name__ == "__main__":
    main()
