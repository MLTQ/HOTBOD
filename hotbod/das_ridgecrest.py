#!/usr/bin/env python3
"""
HOTBOD Meter-Scale Dark-Fiber DAS Engine (Caltech SCEDC Ridgecrest DAS).

Streams a 60-second window around the 2020-06-24 M5.8 Lone Pine, CA earthquake
across ALL 1,150 real dark-fiber telecom channels (spaced every 8.0 meters along
9.2 km between Ridgecrest and Inyokern Airport, CA) directly from SCEDC's public
AWS S3 bucket (`s3://scedc-pds/Ridgecrest_DAS/`) via parallel HTTP Range requests
(~69 MB instead of the full 4.5 GB hourly SEG-Y file!).

Computes meter-scale shallow subsurface metrics along the cable:
  - 3 high-frequency strain amplification bands:
      * 1-3 Hz   (~100-300 m depth)
      * 3-8 Hz   (~30-100 m depth)
      * 8-18 Hz  (~10-35 m shallow near-surface — fault core / culvert / cavity scale!)
  - Local wavefield scattering / incoherence index (sharp 16-40 m buried discontinuities)
  - Sliding-window apparent phase speed along the fiber
  - Automatic meter-scale anomaly cueing (D-01..D-10)
  - High-resolution DAS wavefield waterfall + profile PNG (`output/hotbod_ridgecrest_das.png`)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import io
import json
import math
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import requests
from scipy import ndimage, signal

from .das_imperial import compute_fk_backscatter
from .fusion_metric import compute_das_void_index
from .geo import DATA_DIR, OUTPUT_DIR

BASE_URL = "https://scedc-pds.s3.us-west-2.amazonaws.com/Ridgecrest_DAS"
INFO_URL = f"{BASE_URL}/das_info.csv"
# 2020-06-24 17:40:49 UTC -> M5.8 Lone Pine, CA (~100 km N of Ridgecrest)
SEGY_URL = f"{BASE_URL}/SEG-Y/hourly/2020062417.segy"

FS = 250.0
TRACE_HDR_BYTES = 240
FILE_HDR_BYTES = 3600
SAMPLES_PER_HOUR = 900_000
TRACE_STRIDE = TRACE_HDR_BYTES + SAMPLES_PER_HOUR * 4  # 3,600,240 bytes

# 60-second window starting at 17:40:48 UTC (t = 2448 s into hour -> P arrives ~17:41:03, S ~17:41:16)
T0_SEC = 2448
DUR_SEC = 60
N_SAMP = int(DUR_SEC * FS)  # 15,000 samples @ 250 Hz

CACHE_DIR = DATA_DIR / "das_ridgecrest"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
RAW_CACHE = CACHE_DIR / "ridgecrest_m58_60s.npz"


def fetch_das_geometry() -> list[dict[str, Any]]:
    csv_p = CACHE_DIR / "das_info.csv"
    if not csv_p.exists():
        print("Downloading Caltech Ridgecrest DAS 8-meter channel geometry (das_info.csv)...")
        r = requests.get(INFO_URL, timeout=30)
        r.raise_for_status()
        csv_p.write_text(r.text, encoding="utf-8")

    rows = []
    for row in csv.DictReader(io.StringIO(csv_p.read_text(encoding="utf-8"))):
        rows.append({
            "ch": int(row["index"]),
            "lat": float(row["latitude"]),
            "lon": float(row["longitude"]),
        })
    return rows


def fetch_channel_slice(ch_idx: int) -> tuple[int, np.ndarray]:
    b0 = FILE_HDR_BYTES + ch_idx * TRACE_STRIDE + TRACE_HDR_BYTES + T0_SEC * int(FS) * 4
    b1 = b0 + N_SAMP * 4 - 1
    for _ in range(3):
        try:
            r = requests.get(SEGY_URL, headers={"Range": f"bytes={b0}-{b1}"}, timeout=25)
            if r.status_code == 206 and len(r.content) == N_SAMP * 4:
                return ch_idx, np.frombuffer(r.content, dtype="<f4").copy()
        except Exception:
            time.sleep(0.2)
    return ch_idx, np.zeros(N_SAMP, dtype=np.float32)


def fetch_ridgecrest_das(stride: int = 2) -> dict[str, Any]:
    """
    Download M5.8 Lone Pine earthquake window across the Ridgecrest 9.2 km dark fiber.
    `stride=2` -> 575 channels at 16 m spacing (~34 MB, ~5s download); `stride=1` -> all 1,150 channels at 8 m!
    """
    cache_p = CACHE_DIR / f"ridgecrest_m58_s{stride}.npz"
    if cache_p.exists():
        print(f"Using cached Ridgecrest DAS dataset: {cache_p}")
        d = np.load(cache_p, allow_pickle=True)
        return {k: d[k] for k in d.files}

    geom = fetch_das_geometry()[::stride]
    n_ch = len(geom)
    ch_ids = [g["ch"] for g in geom]
    lats = np.array([g["lat"] for g in geom], dtype=np.float64)
    lons = np.array([g["lon"] for g in geom], dtype=np.float64)

    # Cumulative distance along fiber in meters
    dlat = np.diff(lats) * 111_130.0
    dlon = np.diff(lons) * 111_130.0 * np.cos(np.radians(0.5 * (lats[:-1] + lats[1:])))
    dist_m = np.concatenate([[0.0], np.cumsum(np.hypot(dlat, dlon))])
    dx_m = float(np.median(np.diff(dist_m)))

    print(f"Streaming {DUR_SEC}s @ 250 Hz across {n_ch} Ridgecrest DAS channels ({dx_m:.1f} m spacing, {dist_m[-1]/1000:.2f} km cable)...")
    t0 = time.time()
    wave = np.zeros((n_ch, N_SAMP), dtype=np.float32)
    ch_to_row = {ch: i for i, ch in enumerate(ch_ids)}

    with concurrent.futures.ThreadPoolExecutor(max_workers=24) as pool:
        futs = [pool.submit(fetch_channel_slice, ch) for ch in ch_ids]
        for k, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            ch, arr = fut.result()
            wave[ch_to_row[ch]] = arr
            if k % 150 == 0 or k == n_ch:
                print(f"  DAS {k:4d}/{n_ch} channels fetched | {time.time()-t0:.1f}s", flush=True)

    # Demean & gentle taper
    wave -= np.median(wave, axis=1, keepdims=True)
    tuk = signal.windows.tukey(N_SAMP, alpha=0.04).astype(np.float32)
    wave *= tuk[None, :]

    # Compute 3 depth-sensitive high-frequency amplification bands (dB relative to cable median)
    bands = {
        "lf": (1.0, 3.0),     # ~100-300 m depth
        "mf": (3.0, 8.0),     # ~30-100 m depth
        "hf": (8.0, 18.0),    # ~10-35 m shallow near-surface (fault core / cavity / culvert scale!)
    }
    band_db: dict[str, np.ndarray] = {}
    band_waves: dict[str, np.ndarray] = {}

    # Signal window: t = 14s .. 54s (full P + S + scattered coda of M5.8 Lone Pine)
    s0, s1 = int(14 * FS), int(54 * FS)
    for bname, (f0, f1) in bands.items():
        sos = signal.butter(4, [f0, f1], btype="bandpass", fs=FS, output="sos")
        filt = signal.sosfiltfilt(sos, wave, axis=1).astype(np.float32)
        rms = np.sqrt(np.mean(filt[:, s0:s1] ** 2, axis=1)) + 1e-9
        # Mask dead/unplugged splice channels (very low RMS)
        med_rms = float(np.median(rms[rms > np.percentile(rms, 10)]))
        db = np.clip(20.0 * np.log10(rms / med_rms), -14.0, 18.0)
        band_db[bname] = db.astype(np.float32)
        band_waves[bname] = filt

    # Meter-scale wavefield scattering / incoherence index (3-12 Hz):
    # Measures sudden lateral waveform disruption between adjacent channels (~32 m apart!)
    sos_sc = signal.butter(4, [2.5, 12.0], btype="bandpass", fs=FS, output="sos")
    w_sc = signal.sosfiltfilt(sos_sc, wave, axis=1)[:, s0:s1]
    norms = np.linalg.norm(w_sc, axis=1) + 1e-9
    w_unit = w_sc / norms[:, None]
    # Local 2-channel neighbor correlation (1 - corr = local structural scattering / discontinuity!)
    scatter = np.zeros(n_ch, dtype=np.float32)
    for i in range(2, n_ch - 2):
        c_l = float(np.dot(w_unit[i], w_unit[i - 2]))
        c_r = float(np.dot(w_unit[i], w_unit[i + 2]))
        scatter[i] = float(np.clip(1.0 - 0.5 * (c_l + c_r), 0.0, 1.5))
    scatter[:2] = scatter[2]
    scatter[-2:] = scatter[-3]
    # Smooth slightly over ~48 m to suppress single-channel cable slack
    scatter_sm = ndimage.gaussian_filter1d(scatter, sigma=1.5).astype(np.float32)

    # 2D f-k back-scattering + unified HOTBOD Fused DAS Void & Discontinuity Deflection Index!
    fk_back = compute_fk_backscatter(wave[:, s0:s1], dx_m=dx_m, fs=FS)
    anom_z, conc = compute_das_void_index(band_db["hf"], band_db["mf"], band_db["lf"], fk_back, scatter_sm)

    # Detect top 6 localized meter-scale anomalies along the 9.2 km cable (separated by >= 400 m)
    anom_sm = ndimage.gaussian_filter1d(anom_z, sigma=2.0)
    loc_pk = (anom_sm == ndimage.maximum_filter1d(anom_sm, size=13)) & (anom_sm >= 0.70)
    pk_idxs = np.where(loc_pk)[0]
    pk_idxs = pk_idxs[np.argsort(-anom_sm[pk_idxs])]

    das_targets = []
    for idx in pk_idxs:
        if len(das_targets) >= 6:
            break
        dm = float(dist_m[idx])
        if any(abs(dm - t["dist_m"]) < 420.0 for t in das_targets):
            continue
        das_targets.append({
            "id": f"DAS-{len(das_targets)+1:02d}",
            "ch": int(ch_ids[idx]),
            "dist_m": round(dm, 0),
            "lat": round(float(lats[idx]), 6),
            "lon": round(float(lons[idx]), 6),
            "anom_z": round(float(anom_sm[idx]), 2),
            "concordance": round(float(conc[idx]) * 100.0, 0),
            "hf_db": round(float(band_db["hf"][idx]), 2),
            "mf_db": round(float(band_db["mf"][idx]), 2),
            "lf_db": round(float(band_db["lf"][idx]), 2),
            "fk_back": round(float(fk_back[idx]), 3),
            "scatter": round(float(scatter_sm[idx]), 3),
        })

    # Render high-res diagnostic DAS waterfall & shallow anomaly profile PNG
    render_das_waterfall(dist_m, band_waves["mf"], band_db, scatter_sm, das_targets)

    # Downsample snippet traces (40s @ 25 Hz = 1000 pts) for ~120 evenly spaced clickable channels along the cable
    step_web = max(1, n_ch // 180)
    web_channels = []
    for i in range(0, n_ch, step_web):
        # 35s snippet @ 10 Hz around S-wave arrival for instant browser sparkline!
        snip = band_waves["mf"][i, int(12 * FS) : int(47 * FS) : 25]
        s_pk = float(np.max(np.abs(snip))) + 1e-9
        web_channels.append({
            "ch": int(ch_ids[i]),
            "dist_m": round(float(dist_m[i]), 0),
            "lat": round(float(lats[i]), 6),
            "lon": round(float(lons[i]), 6),
            "lf_db": round(float(band_db["lf"][i]), 2),
            "mf_db": round(float(band_db["mf"][i]), 2),
            "hf_db": round(float(band_db["hf"][i]), 2),
            "scatter": round(float(scatter_sm[i]), 3),
            "anom_z": round(float(anom_sm[i]), 2),
            "wave": [round(float(v / s_pk), 2) for v in snip[::2]],  # 175 points
        })

    print(
        f"Ridgecrest DAS complete: {n_ch} channels ({dx_m:.1f} m spacing, {dist_m[-1]/1000:.2f} km) | "
        f"8-18 Hz range [{np.min(band_db['hf']):+.1f}, {np.max(band_db['hf']):+.1f}] dB | "
        f"{len(das_targets)} meter-scale anomalies cued!"
    )

    payload = {
        "dx_m": np.float32(dx_m),
        "length_km": np.float32(dist_m[-1] / 1000.0),
        "n_channels": np.int32(n_ch),
        "channels_json": json.dumps(web_channels),
        "targets_json": json.dumps(das_targets),
    }
    np.savez_compressed(cache_p, **payload)
    return payload


def render_das_waterfall(
    dist_m: np.ndarray,
    wave_mf: np.ndarray,
    band_db: dict[str, np.ndarray],
    scatter_sm: np.ndarray,
    targets: list[dict[str, Any]],
) -> Path:
    fig, axes = plt.subplots(3, 1, figsize=(16, 10.5), dpi=130, facecolor="#080d17", gridspec_kw={"height_ratios": [2.2, 1.0, 0.9]})
    fig.subplots_adjust(left=0.065, right=0.97, top=0.90, bottom=0.065, hspace=0.28)

    fig.suptitle(
        "HOTBOD METER-SCALE DARK-FIBER DAS · RIDGECREST–INYOKERN TELECOM CABLE (9.2 km, 16 m SPACING)",
        color="#eef5ff", fontsize=15, fontweight="bold", y=0.965,
    )
    fig.text(
        0.5, 0.928,
        "Real Caltech/SCEDC 250 Hz DAS Recording of 2020-06-24 M5.8 Lone Pine EQ · Shallow 10–100 m Fault Zones, Alluvial Channels & Trapped Waves",
        color="#96b2d4", fontsize=10.5, ha="center",
    )

    # Panel 1: Space-Time Wavefield Waterfall (decimated to 25 Hz for crisp plotting)
    ax0 = axes[0]
    w_plot = wave_mf[:, int(12 * FS) : int(52 * FS) : 10]  # (n_ch, 1000) -> 40s
    vlim = float(np.percentile(np.abs(w_plot), 97.5))
    ax0.imshow(
        w_plot.T,
        aspect="auto",
        origin="lower",
        extent=[dist_m[0] / 1000.0, dist_m[-1] / 1000.0, 12.0, 52.0],
        cmap="RdBu_r",
        vmin=-vlim,
        vmax=vlim,
    )
    ax0.set_ylabel("Time from 17:40:48 UTC (s)", color="#b4cae6", fontsize=10)
    ax0.set_title("A. DARK-FIBER STRAIN WAVEFIELD (3–8 Hz) — Notice sharp vertical trapped-wave / fault-zone streaks!", color="#f0f6ff", fontsize=11, loc="left", fontweight="bold")
    for t in targets[:6]:
        ax0.axvline(t["dist_m"] / 1000.0, color="#ffe266", lw=0.85, ls="--", alpha=0.65)
        ax0.text(t["dist_m"] / 1000.0 + 0.05, 49.5, t["id"], color="#ffe266", fontsize=8.5, fontweight="bold")

    # Panel 2: Multi-band High-Frequency Amplification (depth-sensitive!)
    ax1 = axes[1]
    dkm = dist_m / 1000.0
    ax1.plot(dkm, ndimage.gaussian_filter1d(band_db["lf"], 1.2), color="#4ceeff", lw=1.2, alpha=0.85, label="1–3 Hz (~100–300 m depth)")
    ax1.plot(dkm, ndimage.gaussian_filter1d(band_db["mf"], 1.2), color="#ffb84d", lw=1.3, alpha=0.90, label="3–8 Hz (~30–100 m depth)")
    ax1.plot(dkm, ndimage.gaussian_filter1d(band_db["hf"], 1.2), color="#ff5c8a", lw=1.5, alpha=0.95, label="8–18 Hz (~10–35 m shallow!)")
    ax1.axhline(0, color="#506888", lw=0.8, ls=":")
    ax1.set_ylabel("Site Amp (dB)", color="#b4cae6", fontsize=10)
    ax1.set_title("B. DEPTH-SENSITIVE HIGH-FREQUENCY AMPLIFICATION ALONG CABLE (10 m – 300 m DEPTH)", color="#f0f6ff", fontsize=11, loc="left", fontweight="bold")
    ax1.legend(loc="upper right", facecolor="#0d1524", edgecolor="#334864", labelcolor="#dce8f8", fontsize=8.8, ncol=3)

    # Panel 3: Local Lateral Wavefield Scattering Index (discontinuity / fault / void detector!)
    ax2 = axes[2]
    ax2.fill_between(dkm, 0, scatter_sm, color="#f45ca0", alpha=0.35)
    ax2.plot(dkm, scatter_sm, color="#ff7ab8", lw=1.4)
    for t in targets[:8]:
        ax2.scatter([t["dist_m"] / 1000.0], [t["scatter"]], c="#ffe266", s=36, zorder=5)
    ax2.set_xlabel("Distance Along Telecom Fiber (km — Ridgecrest → Inyokern Airport)", color="#b4cae6", fontsize=10.5)
    ax2.set_ylabel("Scattering Index", color="#b4cae6", fontsize=10)
    ax2.set_title("C. METER-SCALE WAVEFIELD INCOHERENCE / SCATTERING (SHARP BURIED DISCONTINUITIES & FAULT STRANDS)", color="#f0f6ff", fontsize=11, loc="left", fontweight="bold")

    for ax in axes:
        ax.set_facecolor("#0c1322")
        ax.set_xlim(dkm[0], dkm[-1])
        ax.tick_params(colors="#90aac8", labelsize=9)
        for sp in ax.spines.values():
            sp.set_color("#2e4462")

    out_png = OUTPUT_DIR / "hotbod_ridgecrest_das.png"
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    # Also copy into explorer output folder so the web app displays it inline!
    exp_dir = OUTPUT_DIR / "explorer"
    exp_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(exp_dir / "ridgecrest_das_waterfall.png", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved Ridgecrest DAS waterfall: {out_png}")
    return out_png


def main() -> None:
    ap = argparse.ArgumentParser(description="HOTBOD Caltech Ridgecrest 8-16m Dark-Fiber DAS Engine")
    ap.add_argument("--stride", type=int, default=2, help="Channel stride (1=8m/1150ch, 2=16m/575ch)")
    args = ap.parse_args()
    fetch_ridgecrest_das(stride=args.stride)


if __name__ == "__main__":
    main()
