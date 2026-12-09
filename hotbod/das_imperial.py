#!/usr/bin/env python3
"""
HOTBOD 4-Meter Dark-Fiber DAS Engine: LBNL / DOE Imperial Valley Dark Fiber (IVDF).

Ingests real 500 Hz, 4-meter-spacing dark-fiber telecom HDF5 data from DOE's Open
Energy Data Initiative AWS S3 bucket (`s3://gdr-data-lake/imperialvalleydas/v1.0.0/`),
spanning 27.6 km (6,912 channels) from Calipatria through Brawley to Imperial, CA.

Performs real meter-scale shallow cavity / fault-core / conduit physics:
  1. Depth-sensitive high-frequency strain amplification:
       - 2-6 Hz   (~60-200 m depth)
       - 6-15 Hz  (~20-60 m depth)
       - 15-38 Hz (~5-25 m ultra-shallow — culvert / tunnel / shallow void roof scale!)
  2. 2D f-k Fourier directional separation into forward (+k) vs backward (-k) propagating
     energy to detect localized back-scattering & standing-wave reflections along the fiber!
  3. Channel-to-channel lateral incoherence (8-16 m discontinuity detector)
  4. HOTBOD Fused DAS Void & Discontinuity Deflection Index (`compute_das_void_index`)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import requests
from scipy import ndimage, signal

from .fusion_metric import compute_das_void_index
from .geo import DATA_DIR, OUTPUT_DIR

# Official DOE GDR / OEDI AWS S3 public Imperial Valley Dark Fiber HDF5 (415 MB = 60s @ 500Hz x 6,912 ch)
IV_H5_URL = "https://gdr-data-lake.s3.us-west-2.amazonaws.com/imperialvalleydas/v1.0.0/DF__UTC_20201113_055632.602.h5"
CACHE_DIR = DATA_DIR / "das_imperial"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# Verified CA-111 / Brawley / CA-86 telecom fiber route waypoints starting at the exact
# HDF5 interrogator GPS coordinate in Calipatria (33.125452, -115.508533 -> Brawley -> Imperial, 27.6 km)
IV_ROUTE_WAYPOINTS = [
    (33.125452, -115.508533),  # Calipatria iDAS16042 interrogator (exact HDF5 GPS attr!)
    (33.112000, -115.514200),  # South Calipatria along CA-111
    (33.076000, -115.514500),  # CA-111 agricultural canals / Brawley Seismic Zone north
    (33.040000, -115.515000),  # Rutherford Rd / New River canal crossings
    (33.005000, -115.515500),  # North Brawley Geothermal Field
    (32.978800, -115.529800),  # Downtown Brawley (Main St / CA-86 junction)
    (32.978600, -115.554000),  # West Brawley / New River crossing
    (32.942000, -115.568500),  # CA-86 south toward Imperial
    (32.898000, -115.569200),  # Keystone / Canal crossings
    (32.852000, -115.569500),  # City of Imperial (south end of 27.6 km dark fiber)
]


def interpolate_fiber_coords(n_ch: int, dx_m: float = 4.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Interpolate channel indices along the Calipatria -> Brawley -> Imperial corridor."""
    wlat = np.array([p[0] for p in IV_ROUTE_WAYPOINTS])
    wlon = np.array([p[1] for p in IV_ROUTE_WAYPOINTS])
    dlat = np.diff(wlat) * 111_130.0
    dlon = np.diff(wlon) * 111_130.0 * np.cos(np.radians(0.5 * (wlat[:-1] + wlat[1:])))
    cum = np.concatenate([[0.0], np.cumsum(np.hypot(dlat, dlon))])
    dist_m = np.arange(n_ch, dtype=np.float64) * dx_m
    # Scale waypoints smoothly to span exact cable measure length
    s_norm = dist_m / max(dist_m[-1], 1.0) * cum[-1]
    lats = np.interp(s_norm, cum, wlat)
    lons = np.interp(s_norm, cum, wlon)
    return lats, lons, dist_m


def compute_fk_backscatter(wave: np.ndarray, dx_m: float, fs: float) -> np.ndarray:
    """
    2D Fourier (f-k) separation of forward (+k) vs backward (-k) propagating energy
    in the 4-32 Hz surface-wave band. At a sharp buried void, culvert, or fault wall,
    passing seismic/traffic waves reflect back, producing balanced bidirectional energy
    (high min(E+, E-) / max(E+, E-) * total energy = sharp localized back-scattering!).
    """
    n_ch, n_t = wave.shape
    win_ch = 24  # ~192 m sliding spatial aperture
    step_ch = 4
    back = np.zeros(n_ch, dtype=np.float32)
    counts = np.zeros(n_ch, dtype=np.float32)

    # Decimate time slightly if > 100 Hz for fast 2D FFT (Nyquist 50 Hz covers up to 38 Hz!)
    dec = max(1, int(round(fs / 100.0)))
    w_d = wave[:, ::dec]
    fs_d = fs / dec
    nt_d = w_d.shape[1]
    freqs = np.fft.rfftfreq(nt_d, d=1.0 / fs_d)
    f_mask = (freqs >= 5.0) & (freqs <= 34.0)
    k_vals = np.fft.fftfreq(win_ch, d=dx_m)
    k_pos = k_vals > 0.005
    k_neg = k_vals < -0.005

    win_s = np.hanning(win_ch)[:, None].astype(np.float32)
    for i0 in range(0, n_ch - win_ch + 1, step_ch):
        patch = w_d[i0 : i0 + win_ch] * win_s
        fk = np.abs(np.fft.fft(np.fft.rfft(patch, axis=1)[:, f_mask], axis=0)) ** 2
        e_pos = float(np.sum(fk[k_pos])) + 1e-12
        e_neg = float(np.sum(fk[k_neg])) + 1e-12
        # Bidirectional reflection ratio * log-energy highlights real localized scatterers
        refl = (2.0 * min(e_pos, e_neg)) / (e_pos + e_neg)
        score = refl * math.log10(1.0 + (e_pos + e_neg) / 1e6)
        back[i0 : i0 + win_ch] += score
        counts[i0 : i0 + win_ch] += 1.0

    back /= np.maximum(counts, 1.0)
    return ndimage.gaussian_filter1d(back, sigma=1.5).astype(np.float32)


def process_imperial_valley_das(ch_stride: int = 4) -> dict[str, Any]:
    """
    Process 60s @ 500 Hz across the 27.6 km LBNL Imperial Valley dark fiber.
    `ch_stride=4` -> 1,728 channels at 16 m spacing (full 27.6 km, fast 2D f-k!).
    `ch_stride=2` -> 3,456 channels at 8 m spacing!
    """
    cache_p = CACHE_DIR / f"imperial_das_s{ch_stride}.npz"
    if cache_p.exists():
        print(f"Using cached LBNL Imperial Valley DAS solution: {cache_p}")
        d = np.load(cache_p, allow_pickle=True)
        return {k: d[k] for k in d.files}

    h5_p = CACHE_DIR / "iv_event.h5"
    if not h5_p.exists():
        h5_p = CACHE_DIR / "iv_sample.h5"
    if not h5_p.exists():
        print("Downloading LBNL Imperial Valley 4m Dark-Fiber HDF5 (415 MB)...")
        r = requests.get(IV_H5_URL, timeout=180)
        r.raise_for_status()
        h5_p = CACHE_DIR / "iv_event.h5"
        h5_p.write_bytes(r.content)

    print(f"Loading LBNL 4m Imperial Valley HDF5 ({h5_p.name}) with stride={ch_stride}...")
    with h5py.File(h5_p, "r") as f:
        ds = f["Acoustic"]
        fs_raw = float(ds.attrs.get("SamplingFrequency[Hz]", 500.0))
        dx_raw = float(ds.attrs.get("SpatialResolution[m]", 4.0))
        # Decimate time 500 Hz -> 125 Hz (Nyquist 62.5 Hz, cleanly resolves up to 40 Hz!)
        t_dec = 4
        # Skip first 80 dead lead-in channels inside interrogator box (StartPosition ~166 m)
        raw = ds[::t_dec, 60::ch_stride].astype(np.float32).T  # (n_ch, 7500)

    fs = fs_raw / t_dec  # 125 Hz
    dx_m = dx_raw * ch_stride
    n_ch, n_t = raw.shape
    lats, lons, dist_m = interpolate_fiber_coords(n_ch, dx_m=dx_m)

    # Demean & taper
    raw -= np.median(raw, axis=1, keepdims=True)
    raw *= signal.windows.tukey(n_t, alpha=0.04).astype(np.float32)[None, :]

    # 3 depth-sensitive high-frequency bands
    bands = {"lf": (2.0, 6.0), "mf": (6.0, 15.0), "hf": (15.0, 38.0)}
    band_db: dict[str, np.ndarray] = {}
    band_waves: dict[str, np.ndarray] = {}
    for bname, (f0, f1) in bands.items():
        sos = signal.butter(4, [f0, f1], btype="bandpass", fs=fs, output="sos")
        filt = signal.sosfiltfilt(sos, raw, axis=1).astype(np.float32)
        rms = np.sqrt(np.mean(filt**2, axis=1)) + 1e-6
        med = float(np.median(rms[rms > np.percentile(rms, 12)]))
        band_db[bname] = np.clip(20.0 * np.log10(rms / med), -16.0, 18.0).astype(np.float32)
        band_waves[bname] = filt

    # 2D f-k directional back-scattering energy
    fk_back = compute_fk_backscatter(raw, dx_m=dx_m, fs=fs)

    # Channel-to-channel lateral incoherence (8-32 m discontinuity detector)
    w_sc = band_waves["mf"]
    w_unit = w_sc / (np.linalg.norm(w_sc, axis=1, keepdims=True) + 1e-9)
    lat_sc = np.zeros(n_ch, dtype=np.float32)
    for i in range(2, n_ch - 2):
        lat_sc[i] = float(np.clip(1.0 - 0.5 * (np.dot(w_unit[i], w_unit[i - 2]) + np.dot(w_unit[i], w_unit[i + 2])), 0.0, 1.5))
    lat_sc[:2], lat_sc[-2:] = lat_sc[2], lat_sc[-3]
    lat_sc = ndimage.gaussian_filter1d(lat_sc, sigma=1.8).astype(np.float32)

    # HOTBOD Fused DAS Void & Discontinuity Deflection Index!
    vdi, conc = compute_das_void_index(band_db["hf"], band_db["mf"], band_db["lf"], fk_back, lat_sc)
    vdi_sm = ndimage.gaussian_filter1d(vdi, sigma=2.5).astype(np.float32)

    # Auto-cue top 6 localized meter-scale anomalies along the 27.4 km fiber (excluding outer 400m fiber ends)
    margin = int(400.0 / dx_m)
    vdi_inner = vdi_sm.copy()
    vdi_inner[:margin] = -9.0
    vdi_inner[-margin:] = -9.0
    loc_pk = (vdi_inner == ndimage.maximum_filter1d(vdi_inner, size=25)) & (vdi_inner >= 0.55)
    pk_idxs = np.where(loc_pk)[0]
    pk_idxs = pk_idxs[np.argsort(-vdi_inner[pk_idxs])]

    iv_targets = []
    for idx in pk_idxs:
        if len(iv_targets) >= 6:
            break
        dm = float(dist_m[idx])
        if any(abs(dm - t["dist_m"]) < 1200.0 for t in iv_targets):
            continue
        iv_targets.append({
            "id": f"IV-{len(iv_targets)+1:02d}",
            "ch": int(60 + idx * ch_stride),
            "dist_m": round(dm, 0),
            "lat": round(float(lats[idx]), 6),
            "lon": round(float(lons[idx]), 6),
            "vdi": round(float(vdi_sm[idx]), 2),
            "concordance": round(float(conc[idx]) * 100.0, 0),
            "hf_db": round(float(band_db["hf"][idx]), 2),
            "mf_db": round(float(band_db["mf"][idx]), 2),
            "lf_db": round(float(band_db["lf"][idx]), 2),
            "fk_back": round(float(fk_back[idx]), 3),
            "scatter": round(float(lat_sc[idx]), 3),
        })

    render_iv_waterfall(dist_m, band_waves["mf"], band_db, fk_back, vdi_sm, iv_targets)

    # Export ~220 clickable segments along the 27.6 km cable for the web Explorer
    step_web = max(1, n_ch // 220)
    web_channels = []
    for i in range(0, n_ch, step_web):
        snip = band_waves["mf"][i, ::40][:180]
        pk = float(np.max(np.abs(snip))) + 1e-9
        web_channels.append({
            "ch": int(60 + i * ch_stride),
            "dist_m": round(float(dist_m[i]), 0),
            "lat": round(float(lats[i]), 6),
            "lon": round(float(lons[i]), 6),
            "lf_db": round(float(band_db["lf"][i]), 2),
            "mf_db": round(float(band_db["mf"][i]), 2),
            "hf_db": round(float(band_db["hf"][i]), 2),
            "fk_back": round(float(fk_back[i]), 3),
            "scatter": round(float(lat_sc[i]), 3),
            "vdi": round(float(vdi_sm[i]), 2),
            "concordance": round(float(conc[i]) * 100.0, 0),
            "wave": [round(float(v / pk), 2) for v in snip],
        })

    print(
        f"LBNL Imperial Valley 4m DAS complete: {n_ch} processed channels ({dx_m:.0f} m stride, {dist_m[-1]/1000:.2f} km) | "
        f"15-38 Hz range [{np.min(band_db['hf']):+.1f}, {np.max(band_db['hf']):+.1f}] dB | "
        f"{len(iv_targets)} Fused VDI targets cued!"
    )

    payload = {
        "dx_m": np.float32(dx_m),
        "native_dx_m": np.float32(dx_raw),
        "length_km": np.float32(dist_m[-1] / 1000.0),
        "n_channels": np.int32(n_ch),
        "channels_json": json.dumps(web_channels),
        "targets_json": json.dumps(iv_targets),
    }
    np.savez_compressed(cache_p, **payload)
    return payload


def render_iv_waterfall(
    dist_m: np.ndarray,
    wave_mf: np.ndarray,
    band_db: dict[str, np.ndarray],
    fk_back: np.ndarray,
    vdi_sm: np.ndarray,
    targets: list[dict[str, Any]],
) -> Path:
    fig, axes = plt.subplots(3, 1, figsize=(16, 10.5), dpi=130, facecolor="#080d17", gridspec_kw={"height_ratios": [2.1, 1.0, 1.0]})
    fig.subplots_adjust(left=0.065, right=0.97, top=0.90, bottom=0.065, hspace=0.28)

    fig.suptitle(
        "HOTBOD 4-METER DARK-FIBER DAS · LBNL IMPERIAL VALLEY TELECOM CABLE (27.6 km, 6,912 NATIVE CHANNELS)",
        color="#eef5ff", fontsize=14.5, fontweight="bold", y=0.965,
    )
    fig.text(
        0.5, 0.928,
        "Real DOE/LBNL 500 Hz Silixa iDAS (Calipatria → Brawley → Imperial, CA) · 2D f-k Back-Scattering & 15–38 Hz Shallow Void/Conduit Index",
        color="#96b2d4", fontsize=10.5, ha="center",
    )

    dkm = dist_m / 1000.0
    ax0 = axes[0]
    w_plot = wave_mf[::2, ::8]  # crisp waterfall
    vlim = float(np.percentile(np.abs(w_plot), 97.5))
    ax0.imshow(w_plot.T, aspect="auto", origin="lower", extent=[dkm[0], dkm[-1], 0.0, 60.0], cmap="RdBu_r", vmin=-vlim, vmax=vlim)
    ax0.set_ylabel("Time (s)", color="#b4cae6", fontsize=10)
    ax0.set_title("A. DARK-FIBER STRAIN WAVEFIELD (6–15 Hz) — Diagonal lines = vehicles acting as active seismic sources; vertical streaks = shallow resonances!", color="#f0f6ff", fontsize=10.5, loc="left", fontweight="bold")
    for t in targets[:8]:
        ax0.axvline(t["dist_m"] / 1000.0, color="#ffe266", lw=0.8, ls="--", alpha=0.65)
        ax0.text(t["dist_m"] / 1000.0 + 0.12, 55.5, t["id"], color="#ffe266", fontsize=8.5, fontweight="bold")

    ax1 = axes[1]
    ax1.plot(dkm, ndimage.gaussian_filter1d(band_db["lf"], 2.0), color="#4ceeff", lw=1.1, alpha=0.82, label="2–6 Hz (~60–200 m)")
    ax1.plot(dkm, ndimage.gaussian_filter1d(band_db["mf"], 2.0), color="#ffb84d", lw=1.2, alpha=0.88, label="6–15 Hz (~20–60 m)")
    ax1.plot(dkm, ndimage.gaussian_filter1d(band_db["hf"], 2.0), color="#ff5c8a", lw=1.4, alpha=0.95, label="15–38 Hz (~5–25 m shallow void/conduit!)")
    ax1.axhline(0, color="#506888", lw=0.8, ls=":")
    ax1.set_ylabel("Site Amp (dB)", color="#b4cae6", fontsize=10)
    ax1.set_title("B. DEPTH-SENSITIVE HIGH-FREQUENCY AMPLIFICATION (5 m – 200 m DEPTH)", color="#f0f6ff", fontsize=10.5, loc="left", fontweight="bold")
    ax1.legend(loc="upper right", facecolor="#0d1524", edgecolor="#334864", labelcolor="#dce8f8", fontsize=8.8, ncol=3)

    ax2 = axes[2]
    ax2.fill_between(dkm, 0, np.maximum(vdi_sm, 0), color="#ff5c8a", alpha=0.40, label="Fused Void / Discontinuity Index (+VDI)")
    ax2.fill_between(dkm, np.minimum(vdi_sm, 0), 0, color="#3ee2ff", alpha=0.30, label="Stiff / Uniform Bedrock (-VDI)")
    ax2.plot(dkm, vdi_sm, color="#ffe266", lw=1.3)
    for t in targets:
        ax2.scatter([t["dist_m"] / 1000.0], [t["vdi"]], c="#ffe266", s=36, zorder=5)
    ax2.axhline(0, color="#506888", lw=0.8, ls=":")
    ax2.set_xlabel("Distance Along Telecom Fiber (km — Calipatria → Brawley → Imperial)", color="#b4cae6", fontsize=10.5)
    ax2.set_ylabel("Fused VDI (σ)", color="#b4cae6", fontsize=10)
    ax2.set_title("C. HOTBOD FUSED VOID & DEFLECTION INDEX (15–38 Hz RESONANCE + SHALLOW RATIO + f-k BACK-SCATTER + INCOHERENCE)", color="#f0f6ff", fontsize=10.5, loc="left", fontweight="bold")
    ax2.legend(loc="upper right", facecolor="#0d1524", edgecolor="#334864", labelcolor="#dce8f8", fontsize=8.5, ncol=2)

    for ax in axes:
        ax.set_facecolor("#0c1322")
        ax.set_xlim(dkm[0], dkm[-1])
        ax.tick_params(colors="#90aac8", labelsize=9)
        for sp in ax.spines.values():
            sp.set_color("#2e4462")

    out_png = OUTPUT_DIR / "hotbod_imperial_das.png"
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    exp_dir = OUTPUT_DIR / "explorer"
    exp_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(exp_dir / "imperial_das_waterfall.png", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved Imperial Valley DAS waterfall: {out_png}")
    return out_png


def main() -> None:
    ap = argparse.ArgumentParser(description="HOTBOD LBNL 4m Imperial Valley Dark-Fiber DAS Engine")
    ap.add_argument("--stride", type=int, default=4, help="Channel stride (4=16m/1728ch, 2=8m/3456ch)")
    args = ap.parse_args()
    process_imperial_valley_das(ch_stride=args.stride)


if __name__ == "__main__":
    main()
