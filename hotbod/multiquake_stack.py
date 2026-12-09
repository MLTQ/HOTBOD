#!/usr/bin/env python3
"""
HOTBOD Multi-Quake Over-Constrained Seismic Error & Eikonal Tomography Engine.

Queries USGS for the N largest azimuthally balanced shallow M6.7+ earthquakes
(default 24, configurable up to 100 via --n-quakes), downloads calibrated EarthScope
LHZ waveforms across ~240 CONUS broadband stations, and measures per-station &
2D-gridded over-constrained prediction errors:
  - Phase arrival-time residual dtau (s) via array-stacked cross-correlation
  - Azimuthally stacked Eikonal Rayleigh-wave phase velocity anomaly dc/c (%)
  - Station-persistent crustal site amplification anomaly (dB)
  - Statistical confidence (t-statistic / z-score across N independent quakes)
  - Azimuthal scattering / directional variance (sharp lateral boundary detector)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pymseed
import requests
from scipy import interpolate, signal

from .geo import DATA_DIR, EARTH_RADIUS_M, unit_xyz
from .seismic_tomo import cosine_bandpass_integrate

CACHE_DIR = DATA_DIR / "multiquake"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

CONUS_CENTER_LAT = 39.5
CONUS_CENTER_LON = -98.0


def great_circle_dist_az(lat1: float, lon1: float, lat2: np.ndarray | float, lon2: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
    """Return (dist_deg, back_azimuth_deg from point 2 looking toward point 1)."""
    p1 = math.radians(lat1)
    l1 = math.radians(lon1)
    p2 = np.radians(lat2)
    l2 = np.radians(lon2)
    dl = l1 - l2
    cos_d = np.clip(np.sin(p1) * np.sin(p2) + np.cos(p1) * np.cos(p2) * np.cos(dl), -1.0, 1.0)
    dist_deg = np.degrees(np.arccos(cos_d))
    # Azimuth from (lat2, lon2) toward (lat1, lon1) = back-azimuth at station
    y = np.sin(dl) * np.cos(p1)
    x = np.cos(p2) * np.sin(p1) - np.sin(p2) * np.cos(p1) * np.cos(dl)
    baz = (np.degrees(np.arctan2(y, x)) + 360.0) % 360.0
    return dist_deg, baz


def select_azimuthal_quakes(n_quakes: int = 24) -> list[dict[str, Any]]:
    cat_path = CACHE_DIR / "usgs_m67_catalog.json"
    if not cat_path.exists():
        print("Querying USGS M6.7+ shallow earthquake catalog (2021-2026)...")
        r = requests.get(
            "https://earthquake.usgs.gov/fdsnws/event/1/query",
            params={
                "format": "geojson",
                "minmagnitude": "6.7",
                "maxdepth": "110",
                "starttime": "2021-01-01",
                "endtime": "2026-12-01",
                "orderby": "magnitude",
                "limit": "220",
            },
            timeout=60,
        )
        r.raise_for_status()
        cat_path.write_text(r.text, encoding="utf-8")

    data = json.loads(cat_path.read_text(encoding="utf-8"))
    cands: list[dict[str, Any]] = []
    for f in data.get("features", []):
        p = f["properties"]
        lon, lat, depth = f["geometry"]["coordinates"]
        dist_deg, baz = great_circle_dist_az(lat, lon, CONUS_CENTER_LAT, CONUS_CENTER_LON)
        dist_f, baz_f = float(dist_deg), float(baz)
        # Clean teleseismic Rayleigh range: 22 to 130 deg from CONUS center
        if not (22.0 <= dist_f <= 130.0):
            continue
        t_s = float(p["time"]) / 1000.0
        cands.append({
            "id": str(f["id"]),
            "mag": float(p["mag"]),
            "place": str(p["place"]),
            "lat": float(lat),
            "lon": float(lon),
            "depth_km": float(depth),
            "origin_s": t_s,
            "origin_utc": dt.datetime.fromtimestamp(t_s, tz=dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "dist_deg": dist_f,
            "baz_deg": baz_f,
        })

    # Round-robin across 8 compass octants (45 deg each) by magnitude so all azimuths are covered!
    octants: list[list[dict[str, Any]]] = [[] for _ in range(8)]
    for q in cands:
        octants[int(q["baz_deg"] // 45.0) % 8].append(q)

    selected: list[dict[str, Any]] = []
    used_ids: set[str] = set()
    # Avoid two earthquakes within 4 hours of each other (clean isolated wave trains)
    def far_in_time(q: dict[str, Any]) -> bool:
        return all(abs(q["origin_s"] - s["origin_s"]) > 4 * 3600.0 for s in selected)

    while len(selected) < n_quakes:
        added_any = False
        for oct_list in octants:
            while oct_list:
                cand = oct_list.pop(0)
                if cand["id"] not in used_ids and far_in_time(cand):
                    selected.append(cand)
                    used_ids.add(cand["id"])
                    added_any = True
                    break
            if len(selected) >= n_quakes:
                break
        if not added_any:
            break

    print(f"Selected {len(selected)} azimuthally balanced M6.7+ earthquakes (M{min(q['mag'] for q in selected):.1f}–M{max(q['mag'] for q in selected):.1f})")
    return selected


def select_conus_stations(min_deg: float = 1.05, max_stations: int = 240) -> list[dict[str, Any]]:
    meta_path = CACHE_DIR / "conus_lhz_stations.txt"
    if not meta_path.exists():
        print("Fetching CONUS EarthScope LHZ broadband station catalog...")
        r = requests.get(
            "https://service.earthscope.org/fdsnws/station/1/query",
            params={
                "channel": "LHZ",
                "minlatitude": "24.5",
                "maxlatitude": "50.5",
                "minlongitude": "-126.0",
                "maxlongitude": "-66.0",
                "starttime": "2023-01-01",
                "endtime": "2026-11-01",
                "level": "channel",
                "format": "text",
            },
            timeout=60,
        )
        r.raise_for_status()
        meta_path.write_text(r.text, encoding="utf-8")

    # Prefer permanent backbone networks first (high uptime across multi-year catalog)
    net_pri = {"IU": 0, "II": 0, "US": 1, "TA": 2, "N4": 2, "UW": 3, "BK": 3, "CI": 3, "UU": 3, "WY": 3, "CN": 3, "LD": 4, "NN": 4, "TX": 4}
    loc_rank = {"00": 0, "": 1, "--": 1, "10": 2, "01": 3}

    # Keep the latest valid epoch per (net, sta) that covers recent years
    best: dict[tuple[str, str], tuple[int, int, dict[str, Any]]] = {}
    for line in meta_path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        p = line.split("|")
        if len(p) < 16:
            continue
        net, sta, loc, cha = p[0].strip(), p[1].strip(), p[2].strip(), p[3].strip()
        try:
            lat, lon, scale, sr = float(p[4]), float(p[5]), float(p[11]), float(p[14])
            units = p[13].strip().upper()
            end_s = p[16].strip() if len(p) > 16 else ""
        except ValueError:
            continue
        if units != "M/S" or not (1e3 < abs(scale) < 1e13) or not (0.9 <= sr <= 1.1):
            continue
        # Prefer channels still open or active through 2025+
        open_rank = 0 if (not end_s or end_s >= "2025-06-01") else 1
        lrank = loc_rank.get(loc, 10)
        key = (net, sta)
        rec = {
            "net": net, "sta": sta, "loc": loc if loc else "--", "cha": cha,
            "lat": lat, "lon": lon, "scale": scale, "pri": net_pri.get(net, 6),
        }
        if key not in best or (open_rank, lrank) < (best[key][0], best[key][1]):
            best[key] = (open_rank, lrank, rec)

    all_sta = sorted([v[2] for v in best.values()], key=lambda s: (s["pri"], s["net"], s["sta"]))
    selected: list[dict[str, Any]] = []
    sel_xyz: list[np.ndarray] = []
    cos_lim = math.cos(math.radians(min_deg))
    for s in all_sta:
        if len(selected) >= max_stations:
            break
        v = unit_xyz(s["lat"], s["lon"])
        if sel_xyz and float(np.max(np.dot(np.asarray(sel_xyz), v))) > cos_lim:
            continue
        selected.append(s)
        sel_xyz.append(v)

    print(f"Selected {len(selected)} spatially balanced CONUS broadband LHZ stations (from {len(all_sta)})")
    return selected


def process_single_quake(
    q: dict[str, Any],
    stations: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Download, calibrate, cross-correlate phase arrival residuals & amplitudes for one earthquake."""
    qid = q["id"]
    q_cache = CACHE_DIR / f"quake_{qid}.npz"
    if q_cache.exists():
        d = np.load(q_cache)
        return {k: d[k] for k in d.files}

    # Window covering Rayleigh arrival across CONUS (c ~ 3.2 - 4.4 km/s)
    origin_s = q["origin_s"]
    epi_xyz = unit_xyz(q["lat"], q["lon"])
    sta_lats = np.array([s["lat"] for s in stations])
    sta_lons = np.array([s["lon"] for s in stations])
    sta_xyz = unit_xyz(sta_lats, sta_lons)
    dist_km = np.arccos(np.clip(sta_xyz @ epi_xyz, -1.0, 1.0)) * (EARTH_RADIUS_M / 1000.0)

    t_win_0 = origin_s + max(120.0, float(np.min(dist_km)) / 4.8 - 240.0)
    t_win_1 = origin_s + float(np.max(dist_km)) / 3.0 + 300.0
    n_full = int(round(t_win_1 - t_win_0))
    if n_full < 600 or n_full > 6000:
        return None

    fmt = lambda ts: dt.datetime.fromtimestamp(ts, tz=dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    s0, s1 = fmt(t_win_0), fmt(t_win_1)

    mseed_path = CACHE_DIR / f"mseed_{qid}.mseed"
    if not mseed_path.exists():
        # Split into 2 POST requests (~120 stations each) for reliability
        chunks = []
        for b in range(0, len(stations), 120):
            sub = stations[b : b + 120]
            body = "\n".join(f"{s['net']} {s['sta']} {s['loc']} {s['cha']} {s0} {s1}" for s in sub) + "\n"
            try:
                r = requests.post(
                    "https://service.earthscope.org/fdsnws/dataselect/1/query",
                    data=body.encode("utf-8"),
                    headers={"Content-Type": "text/plain"},
                    timeout=90,
                )
                if r.status_code == 200 and r.content:
                    chunks.append(r.content)
            except Exception:
                continue
        mseed_path.write_bytes(b"".join(chunks))

    raw = mseed_path.read_bytes()
    if len(raw) < 20_000:
        return None

    traces: dict[tuple[str, str], list[tuple[float, float, np.ndarray]]] = {}
    tl = pymseed.MS3TraceList.from_buffer(raw, unpack_data=True)
    for tid in tl:
        parts = tid.sourceid.split(":")[-1].split("_")
        if len(parts) < 2:
            continue
        segs = traces.setdefault((parts[0], parts[1]), [])
        for seg in tid:
            if seg.samplecnt > 0 and seg.samprate > 0:
                segs.append((float(seg.starttime_seconds), float(seg.samprate), np.array(seg.np_datasamples, dtype=np.float64, copy=True)))

    grid_t = t_win_0 + np.arange(n_full, dtype=np.float64)
    edge = np.ones(n_full, dtype=np.float64)
    ramp = min(90, n_full // 8)
    w = 0.5 * (1.0 - np.cos(np.pi * np.arange(ramp) / ramp))
    edge[:ramp] = w
    edge[-ramp:] = w[::-1]

    idx_ok: list[int] = []
    vels: list[np.ndarray] = []
    for idx, s in enumerate(stations):
        segs = traces.get((s["net"], s["sta"]))
        if not segs:
            continue
        segs.sort(key=lambda x: x[0])
        buf = np.full(n_full, np.nan, dtype=np.float64)
        for st_s, sr, data in segs:
            seg_t = st_s + np.arange(len(data), dtype=np.float64) / sr
            i0 = max(0, int(math.ceil(seg_t[0] - t_win_0)))
            i1 = min(n_full, int(math.floor(seg_t[-1] - t_win_0)) + 1)
            if i1 > i0:
                buf[i0:i1] = np.interp(grid_t[i0:i1], seg_t, data)
        valid = np.isfinite(buf)
        if float(np.mean(valid)) < 0.94:
            continue
        if not np.all(valid):
            ii = np.arange(n_full)
            buf = np.interp(ii, ii[valid], buf[valid])
        if np.std(buf) < 1e-3:
            continue
        buf = buf - np.median(buf)
        x = np.linspace(-1.0, 1.0, n_full)
        buf = (buf - (np.dot(buf, x) / np.dot(x, x)) * x) * edge
        idx_ok.append(idx)
        vels.append(buf / s["scale"])

    if len(idx_ok) < 35:
        return None

    vel_arr = np.asarray(vels, dtype=np.float64)
    # 35–85 s crustal/lithospheric Rayleigh wave band (centered ~50 s, lambda ~ 190 km)
    disp = cosine_bandpass_integrate(vel_arr, 1.0, f1=0.010, f2=0.013, f3=0.026, f4=0.032)
    t_after_o = grid_t - origin_s
    dk = dist_km[idx_ok]

    # Compute envelope & peak inside physical Rayleigh window [3.15, 4.35 km/s]
    env = np.abs(signal.hilbert(disp, axis=1))
    n_ok = len(idx_ok)
    peaks = np.zeros(n_ok)
    tau_env = np.zeros(n_ok)
    for i in range(n_ok):
        mask = (t_after_o >= dk[i] / 4.35) & (t_after_o <= dk[i] / 3.15)
        ii = np.where(mask)[0]
        if len(ii) < 20:
            continue
        sub = env[i, ii]
        pk = float(np.max(sub))
        peaks[i] = pk
        w_s = np.maximum(sub - 0.72 * pk, 0.0) ** 2
        tau_env[i] = float(np.sum(t_after_o[ii] * w_s) / max(np.sum(w_s), 1e-12))

    # QC on amplitude consistency & linear moveout
    valid_p = (peaks > 1e-6) & (peaks < 0.5) & (tau_env > 100.0)
    if int(np.sum(valid_p)) < 30:
        return None

    # Robust distance attenuation curve log10(A) vs dist
    log_p = np.log10(np.clip(peaks, 1e-9, 1.0))
    poly_a = np.polyfit(dk[valid_p], log_p[valid_p], deg=1)
    amp_db = 20.0 * (log_p - np.polyval(poly_a, dk))

    # Robust linear reference travel time tau_ref = a + dist / c_q
    poly_t = np.polyfit(dk[valid_p], tau_env[valid_p], deg=1)
    c_q = 1.0 / max(poly_t[0], 0.15)
    if not (3.3 <= c_q <= 4.35):
        return None
    tau_pred = np.polyval(poly_t, dk)
    dtau_env = tau_env - tau_pred

    keep = valid_p & (np.abs(amp_db) < 14.0) & (np.abs(dtau_env) < 35.0)
    if int(np.sum(keep)) < 30:
        return None

    # --- High-precision phase arrival refinement via array-stacked cross-correlation ---
    # Extract 320-second waveform windows centered at each station's predicted moveout tau_pred
    win_half = 160
    win_len = 2 * win_half
    aligned = np.zeros((n_ok, win_len), dtype=np.float64)
    tuk = signal.windows.tukey(win_len, alpha=0.25)
    for i in range(n_ok):
        if not keep[i]:
            continue
        c_idx = int(round(tau_pred[i] + origin_s - t_win_0))
        i0, i1 = c_idx - win_half, c_idx + win_half
        if i0 >= 0 and i1 <= n_full:
            seg = disp[i, i0:i1] * tuk
            norm = float(np.sqrt(np.mean(seg**2))) + 1e-12
            aligned[i] = seg / norm
        else:
            keep[i] = False

    if int(np.sum(keep)) < 25:
        return None

    # Build normalized array-mean reference waveform (2 iterations to sharpen stack)
    dtau_cc = np.zeros(n_ok, dtype=np.float64)
    cc_max = np.zeros(n_ok, dtype=np.float64)
    max_lag = 32  # ±32 s search around linear prediction (prevents cycle skipping at 50s period!)
    lags = np.arange(-max_lag, max_lag + 1)

    ref_wave = np.mean(aligned[keep], axis=0)
    ref_wave /= float(np.linalg.norm(ref_wave)) + 1e-12

    for _it in range(2):
        for i in range(n_ok):
            if not keep[i]:
                continue
            w_i = aligned[i]
            n_i = float(np.linalg.norm(w_i)) + 1e-12
            best_c = -1.0
            best_lag = 0.0
            corrs = np.empty(len(lags))
            for k, lag in enumerate(lags):
                if lag >= 0:
                    c_val = float(np.dot(w_i[lag:], ref_wave[: win_len - lag])) / n_i
                else:
                    c_val = float(np.dot(w_i[: win_len + lag], ref_wave[-lag:])) / n_i
                corrs[k] = c_val
            k_best = int(np.argmax(corrs))
            best_c = float(corrs[k_best])
            # Parabolic sub-sample lag refinement
            if 0 < k_best < len(lags) - 1:
                y0, y1, y2 = corrs[k_best - 1], corrs[k_best], corrs[k_best + 1]
                denom = (y0 - 2.0 * y1 + y2)
                delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-9 else 0.0
                best_lag = float(lags[k_best]) + float(np.clip(delta, -0.5, 0.5))
            else:
                best_lag = float(lags[k_best])
            dtau_cc[i] = best_lag  # positive lag -> wave arrived LATE (+s -> slow/soft!)
            cc_max[i] = best_c

        # Re-stack aligned waveforms using high-coherence stations
        hi = keep & (cc_max > 0.55)
        if int(np.sum(hi)) < 20:
            break
        shifted = []
        for i in np.where(hi)[0]:
            sh = int(round(dtau_cc[i]))
            shifted.append(np.roll(aligned[i], -sh))
        ref_wave = np.mean(shifted, axis=0)
        ref_wave /= float(np.linalg.norm(ref_wave)) + 1e-12

    good = keep & (cc_max > 0.50) & (np.abs(dtau_cc) < 28.0)
    if int(np.sum(good)) < 22:
        return None

    # Re-center residual mean to zero and refine linear trend across good stations
    g_idx = np.where(good)[0]
    poly_r = np.polyfit(dk[g_idx], dtau_cc[g_idx], deg=1)
    dtau_clean = dtau_cc[g_idx] - np.polyval(poly_r, dk[g_idx])
    c_phase = 1.0 / (1.0 / c_q + poly_r[0])

    sta_indices = np.array([idx_ok[i] for i in g_idx], dtype=np.int32)
    out = {
        "sta_idx": sta_indices,
        "dtau_s": dtau_clean.astype(np.float32),
        "amp_db": amp_db[g_idx].astype(np.float32),
        "cc": cc_max[g_idx].astype(np.float32),
        "dist_km": dk[g_idx].astype(np.float32),
        "c_phase": np.float32(c_phase),
        "baz_deg": np.float32(q["baz_deg"]),
        "mag": np.float32(q["mag"]),
    }
    np.savez_compressed(q_cache, **out)
    return out


def run_multiquake_stack(n_quakes: int = 24, max_stations: int = 240) -> dict[str, Any]:
    out_path = CACHE_DIR / f"multiquake_stack_N{n_quakes}.npz"
    if out_path.exists():
        print(f"Using cached multi-quake stack: {out_path}")
        d = np.load(out_path, allow_pickle=True)
        return {k: d[k] for k in d.files}

    quakes = select_azimuthal_quakes(n_quakes=n_quakes)
    stations = select_conus_stations(min_deg=1.05, max_stations=max_stations)
    n_sta = len(stations)

    print(f"Processing {len(quakes)} earthquakes across {n_sta} CONUS stations (6 parallel threads)...")
    t0 = time.time()
    q_results: list[tuple[dict[str, Any], dict[str, Any]]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        futs = {pool.submit(process_single_quake, q, stations): q for q in quakes}
        for k, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            q = futs[fut]
            res = fut.result()
            if res is not None:
                q_results.append((q, res))
            if k % 4 == 0 or k == len(quakes):
                print(
                    f"  Quake {k:2d}/{len(quakes)} ({len(q_results)} clean) | "
                    f"elapsed {time.time()-t0:.1f}s",
                    flush=True,
                )

    q_results.sort(key=lambda x: x[0]["origin_s"])
    n_clean_q = len(q_results)
    if n_clean_q < 5:
        raise RuntimeError(f"Too few clean earthquakes solved ({n_clean_q})")

    # CONUS 2D grid for azimuthally stacked Eikonal phase velocity & amplification
    glat_1d = np.linspace(25.0, 50.0, 126)
    glon_1d = np.linspace(-125.5, -66.5, 237)
    glon, glat = np.meshgrid(glon_1d, glat_1d)
    lat0, lon0 = CONUS_CENTER_LAT, CONUS_CENTER_LON
    km_per_lat = 111.13

    def to_km(la: np.ndarray, lo: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return (lo - lon0) * km_per_lat * np.cos(np.radians(la)), (la - lat0) * km_per_lat

    sx_all, sy_all = to_km(np.array([s["lat"] for s in stations]), np.array([s["lon"] for s in stations]))
    gx, gy = to_km(glat, glon)
    gpts = np.column_stack([gx.ravel() / 1000.0, gy.ravel() / 1000.0])
    dy_km = (glat_1d[1] - glat_1d[0]) * km_per_lat
    dx_km = (glon_1d[1] - glon_1d[0]) * km_per_lat * np.cos(np.radians(glat))
    g_xyz = unit_xyz(glat.ravel(), glon.ravel())

    # Accumulate per-quake Eikonal speed maps & per-station error arrays
    dc_stack = np.zeros((n_clean_q, glat.shape[0], glat.shape[1]), dtype=np.float32)
    amp_stack = np.zeros((n_clean_q, glat.shape[0], glat.shape[1]), dtype=np.float32)
    per_sta_obs: list[list[dict[str, float | str]]] = [[] for _ in range(n_sta)]

    for qi, (q, res) in enumerate(q_results):
        sidx = res["sta_idx"].astype(int)
        dtau = res["dtau_s"].astype(np.float64)
        adb = res["amp_db"].astype(np.float64)
        c_ph = float(res["c_phase"])
        baz_q = float(res["baz_deg"])

        for k, si in enumerate(sidx):
            per_sta_obs[si].append({
                "qid": q["id"],
                "place": q["place"],
                "mag": round(float(q["mag"]), 1),
                "baz": round(baz_q, 1),
                "dtau": round(float(dtau[k]), 2),
                "amp_db": round(float(adb[k]), 2),
                "cc": round(float(res["cc"][k]), 2),
            })

        pts_q = np.column_stack([sx_all[sidx] / 1000.0, sy_all[sidx] / 1000.0])
        epi_xyz = unit_xyz(q["lat"], q["lon"])
        g_dist_km = (np.arccos(np.clip(g_xyz @ epi_xyz, -1.0, 1.0)) * (EARTH_RADIUS_M / 1000.0)).reshape(glat.shape)

        rbf_dt = interpolate.RBFInterpolator(pts_q, dtau, kernel="thin_plate_spline", smoothing=2.2)
        dt_g = rbf_dt(gpts).reshape(glat.shape)
        tau_g = g_dist_km / c_ph + dt_g

        dt_dy, dt_dx = np.gradient(tau_g)
        slow = np.hypot(dt_dx / dx_km, dt_dy / dy_km)
        c_loc = 1.0 / np.clip(slow, 0.19, 0.34)
        dc_stack[qi] = np.clip(((c_loc - c_ph) / c_ph) * 100.0, -14.0, 14.0)

        rbf_a = interpolate.RBFInterpolator(pts_q, adb, kernel="thin_plate_spline", smoothing=3.0)
        amp_stack[qi] = np.clip(rbf_a(gpts).reshape(glat.shape), -10.0, 10.0)

    # Azimuthally stacked maps (median + std + t-statistic across all N earthquakes!)
    dc_med = np.median(dc_stack, axis=0).astype(np.float32)
    dc_std = np.std(dc_stack, axis=0).astype(np.float32) + 1e-4
    dc_tstat = (np.mean(dc_stack, axis=0) / (dc_std / math.sqrt(n_clean_q))).astype(np.float32)

    amp_med = np.median(amp_stack, axis=0).astype(np.float32)
    amp_std = np.std(amp_stack, axis=0).astype(np.float32) + 1e-4
    amp_tstat = (np.mean(amp_stack, axis=0) / (amp_std / math.sqrt(n_clean_q))).astype(np.float32)

    # Per-station stacked statistics
    sta_records: list[dict[str, Any]] = []
    valid_sx, valid_sy = [], []
    for si, s in enumerate(stations):
        obs = per_sta_obs[si]
        if len(obs) < max(4, n_clean_q // 5):
            continue
        dts = np.array([o["dtau"] for o in obs], dtype=np.float64)
        adbs = np.array([o["amp_db"] for o in obs], dtype=np.float64)
        n_o = len(obs)
        dt_mean, dt_sd = float(np.mean(dts)), float(np.std(dts)) + 0.05
        a_mean, a_sd = float(np.mean(adbs)), float(np.std(adbs)) + 0.05
        # Sample stacked grid dc/c at station
        gi = int(np.clip(round((s["lat"] - glat_1d[0]) / (glat_1d[1] - glat_1d[0])), 0, len(glat_1d) - 1))
        gj = int(np.clip(round((s["lon"] - glon_1d[0]) / (glon_1d[1] - glon_1d[0])), 0, len(glon_1d) - 1))

        valid_sx.append(sx_all[si])
        valid_sy.append(sy_all[si])
        sta_records.append({
            "code": f"{s['net']}.{s['sta']}",
            "lat": round(s["lat"], 4),
            "lon": round(s["lon"], 4),
            "n_quakes": n_o,
            "dtau_mean_s": round(dt_mean, 2),
            "dtau_std_s": round(dt_sd, 2),
            "dtau_tstat": round(dt_mean / (dt_sd / math.sqrt(n_o)), 2),
            "amp_mean_db": round(a_mean, 2),
            "amp_std_db": round(a_sd, 2),
            "amp_tstat": round(a_mean / (a_sd / math.sqrt(n_o)), 2),
            "dc_pct": round(float(dc_med[gi, gj]), 2),
            "az_scatter_s": round(dt_sd, 2),
            "obs": obs,
        })

    # Coverage mask: within 320 km of at least one well-observed station
    vsx, vsy = np.asarray(valid_sx), np.asarray(valid_sy)
    d2 = (gx.ravel()[:, None] - vsx[None, :]) ** 2 + (gy.ravel()[:, None] - vsy[None, :]) ** 2
    cov_mask = (np.sqrt(np.min(d2, axis=1)) <= 320.0).reshape(glat.shape)

    # Also build azimuthal scattering map from station dtau_std
    sc_pts = np.column_stack([vsx / 1000.0, vsy / 1000.0])
    sc_vals = np.array([r["az_scatter_s"] for r in sta_records], dtype=np.float64)
    scatter_grid = interpolate.RBFInterpolator(sc_pts, sc_vals, kernel="thin_plate_spline", smoothing=4.0)(gpts).reshape(glat.shape).astype(np.float32)

    print(
        f"Stacked {n_clean_q} earthquakes across {len(sta_records)} well-observed CONUS stations! "
        f"Total raypaths = {sum(r['n_quakes'] for r in sta_records):,} | "
        f"dc/c range [{np.min(dc_med[cov_mask]):+.1f}%, {np.max(dc_med[cov_mask]):+.1f}%] | "
        f"max |t-stat| = {np.max(np.abs(dc_tstat[cov_mask])):.1f} sigma"
    )

    payload = {
        "n_quakes": np.int32(n_clean_q),
        "quakes_json": json.dumps([q for q, _ in q_results]),
        "stations_json": json.dumps(sta_records),
        "glat_1d": glat_1d.astype(np.float32),
        "glon_1d": glon_1d.astype(np.float32),
        "cov_mask": cov_mask,
        "dc_med": dc_med,
        "dc_std": dc_std,
        "dc_tstat": dc_tstat,
        "amp_med": amp_med,
        "amp_std": amp_std,
        "amp_tstat": amp_tstat,
        "scatter_grid": scatter_grid,
    }
    np.savez_compressed(out_path, **payload)
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description="HOTBOD Multi-Quake Stacked Error & Eikonal Tomography")
    ap.add_argument("--n-quakes", type=int, default=24, help="Number of azimuthally balanced M6.7+ quakes (e.g. 24 or 100)")
    ap.add_argument("--max-stations", type=int, default=240)
    args = ap.parse_args()
    run_multiquake_stack(n_quakes=args.n_quakes, max_stations=args.max_stations)


if __name__ == "__main__":
    main()
