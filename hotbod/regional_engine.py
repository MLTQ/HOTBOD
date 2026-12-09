#!/usr/bin/env python3
"""
HOTBOD v0.3 High-Fidelity Multi-Region Engine:
  - USA (CONUS): 36 quakes x ~460 LHZ stations (shallow 18-40s + deep 40-90s depth slicing),
                 ~420 CONUS NGL 5-min GPS M2 stations, native high-res NOAA 4 km Isostatic
                 Gravity + 60 km High-Pass Local Gravity Residual, US Karst/Cave & LA Subway truth.
  - Germany & Central Europe: 24 quakes x ~105 BGR + GEOFON LHZ stations, ~160 NGL GPS M2 stations.
  - China & East Asia: 24 quakes x ~59 EarthScope LHZ stations (IC/HK/TW/JP/KS), ~200 NGL GPS M2 stations.

Plus automated 2D multi-modal anomaly peak/cluster detection ("Target Cueing").
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pymseed
import requests
from scipy import interpolate, ndimage, signal

from .body_tide import NGL_HOLDINGS_URL, fetch_and_fit_station
from .conus_tide_gravity import load_conus_isostatic_gravity
from .geo import DATA_DIR, EARTH_RADIUS_M, unit_xyz
from .multiquake_stack import great_circle_dist_az
from .seismic_tomo import cosine_bandpass_integrate

CACHE_ROOT = DATA_DIR / "regions_v3"
CACHE_ROOT.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class RegionSpec:
    key: str
    name: str
    lat_min: float
    lat_max: float
    lon_min: float
    lon_max: float
    grid_rows: int
    grid_cols: int
    fdsn_urls: tuple[str, ...]       # (station_base_url, ...)
    min_sta_deg: float
    max_seismic: int
    n_quakes: int
    min_gps_deg: float
    max_gps: int
    cov_km: float
    smooth_dt: float
    smooth_amp: float
    smooth_gps: float
    has_noaa_gravity: bool = False
    default_zoom: int = 5


REGIONS: dict[str, RegionSpec] = {
    "conus": RegionSpec(
        key="conus",
        name="USA (CONUS High-Fidelity)",
        lat_min=24.8, lat_max=50.0, lon_min=-125.5, lon_max=-66.5,
        grid_rows=180, grid_cols=360,
        fdsn_urls=("https://service.earthscope.org",),
        min_sta_deg=0.58, max_seismic=460, n_quakes=36,
        min_gps_deg=0.95, max_gps=420,
        cov_km=240.0, smooth_dt=1.4, smooth_amp=2.0, smooth_gps=2.2,
        has_noaa_gravity=True, default_zoom=4,
    ),
    "california": RegionSpec(
        key="california",
        name="California Ultra-HD (NOTA GPS + SCEDC/NCEDC + 4 km Grav)",
        lat_min=32.4, lat_max=42.1, lon_min=-124.5, lon_max=-114.1,
        grid_rows=240, grid_cols=240,
        fdsn_urls=("https://service.earthscope.org", "https://service.scedc.caltech.edu", "https://service.ncedc.org"),
        min_sta_deg=0.22, max_seismic=260, n_quakes=24,
        min_gps_deg=0.18, max_gps=520,
        cov_km=110.0, smooth_dt=0.65, smooth_amp=0.95, smooth_gps=0.75,
        has_noaa_gravity=True, default_zoom=6,
    ),
    "germany": RegionSpec(
        key="germany",
        name="Germany & Central Europe",
        lat_min=45.6, lat_max=55.6, lon_min=4.5, lon_max=16.8,
        grid_rows=140, grid_cols=170,
        fdsn_urls=("https://eida.bgr.de", "https://geofon.gfz-potsdam.de"),
        min_sta_deg=0.28, max_seismic=130, n_quakes=24,
        min_gps_deg=0.48, max_gps=170,
        cov_km=120.0, smooth_dt=0.8, smooth_amp=1.2, smooth_gps=1.0,
        has_noaa_gravity=False, default_zoom=6,
    ),
    "china": RegionSpec(
        key="china",
        name="China & East Asia",
        lat_min=18.5, lat_max=51.5, lon_min=75.0, lon_max=144.0,
        grid_rows=160, grid_cols=300,
        fdsn_urls=("https://service.earthscope.org",),
        min_sta_deg=0.60, max_seismic=90, n_quakes=24,
        min_gps_deg=1.65, max_gps=220,
        cov_km=520.0, smooth_dt=3.2, smooth_amp=4.0, smooth_gps=3.5,
        has_noaa_gravity=False, default_zoom=4,
    ),
}

# Verified real-world karst/cave systems, ore provinces, and underground calibration landmarks
CALIBRATION_LANDMARKS: dict[str, list[dict[str, Any]]] = {
    "conus": [
        {"name": "Mammoth Cave System (World's Longest Karst Cave)", "kind": "cave", "lat": 37.1870, "lon": -86.1005, "note": "685+ km mapped limestone cave passages; classic low-density karst platform."},
        {"name": "Carlsbad Caverns / Guadalupe Karst", "kind": "cave", "lat": 32.1753, "lon": -104.4439, "note": "Massive sulfuric-acid dissolution caverns at Permian Reef / Delaware Basin edge."},
        {"name": "Jewel & Wind Cave (Black Hills Uplift)", "kind": "cave", "lat": 43.5564, "lon": -103.4790, "note": "Over 600 km combined cave network ringing a dense Precambrian crystalline dome."},
        {"name": "Florida Karst & Sinkhole Belt (Ocala)", "kind": "cave", "lat": 29.1872, "lon": -82.1401, "note": "Porous Floridan limestone aquifer with pervasive flooded caverns & sinkholes."},
        {"name": "Edwards Karst Aquifer (Texas)", "kind": "cave", "lat": 29.7030, "lon": -98.1245, "note": "Faulted Cretaceous karst carbonate conduit system along Balcones Escarpment."},
        {"name": "Midcontinent Rift (Duluth / Lake Superior Iron-Copper)", "kind": "ore", "lat": 45.2000, "lon": -93.1000, "note": "+60 mGal buried basalt/gabbro rift — world-class dense mafic 'superglue' target."},
        {"name": "Bingham Canyon / Wasatch Porphyry Copper Belt", "kind": "ore", "lat": 40.5230, "lon": -112.1510, "note": "Major dense intrusive porphyry copper/gold province at Basin & Range margin."},
        {"name": "Carlin Gold Trend (Nevada)", "kind": "ore", "lat": 40.9100, "lon": -116.3500, "note": "Deep crustal fault-controlled gold belt on western craton boundary."},
        {"name": "Yellowstone Caldera & Magma Reservoir", "kind": "volcanic", "lat": 44.4280, "lon": -110.5885, "note": "Textbook slow/hot upper-crustal low-velocity & low-gravity anomaly."},
        {"name": "Cheyenne Mountain Complex (Granite Calibration Ref)", "kind": "bunker_ref", "lat": 38.7443, "lon": -104.8464, "note": "Excavated inside rigid Pikes Peak granite batholith (~300m scale; requires >15 Hz local array)."},
    ],
    "california": [
        {"name": "Caltech Ridgecrest 8m Dark-Fiber DAS Array", "kind": "bunker_ref", "lat": 35.6510, "lon": -117.7180, "note": "9.2 km live dark-fiber telecom DAS (8–16 m channel spacing, 250 Hz, 10–35 m shallow resolution!)."},
        {"name": "LBNL Imperial Valley 4m Dark-Fiber DAS", "kind": "volcanic", "lat": 33.0050, "lon": -115.5250, "note": "28 km DOE/LBNL dark-fiber geothermal DAS array over the Salton Trough / Brawley Seismic Zone."},
        {"name": "Long Valley Supervolcano Caldera", "kind": "volcanic", "lat": 37.7000, "lon": -118.8700, "note": "Classic deep low-density (-45 mGal) + slow upper-crust magma reservoir anomaly."},
        {"name": "The Geysers / Clear Lake Geothermal Field", "kind": "volcanic", "lat": 38.7800, "lon": -122.7600, "note": "World's largest geothermal steam field over a shallow silicic magma intrusion."},
        {"name": "Mother Lode / Sierra Foothills Ultramafic Gold Belt", "kind": "ore", "lat": 38.0000, "lon": -120.4000, "note": "Dense ophiolite / ultramafic suture zone & historic California gold mineralization belt."},
        {"name": "Coso Geothermal & Volcanic Field", "kind": "volcanic", "lat": 36.0200, "lon": -117.8100, "note": "Active shallow crustal magma/geothermal anomaly just north of Ridgecrest."},
        {"name": "Lava Beds / Medicine Lake Basalt Caves", "kind": "cave", "lat": 41.7120, "lon": -121.5080, "note": "Over 800 mapped volcanic lava tube caves across a Quaternary shield volcano."},
        {"name": "Moaning & Mercer Karst Caverns (Sierra Marble Belt)", "kind": "cave", "lat": 38.0750, "lon": -120.4700, "note": "Calaveras marble karst cave systems embedded in the Sierra Foothills metamorphic belt."},
        {"name": "San Joaquin / Central Valley Deep Sedimentary Trough", "kind": "basin", "lat": 36.1000, "lon": -119.6500, "note": "Thick low-velocity alluvium & major groundwater subsidence zone tracked by NOTA GPS."},
    ],
    "germany": [
        {"name": "Swabian Jura Karst & Blauhöhle Cave System", "kind": "cave", "lat": 48.4160, "lon": 9.7840, "note": "Extensive Jurassic limestone karst plateau and deep phreatic cave network."},
        {"name": "Harz Mountains Historic Ore District", "kind": "ore", "lat": 51.7550, "lon": 10.6180, "note": "Dense Paleozoic crystalline horst with dense silver/lead/zinc/copper veins."},
        {"name": "Erzgebirge (Ore Mountains) Tin/Lithium/Uranium Belt", "kind": "ore", "lat": 50.5900, "lon": 12.9700, "note": "Crystalline granite/metamorphic ore province along German-Czech border."},
        {"name": "Upper Rhine Graben (Rift Basin)", "kind": "basin", "lat": 48.8500, "lon": 8.0500, "note": "Active extensional sedimentary rift trough — slow soft crust vs. Vosges/Black Forest."},
        {"name": "Eifel Volcanic Field (Laacher See)", "kind": "volcanic", "lat": 50.4130, "lon": 7.2700, "note": "Quaternary volcanic mantle plume / low-velocity upper-mantle anomaly."},
        {"name": "Berlin U-Bahn & Deep Bunker Calibration Zone", "kind": "bunker_ref", "lat": 52.5200, "lon": 13.4050, "note": "Soft North German Basin sediments + extensive shallow metro & WWII tunnel truth."},
    ],
    "china": [
        {"name": "Guilin / Guangxi Tower Karst & Mega-Caves", "kind": "cave", "lat": 25.2740, "lon": 110.2990, "note": "One of Earth's largest karst cave & subterranean river provinces."},
        {"name": "Bayan Obo (World's Largest Rare-Earth / Iron Deposit)", "kind": "ore", "lat": 41.7970, "lon": 109.9680, "note": "Massive dense carbonatite-hosted iron + REE ore complex on North China Craton margin."},
        {"name": "Sichuan Sedimentary Basin", "kind": "basin", "lat": 30.6500, "lon": 104.8000, "note": "Deep cratonic sedimentary basin boxed in by rigid Longmenshan thrust belt."},
        {"name": "Tarim Cratonic Basin", "kind": "basin", "lat": 40.0000, "lon": 83.0000, "note": "Rigid Precambrian basement block beneath thick low-velocity desert sediments."},
        {"name": "North China Craton / Tan-Lu Fault Zone", "kind": "ore", "lat": 36.8000, "lon": 118.2000, "note": "Major lithospheric-scale strike-slip suture & Jiaodong gold province."},
    ],
}


def select_region_quakes(spec: RegionSpec) -> list[dict[str, Any]]:
    cat_path = DATA_DIR / "multiquake" / "usgs_m67_catalog.json"
    if not cat_path.exists():
        cat_path.parent.mkdir(parents=True, exist_ok=True)
        r = requests.get(
            "https://earthquake.usgs.gov/fdsnws/event/1/query",
            params={
                "format": "geojson", "minmagnitude": "6.7", "maxdepth": "110",
                "starttime": "2021-01-01", "endtime": "2026-12-01",
                "orderby": "magnitude", "limit": "220",
            },
            timeout=60,
        )
        r.raise_for_status()
        cat_path.write_text(r.text, encoding="utf-8")

    clat = 0.5 * (spec.lat_min + spec.lat_max)
    clon = 0.5 * (spec.lon_min + spec.lon_max)
    data = json.loads(cat_path.read_text(encoding="utf-8"))
    cands: list[dict[str, Any]] = []
    for f in data.get("features", []):
        p = f["properties"]
        lon, lat, depth = f["geometry"]["coordinates"]
        dist_deg, baz = great_circle_dist_az(lat, lon, clat, clon)
        dist_f, baz_f = float(dist_deg), float(baz)
        if not (18.0 <= dist_f <= 135.0):
            continue
        t_s = float(p["time"]) / 1000.0
        cands.append({
            "id": str(f["id"]), "mag": float(p["mag"]), "place": str(p["place"]),
            "lat": float(lat), "lon": float(lon), "depth_km": float(depth),
            "origin_s": t_s,
            "origin_utc": dt.datetime.fromtimestamp(t_s, tz=dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "dist_deg": dist_f, "baz_deg": baz_f,
        })

    octants: list[list[dict[str, Any]]] = [[] for _ in range(8)]
    for q in cands:
        octants[int(q["baz_deg"] // 45.0) % 8].append(q)

    selected: list[dict[str, Any]] = []
    used: set[str] = set()
    while len(selected) < spec.n_quakes:
        progressed = False
        for ol in octants:
            while ol:
                cand = ol.pop(0)
                if cand["id"] not in used and all(abs(cand["origin_s"] - s["origin_s"]) > 4 * 3600.0 for s in selected):
                    selected.append(cand)
                    used.add(cand["id"])
                    progressed = True
                    break
            if len(selected) >= spec.n_quakes:
                break
        if not progressed:
            break
    print(f"[{spec.key}] Selected {len(selected)} azimuthally balanced M6.7+ earthquakes")
    return selected


def select_region_seismic_stations(spec: RegionSpec) -> list[dict[str, Any]]:
    rdir = CACHE_ROOT / spec.key
    rdir.mkdir(parents=True, exist_ok=True)
    loc_rank = {"00": 0, "": 1, "--": 1, "10": 2, "01": 3}
    best: dict[tuple[str, str], tuple[int, int, dict[str, Any]]] = {}

    for u_idx, base_url in enumerate(spec.fdsn_urls):
        meta_p = rdir / f"stations_fdsn_{u_idx}.txt"
        if not meta_p.exists():
            print(f"[{spec.key}] Fetching LHZ catalog from {base_url}...")
            try:
                r = requests.get(
                    f"{base_url}/fdsnws/station/1/query",
                    params={
                        "channel": "LHZ",
                        "minlatitude": str(spec.lat_min),
                        "maxlatitude": str(spec.lat_max),
                        "minlongitude": str(spec.lon_min),
                        "maxlongitude": str(spec.lon_max),
                        "starttime": "2023-01-01",
                        "endtime": "2026-11-01",
                        "level": "channel",
                        "format": "text",
                    },
                    timeout=60,
                )
                meta_p.write_text(r.text if r.status_code == 200 else "", encoding="utf-8")
            except Exception as exc:
                print(f"[{spec.key}] Warning fetching {base_url}: {exc}")
                meta_p.write_text("", encoding="utf-8")

        for line in meta_p.read_text(encoding="utf-8").splitlines():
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
            open_r = 0 if (not end_s or end_s >= "2025-05-01") else 1
            lrank = loc_rank.get(loc, 10)
            key = (net, sta)
            rec = {
                "net": net, "sta": sta, "loc": loc if loc else "--", "cha": cha,
                "lat": lat, "lon": lon, "scale": scale, "base_url": base_url,
            }
            if key not in best or (open_r, lrank) < (best[key][0], best[key][1]):
                best[key] = (open_r, lrank, rec)

    all_s = sorted([v[2] for v in best.values()], key=lambda s: (s["net"], s["sta"]))
    selected: list[dict[str, Any]] = []
    sel_xyz: list[np.ndarray] = []
    cl = math.cos(math.radians(spec.min_sta_deg))
    for s in all_s:
        if len(selected) >= spec.max_seismic:
            break
        v = unit_xyz(s["lat"], s["lon"])
        if sel_xyz and float(np.max(np.dot(np.asarray(sel_xyz), v))) > cl:
            continue
        selected.append(s)
        sel_xyz.append(v)

    print(f"[{spec.key}] Selected {len(selected)} LHZ seismic stations (from {len(all_s)} valid)")
    return selected


def _correlate_band(
    vel_arr: np.ndarray,
    t_after_o: np.ndarray,
    dk: np.ndarray,
    origin_s: float,
    t_win_0: float,
    f_band: tuple[float, float, float, float],
    max_lag: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float] | None:
    """Array-stacked cross-correlation phase arrival & amplitude residual in a single frequency band."""
    n_ok, n_full = vel_arr.shape
    disp = cosine_bandpass_integrate(vel_arr, 1.0, *f_band)
    env = np.abs(signal.hilbert(disp, axis=1))

    peaks = np.zeros(n_ok)
    tau_env = np.zeros(n_ok)
    for i in range(n_ok):
        mask = (t_after_o >= dk[i] / 4.4) & (t_after_o <= dk[i] / 2.85)
        ii = np.where(mask)[0]
        if len(ii) < 20:
            continue
        sub = env[i, ii]
        pk = float(np.max(sub))
        peaks[i] = pk
        w_s = np.maximum(sub - 0.72 * pk, 0.0) ** 2
        tau_env[i] = float(np.sum(t_after_o[ii] * w_s) / max(np.sum(w_s), 1e-12))

    valid_p = (peaks > 1e-6) & (peaks < 0.5) & (tau_env > 80.0)
    if int(np.sum(valid_p)) < 16:
        return None

    log_p = np.log10(np.clip(peaks, 1e-9, 1.0))
    poly_a = np.polyfit(dk[valid_p], log_p[valid_p], deg=1)
    amp_db = 20.0 * (log_p - np.polyval(poly_a, dk))

    poly_t = np.polyfit(dk[valid_p], tau_env[valid_p], deg=1)
    c_q = 1.0 / max(poly_t[0], 0.14)
    if not (2.9 <= c_q <= 4.45):
        return None
    tau_pred = np.polyval(poly_t, dk)
    keep = valid_p & (np.abs(amp_db) < 15.0) & (np.abs(tau_env - tau_pred) < 40.0)
    if int(np.sum(keep)) < 16:
        return None

    win_half = 150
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
            aligned[i] = seg / (float(np.sqrt(np.mean(seg**2))) + 1e-12)
        else:
            keep[i] = False

    if int(np.sum(keep)) < 15:
        return None

    dtau_cc = np.zeros(n_ok)
    cc_max = np.zeros(n_ok)
    lags = np.arange(-max_lag, max_lag + 1)
    ref_wave = np.mean(aligned[keep], axis=0)
    ref_wave /= float(np.linalg.norm(ref_wave)) + 1e-12

    for _it in range(2):
        for i in range(n_ok):
            if not keep[i]:
                continue
            w_i = aligned[i]
            n_i = float(np.linalg.norm(w_i)) + 1e-12
            corrs = np.empty(len(lags))
            for k, lag in enumerate(lags):
                if lag >= 0:
                    corrs[k] = float(np.dot(w_i[lag:], ref_wave[: win_len - lag])) / n_i
                else:
                    corrs[k] = float(np.dot(w_i[: win_len + lag], ref_wave[-lag:])) / n_i
            kb = int(np.argmax(corrs))
            cc_max[i] = float(corrs[kb])
            if 0 < kb < len(lags) - 1:
                y0, y1, y2 = corrs[kb - 1], corrs[kb], corrs[kb + 1]
                den = y0 - 2.0 * y1 + y2
                dtau_cc[i] = float(lags[kb]) + (float(np.clip(0.5 * (y0 - y2) / den, -0.5, 0.5)) if abs(den) > 1e-9 else 0.0)
            else:
                dtau_cc[i] = float(lags[kb])
        hi = keep & (cc_max > 0.52)
        if int(np.sum(hi)) < 14:
            break
        ref_wave = np.mean([np.roll(aligned[i], -int(round(dtau_cc[i]))) for i in np.where(hi)[0]], axis=0)
        ref_wave /= float(np.linalg.norm(ref_wave)) + 1e-12

    good = keep & (cc_max > 0.45) & (np.abs(dtau_cc) < max_lag - 2)
    if int(np.sum(good)) < 14:
        return None

    g_idx = np.where(good)[0]
    poly_r = np.polyfit(dk[g_idx], dtau_cc[g_idx], deg=1)
    dtau_clean = dtau_cc[g_idx] - np.polyval(poly_r, dk[g_idx])
    c_phase = 1.0 / (1.0 / c_q + poly_r[0])
    return g_idx, dtau_clean, amp_db[g_idx], cc_max[g_idx], float(c_phase)


def process_region_quake(spec: RegionSpec, q: dict[str, Any], stations: list[dict[str, Any]]) -> dict[str, Any] | None:
    rdir = CACHE_ROOT / spec.key
    qid = q["id"]
    q_cache = rdir / f"q_{qid}.npz"
    if q_cache.exists():
        d = np.load(q_cache)
        return {k: d[k] for k in d.files}

    origin_s = q["origin_s"]
    epi_xyz = unit_xyz(q["lat"], q["lon"])
    sta_xyz = unit_xyz(np.array([s["lat"] for s in stations]), np.array([s["lon"] for s in stations]))
    dist_km = np.arccos(np.clip(sta_xyz @ epi_xyz, -1.0, 1.0)) * (EARTH_RADIUS_M / 1000.0)

    t_win_0 = origin_s + max(100.0, float(np.min(dist_km)) / 4.8 - 220.0)
    t_win_1 = origin_s + float(np.max(dist_km)) / 2.85 + 260.0
    n_full = int(round(t_win_1 - t_win_0))
    if not (500 <= n_full <= 6400):
        return None

    fmt = lambda ts: dt.datetime.fromtimestamp(ts, tz=dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    s0, s1 = fmt(t_win_0), fmt(t_win_1)

    mseed_p = rdir / f"ms_{qid}.mseed"
    if not mseed_p.exists():
        by_url: dict[str, list[dict[str, Any]]] = {}
        for s in stations:
            by_url.setdefault(s["base_url"], []).append(s)
        chunks = []
        for url, slist in by_url.items():
            for b in range(0, len(slist), 120):
                sub = slist[b : b + 120]
                body = "\n".join(f"{s['net']} {s['sta']} {s['loc']} {s['cha']} {s0} {s1}" for s in sub) + "\n"
                try:
                    r = requests.post(
                        f"{url}/fdsnws/dataselect/1/query",
                        data=body.encode("utf-8"),
                        headers={"Content-Type": "text/plain"},
                        timeout=90,
                    )
                    if r.status_code == 200 and r.content:
                        chunks.append(r.content)
                except Exception:
                    continue
        mseed_p.write_bytes(b"".join(chunks))

    raw = mseed_p.read_bytes()
    if len(raw) < 12_000:
        return None

    traces: dict[tuple[str, str], list[tuple[float, float, np.ndarray]]] = {}
    for tid in pymseed.MS3TraceList.from_buffer(raw, unpack_data=True):
        parts = tid.sourceid.split(":")[-1].split("_")
        if len(parts) >= 2:
            segs = traces.setdefault((parts[0], parts[1]), [])
            for seg in tid:
                if seg.samplecnt > 0 and seg.samprate > 0:
                    segs.append((float(seg.starttime_seconds), float(seg.samprate), np.array(seg.np_datasamples, dtype=np.float64, copy=True)))

    grid_t = t_win_0 + np.arange(n_full, dtype=np.float64)
    edge = np.ones(n_full, dtype=np.float64)
    ramp = min(80, n_full // 8)
    w = 0.5 * (1.0 - np.cos(np.pi * np.arange(ramp) / ramp))
    edge[:ramp] = w
    edge[-ramp:] = w[::-1]

    idx_ok, vels = [], []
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
        if float(np.mean(valid)) < 0.92:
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

    if len(idx_ok) < 18:
        return None

    vel_arr = np.asarray(vels, dtype=np.float64)
    t_after_o = grid_t - origin_s
    dk = dist_km[idx_ok]

    # Band 1 (Deep Lithosphere: 40-90 s, ~55 s center -> 35-100 km depth)
    res_deep = _correlate_band(vel_arr, t_after_o, dk, origin_s, t_win_0, (0.009, 0.0115, 0.024, 0.029), max_lag=32)
    if res_deep is None:
        return None
    g_d, dt_d, amp_d, cc_d, c_d = res_deep

    # Band 2 (Shallow Upper Crust: 18-40 s, ~28 s center -> 10-30 km depth!)
    res_shal = _correlate_band(vel_arr, t_after_o, dk, origin_s, t_win_0, (0.022, 0.026, 0.052, 0.062), max_lag=22)

    out = {
        "sta_idx": np.array([idx_ok[i] for i in g_d], dtype=np.int32),
        "dtau_s": dt_d.astype(np.float32),
        "amp_db": amp_d.astype(np.float32),
        "cc": cc_d.astype(np.float32),
        "c_phase": np.float32(c_d),
        "baz_deg": np.float32(q["baz_deg"]),
        "mag": np.float32(q["mag"]),
    }
    if res_shal is not None:
        g_s, dt_s, amp_s, cc_s, c_s = res_shal
        out["sh_sta_idx"] = np.array([idx_ok[i] for i in g_s], dtype=np.int32)
        out["sh_dtau_s"] = dt_s.astype(np.float32)
        out["sh_amp_db"] = amp_s.astype(np.float32)
        out["sh_c_phase"] = np.float32(c_s)
    else:
        out["sh_sta_idx"] = np.array([], dtype=np.int32)
        out["sh_dtau_s"] = np.array([], dtype=np.float32)
        out["sh_amp_db"] = np.array([], dtype=np.float32)
        out["sh_c_phase"] = np.float32(0.0)

    np.savez_compressed(q_cache, **out)
    return out


def solve_region_gps(spec: RegionSpec, glat_1d: np.ndarray, glon_1d: np.ndarray) -> dict[str, Any]:
    rdir = CACHE_ROOT / spec.key
    rdir.mkdir(parents=True, exist_ok=True)
    gps_cache = rdir / f"gps_m2_N{spec.max_gps}.npz"
    if gps_cache.exists():
        print(f"[{spec.key}] Using cached GPS M2 dataset: {gps_cache}")
        d = np.load(gps_cache, allow_pickle=True)
        return {k: d[k] for k in d.files}

    holdings_path = DATA_DIR / "ngl_tide" / "DataHoldings.txt"
    if not holdings_path.exists():
        holdings_path.parent.mkdir(parents=True, exist_ok=True)
        r = requests.get(NGL_HOLDINGS_URL, timeout=60)
        r.raise_for_status()
        holdings_path.write_text(r.text, encoding="utf-8")

    cands = []
    for line in holdings_path.read_text(encoding="utf-8").splitlines()[1:]:
        p = line.split()
        if len(p) < 11:
            continue
        try:
            lat, lon, numsol = float(p[1]), float(p[2]), int(p[10])
            if lon > 180.0:
                lon -= 360.0
            if (spec.lat_min <= lat <= spec.lat_max) and (spec.lon_min <= lon <= spec.lon_max) and p[7] <= "2024-06-01" and p[8] >= "2026-01-15" and numsol >= 1200:
                cands.append({"sta": p[0], "lat": lat, "lon": lon, "numsol": numsol})
        except ValueError:
            continue

    cands.sort(key=lambda s: (-s["numsol"], s["sta"]))
    selected: list[dict[str, Any]] = []
    sel_xyz: list[np.ndarray] = []
    cl = math.cos(math.radians(spec.min_gps_deg))
    for s in cands:
        if len(selected) >= spec.max_gps:
            break
        v = unit_xyz(s["lat"], s["lon"])
        if sel_xyz and float(np.max(np.dot(np.asarray(sel_xyz), v))) > cl:
            continue
        selected.append(s)
        sel_xyz.append(v)

    print(f"[{spec.key}] Solving 2025 5-min NGL GPS M2+O1 residuals for {len(selected)} stations (20 threads)...")
    t0 = time.time()
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=20) as pool:
        futs = [pool.submit(fetch_and_fit_station, s, 2025, 3) for s in selected]
        for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            r = fut.result()
            if r is not None:
                results.append(r)
            if i % 60 == 0 or i == len(selected):
                print(f"  [{spec.key}] GPS {i:3d}/{len(selected)} ({len(results)} clean) | {time.time()-t0:.1f}s", flush=True)

    results.sort(key=lambda r: r["sta"])
    lats = np.array([r["lat"] for r in results], dtype=np.float64)
    lons = np.array([r["lon"] for r in results], dtype=np.float64)
    m2_amp_mm = np.array([math.hypot(r["m2_c"], r["m2_s"]) * 1000.0 for r in results])
    m2_ph = np.array([math.degrees(math.atan2(r["m2_s"], r["m2_c"])) for r in results])
    o1_amp_mm = np.array([math.hypot(r["o1_c"], r["o1_s"]) * 1000.0 for r in results])
    sig_mm = np.array([r["sig_m"] * 1000.0 for r in results])
    snr_m2 = m2_amp_mm / np.maximum(sig_mm, 0.08)

    glon, glat = np.meshgrid(glon_1d, glat_1d)
    lat0, lon0 = 0.5 * (spec.lat_min + spec.lat_max), 0.5 * (spec.lon_min + spec.lon_max)
    sx = (lons - lon0) * 111.13 * np.cos(np.radians(lats)) / 1000.0
    sy = (lats - lat0) * 111.13 / 1000.0
    gx = (glon - lon0) * 111.13 * np.cos(np.radians(glat)) / 1000.0
    gy = (glat - lat0) * 111.13 / 1000.0

    m2_grid = np.clip(
        interpolate.RBFInterpolator(np.column_stack([sx, sy]), m2_amp_mm, kernel="thin_plate_spline", smoothing=spec.smooth_gps)(
            np.column_stack([gx.ravel(), gy.ravel()])
        ).reshape(glat.shape),
        0.0, 4.5,
    ).astype(np.float32)

    gps_records = [
        {
            "sta": r["sta"], "lat": round(r["lat"], 4), "lon": round(r["lon"], 4),
            "m2_amp_mm": round(float(m2_amp_mm[i]), 2), "m2_phase_deg": round(float(m2_ph[i]), 1),
            "o1_amp_mm": round(float(o1_amp_mm[i]), 2), "sig_mm": round(float(sig_mm[i]), 2),
            "snr_m2": round(float(snr_m2[i]), 1), "n_epochs": int(r["n_epochs"]),
        }
        for i, r in enumerate(results)
    ]

    print(f"[{spec.key}] GPS M2 done: {len(results)} clean stations ({int(np.sum(snr_m2 >= 3.0))} >3sigma)")
    payload = {"gps_json": json.dumps(gps_records), "m2_grid_mm": m2_grid}
    np.savez_compressed(gps_cache, **payload)
    return payload


def detect_target_anomalies(
    spec: RegionSpec,
    glat_1d: np.ndarray,
    glon_1d: np.ndarray,
    joint_grid: np.ndarray,
    cov_mask: np.ndarray,
    dc_med: np.ndarray,
    sh_dc_med: np.ndarray,
    amp_med: np.ndarray,
    m2_mm: np.ndarray,
    grav_hp: np.ndarray | None,
    max_targets: int = 12,
) -> list[dict[str, Any]]:
    """
    2D local-extremum multi-modal target cueing: finds the sharpest, highest-confidence
    localized Rigid/Dense (+) and Soft/Low-Density (-) anomaly centers separated by >= 1.8 deg.
    """
    score = np.where(cov_mask & np.isfinite(joint_grid), joint_grid, 0.0)
    abs_s = np.abs(score)
    # Local 7x7 maxima in |score|
    loc_max = (abs_s == ndimage.maximum_filter(abs_s, size=7)) & (abs_s >= 1.15)
    rr, cc = np.where(loc_max)
    order = np.argsort(-abs_s[rr, cc])

    min_sep = 0.65 if spec.key in ("germany", "california") else 1.6
    max_targets = 16 if spec.key == "california" else max_targets
    targets: list[dict[str, Any]] = []
    landmarks = CALIBRATION_LANDMARKS.get(spec.key, [])

    for idx in order:
        if len(targets) >= max_targets:
            break
        r, c = int(rr[idx]), int(cc[idx])
        la, lo = float(glat_1d[r]), float(glon_1d[c])
        if any(math.hypot(la - t["lat"], (lo - t["lon"]) * math.cos(math.radians(la))) < min_sep for t in targets):
            continue
        sc = float(score[r, c])
        # Find nearest known geological landmark
        nearest = ""
        best_d = 9999.0
        for lm in landmarks:
            dk = math.hypot((la - lm["lat"]) * 111.1, (lo - lm["lon"]) * 111.1 * math.cos(math.radians(la)))
            if dk < best_d:
                best_d = dk
                nearest = f"{lm['name']} ({dk:.0f} km)" if dk < 320.0 else ""

        targets.append({
            "id": f"T-{len(targets)+1:02d}",
            "lat": round(la, 3),
            "lon": round(lo, 3),
            "score": round(sc, 2),
            "kind": "DENSE / RIGID" if sc >= 0 else "SOFT / LOW-DENSITY",
            "dc_deep_pct": round(float(dc_med[r, c]), 2),
            "dc_shallow_pct": round(float(sh_dc_med[r, c]), 2),
            "amp_db": round(float(amp_med[r, c]), 2),
            "m2_mm": round(float(m2_mm[r, c]), 2),
            "grav_hp_mgal": round(float(grav_hp[r, c]), 1) if (grav_hp is not None and math.isfinite(float(grav_hp[r, c]))) else None,
            "nearest_ref": nearest,
        })
    return targets


def solve_region(region_key: str) -> dict[str, Any]:
    spec = REGIONS[region_key]
    rdir = CACHE_ROOT / spec.key
    rdir.mkdir(parents=True, exist_ok=True)
    final_path = rdir / f"solved_{spec.key}.npz"
    if final_path.exists():
        print(f"[{spec.key}] Using cached full solved region: {final_path}")
        d = np.load(final_path, allow_pickle=True)
        return {k: d[k] for k in d.files}

    glat_1d = np.linspace(spec.lat_min, spec.lat_max, spec.grid_rows)
    glon_1d = np.linspace(spec.lon_min, spec.lon_max, spec.grid_cols)
    glon, glat = np.meshgrid(glon_1d, glat_1d)

    # 1. GPS M2 Residuals (+ NOAA 4 km Gravity for CONUS)
    gps_sol = solve_region_gps(spec, glat_1d, glon_1d)
    m2_grid = gps_sol["m2_grid_mm"].astype(np.float32)

    grav_mgal: np.ndarray | None = None
    grav_hp: np.ndarray | None = None
    if spec.has_noaa_gravity:
        grav_mgal = load_conus_isostatic_gravity(glat_1d, glon_1d)
        # High-pass filter isolates compact buried density bodies!
        # ~18 km cutoff on California Ultra-HD (4 km pixels), ~60 km on CONUS
        filled = np.where(np.isfinite(grav_mgal), grav_mgal, 0.0)
        w_mask = np.isfinite(grav_mgal).astype(np.float32)
        sigma_px = 4.5 if spec.key == "california" else 4.2
        smooth_g = ndimage.gaussian_filter(filled, sigma=sigma_px) / np.maximum(ndimage.gaussian_filter(w_mask, sigma=sigma_px), 1e-4)
        grav_hp = np.where(np.isfinite(grav_mgal), grav_mgal - smooth_g, np.nan).astype(np.float32)

    # 2. Multi-quake dual-band (shallow 18-40s + deep 40-90s) seismic stack
    quakes = select_region_quakes(spec)
    stations = select_region_seismic_stations(spec)
    n_sta = len(stations)

    print(f"[{spec.key}] Processing {len(quakes)} earthquakes x {n_sta} LHZ stations (8 threads)...")
    t0 = time.time()
    q_results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futs = {pool.submit(process_region_quake, spec, q, stations): q for q in quakes}
        for k, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            res = fut.result()
            if res is not None:
                q_results.append((futs[fut], res))
            if k % 6 == 0 or k == len(quakes):
                print(f"  [{spec.key}] Quake {k:2d}/{len(quakes)} ({len(q_results)} clean) | {time.time()-t0:.1f}s", flush=True)

    q_results.sort(key=lambda x: x[0]["origin_s"])
    n_q = len(q_results)
    if n_q < 3:
        raise RuntimeError(f"[{spec.key}] Too few clean earthquakes ({n_q})")

    lat0, lon0 = 0.5 * (spec.lat_min + spec.lat_max), 0.5 * (spec.lon_min + spec.lon_max)
    km_lat = 111.13
    sx_all = (np.array([s["lon"] for s in stations]) - lon0) * km_lat * np.cos(np.radians([s["lat"] for s in stations]))
    sy_all = (np.array([s["lat"] for s in stations]) - lat0) * km_lat
    gx = (glon - lon0) * km_lat * np.cos(np.radians(glat))
    gy = (glat - lat0) * km_lat
    gpts = np.column_stack([gx.ravel() / 1000.0, gy.ravel() / 1000.0])
    dy_km = (glat_1d[1] - glat_1d[0]) * km_lat
    dx_km = (glon_1d[1] - glon_1d[0]) * km_lat * np.cos(np.radians(glat))
    g_xyz = unit_xyz(glat.ravel(), glon.ravel())

    dc_deep_stack = []
    dc_shal_stack = []
    amp_stack = []
    per_sta_obs: list[list[dict[str, Any]]] = [[] for _ in range(n_sta)]

    for q, res in q_results:
        sidx = res["sta_idx"].astype(int)
        dtau = res["dtau_s"].astype(np.float64)
        adb = res["amp_db"].astype(np.float64)
        c_ph = float(res["c_phase"])
        baz_q = float(res["baz_deg"])

        for k, si in enumerate(sidx):
            per_sta_obs[si].append({
                "qid": q["id"], "place": q["place"], "mag": round(float(q["mag"]), 1),
                "baz": round(baz_q, 1), "dtau": round(float(dtau[k]), 2), "amp_db": round(float(adb[k]), 2),
            })

        epi_xyz = unit_xyz(q["lat"], q["lon"])
        g_dist = (np.arccos(np.clip(g_xyz @ epi_xyz, -1.0, 1.0)) * (EARTH_RADIUS_M / 1000.0)).reshape(glat.shape)

        pts_q = np.column_stack([sx_all[sidx] / 1000.0, sy_all[sidx] / 1000.0])
        dt_g = interpolate.RBFInterpolator(pts_q, dtau, kernel="thin_plate_spline", smoothing=spec.smooth_dt)(gpts).reshape(glat.shape)
        tau_g = g_dist / c_ph + dt_g
        dt_dy, dt_dx = np.gradient(tau_g)
        c_loc = 1.0 / np.clip(np.hypot(dt_dx / dx_km, dt_dy / dy_km), 0.18, 0.36)
        dc_deep_stack.append(np.clip(((c_loc - c_ph) / c_ph) * 100.0, -14.0, 14.0))

        amp_g = interpolate.RBFInterpolator(pts_q, adb, kernel="thin_plate_spline", smoothing=spec.smooth_amp)(gpts).reshape(glat.shape)
        amp_stack.append(np.clip(amp_g, -10.0, 10.0))

        # Shallow 18-40s upper-crust band if enough coherent stations!
        sh_idx = res["sh_sta_idx"].astype(int)
        if len(sh_idx) >= 16 and float(res["sh_c_phase"]) > 2.5:
            sh_dt = res["sh_dtau_s"].astype(np.float64)
            sh_c = float(res["sh_c_phase"])
            pts_sh = np.column_stack([sx_all[sh_idx] / 1000.0, sy_all[sh_idx] / 1000.0])
            dt_sh_g = interpolate.RBFInterpolator(pts_sh, sh_dt, kernel="thin_plate_spline", smoothing=spec.smooth_dt * 1.1)(gpts).reshape(glat.shape)
            tau_sh = g_dist / sh_c + dt_sh_g
            dy_s, dx_s = np.gradient(tau_sh)
            c_sh_loc = 1.0 / np.clip(np.hypot(dx_s / dx_km, dy_s / dy_km), 0.20, 0.42)
            dc_shal_stack.append(np.clip(((c_sh_loc - sh_c) / sh_c) * 100.0, -14.0, 14.0))

    dc_deep_arr = np.asarray(dc_deep_stack, dtype=np.float32)
    amp_arr = np.asarray(amp_stack, dtype=np.float32)
    dc_med = np.median(dc_deep_arr, axis=0).astype(np.float32)
    dc_tstat = (np.mean(dc_deep_arr, axis=0) / ((np.std(dc_deep_arr, axis=0) + 1e-4) / math.sqrt(len(dc_deep_arr)))).astype(np.float32)
    amp_med = np.median(amp_arr, axis=0).astype(np.float32)
    amp_tstat = (np.mean(amp_arr, axis=0) / ((np.std(amp_arr, axis=0) + 1e-4) / math.sqrt(len(amp_arr)))).astype(np.float32)

    if len(dc_shal_stack) >= 3:
        sh_arr = np.asarray(dc_shal_stack, dtype=np.float32)
        sh_dc_med = np.median(sh_arr, axis=0).astype(np.float32)
    else:
        sh_dc_med = dc_med.copy()

    # Upper-crust depth slice: isolates anomalies specifically in the top 10-30 km!
    crust_slice = (sh_dc_med - dc_med).astype(np.float32)

    # Build station records & coverage mask
    sta_records = []
    vsx, vsy = [], []
    min_q_sta = max(3, n_q // 6)
    for si, s in enumerate(stations):
        obs = per_sta_obs[si]
        if len(obs) < min_q_sta:
            continue
        dts = np.array([o["dtau"] for o in obs], dtype=np.float64)
        adbs = np.array([o["amp_db"] for o in obs], dtype=np.float64)
        n_o = len(obs)
        dt_m, dt_sd = float(np.mean(dts)), float(np.std(dts)) + 0.05
        a_m, a_sd = float(np.mean(adbs)), float(np.std(adbs)) + 0.05
        gi = int(np.clip(round((s["lat"] - glat_1d[0]) / (glat_1d[1] - glat_1d[0])), 0, len(glat_1d) - 1))
        gj = int(np.clip(round((s["lon"] - glon_1d[0]) / (glon_1d[1] - glon_1d[0])), 0, len(glon_1d) - 1))
        vsx.append(sx_all[si])
        vsy.append(sy_all[si])
        g_val = float(grav_mgal[gi, gj]) if (grav_mgal is not None and math.isfinite(float(grav_mgal[gi, gj]))) else None
        ghp_val = float(grav_hp[gi, gj]) if (grav_hp is not None and math.isfinite(float(grav_hp[gi, gj]))) else None
        sta_records.append({
            "code": f"{s['net']}.{s['sta']}", "lat": round(s["lat"], 4), "lon": round(s["lon"], 4),
            "n_quakes": n_o, "dtau_mean_s": round(dt_m, 2), "dtau_std_s": round(dt_sd, 2),
            "dtau_tstat": round(dt_m / (dt_sd / math.sqrt(n_o)), 2),
            "amp_mean_db": round(a_m, 2), "amp_tstat": round(a_m / (a_sd / math.sqrt(n_o)), 2),
            "dc_pct": round(float(dc_med[gi, gj]), 2),
            "sh_dc_pct": round(float(sh_dc_med[gi, gj]), 2),
            "az_scatter_s": round(dt_sd, 2),
            "grav_mgal": round(g_val, 1) if g_val is not None else None,
            "grav_hp_mgal": round(ghp_val, 1) if ghp_val is not None else None,
            "m2_mm": round(float(m2_grid[gi, gj]), 2),
            "obs": obs,
        })

    vsx_a, vsy_a = np.asarray(vsx), np.asarray(vsy)
    d2 = (gx.ravel()[:, None] - vsx_a[None, :]) ** 2 + (gy.ravel()[:, None] - vsy_a[None, :]) ** 2
    cov_mask = (np.sqrt(np.min(d2, axis=1)) <= spec.cov_km).reshape(glat.shape)

    sc_pts = np.column_stack([vsx_a / 1000.0, vsy_a / 1000.0])
    sc_vals = np.array([r["az_scatter_s"] for r in sta_records], dtype=np.float64)
    scatter_grid = interpolate.RBFInterpolator(sc_pts, sc_vals, kernel="thin_plate_spline", smoothing=spec.smooth_amp)(gpts).reshape(glat.shape).astype(np.float32)

    # Normalized z-scores for Joint HOTBOD & Target Cueing
    def rz(a: np.ndarray) -> np.ndarray:
        v = a[cov_mask & np.isfinite(a)]
        if len(v) < 10:
            return np.zeros_like(a, dtype=np.float32)
        med = float(np.median(v))
        mad = float(np.median(np.abs(v - med))) * 1.4826 + 1e-6
        return np.where(np.isfinite(a), np.clip((a - med) / mad, -4.5, 4.5), 0.0).astype(np.float32)

    z_sp = rz(0.55 * sh_dc_med + 0.45 * dc_med)
    z_am = rz(amp_med)
    z_ti = rz(m2_grid)
    z_sc = rz(scatter_grid)
    if grav_hp is not None and grav_mgal is not None:
        z_gr = rz(0.55 * grav_hp + 0.45 * grav_mgal)
        joint_grid = (0.30 * z_sp - 0.22 * z_am + 0.36 * z_gr + 0.12 * z_ti).astype(np.float32)
    else:
        z_gr = np.zeros_like(z_sp)
        joint_grid = (0.45 * z_sp - 0.35 * z_am + 0.20 * z_ti).astype(np.float32)

    # Attach joint score to stations
    for s in sta_records:
        gi = int(np.clip(round((s["lat"] - glat_1d[0]) / (glat_1d[1] - glat_1d[0])), 0, len(glat_1d) - 1))
        gj = int(np.clip(round((s["lon"] - glon_1d[0]) / (glon_1d[1] - glon_1d[0])), 0, len(glon_1d) - 1))
        s["hotbod_rigid_z"] = round(float(joint_grid[gi, gj]), 2)

    targets = detect_target_anomalies(spec, glat_1d, glon_1d, joint_grid, cov_mask, dc_med, sh_dc_med, amp_med, m2_grid, grav_hp)

    print(
        f"[{spec.key}] COMPLETE: {n_q} quakes ({len(dc_shal_stack)} shallow-band), "
        f"{len(sta_records)} seismic stations ({sum(r['n_quakes'] for r in sta_records):,} raypaths), "
        f"{len(json.loads(str(gps_sol['gps_json'])))} GPS M2 stations, {len(targets)} cued targets!"
    )

    payload: dict[str, Any] = {
        "region_key": spec.key,
        "region_name": spec.name,
        "n_quakes": np.int32(n_q),
        "n_shallow_quakes": np.int32(len(dc_shal_stack)),
        "glat_1d": glat_1d.astype(np.float32),
        "glon_1d": glon_1d.astype(np.float32),
        "cov_mask": cov_mask,
        "dc_med": dc_med,
        "sh_dc_med": sh_dc_med,
        "crust_slice": crust_slice,
        "dc_tstat": dc_tstat,
        "amp_med": amp_med,
        "amp_tstat": amp_tstat,
        "scatter_grid": scatter_grid,
        "m2_grid_mm": m2_grid,
        "grav_mgal": grav_mgal if grav_mgal is not None else np.full_like(dc_med, np.nan),
        "grav_hp_mgal": grav_hp if grav_hp is not None else np.full_like(dc_med, np.nan),
        "has_gravity": np.bool_(grav_mgal is not None),
        "z_speed": z_sp,
        "z_amp": z_am,
        "z_tide": z_ti,
        "z_grav": z_gr,
        "z_scatter": z_sc,
        "stations_json": json.dumps(sta_records),
        "gps_json": str(gps_sol["gps_json"]),
        "targets_json": json.dumps(targets),
        "landmarks_json": json.dumps(CALIBRATION_LANDMARKS.get(spec.key, [])),
    }
    np.savez_compressed(final_path, **payload)
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description="HOTBOD High-Fidelity Multi-Region Solver")
    ap.add_argument("--regions", nargs="+", default=["conus", "germany", "china"], choices=list(REGIONS.keys()))
    args = ap.parse_args()
    for rk in args.regions:
        solve_region(rk)


if __name__ == "__main__":
    main()
