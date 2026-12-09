"""
Geophysical geometry, real spherical harmonics, Moon/Sun ephemeris,
1D IERS Solid Earth Body Tide model (degree-2 & degree-3 Love numbers),
and high-res Earth composite texture generation.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy import special

REPO_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = REPO_ROOT / "assets"
DATA_DIR = REPO_ROOT / "data"
OUTPUT_DIR = REPO_ROOT / "output"
DATA_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

EARTH_RADIUS_M = 6_371_000.0
GM_EARTH = 3.986004418e14
GM_MOON = 4.902800066e12
GM_SUN = 1.32712440018e20

# IERS 2010 elastic Love numbers for solid Earth radial body tide
LOVE_H2 = 0.6078
LOVE_H3 = 0.2920


def unit_xyz(lat_deg: np.ndarray | float, lon_deg: np.ndarray | float) -> np.ndarray:
    """Convert geographic (lat, lon) in degrees to ECEF unit vectors (..., 3)."""
    lat = np.radians(lat_deg)
    lon = np.radians(lon_deg)
    cl = np.cos(lat)
    return np.stack([cl * np.cos(lon), cl * np.sin(lon), np.sin(lat)], axis=-1)


def real_sh_matrix(lat_deg: np.ndarray, lon_deg: np.ndarray, l_max: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Evaluate orthonormal real spherical harmonics Y_l^m(theta, phi) up to degree l_max.
    Returns (A [N, (l_max+1)^2], degrees [(l_max+1)^2]).
    """
    theta = np.radians(90.0 - lat_deg)
    phi = np.radians(lon_deg % 360.0)
    n_pts = len(theta)
    n_coef = (l_max + 1) ** 2
    A = np.empty((n_pts, n_coef), dtype=np.float64)
    degrees = np.empty(n_coef, dtype=np.float64)

    col = 0
    sqrt2 = math.sqrt(2.0)
    for l in range(l_max + 1):
        for m in range(-l, l + 1):
            if m == 0:
                y = special.sph_harm_y(l, 0, theta, phi).real
            elif m > 0:
                y = sqrt2 * special.sph_harm_y(l, m, theta, phi).real
            else:
                y = sqrt2 * special.sph_harm_y(l, -m, theta, phi).imag
            A[:, col] = y
            degrees[col] = float(l)
            col += 1
    return A, degrees


def cached_sh_grid_basis(n_lat: int, n_lon: int, l_max: int) -> np.ndarray:
    """Precompute and disk-cache real spherical harmonic basis on an equirectangular grid."""
    cache_path = DATA_DIR / f"sh_basis_{n_lat}x{n_lon}_L{l_max}.npy"
    if cache_path.exists():
        return np.load(cache_path)

    lats = np.linspace(90.0 - 90.0 / n_lat, -90.0 + 90.0 / n_lat, n_lat)
    lons = np.linspace(-180.0 + 180.0 / n_lon, 180.0 - 180.0 / n_lon, n_lon)
    glat, glon = np.meshgrid(lats, lons, indexing="ij")
    A, _ = real_sh_matrix(glat.ravel(), glon.ravel(), l_max)
    B = A.astype(np.float32)
    np.save(cache_path, B)
    return B


def moon_sun_ecef(unix_sec: float) -> tuple[np.ndarray, float, np.ndarray, float]:
    """
    Compute approximate ECEF unit direction vectors and geocentric distances (meters)
    for the Moon and Sun at `unix_sec` (UTC). Accurate to ~0.3 deg (plenty for body-tide
    visualization and 1D IERS degree-2/3 reference tide modeling).
    """
    # Days since J2000.0 (2000-01-01 12:00:00 TT ~ UTC)
    jd = unix_sec / 86400.0 + 2440587.5
    d = jd - 2451545.0

    # Greenwich Mean Sidereal Time (radians)
    gmst_deg = (280.46061837 + 360.98564736629 * d) % 360.0
    gmst = math.radians(gmst_deg)

    # Obliquity of ecliptic
    eps = math.radians(23.439291 - 0.0000003563 * d)
    ce, se = math.cos(eps), math.sin(eps)

    def ecl_to_ecef(lam: float, beta: float) -> np.ndarray:
        # Ecliptic -> Equatorial (ECI)
        cb, sb = math.cos(beta), math.sin(beta)
        cl, sl = math.cos(lam), math.sin(lam)
        x_eq = cb * cl
        y_eq = cb * sl * ce - sb * se
        z_eq = cb * sl * se + sb * ce
        # Rotate by -GMST into ECEF
        cg, sg = math.cos(gmst), math.sin(gmst)
        return np.array([cg * x_eq + sg * y_eq, -sg * x_eq + cg * y_eq, z_eq], dtype=np.float64)

    # --- Sun (Meeus low-precision) ---
    g_sun = math.radians((357.529 + 0.98560028 * d) % 360.0)
    q_sun = math.radians((280.459 + 0.98564736 * d) % 360.0)
    lam_sun = q_sun + math.radians(1.915 * math.sin(g_sun) + 0.020 * math.sin(2.0 * g_sun))
    r_sun_au = 1.00014 - 0.01671 * math.cos(g_sun) - 0.00014 * math.cos(2.0 * g_sun)
    r_sun_m = r_sun_au * 149_597_870_700.0
    sun_dir = ecl_to_ecef(lam_sun, 0.0)

    # --- Moon (Meeus low-precision) ---
    L_m = math.radians((218.316 + 13.176396 * d) % 360.0)
    M_m = math.radians((134.963 + 13.064993 * d) % 360.0)
    F_m = math.radians((93.272 + 13.229350 * d) % 360.0)
    lam_moon = L_m + math.radians(
        6.289 * math.sin(M_m)
        + 1.274 * math.sin(2.0 * (L_m - q_sun) - M_m)
        + 0.658 * math.sin(2.0 * (L_m - q_sun))
        + 0.214 * math.sin(2.0 * M_m)
    )
    beta_moon = math.radians(5.128 * math.sin(F_m))
    r_moon_m = (385_001.0 - 20_905.0 * math.cos(M_m) - 3_699.0 * math.cos(2.0 * (L_m - q_sun) - M_m)) * 1000.0
    moon_dir = ecl_to_ecef(lam_moon, beta_moon)

    return moon_dir, r_moon_m, sun_dir, r_sun_m


def solid_earth_body_tide_m(surf_xyz: np.ndarray, unix_sec: float) -> np.ndarray:
    """
    Compute 1D IERS degree-2 + degree-3 radial Solid Earth Body Tide displacement (meters)
    at unit surface vectors `surf_xyz` (..., 3) for timestamp `unix_sec`.
        dr = sum_{body in {Moon, Sun}} (GM_b / GM_E) * R_E * [
                 h2 * (R_E / r_b)^3 * P2(cos z) + h3 * (R_E / r_b)^4 * P3(cos z)
             ]
    Typical peak-to-trough range: ~0.40 - 0.55 m (±20-28 cm).
    """
    moon_dir, r_moon, sun_dir, r_sun = moon_sun_ecef(unix_sec)
    g_ratio_m = GM_MOON / GM_EARTH
    g_ratio_s = GM_SUN / GM_EARTH
    rm = EARTH_RADIUS_M / r_moon
    rs = EARTH_RADIUS_M / r_sun

    cm = np.sum(surf_xyz * moon_dir, axis=-1)
    cs = np.sum(surf_xyz * sun_dir, axis=-1)

    p2_m = 0.5 * (3.0 * cm * cm - 1.0)
    p3_m = 0.5 * (5.0 * cm * cm * cm - 3.0 * cm)
    p2_s = 0.5 * (3.0 * cs * cs - 1.0)

    dr_m = g_ratio_m * EARTH_RADIUS_M * (LOVE_H2 * (rm**3) * p2_m + LOVE_H3 * (rm**4) * p3_m)
    dr_s = g_ratio_s * EARTH_RADIUS_M * (LOVE_H2 * (rs**3) * p2_s)
    return dr_m + dr_s


def build_earth_composite_texture() -> Image.Image:
    """Build (or load cached) 2048x1024 RGBA Earth map: R=relief, G=land, B=coast, A=graticule."""
    cache_path = DATA_DIR / "earth_composite_2048x1024.png"
    if cache_path.exists():
        return Image.open(cache_path).convert("RGBA")

    W, H = 2048, 1024
    relief = Image.open(ASSETS_DIR / "earth_relief.png").convert("L").resize((W, H), Image.Resampling.BICUBIC)
    land_img = Image.new("L", (W, H), 0)
    coast_img = Image.new("L", (W, H), 0)
    draw_land = ImageDraw.Draw(land_img)
    draw_coast = ImageDraw.Draw(coast_img)

    geo = json.loads((ASSETS_DIR / "ne_110m_countries.json").read_text(encoding="utf-8"))

    def lonlat_to_px(ring: list[list[float]]) -> list[tuple[float, float]]:
        return [((pt[0] + 180.0) / 360.0 * W, (90.0 - pt[1]) / 180.0 * H) for pt in ring]

    for feat in geo.get("features", []):
        geom = feat.get("geometry") or {}
        gtype = geom.get("type")
        coords = geom.get("coordinates", [])
        polys = [coords] if gtype == "Polygon" else (coords if gtype == "MultiPolygon" else [])
        for poly in polys:
            if not poly:
                continue
            outer = lonlat_to_px(poly[0])
            if len(outer) >= 3:
                draw_land.polygon(outer, fill=255)
                draw_coast.line(outer + [outer[0]], fill=255, width=2)
            for hole in poly[1:]:
                pts = lonlat_to_px(hole)
                if len(pts) >= 3:
                    draw_land.polygon(pts, fill=0)
                    draw_coast.line(pts + [pts[0]], fill=200, width=1)

    coast_img = coast_img.filter(ImageFilter.GaussianBlur(radius=0.6))

    grat_img = Image.new("L", (W, H), 0)
    draw_grat = ImageDraw.Draw(grat_img)
    for lon in range(-180, 180, 15):
        x = (lon + 180.0) / 360.0 * W
        draw_grat.line([(x, 0), (x, H)], fill=200 if lon % 45 == 0 else 120, width=2 if lon % 45 == 0 else 1)
    for lat in range(-75, 90, 15):
        y = (90.0 - lat) / 180.0 * H
        draw_grat.line([(0, y), (W, y)], fill=220 if lat == 0 else 120, width=2 if lat == 0 else 1)

    rgba = Image.merge("RGBA", (relief, land_img, coast_img, grat_img))
    rgba.save(cache_path)
    return rgba
