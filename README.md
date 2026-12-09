# HOTBOD

**Whole-Earth Motion Amplification, Solid Earth Body Tide Residuals, and Seismic Subsurface Anomaly Detection.**

> *"Imagine a spot of superglue on a balloon — now flick the balloon and watch the deflection of the rigid superglue spot versus the elastic balloon."*

HOTBOD turns public global geodetic (5-minute GNSS/GPS `Z` streams) and broadband seismic (`LHZ` / `BHZ`) data into **extreme motion-amplified 3D Earth visualizations** and **subsurface stiffness/density tomography maps**.

## Modules

1. **`hotbod.body_tide` — Solid Earth Body Tide & Measured `M₂+O₁` GPS Residual**
   - Pulls 2025 full-year 5-minute kinematic vertical (`Z`) GPS archives from the [Nevada Geodetic Laboratory (NGL)](https://geodesy.unr.edu/) across ~180 globally distributed stations.
   - Extracts the purely lunar **`M₂` (12.4206 h)** and **`O₁` (25.8193 h)** unmodeled tidal residuals (decoupled from GPS orbital/solar `K₁`/`S₂` artifacts) at sub-millimeter precision (`~0.1 mm`).
   - Renders a synchronized **side-by-side 1080p 60 fps dual-globe video**: the 1D IERS lunar/solar Solid Earth Body Tide (`±30 cm`, `×3.5M` gain) next to the measured unmodeled `M₂+O₁` residual field (`±1 mm`, `×550M` gain).

2. **`hotbod.seismic_tomo` — Dense Continental Seismic Wavefront "Superglue & Soft-Spot" Tomography**
   - Pulls dense North American EarthScope broadband (`LHZ`) waveforms during a major teleseismic wave pass (default: 2025 Kamchatka Peninsula M8.8).
   - Measures real local **Rayleigh-wave phase-velocity anomalies** (`δc/c` via Eikonal travel-time gradients) and **local crust amplification anomalies** — separating rigid cratonic / batholith provinces ("superglue spots") from soft sedimentary basins and hot volcanic zones (e.g., Yellowstone / Snake River Plain / Basin & Range / Central Valley).
   - Outputs both a publication-grade 2-panel tomography map and a zoomed 1080p 60 fps motion-amplified 3D wavefront video over North America.

3. **`hotbod.seismic_global` — Global Motion-Amplified Earth (Earthquake Ringing)**
   - Pulls ~300 global EarthScope `LHZ` stations, calibrates instrument counts to vertical ground displacement (meters), fits weighted biharmonic-regularized spherical harmonics (`L = 24`), and renders a 1080p 60 fps motion-amplified wobbling Earth (`×220,000,000` gain) with an undeformed `R₀` reference ring.

## Quickstart

Requires Python 3.11+, [`uv`](https://docs.astral.sh/uv/), hardware OpenGL (EGL), and `ffmpeg` (`libx264`).

```bash
# 1. Dual-Globe Solid Earth Body Tide vs. Measured GPS M2+O1 Residual
uv run hotbod-tide --stills          # fast preview stills
uv run hotbod-tide                   # full 1080p 60fps MP4 -> output/hotbod_body_tide.mp4

# 2. Dense North America Seismic "Superglue & Soft-Spot" Tomography + Video
uv run hotbod-tomo                   # tomography map + 1080p 60fps wavefront video

# 3. Global M8.8 Earthquake Wobbling Earth Video
uv run hotbod-quake
```

## Physics & Scale Limits

See [`docs/physics.md`](docs/physics.md) for the mathematical breakdown of tidal strain scaling (`~3×10⁻⁸`), the borehole cavity effect, and why combining **GNSS body-tide residuals + broadband seismic tomography + gravity anomalies** spans scales from mantle superplumes down to regional mineral provinces — and what high-frequency modalities (DAS / MASW / microgravity) are needed for shallow tunnels and cavities.
