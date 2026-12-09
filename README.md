# HOTBOD

**Whole-Earth Motion Amplification, Solid Earth Body Tide Residuals, and Over-Constrained Multi-Modal Subsurface Anomaly Detection.**

> *"Imagine a spot of superglue on a balloon — now flick the balloon and watch the deflection of the rigid superglue spot versus the elastic balloon."*

HOTBOD fuses **multi-quake broadband seismic tomography**, **5-minute GNSS/GPS `M₂` lunar body-tide residuals**, **NOAA 4 km Isostatic Residual Gravity**, and **urban high-frequency ambient-noise cross-correlation** into both **1080p 60 fps motion-amplified 3D Earth videos** and an **interactive zoomable flat-map anomaly explorer**.

## Interactive Flat-Map Anomaly Explorer (`hotbod-explorer`)

```bash
uv run hotbod-explorer
# Opens local server at http://127.0.0.1:8765
```

- **Over-Constrained Multi-Quake Stacked Error Engine (`hotbod-stack --n-quakes 100`)**: Stacks azimuthally balanced M6.7+ earthquakes from all 8 compass octants across CONUS EarthScope `LHZ` stations via array-stacked cross-correlation and Eikonal tomography (`δc/c`, `δA`, `t-statistic`, and directional boundary scatter). Click any station to view its **Azimuthal Earthquake Error Polar Rose**.
- **Dense CONUS GPS `M₂` Tidal Residual + NOAA 4 km Isostatic Gravity (`hotbod-conus`)**: Solves 240+ CONUS NGL 5-minute `IGS20/kenv` GPS stations for unmodeled lunar `M₂` (12.4206 h) body-tide residuals (`>3σ` detections) alongside NOAA NCEI 4 km Isostatic Residual Gravity (`isores.bin`, exposing the Midcontinent Rift, batholiths, and basins).
- **Los Angeles Urban Ambient-Noise & Subway-Tunnel Truth Calibrator (`hotbod-urban`)**: Cross-correlates synchronous 100 Hz Caltech SCEDC (`CI`) `HHZ` stations across Greater Los Angeles (`1.8–7.1 s` shallow basin velocity + `0.8–4.2 Hz` urban site response) overlaid with known **LA Metro subway tunnel tracks** and a live Fresnel-wavelength resolution budget.
- **Live Joint HOTBOD Anomaly Sliders**: Re-blend seismic speed, site amplification, GPS `M₂` tidal residual, and gravity weights plus statistical `σ` confidence gating in real time.

## 3D Motion-Amplified Earth Video Modules

```bash
# Dual-globe Solid Earth Body Tide (±30 cm, ×3.5M) vs. Measured M2+O1 GPS Residual (±1 mm, ×950M)
uv run hotbod-tide

# Dense North America Rayleigh Wavefront Pass + 2-Panel Eikonal Tomography Map
uv run hotbod-tomo

# Global M8.8 Earthquake Wobbling Earth (×220M Gain)
uv run hotbod-quake
```

## Physics & Scale Limits

See [`docs/physics.md`](docs/physics.md) for the mathematical breakdown of tidal strain scaling (`~3×10⁻⁸`), the borehole cavity effect, and how wavelength scales from mantle/craton structure (`50 s` teleseismic) → basins & mineral provinces (`2–10 s` ambient noise + gravity) → subway tunnels & missile silos (`15–50 Hz` local arrays / urban dark-fiber DAS).
