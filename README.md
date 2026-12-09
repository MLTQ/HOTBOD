# HOTBOD

**Whole-Earth Motion Amplification, Solid Earth Body Tide Residuals, Orbital Sentinel-1 InSAR, Dark-Fiber DAS, and Over-Constrained Multi-Modal Subsurface Anomaly Detection.**

> *"Imagine a spot of superglue on a balloon — now flick the balloon and watch the deflection of the rigid superglue spot versus the elastic balloon."*

HOTBOD fuses **five physical modalities** — **dual-band multi-quake broadband seismic tomography**, **5-minute GNSS/GPS `M₂` lunar body-tide residuals**, **NOAA 4 km Isostatic + High-Pass Gravity**, **100 m Sentinel-1 Orbital InSAR vertical deflection**, and **4–16 m Dark-Fiber Distributed Acoustic Sensing (DAS)** — into both **1080p 60 fps motion-amplified 3D Earth videos** and an **interactive multi-region flat-map anomaly explorer**.

## Interactive Multi-Region Anomaly Explorer (`hotbod-explorer`)

```bash
uv run hotbod-explorer
# Opens local server at http://127.0.0.1:8765
```

- **Four Solved Global Regions (`hotbod-regions`)**:
  - **CONUS**: 36 azimuthally balanced M6.7+ earthquakes (15 shallow `18–40 s` + 36 deep `40–90 s`), 240 EarthScope `LHZ` stations (5,999 raypaths), 407 NGL 5-min GPS `M₂` stations, NOAA 4 km Gravity + 60 km high-pass.
  - **California Ultra-HD (5-Modality Fusion)**: 18 quakes, 46 seismic stations, 396 un-thinned CA NOTA/SCIGN/BARD GPS `M₂` stations, NOAA 4 km Gravity + 18 km high-pass, **100 m Sentinel-1 Orbital InSAR**, plus live LA ambient-noise + dual dark-fiber DAS cables.
  - **Germany (BGR + GEOFON)**: 16 quakes, 48 broadband stations (593 raypaths), 137 German GPS `M₂` stations.
  - **China & East Asia (`IC`/`HK`/`TW`/`JP`/`KS`)**: 14 quakes, 33 broadband stations, 44 GPS `M₂` stations.
- **100 m Orbital Sentinel-1 InSAR Deflection (`hotbod-insar`)**:
  - Streams live **2015–2026 vertical displacement** from CA DWR / TRE ALTAMIRA ImageServer (statewide California + native 100 m patches over Greater Los Angeles subway tunnels & Ridgecrest 16 m DAS), applies local high-pass filtering to isolate localized subsidence bowls (`LA-SAR-01..06`, `CA-SAR-01..08`), and fuses InSAR as the **5th modality** in California's **Fused Void & Deflection Index (`VDI`)**.
  - Includes a zero-auth **global COMET-LiCS Sentinel-1 puller** covering all 175 global tracks (`uv run hotbod-insar --lics-frame 170A_04675_131008`).
- **Meter-Scale Dark-Fiber DAS (`hotbod-das` & `hotbod-das-imperial`)**:
  - **Caltech/SCEDC Ridgecrest 16 m DAS**: Streams 575 channels across 9.1 km (`250 Hz`, M5.8 Lone Pine EQ) from public S3 (`s3://scedc-pds`), imaging an ~80 m trapped-wave fault zone at 4.67 km (`DAS-01`).
  - **LBNL Imperial Valley 4 m DAS**: Processes 27.4 km of `500 Hz` Silixa iDAS fiber (`s3://gdr-data-lake`) with `15–38 Hz` shallow resonance (`λ ≈ 5–25 m`) and `2D f-k` back-scattering (`IV-01..06`).
- **Los Angeles Urban Ambient-Noise & Subway-Tunnel Truth Calibrator (`hotbod-urban`)**: Cross-correlates 29 synchronous 100 Hz Caltech SCEDC (`CI`) `HHZ` stations (245 raypaths) overlaid with verified **LA Metro underground tunnel tracks**.
- **Concordance-Gated Fused Void & Deflection Index (`VDI`)**: Real-time 5-modality sliders (seismic speed, site amplification, GPS `M₂` tide, gravity, orbital InSAR) plus `|VDI|` threshold and multi-modal concordance gating.

## 3D Motion-Amplified Earth Video Modules

```bash
# Dual-globe Solid Earth Body Tide (±30 cm, ×3.5M) vs. Measured M2+O1 GPS Residual (±1 mm, ×950M)
uv run hotbod-tide

# Dense North America Rayleigh Wavefront Pass + 2-Panel Eikonal Tomography Map
uv run hotbod-tomo

# Global M8.8 Earthquake Wobbling Earth (×220M Gain)
uv run hotbod-quake
```

## Physics, Scale Limits & DAS Roadmap

- [`docs/physics.md`](docs/physics.md): Mathematical breakdown of tidal strain scaling (`~3×10⁻⁸`), the borehole cavity effect, and Fresnel wavelength scaling from mantle/craton (`50 s` teleseismic) → basins & mineral provinces (`2–10 s` ambient noise + gravity + 100 m InSAR) → meter-scale cavities & tunnels (`15–50 Hz` dark-fiber DAS).
- [`docs/das_roadmap.md`](docs/das_roadmap.md): Open public dark-fiber DAS datasets and research/commercial fiber partnership contacts.
