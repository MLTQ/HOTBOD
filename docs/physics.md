# HOTBOD Physics: "Superglue on a Balloon" Across Length Scales

## 1. Solid Earth Body Tide Residuals
The Moon and Sun deform the solid Earth by **±20–40 cm** twice daily (primarily the `M₂` lunar semidiurnal tide at `12.4206 h` and `O₁`/`K₁` diurnal tides). Standard 1D geodetic models (IERS 2010 / Dehant–Defraigne–Wahr) predict this deflection for a spherically symmetric Earth using degree-2 and degree-3 elastic Love numbers (`h₂ ≈ 0.6078`, `h₃ ≈ 0.292`).

After removing the 1D body tide and an ocean tide loading (OTL) model (e.g., FES2014b), high-precision multi-month GNSS `Z` time series still retain **0.2–2.0 mm residuals** at the purely lunar `M₂` and `O₁` frequencies (chosen because they are decoupled from the GPS satellite constellation's ~12 h / 23.93 h sidereal repeat period and solar thermal cycles). Those residuals encode:
- **Lateral 3D variations in mantle & lithospheric rigidity / anelasticity** (cratons vs. partial-melt / asthenospheric low-velocity zones), and
- **Local unmodeled ocean tide loading** (itself a surface force probing crustal elastic thickness).

## 2. Scaling Law: Why Body Tides See Mantle & Crustal Provinces, Not 50 m Tunnels
The background solid Earth tidal strain amplitude is $\epsilon_{\text{tide}} \approx 3 \times 10^{-8}$ (30 nanostrain) with a planetary wavelength $\lambda \approx 20{,}000\text{ km}$.

For a localized subsurface inclusion or void of diameter $L$ buried near the surface, the perturbation to surface vertical displacement scales roughly as:
$$\Delta u \sim \epsilon_{\text{tide}} \cdot L \cdot \frac{\Delta \mu}{\mu}$$
- **1,000 km lithospheric/mantle anomaly:** $\Delta u \sim 0.3\text{–}3\text{ mm}$ → directly measurable in multi-month GNSS stacks.
- **100 m bunker or 10 m subway tunnel:** $\Delta u \sim 0.3\text{–}3\text{ }\mu\text{m}$ → ~300–3,000× below GNSS precision and ~10,000× below satellite optical co-registration, though **borehole strainmeters/tiltmeters** placed within a few diameters of a cavity *do* measure a classic 10–50% tidal "cavity distortion."

## 3. Why Earthquakes + Ambient Noise Complete the Picture
Unlike the single-wavelength body tide, seismic waves span six orders of magnitude in wavelength:
- **Teleseismic surface waves (`25–250 s`, $\lambda \approx 80\text{–}1{,}000\text{ km}$):** Dense continental arrays allow direct **Eikonal tomography** ($|\nabla \tau(\mathbf{x})| = 1/c(\mathbf{x})$), imaging rigid cratons, dense mafic intrusions/batholiths, sedimentary basins, and volcanic magma reservoirs.
- **Regional ambient noise cross-correlation (`1–25 s`, $\lambda \approx 3\text{–}80\text{ km}$):** Turns continuous ocean microseisms into virtual seismic sources between every station pair, resolving mineral belts, basins, and crustal structure without waiting for earthquakes.
- **Shallow cavities, tunnels & bunkers (`5–50 Hz`, $\lambda \approx 5\text{–}100\text{ m}$):** Requires high-frequency local wavefields — e.g., **Distributed Acoustic Sensing (DAS)** on urban telecom fiber, **MASW**, urban traffic interferometry, and microgravity.
