# HOTBOD Dark-Fiber DAS & Sub-100m Resolution Roadmap

Regional broadband seismometers (~10–100 km spacing), 5-minute GNSS (`M₂` tidal residuals), and 4 km gravity cleanly resolve structures down to **~3–15 km** (calderas, deep basins, buried rifts, fault zones, and dense ore belts).

To push down to **10–100 m shallow subsurface imaging** (fault cores, karst conduits, buried utilities, tunnels, and localized voids), you must cross two physical thresholds:
1. **Frequency:** `10–50 Hz` surface/scattered waves ($\lambda = c/f \approx 5\text{–}50\text{ m}$ in typical shallow rock/soil where $V_s \approx 250\text{–}1{,}200\text{ m/s}$).
2. **Spatial sampling:** Sensor spacing $\Delta x \le \lambda/2$ (`2–15 m`) to avoid spatial aliasing — which **Distributed Acoustic Sensing (DAS)** on existing unlit ("dark") telecommunication fiber-optic cables achieves effortlessly over 10–100 km corridors.

---

## 1. Open Public DAS Archives Available Right Now (Zero Login / Free)

| Dataset | Location & Fiber | Spacing / Rate | Direct Access |
| :--- | :--- | :--- | :--- |
| **Caltech SCEDC Ridgecrest DAS** *(already ingested in `hotbod/das_ridgecrest.py`!)* | 9.2 km Ridgecrest → Inyokern Airport, CA | **8 m** (1,150 ch), **250 Hz** | AWS S3 public (`--no-sign-request`): `s3://scedc-pds/Ridgecrest_DAS/` |
| **LBNL / DOE Imperial Valley Dark Fiber** | 28 km Calipatria → Imperial, CA | **4 m** (~6,900 ch), **500 Hz** (HDF5) | AWS S3 public (`--no-sign-request`): `s3://gdr-data-lake/imperialvalleydas/` |
| **PubDAS (Univ. of Michigan / Stanford / Caltech)** | Multi-terabyte repository: urban dark fiber, underground mines, seafloor cables, geothermal | 1–10 m, 50–1,000 Hz | Globus collection (`https://tinyurl.com/PubDAS` via `globus.org`) |
| **Utah FORGE Geothermal DAS (DOE GDR)** | Milford, UT crystalline granite testbed (surface + borehole fiber) | 1–4 m, up to 2,000 Hz | DOE Geothermal Data Repository (`gdr.openei.org`) |
| **Stanford FOSO / Palo Alto Dark Fiber** | Stanford campus & Sand Hill Road urban fiber | ~8 m, 50–250 Hz | Stanford Digital Repository (`purl.stanford.edu`) |
| **PoroTomo (Brady Hot Springs, NV)** | 8.7 km zig-zag surface + borehole DAS + dense nodal geophones | 1 m, 1,000 Hz | DOE GDR (`gdr.openei.org`) |

---

## 2. Who to Contact for Operational / High-Resolution Dark-Fiber DAS Access

### Academic & Federal Research Consortiums (Collaborative / IRAD Partnerships)
- **EarthScope Consortium — DAS Research Coordination Network (DAS RCN)**
  - Mailing list & community hub: `das-community@earthscope.org` · `https://www.earthscope.org/`
  - Best entry point for open standards, shared interrogator pools (PASSCAL / EarthScope Primary Instrument Center), and joint field experiments.
- **Caltech Seismological Laboratory — Zhongwen Zhan Group** (`https://seismolab.caltech.edu/`)
  - Operates permanent and campaign dark-fiber arrays across **Pasadena, Los Angeles, Ridgecrest, Long Valley Caldera, and Mammoth Lakes** via municipal fiber partnerships (e.g., City of Pasadena, Mammoth Community Water District).
- **Stanford Exploration Project / Fiber Optic Seismic Observatory (FOSO) — Biondo Biondi Group** (`https://sep.stanford.edu/`)
  - Pioneers in **urban dark-fiber imaging** (Palo Alto, San Jose, Bay Area) using ambient traffic noise for shallow `V_s` mapping and infrastructure/tunnel monitoring.
- **Rice University / LBNL — Jonathan Ajo-Franklin Group**
  - Leads DOE/NSF dark-fiber subsurface imaging (Imperial Valley, Sacramento Basin, Houston urban fiber, permafrost & karst cavity detection).
- **USGS Earthquake Science Center (Menlo Park / Pasadena)** & **GFZ Potsdam (Germany)**
  - Partner on hazard/fault-zone dark-fiber deployments across California, Cascadia, and Germany/Europe (e.g., Eifel / Reykjanes / urban European telecom cables).

### Commercial Path: Leasing Your Own Dark Fiber + DAS Interrogator
If you need **targeted, persistent 2–5 m monitoring over a specific geographic corridor or facility**, you do not need to bury cables:
1. **Lease 1–2 strands of existing dark fiber** (typically \$500–\$2,500/month per metro span) from metro/long-haul carriers (**Zayo**, **Crown Castle Fiber**, **Lumen**, **CENIC** for California research/education networks, or municipal broadband utilities).
2. **Attach a commercial DAS interrogator unit** at one telecom PoP / colocation rack (one box turns **30–80 km** of fiber into **5,000–20,000 synchronized seismic channels**):
   - **Silixa** (`iDAS` / `Carina` — ultra-high SNR engineered fiber & standard dark fiber)
   - **Luna Innovations / OptaSense** (`ODH` / `QuantX` — widely used by Stanford/Caltech/USGS)
   - **Febus Optics** (`A1-R`), **Sintela** (`ONYX`), **AP Sensing** (`N52-R`)
3. **Complement DAS with Dense Nodal Geophones + Microgravity** for true 3D off-axis imaging:
   - A single fiber line images a **2D vertical slice** along the road/corridor; pairing it with a portable grid of **SmartSolo / Fairfield Nodal 3C geophones** (5–20 m spacing, 10–100 Hz) + **Scintrex CG-6 microgravimeter** resolves true 3D shallow voids/structures down to **~5–15 m**.
