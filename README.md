<div align="center">

# 🛰️ GalamseySentinel

### Satellite Intelligence for Illegal Mining Detection in Ghana

<br/>

[![Python](https://img.shields.io/badge/Python-3.11-blue?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.36-red?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io)
[![Earth Engine](https://img.shields.io/badge/Google_Earth_Engine-API-4285F4?style=flat-square&logo=google&logoColor=white)](https://earthengine.google.com)
[![Sentinel-2](https://img.shields.io/badge/Sentinel--2-ESA%20Copernicus-003247?style=flat-square)](https://sentinel.esa.int)
[![License: MIT](https://img.shields.io/badge/License-MIT-22c55e?style=flat-square)](LICENSE)
[![Prototype](https://img.shields.io/badge/Status-Research_Prototype-f59e0b?style=flat-square)]()

<br/>

**A decision-support tool for environmental agencies and NGOs.**
Detects likely illegal artisanal gold mining ("galamsey") from free satellite imagery,
classifies it against other land-cover changes, and ranks sites by real environmental severity —
so agencies know *which sites to act on first*, not just *that something changed*.

<br/>

[**⚙️ Setup**](#%EF%B8%8F-setup) · [**🧪 Methodology**](#-methodology) · [**🌊 Monitoring Regions**](#-monitoring-regions) · [**🚀 Deploy**](#-deployment) · [**⚠️ Responsible Use**](#%EF%B8%8F-responsible-use)

</div>

---

## ⚠️ Read Before Using

> **This is a research prototype, not an official government tool.**

This tool is designed for **institutional users only** — environmental agencies, NGOs, and researchers operating within established legal and operational frameworks. It is not a real-time surveillance platform and must not be used to direct enforcement action without human verification.

**Real systems already exist.** The [Ghana Minerals Commission](https://www.mincomgh.org/) digital monitoring programme, the **National Mine Surveillance Centre (NMSC)**, and NGO satellite-analysis efforts are already deployed in Ghana. GalamseySentinel demonstrates a specific technical methodology — *change classification + severity prioritization* — that could complement those systems.

**On safety:** Given documented violence against anti-galamsey enforcement personnel in Ghana, this tool separates the institutional view (precise coordinates, restricted) from the public view (aggregate statistics only, no actionable locations).

---

## 🌍 The Problem

Illegal artisanal gold mining — **galamsey** — is one of Ghana's most severe environmental crises.

| Impact | Scale |
|--------|-------|
| 🏞️ Contaminated water bodies | Over 60% of Ghana's rivers affected |
| 🌳 Forest destruction | Thousands of hectares lost annually |
| ☠️ Mercury poisoning | Downstream communities at risk |
| 🚨 Enforcement capacity | Severely outpaced by rate of activity |

**The core problem isn't detection — it's discrimination and prioritization.**

Every land change looks similar from space. Agricultural clearing, construction, natural events, and illegal mining all produce the same raw signal: bare soil where vegetation used to be. Enforcement agencies with limited resources need to know *which sites are actually mining*, and *which of those are causing the most harm right now*.

That's what GalamseySentinel is built to solve.

---

## ✨ What It Does

### 🔭 Satellite Change Detection
Fetches **Sentinel-2 Surface Reflectance** imagery from Google Earth Engine for any date range and computes two independent change signals:

- **NDVI delta** — vegetation loss (the primary bare-soil/mining signal)
- **NDTI delta** — water turbidity increase (the river-contamination signal)

Automatically handles Ghana's cloudy wet season by relaxing cloud-cover thresholds progressively until usable imagery is found.

---

### 🧠 Mining vs. Other-Change Classification
Not every vegetation-loss signal is mining. GalamseySentinel uses three documented signals to distinguish mining from agriculture, construction, and natural change:

| Signal | How It Works | Why It Matters |
|--------|-------------|----------------|
| **Shape irregularity** | Mining scars are lobate and pitted. Agricultural fields are rectangular. Computed via Shape Index = perimeter / (2√πA) | Separates excavation patterns from field geometry |
| **Water proximity** | Uses JRC Global Surface Water to score distance to rivers and water bodies | Alluvial gold mining clusters near rivers — proximity is both a mining indicator and a harm amplifier |
| **Spectral bare-soil** | Mining exposes iron-stained mineral subsoil with a distinct SWIR/Red ratio vs. agricultural topsoil. Uses Bare Soil Index (BSI) | Spectral fingerprint of mining subsoil vs. topsoil |

> The scoring is **rule-based and fully explainable** — no black-box ML. A trained classifier with labeled field data is the intended next step with institutional partnership.

---

### ⚖️ Environmental Severity Ranking
The ranked list — not a flat alert dump — is the core value for agencies with limited enforcement resources.

| Component | Weight | Rationale |
|-----------|--------|-----------|
| 💧 Drinking water proximity | **45%** | Mercury via river runoff is the primary public health impact |
| 📈 Area expansion rate | **30%** | Actively growing sites represent escalating harm |
| 🌿 Protected area proximity | **25%** | Legal severity + biodiversity impact |

| Level | Score | Action |
|-------|-------|--------|
| 🔴 **CRITICAL** | ≥ 0.80 | Immediate response — high water risk + active expansion |
| 🟠 **HIGH** | 0.60–0.79 | Priority within current enforcement cycle |
| 🟡 **MODERATE** | 0.35–0.59 | Monitor — review at next scheduled patrol |
| 🟢 **LOW** | < 0.35 | Low risk — possible false positive |

---

### 📊 Dual-View Dashboard

| 🏛️ Institutional View | 🌍 Public View |
|-----------------------|----------------|
| Interactive dark-theme map with severity-ranked site markers | Regional-level overview map only |
| NDVI & NDTI satellite image overlays | No precise coordinates — intentionally coarse |
| Per-site score breakdown with animated signal bars | Aggregate area and severity statistics |
| Classification signals explained per site | All-corridor comparison table |
| Historical trend charts by corridor | Quarter-over-quarter trend |

---

## 🏗️ Architecture

```
Sentinel-2 Imagery (ESA/Copernicus via Google Earth Engine)
         │
         ▼
   src/imagery.py          ← Cloud-masked composites, 4 preset corridors
         │
         ▼
src/change_detection.py    ← NDVI delta, NDTI delta, candidate polygons
         │
         ▼
src/classification.py      ← Shape index, water proximity, spectral BSI
         │                    → mining_likelihood score [0–1]
         ▼
   src/severity.py         ← Drinking water risk, expansion rate, protected areas
         │                    → severity_score [0–1], ranked DataFrame
         ▼
   src/trends.py           ← SQLite persistence, historical trend queries
         │
         ▼
       app.py              ← Streamlit dashboard
    ┌──────────────────────────────────┐
    │  Institutional  │  Public/Agg   │
    │  (precise)      │  (aggregate)  │
    └──────────────────────────────────┘
```

---

## ⚙️ Setup

### Requirements

| Requirement | Version | Notes |
|-------------|---------|-------|
| Python | 3.9 – 3.12 | 3.11 recommended |
| Google Earth Engine | Free account | Research/non-commercial |
| OS | Windows / macOS / Linux | Tested on Windows 11 |

> **OneDrive users:** Move the project folder to a plain path like `C:\Projects\GalamseySentinel` before starting. OneDrive sync can corrupt virtual environments.

---

### 1 · Sign up for Google Earth Engine

This is the **only manual step** and the most common setup failure point. Do it before anything else.

1. Go to **[earthengine.google.com](https://earthengine.google.com/)** → Get Started
2. Sign in with a Google account → select **non-commercial / research use**
3. Approval is usually instant (up to 24 hours)
4. Create a Google Cloud project at **[console.cloud.google.com](https://console.cloud.google.com)**
5. Register it with Earth Engine at **[code.earthengine.google.com/register](https://code.earthengine.google.com/register)**

---

### 2 · Clone and install

```bash
git clone https://github.com/Eddiegah/GalamseySentinel.git
cd GalamseySentinel

# Windows
py -3.11 -m venv venv
venv\Scripts\activate

# macOS / Linux
python3.11 -m venv venv
source venv/bin/activate

pip install -r requirements.txt
```

---

### 3 · Authenticate Earth Engine

```bash
earthengine authenticate
```

A browser window opens → sign in → click **Allow** → copy the authorization code → paste it back in the terminal.

```
Successfully saved authorization token.   ✓
```

---

### 4 · Set your project ID

In `app.py`, `src/imagery.py`, and `test_gee_connection.py`, replace:

```python
# Before
ee.Initialize(project='galamsey-sentinel-503406')

# After — use your own GEE project ID
ee.Initialize(project='your-project-id-here')
```

---

### 5 · Verify the connection

```bash
python test_gee_connection.py
```

Expected:
```
✓ earthengine-api imported successfully
✓ Earth Engine initialized
✓ Query returned 3 image(s) for Jan–Mar 2024 near Accra
✓ Mean NDVI for Pra corridor: 0.6400
✓ ALL TESTS PASSED — Earth Engine is working correctly
  You can now run: streamlit run app.py
```

---

### 6 · Launch

```bash
streamlit run app.py
```

Open **[localhost:8501](http://localhost:8501)**

---

## 🌊 Monitoring Regions

| Corridor | Bounds | Why It Matters |
|----------|--------|----------------|
| 🏞️ **Pra River** | Central Ghana | Most heavily documented — severe mercury contamination, feeds major communities |
| 🌊 **Ankobra River** | Southwest Ghana | Major artisanal mining basin, supplies coastal water intakes |
| 🌿 **Birim River** | Eastern Region | Adjacent to Atewa Range Forest Reserve — critical biodiversity buffer |
| 💧 **Offin River** | Central Region | Active tributary hotspot, enforcement priority corridor |

### Best date ranges for clean imagery

Ghana's wet season (April–October) brings heavy cloud cover. Dry-season windows give the sharpest results:

```
Baseline:  2023-11-01  →  2024-01-31   (dry season)
Current:   2024-11-01  →  2025-01-31   (dry season)
```

The tool auto-relaxes cloud thresholds (20% → 35% → 50% → 70% → 80%) if no imagery is found at the default setting.

---

## 🧪 Methodology

### Change Detection

| Index | Formula | Signal |
|-------|---------|--------|
| **NDVI** (Normalized Difference Vegetation Index) | `(B8 − B4) / (B8 + B4)` | Vegetation loss → bare soil exposure |
| **NDTI** (Normalized Difference Turbidity Index) | `(B4 − B3) / (B4 + B3)` | Water turbidity increase → sediment/mercury runoff |

*NDTI source: Lacaux et al. (2007), Remote Sensing of Environment 106(2)*

---

### Classification

Three signals combined into a mining likelihood score [0–1]:

```
mining_likelihood = (0.35 × shape_score)
                  + (0.40 × water_proximity_score)
                  + (0.25 × spectral_bare_soil_score)
```

> **Important:** This is a probability indicator, not a binary determination. Human review before operational use is essential. A trained ML classifier using labeled field data from government partners is the intended accuracy upgrade path.

*Spectral BSI source: Deng et al. (2015), Remote Sensing of Environment 163*

---

### Severity

```
severity_score = (0.45 × drinking_water_proximity)
               + (0.30 × area_expansion_rate)
               + (0.25 × protected_area_proximity)
```

Water data: JRC Global Surface Water (Pekel et al., 2016, Nature 540)
Protected areas: WDPA (IUCN / UNEP-WCMC), filtered to Ghana

---

### Known Limitations

| Limitation | Impact | Mitigation in place |
|------------|--------|---------------------|
| Wet season cloud cover | Gaps in Apr–Oct coverage | Auto cloud-threshold relaxation |
| 10–20m resolution | Sites < ~0.5 ha may be missed | Widen date ranges for better compositing |
| Agricultural false positives | Field clearing looks similar to small mining | Water proximity + spectral BSI reduce confusion |
| No river flow direction | Water risk ignores upstream/downstream | HydroRivers integration is next planned upgrade |
| No operator identification | Cannot confirm legal status | Field verification required before action |

---

## 🚀 Deployment

### Why Streamlit Community Cloud, not Vercel

Vercel runs serverless functions and static sites — it cannot run persistent Python processes, maintain a SQLite database, or handle the GEE authentication flow. **Streamlit Community Cloud** is free and built exactly for this kind of data dashboard.

---

### GEE Service Account (required for deployment)

Local auth uses your browser. Deployed apps need a service account:

```
Google Cloud Console
  → IAM & Admin → Service Accounts → Create Service Account
  → Name: galamsey-sentinel-deploy
  → Grant role: Earth Engine Resource Viewer
  → Keys → Add Key → JSON → Download

Register the service account at:
  code.earthengine.google.com → Settings → Service Accounts
```

Never commit the JSON key file. It is already in `.gitignore`.

---

### Deploy to Streamlit Community Cloud

```
1. Push this repo to GitHub
2. Go to share.streamlit.io → New app
3. Repo: Eddiegah/GalamseySentinel  |  File: app.py
4. Settings → Secrets → paste the block below
5. Click Deploy
```

```toml
[gee_service_account]
service_account = "galamsey-sentinel-deploy@your-project.iam.gserviceaccount.com"
private_key = """-----BEGIN RSA PRIVATE KEY-----
(paste the private_key value from your downloaded JSON file)
-----END RSA PRIVATE KEY-----"""
```

The `init_ee()` function in `app.py` automatically detects this secret and uses service account auth in the deployed environment.

---

## 📁 Project Structure

```
GalamseySentinel/
├── app.py                      # Streamlit dashboard — dark UI, dual-view
│
├── src/
│   ├── imagery.py              # GEE imagery fetching, 4 preset corridors
│   ├── change_detection.py     # NDVI/NDTI computation, polygon vectorization
│   ├── classification.py       # Mining likelihood scoring — documented methodology
│   ├── severity.py             # Severity/urgency ranking, weighted scoring
│   └── trends.py               # SQLite persistence, historical trend queries
│
├── data/                       # SQLite database — gitignored (contains coordinates)
│
├── .streamlit/
│   ├── config.toml             # Dark theme + server config
│   └── secrets.toml.example   # GEE service account template
│
├── test_gee_connection.py      # Step-by-step auth verification
├── requirements.txt
├── packages.txt                # System packages for Streamlit Cloud
└── .gitignore
```

---

## 🔬 Testing on the Pra River

The Pra River is Ghana's most documented galamsey hotspot. Use it as your first validation run:

```
Region:    Pra River Corridor
Baseline:  2023-11-01  →  2024-01-31
Current:   2024-11-01  →  2025-01-31
NDVI:      -0.15  (default)
NDTI:       0.08  (default)
```

**Expected output:**
- Multiple flagged vegetation-loss sites along the corridor
- Elevated NDTI in river reaches (turbidity from sediment runoff)
- Sites close to the river scoring high on drinking-water risk
- Some high-severity sites near forest reserve buffer zones

Cross-reference results against investigative reporting from Rainforest Alliance, Milieudefensie, and GhanaWeb to sanity-check that flagged sites match known activity areas.

---

## 🤝 Contributing

Pull requests and issues are welcome. Areas of highest impact:

- **Labeled training data** — verified mining site coordinates with dates would enable a real trained classifier and significantly improve accuracy
- **Additional river corridors** — Volta, Tano, lower Ankobra presets
- **HydroRivers integration** — flow-direction data for upstream/downstream risk scoring
- **Field validation reports** — comparing model output to ground observations

---

## 📚 References

| Reference | Used for |
|-----------|----------|
| Lacaux et al. (2007). *Remote Sensing of Environment* 106(2), 119–136 | NDTI turbidity index |
| Pekel et al. (2016). *Nature* 540, 418–422 | JRC Global Surface Water dataset |
| Deng et al. (2015). *Remote Sensing of Environment* 163, 15–25 | Bare Soil Index (BSI) |
| Carr & Zwick (2007). *Smart Land-Use Analysis using LUCIS* | Shape irregularity metrics |
| IUCN / UNEP-WCMC. WDPA Protected Planet database | Ghana protected area boundaries |

---

## ⚖️ Responsible Use

This tool is designed for institutional decision-support within established legal frameworks. Users are responsible for:

- **Verifying outputs** against field observations before any operational use
- **Following Ghanaian law** — Minerals Act 2006, Environmental Protection Act
- **Restricting precise coordinates** to secure institutional channels only
- **Treating scores as probability indicators**, not confirmed detections

Do not share the institutional view outputs publicly or use them to direct enforcement without proper authorization and human verification.

---

## 📄 License

MIT — see [LICENSE](LICENSE).

*Provided for research purposes. The authors are not responsible for operational decisions made using this tool's output.*

---

<div align="center">

Built by [Eddiegah](https://github.com/Eddiegah) &nbsp;·&nbsp; Powered by [Google Earth Engine](https://earthengine.google.com) · [Sentinel-2](https://sentinel.esa.int) · [Streamlit](https://streamlit.io)

<br/>

*"The rivers are dying. Seeing the problem from space is the first step to solving it on the ground."*

</div>
