<div align="center">

<img src="https://readme-typing-svg.demolab.com?font=Space+Grotesk&weight=700&size=42&pause=1000&color=0EA5E9&center=true&vCenter=true&width=600&lines=🛰️+GalamseySentinel;Illegal+Mining+Detection;Satellite+Intelligence" alt="GalamseySentinel" />

<br/>

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.36-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Google Earth Engine](https://img.shields.io/badge/Google_Earth_Engine-4285F4?style=for-the-badge&logo=google&logoColor=white)
![Sentinel-2](https://img.shields.io/badge/Sentinel--2-ESA%2FCopernicus-003247?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-22c55e?style=for-the-badge)

<br/>

> **Decision-support tool for environmental agencies and NGOs** — detecting likely illegal artisanal gold mining ("galamsey") in Ghana from free satellite imagery, classifying it against other land-cover changes, and ranking sites by real environmental severity.

<br/>

[🚀 Live Demo](#deployment) · [📖 Methodology](#methodology) · [⚙️ Setup](#setup) · [🤝 Contributing](#contributing)

---

</div>

## ⚠️ Important — Read First

> **This is a research/demonstration prototype, not an official government tool.**

GalamseySentinel is designed as **decision-support for institutional users** — environmental agencies, NGOs, and researchers. It is **not** a real-time surveillance platform, a tool for public vigilante enforcement, or a replacement for Ghana's existing deployed monitoring systems.

**Real systems already exist.** The [Ghana Minerals Commission](https://www.mincomgh.org/) digital monitoring programme, the **National Mine Surveillance Centre (NMSC)**, and numerous NGO satellite-analysis efforts are already deployed. This prototype demonstrates a specific technical contribution — **change classification + severity prioritization** — that could complement those systems, not compete with them.

**On safety:** Given documented violence against anti-galamsey enforcement personnel in Ghana, the institutional view (precise coordinates) is intentionally separated from the public view (aggregate statistics only). Precise site data must only be shared through secure institutional channels.

---

## 🌍 The Problem

Illegal artisanal gold mining — known in Ghana as **galamsey** — is one of the country's most severe environmental crises:

- 🏞️ Over **60% of Ghana's water bodies** are contaminated by mining sediment and mercury
- 🌳 Thousands of hectares of forest reserves destroyed annually
- ☠️ Mercury poisoning affecting downstream communities dependent on river water
- 🚨 Enforcement agencies face an information overload problem — **every land change looks the same from space**

The challenge isn't detecting change. It's distinguishing *mining* from farming, construction, and natural events — and then knowing *which sites to prioritize* when resources are limited.

**That's what GalamseySentinel solves.**

---

## ✨ Features

<table>
<tr>
<td width="50%">

### 🔭 Real Satellite Change Detection
- Fetches **Sentinel-2 Surface Reflectance** imagery via Google Earth Engine
- Computes **NDVI** (vegetation loss) and **NDTI** (water turbidity) change signals
- Auto-adapts to Ghana's wet season cloud cover
- 4 preset river corridor regions + custom bounding box support

</td>
<td width="50%">

### 🧠 Mining vs. Other-Change Classification
- **Shape irregularity** — mining scars are lobate/pitted vs. rectangular agricultural fields
- **Water proximity** — alluvial gold mining clusters near rivers
- **Spectral bare-soil signature** — iron-stained mining subsoil vs. topsoil from farming
- Fully documented, explainable scoring — no black-box ML

</td>
</tr>
<tr>
<td width="50%">

### ⚖️ Environmental Severity Ranking
- **Drinking-water contamination risk** (45% weight) — proximity to water bodies
- **Area expansion rate** (30% weight) — is this site actively growing?
- **Protected-area proximity** (25% weight) — forest reserves and WDPA zones
- Ranked list of sites so agencies prioritize the worst first

</td>
<td width="50%">

### 📊 Dual-View Dashboard
- **🏛️ Institutional view** — precise coordinates, severity rankings, score breakdowns, before/after imagery layers
- **🌍 Public view** — aggregate regional statistics only, no actionable coordinates
- Historical trend tracking via SQLite — watch corridors improve or worsen over time

</td>
</tr>
</table>

---

## 🖥️ Dashboard Preview

<div align="center">

| Institutional View | Public Aggregate View |
|---|---|
| Interactive map with severity-ranked site markers | Regional statistics and corridor trend charts |
| NDVI & NDTI satellite overlay layers | No precise coordinates — responsibly scoped |
| Score breakdown bars per site | All-corridor summary table |
| Before/after classification signals | Historical area trend charts |

</div>

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        GalamseySentinel                          │
├─────────────┬──────────────┬───────────────┬────────────────────┤
│  imagery.py │change_detect │classification │    severity.py     │
│             │    ion.py    │     .py       │                    │
│ • GEE fetch │ • NDVI delta │ • Shape index │ • Water proximity  │
│ • Cloud mask│ • NDTI delta │ • JRC water   │ • Expansion rate   │
│ • Composites│ • Vectorize  │ • Spectral BSI│ • Protected areas  │
│ • 4 presets │ • Band stats │ • Likelihood  │ • Severity ranking │
└─────────────┴──────────────┴───────────────┴────────────────────┘
                                    │
                              trends.py
                           SQLite persistence
                           Historical tracking
                                    │
                               app.py
                     Streamlit Dashboard (dark UI)
              ┌─────────────────┬──────────────────┐
              │ Institutional   │   Public/Agg      │
              │ (precise coords)│ (aggregate only)  │
              └─────────────────┴──────────────────┘
```

---

## ⚙️ Setup

### Prerequisites

| Requirement | Version | Notes |
|---|---|---|
| Python | 3.9 – 3.12 | 3.11 recommended |
| Google Earth Engine account | Free | Research/non-commercial use |
| Windows / macOS / Linux | — | Tested on Windows 11 |

> ⚠️ **OneDrive warning:** If your project folder is inside OneDrive, move it to a plain path (e.g. `C:\Projects\GalamseySentinel`) before continuing. OneDrive can corrupt Python virtual environments.

---

### Step 1 — Sign up for Google Earth Engine

This is the only manual step and the most common failure point.

1. Go to **[https://earthengine.google.com/](https://earthengine.google.com/)** → **Get Started**
2. Sign in with your Google account
3. Select **non-commercial / research use**
4. Approval is usually instant (may take up to 24 hours)
5. Go to **[https://console.cloud.google.com](https://console.cloud.google.com)** → create a project
6. Register it at **[https://code.earthengine.google.com/register](https://code.earthengine.google.com/register)**

---

### Step 2 — Clone and install

```bash
git clone https://github.com/Eddiegah/GalamseySentinel.git
cd GalamseySentinel

# Create virtual environment
py -3.11 -m venv venv

# Activate (Windows)
venv\Scripts\activate

# Activate (macOS/Linux)
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

---

### Step 3 — Authenticate Earth Engine

```bash
earthengine authenticate
```

A browser window opens → log in with your GEE-registered Google account → click **Allow** → copy the code → paste it back in the terminal.

You'll see: `Successfully saved authorization token.`

---

### Step 4 — Update your project ID

In `app.py`, `src/imagery.py`, and `test_gee_connection.py`, replace `'galamsey-sentinel-503406'` with your own GEE project ID.

---

### Step 5 — Verify the connection

```bash
python test_gee_connection.py
```

Expected output:
```
✓ earthengine-api imported successfully
✓ Earth Engine initialized
✓ Query returned N image(s) for Jan–Mar 2024 near Accra
✓ Mean NDVI for Pra corridor: 0.XXXX
✓ ALL TESTS PASSED — Earth Engine is working correctly
```

---

### Step 6 — Launch

```bash
streamlit run app.py
```

Open **[http://localhost:8501](http://localhost:8501)** in your browser.

---

## 🌊 Monitoring Regions

| Corridor | Location | Why It Matters |
|---|---|---|
| **Pra River** | Central Ghana | Most heavily affected — extensive mercury contamination reported |
| **Ankobra River** | Southwest Ghana | Major artisanal mining basin, feeds coastal communities |
| **Birim River** | Eastern Region | Flows through Atewa Range buffer zone — critical biodiversity |
| **Offin River** | Central Region | Tributary hotspot, active enforcement area |

### Recommended date ranges (dry season = better satellite coverage)

| Period | Dates |
|---|---|
| Baseline | `2023-11-01` → `2024-01-31` |
| Current | `2024-11-01` → `2025-01-31` |

Ghana's wet season (April–October) produces heavy cloud cover. The tool automatically relaxes cloud thresholds to find usable imagery, but dry-season windows give the cleanest results.

---

## 🧪 Methodology

### Change Detection Signals

| Signal | Index | Formula | What It Detects |
|---|---|---|---|
| Vegetation loss | **NDVI** | `(B8 - B4) / (B8 + B4)` | Bare ground where forest/vegetation was removed |
| Water turbidity | **NDTI** | `(B4 - B3) / (B4 + B3)` | Sediment-laden water from mining runoff |

> NDTI reference: Lacaux et al. (2007), *Remote Sensing of Environment*, 106(2), 119–136

---

### Classification Signals

| Signal | Weight | Rationale |
|---|---|---|
| **Shape irregularity** | 35% | Mining produces irregular, pitted patches. Agriculture produces rectangular fields. Computed via Shape Index = perimeter / (2√πA) |
| **Water proximity** | 40% | Alluvial gold mining targets river sediment deposits. Closest indicator + highest harm multiplier. Uses JRC Global Surface Water dataset |
| **Spectral bare-soil** | 25% | Iron-stained mining subsoil has distinct SWIR/Red ratio vs. agricultural topsoil. Uses Bare Soil Index (BSI) |

> ⚠️ **Important:** This is a **rule-based probability indicator**, not a trained ML classifier. A classifier trained on labeled field data would improve accuracy — that is the intended next step with institutional partnership.

> BSI reference: Deng et al. (2015), *Remote Sensing of Environment*, 163, 15–25

---

### Severity Scoring

| Component | Weight | Data Source |
|---|---|---|
| **Drinking water proximity** | 45% | JRC Global Surface Water max extent |
| **Area expansion rate** | 30% | Historical SQLite records (comparison to prior detection) |
| **Protected area proximity** | 25% | WDPA (World Database on Protected Areas) — Ghana filter |

**Severity levels:**

| Level | Score | Meaning |
|---|---|---|
| 🔴 CRITICAL | ≥ 0.80 | Immediate attention — high water risk + active expansion |
| 🟠 HIGH | 0.60 – 0.79 | Priority response within current enforcement cycle |
| 🟡 MODERATE | 0.35 – 0.59 | Monitor — warrants review but not emergency |
| 🟢 LOW | < 0.35 | Low environmental risk — likely false positive or minor |

---

### Known Limitations

| Limitation | Impact | Mitigation |
|---|---|---|
| Cloud cover (wet season) | Missed detections Apr–Oct | Auto-threshold relaxation; use dry-season windows |
| Sentinel-2 resolution (10–20m) | Sites < ~0.5 ha may be missed | Use Planet imagery (commercial) for higher resolution |
| Classification false positives | Agricultural clearing looks similar to mining | Water proximity and spectral BSI reduce confusion; human review essential |
| No flow-direction data | Water risk score doesn't account for river direction | Integration with HydroRivers dataset is the next improvement |
| No identity information | Cannot identify operators or legal status | Coordinates + area only — field verification required |

---

## 🚀 Deployment

### Streamlit Community Cloud (Recommended — Free)

> **Why not Vercel?** Vercel is for static/serverless apps. GalamseySentinel requires persistent Python processes, SQLite, and GEE authentication — none of which work on Vercel. Streamlit Community Cloud is purpose-built for this.

#### 1. Set up a GEE Service Account

Local authentication uses your personal browser login. Deployed apps need a **service account**.

```
Google Cloud Console → IAM & Admin → Service Accounts → Create
  Name: galamsey-sentinel-deploy
  Role: Earth Engine Resource Viewer

→ Keys → Add Key → Create new key (JSON)
→ Download the JSON file (keep private, never commit)
```

Register it at: **[https://code.earthengine.google.com/](https://code.earthengine.google.com/)** → Settings → Service Accounts

#### 2. Deploy to Streamlit Cloud

1. Push this repo to GitHub (private repo recommended)
2. Go to **[share.streamlit.io](https://share.streamlit.io)** → New app
3. Select repo: `Eddiegah/GalamseySentinel`, file: `app.py`
4. Under **Settings → Secrets**, add:

```toml
[gee_service_account]
service_account = "galamsey-sentinel-deploy@your-project.iam.gserviceaccount.com"
private_key = """-----BEGIN RSA PRIVATE KEY-----
(paste the "private_key" field from your downloaded JSON file)
-----END RSA PRIVATE KEY-----"""
```

5. Click **Deploy** ✅

The `init_ee()` function in `app.py` automatically detects the service account secret and uses it in deployed environments.

---

## 📁 Project Structure

```
galamsey-sentinel/
│
├── 🐍 app.py                    # Streamlit dashboard (dark UI, dual-view)
│
├── 📦 src/
│   ├── imagery.py               # GEE data fetching, 4 preset corridors
│   ├── change_detection.py      # NDVI/NDTI computation, vectorization
│   ├── classification.py        # Mining vs. other-change scoring
│   ├── severity.py              # Severity ranking + weighted scoring
│   └── trends.py                # SQLite historical tracking
│
├── 💾 data/                     # Local SQLite database (gitignored)
│
├── 🔧 .streamlit/
│   ├── config.toml              # Dark theme configuration
│   └── secrets.toml.example    # GEE service account template
│
├── 🧪 test_gee_connection.py    # Authentication verification script
├── 📋 requirements.txt
├── 📦 packages.txt              # System packages for deployment
├── 🚫 .gitignore
└── 📖 README.md
```

---

## 🔬 Testing on the Pra River

The Pra River is one of Ghana's most documented galamsey hotspots. Use this as your validation test:

```
Region:          Pra River Corridor
Baseline:        2023-11-01 → 2024-01-31
Current:         2024-11-01 → 2025-01-31
NDVI threshold:  -0.15 (default)
NDTI threshold:  0.08 (default)
```

**What to expect:**
- Multiple flagged vegetation-loss sites along the corridor
- Elevated NDTI delta in river reaches (turbidity from sediment)
- Sites near the river scoring high on drinking-water proximity
- Some high-severity sites if they overlap with forest reserve buffers

Cross-reference against public investigative reporting (Rainforest Alliance, Milieudefensie, GhanaWeb) to validate that flagged sites match known hotspot areas.

---

## 🤝 Contributing

Contributions are welcome — especially:

- **Labeled training data** — if you have access to verified mining site coordinates (with dates), a trained ML classifier would significantly improve classification accuracy
- **Additional regions** — presets for Volta, Tano, Ankobra lower reaches
- **Flow-direction integration** — HydroRivers data for upstream/downstream risk scoring
- **Field validation** — comparing model output to ground-truth observations

Open an issue or pull request on [GitHub](https://github.com/Eddiegah/GalamseySentinel).

---

## 📚 References

| Paper | Used For |
|---|---|
| Lacaux et al. (2007). *Remote Sensing of Environment* 106(2). | NDTI water turbidity index |
| Pekel et al. (2016). *Nature* 540, 418–422. | JRC Global Surface Water dataset |
| Deng et al. (2015). *Remote Sensing of Environment* 163, 15–25. | Bare Soil Index (BSI) |
| Carr & Zwick (2007). *Smart Land-Use Analysis using LUCIS.* | Shape irregularity metrics |
| IUCN / UNEP-WCMC. WDPA database. | Protected area boundaries |

---

## ⚖️ Responsible Use Statement

This tool is designed for institutional decision-support within established operational and legal frameworks. Users are responsible for:

- Verifying outputs against field observations before operational use
- Following applicable Ghanaian law (Minerals Act 2006, Environmental Protection Act)
- Sharing precise site data only through secure, authorized institutional channels
- Understanding that classification output is a **probability indicator**, not confirmed ground truth

**Do not use outputs to direct enforcement action without human verification and appropriate institutional authorization.**

---

## 📄 License

MIT License — see [LICENSE](LICENSE) file.

*This software is provided for research purposes. The authors are not responsible for operational decisions made using outputs from this tool.*

---

<div align="center">

Built with 🛰️ by [Eddiegah](https://github.com/Eddiegah) · Powered by [Google Earth Engine](https://earthengine.google.com/) · [Sentinel-2](https://sentinel.esa.int/web/sentinel/missions/sentinel-2) · [Streamlit](https://streamlit.io/)

<br/>

*"The rivers are dying. Seeing the problem from space is the first step to solving it on the ground."*

</div>
