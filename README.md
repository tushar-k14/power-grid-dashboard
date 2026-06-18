# Power Grid Anomaly Monitor

A dashboard that watches household electricity consumption and surfaces unusual
events — voltage sags, load spikes, metering glitches — using an unsupervised
machine-learning model called Isolation Forest.

```
┌─────────────────────────────────────────────────────┐
│  nginx  :8080  (client/)                            │
│    └── reverse-proxy ──► Dash/gunicorn :8050        │
│                           (server/)                 │
│                           └── IsolationForest       │
│                               UCI dataset (data/)   │
└─────────────────────────────────────────────────────┘
```

---

## Project Overview

The app loads ~2 million one-minute meter readings from a French household,
resamples them to hourly averages, and trains an IsolationForest on the first
six months of "normal" behaviour. Every hour in the full dataset is then scored;
hours that deviate significantly from the baseline are flagged and shown as red
dots on the chart.

Features:
- Date-range picker with 7 d / 30 d / 90 d / All quick-select buttons
- Main power chart with anomaly overlay
- Anomaly score timeline with 98th-percentile threshold marker
- Four metric cards: total anomalies, worst day, avg daily kWh, anomaly rate
- Sortable top-20 event table with High / Medium severity badges
- One-click CSV export of anomaly events

---

## Tech Stack

| Layer | Technology |
|---|---|
| Dashboard framework | [Plotly Dash](https://dash.plotly.com/) 2.x |
| ML model | [scikit-learn](https://scikit-learn.org/) IsolationForest |
| Data processing | pandas 2.x, NumPy |
| Production server | gunicorn |
| Reverse proxy | nginx 1.27 (Alpine) |
| Containerisation | Docker + Docker Compose v3.9 |
| Dataset | [UCI Household Electric Power Consumption](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption) |

---

## Monorepo Structure

```
power-grid-anomaly/
├── .env.example              ← copy to .env and fill in values
├── .gitignore
├── docker-compose.yml
├── render.yaml               ← one-click Render deployment
├── README.md
│
├── data/                     ← gitignored; place the CSV here
│   └── .gitkeep
│
├── server/                   ← Python application
│   ├── app.py
│   ├── requirements.txt
│   ├── Dockerfile
│   ├── .dockerignore
│   └── assets/
│       └── style.css
│
└── client/                   ← nginx reverse proxy
    ├── nginx.conf
    └── Dockerfile
```

---

## Local Setup (no Docker)

### 1. Get the dataset

Download from the UCI ML Repository and unzip:

```
https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption
```

Place `household_power_consumption.txt` inside the `data/` folder.

### 2. Create a virtual environment

```bash
python -m venv .venv
# macOS / Linux
source .venv/bin/activate
# Windows
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r server/requirements.txt
```

### 4. Run the app

```bash
cd server
python app.py
```

Open http://localhost:8050. First startup takes ~20–30 s while the model trains.

---

## Docker Setup

### Prerequisites

- [Docker Desktop](https://www.docker.com/products/docker-desktop/) (includes Compose)
- The dataset file at `data/household_power_consumption.txt`

### 1. Copy the environment file

```bash
cp .env.example .env
```

Edit `.env` if you want a different port (default is **8080**).

### 2. Build and start

```bash
docker-compose up --build
```

Open http://localhost:8080.

What happens on first `up`:

1. Docker builds two images — the Python server and the nginx proxy.
2. The `server` container loads the 2M-row CSV and trains the model (~30 s).
3. Once the `server` healthcheck passes, the `client` nginx container starts.
4. nginx proxies all traffic from port 8080 to the Dash app on port 8050.

### 3. Run in the background

```bash
docker-compose up --build -d
docker-compose logs -f          # tail logs
docker-compose down             # stop everything
```

### Environment variables

Defined in `.env` (copy from `.env.example`):

| Variable | Default | Purpose |
|---|---|---|
| `APP_PORT` | `8080` | Host port nginx listens on |
| `DASH_DEBUG` | `false` | Enable Dash dev tools and hot-reload |
| `WORKERS` | `1` | Gunicorn worker count (keep at 1 — see note below) |

> **Memory note:** gunicorn uses `--preload`, which loads the dataset and model
> once in the master process before forking workers. Each additional worker still
> copies the ~700 MB dataset via copy-on-write. Keep `WORKERS=1` unless your
> machine has plenty of RAM.

### Rebuilding after code changes

```bash
# rebuild only the changed service
docker-compose build server
docker-compose up -d
```

---

## Deployment (Render)

Render can host this as a single Python web service pointing at the `server/`
subdirectory. The `render.yaml` in the repo root handles all configuration.

### Steps

1. Push this repo to GitHub or GitLab.
2. Log in to [render.com](https://render.com) → **New → Web Service**.
3. Connect your repository — Render detects `render.yaml` automatically.
4. Upload the dataset:
   - Create a **Render Disk** (Storage → Disks) mounted at `/data`.
   - Open the Render shell and run:
     ```bash
     curl -L -o /data/household_power_consumption.txt \
       "<direct-download-url>"
     ```
   - Or `scp` the file up if you have SSH access configured.
5. Click **Deploy**.

> Use the **Standard plan** (1 GB RAM). The free tier's 512 MB is not enough
> to load the full dataset.

---

## How Isolation Forest works

Imagine a jar of marbles. Most are clustered in the middle; a few sit off in the
corners. If you draw random dividing lines, the corner marbles get isolated in
very few cuts — there is a lot of empty space around them. The central ones take
many more cuts before they are separated from their neighbours.

That is all Isolation Forest does. It builds many random decision trees and
measures how quickly each data point gets separated. A short path = easy to
isolate = unusual. Points that are consistently isolated quickly across all trees
get labelled as anomalies.

### Why it suits power-grid data

| Fault type | What you see | Why IF catches it |
|---|---|---|
| **Voltage sag** | Voltage drops while current spikes | Both features move together, pulling the point to the edge of the normal cluster |
| **Load spike** | Active power jumps sharply | Shoots to the far tail of the training distribution |
| **Reactive power surge** | Reactive power rises without matching active-power increase | Unusual ratio between the two features |
| **Meter dropout** | Readings near zero for several hours | Near-zero active power with non-zero voltage is very rare in training data |

The `contamination=0.02` setting tells the model to expect roughly 2 % of hours
to be anomalous. Raise it to surface more events; lower it to keep only the
clearest outliers.
