# 🌊 Coastal Erosion Digital Twin.

**ESA Copernicus pipeline for shoreline change detection and forecasting on the West African coast**

| | |
|---|---|
| **Author** | Samuel Appiah Kubi |
| **Programme** | Copernicus Master's in Digital Earth (Erasmus Mundus) |
| **Institution** | Paris Lodron University Salzburg (PLUS) |
| **Study area** | Ghana (Keta, Fuvemeh, Komenda) · Grand-Bassam (Côte d'Ivoire) |
| **Period** | 2015 – 2024 |
| **Target** | IoU > 0.75, F1 > 0.82 (spatial CV) · Forecast MAE < 8 m (3-month) |

---

## Overview

This repository implements a complete Earth Observation pipeline for monitoring and forecasting coastal erosion along the West African coastline. It fuses multi-source Copernicus and ESA data through a Swin-UNETR deep learning segmentation model, extracts shoreline positions via transect analysis, and forecasts future shoreline positions using a Bayesian LSTM with quantified uncertainty.

```
Sentinel-1/2 + Landsat + ERA5 + GESLA + CHIRPS + NASADEM
        │
        ▼
   Preprocessing (cloud mask, speckle filter, coregistration)
        │
        ▼
   Feature Stack (12 channels: NDWI, MNDWI, NDVI, SAVI,
                  VV, VH, SAR texture, wave height, tide, wind)
        │
        ▼
   Swin-UNETR Segmentation  ──→  Shoreline Extraction
        │                               │
        ▼                               ▼
   Spatial Block CV               Transect Analysis
   Temporal Hold-out              LRR / EPR / WLR Rates
        │                               │
        ▼                               ▼
   Validation Report           Kalman Smoother
                                        │
                                        ▼
                               Bayesian LSTM Forecast
                               (3 / 6 / 12 month horizon)
                                        │
                                        ▼
                           COG + GeoJSON + STAC + Dashboard
```

---

## Installation

### Prerequisites

- Python 3.10+
- GDAL ≥ 3.4
- CUDA 11.8+ (for GPU training — CPU works but is slow)

### Local setup

```bash
git clone https://github.com/your-repo/coastal_erosion_digital_twin.git
cd coastal_erosion_digital_twin

# Create virtual environment
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# Install GDAL (match system version)
pip install "GDAL==$(gdal-config --version)" --no-build-isolation

# Install all dependencies
pip install -r requirements.txt
```

### Docker (recommended for reproducibility)

```bash
docker build -t coastal-erosion:latest .

# Run with GPU
docker run --gpus all \
  -v $(pwd)/data:/workspace/data \
  -v ~/.cdsapirc:/root/.cdsapirc:ro \
  coastal-erosion:latest python main.py --steps all
```

---

## Configuration

All parameters are defined in `config.yaml`. Key sections:

```yaml
project:
  name: "Coastal Erosion Digital Twin"
  author: "Samuel Appiah Kubi"

study_area:
  crs: "EPSG:32630"       # UTM Zone 30N
  resolution_m: 10
  sites:
    - name: keta
      lat: 5.905
      lon: 0.970
      bbox: [0.80, 5.75, 1.10, 6.10]
    - name: grand_bassam
      lat: 5.200
      lon: -3.740
      bbox: [-3.90, 5.10, -3.60, 5.35]

temporal:
  start_date: "2015-01-01"
  end_date:   "2024-12-31"

model:
  embed_dim: 96
  depths: [2, 2, 6, 2]
  num_heads: [3, 6, 12, 24]
  window_size: 7
```

### API credentials

Copy and configure:

```bash
cp credentials.example.yaml credentials.yaml
```

Required credentials:

| Service | Purpose | How to obtain |
|---|---|---|
| Copernicus Hub | Sentinel-1/2 | [scihub.copernicus.eu](https://scihub.copernicus.eu) |
| CDS API | ERA5 | [cds.climate.copernicus.eu](https://cds.climate.copernicus.eu) |
| USGS EarthExplorer | Landsat | [ers.cr.usgs.gov](https://ers.cr.usgs.gov) |
| GESLA | Tide gauge | [gesla.org](https://gesla.org) |

---

## Pipeline Steps

Run any combination of steps:

```bash
# Full pipeline
python main.py --steps all

# Individual steps
python main.py --steps download
python main.py --steps preprocess
python main.py --steps features
python main.py --steps labels
python main.py --steps train
python main.py --steps infer
python main.py --steps erosion
python main.py --steps forecast
python main.py --steps validate
python main.py --steps export
python main.py --steps dashboard

# Filter to one site
python main.py --steps infer erosion forecast --site keta

# Skip sub-components
python main.py --steps download --skip era5 gesla

# Dry run (print steps without executing)
python main.py --steps all --dry-run
```

---

## Data Sources

| Source | Sensor | Variables | Resolution | Access |
|--------|--------|-----------|------------|--------|
| ESA Copernicus | Sentinel-1 GRD | VV, VH backscatter | 10 m | Open |
| ESA Copernicus | Sentinel-2 L2A | B2–B12, cloud mask | 10–20 m | Open |
| USGS | Landsat 8/9 OLI L2 | SR bands, QA | 30 m | Open |
| ECMWF | ERA5 | SWH, MWD, u10, v10 | 0.25° | CDS API |
| GESLA-3 | Tide gauges | Sea level | Station | Open |
| UCSB | CHIRPS | Precipitation | 0.05° | Open |
| NASA | NASADEM | Elevation | 30 m | Open |

---

## Model Architecture

### Swin-UNETR (Segmentation)

- **Input:** 12-channel feature stack (256 × 256 chips, 10 m/px)
- **Backbone:** Shifted Window Transformer encoder (`embed_dim=96`, `depths=[2,2,6,2]`)
- **Decoder:** ConvTranspose2d upsampling blocks with skip connections
- **Output:** 2-channel logits → water/land probability map
- **Loss:** Combined (Focal 0.4 + Dice 0.3 + Boundary 0.3)

### Bayesian LSTM (Forecast)

- **Input:** Smoothed shoreline position timeseries (monthly)
- **Architecture:** 2-layer LSTM with MC Dropout (p=0.2)
- **Covariates:** Wave height, tide level, ENSO index
- **Output:** Mean + epistemic/aleatoric uncertainty at 3, 6, 12-month horizons
- **Uncertainty:** 30-sample Monte Carlo Dropout

---

## Validation

| Metric | Target | Method |
|--------|--------|--------|
| IoU | > 0.75 | 5-fold spatial block CV |
| F1 | > 0.82 | 5-fold spatial block CV |
| Forecast MAE | < 8 m | Temporal hold-out 2023–2024 |

Spatial block cross-validation uses 2 km × 2 km blocks with 200 m buffers to prevent spatial leakage. The temporal hold-out reserves 2023–2024 imagery for testing.

```bash
# Run validation only
python main.py --steps validate

# Check the report
cat data/outputs/validation/validation_report.md
```

---

## Outputs

| Output | Format | Location |
|--------|--------|----------|
| Shoreline probability maps | Cloud-Optimised GeoTIFF | `data/outputs/cogs/` |
| Extracted shorelines | GeoJSON | `data/outputs/geojson/` |
| Erosion rates (LRR/EPR/WLR) | CSV + GeoJSON | `data/outputs/erosion_rates/` |
| Shoreline forecasts | CSV | `data/outputs/forecasts/` |
| STAC catalogue | JSON | `data/outputs/stac/` |
| Interactive dashboard | HTML | `data/outputs/dashboard/` |
| Validation report | Markdown + PNG | `data/outputs/validation/` |

---

## Notebooks

| Notebook | Description |
|----------|-------------|
| `01_explore_sentinel.ipynb` | Explore Sentinel-1/2 scenes, NDWI, SAR backscatter |
| `02_generate_labels.ipynb` | Generate and QC training labels, QGIS export |
| `03_visualize_erosion.ipynb` | Timeseries, erosion maps, forecasts, hotspots |

```bash
cd notebooks
jupyter lab
```

---

## Testing

```bash
# All tests
pytest tests/ -v

# Specific modules
pytest tests/test_model.py -v
pytest tests/test_erosion.py -v
pytest tests/test_features.py -v
```

---

## Project Structure

```
coastal_erosion_digital_twin/
├── config.yaml                  # All parameters
├── requirements.txt
├── Dockerfile
├── main.py                      # CLI orchestrator
├── scripts/
│   ├── utils.py                 # Shared utilities
│   ├── downloaders/             # Sentinel-1/2, Landsat, ERA5, GESLA, CHIRPS, UAV
│   ├── preprocess/              # Cloud mask, speckle filter, coregistration, composites
│   ├── features/                # Spectral, SAR texture, hydrodynamic, morphometric
│   ├── models/                  # Swin-UNETR, losses, metrics
│   ├── train/                   # Trainer, spatial CV, temporal CV
│   ├── dataset/                 # CoastalDataset, samplers
│   ├── labels/                  # NDWI auto-labelling, QGIS export/import
│   ├── inference/               # Sliding window, blend/TTA, shoreline extraction
│   ├── erosion/                 # Transects, LRR/EPR/WLR, Kalman smoother
│   ├── forecast/                # Bayesian LSTM, uncertainty decomposition
│   ├── export/                  # COG, GeoJSON, CSV, STAC
│   ├── dashboard/               # Folium + Plotly HTML dashboard
│   └── validation/              # Metrics, plots, Markdown report
├── notebooks/
│   ├── 01_explore_sentinel.ipynb
│   ├── 02_generate_labels.ipynb
│   └── 03_visualize_erosion.ipynb
└── tests/
    ├── test_downloaders.py
    ├── test_preprocess.py
    ├── test_features.py
    ├── test_model.py
    └── test_erosion.py
```

---

## Citation

If you use this pipeline in your research, please cite:

```bibtex
@mastersthesis{appiah_kubi_2024,
  author    = {Appiah Kubi, Samuel},
  title     = {Coastal Erosion Digital Twin: {ESA} {Copernicus} Pipeline
               for Shoreline Change Detection and Forecasting on the West
               African Coast},
  school    = {Paris Lodron University Salzburg},
  year      = {2024},
  programme = {Copernicus Master's in Digital Earth (Erasmus Mundus)},
}
```

---

## Data Acknowledgements

- Copernicus Sentinel data processed by ESA
- ERA5 data from ECMWF via Copernicus Climate Data Store
- GESLA-3 tide gauge data
- CHIRPS precipitation data from UCSB Climate Hazards Group
- NASADEM from NASA/USGS

---

## Licence

MIT © Samuel Appiah Kubi, 2024
