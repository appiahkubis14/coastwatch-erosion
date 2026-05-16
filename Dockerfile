# ─────────────────────────────────────────────────────────────────────────────
# Coastal Erosion Digital Twin — Docker Image
#
# Build:  docker build -t coastal-erosion:latest .
# Run:    docker run --gpus all -v $(pwd)/data:/workspace/data \
#                   -v ~/.cdsapirc:/root/.cdsapirc:ro \
#                   coastal-erosion:latest python main.py --steps all
# Shell:  docker run -it --gpus all coastal-erosion:latest /bin/bash
# ─────────────────────────────────────────────────────────────────────────────

# Base: NVIDIA CUDA + Ubuntu 22.04 (CUDA 11.8, cuDNN 8)
FROM nvidia/cuda:11.8.0-cudnn8-runtime-ubuntu22.04

LABEL maintainer="Samuel Appiah Kubi <samuel.appiah-kubi@stud.plus.ac.at>"
LABEL project="Coastal Erosion Digital Twin"
LABEL institution="Paris Lodron University Salzburg — Copernicus Master's in Digital Earth"

# ── System packages ─────────────────────────────────────────────────────────
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.10 \
        python3.10-dev \
        python3-pip \
        python3-venv \
        # GDAL
        gdal-bin \
        libgdal-dev \
        python3-gdal \
        # HDF5 / NetCDF (ERA5)
        libhdf5-dev \
        libnetcdf-dev \
        # Spatial libs
        libgeos-dev \
        libproj-dev \
        libspatialindex-dev \
        # Image processing
        libopencv-dev \
        # Build tools
        gcc \
        g++ \
        git \
        curl \
        wget \
        unzip \
        ca-certificates \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

# Use Python 3.10 as default
RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.10 10 \
    && update-alternatives --install /usr/bin/pip    pip    /usr/bin/pip3    10

# ── Python dependencies ──────────────────────────────────────────────────────
WORKDIR /workspace

# Copy requirements first for layer caching
COPY requirements.txt .

# Set GDAL version from system
ENV GDAL_VERSION=3.4.1
ENV CPLUS_INCLUDE_PATH=/usr/include/gdal
ENV C_INCLUDE_PATH=/usr/include/gdal

RUN pip install --upgrade pip setuptools wheel && \
    # Install GDAL Python bindings matching system GDAL
    pip install "GDAL==$(gdal-config --version)" --no-build-isolation && \
    pip install -r requirements.txt --no-cache-dir

# ── Copy project ─────────────────────────────────────────────────────────────
COPY . .

# Create data directories
RUN mkdir -p \
        data/raw/sentinel1 \
        data/raw/sentinel2 \
        data/raw/landsat \
        data/raw/era5 \
        data/raw/gesla \
        data/raw/chirps \
        data/raw/dem \
        data/processed \
        data/features \
        data/labels \
        data/outputs/probability_maps \
        data/outputs/shorelines \
        data/outputs/erosion_rates \
        data/outputs/forecasts \
        data/outputs/cogs \
        data/outputs/geojson \
        data/outputs/stac \
        data/outputs/dashboard \
        data/outputs/validation \
        data/outputs/models \
        logs

# ── Environment variables ────────────────────────────────────────────────────
# Override at runtime with --env or -e flags
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    OMP_NUM_THREADS=4 \
    GDAL_CACHEMAX=512 \
    GDAL_NUM_THREADS=4 \
    PYTHONPATH=/workspace

# CDS API credentials (mount at runtime)
# docker run -v ~/.cdsapirc:/root/.cdsapirc:ro ...
# Or set via environment:
# ENV CDSAPI_URL=https://cds.climate.copernicus.eu/api/v2
# ENV CDSAPI_KEY=<uid>:<key>

# USGS EarthExplorer credentials
# ENV USGS_USERNAME=...
# ENV USGS_PASSWORD=...

# Copernicus Open Access Hub
# ENV COPERNICUS_USER=...
# ENV COPERNICUS_PASS=...

# ── Health check ─────────────────────────────────────────────────────────────
HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    CMD python -c "import torch, rasterio, geopandas; print('OK')" || exit 1

# ── Default command ──────────────────────────────────────────────────────────
ENTRYPOINT ["python", "main.py"]
CMD ["--help"]
