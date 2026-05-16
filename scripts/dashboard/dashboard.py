"""
dashboard.py — Interactive Folium + Plotly dashboard for coastal erosion monitoring.

Generates a self-contained HTML dashboard with:
  - Folium map with shoreline overlays, erosion rate choropleth, probability rasters
  - Plotly time-series charts (position change, forecast with uncertainty bands)
  - Summary statistics table per site

Author  : Samuel Appiah Kubi
Project : Coastal Erosion Digital Twin
License : MIT
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_geojson(path: Path) -> Optional[Dict]:
    """Load a GeoJSON file; return None on error."""
    try:
        with open(path) as f:
            return json.load(f)
    except Exception as exc:
        logger.warning("Could not load GeoJSON %s: %s", path, exc)
        return None


def _load_csv(path: Path) -> Optional[pd.DataFrame]:
    """Load a CSV file; return None on error."""
    try:
        return pd.read_csv(path)
    except Exception as exc:
        logger.warning("Could not load CSV %s: %s", path, exc)
        return None


# ---------------------------------------------------------------------------
# Plotly chart builders
# ---------------------------------------------------------------------------

def _build_position_chart(ts_df: pd.DataFrame, site: str) -> str:
    """
    Build a Plotly time-series chart (shoreline position change) as an HTML div.

    Parameters
    ----------
    ts_df : DataFrame with columns [date, position_m, transect_id]
    site  : site name for title
    """
    try:
        import plotly.graph_objects as go
        from plotly.offline import plot as plotly_plot

        fig = go.Figure()

        for tid, grp in ts_df.groupby("transect_id"):
            grp = grp.sort_values("date")
            fig.add_trace(go.Scatter(
                x=grp["date"],
                y=grp["position_m"],
                mode="lines+markers",
                name=f"Transect {tid}",
                line=dict(width=1),
                marker=dict(size=4),
                opacity=0.7,
            ))

        fig.update_layout(
            title=f"Shoreline Position Change — {site}",
            xaxis_title="Date",
            yaxis_title="Position (m from baseline)",
            template="plotly_white",
            height=350,
            margin=dict(l=40, r=20, t=50, b=40),
            legend=dict(orientation="h", y=-0.2),
        )

        return plotly_plot(fig, output_type="div", include_plotlyjs=False)
    except ImportError:
        logger.warning("plotly not installed — skipping position chart")
        return "<p>Install plotly for interactive charts.</p>"


def _build_forecast_chart(forecast_df: pd.DataFrame, site: str) -> str:
    """
    Build a Plotly forecast chart with uncertainty bands.

    Parameters
    ----------
    forecast_df : DataFrame with columns [date, mean_m, p5_m, p95_m, horizon_months]
    site        : site name
    """
    try:
        import plotly.graph_objects as go
        from plotly.offline import plot as plotly_plot

        fig = go.Figure()

        for h, grp in forecast_df.groupby("horizon_months"):
            grp = grp.sort_values("date")
            # Uncertainty band
            fig.add_trace(go.Scatter(
                x=pd.concat([grp["date"], grp["date"].iloc[::-1]]),
                y=pd.concat([grp["p95_m"], grp["p5_m"].iloc[::-1]]),
                fill="toself",
                fillcolor=f"rgba(0,100,255,{0.1 + 0.05*h})",
                line=dict(color="rgba(255,255,255,0)"),
                name=f"{h}-month 90% CI",
                showlegend=True,
            ))
            # Mean forecast
            fig.add_trace(go.Scatter(
                x=grp["date"],
                y=grp["mean_m"],
                mode="lines",
                name=f"{h}-month forecast",
                line=dict(width=2),
            ))

        fig.update_layout(
            title=f"Shoreline Forecast — {site}",
            xaxis_title="Date",
            yaxis_title="Predicted position (m)",
            template="plotly_white",
            height=350,
            margin=dict(l=40, r=20, t=50, b=40),
        )

        return plotly_plot(fig, output_type="div", include_plotlyjs=False)
    except ImportError:
        return "<p>Install plotly for interactive charts.</p>"


def _build_erosion_bar_chart(rates_df: pd.DataFrame, site: str) -> str:
    """Bar chart of erosion rates per transect."""
    try:
        import plotly.graph_objects as go
        from plotly.offline import plot as plotly_plot

        colors = [
            "red" if r < -1.0 else "orange" if r < 0 else "green"
            for r in rates_df["lrr_m_per_year"]
        ]

        fig = go.Figure(go.Bar(
            x=rates_df["transect_id"].astype(str),
            y=rates_df["lrr_m_per_year"],
            marker_color=colors,
            name="LRR (m/year)",
        ))

        fig.update_layout(
            title=f"Erosion Rates (LRR) — {site}",
            xaxis_title="Transect ID",
            yaxis_title="Rate (m/year)",
            template="plotly_white",
            height=300,
            margin=dict(l=40, r=20, t=50, b=40),
            shapes=[dict(type="line", x0=0, x1=1, xref="paper", y0=0, y1=0,
                         line=dict(color="black", width=1, dash="dash"))],
        )

        return plotly_plot(fig, output_type="div", include_plotlyjs=False)
    except ImportError:
        return "<p>Install plotly for interactive charts.</p>"


# ---------------------------------------------------------------------------
# Folium map builder
# ---------------------------------------------------------------------------

def _build_folium_map(
    outputs_dir: Path,
    cfg: Dict[str, Any],
) -> Any:
    """
    Build the main Folium map with all layers.

    Returns a folium.Map object.
    """
    try:
        import folium
        from folium.plugins import MiniMap, MousePosition, MeasureControl
    except ImportError as e:
        raise ImportError(
            "folium is required for the dashboard. "
            "Install it with: pip install folium"
        ) from e

    dash_cfg = cfg.get("dashboard", {})
    default_view = dash_cfg.get("default_view", {})
    center = [default_view.get("lat", 5.5), default_view.get("lon", -1.0)]
    zoom = default_view.get("zoom", 8)
    tile_provider = dash_cfg.get("tile_provider", "CartoDB Voyager")

    m = folium.Map(
        location=center,
        zoom_start=zoom,
        tiles=tile_provider,
        prefer_canvas=True,
    )

    # Plugins
    MiniMap(toggle_display=True).add_to(m)
    MousePosition().add_to(m)
    MeasureControl(position="bottomleft").add_to(m)

    # ── Study site markers ──────────────────────────────────────────────────
    sites_layer = folium.FeatureGroup(name="Study Sites", show=True)
    sites = cfg.get("study_area", {}).get("sites", [])
    for site in sites:
        folium.Marker(
            location=[site["lat"], site["lon"]],
            popup=folium.Popup(
                f"<b>{site['name']}</b><br>Priority: {site.get('priority','—')}",
                max_width=200,
            ),
            tooltip=site["name"],
            icon=folium.Icon(color="red", icon="info-sign"),
        ).add_to(sites_layer)
    sites_layer.add_to(m)

    # ── Shorelines GeoJSON ─────────────────────────────────────────────────
    shorelines_dir = outputs_dir / "shorelines"
    if shorelines_dir.exists():
        shore_layer = folium.FeatureGroup(name="Shorelines", show=True)
        for gj_path in sorted(shorelines_dir.glob("*.geojson"))[:24]:  # cap at 24 dates
            gj = _load_geojson(gj_path)
            if gj:
                date_str = gj_path.stem.replace("shoreline_", "")
                folium.GeoJson(
                    gj,
                    name=date_str,
                    style_function=lambda feat: {
                        "color": "#0066ff",
                        "weight": 2,
                        "opacity": 0.7,
                    },
                    tooltip=folium.GeoJsonTooltip(
                        fields=["date", "site"] if "date" in str(gj) else [],
                        aliases=["Date", "Site"],
                    ),
                ).add_to(shore_layer)
        shore_layer.add_to(m)

    # ── Erosion rates (transects choropleth) ───────────────────────────────
    transect_path = outputs_dir / "erosion_rates" / "transects_with_rates.geojson"
    if transect_path.exists():
        gj = _load_geojson(transect_path)
        if gj:
            erosion_layer = folium.FeatureGroup(name="Erosion Rates", show=True)

            def _style(feature):
                rate = feature["properties"].get("lrr_m_per_year", 0.0)
                if rate < -2.0:
                    color = "#d73027"
                elif rate < -1.0:
                    color = "#fc8d59"
                elif rate < 0:
                    color = "#fee090"
                elif rate < 1.0:
                    color = "#91bfdb"
                else:
                    color = "#4575b4"
                return {"color": color, "weight": 3, "opacity": 0.9}

            folium.GeoJson(
                gj,
                name="Erosion transects",
                style_function=_style,
                tooltip=folium.GeoJsonTooltip(
                    fields=["transect_id", "lrr_m_per_year", "classification"],
                    aliases=["Transect", "Rate (m/yr)", "Class"],
                    localize=True,
                ),
            ).add_to(erosion_layer)
            erosion_layer.add_to(m)

    # ── Probability map raster overlay (PNG thumbnail) ─────────────────────
    prob_dir = outputs_dir / "probability_maps"
    if prob_dir.exists():
        prob_files = sorted(prob_dir.glob("*.tif"))
        if prob_files:
            _add_raster_overlay(m, prob_files[-1], cfg)

    folium.LayerControl(collapsed=False).add_to(m)

    return m


def _add_raster_overlay(m: Any, tif_path: Path, cfg: Dict) -> None:
    """Convert latest probability GeoTIFF to PNG and add as ImageOverlay."""
    try:
        import rasterio
        from rasterio.warp import transform_bounds
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.cm as cm
        import io, base64

        with rasterio.open(tif_path) as src:
            data = src.read(1)
            bounds_native = src.bounds
            bounds_wgs84 = transform_bounds(src.crs, "EPSG:4326", *bounds_native)

        # Normalize and colour-map
        data = np.clip(data, 0, 1)
        rgba = cm.RdYlBu_r(data)
        rgba[..., 3] = np.where(data > 0.01, 0.6, 0.0)  # transparent nodata

        fig, ax = plt.subplots(figsize=(6, 6))
        ax.imshow(rgba, aspect="auto")
        ax.axis("off")

        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0, dpi=150)
        plt.close(fig)
        buf.seek(0)
        img_b64 = base64.b64encode(buf.read()).decode()

        import folium
        folium.raster_layers.ImageOverlay(
            image=f"data:image/png;base64,{img_b64}",
            bounds=[[bounds_wgs84[1], bounds_wgs84[0]],
                    [bounds_wgs84[3], bounds_wgs84[2]]],
            opacity=0.6,
            name=f"Prob Map ({tif_path.stem})",
            show=False,
        ).add_to(m)

    except Exception as exc:
        logger.warning("Could not add raster overlay: %s", exc)


# ---------------------------------------------------------------------------
# Summary statistics table
# ---------------------------------------------------------------------------

def _build_summary_table(rates_df: pd.DataFrame) -> str:
    """Build an HTML summary statistics table."""
    if rates_df is None or rates_df.empty:
        return "<p>No erosion rate data available.</p>"

    cols = ["site", "n_transects", "mean_lrr", "min_lrr", "max_lrr",
            "eroding_pct", "accreting_pct"]
    available = [c for c in cols if c in rates_df.columns]

    summary_rows = []
    for site, grp in rates_df.groupby("site") if "site" in rates_df.columns else [("All", rates_df)]:
        n = len(grp)
        lrr = grp["lrr_m_per_year"] if "lrr_m_per_year" in grp.columns else pd.Series([0])
        eroding = (lrr < 0).sum()
        summary_rows.append({
            "Site": site,
            "Transects": n,
            "Mean LRR (m/yr)": f"{lrr.mean():.2f}",
            "Min LRR (m/yr)": f"{lrr.min():.2f}",
            "Max LRR (m/yr)": f"{lrr.max():.2f}",
            "Eroding (%)": f"{100*eroding/n:.0f}%",
            "Accreting (%)": f"{100*(n-eroding)/n:.0f}%",
        })

    df_summary = pd.DataFrame(summary_rows)

    # Styled HTML table
    table_html = df_summary.to_html(
        index=False,
        classes="summary-table",
        border=0,
        justify="center",
    )
    return table_html


# ---------------------------------------------------------------------------
# Full dashboard assembler
# ---------------------------------------------------------------------------

def build_dashboard(
    outputs_dir: Path,
    cfg: Dict[str, Any],
    output_path: Optional[Path] = None,
) -> Path:
    """
    Build the full interactive dashboard and write to HTML.

    Parameters
    ----------
    outputs_dir : Path to data/outputs/
    cfg         : Parsed config.yaml dict
    output_path : Where to save; defaults to outputs_dir/dashboard/coastal_erosion_dashboard.html

    Returns
    -------
    Path of the written HTML file.
    """
    if output_path is None:
        output_path = outputs_dir / "dashboard" / "coastal_erosion_dashboard.html"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    logger.info("Building Folium map …")
    folium_map = _build_folium_map(outputs_dir, cfg)
    map_html = folium_map._repr_html_()

    # Load data for charts
    ts_csv = outputs_dir / "erosion_rates" / "shoreline_timeseries.csv"
    ts_df = _load_csv(ts_csv)

    rates_csv = outputs_dir / "erosion_rates" / "erosion_rates.csv"
    rates_df = _load_csv(rates_csv)

    forecast_csv = outputs_dir / "forecasts" / "forecasts.csv"
    forecast_df = _load_csv(forecast_csv)

    # Build charts per site
    sites = cfg.get("study_area", {}).get("sites", [{"name": "All Sites"}])
    charts_html = ""
    for site in sites:
        site_name = site["name"]
        charts_html += f'<h3 class="site-title">{site_name}</h3>\n<div class="charts-row">\n'

        if ts_df is not None and "site" in ts_df.columns:
            site_ts = ts_df[ts_df["site"] == site_name]
        else:
            site_ts = ts_df if ts_df is not None else pd.DataFrame()

        if not site_ts.empty:
            charts_html += '<div class="chart-col">' + _build_position_chart(site_ts, site_name) + "</div>\n"

        if rates_df is not None:
            site_rates = rates_df[rates_df["site"] == site_name] if "site" in rates_df.columns else rates_df
            if not site_rates.empty:
                charts_html += '<div class="chart-col">' + _build_erosion_bar_chart(site_rates, site_name) + "</div>\n"

        if forecast_df is not None:
            site_fc = forecast_df[forecast_df["site"] == site_name] if "site" in forecast_df.columns else forecast_df
            if not site_fc.empty:
                charts_html += '<div class="chart-col">' + _build_forecast_chart(site_fc, site_name) + "</div>\n"

        charts_html += "</div>\n"

    summary_table = _build_summary_table(rates_df)

    # Assemble HTML
    project_name = cfg.get("project", {}).get("name", "Coastal Erosion Digital Twin")
    author = cfg.get("project", {}).get("author", "Samuel Appiah Kubi")
    institution = cfg.get("project", {}).get("institution", "Paris Lodron University Salzburg")

    try:
        import plotly
        plotly_js = '<script src="https://cdn.plot.ly/plotly-latest.min.js"></script>'
    except ImportError:
        plotly_js = ""

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <title>{project_name}</title>
  {plotly_js}
  <style>
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{ font-family: 'Segoe UI', Arial, sans-serif; background: #f4f6f9; color: #222; }}
    header {{
      background: linear-gradient(135deg, #003580, #0070c0);
      color: white; padding: 1.2rem 2rem;
      display: flex; align-items: center; gap: 1rem;
    }}
    header h1 {{ font-size: 1.4rem; font-weight: 700; }}
    header p  {{ font-size: 0.85rem; opacity: 0.85; }}
    .badge {{
      background: rgba(255,255,255,0.2); border-radius: 4px;
      padding: 2px 8px; font-size: 0.75rem; margin-left: auto;
    }}
    .container {{ max-width: 1400px; margin: 0 auto; padding: 1.5rem; }}
    .section-title {{
      font-size: 1.1rem; font-weight: 700; color: #003580;
      border-left: 4px solid #0070c0; padding-left: 0.7rem;
      margin: 1.5rem 0 0.8rem;
    }}
    #map-container {{ width: 100%; height: 550px; border-radius: 8px;
      overflow: hidden; box-shadow: 0 2px 12px rgba(0,0,0,0.15); }}
    .charts-row {{ display: flex; flex-wrap: wrap; gap: 1rem; margin-bottom: 1rem; }}
    .chart-col {{ flex: 1; min-width: 320px; background: white;
      border-radius: 8px; padding: 0.5rem;
      box-shadow: 0 1px 6px rgba(0,0,0,0.1); }}
    .site-title {{ margin: 1.2rem 0 0.5rem; font-size: 1rem; color: #444; }}
    .summary-table {{ width: 100%; border-collapse: collapse; font-size: 0.88rem; }}
    .summary-table th {{
      background: #003580; color: white; padding: 8px 12px; text-align: left;
    }}
    .summary-table td {{ padding: 7px 12px; border-bottom: 1px solid #e0e0e0; }}
    .summary-table tr:hover {{ background: #f0f4ff; }}
    table-wrapper {{ background: white; border-radius: 8px; padding: 1rem;
      box-shadow: 0 1px 6px rgba(0,0,0,0.1); overflow-x: auto; }}
    .legend {{
      display: flex; flex-wrap: wrap; gap: 0.7rem; align-items: center;
      background: white; border-radius: 8px; padding: 0.8rem 1rem;
      box-shadow: 0 1px 6px rgba(0,0,0,0.1); margin-bottom: 1rem; font-size: 0.82rem;
    }}
    .legend-item {{ display: flex; align-items: center; gap: 5px; }}
    .legend-swatch {{ width: 18px; height: 10px; border-radius: 2px; }}
    footer {{
      text-align: center; padding: 1.2rem; color: #888; font-size: 0.8rem;
      border-top: 1px solid #ddd; margin-top: 2rem;
    }}
  </style>
</head>
<body>
<header>
  <div>
    <h1>🌊 {project_name}</h1>
    <p>{author} · {institution}</p>
  </div>
  <span class="badge">Copernicus Master's in Digital Earth</span>
</header>

<div class="container">

  <h2 class="section-title">📍 Coastal Monitoring Map</h2>
  <div class="legend">
    <b>Erosion Rate:</b>
    <div class="legend-item"><div class="legend-swatch" style="background:#d73027"></div> &lt; −2 m/yr (Severe)</div>
    <div class="legend-item"><div class="legend-swatch" style="background:#fc8d59"></div> −2 to −1 m/yr (High)</div>
    <div class="legend-item"><div class="legend-swatch" style="background:#fee090"></div> −1 to 0 m/yr (Moderate)</div>
    <div class="legend-item"><div class="legend-swatch" style="background:#91bfdb"></div> 0 to 1 m/yr (Stable)</div>
    <div class="legend-item"><div class="legend-swatch" style="background:#4575b4"></div> &gt; 1 m/yr (Accretion)</div>
  </div>
  <div id="map-container">{map_html}</div>

  <h2 class="section-title">📈 Shoreline Change Analysis</h2>
  {charts_html}

  <h2 class="section-title">📊 Site Summary Statistics</h2>
  <div class="table-wrapper">
    {summary_table}
  </div>

</div>

<footer>
  Coastal Erosion Digital Twin · {project_name} ·
  Data: ESA Copernicus (Sentinel-1/2), USGS Landsat, ERA5, GESLA, CHIRPS ·
  Model: Swin-UNETR + Bayesian LSTM
</footer>
</body>
</html>
"""

    output_path.write_text(html, encoding="utf-8")
    logger.info("Dashboard saved → %s", output_path)
    return output_path


# ---------------------------------------------------------------------------
# CLI entry
# ---------------------------------------------------------------------------

def main(config_path: str = "config.yaml") -> None:
    import yaml
    from scripts.utils import get_logger

    log = get_logger("dashboard")

    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    project_root = Path(config_path).parent
    outputs_dir = project_root / "data" / "outputs"

    out = build_dashboard(outputs_dir, cfg)
    log.info("Dashboard ready: %s", out)


if __name__ == "__main__":
    main()
