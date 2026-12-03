# -*- coding: utf-8 -*-
"""
TerraTrace - EPSG:5253 Vector Layer Builder, Cartographic Styler, GeoPackage Exporter,
and Academic Methodology HTML Report Generator.
"""

import html
import os
from datetime import datetime
from typing import List, Optional, Tuple

from qgis.PyQt.QtGui import QColor
from qgis.core import (
    QgsCoordinateReferenceSystem,
    QgsCoordinateTransformContext,
    QgsFeature,
    QgsFillSymbol,
    QgsGeometry,
    QgsProject,
    QgsSingleSymbolRenderer,
    QgsVectorFileWriter,
    QgsVectorLayer,
)

from .extraction_engine import (
    MANDATORY_CRS_AUTHID,
    ExtractedFeatureRecord,
    ExtractionParameters,
    ExtractionSynthesisResult,
)
from .qt_compat import make_field


def build_buildings_vector_layer(
    records: List[ExtractedFeatureRecord],
    layer_name: str = "TerraTrace Buildings (EPSG:5253)",
) -> QgsVectorLayer:
    """Create a styled EPSG:5253 memory QgsVectorLayer for extracted building footprints."""
    lyr = QgsVectorLayer(f"Polygon?crs={MANDATORY_CRS_AUTHID}", layer_name, "memory")
    pr = lyr.dataProvider()
    fields = [
        make_field("bldg_id", "int"),
        make_field("class", "str", 24),
        make_field("area_m2", "double", 14, 2),
        make_field("perim_m", "double", 14, 2),
        make_field("rect_idx", "double", 8, 4),
        make_field("compact", "double", 8, 4),
        make_field("angle_deg", "double", 8, 2),
        make_field("mbi_score", "double", 8, 4),
        make_field("confidence", "double", 8, 3),
        make_field("crs", "str", 16),
    ]
    pr.addAttributes(fields)
    lyr.updateFields()

    feats: List[QgsFeature] = []
    for r in records:
        f = QgsFeature(lyr.fields())
        f.setGeometry(r.geometry_5253)
        f.setAttributes([
            int(r.feature_id),
            "building",
            float(r.area_m2),
            float(r.perimeter_m),
            float(r.rectangularity),
            float(r.compactness),
            float(r.orientation_deg),
            float(r.spectral_score),
            float(r.confidence),
            MANDATORY_CRS_AUTHID,
        ])
        feats.append(f)
    if feats:
        pr.addFeatures(feats)
    lyr.updateExtents()

    # Crisp compact terracotta fill + deep brick hairline miter stroke
    sym = QgsFillSymbol.createSimple({
        "color": "218,85,62,118",
        "outline_color": "152,32,18,245",
        "outline_width": "0.46",
        "outline_width_unit": "MM",
        "joinstyle": "miter",
    })
    lyr.setRenderer(QgsSingleSymbolRenderer(sym))
    return lyr


def build_trees_vector_layer(
    records: List[ExtractedFeatureRecord],
    layer_name: str = "TerraTrace Tree Crowns (EPSG:5253)",
) -> QgsVectorLayer:
    """Create a styled EPSG:5253 memory QgsVectorLayer for delineated individual tree crowns."""
    lyr = QgsVectorLayer(f"Polygon?crs={MANDATORY_CRS_AUTHID}", layer_name, "memory")
    pr = lyr.dataProvider()
    fields = [
        make_field("tree_id", "int"),
        make_field("class", "str", 24),
        make_field("area_m2", "double", 14, 2),
        make_field("diam_m", "double", 10, 2),
        make_field("perim_m", "double", 14, 2),
        make_field("circular", "double", 8, 4),
        make_field("veg_index", "double", 8, 4),
        make_field("confidence", "double", 8, 3),
        make_field("crs", "str", 16),
    ]
    pr.addAttributes(fields)
    lyr.updateFields()

    feats: List[QgsFeature] = []
    for r in records:
        f = QgsFeature(lyr.fields())
        f.setGeometry(r.geometry_5253)
        f.setAttributes([
            int(r.feature_id),
            "tree_crown",
            float(r.area_m2),
            float(r.crown_diam_m),
            float(r.perimeter_m),
            float(r.compactness),
            float(r.spectral_score),
            float(r.confidence),
            MANDATORY_CRS_AUTHID,
        ])
        feats.append(f)
    if feats:
        pr.addFeatures(feats)
    lyr.updateExtents()

    # Botanical canopy green fill + deep forest contour
    sym = QgsFillSymbol.createSimple({
        "color": "21,128,61,115",
        "outline_color": "15,82,40,235",
        "outline_width": "0.38",
        "outline_width_unit": "MM",
    })
    lyr.setRenderer(QgsSingleSymbolRenderer(sym))
    return lyr


def build_aoi_synthesis_layer(
    aoi_geom_5253: QgsGeometry,
    result: ExtractionSynthesisResult,
    layer_name: str = "TerraTrace Study Area Synthesis (EPSG:5253)",
) -> QgsVectorLayer:
    """Create the urban synthesis boundary layer storing TAKS & canopy balance metrics."""
    lyr = QgsVectorLayer(f"Polygon?crs={MANDATORY_CRS_AUTHID}", layer_name, "memory")
    pr = lyr.dataProvider()
    pr.addAttributes([
        make_field("aoi_m2", "double", 16, 2),
        make_field("bldg_cnt", "int"),
        make_field("bldg_m2", "double", 16, 2),
        make_field("taks_bcr", "double", 8, 4),
        make_field("tree_cnt", "int"),
        make_field("canopy_m2", "double", 16, 2),
        make_field("canopy_rat", "double", 8, 4),
        make_field("grn_bldg", "double", 8, 4),
        make_field("open_rat", "double", 8, 4),
        make_field("crs", "str", 16),
    ])
    lyr.updateFields()

    f = QgsFeature(lyr.fields())
    f.setGeometry(aoi_geom_5253)
    f.setAttributes([
        float(result.aoi_area_m2),
        len(result.buildings),
        float(result.built_area_m2),
        float(result.bcr_taks),
        len(result.trees),
        float(result.canopy_area_m2),
        float(result.canopy_ratio),
        float(result.green_to_built_ratio),
        float(result.open_pervious_ratio),
        MANDATORY_CRS_AUTHID,
    ])
    pr.addFeatures([f])
    lyr.updateExtents()

    sym = QgsFillSymbol.createSimple({
        "color": "26,75,224,18",
        "outline_color": "26,75,224,230",
        "outline_width": "0.55",
        "outline_style": "dash",
        "outline_width_unit": "MM",
    })
    lyr.setRenderer(QgsSingleSymbolRenderer(sym))
    return lyr


def save_layers_to_geopackage(
    gpkg_path: str,
    layers_with_table_names: List[Tuple[QgsVectorLayer, str]],
) -> List[str]:
    """Write EPSG:5253 vector layers into a single multi-table GeoPackage (.gpkg)."""
    os.makedirs(os.path.dirname(os.path.abspath(gpkg_path)), exist_ok=True)
    ctx = QgsProject.instance().transformContext() if QgsProject.instance() else QgsCoordinateTransformContext()
    written: List[str] = []

    for idx, (lyr, table_name) in enumerate(layers_with_table_names):
        opts = QgsVectorFileWriter.SaveVectorOptions()
        opts.driverName = "GPKG"
        opts.fileEncoding = "UTF-8"
        opts.layerName = table_name
        if idx > 0 and os.path.exists(gpkg_path):
            opts.actionOnExistingFile = QgsVectorFileWriter.ActionOnExistingFile.CreateOrOverwriteLayer
        else:
            opts.actionOnExistingFile = QgsVectorFileWriter.ActionOnExistingFile.CreateOrOverwriteFile

        res = QgsVectorFileWriter.writeAsVectorFormatV3(lyr, gpkg_path, ctx, opts)
        err_code = res[0] if isinstance(res, tuple) else res
        if err_code == QgsVectorFileWriter.WriterError.NoError:
            written.append(table_name)
    return written


def export_html_synthesis_report(
    out_html_path: str,
    result: ExtractionSynthesisResult,
    params: ExtractionParameters,
    raster_name: str = "Satellite Layer",
) -> str:
    """Export a clean taste-system styled HTML urban synthesis & DOI report."""
    ts = datetime.now().strftime("%Y-%m-%d %H:%M")
    safe_raster = html.escape(raster_name)
    veg_mode = "4-Band True NDVI (Tucker, 1979)" if result.used_nir else "RGB ExG + VARI Fusion (Woebbecke 1995; Gitelson 2002)"

    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>TerraTrace Synthesis Report · EPSG:5253</title>
<style>
  body {{ font-family: "Geist", "Segoe UI", system-ui, sans-serif; color: #111111; background: #ffffff; margin: 0; padding: 48px 64px; line-height: 1.55; }}
  .wrap {{ max-width: 920px; margin: 0 auto; }}
  h1 {{ font-size: 28px; font-weight: 600; letter-spacing: -0.03em; margin: 0 0 6px; }}
  .meta {{ color: #6b6b6b; font-size: 14px; margin-bottom: 32px; padding-bottom: 16px; border-bottom: 1px solid #e2e2e2; }}
  .grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; margin-bottom: 32px; }}
  .card {{ background: #f4f4f4; border: 1px solid #e2e2e2; border-radius: 6px; padding: 16px 20px; }}
  .card-lbl {{ font-size: 13px; color: #6b6b6b; font-weight: 500; }}
  .card-val {{ font-size: 24px; font-weight: 600; margin-top: 4px; font-variant-numeric: tabular-nums; }}
  h2 {{ font-size: 18px; font-weight: 600; margin: 28px 0 12px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 14px; }}
  th, td {{ text-align: left; padding: 10px 8px; border-bottom: 1px solid #e2e2e2; }}
  th {{ color: #6b6b6b; font-weight: 500; }}
  .doi {{ font-family: ui-monospace, Consolas, monospace; font-size: 12px; color: #1a4be0; text-decoration: none; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>TerraTrace · Urban Building &amp; Canopy Synthesis Report</h1>
  <div class="meta">Generated {ts} · Source: <strong>{safe_raster}</strong> · Mandatory CRS: <strong>{MANDATORY_CRS_AUTHID} (TUREF / TM30)</strong> · GSD: {result.sampled_gsd_m:.2f} m/px</div>

  <div class="grid">
    <div class="card"><div class="card-lbl">Study area</div><div class="card-val">{result.aoi_area_m2:,.1f} m²</div></div>
    <div class="card"><div class="card-lbl">Extracted buildings</div><div class="card-val">{len(result.buildings)} ({result.built_area_m2:,.1f} m²)</div></div>
    <div class="card"><div class="card-lbl">Delineated tree crowns</div><div class="card-val">{len(result.trees)} ({result.canopy_area_m2:,.1f} m²)</div></div>
    <div class="card"><div class="card-lbl">Building coverage (TAKS)</div><div class="card-val">{result.bcr_taks * 100.0:.2f}%</div></div>
    <div class="card"><div class="card-lbl">Tree canopy coverage</div><div class="card-val">{result.canopy_ratio * 100.0:.2f}%</div></div>
    <div class="card"><div class="card-lbl">Green-to-built balance</div><div class="card-val">{result.green_to_built_ratio:.2f}×</div></div>
  </div>

  <h2>Auditable Parameter Record (Rule 5 — Researcher Control)</h2>
  <table>
    <tr><th>Parameter</th><th>Configured Value</th></tr>
    <tr><td>Building detection engine &amp; shape mode</td><td>{html.escape(getattr(result, "used_ai_engine", params.engine_mode))} · {html.escape(params.footprint_mode)}</td></tr>
    <tr><td>Radiometric profile &amp; vegetation channel</td><td>{html.escape(params.profile_mode)} · {veg_mode}</td></tr>
    <tr><td>Building sensitivity &amp; area bounds</td><td>{params.roof_sensitivity:.2f} · [{params.min_bldg_area_m2:.1f} m², {params.max_bldg_area_m2:,.1f} m²] · Orthogonalize={params.orthogonalize}</td></tr>
    <tr><td>Canopy sensitivity, min crown &amp; watershed spacing</td><td>{params.veg_sensitivity:.2f} · ≥ {params.min_crown_area_m2:.1f} m² · {params.crown_spacing_m:.1f} m apex spacing</td></tr>
  </table>

  <h2>Verified Peer-Reviewed References (Rule 2 — Crossref Verified DOIs)</h2>
  <table>
    <tr><th>Citation</th><th>DOI</th></tr>
    <tr><td>Xiao et al. (2018) — Unified Perceptual Parsing (UPerNet)</td><td><a class="doi" href="https://doi.org/10.1007/978-3-030-01228-1_26">10.1007/978-3-030-01228-1_26</a></td></tr>
    <tr><td>Ronneberger, Fischer &amp; Brox (2015) — U-Net Convolutional Segmentation</td><td><a class="doi" href="https://doi.org/10.1007/978-3-319-24574-4_28">10.1007/978-3-319-24574-4_28</a></td></tr>
    <tr><td>Huang &amp; Zhang (2011) — Multiscale Morphological Building Index (MBI)</td><td><a class="doi" href="https://doi.org/10.14358/PERS.77.7.721">10.14358/PERS.77.7.721</a></td></tr>
    <tr><td>Blaschke (2010) — Object-Based Image Analysis (OBIA) for Remote Sensing</td><td><a class="doi" href="https://doi.org/10.1016/j.isprsjprs.2009.06.004">10.1016/j.isprsjprs.2009.06.004</a></td></tr>
    <tr><td>Vincent &amp; Soille (1991) — Immersion Watershed Segmentation</td><td><a class="doi" href="https://doi.org/10.1109/34.87344">10.1109/34.87344</a></td></tr>
    <tr><td>Otsu (1979) — Optimal Histogram Variance Thresholding</td><td><a class="doi" href="https://doi.org/10.1109/TSMC.1979.4310076">10.1109/TSMC.1979.4310076</a></td></tr>
    <tr><td>Gitelson et al. (2002) — Visible Atmospherically Resistant Index (VARI)</td><td><a class="doi" href="https://doi.org/10.1016/S0034-4257(01)00289-9">10.1016/S0034-4257(01)00289-9</a></td></tr>
    <tr><td>Woebbecke et al. (1995) — Excess Green Chromatic Index (ExG)</td><td><a class="doi" href="https://doi.org/10.13031/2013.27838">10.13031/2013.27838</a></td></tr>
    <tr><td>Tucker (1979) — Red &amp; Near-Infrared Linear Combinations (NDVI)</td><td><a class="doi" href="https://doi.org/10.1016/0034-4257(79)90013-0">10.1016/0034-4257(79)90013-0</a></td></tr>
    <tr><td>Douglas &amp; Peucker (1973) — Vector Boundary Generalization</td><td><a class="doi" href="https://doi.org/10.3138/FM57-6770-U75U-7727">10.3138/FM57-6770-U75U-7727</a></td></tr>
  </table>
</div>
</body>
</html>
"""
    os.makedirs(os.path.dirname(os.path.abspath(out_html_path)), exist_ok=True)
    with open(out_html_path, "w", encoding="utf-8") as fp:
        fp.write(doc)
    return out_html_path
