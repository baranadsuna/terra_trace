# -*- coding: utf-8 -*-
"""
TerraTrace - 100% English UI String Registry.
"""

from typing import Dict

STRINGS: Dict[str, str] = {
    "dock_title": "TerraTrace · AI Satellite Extractor",
    "brand_sub": "EPSG:5253 · Deep Learning Building & Canopy Studio",
    "tab_extract": "Workspace",
    "tab_rules": "Parameters",
    "tab_results": "Telemetry",
    "sec_source": "1 · Imagery & study area",
    "lbl_raster": "Satellite / orthophoto layer",
    "btn_refresh": "Refresh",
    "btn_quick_xyz": "+ Satellite XYZ",
    "lbl_aoi_mode": "Study area selection",
    "btn_draw_rect": "Draw box",
    "btn_draw_poly": "Draw polygon",
    "btn_draw_circle": "Draw circle",
    "btn_use_extent": "Current view",
    "btn_clear_aoi": "Reset area",
    "chk_selected_only": "Selected features only",
    "aoi_empty": "No area selected · draw a box, polygon, or circle on the map",
    "sec_targets": "2 · AI engine, targets & footprint form",
    "chk_buildings": "Buildings",
    "chk_trees": "Tree crowns",
    "lbl_engine": "Building detection engine",
    "eng_dinov3": "AI · HOTOSM DINOv3 + UPerNet (Recommended)",
    "eng_unet": "AI · GeoBase U-Net Fast (30 MB)",
    "eng_obia": "Spectral OBIA (Offline / No-AI)",
    "ai_status_ready": "AI Ready · Local ONNX model cached (CPU multi-thread)",
    "ai_status_download": "ONNX Ready · Model auto-downloads once on first run",
    "ai_status_no_ort": "onnxruntime unavailable · Offline Spectral OBIA fallback active",
    "lbl_shape": "Building shape synthesis",
    "shape_smart": "Smart Architectural · Rectangles + Unit Walls (Recommended)",
    "shape_compact": "Strict Compact Square / Quad",
    "shape_ortho": "Orthogonal Multi-Wing Block",
    "shape_contour": "Exact Roof Contour",
    "lbl_mode": "Radiometric profile",
    "mode_auto": "Adaptive RGB / RGB+NIR fusion",
    "mode_urban_dense": "Dense urban / terracotta & concrete roofs",
    "mode_suburban": "Detached suburban & industrial roofs",
    "chk_auto_gsd": "Auto-scale resolution (all map scales)",
    "lbl_gsd": "GSD (m/px)",
    "sec_preview": "3 · Live satellite & vector preview",
    "preview_hint": "Select imagery and draw a study area to preview AI buildings & tree crowns",
    "btn_preview": "Preview",
    "btn_extract": "Extract Buildings && Trees →",
    "sec_bldg_params": "Building footprint rules",
    "lbl_min_bldg_area": "Minimum building area (m²)",
    "lbl_max_bldg_area": "Maximum building area (m²)",
    "lbl_mbi_thresh": "Detection sensitivity (0.10 – 0.90)",
    "chk_orthogonalize": "Orthogonalize complex L/U wings",
    "lbl_simplify": "Boundary simplification tolerance (m)",
    "sec_tree_params": "Tree crown delineation rules",
    "lbl_veg_thresh": "Canopy greenness sensitivity (0.10 – 0.90)",
    "lbl_min_crown": "Minimum crown area (m²)",
    "lbl_crown_spacing": "Crown peak spacing for watershed split (m)",
    "sec_output": "Output & CRS governance",
    "lbl_crs_badge": "Mandatory planar target CRS: EPSG:5253 (TUREF / TM30)",
    "lbl_gpkg_out": "Optional GeoPackage export (.gpkg)",
    "btn_browse_gpkg": "Choose file",
    "chk_add_to_map": "Add styled vector layers to QGIS project",
    "sec_kpi": "Extraction summary (EPSG:5253)",
    "kpi_aoi": "Study area",
    "kpi_bldg_count": "Buildings",
    "kpi_bldg_area": "Built-up footprint",
    "kpi_tree_count": "Tree crowns",
    "kpi_canopy_area": "Canopy cover",
    "kpi_bcr": "Building coverage (BCR)",
    "btn_export_html": "Export methodology report",
    "status_ready": "Ready · EPSG:5253 AI DINOv3 & canopy engine",
    "status_drawing_rect": "Drag on map canvas to draw study box (Esc or right-click to cancel)",
    "status_drawing_poly": "Left-click vertices on map canvas, right-click to close polygon",
    "status_drawing_circle": "Click center and drag (or click twice) on map canvas to draw study circle",
    "status_running": "Running AI neural inference & EPSG:5253 vector synthesis…",
    "err_no_raster": "Please select a valid raster or satellite imagery layer first.",
    "err_no_aoi": "Please define a study area on the canvas or choose a polygon layer.",
    "err_no_target": "Enable at least one target (buildings or tree crowns).",
}


def get_language() -> str:
    return "en"


def set_language(_lang: str) -> None:
    """No-op kept for API compatibility; TerraTrace UI is strictly 100% English."""
    return None


def tr(key: str) -> str:
    return STRINGS.get(key, key)
