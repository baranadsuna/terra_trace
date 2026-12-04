# -*- coding: utf-8 -*-
"""
TerraTrace - Minimalist 100% English UI String Registry (v3.2.0).
"""

from typing import Dict

STRINGS: Dict[str, str] = {
    "dock_title": "TerraTrace",
    "brand_sub": "Satellite Buildings & Trees",
    "sec_imagery": "IMAGERY",
    "btn_quick_xyz": "+ Satellite",
    "sec_area": "STUDY AREA",
    "btn_draw_rect": "Box",
    "btn_draw_poly": "Polygon",
    "btn_draw_circle": "Circle",
    "btn_clear_aoi": "Reset",
    "aoi_layer_placeholder": "Or select a polygon layer…",
    "aoi_empty": "Draw a box, polygon, or circle on the map",
    "sec_targets": "EXTRACT",
    "chk_buildings": "Buildings",
    "chk_trees": "Trees",
    "btn_advanced_closed": "Advanced options ▸",
    "btn_advanced_open": "Advanced options ▾",
    "lbl_engine": "Detection engine",
    "eng_dinov3": "AI · HOTOSM DINOv3 (Recommended)",
    "eng_unet": "AI · GeoBase U-Net Fast",
    "eng_obia": "Offline Spectral OBIA",
    "lbl_shape": "Building shape",
    "shape_smart": "Smart Architectural (Recommended)",
    "shape_compact": "Compact Square / Quad",
    "shape_ortho": "Orthogonal Multi-Wing",
    "shape_contour": "Exact Roof Contour",
    "lbl_min_bldg_area": "Min building area (m²)",
    "lbl_mbi_thresh": "Sensitivity",
    "lbl_gpkg_out": "Save GeoPackage (optional)",
    "btn_browse_gpkg": "Browse",
    "btn_extract_both": "Extract Buildings && Trees →",
    "btn_extract_bldg": "Extract Buildings →",
    "btn_extract_tree": "Extract Trees →",
    "btn_export_html": "Export report",
    "status_ready": "Ready",
    "status_drawing_rect": "Drag on map to draw box · Esc to cancel",
    "status_drawing_poly": "Click vertices on map · right-click to finish",
    "status_drawing_circle": "Click center and drag (or click twice) · Esc to cancel",
    "status_running": "Extracting features in EPSG:5253…",
    "err_no_raster": "Select a satellite or orthophoto layer first (or click + Satellite).",
    "err_no_aoi": "Draw a box, polygon, or circle on the map first.",
    "err_no_target": "Select at least one target: Buildings or Trees.",
}


def get_language() -> str:
    return "en"


def set_language(_lang: str) -> None:
    return None


def tr(key: str) -> str:
    return STRINGS.get(key, key)
