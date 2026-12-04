# -*- coding: utf-8 -*-
"""
TerraTrace - OBIA Building Footprint & Individual Tree Crown Extraction Engine.

Peer-Reviewed Mathematical Foundations (Crossref Verified):
- Huang & Zhang (2011), PE&RS, DOI: 10.14358/PERS.77.7.721 (Multiscale MBI)
- Blaschke (2010), ISPRS JPRS, DOI: 10.1016/j.isprsjprs.2009.06.004 (OBIA synthesis)
- Otsu (1979), IEEE TSMC, DOI: 10.1109/TSMC.1979.4310076 (Optimal variance threshold)
- Vincent & Soille (1991), IEEE TPAMI, DOI: 10.1109/34.87344 (Immersion watershed)
- Woebbecke et al. (1995), Trans. ASAE, DOI: 10.13031/2013.27838 (Excess Green ExG)
- Gitelson et al. (2002), RSE, DOI: 10.1016/S0034-4257(01)00289-9 (VARI index)
- Tucker (1979), RSE, DOI: 10.1016/0034-4257(79)90013-0 (NDVI)
- Douglas & Peucker (1973), Cartographica, DOI: 10.3138/FM57-6770-U75U-7727

All spatial measurements, thresholds, and output geometries are strictly planar
in EPSG:5253 (TUREF / TM30).
"""

import gc
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from osgeo import gdal, ogr, osr
from scipy import ndimage as ndi

gdal.DontUseExceptions()

from qgis.core import (
    QgsFeature,
    QgsGeometry,
    QgsPointXY,
    QgsRasterLayer,
    QgsRectangle,
    QgsSpatialIndex,
    QgsWkbTypes,
)

from .onnx_building_engine import (
    AI_MODEL_CATALOG,
    infer_building_maps,
    is_model_cached,
    is_onnxruntime_available,
)
from .qt_compat import log_info, log_warning
from .raster_sampler import (
    MANDATORY_CRS_AUTHID,
    MANDATORY_EPSG_INT,
    MAX_TILE_DIM,
    SampledPatch,
    iter_chunk_extents_epsg5253,
    resolve_adaptive_gsd,
    sample_raster_patch_epsg5253,
)


@dataclass
class ExtractionParameters:
    """User-auditable remote sensing and geometric parameters (Academic Rule 5)."""

    extract_buildings: bool = True
    extract_trees: bool = True
    engine_mode: str = "ai_dinov3"              # "ai_dinov3" | "ai_unet" | "obia_fast"
    profile_mode: str = "auto"                  # "auto" | "urban_dense" | "suburban"
    footprint_mode: str = "smart_architectural" # "smart_architectural" | "compact_quad" | "orthogonal" | "contour"
    auto_scale_gsd: bool = True
    gsd_m: float = 0.35
    # Building parameters
    min_bldg_area_m2: float = 42.0
    max_bldg_area_m2: float = 35000.0
    roof_sensitivity: float = 0.52              # [0.10, 0.90] higher -> detects subtler roofs
    orthogonalize: bool = True
    simplify_tol_m: float = 0.35
    # Tree parameters
    veg_sensitivity: float = 0.52               # [0.10, 0.90] higher -> detects sparser canopy
    min_crown_area_m2: float = 3.5
    crown_spacing_m: float = 3.2


@dataclass
class ExtractedFeatureRecord:
    """Single vectorized building or tree crown in EPSG:5253."""

    feature_id: int
    feature_class: str                   # "building" | "tree_crown"
    geometry_5253: QgsGeometry
    area_m2: float
    perimeter_m: float
    compactness: float
    rectangularity: float
    orientation_deg: float
    spectral_score: float
    confidence: float
    crown_diam_m: float = 0.0


@dataclass
class ExtractionSynthesisResult:
    """Complete extraction result + Urban Land-Cover Synthesis Matrix (Rule 3)."""

    buildings: List[ExtractedFeatureRecord] = field(default_factory=list)
    trees: List[ExtractedFeatureRecord] = field(default_factory=list)
    aoi_area_m2: float = 0.0
    built_area_m2: float = 0.0
    canopy_area_m2: float = 0.0
    bcr_taks: float = 0.0
    canopy_ratio: float = 0.0
    green_to_built_ratio: float = 0.0
    open_pervious_ratio: float = 0.0
    used_nir: bool = False
    used_ai_engine: str = "ai_dinov3"
    sampled_gsd_m: float = 0.35
    crs_authid: str = MANDATORY_CRS_AUTHID
    preview_patch: Optional[SampledPatch] = None


def compute_otsu_threshold(values: np.ndarray, nbins: int = 256) -> float:
    """
    Compute Nobuyuki Otsu (1979) optimal between-class variance threshold on a 1D float array.
    DOI: 10.1109/TSMC.1979.4310076
    """
    clean = values[np.isfinite(values)]
    if clean.size < 16:
        return 0.5
    vmin = float(clean.min())
    vmax = float(clean.max())
    if vmax - vmin < 1e-6:
        return vmin

    hist, bin_edges = np.histogram(clean, bins=nbins, range=(vmin, vmax))
    hist = hist.astype(np.float64)
    total = hist.sum()
    if total <= 0:
        return 0.5 * (vmin + vmax)

    prob = hist / total
    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    omega = np.cumsum(prob)
    mu = np.cumsum(prob * centers)
    mu_t = mu[-1]

    denom = omega * (1.0 - omega)
    valid = denom > 1e-10
    sigma_b2 = np.zeros_like(omega)
    sigma_b2[valid] = ((mu_t * omega[valid] - mu[valid]) ** 2) / denom[valid]
    best_idx = int(np.argmax(sigma_b2))
    return float(centers[best_idx])


def compute_vegetation_index(patch: SampledPatch) -> Tuple[np.ndarray, bool]:
    """
    Compute normalized [0, 1] canopy vegetation index:
    - Uses true NDVI = (NIR - R) / (NIR + R) when 4-band NIR is present (Tucker, 1979).
    - Uses fused Excess Green (ExG, Woebbecke et al., 1995) + VARI (Gitelson et al., 2002)
      with water/shadow suppression on 3-band RGB imagery.
    """
    eps = 1e-6
    r = patch.rgb[..., 0]
    g = patch.rgb[..., 1]
    b = patch.rgb[..., 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b

    if patch.nir is not None and patch.raw_red is not None:
        nir = patch.nir.astype(np.float32)
        red = patch.raw_red.astype(np.float32)
        ndvi = (nir - red) / (np.abs(nir + red) + eps)
        # Map NDVI [-0.1, 0.7] -> [0.0, 1.0]
        veg = np.clip((ndvi - 0.05) / 0.55, 0.0, 1.0)
        veg[~patch.aoi_mask] = 0.0
        return veg.astype(np.float32), True

    rgb_sum = r + g + b + eps
    rn = r / rgb_sum
    gn = g / rgb_sum
    bn = b / rgb_sum

    # Excess Green: ExG = 2g - r - b (typical vegetation > 0.06)
    exg = 2.0 * gn - rn - bn
    # Visible Atmospherically Resistant Index: VARI = (G - R) / (G + R - B)
    vari = np.clip((g - r) / (g + r - b + 0.02), -0.5, 0.8)

    exg_norm = np.clip((exg + 0.02) / 0.30, 0.0, 1.0)
    vari_norm = np.clip((vari + 0.02) / 0.35, 0.0, 1.0)
    veg = 0.60 * exg_norm + 0.40 * vari_norm

    # Suppress turquoise pools/water (B >= G) and deep pitch-black shadows
    not_green_dominant = (g <= r * 0.96) | (b > g + 0.02) | (lum < 0.045) | (lum > 0.88)
    veg[not_green_dominant] *= 0.12
    veg[~patch.aoi_mask] = 0.0
    return veg.astype(np.float32), False


def estimate_urban_grid_angle(
    patch: SampledPatch,
    veg_index: np.ndarray,
) -> Tuple[float, float]:
    """
    Estimate dominant urban street/building grid orientation modulo 90 deg
    from Sobel edge gradients inside the AOI. Returns (angle_deg_in_0_90, strength).
    """
    lum = 0.299 * patch.rgb[..., 0] + 0.587 * patch.rgb[..., 1] + 0.114 * patch.rgb[..., 2]
    gx = ndi.sobel(lum, axis=1)
    gy = -ndi.sobel(lum, axis=0)
    mag2 = gx * gx + gy * gy
    mask = patch.aoi_mask & (veg_index < 0.38) & (mag2 > 1e-4)
    if np.count_nonzero(mask) < 32:
        return 0.0, 0.0

    # Edges run perpendicular to gradient vectors; mod 90 aligns both building axes
    theta = (np.degrees(np.arctan2(gy[mask], gx[mask])) + 90.0) % 90.0
    weights = mag2[mask]
    hist, _ = np.histogram(theta, bins=90, range=(0.0, 90.0), weights=weights)
    hist_smooth = ndi.gaussian_filter1d(hist.astype(np.float64), sigma=2.0, mode="wrap")
    total_w = float(hist_smooth.sum())
    if total_w <= 1e-9:
        return 0.0, 0.0
    best_bin = int(np.argmax(hist_smooth))
    peak_mass = float(hist_smooth[max(0, best_bin - 2) : min(90, best_bin + 3)].sum())
    strength = min(1.0, peak_mass / total_w)
    return float(best_bin + 0.5), float(strength)


def _build_line_kernel(length_px: int, angle_deg: float) -> np.ndarray:
    """Create a 2D boolean line structuring element rotated to `angle_deg`."""
    L = max(3, int(length_px))
    if L % 2 == 0:
        L += 1
    half = L // 2
    rad = math.radians(angle_deg)
    dx = math.cos(rad)
    dy = -math.sin(rad)
    k = np.zeros((L, L), dtype=bool)
    steps = max(L * 2, 16)
    for t in np.linspace(-half, half, steps):
        cx = int(round(half + t * dx))
        cy = int(round(half + t * dy))
        if 0 <= cx < L and 0 <= cy < L:
            k[cy, cx] = True
    return k


def _estimate_sun_vector(
    shadow_mask: np.ndarray,
    anchor_cue: np.ndarray,
    aoi_mask: np.ndarray,
) -> Tuple[float, float]:
    """
    Estimate 2D pixel-space direction (dx_col, dy_row) from cast shadows
    toward adjacent sunlit/warm roofs. Falls back to NW/up-left (-0.55, -0.83)
    typical of mid-morning Northern Hemisphere satellite acquisitions.
    """
    if not np.any(shadow_mask):
        return -0.55, -0.83
    ring = ndi.binary_dilation(shadow_mask, iterations=3) & (~shadow_mask) & aoi_mask
    strong_anchors = ring & (anchor_cue > 0.42)
    if np.count_nonzero(strong_anchors) < 16:
        return -0.55, -0.83

    # Compute local gradient of shadow distance toward anchor pixels
    sy, sx = np.where(shadow_mask)
    ay, ax = np.where(strong_anchors)
    if sy.size > 800:
        step = max(1, sy.size // 800)
        sy, sx = sy[::step], sx[::step]
    if ay.size > 800:
        step = max(1, ay.size // 800)
        ay, ax = ay[::step], ax[::step]

    # For each sampled shadow pixel, find nearest anchor within ~16 px
    dy_acc = 0.0
    dx_acc = 0.0
    cnt = 0
    for y0, x0 in zip(sy, sx):
        d2 = (ay - y0) ** 2 + (ax - x0) ** 2
        j = int(np.argmin(d2))
        if 1.0 <= d2[j] <= 256.0:
            dist = math.sqrt(float(d2[j]))
            dx_acc += (float(ax[j]) - float(x0)) / dist
            dy_acc += (float(ay[j]) - float(y0)) / dist
            cnt += 1
    if cnt < 8:
        return -0.55, -0.83
    norm = math.hypot(dx_acc, dy_acc)
    if norm < 1e-4:
        return -0.55, -0.83
    return dx_acc / norm, dy_acc / norm


def _project_shadow_backed_roofs(
    shadow_mask: np.ndarray,
    lum: np.ndarray,
    veg_index: np.ndarray,
    shadow_thresh: float,
    gsd: float,
    ux: float,
    uy: float,
    aoi_mask: np.ndarray,
) -> np.ndarray:
    """
    Recover neutral-colored concrete/grey apartment roofs immediately up-sun from
    substantive cast building shadows (area >= 4 m²).
    """
    h, w = shadow_mask.shape
    sh_lbls, n_sh = ndi.label(shadow_mask)
    if n_sh == 0:
        return np.zeros((h, w), dtype=np.float32)

    min_sh_px = max(3, int(round(4.0 / max(gsd * gsd, 1e-4))))
    counts = np.bincount(sh_lbls.ravel())
    keep = counts >= min_sh_px
    keep[0] = False
    substantive_shadow = keep[sh_lbls]
    if not np.any(substantive_shadow):
        return np.zeros((h, w), dtype=np.float32)

    # Walk up-sun from shadow boundaries from 1.0 m to 8.5 m, stopping at strong street/alley edges
    gx = ndi.sobel(lum, axis=1)
    gy = ndi.sobel(lum, axis=0)
    edge_mag = np.hypot(gx, gy)
    valid_edges = edge_mag[aoi_mask]
    edge_wall_t = float(np.percentile(valid_edges, 78.0)) if valid_edges.size > 16 else 0.18
    edge_barrier = edge_mag > max(edge_wall_t, 0.12)

    non_roof_barrier = (~aoi_mask) | (veg_index >= 0.34) | (lum < shadow_thresh * 1.12)
    sy, sx = np.where(substantive_shadow)
    roof_support = np.zeros((h, w), dtype=np.float32)
    max_steps = max(4, int(round(8.5 / max(gsd, 0.1))))
    step_m = 0.70 / max(gsd, 0.1)

    active = np.ones(sy.shape[0], dtype=bool)
    for k in range(1, max_steps + 1):
        if not np.any(active):
            break
        dist_px = k * step_m
        ny = np.rint(sy[active] + uy * dist_px).astype(np.int32)
        nx = np.rint(sx[active] + ux * dist_px).astype(np.int32)
        inb = (ny >= 0) & (ny < h) & (nx >= 0) & (nx < w)
        if not np.any(inb):
            break
        ny_v = ny[inb]
        nx_v = nx[inb]
        if k > 2:
            # Stop after crossing a bright/dark roof edge or entering vegetation/shadow
            ok = (~non_roof_barrier[ny_v, nx_v]) & (~(edge_barrier[ny_v, nx_v] & (k > 4)))
            ny_v = ny_v[ok]
            nx_v = nx_v[ok]
            active_idx = np.where(active)[0][inb]
            active[active_idx[~ok]] = False
        if ny_v.size > 0:
            decay = max(0.35, 1.0 - (k / float(max_steps + 2)) * 0.55)
            np.maximum.at(roof_support, (ny_v, nx_v), np.float32(decay))

    roof_support[non_roof_barrier] = 0.0
    roof_support = ndi.gaussian_filter(roof_support, sigma=max(0.5, 0.35 / max(gsd, 0.1)))
    return np.clip(roof_support, 0.0, 1.0).astype(np.float32)


def compute_building_evidence(
    patch: SampledPatch,
    veg_index: np.ndarray,
    profile_mode: str = "auto",
    grid_angle: float = 0.0,
) -> np.ndarray:
    """
    Compute multiscale OBIA Building Evidence Index in [0, 1] combining:
    1. Multiscale Morphological Building Index (MBI) white top-hat DMP (Huang & Zhang, 2011).
    2. Illumination-invariant terracotta/warm roof chromaticity (covers sunlit & shaded roof slopes).
    3. Planar bright/neutral roof homogeneity + cast-shadow up-sun roof recovery (grey/concrete roofs).
    4. Directional street-corridor suppression along the urban grid azimuth.
    """
    eps = 1e-6
    r = patch.rgb[..., 0]
    g = patch.rgb[..., 1]
    b = patch.rgb[..., 2]
    gsd = max(0.5 * (patch.gsd_x + patch.gsd_y), 0.05)
    h, w = r.shape

    # 1. Brightness & Multiscale White Top-Hat MBI (scales: 5 m, 12 m, 24 m)
    b_max = np.maximum(np.maximum(r, g), b)
    b_min = np.minimum(np.minimum(r, g), b)
    sat = (b_max - b_min) / (b_max + eps)
    lum = 0.299 * r + 0.587 * g + 0.114 * b

    scales_m = (5.0, 12.0, 24.0) if profile_mode != "suburban" else (6.0, 15.0, 30.0)
    wth_acc = np.zeros_like(b_max, dtype=np.float32)
    for sm in scales_m:
        k_px = max(3, int(round(sm / gsd)))
        if k_px % 2 == 0:
            k_px += 1
        k_px = min(k_px, 101)
        wth = ndi.white_tophat(b_max, size=(k_px, k_px))
        wth_acc += wth
    mbi = wth_acc / float(len(scales_m))
    valid_mbi = mbi[patch.aoi_mask]
    mbi_p98 = float(np.percentile(valid_mbi, 98.5)) if valid_mbi.size > 16 else 0.25
    mbi_norm = np.clip((mbi - 0.02) / max(mbi_p98, 0.18), 0.0, 1.0)

    # 2. Illumination-invariant warm/terracotta roof chromaticity (captures shaded pitched facets too)
    warm_rb = (r - b) / (r + b + eps)
    warm_rg = (r - g) / (r + g + eps)
    terra_raw = 0.55 * warm_rb + 0.45 * warm_rg
    terra_norm = np.clip((terra_raw - 0.035) / 0.21, 0.0, 1.0) * (
        (r > g * 1.01) & (lum > 0.11)
    ).astype(np.float32)

    # 3. Concrete / membrane / bright roof planar cue
    valid_bmax = b_max[patch.aoi_mask]
    scene_med = float(np.median(valid_bmax)) if valid_bmax.size > 16 else 0.45
    bright_floor = max(0.42, min(0.70, scene_med + 0.10))
    local_mean = ndi.uniform_filter(b_max, size=3)
    local_sq = ndi.uniform_filter(b_max * b_max, size=3)
    local_std = np.sqrt(np.maximum(local_sq - local_mean * local_mean, 0.0))
    homogeneity = np.clip(1.0 - (local_std / 0.15), 0.0, 1.0)
    bright_roof = np.clip((b_max - bright_floor) / max(0.92 - bright_floor, 0.18), 0.0, 1.0) * (
        0.48 + 0.52 * homogeneity
    )

    # 4. Cast-shadow detection + directional up-sun roof recovery (captures grey/beige roofs)
    valid_lum = lum[patch.aoi_mask]
    shadow_q = float(np.percentile(valid_lum, 18.0)) if valid_lum.size > 16 else 0.16
    shadow_thresh = min(max(shadow_q, 0.09), 0.26)
    shadow_mask = (lum < shadow_thresh) & (veg_index < 0.32) & patch.aoi_mask
    dil_px = max(2, min(20, int(round(3.2 / gsd))))
    near_shadow = ndi.binary_dilation(shadow_mask, iterations=dil_px).astype(np.float32)

    anchor_cue = np.maximum(terra_norm, 0.55 * mbi_norm + 0.45 * bright_roof)
    ux, uy = _estimate_sun_vector(shadow_mask, anchor_cue, patch.aoi_mask)
    shadow_backed = _project_shadow_backed_roofs(
        shadow_mask, lum, veg_index, shadow_thresh, gsd, ux, uy, patch.aoi_mask
    )

    # Profile weighting
    if profile_mode == "urban_dense":
        roof_core = np.maximum(0.54 * mbi_norm + 0.46 * bright_roof, 0.90 * terra_norm + 0.22 * mbi_norm)
    elif profile_mode == "suburban":
        roof_core = np.maximum(0.58 * mbi_norm + 0.42 * bright_roof, 0.85 * terra_norm + 0.24 * mbi_norm)
    else:
        roof_core = np.maximum(0.52 * mbi_norm + 0.48 * bright_roof, 0.88 * terra_norm + 0.22 * mbi_norm)

    # Fuse shadow-backed concrete roof support without promoting bare ground
    concrete_backed = shadow_backed * (0.45 + 0.55 * homogeneity) * np.clip((lum - shadow_thresh) / 0.28, 0.25, 1.0)
    evidence = np.maximum(roof_core * (0.86 + 0.18 * near_shadow), 0.84 * concrete_backed)

    # 5. Directional street corridor suppression (removes long neutral grey asphalt ribbons)
    span_m = min(h, w) * gsd
    road_len_m = min(max(18.0, span_m * 0.42), 30.0)
    road_len_px = max(7, int(round(road_len_m / gsd)))
    lum_p82 = float(np.percentile(valid_lum, 82.0)) if valid_lum.size > 16 else 0.72
    road_cand = (
        (sat < 0.17)
        & (veg_index < 0.26)
        & (terra_norm < 0.20)
        & (lum >= shadow_thresh * 1.05)
        & (lum <= max(lum_p82, 0.62))
        & (mbi_norm < 0.34)
        & patch.aoi_mask
    )
    if np.any(road_cand) and road_len_px <= max(h, w):
        k_u = _build_line_kernel(road_len_px, grid_angle)
        k_v = _build_line_kernel(road_len_px, grid_angle + 90.0)
        road_corridors = ndi.binary_opening(road_cand, structure=k_u) | ndi.binary_opening(road_cand, structure=k_v)
    else:
        road_corridors = np.zeros((h, w), dtype=bool)

    water_mask = (b > r + 0.05) & (b > g + 0.02) & (lum < 0.42)
    dark_asphalt = (lum < shadow_thresh * 1.12) & (terra_norm < 0.15)

    evidence = evidence * np.clip(1.0 - 1.35 * veg_index, 0.0, 1.0)
    evidence[water_mask | dark_asphalt] = 0.0
    evidence[road_corridors] *= 0.22
    evidence[~patch.aoi_mask] = 0.0
    return np.clip(evidence, 0.0, 1.0).astype(np.float32)


_GEOM_POLYGON_TYPE = (
    QgsWkbTypes.GeometryType.PolygonGeometry
    if hasattr(QgsWkbTypes, "GeometryType")
    else QgsWkbTypes.PolygonGeometry
)


def _iter_polygon_rings_safe(geom: Optional[QgsGeometry]) -> List[List[List[QgsPointXY]]]:
    """
    Safely extract all polygon ring lists from any QgsGeometry (Polygon, MultiPolygon,
    or GeometryCollection) without ever triggering QGIS 3.44+ TypeError on .asPolygon().
    """
    if geom is None or geom.isEmpty():
        return []
    out: List[List[List[QgsPointXY]]] = []
    wkb_flat = QgsWkbTypes.flatType(geom.wkbType())
    gc_type = getattr(QgsWkbTypes, "Type", QgsWkbTypes).GeometryCollection
    if wkb_flat == gc_type:
        for part in geom.asGeometryCollection():
            out.extend(_iter_polygon_rings_safe(part))
        return out
    if geom.type() != _GEOM_POLYGON_TYPE:
        return []
    try:
        if geom.isMultipart():
            for poly in geom.asMultiPolygon():
                if poly and len(poly[0]) >= 4:
                    out.append(poly)
        else:
            poly = geom.asPolygon()
            if poly and len(poly[0]) >= 4:
                out.append(poly)
    except (TypeError, RuntimeError):
        pass
    return out


def _largest_polygon_rings(geom: Optional[QgsGeometry]) -> Optional[List[List[QgsPointXY]]]:
    """Return the rings of the largest valid polygon part in `geom`, or None."""
    polys = _iter_polygon_rings_safe(geom)
    if not polys:
        return None
    if len(polys) == 1:
        return polys[0]
    best = None
    best_area = -1.0
    for rings in polys:
        g = QgsGeometry.fromPolygonXY(rings)
        if g is not None and not g.isEmpty():
            a = g.area()
            if a > best_area:
                best_area = a
                best = rings
    return best


def _sanitize_to_single_polygon(geom: Optional[QgsGeometry]) -> Optional[QgsGeometry]:
    """Convert any Polygon / MultiPolygon / GeometryCollection into its largest valid single Polygon."""
    rings = _largest_polygon_rings(geom)
    if not rings:
        return None
    out = QgsGeometry.fromPolygonXY(rings)
    if out is None or out.isEmpty():
        return None
    if not out.isGeosValid():
        repaired = out.makeValid()
        repaired_rings = _largest_polygon_rings(repaired)
        if not repaired_rings:
            return None
        out = QgsGeometry.fromPolygonXY(repaired_rings)
    return out if (out is not None and not out.isEmpty() and out.area() > 0.0) else None


def _polygonize_label_array(
    labels: np.ndarray,
    geotransform: Tuple[float, float, float, float, float, float],
) -> List[Tuple[int, QgsGeometry]]:
    """Vectorize an int32 label raster into (label_id, QgsGeometry) pairs in EPSG:5253."""
    height, width = labels.shape
    if not np.any(labels > 0):
        return []

    srs = osr.SpatialReference()
    srs.ImportFromEPSG(MANDATORY_EPSG_INT)

    ras_drv = gdal.GetDriverByName("MEM")
    ras_ds = ras_drv.Create("", int(width), int(height), 1, gdal.GDT_Int32)
    ras_ds.SetGeoTransform(geotransform)
    ras_ds.SetProjection(srs.ExportToWkt())
    band = ras_ds.GetRasterBand(1)
    band.WriteArray(labels.astype(np.int32))

    mask_ds = ras_drv.Create("", int(width), int(height), 1, gdal.GDT_Byte)
    mask_ds.GetRasterBand(1).WriteArray((labels > 0).astype(np.uint8))

    vec_drv = ogr.GetDriverByName("MEM") or ogr.GetDriverByName("Memory")
    vec_ds = vec_drv.CreateDataSource("poly_mem")
    vec_lyr = vec_ds.CreateLayer("polys", srs, ogr.wkbPolygon)
    vec_lyr.CreateField(ogr.FieldDefn("lbl", ogr.OFTInteger))

    gdal.Polygonize(band, mask_ds.GetRasterBand(1), vec_lyr, 0, [], callback=None)

    grouped: Dict[int, List[QgsGeometry]] = {}
    for feat in vec_lyr:
        lbl = int(feat.GetField(0))
        if lbl <= 0:
            continue
        geom_ref = feat.GetGeometryRef()
        if geom_ref is None:
            continue
        qgeom = QgsGeometry.fromWkt(geom_ref.ExportToWkt())
        if qgeom is not None and not qgeom.isEmpty():
            grouped.setdefault(lbl, []).append(qgeom)

    vec_ds = None
    mask_ds = None
    ras_ds = None

    results: List[Tuple[int, QgsGeometry]] = []
    for lbl, g_list in grouped.items():
        merged = QgsGeometry.unaryUnion(g_list) if len(g_list) > 1 else g_list[0]
        clean = _sanitize_to_single_polygon(merged)
        if clean is not None:
            results.append((lbl, clean))
    return results


def _orthogonalize_ring(ring: List[QgsPointXY], snap_tol_m: float) -> List[QgsPointXY]:
    """
    Axis-align polygon ring vertices in the rotated local building coordinate frame:
    1. Collinear / near-axis segments within +/- 24 degrees snap to exact horizontal/vertical runs.
    2. Short stair-step jags smaller than `snap_tol_m` collapse cleanly into right-angle corners.
    """
    if len(ring) < 4:
        return ring
    pts = [(float(p.x()), float(p.y())) for p in ring[:-1]]
    if len(pts) < 3:
        return ring

    # Iterative axis-projection pass
    for _ in range(2):
        n = len(pts)
        if n < 3:
            break
        snapped = list(pts)
        for i in range(n):
            x0, y0 = snapped[i]
            x1, y1 = snapped[(i + 1) % n]
            dx = x1 - x0
            dy = y1 - y0
            seg_len = math.hypot(dx, dy)
            if seg_len < 1e-6:
                continue
            ang = abs(math.degrees(math.atan2(dy, dx))) % 180.0
            if ang <= 24.0 or ang >= 156.0:
                ymid = 0.5 * (y0 + y1)
                snapped[i] = (x0, ymid)
                snapped[(i + 1) % n] = (x1, ymid)
            elif 66.0 <= ang <= 114.0:
                xmid = 0.5 * (x0 + x1)
                snapped[i] = (xmid, y0)
                snapped[(i + 1) % n] = (xmid, y1)

        # Prune micro-vertices and collinear triplets
        cleaned: List[Tuple[float, float]] = []
        for p in snapped:
            if not cleaned or math.hypot(p[0] - cleaned[-1][0], p[1] - cleaned[-1][1]) >= max(0.25, 0.5 * snap_tol_m):
                cleaned.append(p)
        if len(cleaned) >= 3 and math.hypot(cleaned[0][0] - cleaned[-1][0], cleaned[0][1] - cleaned[-1][1]) < max(0.25, 0.5 * snap_tol_m):
            cleaned.pop()

        non_collinear: List[Tuple[float, float]] = []
        m = len(cleaned)
        if m >= 3:
            for i in range(m):
                p_prev = cleaned[(i - 1) % m]
                p_curr = cleaned[i]
                p_next = cleaned[(i + 1) % m]
                v1 = (p_curr[0] - p_prev[0], p_curr[1] - p_prev[1])
                v2 = (p_next[0] - p_curr[0], p_next[1] - p_curr[1])
                l1 = math.hypot(*v1)
                l2 = math.hypot(*v2)
                if l1 < 1e-5 or l2 < 1e-5:
                    continue
                cross = abs(v1[0] * v2[1] - v1[1] * v2[0]) / (l1 * l2)
                if cross > 0.08:
                    non_collinear.append(p_curr)
            if len(non_collinear) >= 4:
                pts = non_collinear
            else:
                pts = cleaned

    out = [QgsPointXY(x, y) for x, y in pts]
    if out and (out[0].x() != out[-1].x() or out[0].y() != out[-1].y()):
        out.append(QgsPointXY(out[0].x(), out[0].y()))
    return out


def regularize_building_footprint(
    geom: QgsGeometry,
    simplify_tol_m: float = 0.35,
    orthogonalize: bool = True,
) -> Tuple[QgsGeometry, float, float]:
    """
    Regularize a rasterized building polygon in EPSG:5253:
    Returns (regularized_geom, rectangularity, orientation_deg).
    - High-rectangularity footprints (R >= 0.72) snap to an area-conserving
      Oriented Minimum Bounding Box (exact 90-degree architectural rectangle).
    - Complex L/U/T-shaped footprints (0.34 <= R < 0.72) undergo dominant-axis
      rotation + right-angle segment snapping while preserving wings & courtyards.
    """
    orig_area = geom.area()
    if orig_area <= 0.0:
        return geom, 0.0, 0.0

    obb_res = geom.orientedMinimumBoundingBox()
    obb_geom = obb_res[0]
    obb_area = float(obb_res[1]) if obb_res[1] else orig_area
    obb_angle = float(obb_res[2]) if obb_res[2] is not None else 0.0
    rectangularity = min(1.0, orig_area / max(obb_area, 1e-6))

    simp = geom.simplify(max(0.15, float(simplify_tol_m)))
    if simp is None or simp.isEmpty() or simp.area() <= 0.0:
        simp = QgsGeometry(geom)

    if not orthogonalize:
        return simp, rectangularity, obb_angle

    # Case 1: Primarily rectangular roof -> exact area-conserving oriented rectangle
    if rectangularity >= 0.72 and obb_geom is not None and not obb_geom.isEmpty():
        scale = math.sqrt(rectangularity)
        center = obb_geom.centroid().asPoint()
        poly = _largest_polygon_rings(obb_geom)
        if poly and len(poly[0]) >= 4:
            scaled_ring = [
                QgsPointXY(
                    center.x() + (pt.x() - center.x()) * scale,
                    center.y() + (pt.y() - center.y()) * scale,
                )
                for pt in poly[0]
            ]
            rect_geom = QgsGeometry.fromPolygonXY([scaled_ring])
            if rect_geom is not None and not rect_geom.isEmpty() and rect_geom.isGeosValid():
                return rect_geom, rectangularity, obb_angle

    # Case 2: L-shaped, U-shaped, or compound building -> orthogonalize in OBB frame
    pivot = simp.centroid().asPoint()
    local_geom = QgsGeometry(simp)
    local_geom.rotate(-obb_angle, pivot)
    poly_rings = _largest_polygon_rings(local_geom)

    if poly_rings:
        new_rings = [_orthogonalize_ring(r, max(0.45, simplify_tol_m * 1.4)) for r in poly_rings]
        if len(new_rings[0]) >= 4:
            ortho_geom = _sanitize_to_single_polygon(QgsGeometry.fromPolygonXY(new_rings))
            if ortho_geom is not None and ortho_geom.area() > 0.5 * orig_area:
                ortho_geom.rotate(obb_angle, pivot)
                return ortho_geom, rectangularity, obb_angle

    clean_simp = _sanitize_to_single_polygon(simp)
    return (clean_simp if clean_simp is not None else geom), rectangularity, obb_angle


def _angular_diff_mod90(a: float, b: float) -> float:
    """Minimum angular distance between two orientations modulo 90 degrees."""
    d = abs((a - b) % 90.0)
    return min(d, 90.0 - d)


def _split_touching_roof_blobs(
    mask: np.ndarray,
    evidence: np.ndarray,
    thresh: float,
    gsd: float,
    min_bldg_area_m2: float,
) -> np.ndarray:
    """
    Separate merged row-house / adjacent apartment roof blobs (> 320 m² and span > 25 m)
    using core-threshold roof seeds + hybrid EDT/evidence immersion watershed.
    """
    lbls, num = ndi.label(mask)
    if num == 0:
        return lbls.astype(np.int32)

    edt_m = ndi.distance_transform_edt(mask) * gsd
    edt_smooth = ndi.gaussian_filter(edt_m, sigma=max(0.6, 0.65 / max(gsd, 0.1)))
    ev_smooth = ndi.gaussian_filter(evidence, sigma=max(0.5, 0.55 / max(gsd, 0.1)))
    slices = ndi.find_objects(lbls)
    out = np.zeros_like(lbls, dtype=np.int32)
    next_id = 1
    px_area = gsd * gsd
    win_px = max(5, int(round(9.5 / max(gsd, 0.1))))
    if win_px % 2 == 0:
        win_px += 1

    for comp_id, sl in enumerate(slices, start=1):
        if sl is None:
            continue
        sub_mask = lbls[sl] == comp_id
        area_m2 = float(np.count_nonzero(sub_mask)) * px_area
        span_x = (sl[1].stop - sl[1].start) * gsd
        span_y = (sl[0].stop - sl[0].start) * gsd
        if area_m2 <= 320.0 or max(span_x, span_y) <= 25.0:
            out[sl][sub_mask] = next_id
            next_id += 1
            continue

        sub_edt = edt_smooth[sl] * sub_mask
        sub_ev = ev_smooth[sl] * sub_mask
        max_e = max(float(sub_edt.max()), 1e-4)
        dome = (0.55 * (sub_edt / max_e) + 0.45 * np.clip(sub_ev, 0.0, 1.0)) * sub_mask

        # 1. Try high-confidence roof core seeds first when blob is large (> 700 m²)
        seed_lbls = np.zeros_like(sub_mask, dtype=np.int32)
        n_seeds = 0
        if area_m2 > 700.0:
            core_t = min(0.80, thresh + 0.11)
            core_mask = sub_mask & (sub_ev >= core_t)
            c_lbls, c_num = ndi.label(core_mask)
            if c_num >= 2:
                min_core_px = max(4, int(round(min_bldg_area_m2 * 0.35 / max(px_area, 1e-6))))
                c_counts = np.bincount(c_lbls.ravel())
                valid_cids = [cid for cid in range(1, c_num + 1) if c_counts[cid] >= min_core_px]
                if len(valid_cids) >= 2:
                    for sid, cid in enumerate(valid_cids, start=1):
                        seed_lbls[c_lbls == cid] = sid
                    n_seeds = len(valid_cids)

        # 2. Fall back to dome local maxima with pinch check
        if n_seeds < 2:
            peaks = (dome == ndi.maximum_filter(dome, size=(win_px, win_px))) & sub_mask & (sub_edt >= 3.2)
            py_idx, px_idx = np.where(peaks)
            if py_idx.size >= 2:
                order = np.argsort(-dome[py_idx, px_idx])
                accepted_peaks: List[Tuple[int, int]] = []
                for idx_p in order:
                    cy, cx = int(py_idx[idx_p]), int(px_idx[idx_p])
                    val_c = float(dome[cy, cx])
                    has_pinch = True
                    for ay, ax in accepted_peaks:
                        ts = np.linspace(0.0, 1.0, 16)
                        ly = np.rint(cy + ts * (ay - cy)).astype(np.int32)
                        lx = np.rint(cx + ts * (ax - cx)).astype(np.int32)
                        saddle = float(np.min(dome[ly, lx]))
                        min_p = min(val_c, float(dome[ay, ax]))
                        if saddle >= 0.86 * min_p and area_m2 <= 800.0:
                            has_pinch = False
                            break
                    if has_pinch:
                        accepted_peaks.append((cy, cx))
                if len(accepted_peaks) >= 2:
                    seed_lbls.fill(0)
                    for sid, (ay, ax) in enumerate(accepted_peaks, start=1):
                        seed_lbls[ay, ax] = sid
                    n_seeds = len(accepted_peaks)

        if n_seeds < 2:
            out[sl][sub_mask] = next_id
            next_id += 1
            continue

        ws = seed_lbls.copy()
        for lv in np.linspace(0.95, 0.0, 22):
            subm = sub_mask & (dome >= float(lv))
            unlab = subm & (ws == 0)
            if np.any(unlab) and np.any(ws > 0):
                idx = ndi.distance_transform_edt(ws == 0, return_distances=False, return_indices=True)
                nearest = ws[idx[0], idx[1]]
                cc, _ = ndi.label(subm)
                s_cc = np.unique(cc[ws > 0])
                valid_f = unlab & np.isin(cc, s_cc)
                ws[valid_f] = nearest[valid_f]

        unseeded = sub_mask & (ws == 0)
        if np.any(unseeded):
            ex, ne = ndi.label(unseeded)
            if ne > 0:
                ws = np.where(ex > 0, ex + int(ws.max()), ws)

        for sid in np.unique(ws):
            if sid <= 0:
                continue
            part = ws == sid
            out[sl][part] = next_id
            next_id += 1

    return out


def fit_compact_building_quad(
    labels: np.ndarray,
    lbl: int,
    obj_slice: Tuple[slice, slice],
    raw_geom: QgsGeometry,
    patch: SampledPatch,
    grid_angle: float,
    grid_strength: float,
    params: ExtractionParameters,
    ai_precision: bool = False,
) -> Optional[Tuple[QgsGeometry, float, float]]:
    """
    Synthesize a crisp, compact 4-corner rectangular/square architectural footprint
    aligned to the dominant urban grid or roof OBB azimuth, ignoring thin shadow tendrils.
    Returns (quad_geom_5253, rectangularity=1.0, theta_deg) or None if rejected.
    """
    obb_res = raw_geom.orientedMinimumBoundingBox()
    obb_geom = obb_res[0]
    obb_area = max(float(obb_res[1] or raw_geom.area()), 1e-6)
    obb_angle_cw = float(obb_res[2] or 0.0)
    obb_w = float(obb_res[3] or 1.0)
    obb_h = float(obb_res[4] or 1.0)
    raw_rect = raw_geom.area() / obb_area
    aspect = max(obb_w, obb_h) / max(min(obb_w, obb_h), 0.1)

    # Extract true CCW-from-East unit edge orientation directly from obb_geom
    # (QgsGeometry.orientedMinimumBoundingBox returns clockwise-from-North angle,
    # whereas grid_angle is CCW-from-East mod 90 deg).
    theta_ccw = (90.0 - obb_angle_cw) % 90.0
    if obb_geom is not None and not obb_geom.isEmpty():
        obb_poly = _largest_polygon_rings(obb_geom)
        if obb_poly and len(obb_poly[0]) >= 3:
            p0, p1 = obb_poly[0][0], obb_poly[0][1]
            ex, ey = float(p1.x() - p0.x()), float(p1.y() - p0.y())
            if math.hypot(ex, ey) > 1e-6:
                theta_ccw = math.degrees(math.atan2(ey, ex)) % 90.0

    # Lock to neighborhood grid azimuth only when tightly compatible
    theta = theta_ccw
    snap_deg = 10.0 if ai_precision else 20.0
    if grid_strength >= 0.14 and (
        _angular_diff_mod90(theta_ccw, grid_angle) <= snap_deg
        or (not ai_precision and aspect < 1.32)
    ):
        theta = grid_angle

    sub = labels[obj_slice] == lbl
    ry, rx = np.where(sub)
    if rx.size < 4:
        return None
    gy_idx = ry + obj_slice[0].start
    gx_idx = rx + obj_slice[1].start

    gt = patch.geotransform
    px_x = gt[0] + (gx_idx.astype(np.float64) + 0.5) * gt[1] + (gy_idx.astype(np.float64) + 0.5) * gt[2]
    px_y = gt[3] + (gx_idx.astype(np.float64) + 0.5) * gt[4] + (gy_idx.astype(np.float64) + 0.5) * gt[5]

    cx = float(np.mean(px_x))
    cy = float(np.mean(px_y))
    rad = math.radians(theta)
    ux, uy = math.cos(rad), math.sin(rad)
    vx, vy = -math.sin(rad), math.cos(rad)

    dx = px_x - cx
    dy = px_y - cy
    u = dx * ux + dy * uy
    v = dx * vx + dy * vy

    q_lo, q_hi = (2.0, 98.0) if ai_precision else (3.5, 96.5)
    q_span = (q_hi - q_lo) / 100.0
    u_lo, u_hi = np.percentile(u, [q_lo, q_hi])
    v_lo, v_hi = np.percentile(v, [q_lo, q_hi])
    gsd = max(0.5 * (patch.gsd_x + patch.gsd_y), 0.05)

    u_mid = 0.5 * (u_lo + u_hi)
    v_mid = 0.5 * (v_lo + v_hi)
    pad_edge = 0.0 if ai_precision else 0.45 * gsd
    half_u = 0.5 * (u_hi - u_lo) * (1.0 / q_span) + pad_edge
    half_v = 0.5 * (v_hi - v_lo) * (1.0 / q_span) + pad_edge

    min_side = max(3.6 if ai_precision else 4.2, math.sqrt(max(params.min_bldg_area_m2, 10.0) * 0.58))
    half_u = max(half_u, 0.5 * min_side)
    half_v = max(half_v, 0.5 * min_side)

    # Conserve footprint area cleanly without over-inflating onto streets, alleys, or neighbors
    raw_box_area = 4.0 * half_u * half_v
    max_inflate = 1.01 if ai_precision else 1.24
    if raw_box_area > raw_geom.area() * max_inflate:
        target_ratio = 0.99 if ai_precision else 1.15
        shrink = math.sqrt((raw_geom.area() * target_ratio) / max(raw_box_area, 1e-6))
        half_u = max(0.5 * min_side, half_u * shrink)
        half_v = max(0.5 * min_side, half_v * shrink)

    width_m = 2.0 * half_u
    height_m = 2.0 * half_v
    quad_aspect = max(width_m, height_m) / max(min(width_m, height_m), 0.1)
    if not ai_precision and quad_aspect > 3.8 and raw_rect < 0.42:
        return None

    corners_uv = [
        (u_mid - half_u, v_mid - half_v),
        (u_mid + half_u, v_mid - half_v),
        (u_mid + half_u, v_mid + half_v),
        (u_mid - half_u, v_mid + half_v),
    ]
    ring = [QgsPointXY(cx + cu * ux + cv * vx, cy + cu * uy + cv * vy) for cu, cv in corners_uv]
    ring.append(QgsPointXY(ring[0].x(), ring[0].y()))
    quad_geom = QgsGeometry.fromPolygonXY([ring])
    if quad_geom is None or quad_geom.isEmpty() or not quad_geom.isGeosValid():
        return None
    return quad_geom, 1.0, theta


def _resolve_quad_overlaps(records: List[ExtractedFeatureRecord]) -> List[ExtractedFeatureRecord]:
    """
    Ensure adjacent building polygons never overlap using an O(N log N) C++ QgsSpatialIndex:
    - Heavy overlap (>= 35% of smaller box) -> drop lower-confidence duplicate.
    - Minor edge overlap -> trim cleanly via planar difference & sanitize to single Polygon.
    """
    if len(records) <= 1:
        return records
    ordered = sorted(records, key=lambda r: (r.confidence, r.area_m2), reverse=True)
    kept: List[ExtractedFeatureRecord] = []
    sidx = QgsSpatialIndex()

    for cand in ordered:
        c_geom = _sanitize_to_single_polygon(cand.geometry_5253)
        if c_geom is None:
            continue
        c_bbox = c_geom.boundingBox()
        drop = False
        for hit_id in sidx.intersects(c_bbox):
            existing = kept[hit_id]
            inter = c_geom.intersection(existing.geometry_5253)
            if inter is None or inter.isEmpty():
                continue
            ia = inter.area()
            if ia <= 0.6:
                continue
            min_a = max(min(c_geom.area(), existing.geometry_5253.area()), 1e-6)
            if (ia / min_a) >= 0.40:
                drop = True
                break
            # Trim exact overlap flush (no gap buffer) so attached row units keep clean shared walls
            trimmed = _sanitize_to_single_polygon(c_geom.difference(existing.geometry_5253))
            if trimmed is None or trimmed.area() < 0.50 * cand.area_m2:
                drop = True
                break
            c_geom = trimmed
            c_bbox = c_geom.boundingBox()

        if not drop:
            cand.geometry_5253 = c_geom
            cand.area_m2 = round(c_geom.area(), 2)
            cand.perimeter_m = round(max(c_geom.length(), 1e-6), 2)
            fid = len(kept)
            kept.append(cand)
            feat = QgsFeature(fid)
            feat.setGeometry(c_geom)
            sidx.addFeature(feat)

    for idx, rec in enumerate(kept, start=1):
        rec.feature_id = idx
    return kept


def _extract_buildings_from_patch(
    patch: SampledPatch,
    veg_index: np.ndarray,
    params: ExtractionParameters,
    start_id: int = 1,
) -> List[ExtractedFeatureRecord]:
    """Segment, filter, and synthesize compact or orthogonal building footprints on an EPSG:5253 patch."""
    grid_angle, grid_strength = estimate_urban_grid_angle(patch, veg_index)
    evidence = compute_building_evidence(
        patch, veg_index, profile_mode=params.profile_mode, grid_angle=grid_angle
    )
    all_ev = evidence[patch.aoi_mask]
    if all_ev.size < 16 or float(np.max(all_ev)) <= 0.05:
        return []

    # Include full AOI background in Otsu so bimodal separation isolates background vs ALL roofs (concrete + terracotta)
    otsu_t = compute_otsu_threshold(all_ev)
    sens_shift = (0.50 - float(params.roof_sensitivity)) * 0.34
    thresh = float(np.clip(otsu_t + sens_shift, 0.22, 0.58))

    gsd = max(0.5 * (patch.gsd_x + patch.gsd_y), 0.05)
    mask = (evidence >= thresh) & patch.aoi_mask

    # Scale-safe morphological cleanup (keep closing small so side-yards never bridge buildings)
    open_px = 1 if gsd >= 0.65 else max(2, min(4, int(round(0.9 / gsd))))
    close_px = 1 if gsd >= 0.70 else max(2, min(3, int(round(0.8 / gsd))))
    if open_px > 1:
        mask = ndi.binary_opening(mask, structure=np.ones((open_px, open_px), dtype=bool))
    if close_px > 1:
        mask = ndi.binary_closing(mask, structure=np.ones((close_px, close_px), dtype=bool))
    mask = ndi.binary_fill_holes(mask) & patch.aoi_mask

    if params.footprint_mode == "compact_quad":
        labels = _split_touching_roof_blobs(mask, evidence, thresh, gsd, params.min_bldg_area_m2)
    else:
        labels, _ = ndi.label(mask)

    if int(labels.max()) == 0:
        return []

    # Fast pixel-count pre-filter before GDAL polygonize
    px_area = patch.gsd_x * patch.gsd_y
    min_px = max(2, int(math.floor(params.min_bldg_area_m2 * 0.45 / max(px_area, 1e-6))))
    counts = np.bincount(labels.ravel())
    keep_lut = counts >= min_px
    keep_lut[0] = False
    labels = np.where(keep_lut[labels], labels, 0).astype(np.int32)

    raw_polys = _polygonize_label_array(labels, patch.geotransform)
    if not raw_polys:
        return []

    obj_slices = ndi.find_objects(labels)
    present_lbls = [lbl for lbl, _ in raw_polys]
    mean_scores = ndi.mean(evidence, labels=labels, index=present_lbls)

    records: List[ExtractedFeatureRecord] = []
    next_id = start_id

    for (lbl, raw_geom), mean_ev in zip(raw_polys, mean_scores):
        area_raw = raw_geom.area()
        min_raw_gate = params.min_bldg_area_m2 * (0.55 if params.footprint_mode == "compact_quad" else 0.85)
        if area_raw < min_raw_gate or area_raw > params.max_bldg_area_m2:
            continue

        obb_res = raw_geom.orientedMinimumBoundingBox()
        obb_w = float(obb_res[3]) if obb_res[3] else 1.0
        obb_h = float(obb_res[4]) if obb_res[4] else 1.0
        elongation = max(obb_w, obb_h) / max(min(obb_w, obb_h), 0.1)
        obb_area = max(float(obb_res[1] or area_raw), 1e-6)
        raw_rect = area_raw / obb_area

        # Reject winding road strips
        if elongation > 6.0 and raw_rect < 0.38:
            continue
        if raw_rect < 0.22:
            continue

        if params.footprint_mode == "compact_quad" or (
            params.footprint_mode == "smart_architectural" and raw_rect >= 0.72
        ):
            sl = obj_slices[lbl - 1] if 0 <= (lbl - 1) < len(obj_slices) else None
            if sl is None:
                continue
            fitted = fit_compact_building_quad(
                labels, lbl, sl, raw_geom, patch, grid_angle, grid_strength, params
            )
            if fitted is None:
                continue
            reg_geom, rect_score, angle_deg = fitted
        elif params.footprint_mode == "contour":
            reg_geom, rect_score, angle_deg = regularize_building_footprint(
                raw_geom,
                simplify_tol_m=params.simplify_tol_m,
                orthogonalize=False,
            )
        else:
            reg_geom, rect_score, angle_deg = regularize_building_footprint(
                raw_geom,
                simplify_tol_m=params.simplify_tol_m,
                orthogonalize=params.orthogonalize,
            )

        final_area = reg_geom.area()
        if final_area < params.min_bldg_area_m2 or final_area > params.max_bldg_area_m2:
            continue

        perim = max(reg_geom.length(), 1e-6)
        compactness = min(1.0, (4.0 * math.pi * final_area) / (perim * perim))
        spec_val = float(mean_ev) if np.isfinite(mean_ev) else 0.5
        conf = float(np.clip(0.55 * min(1.0, spec_val / max(thresh, 0.15)) + 0.45 * rect_score, 0.25, 0.99))

        records.append(
            ExtractedFeatureRecord(
                feature_id=next_id,
                feature_class="building",
                geometry_5253=reg_geom,
                area_m2=round(final_area, 2),
                perimeter_m=round(perim, 2),
                compactness=round(compactness, 4),
                rectangularity=round(rect_score, 4),
                orientation_deg=round(angle_deg, 2),
                spectral_score=round(spec_val, 4),
                confidence=round(conf, 3),
                crown_diam_m=0.0,
            )
        )
        next_id += 1

    if params.footprint_mode in ("compact_quad", "smart_architectural"):
        records = _resolve_quad_overlaps(records)

    return records


def _estimate_scene_shadow_profile(
    lum: np.ndarray,
    veg_index: np.ndarray,
    aoi_mask: np.ndarray,
    prob_bldg: np.ndarray,
    gsd: float,
) -> Tuple[np.ndarray, float, float, float, bool]:
    """
    Estimate the scene's non-vegetation cast-shadow mask (excluding tree canopy shadows)
    and dominant solar cast-shadow direction (dx_col, dy_row) from high-confidence building roofs.
    Returns (is_shadow, shadow_t, sdx, sdy, scene_has_shadows).
    """
    valid_lum = lum[aoi_mask]
    if valid_lum.size < 64:
        return np.zeros_like(aoi_mask, dtype=bool), 0.16, 0.0, -1.0, False

    shadow_t = float(np.clip(np.percentile(valid_lum, 16.0), 0.10, 0.27))
    near_trees = ndi.binary_dilation(
        veg_index >= 0.36,
        iterations=max(2, int(round(1.8 / max(gsd, 0.1)))),
    )
    is_shadow = (lum <= shadow_t) & (veg_index < 0.32) & (~near_trees) & aoi_mask
    if np.count_nonzero(is_shadow) < 24:
        is_shadow = (lum <= shadow_t) & (veg_index < 0.36) & aoi_mask

    strong_roof = (prob_bldg >= 0.82) & aoi_mask & (veg_index < 0.45)
    if np.count_nonzero(strong_roof) < 64 or np.count_nonzero(is_shadow) < 24:
        return is_shadow, shadow_t, 0.0, -1.0, False

    h, w = lum.shape
    step_px_lo = max(1, int(round(1.4 / max(gsd, 0.1))))
    step_px_hi = max(step_px_lo + 1, int(round(4.6 / max(gsd, 0.1))))
    ry, rx = np.where(strong_roof)
    if ry.size > 4000:
        stride = max(1, ry.size // 4000)
        ry, rx = ry[::stride], rx[::stride]

    best_rate = 0.0
    best_dx, best_dy = 0.0, -1.0
    for k in range(8):
        ang = k * (math.pi / 4.0)
        dx = math.cos(ang)
        dy = math.sin(ang)
        hits = 0
        obs = 0
        for dist_px in (step_px_lo, int(0.5 * (step_px_lo + step_px_hi)), step_px_hi):
            ny = np.rint(ry + dy * dist_px).astype(np.int32)
            nx = np.rint(rx + dx * dist_px).astype(np.int32)
            inb = (ny >= 0) & (ny < h) & (nx >= 0) & (nx < w)
            ny, nx = ny[inb], nx[inb]
            ext_ok = aoi_mask[ny, nx] & (~strong_roof[ny, nx])
            if np.any(ext_ok):
                obs += int(np.count_nonzero(ext_ok))
                hits += int(np.count_nonzero(is_shadow[ny[ext_ok], nx[ext_ok]]))
        if obs >= 30:
            rate = hits / float(obs)
            if rate > best_rate:
                best_rate = rate
                best_dx, best_dy = dx, dy

    scene_has_shadows = best_rate >= 0.13
    return is_shadow, shadow_t, best_dx, best_dy, scene_has_shadows


def _is_verified_3d_building(
    lbl: int,
    sl: Optional[Tuple[slice, slice]],
    labels: np.ndarray,
    fg_all: np.ndarray,
    prob_bldg: np.ndarray,
    lum: np.ndarray,
    veg_index: np.ndarray,
    is_shadow: np.ndarray,
    aoi_mask: np.ndarray,
    sdx: float,
    sdy: float,
    scene_has_shadows: bool,
    area_raw: float,
    raw_rect: float,
    mean_p: float,
    gsd: float,
) -> bool:
    """
    Strictly verify that a neural candidate is a real elevated 3D building structure:
    1. Rejects small non-building street furniture (benches, trash cans, cars, kiosks)
       via elevated confidence + geometric compactness requirements below 75 m².
    2. Rejects flat ground-level sports courts (basketball/tennis courts, flat paved
       plazas, parking slabs) by verifying directional cast-shadow elevation evidence
       in sunlit satellite imagery.
    """
    if sl is None:
        return True

    h, w = labels.shape
    pad = max(4, int(round(7.5 / max(gsd, 0.1))))
    y0 = max(0, sl[0].start - pad)
    y1 = min(h, sl[0].stop + pad)
    x0 = max(0, sl[1].start - pad)
    x1 = min(w, sl[1].stop + pad)

    sub_lbl = labels[y0:y1, x0:x1]
    obj_m = sub_lbl == lbl
    if not np.any(obj_m):
        return False

    sub_prob = prob_bldg[y0:y1, x0:x1]
    sub_lum = lum[y0:y1, x0:x1]
    sub_veg = veg_index[y0:y1, x0:x1]
    sub_sh = is_shadow[y0:y1, x0:x1]
    sub_aoi = aoi_mask[y0:y1, x0:x1]
    sub_fg = fg_all[y0:y1, x0:x1]

    obj_probs = sub_prob[obj_m]
    p90_p = float(np.percentile(obj_probs, 90.0)) if obj_probs.size > 4 else mean_p
    roof_lum_std = float(np.std(sub_lum[obj_m]))

    # 1. Strict gate for small objects (< 85 m²): eliminate benches, trash bins, kiosks, parked cars
    if area_raw < 85.0:
        if mean_p < 0.74 or p90_p < 0.87 or raw_rect < 0.56:
            return False

    park_ring = (
        ndi.binary_dilation(obj_m, iterations=max(4, int(round(6.5 / max(gsd, 0.1)))))
        & (~sub_fg)
        & sub_aoi
    )
    n_park = int(np.count_nonzero(park_ring))
    park_veg_frac = (
        float(np.count_nonzero((sub_veg >= 0.34) & park_ring)) / float(n_park)
        if n_park >= 16
        else 0.0
    )

    if not scene_has_shadows:
        if area_raw < 160.0 and park_veg_frac >= 0.38 and (mean_p < 0.84 or p90_p < 0.93):
            return False
        return True

    # 2. Compute directional cast-shadow coverage along scene sun-cast vector (sdx, sdy)
    oy, ox = np.where(obj_m)
    sh_h, sh_w = obj_m.shape
    dir_mask = np.zeros((sh_h, sh_w), dtype=bool)
    for dist_m in (1.2, 2.4, 3.6, 4.8):
        d_px = dist_m / max(gsd, 0.1)
        ny = np.rint(oy + sdy * d_px).astype(np.int32)
        nx = np.rint(ox + sdx * d_px).astype(np.int32)
        inb = (ny >= 0) & (ny < sh_h) & (nx >= 0) & (nx < sh_w)
        dir_mask[ny[inb], nx[inb]] = True

    # Exclude interior and adjacent buildings so attached row-houses aren't penalized
    unobs_dir = dir_mask & (~sub_fg) & sub_aoi
    n_unobs_dir = int(np.count_nonzero(unobs_dir))
    dir_sh_frac = (
        float(np.count_nonzero(sub_sh & unobs_dir)) / float(n_unobs_dir)
        if n_unobs_dir >= 10
        else -1.0
    )

    ring_px = max(2, int(round(2.5 / max(gsd, 0.1))))
    ring = ndi.binary_dilation(obj_m, iterations=ring_px) & (~sub_fg) & sub_aoi
    n_ring = int(np.count_nonzero(ring))
    ring_sh_frac = (
        float(np.count_nonzero(sub_sh & ring)) / float(n_ring)
        if n_ring >= 12
        else -1.0
    )

    # Reject park gazebos, pergolas, and playground pads embedded in tree canopy
    if area_raw < 160.0 and park_veg_frac >= 0.38:
        if mean_p < 0.84 or p90_p < 0.93 or (dir_sh_frac >= 0.0 and dir_sh_frac < 0.08):
            return False

    # Small object (< 85 m²) with zero cast shadow in a sunlit scene -> street furniture / kiosk / vehicle
    if area_raw < 85.0 and dir_sh_frac >= 0.0:
        if dir_sh_frac < 0.045 and ring_sh_frac < 0.055 and mean_p < 0.89:
            return False

    # Flat ground-level sports court (basketball/tennis/pitch) or paved plaza:
    # Virtually ZERO directional cast shadow AND ZERO perimeter shadow in a sunlit scene,
    # coupled with flat smooth uniform surface (low internal relief) or park surroundings.
    if dir_sh_frac >= 0.0 and dir_sh_frac < 0.040 and (ring_sh_frac < 0.0 or ring_sh_frac < 0.048):
        if roof_lum_std < 0.115 or park_veg_frac >= 0.20 or mean_p < 0.90:
            return False

    return True


def _split_pinched_building_components(
    labels: np.ndarray,
    prob_bldg: np.ndarray,
    prob_edge: np.ndarray,
    gsd: float,
    min_bldg_area_m2: float,
) -> np.ndarray:
    """
    Split distinct close buildings that remained joined by a narrow geometric neck
    or boundary-seam pinch (area > 280 m²) using EDT peak-to-saddle analysis +
    level-set immersion watershed.
    """
    max_lbl = int(labels.max())
    if max_lbl == 0:
        return labels

    slices = ndi.find_objects(labels)
    out = np.zeros_like(labels, dtype=np.int32)
    next_id = 1
    px_area = gsd * gsd
    win_px = max(5, int(round(8.5 / max(gsd, 0.1))))
    if win_px % 2 == 0:
        win_px += 1

    for comp_id, sl in enumerate(slices, start=1):
        if sl is None:
            continue
        sub_mask = labels[sl] == comp_id
        area_m2 = float(np.count_nonzero(sub_mask)) * px_area
        if area_m2 < 260.0:
            out[sl][sub_mask] = next_id
            next_id += 1
            continue

        edt_m = ndi.distance_transform_edt(sub_mask) * gsd
        edt_sm = ndi.gaussian_filter(edt_m, sigma=max(0.6, 0.55 / max(gsd, 0.1))) * sub_mask
        sub_edge = prob_edge[sl]
        sub_prob = prob_bldg[sl]

        peaks = (edt_sm == ndi.maximum_filter(edt_sm, size=(win_px, win_px))) & sub_mask & (edt_m >= 2.8)
        py_idx, px_idx = np.where(peaks)
        if py_idx.size < 2:
            out[sl][sub_mask] = next_id
            next_id += 1
            continue

        order = np.argsort(-edt_sm[py_idx, px_idx])
        accepted: List[Tuple[int, int]] = []
        for idx_p in order:
            cy, cx = int(py_idx[idx_p]), int(px_idx[idx_p])
            val_c = float(edt_sm[cy, cx])
            distinct = True
            for ay, ax in accepted:
                dist_m = math.hypot(cy - ay, cx - ax) * gsd
                if dist_m < 8.5:
                    distinct = False
                    break
                ts = np.linspace(0.0, 1.0, 20)
                ly = np.rint(cy + ts * (ay - cy)).astype(np.int32)
                lx = np.rint(cx + ts * (ax - cx)).astype(np.int32)
                saddle_edt = float(np.min(edt_sm[ly, lx]))
                seam_peak = float(np.max(sub_edge[ly, lx]))
                min_p = min(val_c, float(edt_sm[ay, ax]))
                # Split only when there is a real neck pinch OR clear AI boundary seam between peaks
                if saddle_edt >= 0.72 * min_p and seam_peak < 0.068:
                    distinct = False
                    break
            if distinct:
                accepted.append((cy, cx))

        if len(accepted) < 2:
            out[sl][sub_mask] = next_id
            next_id += 1
            continue

        max_e = max(float(edt_sm.max()), 1e-4)
        core = np.clip(sub_prob - 3.8 * sub_edge, 0.0, 1.0)
        dome = (0.55 * (edt_sm / max_e) + 0.45 * core) * sub_mask

        ws = np.zeros_like(sub_mask, dtype=np.int32)
        for sid, (ay, ax) in enumerate(accepted, start=1):
            ws[ay, ax] = sid

        for lv in np.linspace(0.95, 0.0, 22):
            subm = sub_mask & (dome >= float(lv))
            unlab = subm & (ws == 0)
            if np.any(unlab) and np.any(ws > 0):
                idx = ndi.distance_transform_edt(ws == 0, return_distances=False, return_indices=True)
                nearest = ws[idx[0], idx[1]]
                cc, _ = ndi.label(subm)
                s_cc = np.unique(cc[ws > 0])
                valid_f = unlab & np.isin(cc, s_cc)
                ws[valid_f] = nearest[valid_f]

        unseeded = sub_mask & (ws == 0)
        if np.any(unseeded):
            ex, ne = ndi.label(unseeded)
            if ne > 0:
                ws = np.where(ex > 0, ex + int(ws.max()), ws)

        for sid in np.unique(ws):
            if sid <= 0:
                continue
            part = ws == sid
            if float(np.count_nonzero(part)) * px_area >= min_bldg_area_m2 * 0.45:
                out[sl][part] = next_id
                next_id += 1

    return out


def _fit_rectilinear_cad_polygon(
    labels: np.ndarray,
    lbl: int,
    sl: Optional[Tuple[slice, slice]],
    raw_geom: QgsGeometry,
    patch: SampledPatch,
    grid_angle: float,
    grid_strength: float,
    gsd: float,
) -> Optional[Tuple[QgsGeometry, float, float]]:
    """
    Reconstruct an irregular / L-shaped / stepped detached building mask on an
    orientation-locked metric CAD grid (1.10 m cells) so outer facades are crisp 90-deg
    architectural segments without raster stair-stepping or wavy contour bulges.
    Automatically preserves genuinely curved street-corner blocks when a chord
    polygon matches the raw footprint substantially better (+0.07 IoU).
    """
    if sl is None or raw_geom is None or raw_geom.isEmpty():
        return None
    sub_mask = labels[sl] == lbl
    ry, rx = np.where(sub_mask)
    if rx.size < 9:
        return None

    obb_res = raw_geom.orientedMinimumBoundingBox()
    obb_geom = obb_res[0]
    obb_angle_cw = float(obb_res[2] or 0.0)
    theta = (90.0 - obb_angle_cw) % 90.0
    if obb_geom is not None and not obb_geom.isEmpty():
        obb_poly = _largest_polygon_rings(obb_geom)
        if obb_poly and len(obb_poly[0]) >= 3:
            p0, p1 = obb_poly[0][0], obb_poly[0][1]
            ex, ey = float(p1.x() - p0.x()), float(p1.y() - p0.y())
            if math.hypot(ex, ey) > 1e-6:
                theta = math.degrees(math.atan2(ey, ex)) % 90.0

    if grid_strength >= 0.12 and _angular_diff_mod90(theta, grid_angle) <= 14.0:
        theta = grid_angle

    gt = patch.geotransform
    gy_idx = ry + sl[0].start
    gx_idx = rx + sl[1].start
    px_x = gt[0] + (gx_idx.astype(np.float64) + 0.5) * gt[1] + (gy_idx.astype(np.float64) + 0.5) * gt[2]
    px_y = gt[3] + (gx_idx.astype(np.float64) + 0.5) * gt[4] + (gy_idx.astype(np.float64) + 0.5) * gt[5]

    cent = raw_geom.centroid().asPoint()
    cx, cy = float(cent.x()), float(cent.y())
    rad = math.radians(theta)
    ux, uy = math.cos(rad), math.sin(rad)
    vx, vy = -math.sin(rad), math.cos(rad)

    dx = px_x - cx
    dy = px_y - cy
    u = dx * ux + dy * uy
    v = dx * vx + dy * vy

    cell_m = max(1.10, min(2.4, gsd * 2.4))
    u0 = float(np.min(u)) - cell_m
    v_max = float(np.max(v)) + cell_m
    gw = int(math.ceil((float(np.max(u)) - u0 + cell_m) / cell_m))
    gh = int(math.ceil((v_max - float(np.min(v)) + cell_m) / cell_m))
    if gw < 3 or gh < 3 or gw > 512 or gh > 512:
        return None

    ix = np.clip(np.floor((u - u0) / cell_m).astype(np.int32), 0, gw - 1)
    iy = np.clip(np.floor((v_max - v) / cell_m).astype(np.int32), 0, gh - 1)
    grid = np.zeros((gh, gw), dtype=bool)
    grid[iy, ix] = True

    grid = ndi.binary_closing(grid, structure=np.ones((2, 2), dtype=bool))
    grid = ndi.binary_fill_holes(grid)
    opened = ndi.binary_opening(grid, structure=np.ones((2, 2), dtype=bool))
    if np.any(opened):
        grid = opened

    local_gt = (u0, cell_m, 0.0, v_max, 0.0, -cell_m)
    local_polys = _polygonize_label_array(grid.astype(np.int32), local_gt)
    if not local_polys:
        return None

    best_local = max((g for _, g in local_polys), key=lambda g: g.area())
    best_simp = _sanitize_to_single_polygon(best_local.simplify(0.25))
    rings = _largest_polygon_rings(best_simp if best_simp is not None else best_local)
    if not rings:
        return None

    world_rings: List[List[QgsPointXY]] = []
    for ring in rings:
        w_ring = [QgsPointXY(cx + p.x() * ux + p.y() * vx, cy + p.x() * uy + p.y() * vy) for p in ring]
        if len(w_ring) >= 4:
            if w_ring[0].x() != w_ring[-1].x() or w_ring[0].y() != w_ring[-1].y():
                w_ring.append(QgsPointXY(w_ring[0].x(), w_ring[0].y()))
            world_rings.append(w_ring)

    cad_geom = _sanitize_to_single_polygon(QgsGeometry.fromPolygonXY(world_rings)) if world_rings else None
    if cad_geom is None or cad_geom.area() < 0.55 * raw_geom.area():
        return None

    def _iou(a: QgsGeometry, b: QgsGeometry) -> float:
        inter = a.intersection(b)
        ia = inter.area() if (inter is not None and not inter.isEmpty()) else 0.0
        ua = max(a.area() + b.area() - ia, 1e-6)
        return ia / ua

    cad_iou = _iou(cad_geom, raw_geom)
    chord_simp = _sanitize_to_single_polygon(raw_geom.simplify(0.95))
    chosen = cad_geom
    if chord_simp is not None and chord_simp.area() >= 0.70 * raw_geom.area():
        if _iou(chord_simp, raw_geom) >= cad_iou + 0.07:
            chosen = chord_simp

    c_obb = chosen.orientedMinimumBoundingBox()
    rect_score = min(1.0, chosen.area() / max(float(c_obb[1] or chosen.area()), 1e-6))
    return chosen, rect_score, theta


def _partition_and_rectilinearize_row_block(
    raw_geom: QgsGeometry,
    lbl: int,
    sl: Optional[Tuple[slice, slice]],
    labels: np.ndarray,
    patch: SampledPatch,
    prob_edge: np.ndarray,
    lum: np.ndarray,
    grid_angle: float,
    grid_strength: float,
    gsd: float,
    min_bldg_area_m2: float,
) -> Optional[List[Tuple[QgsGeometry, float]]]:
    """
    Detect true party-wall boundaries inside contiguous attached row-house blocks
    (bitisik nizam) using percentile-preserved longitudinal cues:
      1. 85th-percentile transverse luminance gradient (parapet/elevation shadows)
      2. Longitudinal RGB roof-albedo jump
      3. 85th-percentile DINOv3 boundary seam probability
      4. Side-wall facade indentation notch
    For narrow residential attached rows (short_side <= 16.8 m and L/W >= 2.35),
    completes missing internal bays snapped to strongest gradient stations, then emits
    flush-touching straight-walled 4-corner unit rectangles sharing exact party walls.
    Wide commercial/school halls (short_side > 16.8 m or L/W < 2.35) are NEVER cadence-split.
    Returns list of (unit_geom_5253, theta_deg) or None if standard regularization should run.
    """
    area = raw_geom.area()
    if sl is None or area < 340.0:
        return None

    obb_res = raw_geom.orientedMinimumBoundingBox()
    obb_geom = obb_res[0]
    obb_area = max(float(obb_res[1] or area), 1e-6)
    obb_w = float(obb_res[3] or 1.0)
    obb_h = float(obb_res[4] or 1.0)
    raw_rect = min(1.0, area / obb_area)
    long_side = max(obb_w, obb_h)
    short_side = min(obb_w, obb_h)
    aspect = long_side / max(short_side, 0.1)
    if long_side < 23.0 or short_side < 7.0 or short_side > 24.0 or aspect < 1.65:
        return None

    obb_rings = _largest_polygon_rings(obb_geom)
    if not obb_rings or len(obb_rings[0]) < 4:
        return None

    p0, p1, p2 = obb_rings[0][0], obb_rings[0][1], obb_rings[0][2]
    e1x, e1y = float(p1.x() - p0.x()), float(p1.y() - p0.y())
    e2x, e2y = float(p2.x() - p1.x()), float(p2.y() - p1.y())
    l1, l2 = math.hypot(e1x, e1y), math.hypot(e2x, e2y)
    if l1 >= l2 and l1 > 1e-6:
        ang_u = math.degrees(math.atan2(e1y, e1x)) % 180.0
    elif l2 > 1e-6:
        ang_u = math.degrees(math.atan2(e2y, e2x)) % 180.0
    else:
        return None

    # Snap long axis cleanly to dominant neighborhood street grid when tightly compatible
    if grid_strength >= 0.12:
        cand_a = grid_angle % 180.0
        cand_b = (grid_angle + 90.0) % 180.0
        da = min(abs(ang_u - cand_a), 180.0 - abs(ang_u - cand_a))
        db = min(abs(ang_u - cand_b), 180.0 - abs(ang_u - cand_b))
        if da <= db and da <= 14.0:
            ang_u = cand_a
        elif db < da and db <= 14.0:
            ang_u = cand_b

    rad = math.radians(ang_u)
    ux, uy = math.cos(rad), math.sin(rad)
    vx, vy = -uy, ux

    sub_mask = labels[sl] == lbl
    ry, rx = np.where(sub_mask)
    if rx.size < 45:
        return None

    gy_idx = ry + sl[0].start
    gx_idx = rx + sl[1].start
    gt = patch.geotransform
    px_x = gt[0] + (gx_idx.astype(np.float64) + 0.5) * gt[1] + (gy_idx.astype(np.float64) + 0.5) * gt[2]
    px_y = gt[3] + (gx_idx.astype(np.float64) + 0.5) * gt[4] + (gy_idx.astype(np.float64) + 0.5) * gt[5]

    cent = raw_geom.centroid().asPoint()
    cx, cy = float(cent.x()), float(cent.y())
    dx = px_x - cx
    dy = px_y - cy
    u_coords = dx * ux + dy * uy
    v_coords = dx * vx + dy * vy

    u_min = float(np.percentile(u_coords, 1.5))
    u_max = float(np.percentile(u_coords, 98.5))
    span_u = u_max - u_min
    if span_u < 22.0:
        return None

    sub_lum = lum[sl]
    gl_x = ndi.sobel(sub_lum, axis=1) / 8.0
    gl_y = -ndi.sobel(sub_lum, axis=0) / 8.0
    grad_u = np.abs(gl_x[ry, rx] * ux + gl_y[ry, rx] * uy)
    p_edge_vals = prob_edge[sl][ry, rx]
    rgb_vals = patch.rgb[sl][ry, rx, :]

    step_m = 0.65
    n_bins = max(20, int(round(span_u / step_m)))
    bin_w = span_u / float(n_bins)
    b_idx = np.clip(np.floor((u_coords - u_min) / bin_w).astype(np.int32), 0, n_bins - 1)

    counts = np.bincount(b_idx, minlength=n_bins).astype(np.float32)
    valid_b = counts >= max(3.0, 0.22 * (short_side / max(gsd, 0.1)))

    edge_p85 = np.zeros(n_bins, dtype=np.float32)
    seam_p85 = np.zeros(n_bins, dtype=np.float32)
    rgb_prof = np.zeros((n_bins, 3), dtype=np.float32)
    width_prof = np.zeros(n_bins, dtype=np.float32)

    for c_i in range(3):
        np.add.at(rgb_prof[:, c_i], b_idx, rgb_vals[:, c_i])
    nz = counts > 0
    rgb_prof[nz, :] /= counts[nz, None]

    for bi in range(n_bins):
        if counts[bi] >= 3:
            m = b_idx == bi
            edge_p85[bi] = float(np.percentile(grad_u[m], 85.0))
            seam_p85[bi] = float(np.percentile(p_edge_vals[m], 85.0))
            vs = v_coords[m]
            width_prof[bi] = float(np.percentile(vs, 96.0) - np.percentile(vs, 4.0))

    win_b = max(2, int(round(2.5 / bin_w)))
    color_step = np.zeros(n_bins, dtype=np.float32)
    for bi in range(win_b, n_bins - win_b):
        if valid_b[bi]:
            l_rgb = np.mean(rgb_prof[bi - win_b : bi, :], axis=0)
            r_rgb = np.mean(rgb_prof[bi + 1 : bi + 1 + win_b, :], axis=0)
            color_step[bi] = float(np.linalg.norm(r_rgb - l_rgb))

    max_w = max(float(np.percentile(width_prof[valid_b], 90.0)) if np.any(valid_b) else short_side, 1.0)
    width_notch = np.clip((max_w - width_prof) / max_w, 0.0, 1.0)

    wall_score = (
        0.38 * np.clip((edge_p85 - 0.055) / 0.13, 0.0, 1.0)
        + 0.27 * np.clip((color_step - 0.042) / 0.13, 0.0, 1.0)
        + 0.25 * np.clip((seam_p85 - 0.032) / 0.105, 0.0, 1.0)
        + 0.10 * np.clip(width_notch / 0.18, 0.0, 1.0)
    )
    wall_score = ndi.gaussian_filter1d(wall_score, sigma=1.0)

    margin_b = max(3, int(round(7.5 / bin_w)))
    min_sep_b = max(4, int(round(8.5 / bin_w)))
    cand_peaks: List[Tuple[float, int]] = []
    if n_bins > 2 * margin_b + 1:
        for bi in range(margin_b, n_bins - margin_b):
            sc = float(wall_score[bi])
            if sc >= 0.24 and sc >= float(wall_score[bi - 1]) and sc >= float(wall_score[bi + 1]):
                cand_peaks.append((sc, bi))

    cand_peaks.sort(key=lambda t: t[0], reverse=True)
    selected_bins: List[int] = []
    for _sc, bi in cand_peaks:
        if all(abs(bi - sb) >= min_sep_b for sb in selected_bins):
            selected_bins.append(bi)
    selected_bins.sort()

    cuts = [u_min + (bi + 0.5) * bin_w for bi in selected_bins]

    # Residential cadence completion strictly for narrow/medium-depth attached row houses (not wide commercial halls)
    if short_side <= 18.5 and aspect >= 2.35:
        anchors = [u_min] + list(cuts) + [u_max]
        filled_cuts = list(cuts)
        win_search_m = 2.2
        for idx_a in range(len(anchors) - 1):
            ua, ub = anchors[idx_a], anchors[idx_a + 1]
            iv_len = ub - ua
            if iv_len >= 21.0:
                n_units = max(2, int(round(iv_len / 11.5)))
                for k in range(1, n_units):
                    u_nom = ua + k * (iv_len / float(n_units))
                    if (u_nom - u_min) < 7.5 or (u_max - u_nom) < 7.5:
                        continue
                    b_lo = max(margin_b, int(math.floor((u_nom - win_search_m - u_min) / bin_w)))
                    b_hi = min(n_bins - margin_b - 1, int(math.ceil((u_nom + win_search_m - u_min) / bin_w)))
                    if b_hi >= b_lo:
                        best_bi = b_lo + int(np.argmax(wall_score[b_lo : b_hi + 1]))
                        u_cand = u_min + (best_bi + 0.5) * bin_w
                    else:
                        u_cand = u_nom
                    if all(abs(u_cand - ex) >= 7.5 for ex in filled_cuts):
                        filled_cuts.append(u_cand)
        cuts = sorted(filled_cuts)

    # Preserve L/U/T compound footprints if no party-wall splits were found on a low-rectangularity block
    if not cuts and raw_rect < 0.72:
        return None

    # Emit crisp flush-touching straight-facade 4-corner unit rectangles
    v_lo_med, v_hi_med = np.percentile(v_coords, [3.0, 97.0])
    v_lo_med = float(v_lo_med)
    v_hi_med = float(v_hi_med)
    boundaries = [u_min] + cuts + [u_max]
    unit_out: List[Tuple[QgsGeometry, float]] = []
    theta_mod90 = ang_u % 90.0

    for i in range(len(boundaries) - 1):
        ua, ub = boundaries[i], boundaries[i + 1]
        in_unit = (u_coords >= ua) & (u_coords <= ub)
        if np.count_nonzero(in_unit) >= 12:
            v_lo_k, v_hi_k = np.percentile(v_coords[in_unit], [4.0, 96.0])
            v_lo_k = float(v_lo_k)
            v_hi_k = float(v_hi_k)
            if abs(v_lo_k - v_lo_med) <= 1.5:
                v_lo_k = v_lo_med
            if abs(v_hi_k - v_hi_med) <= 1.5:
                v_hi_k = v_hi_med
        else:
            v_lo_k, v_hi_k = v_lo_med, v_hi_med

        if (v_hi_k - v_lo_k) < 4.5 or (ub - ua) < 4.5:
            continue

        corners = [
            (ua, v_lo_k),
            (ub, v_lo_k),
            (ub, v_hi_k),
            (ua, v_hi_k),
        ]
        ring = [QgsPointXY(cx + cu * ux + cv * vx, cy + cu * uy + cv * vy) for cu, cv in corners]
        ring.append(QgsPointXY(ring[0].x(), ring[0].y()))
        u_geom = _sanitize_to_single_polygon(QgsGeometry.fromPolygonXY([ring]))
        if u_geom is not None and u_geom.area() >= min_bldg_area_m2:
            unit_out.append((u_geom, theta_mod90))

    return unit_out if unit_out else None


def _extract_buildings_from_ai_patch(
    patch: SampledPatch,
    veg_index: np.ndarray,
    params: ExtractionParameters,
    aoi_geom_5253: Optional[QgsGeometry] = None,
    start_id: int = 1,
    progress_cb=None,
) -> Tuple[List[ExtractedFeatureRecord], str]:
    """
    Deep-learning ONNX building footprint segmentation (HOTOSM DINOv3-S/16 + UPerNet
    or GeoBase U-Net) with:
      1. Active-mask tile skipping + boundary-carved foreground + shadow-backed concrete roof recovery
      2. Alley / tree / seam carving + pinch-neck splitting for close detached buildings
      3. Tree-shadow-immune directional 3D elevation & park-canopy verification
      4. Straight-facade row-house party-wall synthesis + rectilinear CAD regularization
    All geometries are strictly single-part EPSG:5253 polygons.
    """
    model_id = params.engine_mode if params.engine_mode in AI_MODEL_CATALOG else "ai_dinov3"
    if not is_onnxruntime_available():
        log_warning("onnxruntime is not installed in QGIS Python; falling back to spectral OBIA engine.")
        return _extract_buildings_from_patch(patch, veg_index, params, start_id=start_id), "obia_fast"

    try:
        prob_bldg, prob_edge = infer_building_maps(
            patch.rgb,
            model_id=model_id,
            progress_cb=progress_cb,
            active_mask=patch.aoi_mask,
        )
    except Exception as exc:
        log_warning(f"ONNX AI inference failed ({exc}); falling back to spectral OBIA engine.")
        return _extract_buildings_from_patch(patch, veg_index, params, start_id=start_id), "obia_fast"

    spec = AI_MODEL_CATALOG[model_id]
    base_t = float(spec["default_thresh"])
    sens_shift = (0.52 - float(params.roof_sensitivity)) * 0.42
    thresh = float(np.clip(base_t + sens_shift, 0.22, 0.78))

    gsd = max(0.5 * (patch.gsd_x + patch.gsd_y), 0.05)
    px_area = patch.gsd_x * patch.gsd_y
    grid_angle, grid_strength = estimate_urban_grid_angle(patch, veg_index)

    lum = (
        0.299 * patch.rgb[..., 0]
        + 0.587 * patch.rgb[..., 1]
        + 0.114 * patch.rgb[..., 2]
    ).astype(np.float32)
    is_shadow, shadow_t, sdx, sdy, scene_has_shadows = _estimate_scene_shadow_profile(
        lum, veg_index, patch.aoi_mask, prob_bldg, gsd
    )

    has_boundary = bool(spec.get("multi_channel_boundary", False)) and float(prob_edge.max()) > 0.02
    net_prob = np.clip(prob_bldg - (1.25 * prob_edge if has_boundary else 0.0), 0.0, 1.0)

    # Recover bright neutral grey / concrete / solar-paneled apartment roofs backed by cast shadows
    if scene_has_shadows:
        loc_mean = ndi.uniform_filter(lum, size=3)
        loc_sq = ndi.uniform_filter(lum * lum, size=3)
        loc_std = np.sqrt(np.maximum(loc_sq - loc_mean * loc_mean, 0.0))
        shadow_backed = _project_shadow_backed_roofs(
            is_shadow, lum, veg_index, shadow_t, gsd, -sdx, -sdy, patch.aoi_mask
        )
        concrete_cand = (
            shadow_backed
            * ((prob_bldg >= 0.22) & (veg_index < 0.22) & (lum >= max(0.52, shadow_t * 2.4)) & (loc_std < 0.11)).astype(np.float32)
        )
        net_prob = np.maximum(net_prob, 0.78 * concrete_cand)

    # Strict foreground mask inside AOI: carve narrow dark alleys, trees, and strong AI boundary seams
    fg = (net_prob >= thresh) & patch.aoi_mask & (veg_index < 0.52)
    alley_gap = (lum < shadow_t * 1.06) & (prob_bldg < 0.85) & (veg_index < 0.35)
    tree_gap = (veg_index >= 0.44) & (prob_bldg < 0.86)
    seam_cut = (prob_edge >= 0.115) & (prob_bldg < 0.82)
    fg = fg & (~alley_gap) & (~tree_gap) & (~seam_cut)
    fg = ndi.binary_fill_holes(fg) & patch.aoi_mask
    if not np.any(fg):
        return [], model_id

    if has_boundary:
        # HOTOSM DINOv3 boundary-carved instance separation
        core_score = np.clip(net_prob - 3.40 * prob_edge, 0.0, 1.0)
        edt_m = ndi.distance_transform_edt(fg) * gsd
        max_edt = max(float(edt_m.max()), 1.0)
        elev = (0.76 * core_score + 0.24 * np.clip(edt_m / max_edt, 0.0, 1.0)) * fg

        seed_t = float(np.clip(thresh + 0.14, 0.56, 0.80))
        seed_mask = fg & (core_score >= seed_t) & (prob_edge < 0.085)
        if gsd < 0.50:
            seed_mask = ndi.binary_opening(seed_mask, structure=np.ones((3, 3), dtype=bool))
        elif gsd < 0.65:
            seed_mask = ndi.binary_opening(seed_mask, structure=np.ones((2, 2), dtype=bool))

        raw_markers, n_raw = ndi.label(seed_mask)
        min_seed_px = max(3, int(round(params.min_bldg_area_m2 * 0.16 / max(px_area, 1e-6))))
        if n_raw > 0:
            s_cnt = np.bincount(raw_markers.ravel())
            s_keep = s_cnt >= min_seed_px
            s_keep[0] = False
            seed_mask = s_keep[raw_markers]
            markers, n_seeds = ndi.label(seed_mask)
        else:
            markers = np.zeros_like(fg, dtype=np.int32)
            n_seeds = 0

        if n_seeds > 0:
            labels = markers.astype(np.int32).copy()
            for lv in np.linspace(0.95, 0.0, 24):
                subm = fg & (elev >= float(lv))
                unlab = subm & (labels == 0)
                if np.any(unlab) and np.any(labels > 0):
                    idx = ndi.distance_transform_edt(
                        labels == 0, return_distances=False, return_indices=True
                    )
                    nearest = labels[idx[0], idx[1]]
                    cc, _ = ndi.label(subm)
                    s_cc = np.unique(cc[labels > 0])
                    valid_f = unlab & np.isin(cc, s_cc)
                    labels[valid_f] = nearest[valid_f]

            unseeded = fg & (labels == 0)
            if np.any(unseeded):
                ex_lbl, n_ex = ndi.label(unseeded)
                if n_ex > 0:
                    labels = np.where(ex_lbl > 0, ex_lbl + int(labels.max()), labels).astype(np.int32)
        else:
            labels, _ = ndi.label(fg)

        # Secondary pinch-neck splitter for close separate blocks connected by a narrow waist
        labels = _split_pinched_building_components(
            labels, prob_bldg, prob_edge, gsd, params.min_bldg_area_m2
        )
    else:
        labels = _split_touching_roof_blobs(fg, net_prob, thresh, gsd, params.min_bldg_area_m2)

    if int(labels.max()) == 0:
        return [], model_id

    min_px = max(2, int(math.floor(params.min_bldg_area_m2 * 0.55 / max(px_area, 1e-6))))
    counts = np.bincount(labels.ravel())
    keep_lut = counts >= min_px
    keep_lut[0] = False
    labels = np.where(keep_lut[labels], labels, 0).astype(np.int32)

    raw_polys = _polygonize_label_array(labels, patch.geotransform)
    if not raw_polys:
        return [], model_id

    obj_slices = ndi.find_objects(labels)
    present_lbls = [lbl for lbl, _ in raw_polys]
    mean_probs = ndi.mean(np.maximum(prob_bldg, net_prob), labels=labels, index=present_lbls)

    records: List[ExtractedFeatureRecord] = []
    next_id = start_id

    for (lbl, raw_geom), mean_p in zip(raw_polys, mean_probs):
        area_raw = raw_geom.area()
        if area_raw < params.min_bldg_area_m2 * 0.78 or area_raw > params.max_bldg_area_m2:
            continue

        obb_res = raw_geom.orientedMinimumBoundingBox()
        obb_area = max(float(obb_res[1] or area_raw), 1e-6)
        raw_rect = min(1.0, area_raw / obb_area)
        sl = obj_slices[lbl - 1] if 0 <= (lbl - 1) < len(obj_slices) else None
        p_val = float(mean_p) if np.isfinite(mean_p) else 0.75

        # Strictly verify real elevated 3D building (rejects sports courts, park pads, benches, trash bins)
        if not _is_verified_3d_building(
            lbl=lbl,
            sl=sl,
            labels=labels,
            fg_all=fg,
            prob_bldg=prob_bldg,
            lum=lum,
            veg_index=veg_index,
            is_shadow=is_shadow,
            aoi_mask=patch.aoi_mask,
            sdx=sdx,
            sdy=sdy,
            scene_has_shadows=scene_has_shadows,
            area_raw=area_raw,
            raw_rect=raw_rect,
            mean_p=p_val,
            gsd=gsd,
        ):
            continue

        unit_pairs: List[Tuple[QgsGeometry, float]] = []

        if params.footprint_mode in ("smart_architectural", "compact_quad"):
            row_units = _partition_and_rectilinearize_row_block(
                raw_geom=raw_geom,
                lbl=lbl,
                sl=sl,
                labels=labels,
                patch=patch,
                prob_edge=prob_edge,
                lum=lum,
                grid_angle=grid_angle,
                grid_strength=grid_strength,
                gsd=gsd,
                min_bldg_area_m2=params.min_bldg_area_m2,
            )
            if row_units:
                unit_pairs = row_units

        if not unit_pairs:
            if params.footprint_mode == "compact_quad":
                if sl is None:
                    continue
                fitted = fit_compact_building_quad(
                    labels, lbl, sl, raw_geom, patch, grid_angle, grid_strength, params, ai_precision=True
                )
                if fitted is None:
                    continue
                reg_geom, rect_score, angle_deg = fitted
            elif params.footprint_mode == "smart_architectural":
                if raw_rect >= 0.72 and sl is not None:
                    fitted = fit_compact_building_quad(
                        labels, lbl, sl, raw_geom, patch, grid_angle, grid_strength, params, ai_precision=True
                    )
                    if fitted is not None:
                        reg_geom, rect_score, angle_deg = fitted
                    else:
                        reg_geom, rect_score, angle_deg = regularize_building_footprint(
                            raw_geom, simplify_tol_m=max(0.28, params.simplify_tol_m), orthogonalize=True
                        )
                else:
                    cad_fit = _fit_rectilinear_cad_polygon(
                        labels, lbl, sl, raw_geom, patch, grid_angle, grid_strength, gsd
                    )
                    if cad_fit is not None:
                        reg_geom, rect_score, angle_deg = cad_fit
                    else:
                        reg_geom, rect_score, angle_deg = regularize_building_footprint(
                            raw_geom,
                            simplify_tol_m=max(0.28, params.simplify_tol_m),
                            orthogonalize=params.orthogonalize,
                        )
            elif params.footprint_mode == "contour":
                reg_geom, rect_score, angle_deg = regularize_building_footprint(
                    raw_geom, simplify_tol_m=max(0.22, params.simplify_tol_m * 0.8), orthogonalize=False
                )
            else:
                reg_geom, rect_score, angle_deg = regularize_building_footprint(
                    raw_geom, simplify_tol_m=max(0.28, params.simplify_tol_m), orthogonalize=params.orthogonalize
                )
            unit_pairs = [(reg_geom, angle_deg)]

        for unit_geom, u_angle_deg in unit_pairs:
            if aoi_geom_5253 is not None and not aoi_geom_5253.isEmpty():
                cent = unit_geom.centroid()
                if not aoi_geom_5253.contains(cent):
                    inter = unit_geom.intersection(aoi_geom_5253)
                    if inter is None or inter.isEmpty() or (inter.area() / max(unit_geom.area(), 1e-6)) < 0.45:
                        continue

            final_area = unit_geom.area()
            if final_area < params.min_bldg_area_m2 or final_area > params.max_bldg_area_m2:
                continue

            perim = max(unit_geom.length(), 1e-6)
            compactness = min(1.0, (4.0 * math.pi * final_area) / (perim * perim))
            u_obb = unit_geom.orientedMinimumBoundingBox()
            u_rect = min(1.0, final_area / max(float(u_obb[1] or final_area), 1e-6))
            conf = float(np.clip(0.75 * p_val + 0.25 * u_rect, 0.30, 0.99))

            records.append(
                ExtractedFeatureRecord(
                    feature_id=next_id,
                    feature_class="building",
                    geometry_5253=unit_geom,
                    area_m2=round(final_area, 2),
                    perimeter_m=round(perim, 2),
                    compactness=round(compactness, 4),
                    rectangularity=round(u_rect, 4),
                    orientation_deg=round(u_angle_deg, 2),
                    spectral_score=round(p_val, 4),
                    confidence=round(conf, 3),
                    crown_diam_m=0.0,
                )
            )
            next_id += 1

    if params.footprint_mode in ("compact_quad", "smart_architectural"):
        records = _resolve_quad_overlaps(records)

    return records, model_id


def _extract_trees_from_patch(
    patch: SampledPatch,
    veg_index: np.ndarray,
    params: ExtractionParameters,
    building_geoms: Optional[List[QgsGeometry]] = None,
    start_id: int = 1,
) -> List[ExtractedFeatureRecord]:
    """
    Delineate individual tree crowns using:
    1. Vegetation radiometric index thresholding (NDVI or ExG+VARI).
    2. Canopy texture/dome modulation + Euclidean Distance Transform (EDT).
    3. Local crown apex detection & Immersion Watershed (Vincent & Soille, 1991, DOI: 10.1109/34.87344).
    """
    valid_veg = veg_index[patch.aoi_mask & (veg_index > 0.02)]
    if valid_veg.size < 12:
        return []

    otsu_t = compute_otsu_threshold(valid_veg)
    sens_shift = (0.50 - float(params.veg_sensitivity)) * 0.34
    thresh = float(np.clip(otsu_t + sens_shift, 0.15, 0.78))

    gsd = max(0.5 * (patch.gsd_x + patch.gsd_y), 0.05)
    canopy_mask = (veg_index >= thresh) & patch.aoi_mask

    open_px = 1 if gsd >= 0.65 else max(2, min(5, int(round(0.6 / gsd))))
    if open_px > 1:
        canopy_mask = ndi.binary_opening(canopy_mask, structure=np.ones((open_px, open_px), dtype=bool))
    canopy_mask = ndi.binary_fill_holes(canopy_mask) & patch.aoi_mask

    if not np.any(canopy_mask):
        return []

    # Euclidean Distance Transform + spectral dome fusion for crown apex detection
    edt_m = ndi.distance_transform_edt(canopy_mask) * gsd
    edt_smooth = ndi.gaussian_filter(edt_m, sigma=max(0.8, 0.55 / gsd))
    max_edt = max(float(edt_smooth.max()), 1e-4)
    dome = 0.72 * (edt_smooth / max_edt) + 0.28 * veg_index
    dome[~canopy_mask] = 0.0

    win_px = max(3, int(round(float(params.crown_spacing_m) / gsd)))
    if win_px % 2 == 0:
        win_px += 1
    local_max = (dome == ndi.maximum_filter(dome, size=(win_px, win_px))) & canopy_mask & (edt_m >= max(0.35, 0.22 * params.crown_spacing_m))
    markers, num_seeds = ndi.label(local_max)

    if num_seeds > 0:
        # Vincent & Soille (1991) level-set immersion watershed simulation
        # Sweeps dome elevation from apex (0.96) to base (0.0), flooding connected basins symmetrically
        crown_labels = markers.astype(np.int32).copy()
        for lv in np.linspace(0.96, 0.0, 24):
            submerged = canopy_mask & (dome >= float(lv))
            unlabeled = submerged & (crown_labels == 0)
            if np.any(unlabeled) and np.any(crown_labels > 0):
                idx = ndi.distance_transform_edt(
                    crown_labels == 0, return_distances=False, return_indices=True
                )
                nearest = crown_labels[idx[0], idx[1]]
                comp, _ = ndi.label(submerged)
                seeded_comps = np.unique(comp[crown_labels > 0])
                valid_flood = unlabeled & np.isin(comp, seeded_comps)
                crown_labels[valid_flood] = nearest[valid_flood]

        unseeded_mask = canopy_mask & (crown_labels == 0)
        if np.any(unseeded_mask):
            extra_lbls, n_extra = ndi.label(unseeded_mask)
            if n_extra > 0:
                offset = int(crown_labels.max())
                crown_labels = np.where(extra_lbls > 0, extra_lbls + offset, crown_labels)
    else:
        crown_labels, _ = ndi.label(canopy_mask)

    px_area = patch.gsd_x * patch.gsd_y
    min_px = max(2, int(math.floor(params.min_crown_area_m2 * 0.65 / max(px_area, 1e-6))))
    counts = np.bincount(crown_labels.ravel())
    keep_lut = counts >= min_px
    keep_lut[0] = False
    crown_labels = np.where(keep_lut[crown_labels], crown_labels, 0).astype(np.int32)

    raw_polys = _polygonize_label_array(crown_labels, patch.geotransform)
    present_lbls = [lbl for lbl, _ in raw_polys]
    mean_veg_scores = (
        ndi.mean(veg_index, labels=crown_labels, index=present_lbls) if present_lbls else []
    )

    bldg_sidx = QgsSpatialIndex() if building_geoms else None
    if bldg_sidx is not None and building_geoms:
        for b_i, bg in enumerate(building_geoms):
            if bg is not None and not bg.isEmpty():
                bf = QgsFeature(b_i)
                bf.setGeometry(bg)
                bldg_sidx.addFeature(bf)

    records: List[ExtractedFeatureRecord] = []
    next_id = start_id

    for (lbl, raw_geom), mean_v in zip(raw_polys, mean_veg_scores):
        geom = raw_geom
        if bldg_sidx is not None and building_geoms:
            hits = bldg_sidx.intersects(geom.boundingBox())
            if hits:
                for hi in hits:
                    bg = building_geoms[hi]
                    if geom.intersects(bg):
                        diff = _sanitize_to_single_polygon(geom.difference(bg))
                        if diff is None:
                            geom = None
                            break
                        geom = diff
                if geom is None:
                    continue

        # Smooth stair-step pixel edges into organic tree crown contours
        smooth_r = max(0.18, 0.65 * gsd)
        smoothed = _sanitize_to_single_polygon(geom.buffer(smooth_r, 8).buffer(-smooth_r, 8))
        if smoothed is not None and smoothed.area() > 0.5 * geom.area():
            geom = smoothed
        geom = _sanitize_to_single_polygon(geom.simplify(max(0.12, 0.45 * gsd)))
        if geom is None:
            continue

        area_m2 = geom.area()
        if area_m2 < params.min_crown_area_m2 or area_m2 > 6500.0:
            continue

        perim = max(geom.length(), 1e-6)
        circularity = min(1.0, (4.0 * math.pi * area_m2) / (perim * perim))
        # Reject ultra-narrow grass roadside strips (trees & shrub clusters have higher circularity)
        if area_m2 > 90.0 and circularity < 0.14:
            continue

        obb_res = geom.orientedMinimumBoundingBox()
        obb_area = max(float(obb_res[1] or area_m2), 1e-6)
        rect_score = min(1.0, area_m2 / obb_area)
        angle_deg = float(obb_res[2] or 0.0)
        diam_m = 2.0 * math.sqrt(area_m2 / math.pi)
        v_score = float(mean_v) if np.isfinite(mean_v) else 0.5
        conf = float(np.clip(0.65 * min(1.0, v_score / max(thresh, 0.15)) + 0.35 * min(1.0, circularity / 0.65), 0.25, 0.99))

        records.append(
            ExtractedFeatureRecord(
                feature_id=next_id,
                feature_class="tree_crown",
                geometry_5253=geom,
                area_m2=round(area_m2, 2),
                perimeter_m=round(perim, 2),
                compactness=round(circularity, 4),
                rectangularity=round(rect_score, 4),
                orientation_deg=round(angle_deg, 2),
                spectral_score=round(v_score, 4),
                confidence=round(conf, 3),
                crown_diam_m=round(diam_m, 2),
            )
        )
        next_id += 1

    return records


def _deduplicate_overlapping_records(
    records: List[ExtractedFeatureRecord],
    iou_threshold: float = 0.40,
) -> List[ExtractedFeatureRecord]:
    """Deduplicate features along tile chunk overlaps in O(N log N) via QgsSpatialIndex."""
    if len(records) <= 1:
        return records
    ordered = sorted(records, key=lambda r: (r.confidence, r.area_m2), reverse=True)
    kept: List[ExtractedFeatureRecord] = []
    sidx = QgsSpatialIndex()

    for cand in ordered:
        c_bbox = cand.geometry_5253.boundingBox()
        duplicate = False
        for hit_id in sidx.intersects(c_bbox):
            existing = kept[hit_id]
            inter = cand.geometry_5253.intersection(existing.geometry_5253)
            if inter is not None and not inter.isEmpty():
                ia = inter.area()
                min_a = max(min(cand.area_m2, existing.area_m2), 1e-6)
                if (ia / min_a) >= iou_threshold:
                    duplicate = True
                    break
        if not duplicate:
            fid = len(kept)
            kept.append(cand)
            feat = QgsFeature(fid)
            feat.setGeometry(cand.geometry_5253)
            sidx.addFeature(feat)

    for idx, rec in enumerate(kept, start=1):
        rec.feature_id = idx
    return kept


def run_extraction_pipeline(
    raster_layer: QgsRasterLayer,
    aoi_geom_5253: QgsGeometry,
    params: ExtractionParameters,
    progress_cb=None,
) -> ExtractionSynthesisResult:
    """
    Execute full EPSG:5253 chunked satellite extraction and compute the
    Urban Land-Cover & Green Balance Synthesis Matrix (Academic Rule 3).
    """
    if raster_layer is None or not raster_layer.isValid():
        raise ValueError("Invalid raster layer provided to run_extraction_pipeline.")
    if aoi_geom_5253 is None or aoi_geom_5253.isEmpty() or aoi_geom_5253.area() <= 0.0:
        raise ValueError("Invalid or empty EPSG:5253 study area geometry.")

    aoi_area_m2 = float(aoi_geom_5253.area())
    bbox = aoi_geom_5253.boundingBox()
    use_ai = (
        params.extract_buildings
        and getattr(params, "engine_mode", "ai_dinov3") in AI_MODEL_CATALOG
        and is_onnxruntime_available()
    )

    if use_ai:
        # Neural models (DINOv3 / U-Net) require ~90m spatial context on micro-parcels
        # and scale cleanly up to city/metropolitan extents by capping total pixel span
        # to <= ~2800 px (max ~9 chunks of 1024 px -> bounded RAM & bounded runtime).
        pad_x = max(6.0, 0.5 * max(0.0, 90.0 - bbox.width()))
        pad_y = max(6.0, 0.5 * max(0.0, 90.0 - bbox.height()))
        padded_ext = QgsRectangle(
            bbox.xMinimum() - pad_x,
            bbox.yMinimum() - pad_y,
            bbox.xMaximum() + pad_x,
            bbox.yMaximum() + pad_y,
        )
        max_span = max(bbox.width(), bbox.height(), 1.0)
        if getattr(params, "auto_scale_gsd", True):
            if max_span <= 650.0:
                effective_gsd = 0.32
            elif max_span <= 1300.0:
                effective_gsd = 0.42
            elif max_span <= 2500.0:
                effective_gsd = round(max(0.55, max_span / 2400.0), 3)
            else:
                # City / metropolitan scale (e.g. 5 km - 50 km): keep AI grid <= 2x2 chunks (<= 1800 px)
                effective_gsd = round(max(1.10, max_span / 1800.0), 3)
        else:
            effective_gsd = resolve_adaptive_gsd(bbox, params.gsd_m, auto_scale=False, max_tile_px=1024)
            # Even in manual mode, cap AI total span to <= 3800 px (~16 chunks) to prevent OOM/hang
            if (max_span / max(effective_gsd, 0.05)) > 3800.0:
                effective_gsd = round(max_span / 3600.0, 3)
                log_info(
                    f"Raised AI GSD to {effective_gsd:.2f} m/px for city-scale memory & latency safety."
                )
        chunk_max_px = 1024
        chunk_overlap_m = max(16.0, 12.0 * effective_gsd)
    else:
        pad_m = 2.5
        padded_ext = QgsRectangle(
            bbox.xMinimum() - pad_m,
            bbox.yMinimum() - pad_m,
            bbox.xMaximum() + pad_m,
            bbox.yMaximum() + pad_m,
        )
        effective_gsd = resolve_adaptive_gsd(
            bbox,
            params.gsd_m,
            auto_scale=getattr(params, "auto_scale_gsd", True),
            max_tile_px=1600,
        )
        chunk_max_px = 1600
        chunk_overlap_m = 6.0

    chunks = list(
        iter_chunk_extents_epsg5253(
            padded_ext, effective_gsd, max_tile_px=chunk_max_px, overlap_m=chunk_overlap_m
        )
    )
    all_buildings: List[ExtractedFeatureRecord] = []
    all_trees: List[ExtractedFeatureRecord] = []
    used_nir_any = False
    actual_engine_used = "obia_fast"
    sampled_gsd = float(effective_gsd)

    for idx, chunk_rect in enumerate(chunks):
        chunk_base_pct = 10 + 75 * (idx / max(len(chunks), 1))
        chunk_span_pct = 75.0 / max(len(chunks), 1)
        if progress_cb is not None:
            progress_cb(int(chunk_base_pct))

        chunk_geom = QgsGeometry.fromRect(chunk_rect).intersection(aoi_geom_5253)
        if chunk_geom is None or chunk_geom.isEmpty() or chunk_geom.area() <= 0.1:
            continue

        patch = sample_raster_patch_epsg5253(
            raster_layer=raster_layer,
            window_5253=chunk_rect,
            gsd_m=effective_gsd,
            aoi_geom_5253=aoi_geom_5253,
            max_dim=MAX_TILE_DIM,
        )
        sampled_gsd = 0.5 * (patch.gsd_x + patch.gsd_y)
        veg_idx, has_nir = compute_vegetation_index(patch)
        used_nir_any = used_nir_any or has_nir

        chunk_bldgs: List[ExtractedFeatureRecord] = []
        if params.extract_buildings:
            if use_ai:
                sub_cb = (
                    (lambda p, b=chunk_base_pct, s=chunk_span_pct: progress_cb(int(b + s * 0.85 * (p / 100.0))))
                    if progress_cb is not None
                    else None
                )
                chunk_bldgs, actual_engine_used = _extract_buildings_from_ai_patch(
                    patch,
                    veg_idx,
                    params,
                    aoi_geom_5253=aoi_geom_5253,
                    start_id=len(all_buildings) + 1,
                    progress_cb=sub_cb,
                )
            else:
                chunk_bldgs = _extract_buildings_from_patch(
                    patch, veg_idx, params, start_id=len(all_buildings) + 1
                )
                actual_engine_used = "obia_fast"
            all_buildings.extend(chunk_bldgs)

        if params.extract_trees:
            b_geoms = [b.geometry_5253 for b in chunk_bldgs] if chunk_bldgs else None
            chunk_trees = _extract_trees_from_patch(
                patch, veg_idx, params, building_geoms=b_geoms, start_id=len(all_trees) + 1
            )
            all_trees.extend(chunk_trees)

        del patch, veg_idx
        if len(chunks) > 2 and (idx % 2 == 1):
            gc.collect()

    if len(chunks) > 1:
        all_buildings = _deduplicate_overlapping_records(all_buildings, iou_threshold=0.40)
        all_trees = _deduplicate_overlapping_records(all_trees, iou_threshold=0.45)

    # Overview preview patch tightly framing the user's AOI (capped at 900 px)
    preview_ext = QgsRectangle(
        bbox.xMinimum() - 3.0,
        bbox.yMinimum() - 3.0,
        bbox.xMaximum() + 3.0,
        bbox.yMaximum() + 3.0,
    )
    preview_patch = sample_raster_patch_epsg5253(
        raster_layer=raster_layer,
        window_5253=preview_ext,
        gsd_m=max(effective_gsd, max(preview_ext.width(), preview_ext.height()) / 900.0),
        aoi_geom_5253=aoi_geom_5253,
        max_dim=900,
    )

    if progress_cb is not None:
        progress_cb(95)

    # Academic Rule 3: Urban Land-Cover & Green Balance Synthesis Matrix (No Orphan Analysis)
    built_area_m2 = sum(b.area_m2 for b in all_buildings)
    canopy_area_m2 = sum(t.area_m2 for t in all_trees)
    bcr_taks = min(1.0, built_area_m2 / max(aoi_area_m2, 1e-6))
    canopy_ratio = min(1.0, canopy_area_m2 / max(aoi_area_m2, 1e-6))
    green_to_built = canopy_area_m2 / max(built_area_m2, 1.0) if built_area_m2 > 0 else canopy_area_m2
    open_pervious = max(0.0, 1.0 - bcr_taks - canopy_ratio)

    if progress_cb is not None:
        progress_cb(100)

    return ExtractionSynthesisResult(
        buildings=all_buildings,
        trees=all_trees,
        aoi_area_m2=round(aoi_area_m2, 2),
        built_area_m2=round(built_area_m2, 2),
        canopy_area_m2=round(canopy_area_m2, 2),
        bcr_taks=round(bcr_taks, 4),
        canopy_ratio=round(canopy_ratio, 4),
        green_to_built_ratio=round(green_to_built, 4),
        open_pervious_ratio=round(open_pervious, 4),
        used_nir=used_nir_any,
        used_ai_engine=actual_engine_used,
        sampled_gsd_m=round(sampled_gsd, 3),
        crs_authid=MANDATORY_CRS_AUTHID,
        preview_patch=preview_patch,
    )
