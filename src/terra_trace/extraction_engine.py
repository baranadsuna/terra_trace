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

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from osgeo import gdal, ogr, osr
from scipy import ndimage as ndi

gdal.DontUseExceptions()

from qgis.core import (
    QgsGeometry,
    QgsPointXY,
    QgsRasterLayer,
    QgsRectangle,
)

from .raster_sampler import (
    MANDATORY_CRS_AUTHID,
    MANDATORY_EPSG_INT,
    MAX_TILE_DIM,
    SampledPatch,
    iter_chunk_extents_epsg5253,
    sample_raster_patch_epsg5253,
)


@dataclass
class ExtractionParameters:
    """User-auditable remote sensing and geometric parameters (Academic Rule 5)."""

    extract_buildings: bool = True
    extract_trees: bool = True
    profile_mode: str = "auto"           # "auto" | "urban_dense" | "suburban"
    gsd_m: float = 0.30
    # Building parameters
    min_bldg_area_m2: float = 18.0
    max_bldg_area_m2: float = 25000.0
    roof_sensitivity: float = 0.52       # [0.10, 0.90] higher -> detects subtler roofs
    orthogonalize: bool = True
    simplify_tol_m: float = 0.35
    # Tree parameters
    veg_sensitivity: float = 0.52        # [0.10, 0.90] higher -> detects sparser canopy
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
    sampled_gsd_m: float = 0.30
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


def compute_building_evidence(
    patch: SampledPatch,
    veg_index: np.ndarray,
    profile_mode: str = "auto",
) -> np.ndarray:
    """
    Compute multiscale OBIA Building Evidence Index in [0, 1] combining:
    1. Multiscale Morphological Building Index (MBI) white top-hat DMP (Huang & Zhang, 2011).
    2. Terracotta / clay roof chromaticity + bright concrete/metal roof planar homogeneity.
    3. Cast-shadow adjacency spatial boost & vegetation/water/asphalt suppression.
    """
    eps = 1e-6
    r = patch.rgb[..., 0]
    g = patch.rgb[..., 1]
    b = patch.rgb[..., 2]
    gsd = max(0.5 * (patch.gsd_x + patch.gsd_y), 0.05)

    # 1. Brightness & Multiscale White Top-Hat MBI (scales: 5 m, 12 m, 24 m)
    b_max = np.maximum(np.maximum(r, g), b)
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
    mbi_norm = np.clip((mbi - 0.03) / max(mbi_p98, 0.20), 0.0, 1.0)

    # 2. Terracotta / red-tile chromatic cue (Anatolian & Mediterranean roofs)
    terra_raw = 0.65 * ((r - g) / (r + g + eps)) + 0.35 * ((r - b) / (r + b + eps))
    terra_norm = np.clip((terra_raw - 0.05) / 0.24, 0.0, 1.0) * (r > 0.20).astype(np.float32)

    # 3. Concrete / membrane / bright roof planar cue (must stand clearly above scene median ground)
    valid_bmax = b_max[patch.aoi_mask]
    scene_med = float(np.median(valid_bmax)) if valid_bmax.size > 16 else 0.45
    bright_floor = max(0.45, min(0.72, scene_med + 0.14))
    local_mean = ndi.uniform_filter(b_max, size=3)
    local_sq = ndi.uniform_filter(b_max * b_max, size=3)
    local_std = np.sqrt(np.maximum(local_sq - local_mean * local_mean, 0.0))
    homogeneity = np.clip(1.0 - (local_std / 0.14), 0.0, 1.0)
    bright_roof = np.clip((b_max - bright_floor) / max(0.92 - bright_floor, 0.18), 0.0, 1.0) * (0.45 + 0.55 * homogeneity)

    # 4. Cast-shadow adjacency boost (dark low-luminance regions next to elevated roofs)
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    valid_lum = lum[patch.aoi_mask]
    shadow_q = float(np.percentile(valid_lum, 16.0)) if valid_lum.size > 16 else 0.16
    shadow_thresh = min(max(shadow_q, 0.08), 0.24)
    shadow_mask = (lum < shadow_thresh) & (veg_index < 0.35) & patch.aoi_mask
    dil_px = max(2, min(25, int(round(3.5 / gsd))))
    near_shadow = ndi.binary_dilation(shadow_mask, iterations=dil_px).astype(np.float32)

    # Profile weighting
    if profile_mode == "urban_dense":
        roof_core = np.maximum(0.55 * mbi_norm + 0.45 * bright_roof, 0.88 * terra_norm + 0.22 * mbi_norm)
    elif profile_mode == "suburban":
        roof_core = np.maximum(0.60 * mbi_norm + 0.40 * bright_roof, 0.82 * terra_norm + 0.25 * mbi_norm)
    else:
        roof_core = np.maximum(0.52 * mbi_norm + 0.48 * bright_roof, 0.85 * terra_norm + 0.24 * mbi_norm)

    evidence = roof_core * (0.86 + 0.18 * near_shadow)

    # Suppress vegetation, water bodies, and dark asphalt/shadows directly
    water_mask = (b > r + 0.05) & (b > g + 0.02) & (lum < 0.42)
    dark_asphalt = (lum < shadow_thresh * 1.15) & (terra_norm < 0.15)
    neutral_grey_road = (np.abs(r - g) < 0.035) & (np.abs(g - b) < 0.045) & (b_max < 0.48) & (mbi_norm < 0.28)

    evidence = evidence * np.clip(1.0 - 1.35 * veg_index, 0.0, 1.0)
    evidence[water_mask | dark_asphalt] = 0.0
    evidence[neutral_grey_road] *= 0.35
    evidence[~patch.aoi_mask] = 0.0
    return np.clip(evidence, 0.0, 1.0).astype(np.float32)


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
        if not merged.isGeosValid():
            merged = merged.makeValid()
        if merged is not None and not merged.isEmpty():
            results.append((lbl, merged))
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
        poly = obb_geom.asPolygon()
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
    poly_rings = local_geom.asPolygon()
    if not poly_rings and local_geom.isMultipart():
        mpoly = local_geom.asMultiPolygon()
        if mpoly:
            poly_rings = max(mpoly, key=lambda rings: QgsGeometry.fromPolygonXY(rings).area())

    if poly_rings:
        new_rings = [_orthogonalize_ring(r, max(0.45, simplify_tol_m * 1.4)) for r in poly_rings]
        if len(new_rings[0]) >= 4:
            ortho_geom = QgsGeometry.fromPolygonXY(new_rings)
            if not ortho_geom.isGeosValid():
                ortho_geom = ortho_geom.makeValid()
            if ortho_geom is not None and not ortho_geom.isEmpty() and ortho_geom.area() > 0.5 * orig_area:
                ortho_geom.rotate(obb_angle, pivot)
                return ortho_geom, rectangularity, obb_angle

    return simp, rectangularity, obb_angle


def _extract_buildings_from_patch(
    patch: SampledPatch,
    veg_index: np.ndarray,
    params: ExtractionParameters,
    start_id: int = 1,
) -> List[ExtractedFeatureRecord]:
    """Segment, filter, and orthogonalize building footprints on a single EPSG:5253 patch."""
    evidence = compute_building_evidence(patch, veg_index, profile_mode=params.profile_mode)
    valid_ev = evidence[patch.aoi_mask & (evidence > 0.02)]
    if valid_ev.size < 16:
        return []

    otsu_t = compute_otsu_threshold(valid_ev)
    # Blend Otsu automatic threshold with user sensitivity (higher sensitivity -> lower threshold)
    sens_shift = (0.50 - float(params.roof_sensitivity)) * 0.36
    thresh = float(np.clip(otsu_t + sens_shift, 0.14, 0.78))

    gsd = max(0.5 * (patch.gsd_x + patch.gsd_y), 0.05)
    mask = (evidence >= thresh) & patch.aoi_mask

    # Morphological cleanup scaled to meters
    open_px = max(2, min(7, int(round(0.8 / gsd))))
    close_px = max(3, min(9, int(round(1.3 / gsd))))
    mask = ndi.binary_opening(mask, structure=np.ones((open_px, open_px), dtype=bool))
    mask = ndi.binary_closing(mask, structure=np.ones((close_px, close_px), dtype=bool))
    mask = ndi.binary_fill_holes(mask) & patch.aoi_mask

    labels, num_labels = ndi.label(mask)
    if num_labels == 0:
        return []

    # Fast pixel-count pre-filter before GDAL polygonize
    px_area = patch.gsd_x * patch.gsd_y
    min_px = max(4, int(math.floor(params.min_bldg_area_m2 * 0.65 / max(px_area, 1e-6))))
    counts = np.bincount(labels.ravel())
    keep_lut = counts >= min_px
    keep_lut[0] = False
    labels = np.where(keep_lut[labels], labels, 0).astype(np.int32)

    raw_polys = _polygonize_label_array(labels, patch.geotransform)
    records: List[ExtractedFeatureRecord] = []
    next_id = start_id

    # Mean evidence per label in O(N) via ndimage.mean
    present_lbls = [lbl for lbl, _ in raw_polys]
    mean_scores = (
        ndi.mean(evidence, labels=labels, index=present_lbls) if present_lbls else []
    )

    for (lbl, raw_geom), mean_ev in zip(raw_polys, mean_scores):
        area_raw = raw_geom.area()
        if area_raw < params.min_bldg_area_m2 or area_raw > params.max_bldg_area_m2:
            continue

        obb_res = raw_geom.orientedMinimumBoundingBox()
        obb_w = float(obb_res[3]) if obb_res[3] else 1.0
        obb_h = float(obb_res[4]) if obb_res[4] else 1.0
        elongation = max(obb_w, obb_h) / max(min(obb_w, obb_h), 0.1)
        obb_area = max(float(obb_res[1] or area_raw), 1e-6)
        raw_rect = area_raw / obb_area

        # Reject thin winding road segments (high elongation + low rectangularity)
        if elongation > 8.5 and raw_rect < 0.36:
            continue
        if raw_rect < 0.22:
            continue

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

    return records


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

    open_px = max(2, min(5, int(round(0.6 / gsd))))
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
    min_px = max(3, int(math.floor(params.min_crown_area_m2 * 0.70 / max(px_area, 1e-6))))
    counts = np.bincount(crown_labels.ravel())
    keep_lut = counts >= min_px
    keep_lut[0] = False
    crown_labels = np.where(keep_lut[crown_labels], crown_labels, 0).astype(np.int32)

    raw_polys = _polygonize_label_array(crown_labels, patch.geotransform)
    present_lbls = [lbl for lbl, _ in raw_polys]
    mean_veg_scores = (
        ndi.mean(veg_index, labels=crown_labels, index=present_lbls) if present_lbls else []
    )

    bldg_union = QgsGeometry.unaryUnion(building_geoms) if building_geoms else None
    records: List[ExtractedFeatureRecord] = []
    next_id = start_id

    for (lbl, raw_geom), mean_v in zip(raw_polys, mean_veg_scores):
        geom = raw_geom
        if bldg_union is not None and not bldg_union.isEmpty() and geom.intersects(bldg_union):
            diff = geom.difference(bldg_union)
            if diff is None or diff.isEmpty():
                continue
            geom = diff

        # Smooth stair-step pixel edges into organic tree crown contours
        smooth_r = max(0.18, 0.65 * gsd)
        smoothed = geom.buffer(smooth_r, 8).buffer(-smooth_r, 8)
        if smoothed is not None and not smoothed.isEmpty() and smoothed.area() > 0.5 * geom.area():
            geom = smoothed
        geom = geom.simplify(max(0.12, 0.45 * gsd))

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
    """Deduplicate features along tile chunk overlaps while re-indexing sequential IDs."""
    if len(records) <= 1:
        return records
    ordered = sorted(records, key=lambda r: (r.confidence, r.area_m2), reverse=True)
    kept: List[ExtractedFeatureRecord] = []
    for cand in ordered:
        c_bbox = cand.geometry_5253.boundingBox()
        duplicate = False
        for existing in kept:
            if not c_bbox.intersects(existing.geometry_5253.boundingBox()):
                continue
            inter = cand.geometry_5253.intersection(existing.geometry_5253)
            if inter is not None and not inter.isEmpty():
                ia = inter.area()
                min_a = max(min(cand.area_m2, existing.area_m2), 1e-6)
                if (ia / min_a) >= iou_threshold:
                    duplicate = True
                    break
        if not duplicate:
            kept.append(cand)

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
    pad_m = 2.5
    padded_ext = QgsRectangle(
        bbox.xMinimum() - pad_m,
        bbox.yMinimum() - pad_m,
        bbox.xMaximum() + pad_m,
        bbox.yMaximum() + pad_m,
    )

    chunks = list(iter_chunk_extents_epsg5253(padded_ext, params.gsd_m, max_tile_px=MAX_TILE_DIM))
    all_buildings: List[ExtractedFeatureRecord] = []
    all_trees: List[ExtractedFeatureRecord] = []
    used_nir_any = False
    sampled_gsd = float(params.gsd_m)

    for idx, chunk_rect in enumerate(chunks):
        if progress_cb is not None:
            pct = int(10 + 75 * (idx / max(len(chunks), 1)))
            progress_cb(pct)

        chunk_geom = QgsGeometry.fromRect(chunk_rect).intersection(aoi_geom_5253)
        if chunk_geom is None or chunk_geom.isEmpty() or chunk_geom.area() <= 0.1:
            continue

        patch = sample_raster_patch_epsg5253(
            raster_layer=raster_layer,
            window_5253=chunk_rect,
            gsd_m=params.gsd_m,
            aoi_geom_5253=aoi_geom_5253,
            max_dim=MAX_TILE_DIM,
        )
        sampled_gsd = 0.5 * (patch.gsd_x + patch.gsd_y)
        veg_idx, has_nir = compute_vegetation_index(patch)
        used_nir_any = used_nir_any or has_nir

        chunk_bldgs: List[ExtractedFeatureRecord] = []
        if params.extract_buildings:
            chunk_bldgs = _extract_buildings_from_patch(
                patch, veg_idx, params, start_id=len(all_buildings) + 1
            )
            all_buildings.extend(chunk_bldgs)

        if params.extract_trees:
            b_geoms = [b.geometry_5253 for b in chunk_bldgs] if chunk_bldgs else None
            chunk_trees = _extract_trees_from_patch(
                patch, veg_idx, params, building_geoms=b_geoms, start_id=len(all_trees) + 1
            )
            all_trees.extend(chunk_trees)

    if len(chunks) > 1:
        all_buildings = _deduplicate_overlapping_records(all_buildings, iou_threshold=0.40)
        all_trees = _deduplicate_overlapping_records(all_trees, iou_threshold=0.45)

    # Overview preview patch capped at 900 px for fast UI rendering
    preview_patch = sample_raster_patch_epsg5253(
        raster_layer=raster_layer,
        window_5253=padded_ext,
        gsd_m=max(params.gsd_m, max(padded_ext.width(), padded_ext.height()) / 900.0),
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
        sampled_gsd_m=round(sampled_gsd, 3),
        crs_authid=MANDATORY_CRS_AUTHID,
        preview_patch=preview_patch,
    )
