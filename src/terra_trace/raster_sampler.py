# -*- coding: utf-8 -*-
"""
TerraTrace - Dual-Path EPSG:5253 Satellite & Orthophoto Windowed Sampler.

Supports:
1. Local GeoTIFF / JP2 / VRT multi-band imagery via windowed GDAL Warp in /vsimem/
   (preserves Red, Green, Blue, and Near-Infrared Band 4 when available, using
   chunked tiles to guarantee low RAM usage on 16 GB workstations).
2. Live XYZ / WMS / WMTS / Cloud Tile raster layers via headless PyQGIS
   QgsMapSettings + QgsMapRendererSequentialJob rendered directly in EPSG:5253.
3. Exact polygon AOI pixel masking via OGR/GDAL in-memory rasterization.
"""

import math
import os
import uuid
from dataclasses import dataclass
from typing import Iterator, List, Optional, Tuple

import numpy as np
from osgeo import gdal, ogr, osr

gdal.DontUseExceptions()

from qgis.PyQt.QtCore import QSize
from qgis.PyQt.QtGui import QColor, QImage
from qgis.core import (
    QgsCoordinateReferenceSystem,
    QgsGeometry,
    QgsMapRendererSequentialJob,
    QgsMapSettings,
    QgsRasterLayer,
    QgsRectangle,
)

from .qt_compat import IMAGE_ARGB32, log_info, log_warning

MANDATORY_CRS_AUTHID = "EPSG:5253"
MANDATORY_EPSG_INT = 5253
MAX_TILE_DIM = 2048  # Memory-safe chunk size (2048 x 2048 px per window)


@dataclass
class SampledPatch:
    """Normalized radiometric patch in EPSG:5253 planar coordinates."""

    rgb: np.ndarray                 # float32 (H, W, 3) in [0.0, 1.0]
    nir: Optional[np.ndarray]       # float32 (H, W) raw/normalized NIR or None
    raw_red: Optional[np.ndarray]   # float32 (H, W) unstretched Red for exact NDVI
    aoi_mask: np.ndarray            # bool (H, W) True inside user AOI & valid data
    geotransform: Tuple[float, float, float, float, float, float]
    gsd_x: float
    gsd_y: float
    extent_5253: QgsRectangle
    crs_authid: str = MANDATORY_CRS_AUTHID


def _robust_normalize(band: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Normalize arbitrary bit-depth raster band (uint8/uint16/float32) into [0, 1] float32."""
    arr = band.astype(np.float32, copy=False)
    valid_vals = arr[valid_mask]
    if valid_vals.size == 0:
        return np.zeros_like(arr, dtype=np.float32)

    vmin = float(np.nanmin(valid_vals))
    vmax = float(np.nanmax(valid_vals))
    # Standard 8-bit imagery keeps true [0, 255] radiometric proportions
    if vmin >= 0.0 and vmax <= 255.0 and vmax > 1.5:
        return np.clip(arr / 255.0, 0.0, 1.0)
    if vmin >= 0.0 and vmax <= 1.0 and vmax > 0.01:
        return np.clip(arr, 0.0, 1.0)

    p1, p99 = np.nanpercentile(valid_vals, [1.0, 99.2])
    denom = max(float(p99 - p1), 1e-6)
    return np.clip((arr - float(p1)) / denom, 0.0, 1.0)


def rasterize_aoi_mask_epsg5253(
    aoi_geom_5253: QgsGeometry,
    width: int,
    height: int,
    geotransform: Tuple[float, float, float, float, float, float],
) -> np.ndarray:
    """Rasterize an EPSG:5253 polygon QgsGeometry onto a (height, width) boolean mask."""
    if aoi_geom_5253 is None or aoi_geom_5253.isEmpty():
        return np.ones((height, width), dtype=bool)

    wkt = aoi_geom_5253.asWkt()
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(MANDATORY_EPSG_INT)

    mem_vec_drv = ogr.GetDriverByName("MEM") or ogr.GetDriverByName("Memory")
    vec_ds = mem_vec_drv.CreateDataSource(f"aoi_{uuid.uuid4().hex}")
    vec_lyr = vec_ds.CreateLayer("aoi", srs, ogr.wkbPolygon)
    feat = ogr.Feature(vec_lyr.GetLayerDefn())
    ogr_geom = ogr.CreateGeometryFromWkt(wkt)
    if ogr_geom is None:
        return np.ones((height, width), dtype=bool)
    feat.SetGeometry(ogr_geom)
    vec_lyr.CreateFeature(feat)
    feat = None

    mem_ras_drv = gdal.GetDriverByName("MEM")
    ras_ds = mem_ras_drv.Create("", int(width), int(height), 1, gdal.GDT_Byte)
    ras_ds.SetGeoTransform(geotransform)
    ras_ds.SetProjection(srs.ExportToWkt())
    band = ras_ds.GetRasterBand(1)
    band.Fill(0)
    gdal.RasterizeLayer(ras_ds, [1], vec_lyr, burn_values=[1], options=["ALL_TOUCHED=TRUE"])
    mask = band.ReadAsArray().astype(bool)
    ras_ds = None
    vec_ds = None
    return mask


def resolve_adaptive_gsd(
    aoi_extent_5253: QgsRectangle,
    requested_gsd: float,
    auto_scale: bool = True,
    max_tile_px: int = 1600,
) -> float:
    """
    Resolve an effective planar GSD (m/px) across micro-parcel, neighborhood,
    district, and city scales so extraction remains fast and reliable at any zoom level.
    """
    req = max(float(requested_gsd), 0.05)
    max_span = max(float(aoi_extent_5253.width()), float(aoi_extent_5253.height()), 1.0)

    if auto_scale:
        if max_span <= 80.0:
            # Micro-parcel (e.g. single house 10-80 m): sample densely so roof/crown detail is crisp
            eff = min(req, max(0.12, max_span / 320.0))
        elif max_span <= 900.0:
            # Urban block / neighborhood
            eff = min(max(req, 0.20), 0.40)
        else:
            # District / city scale: cap chunk grid to ~3x3 (4200 px span) up to 2.0 m/px
            min_gsd_for_cap = max_span / 4200.0
            eff = max(req, min(2.00, min_gsd_for_cap))
            # For huge regional extents (> 9.6 km), ensure chunk count stays <= 25
            if (max_span / eff) > (max_tile_px * 5.0):
                eff = max_span / (max_tile_px * 4.8)
        return round(float(eff), 3)

    # Even in manual mode, prevent OOM / extreme chunk counts (> 25 tiles)
    max_span_px = max_span / req
    if max_span_px > max_tile_px * 5.0:
        safe_gsd = max_span / (max_tile_px * 4.8)
        log_info(
            f"Raised manual GSD from {req:.2f} to {safe_gsd:.2f} m/px to cap tile grid <= 25 chunks."
        )
        return round(float(safe_gsd), 3)
    return round(float(req), 3)


def iter_chunk_extents_epsg5253(
    full_extent_5253: QgsRectangle,
    gsd_m: float,
    max_tile_px: int = MAX_TILE_DIM,
    overlap_m: float = 6.0,
) -> Iterator[QgsRectangle]:
    """Yield memory-bounded spatial window rectangles in EPSG:5253 with edge overlap."""
    gsd_m = max(float(gsd_m), 0.05)
    total_w_m = full_extent_5253.width()
    total_h_m = full_extent_5253.height()
    tile_span_m = max_tile_px * gsd_m

    nx = max(1, int(math.ceil(total_w_m / tile_span_m)))
    ny = max(1, int(math.ceil(total_h_m / tile_span_m)))
    step_x = total_w_m / nx
    step_y = total_h_m / ny

    for iy in range(ny):
        for ix in range(nx):
            xmin = full_extent_5253.xMinimum() + ix * step_x - (overlap_m if ix > 0 else 0.0)
            xmax = full_extent_5253.xMinimum() + (ix + 1) * step_x + (overlap_m if ix < nx - 1 else 0.0)
            ymin = full_extent_5253.yMinimum() + iy * step_y - (overlap_m if iy > 0 else 0.0)
            ymax = full_extent_5253.yMinimum() + (iy + 1) * step_y + (overlap_m if iy < ny - 1 else 0.0)
            yield QgsRectangle(xmin, ymin, xmax, ymax)


def _can_open_direct_gdal(raster_layer: QgsRasterLayer) -> Optional[str]:
    """Return filesystem/VSI path if layer is a local GDAL dataset, else None."""
    if raster_layer is None or not raster_layer.isValid():
        return None
    provider_name = (raster_layer.providerType() or "").lower()
    if provider_name != "gdal":
        return None
    src = raster_layer.source().split("|")[0].strip()
    if os.path.exists(src) or src.startswith("/vsi"):
        return src
    return None


def _sample_via_gdal_warp(
    gdal_src_path: str,
    window_5253: QgsRectangle,
    width: int,
    height: int,
    aoi_geom_5253: Optional[QgsGeometry],
) -> Optional[SampledPatch]:
    """Windowed GDAL Warp directly into EPSG:5253 /vsimem/ preserving multi-band NIR."""
    vsi_out = f"/vsimem/terratrace_warp_{uuid.uuid4().hex}.tif"
    try:
        src_ds = gdal.Open(gdal_src_path, gdal.GA_ReadOnly)
        if src_ds is None or src_ds.RasterCount < 1:
            return None

        warp_opts = gdal.WarpOptions(
            format="GTiff",
            dstSRS=MANDATORY_CRS_AUTHID,
            outputBounds=(
                window_5253.xMinimum(),
                window_5253.yMinimum(),
                window_5253.xMaximum(),
                window_5253.yMaximum(),
            ),
            width=int(width),
            height=int(height),
            resampleAlg=gdal.GRA_Bilinear,
            dstAlpha=False,
        )
        warped_ds = gdal.Warp(vsi_out, src_ds, options=warp_opts)
        src_ds = None
        if warped_ds is None:
            return None

        gt = warped_ds.GetGeoTransform()
        nbands = warped_ds.RasterCount
        raw_bands: List[np.ndarray] = []
        valid = np.ones((height, width), dtype=bool)

        read_count = min(nbands, 4)
        for b_idx in range(1, read_count + 1):
            rb = warped_ds.GetRasterBand(b_idx)
            arr = rb.ReadAsArray().astype(np.float32)
            nodata = rb.GetNoDataValue()
            if nodata is not None and not math.isnan(nodata):
                valid &= np.abs(arr - float(nodata)) > 1e-6
            valid &= np.isfinite(arr)
            raw_bands.append(arr)

        warped_ds = None

        if len(raw_bands) == 1:
            b0 = _robust_normalize(raw_bands[0], valid)
            rgb = np.stack([b0, b0, b0], axis=-1)
            raw_red = raw_bands[0]
            nir = None
        elif len(raw_bands) == 2:
            b0 = _robust_normalize(raw_bands[0], valid)
            b1 = _robust_normalize(raw_bands[1], valid)
            rgb = np.stack([b0, b1, b1], axis=-1)
            raw_red = raw_bands[0]
            nir = None
        else:
            r_norm = _robust_normalize(raw_bands[0], valid)
            g_norm = _robust_normalize(raw_bands[1], valid)
            b_norm = _robust_normalize(raw_bands[2], valid)
            rgb = np.stack([r_norm, g_norm, b_norm], axis=-1)
            raw_red = raw_bands[0]
            nir = raw_bands[3] if len(raw_bands) >= 4 else None

        # Detect all-zero padding outside raster footprint
        if len(raw_bands) >= 3:
            non_black = (np.abs(raw_bands[0]) + np.abs(raw_bands[1]) + np.abs(raw_bands[2])) > 0.0
            if np.any(non_black):
                valid &= non_black

        aoi_mask = rasterize_aoi_mask_epsg5253(aoi_geom_5253, width, height, gt) & valid
        return SampledPatch(
            rgb=rgb,
            nir=nir,
            raw_red=raw_red,
            aoi_mask=aoi_mask,
            geotransform=gt,
            gsd_x=abs(float(gt[1])),
            gsd_y=abs(float(gt[5])),
            extent_5253=QgsRectangle(window_5253),
            crs_authid=MANDATORY_CRS_AUTHID,
        )
    finally:
        try:
            gdal.Unlink(vsi_out)
        except Exception:
            pass


def _qimage_to_rgba_numpy(img: QImage) -> np.ndarray:
    """Convert QImage into (H, W, 4) uint8 BGRA -> RGBA array compatible with Qt5 & Qt6."""
    conv = img.convertToFormat(IMAGE_ARGB32)
    w = conv.width()
    h = conv.height()
    byte_count = conv.sizeInBytes() if hasattr(conv, "sizeInBytes") else conv.byteCount()
    ptr = conv.bits()
    ptr.setsize(byte_count)
    arr = np.frombuffer(ptr, dtype=np.uint8).reshape((h, conv.bytesPerLine() // 4, 4))[:, :w, :]
    # Little-endian ARGB32 in memory is [B, G, R, A]
    rgba = np.empty((h, w, 4), dtype=np.uint8)
    rgba[..., 0] = arr[..., 2]
    rgba[..., 1] = arr[..., 1]
    rgba[..., 2] = arr[..., 0]
    rgba[..., 3] = arr[..., 3]
    return rgba


def _sample_via_qgis_renderer(
    raster_layer: QgsRasterLayer,
    window_5253: QgsRectangle,
    width: int,
    height: int,
    aoi_geom_5253: Optional[QgsGeometry],
) -> SampledPatch:
    """Render any QGIS raster layer (XYZ tiles, WMS, WMTS, COG) offscreen in EPSG:5253."""
    settings = QgsMapSettings()
    settings.setDestinationCrs(QgsCoordinateReferenceSystem(MANDATORY_CRS_AUTHID))
    settings.setLayers([raster_layer])
    settings.setExtent(window_5253)
    settings.setOutputSize(QSize(int(width), int(height)))
    settings.setBackgroundColor(QColor(0, 0, 0, 0))

    job = QgsMapRendererSequentialJob(settings)
    job.start()
    job.waitForFinished()
    rendered_img = job.renderedImage()

    rgba = _qimage_to_rgba_numpy(rendered_img)
    rgb = rgba[..., :3].astype(np.float32) / 255.0
    valid = rgba[..., 3] > 5

    # Exact GeoTransform corresponding to rendered extent
    vis_ext = settings.visibleExtent()
    gsd_x = vis_ext.width() / float(width)
    gsd_y = vis_ext.height() / float(height)
    gt = (
        float(vis_ext.xMinimum()),
        float(gsd_x),
        0.0,
        float(vis_ext.yMaximum()),
        0.0,
        -float(gsd_y),
    )
    aoi_mask = rasterize_aoi_mask_epsg5253(aoi_geom_5253, width, height, gt) & valid
    return SampledPatch(
        rgb=rgb,
        nir=None,
        raw_red=rgb[..., 0],
        aoi_mask=aoi_mask,
        geotransform=gt,
        gsd_x=gsd_x,
        gsd_y=gsd_y,
        extent_5253=QgsRectangle(vis_ext),
        crs_authid=MANDATORY_CRS_AUTHID,
    )


def sample_raster_patch_epsg5253(
    raster_layer: QgsRasterLayer,
    window_5253: QgsRectangle,
    gsd_m: float = 0.30,
    aoi_geom_5253: Optional[QgsGeometry] = None,
    max_dim: int = MAX_TILE_DIM,
) -> SampledPatch:
    """
    Sample a raster layer inside `window_5253` (in EPSG:5253) at target ground resolution `gsd_m`.
    Automatically selects native multi-band GDAL Warp for local GeoTIFFs or headless PyQGIS
    rendering for XYZ/WMS/WMTS satellite tile layers.
    """
    if raster_layer is None or not raster_layer.isValid():
        raise ValueError("Invalid QgsRasterLayer passed to sample_raster_patch_epsg5253.")

    gsd_m = max(float(gsd_m), 0.05)
    width = max(64, int(round(window_5253.width() / gsd_m)))
    height = max(64, int(round(window_5253.height() / gsd_m)))

    if width > max_dim or height > max_dim:
        scale = max(width / float(max_dim), height / float(max_dim))
        width = max(64, int(round(width / scale)))
        height = max(64, int(round(height / scale)))
        log_info(
            f"Clamped window raster dimensions to {width}x{height} px for 16 GB RAM protection."
        )

    gdal_src = _can_open_direct_gdal(raster_layer)
    if gdal_src is not None:
        patch = _sample_via_gdal_warp(gdal_src, window_5253, width, height, aoi_geom_5253)
        if patch is not None:
            return patch
        log_warning("GDAL direct warp returned None; falling back to PyQGIS renderer.")

    return _sample_via_qgis_renderer(raster_layer, window_5253, width, height, aoi_geom_5253)
