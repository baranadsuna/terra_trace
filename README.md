# TerraTrace: Satellite Building & Canopy Extractor (`v1.0.1`)

Clean-room QGIS 3 & QGIS 4 (`Qt5` & `Qt6`) plugin for automated building footprint orthogonalization and individual tree crown delineation from local GeoTIFF orthophotos or live XYZ/WMS satellite imagery inside interactive canvas study areas.

## Key Capabilities
- **4 Study Area Selection Modes**: Interactive canvas rectangle (`Draw box`), multi-vertex canvas polygon (`Draw polygon`), current canvas view, or any loaded polygon vector layer (with selected-features filter).
- **Dual-Path EPSG:5253 Raster Sampler**: Windowed multi-band GDAL Warp for local GeoTIFF/JP2 datasets (preserving 4-band NIR when present) + offscreen PyQGIS map rendering for live XYZ/WMS/WMTS satellite tile layers, strictly capped for 16 GB RAM safety.
- **OBIA Building Footprint Extraction**: Multiscale Morphological Building Index (MBI, Huang & Zhang 2011) + terracotta/concrete roof chromaticity + shadow-adjacency verification + 90-degree architectural corner orthogonalization.
- **Individual Tree Crown Delineation**: True NDVI (Tucker 1979) or RGB ExG + VARI fusion (Woebbecke et al. 1995; Gitelson et al. 2002) + Euclidean Distance Transform apex detection + Immersion Watershed crown splitting (Vincent & Soille 1991).
- **Mandatory Planar CRS**: All thresholds, output memory layers, and exported `.gpkg` tables are strictly computed and stored in **EPSG:5253 (TUREF / TM30)**.
- **Taste-System Studio UI**: Built with `design-taste-frontend` (`tasteskill 2.5.1`) neutral studio tokens (`#FFFFFF`, `#F4F4F4`, `#111111` ink, single `#1A4BE0` cobalt CTA, Geist typography, live `QPainter` patch & vector preview).
