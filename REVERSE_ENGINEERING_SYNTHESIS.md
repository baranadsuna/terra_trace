# Clean-Room Reverse Engineering & Architectural Synthesis

## Architectural Goals
Existing deep-learning digitization plugins frequently require multi-gigabyte CUDA/PyTorch installations that break standard OSGeo4W / QGIS LTR environments on Windows, or fail when reading live XYZ/WMS satellite tile layers.

TerraTrace solves this cleanly via a zero-external-dependency scientific architecture:
1. **Dual-Path EPSG:5253 Raster Block Sampler**: Reads multi-band local GeoTIFFs via windowed GDAL warps (preserving NIR radiometry when present) and renders live XYZ/WMS/WMTS satellite tiles via offscreen `QgsMapSettings` directly in `EPSG:5253` at controlled ground sample distance.
2. **OBIA Spectral-Morphological Building Pipeline**: Combines multiscale Morphological Building Index white top-hat differential profiles, terracotta/concrete roof chromaticity, shadow-adjacency verification, GDAL raster-to-polygon vectorization, and principal-orientation orthogonalization.
3. **Individual Tree Crown Delineation**: Computes NDVI (4-band) or fused ExG + VARI (3-band RGB), isolates vegetation masks via adaptive Otsu + sensitivity scaling, and splits contiguous tree canopies into individual tree crowns via Euclidean distance local maxima and marker-controlled immersion watershed.
