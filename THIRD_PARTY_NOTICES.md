# Third-Party Notices & Clean-Room Attribution

TerraTrace is an original clean-room PyQGIS implementation authored by Baran Adsuna.
No external plugin source code was copied or embedded.

## Runtime Libraries
- **QGIS Core / GUI / Analysis (`qgis.core`, `qgis.gui`)**: GPL-2.0-or-later
- **GDAL / OGR (`osgeo.gdal`, `osgeo.ogr`)**: MIT / X/MIT License
- **NumPy & SciPy (`numpy`, `scipy.ndimage`)**: BSD-3-Clause License
- **Shapely (`shapely`)**: BSD-3-Clause License
- **ONNX Runtime (`onnxruntime`, Microsoft)**: MIT License

## Pre-Trained Open-Weight ONNX Models (Auto-Cached Locally on Demand)
Models are downloaded on first use into `%LOCALAPPDATA%\TerraTrace\models` and are not bundled inside the plugin archive:
- **HOTOSM fAIr DINOv3-S/16 + UPerNet (`hotosm/dinov3s-buildings`)**: Humanitarian OpenStreetMap Team, CC-BY-4.0 (`https://huggingface.co/hotosm/dinov3s-buildings`).
- **GeoBase U-Net Building Footprint Segmentation (`geobase/building-footprint-segmentation`)**: Open geospatial ONNX weights (`https://huggingface.co/geobase/building-footprint-segmentation`).
