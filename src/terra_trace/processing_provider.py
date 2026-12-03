# -*- coding: utf-8 -*-
"""
TerraTrace - QGIS Processing Toolbox Provider & Algorithm.
Allows batch execution inside QGIS Processing & Model Designer (.model3).
"""

import os
from qgis.PyQt.QtGui import QIcon
from qgis.core import (
    QgsCoordinateReferenceSystem,
    QgsFeature,
    QgsFeatureSink,
    QgsFields,
    QgsProcessing,
    QgsProcessingAlgorithm,
    QgsProcessingException,
    QgsProcessingParameterBoolean,
    QgsProcessingParameterEnum,
    QgsProcessingParameterFeatureSink,
    QgsProcessingParameterFeatureSource,
    QgsProcessingParameterNumber,
    QgsProcessingParameterRasterLayer,
    QgsProcessingProvider,
    QgsWkbTypes,
)

from .aoi_tools import MANDATORY_CRS_AUTHID, transform_geometry_to_epsg5253
from .extraction_engine import ExtractionParameters, run_extraction_pipeline
from .qt_compat import make_field

_DOUBLE_TYPE = getattr(
    getattr(QgsProcessingParameterNumber, "Type", QgsProcessingParameterNumber),
    "Double",
    1,
)


class TerraTraceExtractAlgorithm(QgsProcessingAlgorithm):
    """QGIS Processing Algorithm for automated building & tree crown extraction in EPSG:5253."""

    INPUT_RASTER = "INPUT_RASTER"
    INPUT_AOI = "INPUT_AOI"
    EXTRACT_BUILDINGS = "EXTRACT_BUILDINGS"
    EXTRACT_TREES = "EXTRACT_TREES"
    ENGINE_MODE = "ENGINE_MODE"
    FOOTPRINT_MODE = "FOOTPRINT_MODE"
    AUTO_SCALE_GSD = "AUTO_SCALE_GSD"
    GSD_M = "GSD_M"
    ROOF_SENSITIVITY = "ROOF_SENSITIVITY"
    MIN_BLDG_AREA = "MIN_BLDG_AREA"
    ORTHOGONALIZE = "ORTHOGONALIZE"
    VEG_SENSITIVITY = "VEG_SENSITIVITY"
    MIN_CROWN_AREA = "MIN_CROWN_AREA"
    CROWN_SPACING = "CROWN_SPACING"
    OUTPUT_BUILDINGS = "OUTPUT_BUILDINGS"
    OUTPUT_TREES = "OUTPUT_TREES"

    def name(self) -> str:
        return "extract_buildings_and_trees"

    def displayName(self) -> str:
        return "Extract Satellite Buildings & Tree Crowns (EPSG:5253)"

    def group(self) -> str:
        return "Urban Remote Sensing"

    def groupId(self) -> str:
        return "urban_remote_sensing"

    def shortHelpString(self) -> str:
        return (
            "Extracts individual building footprints using pre-trained ONNX Deep Learning "
            "(HOTOSM fAIr DINOv3-S/16 + UPerNet or GeoBase U-Net, with offline OBIA fallback) "
            "and individual tree crowns (NDVI / ExG-VARI + immersion watershed) inside a "
            "polygon study area. All outputs are strictly projected in EPSG:5253 (TUREF / TM30)."
        )

    def createInstance(self):
        return TerraTraceExtractAlgorithm()

    def initAlgorithm(self, config=None) -> None:
        self.addParameter(QgsProcessingParameterRasterLayer(self.INPUT_RASTER, "Satellite / Orthophoto Raster Layer"))
        self.addParameter(
            QgsProcessingParameterFeatureSource(
                self.INPUT_AOI,
                "Study Area Boundary (Polygon)",
                [QgsProcessing.SourceType.TypeVectorPolygon]
                if hasattr(QgsProcessing, "SourceType")
                else [QgsProcessing.TypeVectorPolygon],
            )
        )
        self.addParameter(QgsProcessingParameterBoolean(self.EXTRACT_BUILDINGS, "Extract Building Footprints", True))
        self.addParameter(QgsProcessingParameterBoolean(self.EXTRACT_TREES, "Extract Individual Tree Crowns", True))
        self.addParameter(
            QgsProcessingParameterEnum(
                self.ENGINE_MODE,
                "Building Detection Engine",
                options=[
                    "AI · HOTOSM DINOv3 + UPerNet (Recommended)",
                    "AI · GeoBase U-Net Fast (30 MB)",
                    "Spectral OBIA (Offline / No-AI)",
                ],
                defaultValue=0,
            )
        )
        self.addParameter(
            QgsProcessingParameterEnum(
                self.FOOTPRINT_MODE,
                "Building Footprint Shape",
                options=[
                    "Smart Architectural (Recommended)",
                    "Strict Compact Square / Quad",
                    "Orthogonal Multi-Wing",
                    "Exact Roof Contour",
                ],
                defaultValue=0,
            )
        )
        self.addParameter(QgsProcessingParameterBoolean(self.AUTO_SCALE_GSD, "Auto-Scale Resolution Across All Zooms", True))
        self.addParameter(QgsProcessingParameterNumber(self.GSD_M, "Sampling Ground Resolution (m/px)", type=_DOUBLE_TYPE, defaultValue=0.35, minValue=0.05, maxValue=5.0))
        self.addParameter(QgsProcessingParameterNumber(self.ROOF_SENSITIVITY, "Building Detection Sensitivity (0.10 - 0.90)", type=_DOUBLE_TYPE, defaultValue=0.52, minValue=0.10, maxValue=0.90))
        self.addParameter(QgsProcessingParameterNumber(self.MIN_BLDG_AREA, "Minimum Building Footprint Area (m²)", type=_DOUBLE_TYPE, defaultValue=22.0, minValue=2.0, maxValue=5000.0))
        self.addParameter(QgsProcessingParameterBoolean(self.ORTHOGONALIZE, "Orthogonalize Complex Building Wings", True))
        self.addParameter(QgsProcessingParameterNumber(self.VEG_SENSITIVITY, "Tree Canopy Sensitivity (0.10 - 0.90)", type=_DOUBLE_TYPE, defaultValue=0.52, minValue=0.10, maxValue=0.90))
        self.addParameter(QgsProcessingParameterNumber(self.MIN_CROWN_AREA, "Minimum Tree Crown Area (m²)", type=_DOUBLE_TYPE, defaultValue=3.5, minValue=0.5, maxValue=1000.0))
        self.addParameter(QgsProcessingParameterNumber(self.CROWN_SPACING, "Watershed Crown Peak Spacing (m)", type=_DOUBLE_TYPE, defaultValue=3.2, minValue=1.0, maxValue=25.0))

        poly_type = (
            QgsProcessing.SourceType.TypeVectorPolygon
            if hasattr(QgsProcessing, "SourceType")
            else QgsProcessing.TypeVectorPolygon
        )
        self.addParameter(QgsProcessingParameterFeatureSink(self.OUTPUT_BUILDINGS, "Extracted Buildings (EPSG:5253)", poly_type, optional=True, createByDefault=True))
        self.addParameter(QgsProcessingParameterFeatureSink(self.OUTPUT_TREES, "Extracted Tree Crowns (EPSG:5253)", poly_type, optional=True, createByDefault=True))

    def processAlgorithm(self, parameters, context, feedback):
        raster = self.parameterAsRasterLayer(parameters, self.INPUT_RASTER, context)
        aoi_src = self.parameterAsSource(parameters, self.INPUT_AOI, context)
        if raster is None or not raster.isValid():
            raise QgsProcessingException("Invalid input satellite/orthophoto raster layer.")
        if aoi_src is None:
            raise QgsProcessingException("Invalid study area polygon source.")

        geoms = []
        for f in aoi_src.getFeatures():
            if f.hasGeometry():
                g5253 = transform_geometry_to_epsg5253(f.geometry(), aoi_src.sourceCrs(), context.project())
                if not g5253.isEmpty():
                    geoms.append(g5253)
        if not geoms:
            raise QgsProcessingException("Study area polygon source contains no valid geometries.")

        aoi_geom_5253 = QgsGeometry.unaryUnion(geoms) if len(geoms) > 1 else geoms[0]
        eng_idx = self.parameterAsEnum(parameters, self.ENGINE_MODE, context)
        engine_mode = ("ai_dinov3", "ai_unet", "obia_fast")[min(max(int(eng_idx), 0), 2)]
        mode_idx = self.parameterAsEnum(parameters, self.FOOTPRINT_MODE, context)
        footprint_mode = ("smart_architectural", "compact_quad", "orthogonal", "contour")[min(max(int(mode_idx), 0), 3)]
        params = ExtractionParameters(
            extract_buildings=self.parameterAsBool(parameters, self.EXTRACT_BUILDINGS, context),
            extract_trees=self.parameterAsBool(parameters, self.EXTRACT_TREES, context),
            engine_mode=engine_mode,
            footprint_mode=footprint_mode,
            auto_scale_gsd=self.parameterAsBool(parameters, self.AUTO_SCALE_GSD, context),
            gsd_m=self.parameterAsDouble(parameters, self.GSD_M, context),
            roof_sensitivity=self.parameterAsDouble(parameters, self.ROOF_SENSITIVITY, context),
            min_bldg_area_m2=self.parameterAsDouble(parameters, self.MIN_BLDG_AREA, context),
            orthogonalize=self.parameterAsBool(parameters, self.ORTHOGONALIZE, context),
            veg_sensitivity=self.parameterAsDouble(parameters, self.VEG_SENSITIVITY, context),
            min_crown_area_m2=self.parameterAsDouble(parameters, self.MIN_CROWN_AREA, context),
            crown_spacing_m=self.parameterAsDouble(parameters, self.CROWN_SPACING, context),
        )

        result = run_extraction_pipeline(
            raster_layer=raster,
            aoi_geom_5253=aoi_geom_5253,
            params=params,
            progress_cb=lambda pct: feedback.setProgress(pct),
        )

        target_crs = QgsCoordinateReferenceSystem(MANDATORY_CRS_AUTHID)
        wkb_poly = (
            QgsWkbTypes.Type.Polygon if hasattr(QgsWkbTypes, "Type") else QgsWkbTypes.Polygon
        )
        sink_flag = getattr(
            getattr(QgsFeatureSink, "SinkFlag", QgsFeatureSink),
            "FastInsert",
            getattr(QgsFeatureSink, "FastInsert", 0),
        )

        out_dict = {}
        b_fields = QgsFields()
        for fld in (
            make_field("bldg_id", "int"),
            make_field("area_m2", "double", 14, 2),
            make_field("perim_m", "double", 14, 2),
            make_field("rect_idx", "double", 8, 4),
            make_field("angle_deg", "double", 8, 2),
            make_field("confidence", "double", 8, 3),
        ):
            b_fields.append(fld)

        b_sink, b_dest = self.parameterAsSink(parameters, self.OUTPUT_BUILDINGS, context, b_fields, wkb_poly, target_crs)
        if b_sink is not None:
            for r in result.buildings:
                feat = QgsFeature(b_fields)
                feat.setGeometry(r.geometry_5253)
                feat.setAttributes([r.feature_id, r.area_m2, r.perimeter_m, r.rectangularity, r.orientation_deg, r.confidence])
                b_sink.addFeature(feat, sink_flag)
            out_dict[self.OUTPUT_BUILDINGS] = b_dest

        t_fields = QgsFields()
        for fld in (
            make_field("tree_id", "int"),
            make_field("area_m2", "double", 14, 2),
            make_field("diam_m", "double", 10, 2),
            make_field("circular", "double", 8, 4),
            make_field("veg_index", "double", 8, 4),
            make_field("confidence", "double", 8, 3),
        ):
            t_fields.append(fld)

        t_sink, t_dest = self.parameterAsSink(parameters, self.OUTPUT_TREES, context, t_fields, wkb_poly, target_crs)
        if t_sink is not None:
            for r in result.trees:
                feat = QgsFeature(t_fields)
                feat.setGeometry(r.geometry_5253)
                feat.setAttributes([r.feature_id, r.area_m2, r.crown_diam_m, r.compactness, r.spectral_score, r.confidence])
                t_sink.addFeature(feat, sink_flag)
            out_dict[self.OUTPUT_TREES] = t_dest

        feedback.pushInfo(
            f"EPSG:5253 Synthesis -> Study Area: {result.aoi_area_m2:.1f} m², "
            f"Buildings: {len(result.buildings)} ({result.built_area_m2:.1f} m², TAKS={result.bcr_taks:.3f}), "
            f"Trees: {len(result.trees)} ({result.canopy_area_m2:.1f} m², Canopy={result.canopy_ratio:.3f})"
        )
        return out_dict


class TerraTraceProcessingProvider(QgsProcessingProvider):
    """Processing Provider registering TerraTrace in the QGIS Processing Toolbox."""

    def loadAlgorithms(self) -> None:
        self.addAlgorithm(TerraTraceExtractAlgorithm())

    def id(self) -> str:
        return "terratrace"

    def name(self) -> str:
        return "TerraTrace"

    def icon(self) -> QIcon:
        icon_path = os.path.join(os.path.dirname(__file__), "icon.png")
        return QIcon(icon_path) if os.path.exists(icon_path) else QIcon()
