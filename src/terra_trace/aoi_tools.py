# -*- coding: utf-8 -*-
"""
TerraTrace - Interactive Study Area (AOI) Canvas Map Tools & EPSG:5253 Resolver.
Provides:
1. RectangleAoiMapTool: Click-and-drag rectangular selection on QGIS map canvas.
2. PolygonAoiMapTool: Multi-vertex polygon drawing (left-click vertices, right-click close).
3. Strict reprojection and topological validation into EPSG:5253 (TUREF / TM30).
"""

from typing import List, Optional, Tuple

from qgis.PyQt.QtCore import pyqtSignal
from qgis.PyQt.QtGui import QColor, QCursor
from qgis.core import (
    QgsCoordinateReferenceSystem,
    QgsCoordinateTransform,
    QgsGeometry,
    QgsPointXY,
    QgsProject,
    QgsRectangle,
    QgsVectorLayer,
)
from qgis.gui import QgsMapCanvas, QgsMapToolEmitPoint, QgsRubberBand

from .qt_compat import (
    CROSS_CURSOR,
    GEOM_POLYGON,
    KEY_ESCAPE,
    LEFT_BUTTON,
    RIGHT_BUTTON,
)

MANDATORY_CRS_AUTHID = "EPSG:5253"
ACCENT_STROKE = QColor(26, 75, 224, 235)   # taste-skill #1A4BE0 cobalt
ACCENT_FILL = QColor(26, 75, 224, 34)


def get_target_crs() -> QgsCoordinateReferenceSystem:
    """Return mandatory TUREF / TM30 (EPSG:5253) CRS."""
    return QgsCoordinateReferenceSystem(MANDATORY_CRS_AUTHID)


def transform_geometry_to_epsg5253(
    geom: QgsGeometry,
    source_crs: Optional[QgsCoordinateReferenceSystem],
    project: Optional[QgsProject] = None,
) -> QgsGeometry:
    """Transform any QgsGeometry cleanly into EPSG:5253 and repair ring validity."""
    if geom is None or geom.isEmpty():
        return QgsGeometry()
    out_geom = QgsGeometry(geom)
    target_crs = get_target_crs()
    if source_crs is not None and source_crs.isValid() and source_crs.authid() != MANDATORY_CRS_AUTHID:
        ctx = (project or QgsProject.instance()).transformContext()
        xform = QgsCoordinateTransform(source_crs, target_crs, ctx)
        out_geom.transform(xform)
    if not out_geom.isGeosValid():
        repaired = out_geom.makeValid()
        if repaired is not None and not repaired.isEmpty():
            out_geom = repaired
    return out_geom


def extract_layer_aoi_epsg5253(
    layer: QgsVectorLayer,
    selected_only: bool = False,
    project: Optional[QgsProject] = None,
) -> Tuple[QgsGeometry, int]:
    """Dissolve polygon features from a vector layer into a unified EPSG:5253 study polygon."""
    if layer is None or not layer.isValid():
        return QgsGeometry(), 0
    feats = layer.selectedFeatures() if selected_only else list(layer.getFeatures())
    geoms: List[QgsGeometry] = []
    for f in feats:
        g = f.geometry()
        if g is not None and not g.isEmpty():
            g5253 = transform_geometry_to_epsg5253(g, layer.crs(), project=project)
            if not g5253.isEmpty() and g5253.area() > 0.0:
                geoms.append(g5253)
    if not geoms:
        return QgsGeometry(), 0
    unioned = QgsGeometry.unaryUnion(geoms) if len(geoms) > 1 else geoms[0]
    if not unioned.isGeosValid():
        unioned = unioned.makeValid()
    return unioned, len(geoms)


class RectangleAoiMapTool(QgsMapToolEmitPoint):
    """Interactive click-and-drag rectangle AOI selector on the QGIS map canvas."""

    aoiSelected = pyqtSignal(QgsGeometry, QgsCoordinateReferenceSystem)
    cancelled = pyqtSignal()

    def __init__(self, canvas: QgsMapCanvas):
        super().__init__(canvas)
        self.canvas = canvas
        self.start_pt: Optional[QgsPointXY] = None
        self.end_pt: Optional[QgsPointXY] = None
        self.is_dragging = False
        self.rubber_band = QgsRubberBand(self.canvas, GEOM_POLYGON)
        self.rubber_band.setStrokeColor(ACCENT_STROKE)
        self.rubber_band.setFillColor(ACCENT_FILL)
        self.rubber_band.setWidth(2)
        self.setCursor(QCursor(CROSS_CURSOR))

    def reset(self) -> None:
        self.start_pt = None
        self.end_pt = None
        self.is_dragging = False
        self.rubber_band.reset(GEOM_POLYGON)

    def canvasPressEvent(self, event) -> None:
        if event.button() == LEFT_BUTTON:
            self.start_pt = self.toMapCoordinates(event.pos())
            self.end_pt = self.start_pt
            self.is_dragging = True
            self._update_band()
        elif event.button() == RIGHT_BUTTON:
            self.reset()
            self.cancelled.emit()

    def canvasMoveEvent(self, event) -> None:
        if not self.is_dragging or self.start_pt is None:
            return
        self.end_pt = self.toMapCoordinates(event.pos())
        self._update_band()

    def canvasReleaseEvent(self, event) -> None:
        if event.button() != LEFT_BUTTON or not self.is_dragging or self.start_pt is None:
            return
        self.is_dragging = False
        self.end_pt = self.toMapCoordinates(event.pos())
        rect = QgsRectangle(self.start_pt, self.end_pt)
        rect.normalize()
        if rect.width() <= 1e-9 or rect.height() <= 1e-9:
            self.reset()
            return
        geom = QgsGeometry.fromRect(rect)
        crs = self.canvas.mapSettings().destinationCrs()
        self.aoiSelected.emit(geom, crs)

    def keyPressEvent(self, event) -> None:
        if event.key() == KEY_ESCAPE:
            self.reset()
            self.cancelled.emit()

    def deactivate(self) -> None:
        self.rubber_band.reset(GEOM_POLYGON)
        super().deactivate()

    def _update_band(self) -> None:
        self.rubber_band.reset(GEOM_POLYGON)
        if self.start_pt is None or self.end_pt is None:
            return
        if self.start_pt.x() == self.end_pt.x() or self.start_pt.y() == self.end_pt.y():
            return
        r = QgsRectangle(self.start_pt, self.end_pt)
        r.normalize()
        pts = [
            QgsPointXY(r.xMinimum(), r.yMinimum()),
            QgsPointXY(r.xMaximum(), r.yMinimum()),
            QgsPointXY(r.xMaximum(), r.yMaximum()),
            QgsPointXY(r.xMinimum(), r.yMaximum()),
        ]
        for idx, pt in enumerate(pts):
            self.rubber_band.addPoint(pt, idx == len(pts) - 1)
        self.rubber_band.show()


class PolygonAoiMapTool(QgsMapToolEmitPoint):
    """Interactive vertex-by-vertex polygon AOI selector (left-click add, right-click finish)."""

    aoiSelected = pyqtSignal(QgsGeometry, QgsCoordinateReferenceSystem)
    cancelled = pyqtSignal()

    def __init__(self, canvas: QgsMapCanvas):
        super().__init__(canvas)
        self.canvas = canvas
        self.vertices: List[QgsPointXY] = []
        self.rubber_band = QgsRubberBand(self.canvas, GEOM_POLYGON)
        self.rubber_band.setStrokeColor(ACCENT_STROKE)
        self.rubber_band.setFillColor(ACCENT_FILL)
        self.rubber_band.setWidth(2)
        self.setCursor(QCursor(CROSS_CURSOR))

    def reset(self) -> None:
        self.vertices = []
        self.rubber_band.reset(GEOM_POLYGON)

    def canvasPressEvent(self, event) -> None:
        if event.button() == LEFT_BUTTON:
            pt = self.toMapCoordinates(event.pos())
            self.vertices.append(pt)
            self._render_vertices(cursor_pt=pt)
        elif event.button() == RIGHT_BUTTON:
            if len(self.vertices) >= 3:
                ring = list(self.vertices) + [self.vertices[0]]
                geom = QgsGeometry.fromPolygonXY([ring])
                crs = self.canvas.mapSettings().destinationCrs()
                self.vertices = []
                self.aoiSelected.emit(geom, crs)
            else:
                self.reset()
                self.cancelled.emit()

    def canvasMoveEvent(self, event) -> None:
        if not self.vertices:
            return
        pt = self.toMapCoordinates(event.pos())
        self._render_vertices(cursor_pt=pt)

    def keyPressEvent(self, event) -> None:
        if event.key() == KEY_ESCAPE:
            self.reset()
            self.cancelled.emit()

    def deactivate(self) -> None:
        self.rubber_band.reset(GEOM_POLYGON)
        super().deactivate()

    def _render_vertices(self, cursor_pt: Optional[QgsPointXY] = None) -> None:
        self.rubber_band.reset(GEOM_POLYGON)
        pts = list(self.vertices)
        if cursor_pt is not None:
            pts.append(cursor_pt)
        for idx, p in enumerate(pts):
            self.rubber_band.addPoint(p, idx == len(pts) - 1)
        self.rubber_band.show()
