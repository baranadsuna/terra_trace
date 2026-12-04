# -*- coding: utf-8 -*-
"""
TerraTrace - Architectural Studio Dock Widget (v2.0.0, Qt5 & Qt6 Compatible).

Visual Design System:
- Deep slate Studio Header (#0F172A) housing the live 34px TerraTrace emblem, EPSG:5253 badge,
  and EN / TR runtime toggle.
- Soft neutral studio canvas (#F1F4F9) with crisp white #FFFFFF 8px-radius step cards
  bordered by 1px #DCE2EC hairlines.
- Single cobalt action accent (#1A4BE0) for the 44px primary CTA ("Extract Buildings & Trees →"),
  active tab bar, and focus ring; zero violet.
- Explicit Building Shape Synthesis selector (Compact Square / Quad default, Orthogonal Multi-Wing,
  Exact Roof Contour) + Auto-Scale Resolution checkbox covering micro-parcel to city scales.
- Crisp 224px live satellite & vector overlay preview frame styled identically to map output.
"""

import os
import numpy as np
from typing import List, Optional

from qgis.PyQt.QtCore import QPointF, QRectF, QSize, Qt
from qgis.PyQt.QtGui import (
    QBrush,
    QColor,
    QFont,
    QImage,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPolygonF,
)
from qgis.PyQt.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDockWidget,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)
from qgis.core import (
    QgsCoordinateReferenceSystem,
    QgsGeometry,
    QgsMapLayerType,
    QgsProject,
    QgsRasterLayer,
    QgsRectangle,
    QgsVectorLayer,
)
from qgis.gui import QgsRubberBand

from .aoi_tools import (
    ACCENT_FILL,
    ACCENT_STROKE,
    MANDATORY_CRS_AUTHID,
    CircleAoiMapTool,
    PolygonAoiMapTool,
    RectangleAoiMapTool,
    extract_layer_aoi_epsg5253,
    transform_geometry_from_epsg5253,
    transform_geometry_to_epsg5253,
)
from .extraction_engine import (
    ExtractedFeatureRecord,
    ExtractionParameters,
    ExtractionSynthesisResult,
    run_extraction_pipeline,
)
from .i18n import get_language, tr
from .layer_exporter import (
    build_aoi_synthesis_layer,
    build_buildings_vector_layer,
    build_trees_vector_layer,
    export_html_synthesis_report,
    save_layers_to_geopackage,
)
from .onnx_building_engine import is_model_cached, is_onnxruntime_available
from .qt_compat import (
    ALIGN_CENTER,
    ALIGN_LEFT,
    ANTIALIASING,
    DOCK_ALL,
    FRAME_NO_FRAME,
    GEOM_POLYGON,
    IMAGE_RGB888,
    KEEP_ASPECT_RATIO,
    POLICY_EXPANDING,
    POLICY_FIXED,
    SMOOTH_PIXMAP,
    SMOOTH_TRANSFORMATION,
    log_info,
    log_warning,
)
from .raster_sampler import (
    SampledPatch,
    resolve_adaptive_gsd,
    sample_raster_patch_epsg5253,
)


STUDIO_QSS = """
QDockWidget {
    background-color: #F1F4F9;
    color: #0F172A;
    font-family: "Geist", "Segoe UI", "Inter", system-ui, sans-serif;
    font-size: 12px;
}
QWidget#studioRoot {
    background-color: #F1F4F9;
    color: #0F172A;
}
QWidget#scrollBody {
    background-color: #F1F4F9;
    color: #0F172A;
}
QScrollArea {
    background-color: #F1F4F9;
    border: none;
}
QFrame#navHeader {
    background-color: #0F172A;
    border-bottom: 1px solid #1E293B;
}
QLabel#brandTitle {
    color: #F8FAFC;
    font-size: 15px;
    font-weight: 700;
}
QLabel#brandSub {
    color: #94A3B8;
    font-size: 11px;
    font-weight: 500;
}
QLabel#crsPillHeader {
    background-color: #1E293B;
    color: #38BDF8;
    border: 1px solid #334155;
    border-radius: 4px;
    padding: 2px 7px;
    font-family: "Geist Mono", "Cascadia Mono", Consolas, monospace;
    font-size: 10px;
    font-weight: 600;
}
QPushButton#langBtn {
    background-color: #1E293B;
    color: #F8FAFC;
    border: 1px solid #334155;
    border-radius: 6px;
    padding: 5px 10px;
    font-size: 11px;
    font-weight: 600;
}
QPushButton#langBtn:hover {
    background-color: #334155;
    border-color: #475569;
}
QTabWidget::pane {
    border: none;
    border-top: 1px solid #DCE2EC;
    background-color: #F1F4F9;
}
QTabBar {
    background-color: #FFFFFF;
}
QTabBar::tab {
    background-color: #FFFFFF;
    color: #64748B;
    border: none;
    border-bottom: 2px solid transparent;
    padding: 9px 16px;
    min-width: 88px;
    font-size: 12px;
    font-weight: 600;
}
QTabBar::tab:hover {
    color: #0F172A;
}
QTabBar::tab:selected {
    color: #1A4BE0;
    border-bottom: 2px solid #1A4BE0;
}
QFrame#stepCard {
    background-color: #FFFFFF;
    border: 1px solid #DCE2EC;
    border-radius: 8px;
}
QLabel#sectionHeading {
    color: #0F172A;
    font-size: 13px;
    font-weight: 700;
}
QLabel#fieldLabel {
    color: #475569;
    font-size: 11px;
    font-weight: 600;
}
QLabel#monoMeta {
    color: #0F172A;
    background-color: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 6px;
    padding: 7px 10px;
    font-family: "Geist Mono", "Cascadia Mono", Consolas, monospace;
    font-size: 11px;
}
QLabel#aiStatusReady {
    color: #065F46;
    background-color: #ECFDF5;
    border: 1px solid #A7F3D0;
    border-radius: 6px;
    padding: 5px 9px;
    font-family: "Geist Mono", "Cascadia Mono", Consolas, monospace;
    font-size: 10px;
    font-weight: 600;
}
QLabel#aiStatusInfo {
    color: #1E3A8A;
    background-color: #EFF6FF;
    border: 1px solid #BFDBFE;
    border-radius: 6px;
    padding: 5px 9px;
    font-family: "Geist Mono", "Cascadia Mono", Consolas, monospace;
    font-size: 10px;
    font-weight: 600;
}
QLabel#aiStatusOffline {
    color: #92400E;
    background-color: #FFFBEB;
    border: 1px solid #FDE68A;
    border-radius: 6px;
    padding: 5px 9px;
    font-family: "Geist Mono", "Cascadia Mono", Consolas, monospace;
    font-size: 10px;
    font-weight: 600;
}
QFrame#hairline {
    background-color: #E2E8F0;
    min-height: 1px;
    max-height: 1px;
    border: none;
}
QFrame#kpiTile {
    background-color: #FFFFFF;
    border: 1px solid #DCE2EC;
    border-radius: 8px;
}
QLabel#kpiLabel {
    color: #64748B;
    font-size: 11px;
    font-weight: 600;
}
QLabel#kpiValue {
    color: #0F172A;
    font-family: "Geist Mono", "Cascadia Mono", Consolas, monospace;
    font-size: 17px;
    font-weight: 700;
}
QComboBox, QLineEdit, QDoubleSpinBox {
    background-color: #FFFFFF;
    color: #0F172A;
    border: 1px solid #CBD5E1;
    border-radius: 6px;
    padding: 5px 9px;
    min-height: 24px;
    font-size: 12px;
}
QComboBox:focus, QLineEdit:focus, QDoubleSpinBox:focus {
    border: 1px solid #1A4BE0;
}
QComboBox:disabled, QDoubleSpinBox:disabled {
    background-color: #F8FAFC;
    color: #64748B;
}
QComboBox::drop-down {
    border: none;
    width: 22px;
}
QCheckBox {
    color: #0F172A;
    font-size: 12px;
    font-weight: 500;
    spacing: 8px;
}
QPushButton {
    background-color: #FFFFFF;
    color: #0F172A;
    border: 1px solid #CBD5E1;
    border-radius: 6px;
    padding: 6px 12px;
    min-height: 22px;
    font-size: 12px;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #F8FAFC;
    border-color: #94A3B8;
}
QPushButton:pressed {
    background-color: #E2E8F0;
}
QPushButton:checked {
    background-color: #0F172A;
    color: #FFFFFF;
    border-color: #0F172A;
}
QPushButton#primaryActionBtn {
    background-color: #1A4BE0;
    color: #FFFFFF;
    border: none;
    border-radius: 6px;
    min-height: 44px;
    max-height: 44px;
    padding: 0px 18px;
    font-size: 13px;
    font-weight: 700;
}
QPushButton#primaryActionBtn:hover {
    background-color: #153EC0;
}
QPushButton#primaryActionBtn:pressed {
    background-color: #10319B;
}
QPushButton#primaryActionBtn:disabled {
    background-color: #94A3B8;
    color: #FFFFFF;
}
QFrame#footerBar {
    background-color: #FFFFFF;
    border-top: 1px solid #DCE2EC;
}
QLabel#statusLabel {
    color: #475569;
    font-size: 11px;
    font-weight: 500;
}
QProgressBar {
    background-color: #E2E8F0;
    border: none;
    border-radius: 3px;
    min-height: 5px;
    max-height: 5px;
    text-align: center;
}
QProgressBar::chunk {
    background-color: #1A4BE0;
    border-radius: 3px;
}
"""


class LivePatchPreviewWidget(QWidget):
    """
    Real-time satellite patch + EPSG:5253 building quad & tree crown overlay frame.
    """

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setMinimumHeight(216)
        self.setMaximumHeight(240)
        self.setSizePolicy(POLICY_EXPANDING, POLICY_FIXED)
        self._qimage: Optional[QImage] = None
        self._patch_extent: Optional[QgsRectangle] = None
        self._buildings: List[ExtractedFeatureRecord] = []
        self._trees: List[ExtractedFeatureRecord] = []
        self._aoi_geom: Optional[QgsGeometry] = None
        self._badge_text: str = "EPSG:5253 · Ready"
        self._hint_text: str = tr("preview_hint")

    def set_hint_text(self, text: str) -> None:
        self._hint_text = text
        self.update()

    def clear_preview(self) -> None:
        self._qimage = None
        self._patch_extent = None
        self._buildings = []
        self._trees = []
        self._aoi_geom = None
        self._badge_text = "EPSG:5253 · Ready"
        self.update()

    def update_from_patch(
        self,
        patch: SampledPatch,
        buildings: Optional[List[ExtractedFeatureRecord]] = None,
        trees: Optional[List[ExtractedFeatureRecord]] = None,
        aoi_geom: Optional[QgsGeometry] = None,
    ) -> None:
        rgb_u8 = np.ascontiguousarray(np.clip(patch.rgb * 255.0, 0, 255).astype(np.uint8))
        h, w, _ = rgb_u8.shape
        qimg = QImage(rgb_u8.data, w, h, w * 3, IMAGE_RGB888).copy()
        self._qimage = qimg
        self._patch_extent = QgsRectangle(patch.extent_5253)
        self._buildings = list(buildings or [])
        self._trees = list(trees or [])
        self._aoi_geom = QgsGeometry(aoi_geom) if (aoi_geom is not None and not aoi_geom.isEmpty()) else None
        b_cnt = len(self._buildings)
        t_cnt = len(self._trees)
        self._badge_text = f"EPSG:5253 · {patch.gsd_x:.2f} m/px · {b_cnt} bldg · {t_cnt} trees"
        self.update()

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(ANTIALIASING, True)
        painter.setRenderHint(SMOOTH_PIXMAP, True)

        rect = QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0)
        clip_path = QPainterPath()
        clip_path.addRoundedRect(rect, 6.0, 6.0)
        painter.setClipPath(clip_path)

        painter.fillRect(rect, QColor(248, 250, 252))

        if self._qimage is None or self._patch_extent is None:
            grid_pen = QPen(QColor(226, 232, 240), 1.0)
            painter.setPen(grid_pen)
            step = 24
            for x in range(step, int(rect.width()), step):
                painter.drawLine(x, 0, x, int(rect.height()))
            for y in range(step, int(rect.height()), step):
                painter.drawLine(0, y, int(rect.width()), y)

            painter.setPen(QColor(100, 116, 139))
            painter.setFont(QFont("Geist", 9))
            painter.drawText(rect.adjusted(16, 0, -16, 0), ALIGN_CENTER, self._hint_text)
        else:
            img_w = float(self._qimage.width())
            img_h = float(self._qimage.height())
            scale = min(rect.width() / max(img_w, 1.0), rect.height() / max(img_h, 1.0))
            draw_w = img_w * scale
            draw_h = img_h * scale
            ox = rect.left() + 0.5 * (rect.width() - draw_w)
            oy = rect.top() + 0.5 * (rect.height() - draw_h)
            target_rect = QRectF(ox, oy, draw_w, draw_h)

            painter.fillRect(rect, QColor(15, 23, 42))
            painter.drawImage(target_rect, self._qimage)

            ext = self._patch_extent
            ew = max(ext.width(), 1e-6)
            eh = max(ext.height(), 1e-6)

            def map_to_px(pt_x: float, pt_y: float) -> QPointF:
                px = ox + ((pt_x - ext.xMinimum()) / ew) * draw_w
                py = oy + ((ext.yMaximum() - pt_y) / eh) * draw_h
                return QPointF(px, py)

            # Delineated tree crowns (#15803D emerald)
            painter.setPen(QPen(QColor(21, 128, 61, 245), 1.3))
            painter.setBrush(QBrush(QColor(34, 197, 94, 92)))
            for rec in self._trees:
                self._draw_qgs_geom(painter, rec.geometry_5253, map_to_px)

            # Crisp compact building quads (#DA553E terracotta fill + #982012 miter stroke)
            painter.setPen(QPen(QColor(152, 32, 18, 250), 1.65))
            painter.setBrush(QBrush(QColor(218, 85, 62, 122)))
            for rec in self._buildings:
                self._draw_qgs_geom(painter, rec.geometry_5253, map_to_px)

            # Persistent study area boundary overlay (#1A4BE0 cobalt dashed outline)
            if self._aoi_geom is not None and not self._aoi_geom.isEmpty():
                aoi_pen = QPen(QColor(26, 75, 224, 240), 1.8)
                dash_style = getattr(getattr(Qt, "PenStyle", Qt), "DashLine", None)
                if dash_style is not None:
                    aoi_pen.setStyle(dash_style)
                painter.setPen(aoi_pen)
                painter.setBrush(Qt.BrushStyle.NoBrush if hasattr(Qt, "BrushStyle") else 0)
                self._draw_qgs_geom(painter, self._aoi_geom, map_to_px)

            pill_rect = QRectF(10.0, 10.0, min(rect.width() - 20.0, 308.0), 22.0)
            painter.setPen(Qt.PenStyle.NoPen if hasattr(Qt, "PenStyle") else 0)
            painter.setBrush(QColor(15, 23, 42, 215))
            painter.drawRoundedRect(pill_rect, 4.0, 4.0)
            painter.setPen(QColor(248, 250, 252))
            painter.setFont(QFont("Geist Mono", 8))
            painter.drawText(pill_rect.adjusted(8, 0, -8, 0), ALIGN_LEFT, self._badge_text)

        painter.setClipping(False)
        painter.setBrush(Qt.BrushStyle.NoBrush if hasattr(Qt, "BrushStyle") else 0)
        painter.setPen(QPen(QColor(220, 226, 236), 1.0))
        painter.drawRoundedRect(rect, 6.0, 6.0)

    @staticmethod
    def _draw_qgs_geom(painter: QPainter, geom: QgsGeometry, map_fn) -> None:
        if geom is None or geom.isEmpty():
            return
        try:
            if geom.isMultipart():
                polys = geom.asMultiPolygon()
            else:
                p = geom.asPolygon()
                polys = [p] if p else []
        except (TypeError, RuntimeError):
            polys = []
            try:
                for part in geom.asGeometryCollection():
                    LivePatchPreviewWidget._draw_qgs_geom(painter, part, map_fn)
            except Exception:
                pass
            return
        for rings in polys:
            if not rings:
                continue
            outer = QPolygonF([map_fn(p.x(), p.y()) for p in rings[0]])
            painter.drawPolygon(outer)


class TerraTraceDockWidget(QDockWidget):
    """Main QGIS Studio Dock Widget for TerraTrace v3.1.0 (100% English)."""

    def __init__(self, iface=None, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.iface = iface
        self.current_lang = get_language()
        self.current_aoi_5253: QgsGeometry = QgsGeometry()
        self.last_result: Optional[ExtractionSynthesisResult] = None
        self.rect_tool: Optional[RectangleAoiMapTool] = None
        self.poly_tool: Optional[PolygonAoiMapTool] = None
        self.circle_tool: Optional[CircleAoiMapTool] = None
        self.aoi_canvas_band: Optional[QgsRubberBand] = None

        self.setObjectName("TerraTraceDockWidget")
        self.setAllowedAreas(DOCK_ALL)
        self.setStyleSheet(STUDIO_QSS)

        self._build_ui()
        self._wire_signals()
        self.refresh_project_layers()
        self.retranslate_ui()

    @staticmethod
    def _make_hairline() -> QFrame:
        line = QFrame()
        line.setObjectName("hairline")
        line.setFrameShape(FRAME_NO_FRAME)
        return line

    @staticmethod
    def _make_card() -> tuple:
        card = QFrame()
        card.setObjectName("stepCard")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(14, 12, 14, 14)
        lay.setSpacing(9)
        return card, lay

    def _build_ui(self) -> None:
        root = QWidget()
        root.setObjectName("studioRoot")
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        # 1. Dark Slate Studio Header with Emblem + CRS Pill + Language Toggle
        header = QFrame()
        header.setObjectName("navHeader")
        h_lay = QHBoxLayout(header)
        h_lay.setContentsMargins(14, 11, 14, 11)
        h_lay.setSpacing(10)

        icon_lbl = QLabel()
        icon_lbl.setFixedSize(34, 34)
        icon_path = os.path.join(os.path.dirname(__file__), "icon.png")
        if os.path.exists(icon_path):
            pix = QPixmap(icon_path).scaled(34, 34, KEEP_ASPECT_RATIO, SMOOTH_TRANSFORMATION)
            icon_lbl.setPixmap(pix)
        h_lay.addWidget(icon_lbl)

        brand_col = QVBoxLayout()
        brand_col.setSpacing(1)
        title_row = QHBoxLayout()
        title_row.setSpacing(6)
        self.lbl_brand_title = QLabel("TerraTrace")
        self.lbl_brand_title.setObjectName("brandTitle")
        self.lbl_crs_pill = QLabel("EPSG:5253")
        self.lbl_crs_pill.setObjectName("crsPillHeader")
        title_row.addWidget(self.lbl_brand_title)
        title_row.addWidget(self.lbl_crs_pill)
        title_row.addStretch(1)

        self.lbl_brand_sub = QLabel()
        self.lbl_brand_sub.setObjectName("brandSub")
        brand_col.addLayout(title_row)
        brand_col.addWidget(self.lbl_brand_sub)
        h_lay.addLayout(brand_col, 1)
        root_layout.addWidget(header)

        # 2. Studio Tabs
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        root_layout.addWidget(self.tabs, 1)

        self._build_workspace_tab()
        self._build_parameters_tab()
        self._build_telemetry_tab()

        # 3. Pinned Studio Footer
        footer = QFrame()
        footer.setObjectName("footerBar")
        f_lay = QVBoxLayout(footer)
        f_lay.setContentsMargins(14, 10, 14, 14)
        f_lay.setSpacing(8)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setTextVisible(False)
        f_lay.addWidget(self.progress)

        self.lbl_status = QLabel()
        self.lbl_status.setObjectName("statusLabel")
        f_lay.addWidget(self.lbl_status)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self.btn_preview = QPushButton()
        self.btn_preview.setMinimumHeight(44)
        self.btn_extract = QPushButton()
        self.btn_extract.setObjectName("primaryActionBtn")
        btn_row.addWidget(self.btn_preview, 1)
        btn_row.addWidget(self.btn_extract, 2)
        f_lay.addLayout(btn_row)

        root_layout.addWidget(footer)
        self.setWidget(root)
        self.setMinimumWidth(404)

    def _wrap_scroll(self, inner: QWidget) -> QScrollArea:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(FRAME_NO_FRAME)
        h_off = getattr(getattr(Qt, "ScrollBarPolicy", Qt), "ScrollBarAlwaysOff", 1)
        scroll.setHorizontalScrollBarPolicy(h_off)
        inner.setObjectName("scrollBody")
        scroll.setWidget(inner)
        return scroll

    def _build_workspace_tab(self) -> None:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(12, 12, 12, 12)
        lay.setSpacing(10)

        min_len_policy = getattr(
            getattr(QComboBox, "SizeAdjustPolicy", QComboBox),
            "AdjustToMinimumContentsLengthWithIcon",
            2,
        )

        # Card 1: Imagery & Study Area
        card1, c1 = self._make_card()
        self.lbl_sec_source = QLabel()
        self.lbl_sec_source.setObjectName("sectionHeading")
        c1.addWidget(self.lbl_sec_source)

        self.lbl_raster = QLabel()
        self.lbl_raster.setObjectName("fieldLabel")
        c1.addWidget(self.lbl_raster)

        self.cmb_raster = QComboBox()
        self.cmb_raster.setSizeAdjustPolicy(min_len_policy)
        c1.addWidget(self.cmb_raster)

        ras_btn_row = QHBoxLayout()
        ras_btn_row.setSpacing(8)
        self.btn_refresh = QPushButton()
        self.btn_quick_xyz = QPushButton()
        ras_btn_row.addWidget(self.btn_refresh, 1)
        ras_btn_row.addWidget(self.btn_quick_xyz, 1)
        c1.addLayout(ras_btn_row)

        self.lbl_aoi_mode = QLabel()
        self.lbl_aoi_mode.setObjectName("fieldLabel")
        c1.addWidget(self.lbl_aoi_mode)

        draw_row = QHBoxLayout()
        draw_row.setSpacing(6)
        self.btn_draw_rect = QPushButton()
        self.btn_draw_rect.setCheckable(True)
        self.btn_draw_poly = QPushButton()
        self.btn_draw_poly.setCheckable(True)
        self.btn_draw_circle = QPushButton()
        self.btn_draw_circle.setCheckable(True)
        draw_row.addWidget(self.btn_draw_rect, 1)
        draw_row.addWidget(self.btn_draw_poly, 1)
        draw_row.addWidget(self.btn_draw_circle, 1)
        c1.addLayout(draw_row)

        util_row = QHBoxLayout()
        util_row.setSpacing(6)
        self.btn_use_extent = QPushButton()
        self.btn_clear_aoi = QPushButton()
        util_row.addWidget(self.btn_use_extent, 1)
        util_row.addWidget(self.btn_clear_aoi, 1)
        c1.addLayout(util_row)

        self.cmb_aoi_layer = QComboBox()
        self.cmb_aoi_layer.setSizeAdjustPolicy(min_len_policy)
        c1.addWidget(self.cmb_aoi_layer)

        self.chk_selected_only = QCheckBox()
        c1.addWidget(self.chk_selected_only)

        self.lbl_aoi_summary = QLabel()
        self.lbl_aoi_summary.setObjectName("monoMeta")
        self.lbl_aoi_summary.setWordWrap(True)
        c1.addWidget(self.lbl_aoi_summary)
        lay.addWidget(card1)

        # Card 2: AI Engine, Targets & Footprint Form
        card2, c2 = self._make_card()
        self.lbl_sec_targets = QLabel()
        self.lbl_sec_targets.setObjectName("sectionHeading")
        c2.addWidget(self.lbl_sec_targets)

        tgt_row = QHBoxLayout()
        tgt_row.setSpacing(16)
        self.chk_buildings = QCheckBox()
        self.chk_buildings.setChecked(True)
        self.chk_trees = QCheckBox()
        self.chk_trees.setChecked(True)
        tgt_row.addWidget(self.chk_buildings)
        tgt_row.addWidget(self.chk_trees)
        tgt_row.addStretch(1)
        c2.addLayout(tgt_row)

        self.lbl_engine = QLabel()
        self.lbl_engine.setObjectName("fieldLabel")
        c2.addWidget(self.lbl_engine)

        self.cmb_engine = QComboBox()
        self.cmb_engine.setSizeAdjustPolicy(min_len_policy)
        self.cmb_engine.addItem("", "ai_dinov3")
        self.cmb_engine.addItem("", "ai_unet")
        self.cmb_engine.addItem("", "obia_fast")
        c2.addWidget(self.cmb_engine)

        self.lbl_ai_status = QLabel()
        self.lbl_ai_status.setObjectName("aiStatusReady")
        self.lbl_ai_status.setWordWrap(True)
        c2.addWidget(self.lbl_ai_status)

        self.lbl_shape = QLabel()
        self.lbl_shape.setObjectName("fieldLabel")
        c2.addWidget(self.lbl_shape)

        self.cmb_shape = QComboBox()
        self.cmb_shape.setSizeAdjustPolicy(min_len_policy)
        self.cmb_shape.addItem("", "smart_architectural")
        self.cmb_shape.addItem("", "compact_quad")
        self.cmb_shape.addItem("", "orthogonal")
        self.cmb_shape.addItem("", "contour")
        c2.addWidget(self.cmb_shape)

        prof_grid = QGridLayout()
        prof_grid.setHorizontalSpacing(10)
        prof_grid.setVerticalSpacing(6)
        self.lbl_mode = QLabel()
        self.lbl_mode.setObjectName("fieldLabel")
        self.cmb_mode = QComboBox()
        self.cmb_mode.setSizeAdjustPolicy(min_len_policy)
        self.cmb_mode.addItem("", "auto")
        self.cmb_mode.addItem("", "urban_dense")
        self.cmb_mode.addItem("", "suburban")

        self.lbl_gsd = QLabel()
        self.lbl_gsd.setObjectName("fieldLabel")
        self.spn_gsd = QDoubleSpinBox()
        self.spn_gsd.setRange(0.10, 5.00)
        self.spn_gsd.setSingleStep(0.05)
        self.spn_gsd.setDecimals(2)
        self.spn_gsd.setValue(0.35)

        prof_grid.addWidget(self.lbl_mode, 0, 0)
        prof_grid.addWidget(self.lbl_gsd, 0, 1)
        prof_grid.addWidget(self.cmb_mode, 1, 0)
        prof_grid.addWidget(self.spn_gsd, 1, 1)
        prof_grid.setColumnStretch(0, 2)
        prof_grid.setColumnStretch(1, 1)
        c2.addLayout(prof_grid)

        self.chk_auto_gsd = QCheckBox()
        self.chk_auto_gsd.setChecked(True)
        c2.addWidget(self.chk_auto_gsd)
        lay.addWidget(card2)

        # Card 3: Live Satellite & Vector Preview
        card3, c3 = self._make_card()
        self.lbl_sec_preview = QLabel()
        self.lbl_sec_preview.setObjectName("sectionHeading")
        c3.addWidget(self.lbl_sec_preview)

        self.preview_widget = LivePatchPreviewWidget(self)
        c3.addWidget(self.preview_widget)
        lay.addWidget(card3)
        lay.addStretch(1)

        self.tabs.addTab(self._wrap_scroll(page), "Workspace")

    def _build_parameters_tab(self) -> None:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(12, 12, 12, 12)
        lay.setSpacing(10)

        # Card A: Building Rules
        card_b, cb = self._make_card()
        self.lbl_sec_bldg = QLabel()
        self.lbl_sec_bldg.setObjectName("sectionHeading")
        cb.addWidget(self.lbl_sec_bldg)

        b_grid = QGridLayout()
        b_grid.setHorizontalSpacing(10)
        b_grid.setVerticalSpacing(8)

        self.lbl_min_bldg = QLabel()
        self.lbl_min_bldg.setObjectName("fieldLabel")
        self.spn_min_bldg = QDoubleSpinBox()
        self.spn_min_bldg.setRange(4.0, 5000.0)
        self.spn_min_bldg.setDecimals(1)
        self.spn_min_bldg.setValue(34.0)

        self.lbl_max_bldg = QLabel()
        self.lbl_max_bldg.setObjectName("fieldLabel")
        self.spn_max_bldg = QDoubleSpinBox()
        self.spn_max_bldg.setRange(50.0, 200000.0)
        self.spn_max_bldg.setDecimals(0)
        self.spn_max_bldg.setValue(35000.0)

        self.lbl_mbi_thresh = QLabel()
        self.lbl_mbi_thresh.setObjectName("fieldLabel")
        self.spn_mbi_thresh = QDoubleSpinBox()
        self.spn_mbi_thresh.setRange(0.10, 0.90)
        self.spn_mbi_thresh.setSingleStep(0.04)
        self.spn_mbi_thresh.setDecimals(2)
        self.spn_mbi_thresh.setValue(0.52)

        self.lbl_simplify = QLabel()
        self.lbl_simplify.setObjectName("fieldLabel")
        self.spn_simplify = QDoubleSpinBox()
        self.spn_simplify.setRange(0.10, 3.00)
        self.spn_simplify.setSingleStep(0.05)
        self.spn_simplify.setDecimals(2)
        self.spn_simplify.setValue(0.35)

        b_grid.addWidget(self.lbl_min_bldg, 0, 0)
        b_grid.addWidget(self.lbl_max_bldg, 0, 1)
        b_grid.addWidget(self.spn_min_bldg, 1, 0)
        b_grid.addWidget(self.spn_max_bldg, 1, 1)
        b_grid.addWidget(self.lbl_mbi_thresh, 2, 0)
        b_grid.addWidget(self.lbl_simplify, 2, 1)
        b_grid.addWidget(self.spn_mbi_thresh, 3, 0)
        b_grid.addWidget(self.spn_simplify, 3, 1)
        cb.addLayout(b_grid)

        self.chk_orthogonalize = QCheckBox()
        self.chk_orthogonalize.setChecked(True)
        cb.addWidget(self.chk_orthogonalize)
        lay.addWidget(card_b)

        # Card B: Tree Crown Rules
        card_t, ct = self._make_card()
        self.lbl_sec_tree = QLabel()
        self.lbl_sec_tree.setObjectName("sectionHeading")
        ct.addWidget(self.lbl_sec_tree)

        t_grid = QGridLayout()
        t_grid.setHorizontalSpacing(10)
        t_grid.setVerticalSpacing(8)

        self.lbl_veg_thresh = QLabel()
        self.lbl_veg_thresh.setObjectName("fieldLabel")
        self.spn_veg_thresh = QDoubleSpinBox()
        self.spn_veg_thresh.setRange(0.10, 0.90)
        self.spn_veg_thresh.setSingleStep(0.04)
        self.spn_veg_thresh.setDecimals(2)
        self.spn_veg_thresh.setValue(0.52)

        self.lbl_min_crown = QLabel()
        self.lbl_min_crown.setObjectName("fieldLabel")
        self.spn_min_crown = QDoubleSpinBox()
        self.spn_min_crown.setRange(0.5, 500.0)
        self.spn_min_crown.setSingleStep(0.5)
        self.spn_min_crown.setDecimals(1)
        self.spn_min_crown.setValue(3.5)

        self.lbl_crown_spacing = QLabel()
        self.lbl_crown_spacing.setObjectName("fieldLabel")
        self.spn_crown_spacing = QDoubleSpinBox()
        self.spn_crown_spacing.setRange(1.0, 25.0)
        self.spn_crown_spacing.setSingleStep(0.4)
        self.spn_crown_spacing.setDecimals(1)
        self.spn_crown_spacing.setValue(3.2)

        t_grid.addWidget(self.lbl_veg_thresh, 0, 0)
        t_grid.addWidget(self.lbl_min_crown, 0, 1)
        t_grid.addWidget(self.spn_veg_thresh, 1, 0)
        t_grid.addWidget(self.spn_min_crown, 1, 1)
        t_grid.addWidget(self.lbl_crown_spacing, 2, 0, 1, 2)
        t_grid.addWidget(self.spn_crown_spacing, 3, 0, 1, 2)
        ct.addLayout(t_grid)
        lay.addWidget(card_t)

        # Card C: Output & CRS Governance
        card_o, co = self._make_card()
        self.lbl_sec_output = QLabel()
        self.lbl_sec_output.setObjectName("sectionHeading")
        co.addWidget(self.lbl_sec_output)

        self.lbl_crs_badge = QLabel()
        self.lbl_crs_badge.setObjectName("monoMeta")
        co.addWidget(self.lbl_crs_badge)

        self.lbl_gpkg_out = QLabel()
        self.lbl_gpkg_out.setObjectName("fieldLabel")
        co.addWidget(self.lbl_gpkg_out)

        gpkg_row = QHBoxLayout()
        gpkg_row.setSpacing(8)
        self.txt_gpkg = QLineEdit()
        self.txt_gpkg.setPlaceholderText("Optional: path/to/terratrace_5253.gpkg")
        self.btn_browse_gpkg = QPushButton()
        gpkg_row.addWidget(self.txt_gpkg, 1)
        gpkg_row.addWidget(self.btn_browse_gpkg)
        co.addLayout(gpkg_row)

        self.chk_add_to_map = QCheckBox()
        self.chk_add_to_map.setChecked(True)
        co.addWidget(self.chk_add_to_map)
        lay.addWidget(card_o)
        lay.addStretch(1)

        self.tabs.addTab(self._wrap_scroll(page), "Parameters")

    def _make_kpi_tile(self) -> tuple:
        tile = QFrame()
        tile.setObjectName("kpiTile")
        tl = QVBoxLayout(tile)
        tl.setContentsMargins(12, 10, 12, 10)
        tl.setSpacing(4)
        lbl = QLabel()
        lbl.setObjectName("kpiLabel")
        val = QLabel("—")
        val.setObjectName("kpiValue")
        tl.addWidget(lbl)
        tl.addWidget(val)
        return tile, lbl, val

    def _build_telemetry_tab(self) -> None:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(12, 12, 12, 12)
        lay.setSpacing(10)

        self.lbl_sec_kpi = QLabel()
        self.lbl_sec_kpi.setObjectName("sectionHeading")
        lay.addWidget(self.lbl_sec_kpi)

        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(10)

        t0, self.lbl_kpi_aoi, self.val_kpi_aoi = self._make_kpi_tile()
        t1, self.lbl_kpi_bcnt, self.val_kpi_bcnt = self._make_kpi_tile()
        t2, self.lbl_kpi_barea, self.val_kpi_barea = self._make_kpi_tile()
        t3, self.lbl_kpi_tcnt, self.val_kpi_tcnt = self._make_kpi_tile()
        t4, self.lbl_kpi_carea, self.val_kpi_carea = self._make_kpi_tile()
        t5, self.lbl_kpi_bcr, self.val_kpi_bcr = self._make_kpi_tile()

        grid.addWidget(t0, 0, 0)
        grid.addWidget(t1, 0, 1)
        grid.addWidget(t2, 1, 0)
        grid.addWidget(t3, 1, 1)
        grid.addWidget(t4, 2, 0)
        grid.addWidget(t5, 2, 1)
        lay.addLayout(grid)

        lay.addWidget(self._make_hairline())

        self.btn_export_html = QPushButton()
        self.btn_export_html.setMinimumHeight(38)
        lay.addWidget(self.btn_export_html)
        lay.addStretch(1)

        self.tabs.addTab(self._wrap_scroll(page), "Telemetry")

    def _wire_signals(self) -> None:
        self.btn_refresh.clicked.connect(self.refresh_project_layers)
        self.btn_quick_xyz.clicked.connect(self.add_esri_satellite_xyz)
        self.btn_draw_rect.clicked.connect(self.activate_rectangle_tool)
        self.btn_draw_poly.clicked.connect(self.activate_polygon_tool)
        self.btn_draw_circle.clicked.connect(self.activate_circle_tool)
        self.btn_use_extent.clicked.connect(self.use_canvas_extent_aoi)
        self.btn_clear_aoi.clicked.connect(self.clear_aoi)
        self.cmb_aoi_layer.currentIndexChanged.connect(self._on_vector_aoi_changed)
        self.chk_selected_only.toggled.connect(self._on_vector_aoi_changed)
        self.cmb_engine.currentIndexChanged.connect(self._update_ai_status_badge)
        self.chk_auto_gsd.toggled.connect(self._on_auto_gsd_toggled)
        self.btn_browse_gpkg.clicked.connect(self._browse_gpkg)
        self.btn_preview.clicked.connect(self.run_live_preview)
        self.btn_extract.clicked.connect(self.run_full_extraction)
        self.btn_export_html.clicked.connect(self._export_html_clicked)

        proj = QgsProject.instance()
        if proj is not None:
            proj.layersAdded.connect(self._on_project_layers_changed)
            proj.layersRemoved.connect(self._on_project_layers_changed)

        if self.iface is not None and self.iface.mapCanvas() is not None:
            canvas = self.iface.mapCanvas()
            if hasattr(canvas, "destinationCrsChanged"):
                canvas.destinationCrsChanged.connect(self._update_persistent_aoi_overlay)

    def _on_auto_gsd_toggled(self, checked: bool) -> None:
        self.spn_gsd.setEnabled(not checked)
        if not self.current_aoi_5253.isEmpty():
            eff = resolve_adaptive_gsd(
                self.current_aoi_5253.boundingBox(),
                float(self.spn_gsd.value()),
                auto_scale=checked,
            )
            if checked:
                self.spn_gsd.blockSignals(True)
                self.spn_gsd.setValue(eff)
                self.spn_gsd.blockSignals(False)

    def _on_project_layers_changed(self, *_args) -> None:
        try:
            self.refresh_project_layers()
        except RuntimeError:
            pass

    def _clear_persistent_aoi_overlay(self) -> None:
        if self.aoi_canvas_band is not None:
            try:
                self.aoi_canvas_band.reset(GEOM_POLYGON)
                self.aoi_canvas_band.hide()
            except RuntimeError:
                self.aoi_canvas_band = None

    def _update_persistent_aoi_overlay(self) -> None:
        """Render the active EPSG:5253 study area persistently on the live QGIS map canvas."""
        if self.iface is None or self.iface.mapCanvas() is None:
            return
        if self.current_aoi_5253 is None or self.current_aoi_5253.isEmpty():
            self._clear_persistent_aoi_overlay()
            return
        canvas = self.iface.mapCanvas()
        try:
            if self.aoi_canvas_band is None:
                self.aoi_canvas_band = QgsRubberBand(canvas, GEOM_POLYGON)
                self.aoi_canvas_band.setStrokeColor(ACCENT_STROKE)
                self.aoi_canvas_band.setFillColor(ACCENT_FILL)
                self.aoi_canvas_band.setWidth(2.5)
                dash_style = getattr(getattr(Qt, "PenStyle", Qt), "DashLine", None)
                if dash_style is not None:
                    self.aoi_canvas_band.setLineStyle(dash_style)
            canvas_crs = canvas.mapSettings().destinationCrs()
            disp_geom = transform_geometry_from_epsg5253(self.current_aoi_5253, canvas_crs)
            if disp_geom is not None and not disp_geom.isEmpty():
                self.aoi_canvas_band.setToGeometry(disp_geom, None)
                self.aoi_canvas_band.show()
                canvas.refresh()
        except RuntimeError:
            self.aoi_canvas_band = None

    def disconnect_project_signals(self) -> None:
        self._clear_persistent_aoi_overlay()
        if self.iface is not None and self.iface.mapCanvas() is not None:
            canvas = self.iface.mapCanvas()
            if hasattr(canvas, "destinationCrsChanged"):
                try:
                    canvas.destinationCrsChanged.disconnect(self._update_persistent_aoi_overlay)
                except (TypeError, RuntimeError):
                    pass
        proj = QgsProject.instance()
        if proj is not None:
            for sig in (proj.layersAdded, proj.layersRemoved):
                try:
                    sig.disconnect(self._on_project_layers_changed)
                except (TypeError, RuntimeError):
                    pass

    def closeEvent(self, event) -> None:
        self.disconnect_project_signals()
        super().closeEvent(event)

    def retranslate_ui(self) -> None:
        self.setWindowTitle(tr("dock_title"))
        self.lbl_brand_sub.setText(tr("brand_sub"))
        self.tabs.setTabText(0, tr("tab_extract"))
        self.tabs.setTabText(1, tr("tab_rules"))
        self.tabs.setTabText(2, tr("tab_results"))

        self.lbl_sec_source.setText(tr("sec_source"))
        self.lbl_raster.setText(tr("lbl_raster"))
        self.btn_refresh.setText(tr("btn_refresh"))
        self.btn_quick_xyz.setText(tr("btn_quick_xyz"))
        self.lbl_aoi_mode.setText(tr("lbl_aoi_mode"))
        self.btn_draw_rect.setText(tr("btn_draw_rect"))
        self.btn_draw_poly.setText(tr("btn_draw_poly"))
        self.btn_draw_circle.setText(tr("btn_draw_circle"))
        self.btn_use_extent.setText(tr("btn_use_extent"))
        self.btn_clear_aoi.setText(tr("btn_clear_aoi"))
        self.chk_selected_only.setText(tr("chk_selected_only"))

        if self.current_aoi_5253.isEmpty():
            self.lbl_aoi_summary.setText(tr("aoi_empty"))

        self.lbl_sec_targets.setText(tr("sec_targets"))
        self.chk_buildings.setText(tr("chk_buildings"))
        self.chk_trees.setText(tr("chk_trees"))
        self.lbl_engine.setText(tr("lbl_engine"))
        self.cmb_engine.setItemText(0, tr("eng_dinov3"))
        self.cmb_engine.setItemText(1, tr("eng_unet"))
        self.cmb_engine.setItemText(2, tr("eng_obia"))
        self._update_ai_status_badge()

        self.lbl_shape.setText(tr("lbl_shape"))
        self.cmb_shape.setItemText(0, tr("shape_smart"))
        self.cmb_shape.setItemText(1, tr("shape_compact"))
        self.cmb_shape.setItemText(2, tr("shape_ortho"))
        self.cmb_shape.setItemText(3, tr("shape_contour"))

        self.lbl_mode.setText(tr("lbl_mode"))
        self.cmb_mode.setItemText(0, tr("mode_auto"))
        self.cmb_mode.setItemText(1, tr("mode_urban_dense"))
        self.cmb_mode.setItemText(2, tr("mode_suburban"))
        self.chk_auto_gsd.setText(tr("chk_auto_gsd"))
        self.lbl_gsd.setText(tr("lbl_gsd"))
        self.spn_gsd.setEnabled(not self.chk_auto_gsd.isChecked())

        self.lbl_sec_preview.setText(tr("sec_preview"))
        self.preview_widget.set_hint_text(tr("preview_hint"))
        self.btn_preview.setText(tr("btn_preview"))
        self.btn_extract.setText(tr("btn_extract"))

        self.lbl_sec_bldg.setText(tr("sec_bldg_params"))
        self.lbl_min_bldg.setText(tr("lbl_min_bldg_area"))
        self.lbl_max_bldg.setText(tr("lbl_max_bldg_area"))
        self.lbl_mbi_thresh.setText(tr("lbl_mbi_thresh"))
        self.chk_orthogonalize.setText(tr("chk_orthogonalize"))
        self.lbl_simplify.setText(tr("lbl_simplify"))

        self.lbl_sec_tree.setText(tr("sec_tree_params"))
        self.lbl_veg_thresh.setText(tr("lbl_veg_thresh"))
        self.lbl_min_crown.setText(tr("lbl_min_crown"))
        self.lbl_crown_spacing.setText(tr("lbl_crown_spacing"))

        self.lbl_sec_output.setText(tr("sec_output"))
        self.lbl_crs_badge.setText(tr("lbl_crs_badge"))
        self.lbl_gpkg_out.setText(tr("lbl_gpkg_out"))
        self.btn_browse_gpkg.setText(tr("btn_browse_gpkg"))
        self.chk_add_to_map.setText(tr("chk_add_to_map"))

        self.lbl_sec_kpi.setText(tr("sec_kpi"))
        self.lbl_kpi_aoi.setText(tr("kpi_aoi"))
        self.lbl_kpi_bcnt.setText(tr("kpi_bldg_count"))
        self.lbl_kpi_barea.setText(tr("kpi_bldg_area"))
        self.lbl_kpi_tcnt.setText(tr("kpi_tree_count"))
        self.lbl_kpi_carea.setText(tr("kpi_canopy_area"))
        self.lbl_kpi_bcr.setText(tr("kpi_bcr"))
        self.btn_export_html.setText(tr("btn_export_html"))
        self.lbl_status.setText(tr("status_ready"))

    def refresh_project_layers(self) -> None:
        proj = QgsProject.instance()
        if proj is None:
            return
        prev_ras_id = self.cmb_raster.currentData()
        prev_vec_id = self.cmb_aoi_layer.currentData()

        self.cmb_raster.blockSignals(True)
        self.cmb_aoi_layer.blockSignals(True)
        self.cmb_raster.clear()
        self.cmb_aoi_layer.clear()
        self.cmb_aoi_layer.addItem("— Canvas / Manual AOI —", "")

        for lyr_id, lyr in proj.mapLayers().items():
            if not lyr or not lyr.isValid():
                continue
            if lyr.type() == QgsMapLayerType.RasterLayer:
                self.cmb_raster.addItem(lyr.name(), lyr_id)
            elif lyr.type() == QgsMapLayerType.VectorLayer and lyr.geometryType() == GEOM_POLYGON:
                if not lyr.name().startswith("TerraTrace "):
                    self.cmb_aoi_layer.addItem(lyr.name(), lyr_id)

        if prev_ras_id:
            idx = self.cmb_raster.findData(prev_ras_id)
            if idx >= 0:
                self.cmb_raster.setCurrentIndex(idx)
        if prev_vec_id:
            idx = self.cmb_aoi_layer.findData(prev_vec_id)
            if idx >= 0:
                self.cmb_aoi_layer.setCurrentIndex(idx)

        self.cmb_raster.blockSignals(False)
        self.cmb_aoi_layer.blockSignals(False)

    def get_selected_raster_layer(self) -> Optional[QgsRasterLayer]:
        lyr_id = self.cmb_raster.currentData()
        if not lyr_id:
            return None
        lyr = QgsProject.instance().mapLayer(lyr_id)
        return lyr if isinstance(lyr, QgsRasterLayer) and lyr.isValid() else None

    def add_esri_satellite_xyz(self) -> Optional[QgsRasterLayer]:
        uri = (
            "type=xyz&url=https://server.arcgisonline.com/ArcGIS/rest/services/"
            "World_Imagery/MapServer/tile/%7Bz%7D/%7By%7D/%7Bx%7D&zmax=19&zmin=0"
        )
        rl = QgsRasterLayer(uri, "Esri World Imagery (Satellite)", "wms")
        if rl.isValid():
            QgsProject.instance().addMapLayer(rl)
            self.refresh_project_layers()
            idx = self.cmb_raster.findData(rl.id())
            if idx >= 0:
                self.cmb_raster.setCurrentIndex(idx)
            log_info("Added Esri World Imagery XYZ layer to QGIS project.")
            return rl
        log_warning("Could not initialize Esri World Imagery XYZ provider.")
        return None

    def activate_rectangle_tool(self) -> None:
        if self.iface is None or self.iface.mapCanvas() is None:
            return
        canvas = self.iface.mapCanvas()
        if self.rect_tool is None:
            self.rect_tool = RectangleAoiMapTool(canvas)
            self.rect_tool.aoiSelected.connect(self._on_canvas_aoi_drawn)
            self.rect_tool.cancelled.connect(self._deactivate_custom_tools)
        self.btn_draw_poly.setChecked(False)
        self.btn_draw_circle.setChecked(False)
        self.btn_draw_rect.setChecked(True)
        canvas.setMapTool(self.rect_tool)
        self.lbl_status.setText(tr("status_drawing_rect"))

    def activate_polygon_tool(self) -> None:
        if self.iface is None or self.iface.mapCanvas() is None:
            return
        canvas = self.iface.mapCanvas()
        if self.poly_tool is None:
            self.poly_tool = PolygonAoiMapTool(canvas)
            self.poly_tool.aoiSelected.connect(self._on_canvas_aoi_drawn)
            self.poly_tool.cancelled.connect(self._deactivate_custom_tools)
        self.btn_draw_rect.setChecked(False)
        self.btn_draw_circle.setChecked(False)
        self.btn_draw_poly.setChecked(True)
        canvas.setMapTool(self.poly_tool)
        self.lbl_status.setText(tr("status_drawing_poly"))

    def activate_circle_tool(self) -> None:
        if self.iface is None or self.iface.mapCanvas() is None:
            return
        canvas = self.iface.mapCanvas()
        if self.circle_tool is None:
            self.circle_tool = CircleAoiMapTool(canvas)
            self.circle_tool.aoiSelected.connect(self._on_canvas_aoi_drawn)
            self.circle_tool.cancelled.connect(self._deactivate_custom_tools)
        self.btn_draw_rect.setChecked(False)
        self.btn_draw_poly.setChecked(False)
        self.btn_draw_circle.setChecked(True)
        canvas.setMapTool(self.circle_tool)
        self.lbl_status.setText(tr("status_drawing_circle"))

    def _deactivate_custom_tools(self) -> None:
        self.btn_draw_rect.setChecked(False)
        self.btn_draw_poly.setChecked(False)
        self.btn_draw_circle.setChecked(False)
        if self.iface is not None and hasattr(self.iface, "actionPan"):
            pan = self.iface.actionPan()
            if pan is not None:
                pan.trigger()
        self.lbl_status.setText(tr("status_ready"))

    def _on_canvas_aoi_drawn(self, geom: QgsGeometry, crs: QgsCoordinateReferenceSystem) -> None:
        self._deactivate_custom_tools()
        g5253 = transform_geometry_to_epsg5253(geom, crs)
        self.set_aoi_epsg5253(g5253, source_label="Canvas selection")

    def use_canvas_extent_aoi(self) -> None:
        if self.iface is None or self.iface.mapCanvas() is None:
            return
        canvas = self.iface.mapCanvas()
        ext = canvas.extent()
        crs = canvas.mapSettings().destinationCrs()
        g5253 = transform_geometry_to_epsg5253(QgsGeometry.fromRect(ext), crs)
        self.set_aoi_epsg5253(g5253, source_label="Canvas extent")

    def _on_vector_aoi_changed(self) -> None:
        lyr_id = self.cmb_aoi_layer.currentData()
        if not lyr_id:
            return
        lyr = QgsProject.instance().mapLayer(lyr_id)
        if isinstance(lyr, QgsVectorLayer) and lyr.isValid():
            g5253, cnt = extract_layer_aoi_epsg5253(lyr, selected_only=self.chk_selected_only.isChecked())
            if not g5253.isEmpty():
                self.set_aoi_epsg5253(g5253, source_label=f"{lyr.name()} ({cnt} feat)")

    def set_aoi_epsg5253(self, geom_5253: QgsGeometry, source_label: str = "AOI") -> None:
        self.current_aoi_5253 = QgsGeometry(geom_5253)
        if geom_5253 is None or geom_5253.isEmpty():
            self.lbl_aoi_summary.setText(tr("aoi_empty"))
            self._clear_persistent_aoi_overlay()
            return
        area_m2 = geom_5253.area()
        bb = geom_5253.boundingBox()
        eff_gsd = resolve_adaptive_gsd(
            bb,
            float(self.spn_gsd.value()),
            auto_scale=self.chk_auto_gsd.isChecked(),
        )
        if self.chk_auto_gsd.isChecked():
            self.spn_gsd.blockSignals(True)
            self.spn_gsd.setValue(eff_gsd)
            self.spn_gsd.blockSignals(False)

        area_str = f"{area_m2 / 10000.0:,.2f} ha" if area_m2 >= 20000.0 else f"{area_m2:,.1f} m²"
        self.lbl_aoi_summary.setText(
            f"{MANDATORY_CRS_AUTHID} · {source_label} · {area_str} · {eff_gsd:.2f} m/px"
        )
        # Keep the selected AOI visibly outlined on the live QGIS map canvas
        self._update_persistent_aoi_overlay()

    def clear_aoi(self) -> None:
        self.current_aoi_5253 = QgsGeometry()
        if self.rect_tool is not None:
            self.rect_tool.reset()
        if self.poly_tool is not None:
            self.poly_tool.reset()
        if self.circle_tool is not None:
            self.circle_tool.reset()
        self._clear_persistent_aoi_overlay()
        self.cmb_aoi_layer.setCurrentIndex(0)
        self.lbl_aoi_summary.setText(tr("aoi_empty"))
        self.preview_widget.clear_preview()

    def _update_ai_status_badge(self) -> None:
        eng = str(self.cmb_engine.currentData() or "ai_dinov3")
        if eng == "obia_fast":
            self.lbl_ai_status.setObjectName("aiStatusOffline")
            self.lbl_ai_status.setText("Offline Spectral OBIA · MBI + Roof/Shadow Engine")
        elif not is_onnxruntime_available():
            self.lbl_ai_status.setObjectName("aiStatusOffline")
            self.lbl_ai_status.setText(tr("ai_status_no_ort"))
        elif is_model_cached(eng):
            self.lbl_ai_status.setObjectName("aiStatusReady")
            self.lbl_ai_status.setText(tr("ai_status_ready"))
        else:
            self.lbl_ai_status.setObjectName("aiStatusInfo")
            self.lbl_ai_status.setText(tr("ai_status_download"))
        style = self.lbl_ai_status.style()
        if style is not None:
            style.unpolish(self.lbl_ai_status)
            style.polish(self.lbl_ai_status)

    def collect_parameters(self) -> ExtractionParameters:
        return ExtractionParameters(
            extract_buildings=self.chk_buildings.isChecked(),
            extract_trees=self.chk_trees.isChecked(),
            engine_mode=str(self.cmb_engine.currentData() or "ai_dinov3"),
            profile_mode=str(self.cmb_mode.currentData() or "auto"),
            footprint_mode=str(self.cmb_shape.currentData() or "smart_architectural"),
            auto_scale_gsd=self.chk_auto_gsd.isChecked(),
            gsd_m=float(self.spn_gsd.value()),
            min_bldg_area_m2=float(self.spn_min_bldg.value()),
            max_bldg_area_m2=float(self.spn_max_bldg.value()),
            roof_sensitivity=float(self.spn_mbi_thresh.value()),
            orthogonalize=self.chk_orthogonalize.isChecked(),
            simplify_tol_m=float(self.spn_simplify.value()),
            veg_sensitivity=float(self.spn_veg_thresh.value()),
            min_crown_area_m2=float(self.spn_min_crown.value()),
            crown_spacing_m=float(self.spn_crown_spacing.value()),
        )

    def _validate_inputs(self) -> Optional[QgsRasterLayer]:
        raster = self.get_selected_raster_layer()
        if raster is None:
            QMessageBox.warning(self, "TerraTrace", tr("err_no_raster"))
            return None
        if self.current_aoi_5253.isEmpty() or self.current_aoi_5253.area() <= 0.1:
            QMessageBox.warning(self, "TerraTrace", tr("err_no_aoi"))
            return None
        if not self.chk_buildings.isChecked() and not self.chk_trees.isChecked():
            QMessageBox.warning(self, "TerraTrace", tr("err_no_target"))
            return None
        return raster

    def run_live_preview(self) -> None:
        raster = self._validate_inputs()
        if raster is None:
            return
        bb = self.current_aoi_5253.boundingBox()
        eff_gsd = resolve_adaptive_gsd(bb, float(self.spn_gsd.value()), self.chk_auto_gsd.isChecked())
        preview_gsd = max(eff_gsd, max(bb.width(), bb.height()) / 640.0)
        patch = sample_raster_patch_epsg5253(
            raster_layer=raster,
            window_5253=bb,
            gsd_m=preview_gsd,
            aoi_geom_5253=self.current_aoi_5253,
            max_dim=640,
        )
        self.preview_widget.update_from_patch(patch, aoi_geom=self.current_aoi_5253)
        self.lbl_status.setText(f"Preview sampled · {patch.gsd_x:.2f} m/px · {MANDATORY_CRS_AUTHID}")

    def run_full_extraction(self) -> Optional[ExtractionSynthesisResult]:
        raster = self._validate_inputs()
        if raster is None:
            return None

        params = self.collect_parameters()
        self.btn_extract.setEnabled(False)
        self.progress.setValue(5)
        self.lbl_status.setText(tr("status_running"))
        QApplication.processEvents()

        try:
            def _on_progress(pct: int) -> None:
                self.progress.setValue(int(pct))
                QApplication.processEvents()

            result = run_extraction_pipeline(
                raster_layer=raster,
                aoi_geom_5253=self.current_aoi_5253,
                params=params,
                progress_cb=_on_progress,
            )
            self.last_result = result

            if result.preview_patch is not None:
                self.preview_widget.update_from_patch(
                    result.preview_patch,
                    buildings=result.buildings,
                    trees=result.trees,
                    aoi_geom=self.current_aoi_5253,
                )

            self._populate_telemetry(result)

            layers_to_save = []
            proj = QgsProject.instance()
            synth_lyr = build_aoi_synthesis_layer(self.current_aoi_5253, result)
            layers_to_save.append((synth_lyr, "study_area_synthesis"))

            bldg_lyr = None
            if params.extract_buildings:
                bldg_lyr = build_buildings_vector_layer(result.buildings)
                layers_to_save.append((bldg_lyr, "buildings_epsg5253"))

            tree_lyr = None
            if params.extract_trees:
                tree_lyr = build_trees_vector_layer(result.trees)
                layers_to_save.append((tree_lyr, "tree_crowns_epsg5253"))

            gpkg_path = self.txt_gpkg.text().strip()
            if gpkg_path:
                save_layers_to_geopackage(gpkg_path, layers_to_save)

            if self.chk_add_to_map.isChecked() and proj is not None:
                proj.addMapLayer(synth_lyr)
                if tree_lyr is not None:
                    proj.addMapLayer(tree_lyr)
                if bldg_lyr is not None:
                    proj.addMapLayer(bldg_lyr)

            eng_lbl = {
                "ai_dinov3": "DINOv3 AI",
                "ai_unet": "U-Net AI",
                "obia_fast": "OBIA",
            }.get(getattr(result, "used_ai_engine", "obia_fast"), "AI")
            self._update_ai_status_badge()
            self.lbl_status.setText(
                f"Done · {eng_lbl} · {len(result.buildings)} buildings, {len(result.trees)} trees · {result.sampled_gsd_m:.2f} m/px · {MANDATORY_CRS_AUTHID}"
            )
            return result
        finally:
            self.btn_extract.setEnabled(True)

    def _populate_telemetry(self, res: ExtractionSynthesisResult) -> None:
        self.val_kpi_aoi.setText(f"{res.aoi_area_m2:,.0f} m²")
        self.val_kpi_bcnt.setText(f"{len(res.buildings)}")
        self.val_kpi_barea.setText(f"{res.built_area_m2:,.1f} m²")
        self.val_kpi_tcnt.setText(f"{len(res.trees)}")
        self.val_kpi_carea.setText(f"{res.canopy_area_m2:,.1f} m²")
        self.val_kpi_bcr.setText(f"{res.bcr_taks * 100.0:.1f}%")

    def _browse_gpkg(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save GeoPackage (EPSG:5253)",
            "",
            "GeoPackage (*.gpkg)",
        )
        if path:
            if not path.lower().endswith(".gpkg"):
                path += ".gpkg"
            self.txt_gpkg.setText(path)

    def _export_html_clicked(self) -> None:
        if self.last_result is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export TerraTrace Synthesis Report",
            "terratrace_synthesis_report.html",
            "HTML Report (*.html)",
        )
        if path:
            ras = self.get_selected_raster_layer()
            rname = ras.name() if ras is not None else "Satellite Layer"
            export_html_synthesis_report(path, self.last_result, self.collect_parameters(), raster_name=rname)
            self.lbl_status.setText(f"Exported HTML report · {os.path.basename(path)}")
