# -*- coding: utf-8 -*-
"""
TerraTrace - Minimalist Architectural Studio Dock Widget (v3.2.0, 100% English, Qt5 & Qt6).

Design Philosophy:
- Effortless single-screen workflow: Imagery -> Study Area (Box / Polygon / Circle) -> Extract.
- Zero tab clutter, zero redundant widgets; optional collapsed Advanced drawer preserves
  researcher parameter control (Academic Rule 5) without crowding the primary canvas.
- Persistent map-canvas AOI highlight keeps the drawn box, polygon, or circle clearly visible
  until reset.
"""

import os
from typing import Optional

from qgis.PyQt.QtCore import Qt
from qgis.PyQt.QtGui import QPixmap
from qgis.PyQt.QtWidgets import (
    QApplication,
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
    QVBoxLayout,
    QWidget,
)
from qgis.core import (
    QgsCoordinateReferenceSystem,
    QgsGeometry,
    QgsMapLayerType,
    QgsProject,
    QgsRasterLayer,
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
from .qt_compat import (
    DOCK_ALL,
    FRAME_NO_FRAME,
    GEOM_POLYGON,
    KEEP_ASPECT_RATIO,
    SMOOTH_TRANSFORMATION,
    log_info,
    log_warning,
)


MINIMAL_QSS = """
QDockWidget {
    background-color: #F6F7F9;
    color: #0F172A;
    font-family: "Geist", "Segoe UI", "Inter", system-ui, sans-serif;
    font-size: 12px;
}
QWidget#studioRoot, QWidget#scrollBody {
    background-color: #F6F7F9;
    color: #0F172A;
}
QScrollArea {
    background-color: #F6F7F9;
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
QLabel#crsTag {
    color: #94A3B8;
    background-color: #1E293B;
    border: 1px solid #334155;
    border-radius: 5px;
    padding: 3px 7px;
    font-family: "Geist Mono", "Cascadia Mono", Consolas, monospace;
    font-size: 10px;
    font-weight: 600;
}
QFrame#stepCard {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
}
QLabel#eyebrow {
    color: #64748B;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.6px;
}
QLabel#fieldLabel {
    color: #475569;
    font-size: 11px;
    font-weight: 600;
}
QLabel#aoiHint {
    color: #64748B;
    background-color: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 7px;
    padding: 8px 10px;
    font-size: 11px;
    font-weight: 500;
}
QLabel#aoiActive {
    color: #1E40AF;
    background-color: #EFF6FF;
    border: 1px solid #BFDBFE;
    border-radius: 7px;
    padding: 8px 10px;
    font-family: "Geist Mono", "Cascadia Mono", Consolas, monospace;
    font-size: 11px;
    font-weight: 600;
}
QComboBox, QLineEdit, QDoubleSpinBox {
    background-color: #FFFFFF;
    color: #0F172A;
    border: 1px solid #CBD5E1;
    border-radius: 7px;
    padding: 6px 10px;
    min-height: 24px;
    font-size: 12px;
}
QComboBox:focus, QLineEdit:focus, QDoubleSpinBox:focus {
    border: 1px solid #1A4BE0;
}
QComboBox::drop-down {
    border: none;
    width: 22px;
}
QPushButton {
    background-color: #FFFFFF;
    color: #0F172A;
    border: 1px solid #CBD5E1;
    border-radius: 7px;
    padding: 7px 11px;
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
QPushButton#drawToolBtn {
    background-color: #F8FAFC;
    color: #0F172A;
    border: 1px solid #CBD5E1;
    border-radius: 7px;
    padding: 9px 10px;
    font-size: 12px;
    font-weight: 600;
}
QPushButton#drawToolBtn:hover {
    background-color: #EFF6FF;
    border-color: #93C5FD;
    color: #1E40AF;
}
QPushButton#drawToolBtn:checked {
    background-color: #0F172A;
    color: #FFFFFF;
    border-color: #0F172A;
}
QPushButton#targetBldg {
    background-color: #F8FAFC;
    color: #64748B;
    border: 1px solid #E2E8F0;
    border-radius: 8px;
    padding: 9px 12px;
    font-size: 12px;
    font-weight: 600;
}
QPushButton#targetBldg:checked {
    background-color: #FEF2F2;
    color: #991B1B;
    border: 1.5px solid #DA553E;
}
QPushButton#targetTree {
    background-color: #F8FAFC;
    color: #64748B;
    border: 1px solid #E2E8F0;
    border-radius: 8px;
    padding: 9px 12px;
    font-size: 12px;
    font-weight: 600;
}
QPushButton#targetTree:checked {
    background-color: #F0FDF4;
    color: #166534;
    border: 1.5px solid #15803D;
}
QPushButton#ghostBtn {
    background-color: transparent;
    color: #64748B;
    border: none;
    padding: 2px 4px;
    min-height: 18px;
    font-size: 11px;
    font-weight: 600;
}
QPushButton#ghostBtn:hover {
    color: #0F172A;
}
QPushButton#iconBtn {
    background-color: #FFFFFF;
    color: #475569;
    border: 1px solid #CBD5E1;
    border-radius: 7px;
    padding: 6px 0px;
    min-width: 34px;
    max-width: 34px;
    font-size: 14px;
    font-weight: 600;
}
QPushButton#iconBtn:hover {
    background-color: #F8FAFC;
    color: #0F172A;
}
QPushButton#primaryActionBtn {
    background-color: #1A4BE0;
    color: #FFFFFF;
    border: none;
    border-radius: 8px;
    min-height: 46px;
    max-height: 46px;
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
QFrame#resultCard {
    background-color: #FFFFFF;
    border: 1px solid #BFDBFE;
    border-radius: 10px;
}
QLabel#resultText {
    color: #0F172A;
    font-family: "Geist Mono", "Cascadia Mono", Consolas, monospace;
    font-size: 11px;
    font-weight: 600;
}
QFrame#footerBar {
    background-color: #FFFFFF;
    border-top: 1px solid #E2E8F0;
}
QLabel#statusLabel {
    color: #64748B;
    font-size: 11px;
    font-weight: 500;
}
QProgressBar {
    background-color: #E2E8F0;
    border: none;
    border-radius: 2px;
    min-height: 4px;
    max-height: 4px;
}
QProgressBar::chunk {
    background-color: #1A4BE0;
    border-radius: 2px;
}
"""


class TerraTraceDockWidget(QDockWidget):
    """Minimalist, 100% English QGIS Studio Dock Widget for TerraTrace v3.2.0."""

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
        self.setStyleSheet(MINIMAL_QSS)

        self._build_ui()
        self._wire_signals()
        self.refresh_project_layers()
        self.retranslate_ui()

    @staticmethod
    def _make_card() -> tuple:
        card = QFrame()
        card.setObjectName("stepCard")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(13, 10, 13, 12)
        lay.setSpacing(8)
        return card, lay

    def _build_ui(self) -> None:
        root = QWidget()
        root.setObjectName("studioRoot")
        root_lay = QVBoxLayout(root)
        root_lay.setContentsMargins(0, 0, 0, 0)
        root_lay.setSpacing(0)

        min_len_policy = getattr(
            getattr(QComboBox, "SizeAdjustPolicy", QComboBox),
            "AdjustToMinimumContentsLengthWithIcon",
            2,
        )

        # 1. Clean Dark Slate Header
        header = QFrame()
        header.setObjectName("navHeader")
        h_lay = QHBoxLayout(header)
        h_lay.setContentsMargins(16, 13, 16, 13)
        h_lay.setSpacing(11)

        icon_lbl = QLabel()
        icon_lbl.setFixedSize(32, 32)
        icon_path = os.path.join(os.path.dirname(__file__), "icon.png")
        if os.path.exists(icon_path):
            pix = QPixmap(icon_path).scaled(32, 32, KEEP_ASPECT_RATIO, SMOOTH_TRANSFORMATION)
            icon_lbl.setPixmap(pix)
        h_lay.addWidget(icon_lbl)

        brand_col = QVBoxLayout()
        brand_col.setSpacing(1)
        self.lbl_brand_title = QLabel("TerraTrace")
        self.lbl_brand_title.setObjectName("brandTitle")
        self.lbl_brand_sub = QLabel()
        self.lbl_brand_sub.setObjectName("brandSub")
        brand_col.addWidget(self.lbl_brand_title)
        brand_col.addWidget(self.lbl_brand_sub)
        h_lay.addLayout(brand_col, 1)

        self.lbl_crs_tag = QLabel("EPSG:5253")
        self.lbl_crs_tag.setObjectName("crsTag")
        h_lay.addWidget(self.lbl_crs_tag)
        root_lay.addWidget(header)

        # 2. Scrollable Single-Screen Body (Fits cleanly without scrolling in default state)
        body = QWidget()
        body.setObjectName("scrollBody")
        lay = QVBoxLayout(body)
        lay.setContentsMargins(12, 12, 12, 10)
        lay.setSpacing(9)

        # Card 1: Satellite Imagery
        card_img, c1 = self._make_card()
        self.lbl_sec_imagery = QLabel()
        self.lbl_sec_imagery.setObjectName("eyebrow")
        c1.addWidget(self.lbl_sec_imagery)

        ras_row = QHBoxLayout()
        ras_row.setSpacing(6)
        self.cmb_raster = QComboBox()
        self.cmb_raster.setSizeAdjustPolicy(min_len_policy)
        self.btn_refresh = QPushButton("↻")
        self.btn_refresh.setObjectName("iconBtn")
        self.btn_refresh.setToolTip("Refresh project layers")
        self.btn_quick_xyz = QPushButton()
        self.btn_quick_xyz.setToolTip("Add Esri World Imagery satellite basemap")
        ras_row.addWidget(self.cmb_raster, 1)
        ras_row.addWidget(self.btn_refresh)
        ras_row.addWidget(self.btn_quick_xyz)
        c1.addLayout(ras_row)
        lay.addWidget(card_img)

        # Card 2: Study Area Selection (Box / Polygon / Circle + Persistent Map Highlight)
        card_aoi, c2 = self._make_card()
        aoi_head = QHBoxLayout()
        aoi_head.setSpacing(6)
        self.lbl_sec_area = QLabel()
        self.lbl_sec_area.setObjectName("eyebrow")
        self.btn_clear_aoi = QPushButton()
        self.btn_clear_aoi.setObjectName("ghostBtn")
        aoi_head.addWidget(self.lbl_sec_area)
        aoi_head.addStretch(1)
        aoi_head.addWidget(self.btn_clear_aoi)
        c2.addLayout(aoi_head)

        draw_row = QHBoxLayout()
        draw_row.setSpacing(8)
        self.btn_draw_rect = QPushButton()
        self.btn_draw_rect.setObjectName("drawToolBtn")
        self.btn_draw_rect.setCheckable(True)
        self.btn_draw_poly = QPushButton()
        self.btn_draw_poly.setObjectName("drawToolBtn")
        self.btn_draw_poly.setCheckable(True)
        self.btn_draw_circle = QPushButton()
        self.btn_draw_circle.setObjectName("drawToolBtn")
        self.btn_draw_circle.setCheckable(True)
        draw_row.addWidget(self.btn_draw_rect, 1)
        draw_row.addWidget(self.btn_draw_poly, 1)
        draw_row.addWidget(self.btn_draw_circle, 1)
        c2.addLayout(draw_row)

        self.cmb_aoi_layer = QComboBox()
        self.cmb_aoi_layer.setSizeAdjustPolicy(min_len_policy)
        c2.addWidget(self.cmb_aoi_layer)

        self.lbl_aoi_summary = QLabel()
        self.lbl_aoi_summary.setObjectName("aoiHint")
        self.lbl_aoi_summary.setWordWrap(True)
        c2.addWidget(self.lbl_aoi_summary)
        lay.addWidget(card_aoi)

        # Card 3: Extract Targets + Collapsible Advanced Drawer (closed by default)
        card_tgt, c3 = self._make_card()
        self.lbl_sec_targets = QLabel()
        self.lbl_sec_targets.setObjectName("eyebrow")
        c3.addWidget(self.lbl_sec_targets)

        tgt_row = QHBoxLayout()
        tgt_row.setSpacing(8)
        self.chk_buildings = QPushButton()
        self.chk_buildings.setObjectName("targetBldg")
        self.chk_buildings.setCheckable(True)
        self.chk_buildings.setChecked(True)
        self.chk_trees = QPushButton()
        self.chk_trees.setObjectName("targetTree")
        self.chk_trees.setCheckable(True)
        self.chk_trees.setChecked(True)
        tgt_row.addWidget(self.chk_buildings, 1)
        tgt_row.addWidget(self.chk_trees, 1)
        c3.addLayout(tgt_row)

        self.btn_advanced = QPushButton()
        self.btn_advanced.setObjectName("ghostBtn")
        self.btn_advanced.setCheckable(True)
        self.btn_advanced.setChecked(False)
        adv_row = QHBoxLayout()
        adv_row.addWidget(self.btn_advanced)
        adv_row.addStretch(1)
        c3.addLayout(adv_row)

        # Hidden-by-default Advanced Panel (Rule 5 auditable researcher controls)
        self.adv_panel = QWidget()
        adv_lay = QVBoxLayout(self.adv_panel)
        adv_lay.setContentsMargins(0, 4, 0, 0)
        adv_lay.setSpacing(8)

        self.lbl_engine = QLabel()
        self.lbl_engine.setObjectName("fieldLabel")
        self.cmb_engine = QComboBox()
        self.cmb_engine.setSizeAdjustPolicy(min_len_policy)
        self.cmb_engine.addItem("", "ai_dinov3")
        self.cmb_engine.addItem("", "ai_unet")
        self.cmb_engine.addItem("", "obia_fast")
        adv_lay.addWidget(self.lbl_engine)
        adv_lay.addWidget(self.cmb_engine)

        self.lbl_shape = QLabel()
        self.lbl_shape.setObjectName("fieldLabel")
        self.cmb_shape = QComboBox()
        self.cmb_shape.setSizeAdjustPolicy(min_len_policy)
        self.cmb_shape.addItem("", "smart_architectural")
        self.cmb_shape.addItem("", "compact_quad")
        self.cmb_shape.addItem("", "orthogonal")
        self.cmb_shape.addItem("", "contour")
        adv_lay.addWidget(self.lbl_shape)
        adv_lay.addWidget(self.cmb_shape)

        num_grid = QGridLayout()
        num_grid.setHorizontalSpacing(8)
        num_grid.setVerticalSpacing(4)
        self.lbl_min_bldg = QLabel()
        self.lbl_min_bldg.setObjectName("fieldLabel")
        self.spn_min_bldg = QDoubleSpinBox()
        self.spn_min_bldg.setRange(4.0, 5000.0)
        self.spn_min_bldg.setDecimals(1)
        self.spn_min_bldg.setValue(34.0)

        self.lbl_mbi_thresh = QLabel()
        self.lbl_mbi_thresh.setObjectName("fieldLabel")
        self.spn_mbi_thresh = QDoubleSpinBox()
        self.spn_mbi_thresh.setRange(0.10, 0.90)
        self.spn_mbi_thresh.setSingleStep(0.04)
        self.spn_mbi_thresh.setDecimals(2)
        self.spn_mbi_thresh.setValue(0.52)

        num_grid.addWidget(self.lbl_min_bldg, 0, 0)
        num_grid.addWidget(self.lbl_mbi_thresh, 0, 1)
        num_grid.addWidget(self.spn_min_bldg, 1, 0)
        num_grid.addWidget(self.spn_mbi_thresh, 1, 1)
        adv_lay.addLayout(num_grid)

        self.lbl_gpkg_out = QLabel()
        self.lbl_gpkg_out.setObjectName("fieldLabel")
        adv_lay.addWidget(self.lbl_gpkg_out)
        gpkg_row = QHBoxLayout()
        gpkg_row.setSpacing(6)
        self.txt_gpkg = QLineEdit()
        self.txt_gpkg.setPlaceholderText("path/to/output_5253.gpkg")
        self.btn_browse_gpkg = QPushButton()
        gpkg_row.addWidget(self.txt_gpkg, 1)
        gpkg_row.addWidget(self.btn_browse_gpkg)
        adv_lay.addLayout(gpkg_row)

        self.adv_panel.setVisible(False)
        c3.addWidget(self.adv_panel)
        lay.addWidget(card_tgt)
        lay.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(FRAME_NO_FRAME)
        h_off = getattr(getattr(Qt, "ScrollBarPolicy", Qt), "ScrollBarAlwaysOff", 1)
        scroll.setHorizontalScrollBarPolicy(h_off)
        scroll.setWidget(body)
        root_lay.addWidget(scroll, 1)

        # 3. Pinned Minimal Footer with Single Primary CTA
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

        status_row = QHBoxLayout()
        status_row.setSpacing(6)
        self.lbl_status = QLabel()
        self.lbl_status.setObjectName("statusLabel")
        self.btn_export_html = QPushButton()
        self.btn_export_html.setObjectName("ghostBtn")
        self.btn_export_html.setVisible(False)
        status_row.addWidget(self.lbl_status, 1)
        status_row.addWidget(self.btn_export_html)
        f_lay.addLayout(status_row)

        self.btn_extract = QPushButton()
        self.btn_extract.setObjectName("primaryActionBtn")
        f_lay.addWidget(self.btn_extract)

        root_lay.addWidget(footer)
        self.setWidget(root)
        self.setMinimumWidth(340)

    def _wire_signals(self) -> None:
        self.btn_refresh.clicked.connect(self.refresh_project_layers)
        self.btn_quick_xyz.clicked.connect(self.add_esri_satellite_xyz)
        self.btn_draw_rect.clicked.connect(self.activate_rectangle_tool)
        self.btn_draw_poly.clicked.connect(self.activate_polygon_tool)
        self.btn_draw_circle.clicked.connect(self.activate_circle_tool)
        self.btn_clear_aoi.clicked.connect(self.clear_aoi)
        self.cmb_aoi_layer.currentIndexChanged.connect(self._on_vector_aoi_changed)
        self.chk_buildings.toggled.connect(self._sync_cta_label)
        self.chk_trees.toggled.connect(self._sync_cta_label)
        self.btn_advanced.toggled.connect(self._toggle_advanced)
        self.btn_browse_gpkg.clicked.connect(self._browse_gpkg)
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

    def _toggle_advanced(self, expanded: bool) -> None:
        self.adv_panel.setVisible(bool(expanded))
        self.btn_advanced.setText(tr("btn_advanced_open") if expanded else tr("btn_advanced_closed"))

    def _sync_cta_label(self) -> None:
        b = self.chk_buildings.isChecked()
        t = self.chk_trees.isChecked()
        self.chk_buildings.setText(("● " if b else "○ ") + tr("chk_buildings"))
        self.chk_trees.setText(("● " if t else "○ ") + tr("chk_trees"))
        if b and t:
            self.btn_extract.setText(tr("btn_extract_both"))
        elif b:
            self.btn_extract.setText(tr("btn_extract_bldg"))
        elif t:
            self.btn_extract.setText(tr("btn_extract_tree"))
        else:
            self.btn_extract.setText(tr("btn_extract_both"))

    def _set_aoi_pill_style(self, active: bool) -> None:
        self.lbl_aoi_summary.setObjectName("aoiActive" if active else "aoiHint")
        style = self.lbl_aoi_summary.style()
        if style is not None:
            style.unpolish(self.lbl_aoi_summary)
            style.polish(self.lbl_aoi_summary)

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
        self.lbl_sec_imagery.setText(tr("sec_imagery"))
        self.btn_quick_xyz.setText(tr("btn_quick_xyz"))
        self.lbl_sec_area.setText(tr("sec_area"))
        self.btn_draw_rect.setText(tr("btn_draw_rect"))
        self.btn_draw_poly.setText(tr("btn_draw_poly"))
        self.btn_draw_circle.setText(tr("btn_draw_circle"))
        self.btn_clear_aoi.setText(tr("btn_clear_aoi"))

        if self.current_aoi_5253.isEmpty():
            self.lbl_aoi_summary.setText(tr("aoi_empty"))
            self._set_aoi_pill_style(False)

        self.lbl_sec_targets.setText(tr("sec_targets"))
        self._sync_cta_label()
        self.btn_advanced.setText(
            tr("btn_advanced_open") if self.btn_advanced.isChecked() else tr("btn_advanced_closed")
        )
        self.lbl_engine.setText(tr("lbl_engine"))
        self.cmb_engine.setItemText(0, tr("eng_dinov3"))
        self.cmb_engine.setItemText(1, tr("eng_unet"))
        self.cmb_engine.setItemText(2, tr("eng_obia"))

        self.lbl_shape.setText(tr("lbl_shape"))
        self.cmb_shape.setItemText(0, tr("shape_smart"))
        self.cmb_shape.setItemText(1, tr("shape_compact"))
        self.cmb_shape.setItemText(2, tr("shape_ortho"))
        self.cmb_shape.setItemText(3, tr("shape_contour"))

        self.lbl_min_bldg.setText(tr("lbl_min_bldg_area"))
        self.lbl_mbi_thresh.setText(tr("lbl_mbi_thresh"))
        self.lbl_gpkg_out.setText(tr("lbl_gpkg_out"))
        self.btn_browse_gpkg.setText(tr("btn_browse_gpkg"))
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
        self.cmb_aoi_layer.addItem(tr("aoi_layer_placeholder"), "")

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
        rl = QgsRasterLayer(uri, "Esri World Imagery", "wms")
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
        self.set_aoi_epsg5253(g5253, source_label="Selected area")

    def _on_vector_aoi_changed(self) -> None:
        lyr_id = self.cmb_aoi_layer.currentData()
        if not lyr_id:
            return
        lyr = QgsProject.instance().mapLayer(lyr_id)
        if isinstance(lyr, QgsVectorLayer) and lyr.isValid():
            g5253, _cnt = extract_layer_aoi_epsg5253(lyr, selected_only=False)
            if not g5253.isEmpty():
                self.set_aoi_epsg5253(g5253, source_label=lyr.name())

    def set_aoi_epsg5253(self, geom_5253: QgsGeometry, source_label: str = "Selected area") -> None:
        self.current_aoi_5253 = QgsGeometry(geom_5253)
        if geom_5253 is None or geom_5253.isEmpty():
            self.lbl_aoi_summary.setText(tr("aoi_empty"))
            self._set_aoi_pill_style(False)
            self._clear_persistent_aoi_overlay()
            return
        area_m2 = geom_5253.area()
        area_str = f"{area_m2 / 10000.0:,.2f} ha" if area_m2 >= 10000.0 else f"{area_m2:,.0f} m²"
        self.lbl_aoi_summary.setText(f"{source_label} · {area_str}")
        self._set_aoi_pill_style(True)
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
        self.cmb_aoi_layer.blockSignals(True)
        self.cmb_aoi_layer.setCurrentIndex(0)
        self.cmb_aoi_layer.blockSignals(False)
        self.lbl_aoi_summary.setText(tr("aoi_empty"))
        self._set_aoi_pill_style(False)
        self.btn_export_html.setVisible(False)
        self.progress.setValue(0)
        self.lbl_status.setText(tr("status_ready"))

    def collect_parameters(self) -> ExtractionParameters:
        return ExtractionParameters(
            extract_buildings=self.chk_buildings.isChecked(),
            extract_trees=self.chk_trees.isChecked(),
            engine_mode=str(self.cmb_engine.currentData() or "ai_dinov3"),
            profile_mode="auto",
            footprint_mode=str(self.cmb_shape.currentData() or "smart_architectural"),
            auto_scale_gsd=True,
            gsd_m=0.35,
            min_bldg_area_m2=float(self.spn_min_bldg.value()),
            max_bldg_area_m2=35000.0,
            roof_sensitivity=float(self.spn_mbi_thresh.value()),
            orthogonalize=True,
            simplify_tol_m=0.35,
            veg_sensitivity=0.52,
            min_crown_area_m2=3.5,
            crown_spacing_m=3.2,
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

            if proj is not None:
                proj.addMapLayer(synth_lyr)
                if tree_lyr is not None:
                    proj.addMapLayer(tree_lyr)
                if bldg_lyr is not None:
                    proj.addMapLayer(bldg_lyr)

            self.btn_export_html.setVisible(True)
            self.lbl_status.setText(
                f"Done · {len(result.buildings)} buildings · {len(result.trees)} trees"
            )
            return result
        finally:
            self.btn_extract.setEnabled(True)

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
            "Export TerraTrace Report",
            "terratrace_report.html",
            "HTML Report (*.html)",
        )
        if path:
            ras = self.get_selected_raster_layer()
            rname = ras.name() if ras is not None else "Satellite Layer"
            export_html_synthesis_report(path, self.last_result, self.collect_parameters(), raster_name=rname)
            self.lbl_status.setText(f"Report exported · {os.path.basename(path)}")
