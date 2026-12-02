# -*- coding: utf-8 -*-
"""
TerraTrace - Qt5 / Qt6 and QGIS 3 / QGIS 4 Unified Compatibility Layer.
Strictly imports exclusively from qgis.PyQt (never bare PyQt5/PyQt6),
provides scoped enum resolution for Qt6 with transparent Qt5 fallbacks,
and supplies QMetaType / QVariant field constructors.
"""

from qgis.PyQt.QtCore import Qt, QVariant
from qgis.PyQt.QtWidgets import (
    QAction,
    QDialog,
    QFrame,
    QHeaderView,
    QMessageBox,
    QSizePolicy,
)
from qgis.PyQt.QtGui import QColor, QFont, QImage, QPainter
from qgis.core import (
    Qgis,
    QgsField,
    QgsMapLayerProxyModel,
    QgsMessageLog,
    QgsWkbTypes,
)

try:
    from qgis.PyQt.QtCore import QMetaType
except ImportError:
    QMetaType = None

PLUGIN_TAG = "TerraTrace"


def resolve_enum(scope, scoped_class_name: str, enum_name: str):
    """Safely resolve an enum across Qt5 (unscoped) and Qt6 (scoped)."""
    scoped_class = getattr(scope, scoped_class_name, None)
    if scoped_class is not None and hasattr(scoped_class, enum_name):
        return getattr(scoped_class, enum_name)
    if hasattr(scope, enum_name):
        return getattr(scope, enum_name)
    return 0


# Qt Alignment Flags
ALIGN_CENTER = resolve_enum(Qt, "AlignmentFlag", "AlignCenter")
ALIGN_LEFT = resolve_enum(Qt, "AlignmentFlag", "AlignLeft")
ALIGN_RIGHT = resolve_enum(Qt, "AlignmentFlag", "AlignRight")
ALIGN_VCENTER = resolve_enum(Qt, "AlignmentFlag", "AlignVCenter")

# Qt Check States & Cursors & Orientations & Mouse Buttons & Keys
CHECKED = resolve_enum(Qt, "CheckState", "Checked")
UNCHECKED = resolve_enum(Qt, "CheckState", "Unchecked")
CROSS_CURSOR = resolve_enum(Qt, "CursorShape", "CrossCursor")
POINTING_HAND_CURSOR = resolve_enum(Qt, "CursorShape", "PointingHandCursor")
LEFT_BUTTON = resolve_enum(Qt, "MouseButton", "LeftButton")
RIGHT_BUTTON = resolve_enum(Qt, "MouseButton", "RightButton")
KEY_ESCAPE = resolve_enum(Qt, "Key", "Key_Escape")
HORIZONTAL = resolve_enum(Qt, "Orientation", "Horizontal")
VERTICAL = resolve_enum(Qt, "Orientation", "Vertical")
KEEP_ASPECT_RATIO = resolve_enum(Qt, "AspectRatioMode", "KeepAspectRatio")
SMOOTH_TRANSFORMATION = resolve_enum(Qt, "TransformationMode", "SmoothTransformation")
NO_BRUSH = resolve_enum(Qt, "BrushStyle", "NoBrush")
SOLID_LINE = resolve_enum(Qt, "PenStyle", "SolidLine")
DASH_LINE = resolve_enum(Qt, "PenStyle", "DashLine")

# Qt Dock Widget Areas
DOCK_RIGHT = resolve_enum(Qt, "DockWidgetArea", "RightDockWidgetArea")
DOCK_LEFT = resolve_enum(Qt, "DockWidgetArea", "LeftDockWidgetArea")
DOCK_ALL = resolve_enum(Qt, "DockWidgetArea", "AllDockWidgetAreas")

# QFrame Shapes & Size Policies
FRAME_NO_FRAME = resolve_enum(QFrame, "Shape", "NoFrame")
POLICY_EXPANDING = resolve_enum(QSizePolicy, "Policy", "Expanding")
POLICY_PREFERRED = resolve_enum(QSizePolicy, "Policy", "Preferred")
POLICY_FIXED = resolve_enum(QSizePolicy, "Policy", "Fixed")

# QHeaderView Resize Modes
HEADER_STRETCH = resolve_enum(QHeaderView, "ResizeMode", "Stretch")
HEADER_RESIZE_TO_CONTENTS = resolve_enum(QHeaderView, "ResizeMode", "ResizeToContents")

# QPainter Render Hints & QImage Formats
ANTIALIASING = resolve_enum(QPainter, "RenderHint", "Antialiasing")
SMOOTH_PIXMAP = resolve_enum(QPainter, "RenderHint", "SmoothPixmapTransform")
IMAGE_ARGB32 = resolve_enum(QImage, "Format", "Format_ARGB32_Premultiplied")
IMAGE_RGB888 = resolve_enum(QImage, "Format", "Format_RGB888")

# QMessageBox Standard Buttons
BTN_OK = resolve_enum(QMessageBox, "StandardButton", "Ok")
BTN_CANCEL = resolve_enum(QMessageBox, "StandardButton", "Cancel")
BTN_YES = resolve_enum(QMessageBox, "StandardButton", "Yes")
BTN_NO = resolve_enum(QMessageBox, "StandardButton", "No")

# QGIS Geometry & Layer Proxy Filters
GEOM_POINT = resolve_enum(QgsWkbTypes, "GeometryType", "PointGeometry")
GEOM_LINE = resolve_enum(QgsWkbTypes, "GeometryType", "LineGeometry")
GEOM_POLYGON = resolve_enum(QgsWkbTypes, "GeometryType", "PolygonGeometry")

FILTER_RASTER = resolve_enum(QgsMapLayerProxyModel, "Filter", "RasterLayer")
FILTER_POLYGON = resolve_enum(QgsMapLayerProxyModel, "Filter", "PolygonLayer")


def make_field(name: str, kind: str, length: int = 0, precision: int = 0) -> QgsField:
    """Create a QgsField compatible across QGIS 3 (QVariant) and QGIS 4 (QMetaType.Type)."""
    if QMetaType is not None and hasattr(QMetaType, "Type"):
        type_map = {
            "int": QMetaType.Type.Int,
            "double": QMetaType.Type.Double,
            "str": QMetaType.Type.QString,
        }
        if kind in type_map:
            try:
                return QgsField(name, type_map[kind], "", length, precision)
            except TypeError:
                pass
    fallback_map = {
        "int": getattr(QVariant, "Int", 2),
        "double": getattr(QVariant, "Double", 6),
        "str": getattr(QVariant, "String", 10),
    }
    return QgsField(name, fallback_map[kind], "", length, precision)


def exec_dialog(dialog: QDialog) -> int:
    """Execute a dialog using Qt6 .exec() if available, falling back to Qt5 .exec_()."""
    if dialog is None:
        return 0
    fn = getattr(dialog, "exec", getattr(dialog, "exec_", None))
    if callable(fn):
        return fn()
    return 0


QActionCompat = QAction


def log_info(message: str) -> None:
    level = getattr(getattr(Qgis, "MessageLevel", Qgis), "Info", 0)
    QgsMessageLog.logMessage(str(message), PLUGIN_TAG, level)


def log_warning(message: str) -> None:
    level = getattr(getattr(Qgis, "MessageLevel", Qgis), "Warning", 1)
    QgsMessageLog.logMessage(str(message), PLUGIN_TAG, level)


def log_critical(message: str) -> None:
    level = getattr(getattr(Qgis, "MessageLevel", Qgis), "Critical", 2)
    QgsMessageLog.logMessage(str(message), PLUGIN_TAG, level)
