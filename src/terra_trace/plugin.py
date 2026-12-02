# -*- coding: utf-8 -*-
"""
TerraTrace - Main QGIS Plugin Lifecycle Controller (QGIS 3.22 – 4.99, Qt5 & Qt6).
Registers Toolbar Action, Menu Item, Studio Dock Widget, and Processing Provider.
"""

import os
from typing import Optional

from qgis.PyQt.QtGui import QIcon
from qgis.core import QgsApplication

from .dock_widget import TerraTraceDockWidget
from .processing_provider import TerraTraceProcessingProvider
from .qt_compat import DOCK_RIGHT, QActionCompat


class TerraTracePlugin:
    """QGIS Plugin lifecycle manager for TerraTrace."""

    def __init__(self, iface):
        self.iface = iface
        self.plugin_dir = os.path.dirname(__file__)
        self.action: Optional[QActionCompat] = None
        self.dock_widget: Optional[TerraTraceDockWidget] = None
        self.provider: Optional[TerraTraceProcessingProvider] = None

    def initProcessing(self) -> None:
        self.provider = TerraTraceProcessingProvider()
        reg = QgsApplication.processingRegistry()
        if reg is not None:
            reg.addProvider(self.provider)

    def initGui(self) -> None:
        self.initProcessing()
        icon_path = os.path.join(self.plugin_dir, "icon.png")
        icon = QIcon(icon_path) if os.path.exists(icon_path) else QIcon()

        self.action = QActionCompat(icon, "TerraTrace: Satellite Building & Canopy Extractor", self.iface.mainWindow())
        self.action.setCheckable(True)
        self.action.setToolTip("Extract building footprints and individual tree crowns from satellite imagery (EPSG:5253)")
        self.action.triggered.connect(self.toggle_dock)

        self.iface.addToolBarIcon(self.action)
        self.iface.addPluginToRasterMenu("&TerraTrace", self.action)

    def toggle_dock(self, checked: bool = True) -> None:
        if self.dock_widget is None:
            self.dock_widget = TerraTraceDockWidget(self.iface, self.iface.mainWindow())
            self.dock_widget.visibilityChanged.connect(self._on_dock_visibility_changed)
            self.iface.addDockWidget(DOCK_RIGHT, self.dock_widget)
        if checked or not self.dock_widget.isVisible():
            self.dock_widget.show()
            self.dock_widget.raise_()
        else:
            self.dock_widget.hide()

    def _on_dock_visibility_changed(self, visible: bool) -> None:
        if self.action is not None:
            self.action.blockSignals(True)
            self.action.setChecked(bool(visible))
            self.action.blockSignals(False)

    def unload(self) -> None:
        if self.provider is not None:
            try:
                QgsApplication.processingRegistry().removeProvider(self.provider)
            except Exception:
                pass
            self.provider = None

        if self.dock_widget is not None:
            self.dock_widget.disconnect_project_signals()
            self.dock_widget.close()
            self.iface.removeDockWidget(self.dock_widget)
            self.dock_widget = None

        if self.action is not None:
            self.iface.removePluginRasterMenu("&TerraTrace", self.action)
            self.iface.removeToolBarIcon(self.action)
            self.action = None
