# -*- coding: utf-8 -*-
"""
TerraTrace - Satellite Building & Canopy Extractor for QGIS
Package Entrypoint (__init__.py)
"""


def classFactory(iface):
    """Load TerraTracePlugin class for QGIS 3.22 - 4.99 (Qt5 & Qt6)."""
    from .plugin import TerraTracePlugin

    return TerraTracePlugin(iface)
