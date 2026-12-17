"""Articulated MuJoCo objects, affordance catalog, and local mesh importer (Phase 5.2–5.3)."""

from __future__ import annotations

from .catalog import CatalogEntry, ObjectCatalog, default_catalog
from .importer import ImportedObject, import_object

__all__ = [
    "CatalogEntry",
    "ImportedObject",
    "ObjectCatalog",
    "default_catalog",
    "import_object",
]
