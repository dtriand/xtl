from __future__ import annotations

from typing import TYPE_CHECKING, Any

from xtl_core.utils.lazy_exports import lazy_dir, lazy_getattr

__all__ = ['AzimuthalIntegrator1D', 'AzimuthalIntegrator2D', 'Image', 'ImageMask']

if TYPE_CHECKING:
    from .images import Image, ImageMask
    from .integrators import AzimuthalIntegrator1D, AzimuthalIntegrator2D

# symbol -> (module, attr)
_EXPORTS = {
    'AzimuthalIntegrator1D': ('.integrators', 'AzimuthalIntegrator1D'),
    'AzimuthalIntegrator2D': ('.integrators', 'AzimuthalIntegrator2D'),
    'Image': ('.images', 'Image'),
    'ImageMask': ('.images', 'ImageMask'),
}


def __getattr__(name: str) -> Any:
    return lazy_getattr(__name__, _EXPORTS, globals(), name)


def __dir__() -> list[str]:
    return lazy_dir(globals(), __all__)
