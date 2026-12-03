from cascadelad.data.loaders import bgl, hdfs  # noqa: F401  (registers the loaders)
from cascadelad.data.loaders.base import get_loader, register_loader

__all__ = ["get_loader", "register_loader"]
