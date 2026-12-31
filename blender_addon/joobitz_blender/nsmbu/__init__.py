"""Standalone pure-Python NSMBU Deluxe file format library (Yaz0, SARC, BNTX, BFRES v8, Skeleton Fixer).

Zero external executable dependencies — runs directly inside Blender 4.2+ / 5.0+ using stdlib + NumPy.
"""

from .package import NsmbuPackage
from .skeleton_fix import SkeletonFixOptions, fix_model_skeleton

__all__ = ["NsmbuPackage", "SkeletonFixOptions", "fix_model_skeleton"]
