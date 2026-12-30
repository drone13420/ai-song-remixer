"""Reusable CPU audio DSP, stem synchronization, modular synthesis, and AI vocal pipeline helpers."""

from .sync import (
    detect_grid_offset,
    measure_grid_error_ms,
    stretch_and_sync_stem,
)
from .synth import (
    juno_bbd_chorus,
    patch_analog_juno_pad,
    patch_dx7_electric_ep,
    patch_karplus_glass_harp,
    patch_melbourne_reese_donk,
    patch_metallic_909_hat,
    patch_serum_brass_horn,
)

__all__ = [
    "detect_grid_offset",
    "measure_grid_error_ms",
    "stretch_and_sync_stem",
    "juno_bbd_chorus",
    "patch_analog_juno_pad",
    "patch_dx7_electric_ep",
    "patch_karplus_glass_harp",
    "patch_melbourne_reese_donk",
    "patch_metallic_909_hat",
    "patch_serum_brass_horn",
]
