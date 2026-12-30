"""Reusable CPU audio DSP, stem synchronization, modular & VST3 synthesis, and mastering helpers."""

from .external_synths import (
    apply_pedalboard_master,
    render_csound_score,
    render_fluidsynth_events,
)
from .mastering import (
    apply_ms_imaging,
    master_track_vst3,
    measure_audio_metrics,
    process_hall_fx_vst3,
    process_vocal_fx_vst3,
)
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
from .vital_engine import (
    VITAL_PATCHES,
    render_vital_track,
)

__all__ = [
    "VITAL_PATCHES",
    "apply_ms_imaging",
    "apply_pedalboard_master",
    "detect_grid_offset",
    "juno_bbd_chorus",
    "master_track_vst3",
    "measure_audio_metrics",
    "measure_grid_error_ms",
    "patch_analog_juno_pad",
    "patch_dx7_electric_ep",
    "patch_karplus_glass_harp",
    "patch_melbourne_reese_donk",
    "patch_metallic_909_hat",
    "patch_serum_brass_horn",
    "process_hall_fx_vst3",
    "process_vocal_fx_vst3",
    "render_csound_score",
    "render_fluidsynth_events",
    "render_vital_track",
    "stretch_and_sync_stem",
]
