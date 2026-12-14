import logging

__version__ = "0.2.5"
log = logging.getLogger("SOLRICKS")


NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}


try:
    from .nodes.VideoTAADLAA import (
        NODE_CLASS_MAPPINGS as TAA_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as TAA_NAMES,
    )

    NODE_CLASS_MAPPINGS.update(TAA_MAPPINGS)
    NODE_DISPLAY_NAME_MAPPINGS.update(TAA_NAMES)


except Exception as e:
    log.error("[SOLRICKS] VideoTAADLAA failed to load: %s: %s", type(e).__name__, e)


try:
    from .nodes.VideoDetailRefiner import (
        NODE_CLASS_MAPPINGS as DETAIL_REFINER_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as DETAIL_REFINER_NAMES,
    )

    NODE_CLASS_MAPPINGS.update(DETAIL_REFINER_MAPPINGS)
    NODE_DISPLAY_NAME_MAPPINGS.update(DETAIL_REFINER_NAMES)

except Exception as e:
    log.error("[SOLRICKS] VideoDetailRefiner failed to load: %s: %s", type(e).__name__, e)


try:
    from .nodes.VideoCinematicFX import (
        NODE_CLASS_MAPPINGS as CINEMATIC_FX_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as CINEMATIC_FX_NAMES,
    )

    NODE_CLASS_MAPPINGS.update(CINEMATIC_FX_MAPPINGS)
    NODE_DISPLAY_NAME_MAPPINGS.update(CINEMATIC_FX_NAMES)

except Exception as e:
    log.error("[SOLRICKS] VideoCinematicFX failed to load: %s: %s", type(e).__name__, e)


try:
    from .nodes.MiniMaxH3Upscaler import (
        NODE_CLASS_MAPPINGS as H3_UPSCALER_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as H3_UPSCALER_NAMES,
    )

    NODE_CLASS_MAPPINGS.update(H3_UPSCALER_MAPPINGS)
    NODE_DISPLAY_NAME_MAPPINGS.update(H3_UPSCALER_NAMES)

except Exception as e:
    log.error("[SOLRICKS] MiniMaxH3Upscaler failed to load: %s: %s", type(e).__name__, e)


try:
    from .nodes.GB10_Attn import (
        NODE_CLASS_MAPPINGS as GB10_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as GB10_NAMES,
    )

    NODE_CLASS_MAPPINGS.update(GB10_MAPPINGS)
    NODE_DISPLAY_NAME_MAPPINGS.update(GB10_NAMES)

except Exception as e:
    log.error("[SOLRICKS] GB10-Attn failed to load: %s: %s", type(e).__name__, e)


try:
    from .nodes.SafetyChecker import (
        NODE_CLASS_MAPPINGS as SAFETY_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as SAFETY_NAMES,
    )

    NODE_CLASS_MAPPINGS.update(SAFETY_MAPPINGS)
    NODE_DISPLAY_NAME_MAPPINGS.update(SAFETY_NAMES)

except Exception as e:
    log.error("[SOLRICKS] Safety Checker failed to load: %s: %s", type(e).__name__, e)


try:
    from .nodes.ShotRepair import (
        NODE_CLASS_MAPPINGS as SHOT_REPAIR_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as SHOT_REPAIR_NAMES,
    )

    NODE_CLASS_MAPPINGS.update(SHOT_REPAIR_MAPPINGS)
    NODE_DISPLAY_NAME_MAPPINGS.update(SHOT_REPAIR_NAMES)

except Exception as e:
    log.error("[SOLRICKS] Shot Repair failed to load: %s: %s", type(e).__name__, e)


try:
    from .nodes.GPUOptimizer import (
        NODE_CLASS_MAPPINGS as GPU_OPTIMIZER_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as GPU_OPTIMIZER_NAMES,
    )

    NODE_CLASS_MAPPINGS.update(GPU_OPTIMIZER_MAPPINGS)
    NODE_DISPLAY_NAME_MAPPINGS.update(GPU_OPTIMIZER_NAMES)

except Exception as e:
    log.error("[SOLRICKS] GPU Optimizer failed to load: %s: %s", type(e).__name__, e)


try:
    from .nodes.TrueHDR import (
        NODE_CLASS_MAPPINGS as TRUEHDR_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as TRUEHDR_NAMES,
    )

    NODE_CLASS_MAPPINGS.update(TRUEHDR_MAPPINGS)
    NODE_DISPLAY_NAME_MAPPINGS.update(TRUEHDR_NAMES)

except Exception as e:
    log.error("[SOLRICKS] TrueHDR failed to load: %s: %s", type(e).__name__, e)


try:
    from .nodes.VideoTextTracking import (
        NODE_CLASS_MAPPINGS as TEXT_TRACKING_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as TEXT_TRACKING_NAMES,
    )

    NODE_CLASS_MAPPINGS.update(TEXT_TRACKING_MAPPINGS)
    NODE_DISPLAY_NAME_MAPPINGS.update(TEXT_TRACKING_NAMES)

except Exception as e:
    log.error("[SOLRICKS] Video Text Tracking failed to load: %s: %s", type(e).__name__, e)


WEB_DIRECTORY = "./web"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
