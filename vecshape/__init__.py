"""VecShape single-image to mesh (MIT)."""

__all__ = ["Mesh", "VecShapePipeline"]


def __getattr__(name):  # lazy: the ComfyUI nodes do not need the standalone pipeline's deps
    if name == "VecShapePipeline":
        from .pipeline import VecShapePipeline
        return VecShapePipeline
    if name == "Mesh":
        from .utils.mesh import Mesh
        return Mesh
    raise AttributeError(name)
