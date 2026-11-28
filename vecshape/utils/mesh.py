"""Evaluate the decoder on a coarse-to-fine lattice and extract its isosurface."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F


@dataclass
class Mesh:
    vertices: np.ndarray  # (V, 3) float32, world coordinates in [-bounds, bounds]
    faces: np.ndarray     # (F, 3) int64, counter-clockwise seen from outside

    def clean(self, target_faces=None):
        """Optionally simplify to the target face count (disabled by default)."""
        if target_faces is None or len(self.faces) <= target_faces:
            return self
        import pyfqmr

        simplifier = pyfqmr.Simplify()
        simplifier.setMesh(self.vertices.astype(np.float64), self.faces)
        simplifier.simplify_mesh(target_count=target_faces, aggressiveness=5, preserve_border=True, verbose=False)
        vertices, faces, _ = simplifier.getMesh()
        return Mesh(np.asarray(vertices, dtype=np.float32), np.asarray(faces, dtype=np.int64))

    def save_obj(self, path):
        with Path(path).open("w", encoding="ascii") as stream:
            # Nine significant digits round-trip any float32 vertex.
            np.savetxt(stream, self.vertices, fmt="v %.9g %.9g %.9g")
            np.savetxt(stream, self.faces + 1, fmt="f %d %d %d")


def _orient_outward(vertices, faces):
    """Flip all faces if the mesh's signed volume is negative (normals pointing inward)."""
    if len(faces) == 0:
        return faces
    tri = vertices[faces]
    signed = (tri[:, 0] * torch.linalg.cross(tri[:, 1], tri[:, 2])).sum()
    return faces.flip(1) if signed < 0 else faces


_DIFF_MC = None


def _marching_cubes_gpu(volume, level):
    global _DIFF_MC
    from diso import DiffMC

    if _DIFF_MC is None:
        _DIFF_MC = DiffMC(dtype=torch.float32)
    vertices, faces = _DIFF_MC(volume.float().contiguous(), isovalue=float(level), normalize=True)
    return vertices, faces.long()  # vertices in [0, 1]


def _marching_cubes_cpu(volume, level):
    from skimage.measure import marching_cubes

    side = volume.shape[0]
    vertices, faces, _, _ = marching_cubes(volume.float().cpu().numpy(), level=level, method="lewiner")
    vertices = torch.from_numpy(vertices.copy()) / (side - 1)
    return vertices, torch.from_numpy(faces.astype(np.int64))


@dataclass
class SurfaceGrid:
    """Adaptive dense lattice over [-bounds, bounds]^3.

    A coarse lattice is evaluated everywhere. Each refinement doubles the lattice
    resolution; only points touching cells that contain (or lie near) the surface
    are evaluated, the rest are trilinearly interpolated from the previous level.
    The field is treated as positive inside the shape; the surface is where
    tanh(field) == -iso_level.

    ``tiles_per_axis`` and ``spatial_bins`` are accepted for config compatibility
    and unused.
    """

    resolution: int = 512
    min_resolution: int = 63
    tiles_per_axis: int = 4
    query_budget: int = 10000
    spatial_bins: int = 6
    bounds: float = 1.01
    band_width: float = 0.95
    iso_level: float = 0.0
    dilation: int = 1

    def __post_init__(self):
        for name in ("resolution", "min_resolution", "query_budget"):
            if int(getattr(self, name)) < 1:
                raise ValueError(f"{name} must be positive")
        cells, levels = int(self.resolution), 0
        while cells % 2 == 0 and cells // 2 >= self.min_resolution:
            cells //= 2
            levels += 1
        self._coarse_cells, self._levels = cells, levels

    @property
    def side(self):
        """Lattice side length (points) at the finest level."""
        return self._coarse_cells * 2 ** self._levels + 1

    def _evaluate(self, field, shape_features, points, kv, callback):
        values = []
        for start in range(0, points.shape[0], self.query_budget):
            chunk = points[start:start + self.query_budget].unsqueeze(0)
            if kv is None:
                out = field(chunk, shape_features, chunk_size=self.query_budget)
            else:
                out = field(chunk, shape_features, chunk_size=self.query_budget, kv=kv)
            values.append(torch.tanh(out[0].float()))
            if callback is not None:
                callback(chunk.shape[1])
        return torch.cat(values)

    def _axis(self, side, device):
        return torch.linspace(-self.bounds, self.bounds, side, device=device, dtype=torch.float32)

    def _active_cells(self, grid):
        """Cells whose corner range crosses the iso value or comes within band_width of it."""
        target = -self.iso_level
        volume = grid[None, None]
        high = F.max_pool3d(volume, kernel_size=2, stride=1)[0, 0]
        low = -F.max_pool3d(-volume, kernel_size=2, stride=1)[0, 0]
        crossing = (low <= target) & (high >= target)
        near = torch.minimum((low - target).abs(), (high - target).abs()) < self.band_width
        del high, low
        active = (crossing | near).half()
        if self.dilation > 0:
            size = 2 * self.dilation + 1
            active = F.max_pool3d(active[None, None], size, stride=1, padding=self.dilation)[0, 0]
        return active

    @torch.no_grad()
    def sample(self, field, shape_features, callback=None):
        """Dense (S, S, S) float32 tensor of tanh(field); index [i, j, k] -> (x, y, z).

        ``callback(num_points)`` is called after every evaluated chunk (progress / interrupt).
        """
        device = shape_features.device
        kv = field.project_kv(shape_features) if hasattr(field, "project_kv") else None
        side = self._coarse_cells + 1
        axis = self._axis(side, device)
        points = torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), dim=-1).reshape(-1, 3)
        grid = self._evaluate(field, shape_features, points, kv, callback).reshape(side, side, side)
        del points

        for _ in range(self._levels):
            cells = self._active_cells(grid)
            fine_side = 2 * side - 1
            # Coarse cell c covers fine points 2c..2c+2; mark every fine point touching an active cell.
            fine_cells = cells.repeat_interleave(2, 0).repeat_interleave(2, 1).repeat_interleave(2, 2)
            del cells
            needed = F.max_pool3d(fine_cells[None, None], kernel_size=2, stride=1, padding=1)[0, 0] > 0
            del fine_cells
            fine = F.interpolate(grid[None, None], size=(fine_side,) * 3, mode="trilinear",
                                 align_corners=True)[0, 0]
            del grid
            index = needed.nonzero()
            if len(index):
                axis = self._axis(fine_side, device)
                fine[needed] = self._evaluate(field, shape_features, axis[index], kv, callback)
            del needed, index
            grid, side = fine, fine_side
        return grid

    def extract(self, grid, backend="auto"):
        """Marching cubes at the iso level. backend: auto | gpu | cpu. Returns an outward-oriented Mesh."""
        volume = -grid  # outside-positive for marching cubes
        result = None
        if backend in ("auto", "gpu") and volume.is_cuda:
            try:
                result = _marching_cubes_gpu(volume, self.iso_level)
            except Exception:
                if backend == "gpu":
                    raise
        if result is None:
            result = _marching_cubes_cpu(volume, self.iso_level)
        del volume
        vertices, faces = result
        vertices = vertices.float() * (2.0 * self.bounds) - self.bounds
        faces = _orient_outward(vertices, faces.to(vertices.device))
        return Mesh(vertices.cpu().numpy().astype(np.float32), faces.cpu().numpy().astype(np.int64))
