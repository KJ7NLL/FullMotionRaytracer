"""
Flat mirror model for ray reflection.

A rectangular planar mirror that reflects rays before they hit the spherical mirror.
"""

import numpy as np


class FlatMirror:
    """
    Represents a flat rectangular mirror.

    Attributes:
        position: Center position in world coordinates (3,)
        normal: Unit normal vector pointing toward reflective side (3,)
        size: Tuple of (width, height) in world units
        to_global_rot: 3x3 rotation matrix from local to global coordinates
        reflectivity: 0.0 = diffuse, 1.0 = perfect mirror (default)
    """

    def __init__(
        self,
        position: np.ndarray,
        normal: np.ndarray,
        size: tuple,
        to_global_rot: np.ndarray,
        reflectivity: float = 1.0
    ):
        self.position = np.array(position, dtype=float)
        self.normal = np.array(normal, dtype=float)
        self.normal = self.normal / np.linalg.norm(self.normal)
        self.size = size
        self.to_global_rot = np.array(to_global_rot, dtype=float)
        self.reflectivity = float(reflectivity)

        # Compute local coordinate axes for bounds checking
        self._compute_local_axes()

    def _compute_local_axes(self):
        """Compute local u and v axes perpendicular to normal."""
        # Use rotation matrix columns for consistent axes
        # Local X becomes u-axis, local Y becomes v-axis
        self.u_axis = self.to_global_rot[:, 0]
        self.v_axis = self.to_global_rot[:, 1]
