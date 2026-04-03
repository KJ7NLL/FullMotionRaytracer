import numpy as np

class Mirror:
    """
    Spherical mirror for ray reflection.

    Attributes:
        radius: Sphere radius
        position: Center position [x, y, z]
        normal: Surface normal direction
        to_global_rot: 3x3 rotation matrix from local to global
        reflectivity: 0.0 = diffuse, 1.0 = perfect mirror (default)
    """

    def __init__(
        self,
        radius: float,
        position: np.ndarray,
        normal: np.ndarray,
        to_global_rot: np.ndarray,
        reflectivity: float = 1.0
    ):
        self.radius = radius
        self.position = np.array(position, dtype=float)
        self.normal = np.array(normal, dtype=float)
        self.to_global_rot = np.array(to_global_rot, dtype=float)
        self.reflectivity = float(reflectivity)