import numpy as np

class Dome:
    """
    Dome projection surface (sphere).

    Attributes:
        center: Center position [x, y, z]
        radius: Sphere radius
        reflectivity: 0.0 = pure diffuse (shows image), 1.0 = perfect mirror
    """

    def __init__(self, center, radius, reflectivity: float = 0.05):
        self.center = np.array(center, dtype=float)
        self.radius = float(radius)
        self.reflectivity = float(reflectivity)