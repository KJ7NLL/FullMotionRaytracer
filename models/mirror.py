import numpy as np

class Mirror:
    def __init__(self, radius: float, position: np.ndarray, normal: np.ndarray, to_global_rot: np.ndarray):
        self.radius = radius
        self.position = np.array(position, dtype=float)
        self.normal = np.array(normal, dtype=float)
        self.to_global_rot = np.array(to_global_rot, dtype=float)