import numpy as np
import matplotlib.image as mpimg

class Projector:
    def __init__(self, image_path: str, vert_fov_rad: float, image_aspect: float, position: np.ndarray, orientation: np.ndarray):
        self.image_path = image_path
        self.vert_fov_rad = vert_fov_rad
        self.image_aspect = image_aspect
        self.position = np.array(position, dtype=float)
        self.orientation = np.array(orientation, dtype=float)
        self.image_data = mpimg.imread(image_path)
        self.image_height, self.image_width = self.image_data.shape[:2]