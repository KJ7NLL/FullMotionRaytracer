import numpy as np
import matplotlib.image as mpimg

class Projector:
    def __init__(self, image_path, position, orientation, mirror_to_global_transform):
        self.image_path = image_path
        self.position = np.array(position)
        self.orientation = np.array(orientation)
        self.mirror_to_global_transform = mirror_to_global_transform
        self.image_data = mpimg.imread(image_path)
        self.image_height, self.image_width = self.image_data.shape[:2]