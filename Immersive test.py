import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

from concurrent.futures import ProcessPoolExecutor

import sys
from OpenGL.GL import *
from OpenGL.GLU import *
from OpenGL.GLUT import *

from raytracer import compute_projection
from visualizer import run_visualization
from configs import global_config # Import global_config
from models.dome import Dome
from models.projector import Projector
from models.mirror import Mirror
from models.mirror_proj import MirrorProj

if __name__ == "__main__":
    dome = global_config.dome

    projectors: list[Projector] = [mp.projector for mp in global_config.mirror_projs]
    mirrors: list[Mirror] = [mp.mirror for mp in global_config.mirror_projs]

    dome_image, mirror_images = compute_projection(
        projectors,
        mirrors,
        dome
    )

    # Prepare texture data
    dome_texture = (np.clip(dome_image, 0, 1) * 255).astype(np.uint8)
    mirror_textures = [(np.clip(m_img, 0, 1) * 255).astype(np.uint8) for m_img in mirror_images]

    # Run 3D visualization
    run_visualization(
        dome_texture,
        mirror_textures,
        True # debug_rays
    )

