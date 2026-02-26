import numpy as np
import time

from OpenGL.GL import *
from OpenGL.GLU import *
from OpenGL.GLUT import *

from raytracer_fast import compute_projection_vectorized
from visualizer import run_visualization
from configs import global_config
from models.projector import Projector
from models.mirror import Mirror

if __name__ == "__main__":
    dome = global_config.dome

    projectors: list[Projector] = [mp.projector for mp in global_config.mirror_projs]
    mirrors: list[Mirror] = [mp.mirror for mp in global_config.mirror_projs]

    print("Computing projection (vectorized)...")
    start = time.perf_counter()

    dome_image, mirror_images = compute_projection_vectorized(
        projectors,
        mirrors,
        dome
    )

    elapsed = time.perf_counter() - start
    print(f"Computed in {elapsed:.2f}s")

    # Prepare texture data
    dome_texture = (np.clip(dome_image, 0, 1) * 255).astype(np.uint8)
    mirror_textures = [(np.clip(m_img, 0, 1) * 255).astype(np.uint8) for m_img in mirror_images]

    # Run 3D visualization
    run_visualization(
        dome_texture,
        mirror_textures,
        True # debug_rays
    )

