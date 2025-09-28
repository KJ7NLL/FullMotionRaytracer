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
from configs import (
    dome_center, dome_radius,
    projector_rays_u_samples, projector_rays_v_samples, projector_image_aspect,
    dome_img_height, dome_img_width, mirror_tex_height, mirror_tex_width,
    mirror_proj_configs
)
from models.dome import Dome
from models.projector import Projector
from models.mirror import Mirror
from models.mirror_proj import MirrorProj

if __name__ == "__main__":
    # Create Dome object
    dome = Dome(center=dome_center, radius=dome_radius)

    projectors: list[Projector] = []
    mirrors: list[Mirror] = []

    # Create MirrorProj instances and extract Projector and Mirror objects
    for config in mirror_proj_configs:
        # Convert FOV from degrees to radians for MirrorProj
        projector_vert_fov_rad = np.radians(config["projector_vert_fov_deg"])
        
        mirror_proj_instance = MirrorProj(
            dome=dome,
            projector_image_path=config["projector_image_path"],
            projector_vert_fov_rad=projector_vert_fov_rad,
            projector_image_aspect=projector_image_aspect, # Global config
            projector_ring_radius=config["projector_ring_radius"],
            mirror_radius=config["mirror_radius"],
            mirror_azimuth_deg=config["mirror_azimuth_deg"],
            mirror_pitch_deg=config["mirror_pitch_deg"],
            mirror_yaw_deg=config["mirror_yaw_deg"],
            mirror_roll_deg=config["mirror_roll_deg"],
            mirror_ring_radius=config["mirror_ring_radius"]
        )
        projectors.append(mirror_proj_instance.projector)
        mirrors.append(mirror_proj_instance.mirror)

    dome_image, mirror_images = compute_projection(
        projectors,
        mirrors,
        dome,
        projector_rays_u_samples,
        projector_rays_v_samples,
        projector_image_aspect,
        dome_img_height,
        dome_img_width,
        mirror_tex_height,
        mirror_tex_width
    )

    # Prepare texture data
    dome_texture = (np.clip(dome_image, 0, 1) * 255).astype(np.uint8)
    mirror_textures = [(np.clip(m_img, 0, 1) * 255).astype(np.uint8) for m_img in mirror_images]

    # Run 3D visualization
    run_visualization(
        dome_texture,
        mirror_textures,
        dome_img_width,
        dome_img_height,
        mirror_tex_width,
        mirror_tex_height,
        projectors,
        mirrors,
        dome,
        True # debug_rays
    )

