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

# User-configurable image paths for each projector (edit these to use separate images)
image_paths = [
    r'images/REDL.png', # Projector 1
    r'images/BLUEL.png', # Projector 2
    r'images/GREENL.png'  # Projector 3
]


# Scene parameters
dome_center = np.array([0.0, 0.0, 0.0])
dome_radius = 10.0

mirror_radius = 1.0
projector_distance = 5.0
mirror_distance = 3.0

# Positions for 3 projectors and mirrors at 120 degrees
projector_positions = []
mirror_positions = []
for i in range(3):
    ang = 2 * np.pi * i / 3
    dir_vec = np.array([np.cos(ang), np.sin(ang), 0.0])
    proj_pos = projector_distance * dir_vec
    mirror_pos = mirror_distance * dir_vec
    projector_positions.append(proj_pos)
    mirror_positions.append(mirror_pos)

# Simulation parameters
fov = np.pi / 3  # 60 degrees field of view
num_u = 1000  # Samples in u (horizontal)
num_v = 1000  # Samples in v (vertical)
aspect = 1.0  # Square aspect ratio

img_height = 200  # Pixels for latitude (phi: 0 to pi)
img_width = 400   # Pixels for longitude (theta: 0 to 2pi)

mirror_h = 128
mirror_w = 256

# Scene parameters
dome_center = np.array([0.0, 0.0, 0.0])
dome_radius = 10.0

mirror_radius = 1.0
projector_distance = 5.0
mirror_distance = 3.0

# Positions for 3 projectors and mirrors at 120 degrees
projector_positions = []
mirror_positions = []
for i in range(3):
    ang = 2 * np.pi * i / 3
    dir_vec = np.array([np.cos(ang), np.sin(ang), 0.0])
    proj_pos = projector_distance * dir_vec
    mirror_pos = mirror_distance * dir_vec
    projector_positions.append(proj_pos)
    mirror_positions.append(mirror_pos)

# Simulation parameters
fov = np.pi / 3  # 60 degrees field of view
num_u = 1000  # Samples in u (horizontal)
num_v = 1000  # Samples in v (vertical)
aspect = 1.0  # Square aspect ratio

img_height = 200  # Pixels for latitude (phi: 0 to pi)
img_width = 400   # Pixels for longitude (theta: 0 to 2pi)

mirror_h = 128
mirror_w = 256

projector_positions = np.array(projector_positions)
mirror_positions = np.array(mirror_positions)

if __name__ == "__main__":
    dome_image, mirror_images = compute_projection(
        image_paths, projector_positions, mirror_positions, dome_center, dome_radius,
        mirror_radius, fov, num_u, num_v, aspect, img_height, img_width, mirror_h, mirror_w
    )

    # Optional: Visualize projected image (uncomment to show 2D preview)
    # plt.figure(figsize=(10, 5))
    # plt.imshow(dome_image, extent=[-180, 180, 90, -90], origin='lower', interpolation='bilinear')
    # plt.title('Projected Image on Dome from All Projectors')
    # plt.xlabel('Longitude (degrees)')
    # plt.ylabel('Latitude (degrees)')
    # plt.show()

    # Prepare texture data
    dome_texture = (np.clip(dome_image, 0, 1) * 255).astype(np.uint8)

    mirror_textures = [(np.clip(m_img, 0, 1) * 255).astype(np.uint8) for m_img in mirror_images]

    # Run 3D visualization
    run_visualization(dome_texture, mirror_textures, img_width, img_height, mirror_w, mirror_h,
                      projector_positions, mirror_positions, dome_center, dome_radius,
                      mirror_radius, fov, aspect, p_debug_rays=True)

