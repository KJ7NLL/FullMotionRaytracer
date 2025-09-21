import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

from concurrent.futures import ProcessPoolExecutor

import sys
from OpenGL.GL import *
from OpenGL.GLU import *
from OpenGL.GLUT import *

from raytracer import compute_projection, normalize # Import normalize
from visualizer import run_visualization
from projector import Projector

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

# User-defined mirror angles in degrees
mirror_angles_degrees = [0, 120, 240] # Example: 3 mirrors at 0, 120, and 240 degrees

# User-defined mirror pitch, yaw, and roll in degrees for each mirror
# These will define the orientation of the mirror's local coordinate system
mirror_pitch_degrees = [0, 0, 0] # Rotation around local X-axis
mirror_yaw_degrees = [-90, -90, -90]   # Rotation around local Y-axis
mirror_roll_degrees = [0, 0, 0]  # Rotation around local Z-axis

# Positions for 3 projectors and mirrors
projector_positions = []
mirror_positions = []
mirror_orientations = [] # Explicit mirror orientations (normal vector)
projector_orientations = [] # Explicit projector orientations
mirror_to_global_transforms = [] # Transformation matrix from mirror local to global coordinates

def rotation_matrix(axis, angle_degrees):
    """Generates a rotation matrix for a given axis and angle in degrees."""
    angle_radians = np.radians(angle_degrees)
    c = np.cos(angle_radians)
    s = np.sin(angle_radians)
    if axis == 'x':
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    elif axis == 'y':
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    elif axis == 'z':
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return np.identity(3)

for i in range(3):
    # Convert angular position from degrees to radians
    ang = np.radians(mirror_angles_degrees[i])
    dir_vec = np.array([np.cos(ang), np.sin(ang), 0.0])
    
    proj_pos = projector_distance * dir_vec
    mirror_pos = mirror_distance * dir_vec
    
    # Projector orientation: pointing towards the mirror
    proj_orientation = normalize(mirror_pos - proj_pos)
    
    # Mirror orientation: Start with a base normal (e.g., pointing towards dome center)
    # Then apply pitch, yaw, roll rotations
    base_mirror_normal = normalize(dome_center - mirror_pos)
    
    # Apply rotations in a specific order (e.g., roll, then pitch, then yaw)
    R_roll = rotation_matrix('z', mirror_roll_degrees[i])
    R_pitch = rotation_matrix('x', mirror_pitch_degrees[i])
    R_yaw = rotation_matrix('y', mirror_yaw_degrees[i])
    
    # Base rotation for angular position
    R_angular = rotation_matrix('z', mirror_angles_degrees[i])

    # Combined rotation matrix: angular position first, then pitch, yaw, roll
    R_final = R_angular @ R_yaw @ R_pitch @ R_roll
    
    # Transform the base normal by the combined rotation
    mirror_orientation = R_final @ base_mirror_normal
    mirror_orientation = normalize(mirror_orientation) # Ensure it's still normalized
    
    projector_positions.append(proj_pos)
    mirror_positions.append(mirror_pos)
    projector_orientations.append(proj_orientation)
    mirror_orientations.append(mirror_orientation)
    mirror_to_global_transforms.append(R_final)

# Simulation parameters
fov = np.radians(35)  # 35 degrees vertical field of view
num_u = 1000  # Samples in u (horizontal)
num_v = 1000  # Samples in v (vertical)
aspect = 16.0 / 9.0  # Clamped to 16x9 aspect ratio

img_height = 200  # Pixels for latitude (phi: 0 to pi)
img_width = 400   # Pixels for longitude (theta: 0 to 2pi)

mirror_h = 128
mirror_w = 256

projector_positions = np.array(projector_positions)
mirror_positions = np.array(mirror_positions)
projector_orientations = np.array(projector_orientations)
mirror_orientations = np.array(mirror_orientations)

# Create projectors list
projectors = [
    Projector(image_paths[i], projector_positions[i], projector_orientations[i], mirror_to_global_transforms[i])
    for i in range(3)
]

if __name__ == "__main__":
    dome_image, mirror_images = compute_projection(
        projectors, projector_orientations, mirror_positions, mirror_orientations, dome_center, dome_radius,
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
                      projectors, mirror_positions, mirror_orientations, dome_center, dome_radius,
                      mirror_radius, fov, aspect, p_debug_rays=False)

