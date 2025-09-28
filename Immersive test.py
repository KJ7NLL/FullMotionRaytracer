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
from models.dome import Dome # Import the Dome class
from configs import (
    projector_vert_fov, projector_image_paths, mirror_radius,
    projector_ring_radius, mirror_ring_radius, mirror_azimuth_degrees,
    mirror_pitch_degrees, mirror_yaw_degrees, mirror_roll_degrees,
    projector_rays_u_samples, projector_rays_v_samples, projector_image_aspect, dome_img_height, dome_img_width, mirror_tex_height, mirror_tex_width,
    dome_center, dome_radius # Keep these for Dome instantiation
)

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
    ang = np.radians(mirror_azimuth_degrees[i])
    dir_vec = np.array([np.cos(ang), np.sin(ang), 0.0])
    
    proj_pos = projector_ring_radius * dir_vec
    mirror_pos = mirror_ring_radius * dir_vec
    
    # Projector orientation: pointing towards the mirror
    # Adjust orientation so the bottom of the FOV is at the mirror center
    original_proj_orientation = normalize(mirror_pos - proj_pos)
    
    # Calculate the 'up' vector for the projector's local space.
    # Assuming the projector's 'up' is generally aligned with the global Z-axis,
    # but we need to find a vector perpendicular to the projector's forward direction
    # that can serve as an 'up' for rotation.
    
    # A simple 'up' vector that is not collinear with original_proj_orientation
    # If original_proj_orientation is mostly vertical, use [0, 1, 0] as temp_up
    # Otherwise, use [0, 0, 1] as temp_up
    temp_up = np.array([0.0, 0.0, 1.0])
    if np.abs(np.dot(original_proj_orientation, temp_up)) > 0.9: # If nearly collinear
        temp_up = np.array([0.0, 1.0, 0.0])

    # The rotation axis is perpendicular to both the original orientation and the 'up' direction.
    # This will be the projector's 'right' vector.
    rotation_axis = normalize(np.cross(original_proj_orientation, temp_up))
    
    # Rotate the original orientation vector downwards by half of the FOV
    angle_radians = -projector_vert_fov / 2.0
    
    # Create a rotation matrix for the adjustment
    c = np.cos(angle_radians)
    s = np.sin(angle_radians)
    
    # Rodrigues' rotation formula
    K = np.array([
        [0, -rotation_axis[2], rotation_axis[1]],
        [rotation_axis[2], 0, -rotation_axis[0]],
        [-rotation_axis[1], rotation_axis[0], 0]
    ])
    
    R_adjust = np.identity(3) + s * K + (1 - c) * np.dot(K, K)
    
    proj_orientation = normalize(R_adjust @ original_proj_orientation)
    
    # Instantiate Dome object
    dome_obj = Dome(center=dome_center, radius=dome_radius)

    # Mirror orientation: Start with a base normal (e.g., pointing towards dome center)
    # Then apply pitch, yaw, roll rotations
    base_mirror_normal = normalize(dome_obj.center - mirror_pos)
    
    # Apply rotations in a specific order (e.g., roll, then pitch, then yaw)
    R_roll = rotation_matrix('z', mirror_roll_degrees[i])
    R_pitch = rotation_matrix('x', mirror_pitch_degrees[i])
    R_yaw = rotation_matrix('y', mirror_yaw_degrees[i])
    
    # Base rotation for angular position
    R_angular = rotation_matrix('z', mirror_azimuth_degrees[i])

    print(f"\n--- Mirror {i} Rotations ---")
    print(f"R_roll (Mirror {i}):\n{R_roll}")
    print(f"R_pitch (Mirror {i}):\n{R_pitch}")
    print(f"R_yaw (Mirror {i}):\n{R_yaw}")
    print(f"R_angular (Mirror {i}):\n{R_angular}")

    # Combined rotation matrix: angular position first, then pitch, yaw, roll
    R_final = R_angular @ R_yaw @ R_pitch @ R_roll
    print(f"R_final (Mirror {i}):\n{R_final}")
    
    # Transform the base normal by the combined rotation
    mirror_orientation = R_final @ base_mirror_normal
    mirror_orientation = normalize(mirror_orientation) # Ensure it's still normalized
    
    projector_positions.append(proj_pos)
    mirror_positions.append(mirror_pos)
    projector_orientations.append(proj_orientation)
    mirror_orientations.append(mirror_orientation)
    mirror_to_global_transforms.append(R_final)

projector_positions = np.array(projector_positions)
mirror_positions = np.array(mirror_positions)
projector_orientations = np.array(projector_orientations)
mirror_orientations = np.array(mirror_orientations)


# Create projectors list
projectors = [
    Projector(projector_image_paths[i], projector_positions[i], projector_orientations[i], mirror_to_global_transforms[i])
    for i in range(3)
]

if __name__ == "__main__":
    dome_image, mirror_images = compute_projection(
        projectors, projector_orientations, mirror_positions, mirror_orientations, dome_obj,
        mirror_radius, projector_vert_fov, projector_rays_u_samples, projector_rays_v_samples, projector_image_aspect, dome_img_height, dome_img_width, mirror_tex_height, mirror_tex_width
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
    run_visualization(dome_texture, mirror_textures, dome_img_width, dome_img_height, mirror_tex_width, mirror_tex_height,
                      projectors, mirror_positions, mirror_orientations, dome_obj,
                      mirror_radius, projector_vert_fov, projector_image_aspect, p_debug_rays=True)

