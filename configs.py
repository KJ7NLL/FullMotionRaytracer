import numpy as np

# Dome parameters
dome_center = np.array([0.0, 0.0, 0.0])
dome_radius = 10.0

# Global simulation parameters
projector_rays_u_samples = 1000  # Samples in u (horizontal)
projector_rays_v_samples = 1000  # Samples in v (vertical)
projector_image_aspect = 16.0 / 9.0  # Clamped to 16x9 aspect ratio

dome_img_height = 200  # Pixels for latitude (phi: 0 to pi)
dome_img_width = 400   # Pixels for longitude (theta: 0 to 2pi)

mirror_tex_height = 128
mirror_tex_width = 256

# Mirror-Projector Pair Configurations
# Each entry in this list defines a MirrorProj instance
mirror_proj_configs = [
    {
        "projector_image_path": r'images/REDL.png',
        "projector_vert_fov_deg": 35, # Degrees
        "projector_ring_radius": 5.0,
        "mirror_radius": 1.0,
        "mirror_azimuth_deg": 0,
        "mirror_pitch_deg": 0,
        "mirror_yaw_deg": -90, # Will be adjusted by FOV in MirrorProj
        "mirror_roll_deg": 0,
        "mirror_ring_radius": 3.0,
    },
    {
        "projector_image_path": r'images/GREENL.png',
        "projector_vert_fov_deg": 35,
        "projector_ring_radius": 5.0,
        "mirror_radius": 1.0,
        "mirror_azimuth_deg": 120,
        "mirror_pitch_deg": 0,
        "mirror_yaw_deg": -90,
        "mirror_roll_deg": 0,
        "mirror_ring_radius": 3.0,
    },
    {
        "projector_image_path": r'images/BLUEL.png',
        "projector_vert_fov_deg": 35,
        "projector_ring_radius": 5.0,
        "mirror_radius": 1.0,
        "mirror_azimuth_deg": 240,
        "mirror_pitch_deg": 0,
        "mirror_yaw_deg": -90,
        "mirror_roll_deg": 0,
        "mirror_ring_radius": 3.0,
    },
]