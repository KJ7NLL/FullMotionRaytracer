import numpy as np

# Simulation parameters
fov = np.radians(35)  # 35 degrees vertical field of view

# User-configurable image paths for each projector (edit these to use separate images)
image_paths = [
    r'images/3projim0.png', # Projector 1
    r'images/3projim1.png', # Projector 2
    r'images/3projim2.png'  # Projector 3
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
mirror_yaw_degrees = [-90 + np.rad2deg(fov/2), -90 + np.rad2deg(fov/2), -90 + np.rad2deg(fov/2)]   # Rotation around local Y-axis
mirror_roll_degrees = [0, 0, 0]  # Rotation around local Z-axis

# Simulation parameters (continued)
num_u = 1000  # Samples in u (horizontal)
num_v = 1000  # Samples in v (vertical)
aspect = 16.0 / 9.0  # Clamped to 16x9 aspect ratio

img_height = 200  # Pixels for latitude (phi: 0 to pi)
img_width = 400   # Pixels for longitude (theta: 0 to 2pi)

mirror_h = 128
mirror_w = 256