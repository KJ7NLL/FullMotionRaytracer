import numpy as np
from models.dome import Dome
from models.projector import Projector
from models.mirror import Mirror
from utils import normalize
from utils import rotation_matrix


class MirrorProj:
    """
    Combined projector and mirror setup.

    Calculates poses for projector aiming at mirror, mirror reflecting to dome.
    """

    def __init__(
        self,
        dome: Dome,
        projector_image_path: str,
        projector_vert_fov_rad: float,
        projector_image_aspect: float,
        projector_ring_radius: float,
        mirror_radius: float,
        mirror_azimuth_deg: float,
        mirror_pitch_deg: float,
        mirror_yaw_deg: float,
        mirror_roll_deg: float,
        mirror_position_x: float,
        mirror_position_z: float,
        orientation_mode: str,
        orientation_amount: float,
        orientation_sign: str,
        mirror_reflectivity: float = 1.0
    ):
        self.dome = dome
        self.projector_image_path = projector_image_path
        self.projector_vert_fov_rad = projector_vert_fov_rad
        self.projector_image_aspect = projector_image_aspect
        self.projector_ring_radius = projector_ring_radius
        self.mirror_radius = mirror_radius
        self.mirror_azimuth_deg = mirror_azimuth_deg
        self.mirror_pitch_deg = mirror_pitch_deg
        self.mirror_yaw_deg = mirror_yaw_deg
        self.mirror_roll_deg = mirror_roll_deg
        self.mirror_position_x = mirror_position_x
        self.mirror_position_z = mirror_position_z
        self.mirror_reflectivity = mirror_reflectivity

        self.orientation_mode = orientation_mode
        self.orientation_amount = float(orientation_amount)
        self.orientation_sign = orientation_sign

        self.projector = None
        self.mirror = None
        self._calculate_poses()

    def _calculate_poses(self):
        # Azimuth direction vector (radial direction in XY plane)
        ang = np.radians(self.mirror_azimuth_deg)
        dir_vec = np.array([np.cos(ang), np.sin(ang), 0.0])

        # Mirror position: x is radial distance along azimuth, z is vertical
        mirror_pos = self.mirror_position_x * dir_vec + np.array([0.0, 0.0, self.mirror_position_z])
        proj_pos = self.projector_ring_radius * dir_vec

        # --- Compute projector orientation offset first ---
        # This is needed to adjust mirror yaw accordingly
        original_proj_orientation = normalize(mirror_pos - proj_pos)

        temp_up = np.array([0.0, 0.0, 1.0])
        if np.abs(np.dot(original_proj_orientation, temp_up)) > 0.9:
            temp_up = np.array([0.0, 1.0, 0.0])

        rotation_axis = normalize(np.cross(original_proj_orientation, temp_up))

        # Compute orientation offset per configuration
        mode = (self.orientation_mode or 'fov_fraction').lower()
        sign = 1.0 if (self.orientation_sign or 'down').lower() == 'down' else -1.0

        if mode == 'centered':
            angle_radians = 0.0
        elif mode == 'degrees':
            angle_radians = sign * np.deg2rad(self.orientation_amount)
        elif mode == 'fov_fraction':
            angle_radians = sign * (self.orientation_amount * self.projector_vert_fov_rad)
        else:
            angle_radians = sign * (0.5 * self.projector_vert_fov_rad)

        # Adjust mirror yaw based on projector rotation
        mirror_yaw_deg_adjusted = self.mirror_yaw_deg - 90.0 - np.rad2deg(angle_radians)

        # --- Mirror Pose Calculation ---
        # Base mirror normal: pointing towards the dome center
        base_mirror_normal = normalize(self.dome.center - mirror_pos)

        # Apply rotations in a specific order (e.g., roll, then pitch, then yaw)
        R_roll = rotation_matrix('z', self.mirror_roll_deg)
        R_pitch = rotation_matrix('x', self.mirror_pitch_deg)
        R_yaw = rotation_matrix('y', mirror_yaw_deg_adjusted)

        # Base rotation for angular position (azimuth)
        R_angular = rotation_matrix('z', self.mirror_azimuth_deg)

        # Combined rotation matrix: angular position first, then pitch, yaw, roll
        R_final = R_angular @ R_yaw @ R_pitch @ R_roll

        # Transform the base normal by the combined rotation
        mirror_normal = normalize(R_final @ base_mirror_normal)

        self.mirror = Mirror(
            radius=self.mirror_radius,
            position=mirror_pos,
            normal=mirror_normal,
            to_global_rot=R_final,
            reflectivity=self.mirror_reflectivity
        )

        # --- Projector Pose Calculation ---
        # (orientation offset was already computed above for mirror adjustment)

        # Rodrigues' rotation formula
        K = np.array([
            [0, -rotation_axis[2], rotation_axis[1]],
            [rotation_axis[2], 0, -rotation_axis[0]],
            [-rotation_axis[1], rotation_axis[0], 0]
        ])

        R_adjust = np.identity(3) + np.sin(angle_radians) * K + \
            (1 - np.cos(angle_radians)) * np.dot(K, K)

        proj_orientation = normalize(R_adjust @ original_proj_orientation)

        self.projector = Projector(
            image_path=self.projector_image_path,
            vert_fov_rad=self.projector_vert_fov_rad,
            image_aspect=self.projector_image_aspect,
            position=proj_pos,
            orientation=proj_orientation
        )
