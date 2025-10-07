import numpy as np
from utils import normalize, Ray, rotation_matrix
from models.projector import Projector
from models.mirror import Mirror
from models.dome import Dome


def ray_sphere_intersect(ray_origin, ray_dir, center, radius):
    """
    Intersect ray with sphere. Returns (t, hit_point) or None.
    """
    oc = ray_origin - center
    a = np.dot(ray_dir, ray_dir)
    b = 2.0 * np.dot(oc, ray_dir)
    c = np.dot(oc, oc) - radius * radius
    discriminant = b * b - 4 * a * c

    if discriminant < 0:
        return None

    sqrt_disc = np.sqrt(discriminant)
    t1 = (-b - sqrt_disc) / (2.0 * a)
    t2 = (-b + sqrt_disc) / (2.0 * a)

    tmin = np.inf
    hit_pos = None
    for t in [t1, t2]:
        if t > 1e-5 and t < tmin:
            tmin = t
            hit_pos = ray_origin + t * ray_dir

    if hit_pos is not None:
        return tmin, hit_pos
    return None


def reflect(incident, normal):
    """Reflect incident vector across normal."""
    return incident - 2.0 * np.dot(incident, normal) * normal


def euler_rotation_matrix(yaw_rad, pitch_rad, roll_rad):
    """
    Build rotation matrix from Euler angles (ZYX convention).
    yaw: rotation around Z axis (azimuth)
    pitch: rotation around Y axis (elevation)
    roll: rotation around X axis
    """
    cy, sy = np.cos(yaw_rad), np.sin(yaw_rad)
    cp, sp = np.cos(pitch_rad), np.sin(pitch_rad)
    cr, sr = np.cos(roll_rad), np.sin(roll_rad)

    R = np.array([
        [cy*cp, cy*sp*sr - sy*cr, cy*sp*cr + sy*sr],
        [sy*cp, sy*sp*sr + cy*cr, sy*sp*cr - cy*sr],
        [-sp,   cp*sr,            cp*cr           ]
    ])
    return R


def trace_backward_ray(u, v, projector, mirror, dome,
                       camera_yaw_rad, camera_pitch_rad,
                       camera_fov_horizontal_rad, camera_aspect,
                       projector_width, projector_height):
    """
    Trace backward from projector pixel (u, v) to find corresponding
    rectilinear camera image coordinates (source_u, source_v).

    Returns: (source_u, source_v) or (-1, -1) if invalid
    """

    # Step 1: Convert pixel to NDC [-1, 1]
    ndc_x = (u / projector_width) * 2.0 - 1.0
    ndc_y = (v / projector_height) * 2.0 - 1.0

    # Step 2: NDC to projector ray direction (local space)
    tan_half_fov_v = np.tan(projector.vert_fov_rad / 2.0)
    tan_half_fov_h = tan_half_fov_v * projector.image_aspect

    ray_local_x = ndc_x * tan_half_fov_h
    ray_local_y = ndc_y * tan_half_fov_v
    ray_local_z = -1.0
    ray_local_dir = np.array([ray_local_x, ray_local_y, ray_local_z])
    ray_local_dir = normalize(ray_local_dir)

    # Step 3: Transform ray to world space
    # Build rotation matrix from projector orientation (looking down -Z in local space)
    proj_forward = normalize(projector.orientation)

    # Create orthonormal basis
    if np.abs(proj_forward[2]) < 0.9:
        temp_up = np.array([0.0, 0.0, 1.0])
    else:
        temp_up = np.array([0.0, 1.0, 0.0])

    proj_right = normalize(np.cross(temp_up, proj_forward))
    proj_up = normalize(np.cross(proj_forward, proj_right))

    # Rotation matrix: columns are right, up, -forward (since camera looks down -Z)
    proj_rotation = np.column_stack([proj_right, proj_up, -proj_forward])

    ray_world_dir = proj_rotation @ ray_local_dir
    ray_world_dir = normalize(ray_world_dir)
    ray_world_origin = projector.position

    # Step 4: Ray-sphere intersection (mirror)
    mirror_hit = ray_sphere_intersect(ray_world_origin, ray_world_dir,
                                      mirror.position, mirror.radius)
    if mirror_hit is None:
        return -1, -1

    t_mirror, mirror_hit_point = mirror_hit

    # Step 5: Reflect ray at mirror surface
    mirror_normal = normalize(mirror_hit_point - mirror.position)

    # Check front face
    if np.dot(ray_world_dir, mirror_normal) > 0:
        return -1, -1

    reflected_dir = reflect(ray_world_dir, mirror_normal)
    reflected_dir = normalize(reflected_dir)

    epsilon = 0.0001
    reflected_origin = mirror_hit_point + epsilon * reflected_dir

    # Step 6: Ray-sphere intersection (dome)
    dome_hit = ray_sphere_intersect(reflected_origin, reflected_dir,
                                    dome.center, dome.radius)
    if dome_hit is None:
        return -1, -1

    t_dome, dome_hit_point = dome_hit

    # Step 7: Viewer ray from dome center to hit point
    viewer_ray_dir = normalize(dome_hit_point - dome.center)

    # Step 8: Transform viewer ray to camera local space
    camera_rotation = euler_rotation_matrix(camera_yaw_rad, camera_pitch_rad, 0.0)
    camera_rotation_inv = camera_rotation.T

    camera_local_dir = camera_rotation_inv @ viewer_ray_dir

    # Step 9: Check if ray is within camera frustum
    if camera_local_dir[2] >= 0:
        return -1, -1

    # Step 10: Perspective projection to camera image plane
    tan_half_fov_h_cam = np.tan(camera_fov_horizontal_rad / 2.0)
    tan_half_fov_v_cam = tan_half_fov_h_cam / camera_aspect

    x_projected = camera_local_dir[0] / (-camera_local_dir[2])
    y_projected = camera_local_dir[1] / (-camera_local_dir[2])

    x_ndc = x_projected / tan_half_fov_h_cam
    y_ndc = y_projected / tan_half_fov_v_cam

    # Step 11: Check if projection is within image bounds
    if abs(x_ndc) > 1.0 or abs(y_ndc) > 1.0:
        return -1, -1

    # Step 12: Convert NDC to source image pixel coordinates
    source_u = (x_ndc + 1.0) / 2.0
    source_v = (y_ndc + 1.0) / 2.0

    return source_u, source_v


def generate_warp_lookup_table(projector, mirror, dome,
                                camera_yaw_deg, camera_pitch_deg,
                                camera_fov_horizontal_deg, camera_aspect,
                                projector_width, projector_height):
    """
    Generate lookup table mapping projector pixels to rectilinear image coordinates.

    Returns: numpy array of shape (projector_height, projector_width, 2)
             where [:, :, 0] = source_u, [:, :, 1] = source_v
             Invalid pixels are marked as -1.
    """

    lookup_table = np.zeros((projector_height, projector_width, 2), dtype=np.float32)

    camera_yaw_rad = np.radians(camera_yaw_deg)
    camera_pitch_rad = np.radians(camera_pitch_deg)
    camera_fov_horizontal_rad = np.radians(camera_fov_horizontal_deg)

    for v in range(projector_height):
        for u in range(projector_width):
            source_u, source_v = trace_backward_ray(
                u, v, projector, mirror, dome,
                camera_yaw_rad, camera_pitch_rad,
                camera_fov_horizontal_rad, camera_aspect,
                projector_width, projector_height
            )

            lookup_table[v, u, 0] = source_u
            lookup_table[v, u, 1] = source_v

    return lookup_table


def apply_warp(source_image, lookup_table):
    """
    Apply pre-computed lookup table to warp source image.

    Args:
        source_image: numpy array of shape (height, width, 3)
        lookup_table: numpy array of shape (out_height, out_width, 2)

    Returns:
        warped_image: numpy array of shape (out_height, out_width, 3)
    """
    source_height, source_width = source_image.shape[:2]
    out_height, out_width = lookup_table.shape[:2]
    warped_image = np.zeros((out_height, out_width, 3), dtype=source_image.dtype)

    for v in range(out_height):
        for u in range(out_width):
            source_u_norm = lookup_table[v, u, 0]
            source_v_norm = lookup_table[v, u, 1]

            if source_u_norm < 0:
                continue

            # Convert normalized coordinates to pixel coordinates
            source_u = source_u_norm * (source_width - 1)
            source_v = source_v_norm * (source_height - 1)

            # Bilinear interpolation
            u_floor = int(np.floor(source_u))
            v_floor = int(np.floor(source_v))
            u_frac = source_u - u_floor
            v_frac = source_v - v_floor

            # Clamp to image bounds
            u0 = np.clip(u_floor, 0, source_width - 1)
            u1 = np.clip(u_floor + 1, 0, source_width - 1)
            v0 = np.clip(v_floor, 0, source_height - 1)
            v1 = np.clip(v_floor + 1, 0, source_height - 1)

            # Sample four neighboring pixels
            color_00 = source_image[v0, u0]
            color_10 = source_image[v0, u1]
            color_01 = source_image[v1, u0]
            color_11 = source_image[v1, u1]

            # Bilinear blend
            color_top = (1 - u_frac) * color_00 + u_frac * color_10
            color_bottom = (1 - u_frac) * color_01 + u_frac * color_11
            final_color = (1 - v_frac) * color_top + v_frac * color_bottom

            warped_image[v, u] = final_color

    return warped_image
