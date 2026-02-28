"""
Vectorized warp map generation using numpy broadcasting.

Processes all pixels simultaneously for significant speedup over per-pixel iteration.
"""

import numpy as np
from models.projector import Projector
from models.mirror import Mirror
from models.dome import Dome


def normalize_vec(v: np.ndarray) -> np.ndarray:
    """Normalize single 3D vector."""
    norm = np.linalg.norm(v)
    return v / norm if norm > 0 else v


def normalize_batch(v: np.ndarray) -> np.ndarray:
    """
    Normalize batch of 3D vectors.

    Args:
        v: Array of shape (..., 3)

    Returns:
        Normalized vectors, same shape as input
    """
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    # Replace zero/nan norms with 1.0 to avoid division issues
    norm = np.where((norm > 0) & np.isfinite(norm), norm, 1.0)
    result = v / norm
    # Replace any remaining nan/inf values with zeros
    result = np.where(np.isfinite(result), result, 0.0)
    return result


def ray_sphere_intersect_batch(ray_origins: np.ndarray, ray_dirs: np.ndarray,
                                center: np.ndarray, radius: float) -> tuple:
    """
    Batch ray-sphere intersection.

    Args:
        ray_origins: Array of shape (N, 3) or (H, W, 3)
        ray_dirs: Array of shape (N, 3) or (H, W, 3)
        center: Sphere center (3,)
        radius: Sphere radius

    Returns:
        t_values: Array of intersection distances, inf where no hit
        hit_points: Array of hit positions
        valid_mask: Boolean mask of valid intersections
    """
    original_shape = ray_origins.shape[:-1]
    ray_origins_flat = ray_origins.reshape(-1, 3)
    ray_dirs_flat = ray_dirs.reshape(-1, 3)

    oc = ray_origins_flat - center
    a = np.einsum('ij,ij->i', ray_dirs_flat, ray_dirs_flat)
    b = 2.0 * np.einsum('ij,ij->i', oc, ray_dirs_flat)
    c = np.einsum('ij,ij->i', oc, oc) - radius * radius
    discriminant = b * b - 4 * a * c

    valid = discriminant >= 0
    sqrt_disc = np.sqrt(np.maximum(discriminant, 0))

    t1 = (-b - sqrt_disc) / (2.0 * a + 1e-10)
    t2 = (-b + sqrt_disc) / (2.0 * a + 1e-10)

    # Select smallest positive t
    t1_valid = (t1 > 1e-5) & valid
    t2_valid = (t2 > 1e-5) & valid

    t_values = np.full(len(ray_origins_flat), np.inf)
    t_values = np.where(t1_valid, t1, t_values)
    t_values = np.where(t2_valid & (t2 < t_values), t2, t_values)

    valid_mask = t_values < np.inf
    # Use safe multiplication - invalid t_values produce nan which we'll handle
    t_safe = np.where(valid_mask, t_values, 0.0)
    hit_points = ray_origins_flat + t_safe[:, np.newaxis] * ray_dirs_flat

    t_values = t_values.reshape(original_shape)
    hit_points = hit_points.reshape(original_shape + (3,))
    valid_mask = valid_mask.reshape(original_shape)

    return t_values, hit_points, valid_mask


def reflect_batch(incident: np.ndarray, normal: np.ndarray) -> np.ndarray:
    """
    Reflect incident vectors across normals.

    Args:
        incident: Array of shape (..., 3)
        normal: Array of shape (..., 3)

    Returns:
        Reflected vectors, same shape as input
    """
    dot = np.einsum('...i,...i->...', incident, normal)
    return incident - 2.0 * dot[..., np.newaxis] * normal


def euler_rotation_matrix(yaw_rad: float, pitch_rad: float, roll_rad: float) -> np.ndarray:
    """
    Build rotation matrix for camera orientation.

    Camera looks down -Z in local space.
    """
    forward = np.array([
        np.cos(yaw_rad) * np.cos(pitch_rad),
        np.sin(yaw_rad) * np.cos(pitch_rad),
        np.sin(pitch_rad)
    ])

    world_up = np.array([0, 0, 1])
    if np.abs(np.dot(forward, world_up)) > 0.999:
        world_up = np.array([1, 0, 0])

    right = normalize_vec(np.cross(forward, world_up))
    up = normalize_vec(np.cross(right, forward))

    cr, sr = np.cos(roll_rad), np.sin(roll_rad)
    right_rolled = cr * right + sr * up
    up_rolled = -sr * right + cr * up

    R = np.column_stack([right_rolled, up_rolled, -forward])
    return R


def generate_warp_lookup_table_vectorized(
    projector: Projector,
    mirror: Mirror,
    dome: Dome,
    camera_yaw_deg: float,
    camera_pitch_deg: float,
    camera_fov_horizontal_deg: float,
    camera_aspect: float,
    projector_width: int,
    projector_height: int,
    viewer_position: np.ndarray = None,
    direct_dome_fallback: bool = False,
    normalize_uv: bool = False
) -> np.ndarray:
    """
    Generate warp lookup table using vectorized operations.

    Processes all pixels simultaneously for maximum performance.

    Args:
        projector: Projector object with position, orientation, FOV
        mirror: Mirror object with position, radius
        dome: Dome object with center, radius
        camera_yaw_deg: Camera yaw angle in degrees
        camera_pitch_deg: Camera pitch angle in degrees
        camera_fov_horizontal_deg: Camera horizontal FOV in degrees
        camera_aspect: Camera aspect ratio (width/height)
        projector_width: Output width in pixels
        projector_height: Output height in pixels
        viewer_position: Viewer position inside dome (defaults to dome center)
        direct_dome_fallback: If True, rays missing the mirror project directly
            onto the dome, allowing full image coverage
        normalize_uv: If True, rescale UV coordinates so the used range spans
            the full [0, 1] interval, utilizing the entire source image

    Returns:
        Lookup table of shape (projector_height, projector_width, 2)
        where [:,:,0] = source_u, [:,:,1] = source_v
        Invalid pixels are marked as -1.
    """
    if viewer_position is None:
        viewer_position = dome.center

    # Precompute constants
    camera_yaw_rad = np.radians(camera_yaw_deg)
    camera_pitch_rad = np.radians(camera_pitch_deg)
    camera_fov_horizontal_rad = np.radians(camera_fov_horizontal_deg)

    tan_half_fov_v = np.tan(projector.vert_fov_rad / 2.0)
    tan_half_fov_h = tan_half_fov_v * projector.image_aspect

    tan_half_fov_h_cam = np.tan(camera_fov_horizontal_rad / 2.0)
    tan_half_fov_v_cam = tan_half_fov_h_cam / camera_aspect

    # Camera rotation matrix (precomputed once)
    camera_rotation = euler_rotation_matrix(camera_yaw_rad, camera_pitch_rad, 0.0)
    camera_rotation_inv = camera_rotation.T

    # Create pixel coordinate grids
    u_coords = np.arange(projector_width, dtype=np.float32)
    v_coords = np.arange(projector_height, dtype=np.float32)
    u_grid, v_grid = np.meshgrid(u_coords, v_coords)

    # Step 1: Convert pixels to NDC [-1, 1]
    ndc_x = (u_grid / projector_width) * 2.0 - 1.0
    ndc_y = (v_grid / projector_height) * 2.0 - 1.0

    # Step 2: NDC to projector ray direction (local space)
    ray_local_x = ndc_x * tan_half_fov_h
    ray_local_y = ndc_y * tan_half_fov_v
    ray_local_z = np.full_like(ray_local_x, -1.0)

    ray_local_dirs = np.stack([ray_local_x, ray_local_y, ray_local_z], axis=-1)
    ray_local_dirs = normalize_batch(ray_local_dirs)

    # Step 3: Transform ray to world space
    central_dir = normalize_vec(projector.orientation)

    # Get orthonormal basis
    if np.abs(central_dir[2]) < 0.9:
        temp = np.array([0, 0, 1])
    else:
        temp = np.array([0, 1, 0])
    basis_u = normalize_vec(np.cross(central_dir, temp))
    basis_v = normalize_vec(np.cross(central_dir, basis_u))

    # Build world ray directions
    dx = ray_local_dirs[..., 0]
    dy = ray_local_dirs[..., 1]

    ray_world_dirs = (
        central_dir +
        dx[..., np.newaxis] * basis_u +
        dy[..., np.newaxis] * basis_v
    )
    ray_world_dirs = normalize_batch(ray_world_dirs)

    # Ray origins are all the same (projector position)
    ray_world_origins = np.broadcast_to(
        projector.position,
        ray_world_dirs.shape
    ).copy()

    # Step 4: Ray-sphere intersection (mirror)
    t_mirror, mirror_hit_points, mirror_valid = ray_sphere_intersect_batch(
        ray_world_origins, ray_world_dirs,
        mirror.position, mirror.radius
    )

    # Step 5: Reflect ray at mirror surface
    mirror_normals = normalize_batch(mirror_hit_points - mirror.position)

    # Check front face (dot product < 0)
    front_face_dot = np.einsum('...i,...i->...', ray_world_dirs, mirror_normals)
    front_face_valid = front_face_dot < 0

    reflected_dirs = reflect_batch(ray_world_dirs, mirror_normals)
    reflected_dirs = normalize_batch(reflected_dirs)

    # Offset reflected origin slightly
    epsilon = 0.0001
    reflected_origins = mirror_hit_points + epsilon * reflected_dirs

    # Step 6: Ray-sphere intersection (dome) for reflected rays
    t_dome, dome_hit_points, dome_valid = ray_sphere_intersect_batch(
        reflected_origins, reflected_dirs,
        dome.center, dome.radius
    )

    # Combined validity for mirror path
    mirror_path_valid = mirror_valid & front_face_valid & dome_valid

    # Step 6b: Direct dome fallback for rays that miss mirror
    if direct_dome_fallback:
        t_direct, direct_hit_points, direct_valid = ray_sphere_intersect_batch(
            ray_world_origins, ray_world_dirs,
            dome.center, dome.radius
        )
        # Use direct hits where mirror path failed
        use_direct = direct_valid & ~mirror_path_valid
        dome_hit_points = np.where(
            use_direct[..., np.newaxis],
            direct_hit_points,
            dome_hit_points
        )
        # Combined validity: mirror path OR direct path
        combined_dome_valid = mirror_path_valid | use_direct
    else:
        combined_dome_valid = mirror_path_valid

    # Step 7: Viewer ray from viewer position to dome hit point
    viewer_ray_dirs = normalize_batch(dome_hit_points - viewer_position)

    # Step 8: Transform viewer ray to camera local space
    camera_local_dirs = np.einsum('ij,...j->...i', camera_rotation_inv, viewer_ray_dirs)

    # Step 9: Check if ray is within camera frustum (z < 0)
    frustum_valid = camera_local_dirs[..., 2] < 0

    # Step 10: Perspective projection to camera image plane
    z_safe = np.where(frustum_valid, -camera_local_dirs[..., 2], 1.0)
    x_projected = camera_local_dirs[..., 0] / z_safe
    y_projected = camera_local_dirs[..., 1] / z_safe

    x_ndc = x_projected / tan_half_fov_h_cam
    y_ndc = y_projected / tan_half_fov_v_cam

    # Step 11: Check if projection is within image bounds
    bounds_valid = (np.abs(x_ndc) <= 1.0) & (np.abs(y_ndc) <= 1.0)

    # Combine all validity masks
    all_valid = combined_dome_valid & frustum_valid & bounds_valid

    # Step 12: Convert NDC to source image pixel coordinates
    source_u = (x_ndc + 1.0) / 2.0
    source_v = 1.0 - (y_ndc + 1.0) / 2.0

    # Mark invalid pixels as -1
    source_u = np.where(all_valid, source_u, -1.0)
    source_v = np.where(all_valid, source_v, -1.0)

    # Normalize UV range to use entire source image
    if normalize_uv:
        valid_u = source_u[all_valid]
        valid_v = source_v[all_valid]
        if len(valid_u) > 0:
            u_min, u_max = valid_u.min(), valid_u.max()
            v_min, v_max = valid_v.min(), valid_v.max()
            u_range = u_max - u_min
            v_range = v_max - v_min
            if u_range > 1e-6:
                source_u = np.where(all_valid, (source_u - u_min) / u_range, -1.0)
            if v_range > 1e-6:
                source_v = np.where(all_valid, (source_v - v_min) / v_range, -1.0)

    # Stack into lookup table
    lookup_table = np.stack([source_u, source_v], axis=-1).astype(np.float32)

    # Compute dome UV coordinates for overlap detection
    # Convert dome hit points to spherical coordinates
    dome_rel = dome_hit_points - dome.center
    r = np.linalg.norm(dome_rel, axis=-1, keepdims=True)
    r_safe = np.where(r > 1e-5, r, 1.0)
    dome_normalized = dome_rel / r_safe

    # Spherical coordinates: theta (azimuth), phi (elevation)
    dome_theta = np.arctan2(dome_normalized[..., 0], -dome_normalized[..., 1])
    dome_phi = np.arccos(np.clip(dome_normalized[..., 2], -1.0, 1.0))

    # Convert to UV [0, 1]
    dome_u = (dome_theta + np.pi) / (2.0 * np.pi)
    dome_v = dome_phi / np.pi

    # Mark invalid as -1
    dome_u = np.where(all_valid, dome_u, -1.0)
    dome_v = np.where(all_valid, dome_v, -1.0)

    dome_uv = np.stack([dome_u, dome_v], axis=-1).astype(np.float32)

    return lookup_table, dome_uv


def apply_warp_vectorized(source_image: np.ndarray, lookup_table: np.ndarray) -> np.ndarray:
    """
    Apply pre-computed lookup table to warp source image using vectorized operations.

    Args:
        source_image: numpy array of shape (height, width, 3)
        lookup_table: numpy array of shape (out_height, out_width, 2)

    Returns:
        warped_image: numpy array of shape (out_height, out_width, 3)
    """
    source_height, source_width = source_image.shape[:2]
    out_height, out_width = lookup_table.shape[:2]

    source_u_norm = lookup_table[..., 0]
    source_v_norm = lookup_table[..., 1]

    valid_mask = source_u_norm >= 0

    # Convert normalized coordinates to pixel coordinates
    source_u = source_u_norm * (source_width - 1)
    source_v = source_v_norm * (source_height - 1)

    # Bilinear interpolation indices
    u_floor = np.floor(source_u).astype(np.int32)
    v_floor = np.floor(source_v).astype(np.int32)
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
    u_frac_3d = u_frac[..., np.newaxis]
    v_frac_3d = v_frac[..., np.newaxis]
    color_top = (1 - u_frac_3d) * color_00 + u_frac_3d * color_10
    color_bottom = (1 - u_frac_3d) * color_01 + u_frac_3d * color_11
    final_color = (1 - v_frac_3d) * color_top + v_frac_3d * color_bottom

    # Apply valid mask
    warped_image = np.where(valid_mask[..., np.newaxis], final_color, 0)

    return warped_image.astype(source_image.dtype)
