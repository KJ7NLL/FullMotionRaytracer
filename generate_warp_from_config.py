#!/usr/bin/env python3
"""
Generate warp lookup tables from current config.yaml structure.

Handles multi-bounce raytracing: projector -> objects -> dome -> viewer
Generates .npy warp maps for each projector.
"""

import numpy as np
import os
import time
import multiprocessing as mp
from functools import partial
from configs import global_config
from models.scene_object import Sphere, Plane


def intersect_ray_sphere(ray_origin, ray_dir, sphere_center, sphere_radius, inside=False):
    """
    Ray-sphere intersection.

    Returns:
        t: distance along ray to intersection (inf if no hit)
        hit_point: 3D intersection point
    """
    oc = ray_origin - sphere_center
    a = np.dot(ray_dir, ray_dir)
    b = 2.0 * np.dot(oc, ray_dir)
    c = np.dot(oc, oc) - sphere_radius * sphere_radius

    discriminant = b * b - 4 * a * c

    if discriminant < 0:
        return np.inf, None

    sqrt_disc = np.sqrt(discriminant)

    if inside:
        t = (-b + sqrt_disc) / (2.0 * a)
    else:
        t1 = (-b - sqrt_disc) / (2.0 * a)
        t2 = (-b + sqrt_disc) / (2.0 * a)
        t = t1 if t1 > 0.001 else t2

    if t < 0.001:
        return np.inf, None

    hit_point = ray_origin + t * ray_dir
    return t, hit_point


def intersect_ray_plane(ray_origin, ray_dir, plane):
    """
    Ray-plane intersection with bounds checking.

    Returns:
        t: distance along ray (inf if no hit)
        hit_point: 3D intersection point
    """
    denom = np.dot(plane.normal, ray_dir)

    if abs(denom) < 1e-6:
        return np.inf, None

    t = np.dot(plane.position - ray_origin, plane.normal) / denom

    if t < 0.001:
        return np.inf, None

    hit_point = ray_origin + t * ray_dir

    # Check bounds
    local_point = hit_point - plane.position
    u_dist = np.dot(local_point, plane.u_axis)
    v_dist = np.dot(local_point, plane.v_axis)

    half_width = plane.size[0] / 2.0
    half_height = plane.size[1] / 2.0

    if abs(u_dist) > half_width or abs(v_dist) > half_height:
        return np.inf, None

    return t, hit_point


def reflect_ray(incident, normal):
    """Reflect incident ray off surface with given normal."""
    return incident - 2.0 * np.dot(incident, normal) * normal


def trace_projector_ray_to_dome(proj_pixel_u, proj_pixel_v, projector, objects, dome):
    """
    Trace ray from projector pixel through scene to dome.

    Only returns valid dome hit if ray bounced off at least one spherical mirror.

    Args:
        proj_pixel_u: Projector pixel u coordinate [0, 1]
        proj_pixel_v: Projector pixel v coordinate [0, 1]
        projector: Projector object
        objects: List of scene objects
        dome: Dome sphere object

    Returns:
        dome_point: 3D point on dome (or None if no hit or no spherical mirror bounce)
    """
    # Convert pixel coords to NDC [-1, 1]
    # U: left-to-right maps to -1 to +1
    # V: top-to-bottom maps to +1 to -1 (matches raytracer convention)
    ndc_u = proj_pixel_u * 2.0 - 1.0
    ndc_v = 1.0 - proj_pixel_v * 2.0

    # Projector FOV
    tan_half_fov_v = np.tan(projector.vert_fov_rad / 2.0)
    tan_half_fov_h = tan_half_fov_v * projector.image_aspect

    # Local ray direction offsets
    local_x = ndc_u * tan_half_fov_h
    local_y = ndc_v * tan_half_fov_v

    # Use projector's precomputed axes
    central_dir = projector.orientation / np.linalg.norm(projector.orientation)
    basis_u = projector.u_axis
    basis_v = projector.v_axis

    # Build world ray direction
    ray_dir = central_dir + local_x * basis_u + local_y * basis_v
    ray_dir = ray_dir / np.linalg.norm(ray_dir)

    ray_origin = projector.position.copy()

    # Track bounce sequence: valid path is plane -> sphere -> dome (exactly 2 bounces)
    # Any other path (multiple plane bounces, direct dome hit, etc.) is invalid
    bounce_sequence = []

    # Trace through scene with bounces
    max_bounces = 10
    for bounce in range(max_bounces):
        closest_t = np.inf
        closest_obj = None
        closest_point = None

        # Check all objects
        for obj in objects:
            if isinstance(obj, Sphere) and not obj.inside:
                t, hit_point = intersect_ray_sphere(
                    ray_origin, ray_dir, obj.position, obj.radius, inside=False
                )
                if t < closest_t:
                    closest_t = t
                    closest_obj = obj
                    closest_point = hit_point

            elif isinstance(obj, Plane):
                t, hit_point = intersect_ray_plane(ray_origin, ray_dir, obj)
                if t < closest_t:
                    closest_t = t
                    closest_obj = obj
                    closest_point = hit_point

        # Check dome
        t_dome, dome_point = intersect_ray_sphere(
            ray_origin, ray_dir, dome.position, dome.radius, inside=True
        )

        # If dome is closer than any object, we hit dome
        if t_dome < closest_t:
            # Valid path: exactly [Plane, Sphere] before dome
            if bounce_sequence == ['Plane', 'Sphere']:
                return dome_point
            else:
                return None

        # If no object hit, no dome hit
        if closest_t == np.inf:
            return None

        # Track what we hit
        if isinstance(closest_obj, Sphere):
            bounce_sequence.append('Sphere')
            normal = (closest_point - closest_obj.position) / closest_obj.radius
        elif isinstance(closest_obj, Plane):
            bounce_sequence.append('Plane')
            normal = closest_obj.normal

        # Invalid if we hit more than one plane (infinity mirror) or wrong sequence
        if bounce_sequence.count('Plane') > 1:
            return None
        if len(bounce_sequence) >= 2 and bounce_sequence != ['Plane', 'Sphere']:
            return None

        # Reflect and continue
        ray_dir = reflect_ray(ray_dir, normal)
        ray_origin = closest_point + ray_dir * 0.001  # Offset to avoid self-intersection

    return None


def euler_rotation_matrix(yaw_rad, pitch_rad, roll_rad=0.0):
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

    right = np.cross(forward, world_up)
    right = right / np.linalg.norm(right)

    up = np.cross(right, forward)
    up = up / np.linalg.norm(up)

    cr, sr = np.cos(roll_rad), np.sin(roll_rad)
    right_rolled = cr * right + sr * up
    up_rolled = -sr * right + cr * up

    R = np.column_stack([right_rolled, up_rolled, -forward])
    return R


def dome_point_to_camera_uv(dome_point, viewer_position, camera_yaw_deg, camera_pitch_deg,
                            camera_fov_h_deg, camera_aspect):
    """
    Convert dome point to camera UV coordinates.

    Args:
        dome_point: 3D point on dome surface
        viewer_position: Viewer position in dome
        camera_yaw_deg: Camera yaw angle
        camera_pitch_deg: Camera pitch angle
        camera_fov_h_deg: Camera horizontal FOV in degrees
        camera_aspect: Camera aspect ratio (width/height)

    Returns:
        (u, v): Camera UV coordinates [0, 1], or None if outside FOV
    """
    # Direction from viewer to dome point
    view_dir = dome_point - viewer_position
    view_dir = view_dir / np.linalg.norm(view_dir)

    # Camera rotation matrix
    yaw_rad = np.radians(camera_yaw_deg)
    pitch_rad = np.radians(camera_pitch_deg)
    camera_rotation = euler_rotation_matrix(yaw_rad, pitch_rad, 0.0)
    camera_rotation_inv = camera_rotation.T

    # Transform to camera local space
    camera_local_dir = camera_rotation_inv @ view_dir

    # Check if in front of camera (camera looks down -Z)
    if camera_local_dir[2] >= 0:
        return None

    # Project to camera plane
    fov_h_rad = np.radians(camera_fov_h_deg)
    tan_half_fov_h = np.tan(fov_h_rad / 2.0)
    tan_half_fov_v = tan_half_fov_h / camera_aspect

    # Perspective projection
    x_projected = camera_local_dir[0] / (-camera_local_dir[2])
    y_projected = camera_local_dir[1] / (-camera_local_dir[2])

    # NDC coordinates
    ndc_x = x_projected / tan_half_fov_h
    ndc_y = y_projected / tan_half_fov_v

    # Check if within FOV
    if abs(ndc_x) > 1.0 or abs(ndc_y) > 1.0:
        return None

    # Convert to UV [0, 1]
    u = (ndc_x + 1.0) / 2.0
    v = 1.0 - (ndc_y + 1.0) / 2.0  # Match old code: flip V

    return (u, v)


def process_row(row, projector_width, projector_height, projector, objects, dome,
                camera_yaw_deg, camera_pitch_deg, camera_fov_h_deg, camera_aspect, viewer_position):
    """Process a single row of the warp map."""
    row_data = np.full((projector_width, 2), -1.0, dtype=np.float32)
    valid_count = 0

    for col in range(projector_width):
        # Projector pixel in [0, 1]
        proj_u = (col + 0.5) / projector_width
        proj_v = (row + 0.5) / projector_height

        # Trace to dome
        dome_point = trace_projector_ray_to_dome(
            proj_u, proj_v, projector, objects, dome
        )

        if dome_point is None:
            continue

        # Convert to camera UV
        camera_uv = dome_point_to_camera_uv(
            dome_point, viewer_position,
            camera_yaw_deg, camera_pitch_deg,
            camera_fov_h_deg, camera_aspect
        )

        if camera_uv is not None:
            row_data[col, 0] = camera_uv[0]
            row_data[col, 1] = camera_uv[1]
            valid_count += 1

    return row, row_data, valid_count


def generate_warp_map_for_projector(projector, objects, dome,
                                     projector_width, projector_height,
                                     camera_yaw_deg, camera_pitch_deg,
                                     camera_fov_h_deg, camera_aspect,
                                     viewer_position):
    """
    Generate warp lookup table for one projector using parallel processing.

    Returns:
        lookup_table: (height, width, 2) array where [:,:,0]=u, [:,:,1]=v
    """
    lookup_table = np.full((projector_height, projector_width, 2), -1.0, dtype=np.float32)

    total_pixels = projector_width * projector_height
    print(f"  Tracing {total_pixels} rays...")

    # Create partial function with fixed parameters
    process_row_partial = partial(
        process_row,
        projector_width=projector_width,
        projector_height=projector_height,
        projector=projector,
        objects=objects,
        dome=dome,
        camera_yaw_deg=camera_yaw_deg,
        camera_pitch_deg=camera_pitch_deg,
        camera_fov_h_deg=camera_fov_h_deg,
        camera_aspect=camera_aspect,
        viewer_position=viewer_position
    )

    # Process rows in parallel
    num_workers = mp.cpu_count()
    print(f"  Using {num_workers} CPU cores")

    total_valid = 0
    with mp.Pool(num_workers) as pool:
        results = pool.map(process_row_partial, range(projector_height))

        for row, row_data, valid_count in results:
            lookup_table[row] = row_data
            total_valid += valid_count

            if row % 100 == 0:
                print(f"    Row {row}/{projector_height}")

    coverage = 100.0 * total_valid / total_pixels
    print(f"  Coverage: {total_valid}/{total_pixels} pixels ({coverage:.1f}%)")

    return lookup_table


def main():
    """Generate warp maps for all projectors in config.yaml."""
    config = global_config
    warp_cfg = config.warp_generation

    # Output directory
    output_dir = warp_cfg.get('output_dir', 'warp_maps')
    os.makedirs(output_dir, exist_ok=True)

    # Projector output resolution
    projector_width = int(warp_cfg.get('projector_width', 1920))
    projector_height = int(warp_cfg.get('projector_height', 1080))

    # Camera parameters
    camera_fov_h_deg = float(warp_cfg.get('camera_fov_horizontal_deg', 120.0))
    camera_aspect = float(warp_cfg.get('camera_aspect', 1.0))
    camera_pitch_deg = float(warp_cfg.get('camera_pitch_deg', 0.0))

    # Viewer position
    viewer_position = config.viewer_position

    # Find dome
    dome = config.dome
    if dome is None:
        raise ValueError("No dome (inside sphere) found in config")

    # Get all reflective objects (exclude dome)
    objects = [obj for obj in config.objects if obj != dome]

    print("Generating warp lookup tables from config.yaml...")
    print(f"Projector resolution: {projector_width}x{projector_height}")
    print(f"Camera FOV: {camera_fov_h_deg}°")
    print(f"Viewer position: {viewer_position}")
    print(f"Dome: radius={dome.radius}")
    print(f"Objects: {len(objects)} reflective objects")
    print()

    total_start = time.perf_counter()

    # Generate warp map for each projector
    for idx, projector in enumerate(config.projectors):
        print(f"Processing {projector.name}...")

        # Camera looks at same azimuth as projector (matches old mirror_azimuth_deg)
        proj_azimuth = np.degrees(np.arctan2(projector.position[1], projector.position[0]))
        camera_yaw_deg = proj_azimuth

        print(f"  Projector azimuth: {proj_azimuth:.1f}°")
        print(f"  Camera yaw: {camera_yaw_deg:.1f}°")

        start_time = time.perf_counter()

        lookup_table = generate_warp_map_for_projector(
            projector, objects, dome,
            projector_width, projector_height,
            camera_yaw_deg, camera_pitch_deg,
            camera_fov_h_deg, camera_aspect,
            viewer_position
        )

        elapsed = time.perf_counter() - start_time

        # Save lookup table
        output_path = os.path.join(output_dir, f"projector_{idx}_map.npy")
        np.save(output_path, lookup_table)

        print(f"  Computed in {elapsed:.2f}s")
        print(f"  Saved: {output_path}")
        print()

    total_elapsed = time.perf_counter() - total_start
    print(f"Total time: {total_elapsed:.2f}s")
    print(f"Done! Lookup tables saved to: {output_dir}/")


if __name__ == "__main__":
    main()
