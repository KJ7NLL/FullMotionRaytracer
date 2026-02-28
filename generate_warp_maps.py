#!/usr/bin/env python3
"""
Generate pre-computed warp lookup tables for all projectors.

This script creates mapping files that transform rectilinear images
(captured from dome center with 120° FOV) into warped images suitable
for projection through spherical mirrors onto the dome.

Minimizes overlap between projectors by assigning each dome region
to the projector with best coverage (closest to optical center).
"""

import numpy as np
import os
import time
from numba import njit
from configs import global_config
from image_warper_fast import generate_warp_lookup_table_vectorized


@njit
def update_ownership(dome_row_flat, dome_col_flat, ang_dist_flat, proj_idx,
                     dome_ownership, dome_best_dist):
    """Update dome ownership map with this projector's pixels."""
    n = len(dome_row_flat)
    for i in range(n):
        dr = dome_row_flat[i]
        dc = dome_col_flat[i]
        if ang_dist_flat[i] < dome_best_dist[dr, dc]:
            dome_best_dist[dr, dc] = ang_dist_flat[i]
            dome_ownership[dr, dc] = proj_idx


def angular_distance_from_center(dome_uv: np.ndarray, center_yaw_deg: float) -> np.ndarray:
    """
    Compute angular distance from projector's optical center.

    Args:
        dome_uv: Array of shape (H, W, 2) with dome UV coordinates
        center_yaw_deg: Projector's center yaw angle in degrees

    Returns:
        Array of angular distances, inf where invalid
    """
    valid = dome_uv[..., 0] >= 0

    # Convert dome UV back to angles
    dome_theta = dome_uv[..., 0] * 2.0 * np.pi - np.pi
    dome_phi = dome_uv[..., 1] * np.pi

    # Projector center direction
    center_yaw_rad = np.radians(center_yaw_deg)

    # Angular distance on sphere (simplified: use theta difference weighted by phi)
    theta_diff = np.abs(dome_theta - center_yaw_rad)
    theta_diff = np.minimum(theta_diff, 2 * np.pi - theta_diff)

    # Weight by sin(phi) to account for spherical geometry
    angular_dist = np.sqrt(theta_diff**2 + (dome_phi - np.pi/2)**2)

    # Mark invalid as infinity
    angular_dist = np.where(valid, angular_dist, np.inf)

    return angular_dist


def main():
    """Generate warp lookup tables for all projectors with overlap minimization."""
    config = global_config
    warp_cfg = config.warp_generation

    # Output directory for lookup tables
    output_dir = warp_cfg.get('output_dir', 'warp_maps')
    os.makedirs(output_dir, exist_ok=True)

    # Projector output resolution
    projector_width = int(warp_cfg.get('projector_width', 1920))
    projector_height = int(warp_cfg.get('projector_height', 1080))

    # Rectilinear camera parameters
    camera_fov_horizontal_deg = float(warp_cfg.get('camera_fov_horizontal_deg', 120.0))
    camera_aspect = float(warp_cfg.get('camera_aspect', 1.0))
    camera_pitch_deg = float(warp_cfg.get('camera_pitch_deg', 0.0))

    # Dome overlap resolution
    dome_res = int(warp_cfg.get('dome_overlap_resolution', 2048))

    # Viewer position for off-center viewing correction
    viewer_position = config.viewer_position

    print("Generating warp lookup tables with overlap minimization...")
    print(f"Projector resolution: {projector_width}x{projector_height}")
    print(f"Camera FOV: {camera_fov_horizontal_deg}°")
    print(f"Viewer position: {viewer_position}")
    print()

    total_start = time.perf_counter()

    # Phase 1: Generate all lookup tables
    lookup_tables = []
    dome_uvs = []
    center_yaws = []

    for i, mirror_proj in enumerate(config.mirror_projs):
        projector = mirror_proj.projector
        mirror = mirror_proj.mirror
        dome = mirror_proj.dome
        camera_yaw_deg = mirror_proj.mirror_azimuth_deg

        print(f"Processing projector {i}...")
        print(f"  Mirror azimuth: {camera_yaw_deg}°")

        start_time = time.perf_counter()

        lookup_table, dome_uv = generate_warp_lookup_table_vectorized(
            projector=projector,
            mirror=mirror,
            dome=dome,
            camera_yaw_deg=camera_yaw_deg,
            camera_pitch_deg=camera_pitch_deg,
            camera_fov_horizontal_deg=camera_fov_horizontal_deg,
            camera_aspect=camera_aspect,
            projector_width=projector_width,
            projector_height=projector_height,
            viewer_position=viewer_position,
            normalize_uv=True
        )

        elapsed = time.perf_counter() - start_time
        print(f"  Computed in {elapsed:.2f}s")

        lookup_tables.append(lookup_table)
        dome_uvs.append(dome_uv)
        center_yaws.append(camera_yaw_deg)

    # Phase 2: Compute ownership based on angular distance
    print("\nComputing overlap ownership...")
    num_projectors = len(lookup_tables)

    # For each projector, compute angular distance from its center
    angular_distances = []
    for i in range(num_projectors):
        dist = angular_distance_from_center(dome_uvs[i], center_yaws[i])
        angular_distances.append(dist)

    # Phase 3: Build dome ownership map and mask overlaps
    dome_ownership = np.full((dome_res, dome_res), -1, dtype=np.int32)
    dome_best_dist = np.full((dome_res, dome_res), np.inf, dtype=np.float32)

    for proj_idx in range(num_projectors):
        dome_uv = dome_uvs[proj_idx]
        ang_dist = angular_distances[proj_idx]

        valid = dome_uv[..., 0] >= 0

        # Convert UV to dome grid indices
        dome_col = (dome_uv[..., 0] * (dome_res - 1)).astype(np.int32)
        dome_row = (dome_uv[..., 1] * (dome_res - 1)).astype(np.int32)

        # Clamp to valid range
        dome_col = np.clip(dome_col, 0, dome_res - 1)
        dome_row = np.clip(dome_row, 0, dome_res - 1)

        # Vectorized ownership update
        valid_flat = valid.ravel()
        dome_row_flat = dome_row.ravel()[valid_flat].astype(np.int64)
        dome_col_flat = dome_col.ravel()[valid_flat].astype(np.int64)
        ang_dist_flat = ang_dist.ravel()[valid_flat].astype(np.float32)

        update_ownership(dome_row_flat, dome_col_flat, ang_dist_flat, proj_idx,
                         dome_ownership, dome_best_dist)

    # Phase 4: Mask out non-owned pixels in each lookup table
    print("Masking overlapping regions...")

    for proj_idx in range(num_projectors):
        lookup_table = lookup_tables[proj_idx]
        dome_uv = dome_uvs[proj_idx]

        valid = dome_uv[..., 0] >= 0
        dome_col = (dome_uv[..., 0] * (dome_res - 1)).astype(np.int32)
        dome_row = (dome_uv[..., 1] * (dome_res - 1)).astype(np.int32)
        dome_col = np.clip(dome_col, 0, dome_res - 1)
        dome_row = np.clip(dome_row, 0, dome_res - 1)

        # Check ownership
        owned = dome_ownership[dome_row, dome_col] == proj_idx

        # Mask out non-owned pixels
        mask = valid & owned
        lookup_table[~mask, 0] = -1.0
        lookup_table[~mask, 1] = -1.0

        # Re-normalize UV after masking
        valid_u = lookup_table[mask, 0]
        valid_v = lookup_table[mask, 1]
        if len(valid_u) > 0:
            u_min, u_max = valid_u.min(), valid_u.max()
            v_min, v_max = valid_v.min(), valid_v.max()
            u_range = u_max - u_min
            v_range = v_max - v_min
            if u_range > 1e-6:
                lookup_table[..., 0] = np.where(
                    mask, (lookup_table[..., 0] - u_min) / u_range, -1.0
                )
            if v_range > 1e-6:
                lookup_table[..., 1] = np.where(
                    mask, (lookup_table[..., 1] - v_min) / v_range, -1.0
                )

        # Save lookup table
        output_path = os.path.join(output_dir, f"projector_{proj_idx}_map.npy")
        np.save(output_path, lookup_table)

        # Statistics
        valid_before = np.sum(dome_uv[..., 0] >= 0)
        valid_after = np.sum(lookup_table[..., 0] >= 0)
        total_pixels = projector_width * projector_height
        removed = valid_before - valid_after

        print(f"  Projector {proj_idx}:")
        print(f"    Coverage: {valid_after}/{total_pixels} pixels ({100*valid_after/total_pixels:.1f}%)")
        print(f"    Overlap removed: {removed} pixels ({100*removed/valid_before:.1f}% of original)")
        print(f"    Saved: {output_path}")

    total_elapsed = time.perf_counter() - total_start
    print(f"\nTotal time: {total_elapsed:.2f}s")
    print(f"Done! Lookup tables saved to: {output_dir}")


if __name__ == "__main__":
    main()
