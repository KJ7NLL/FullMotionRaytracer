#!/usr/bin/env python3
"""
Generate pre-computed warp lookup tables for all projectors.

This script creates mapping files that transform rectilinear images
(captured from dome center with 120° FOV) into warped images suitable
for projection through spherical mirrors onto the dome.

Uses vectorized numpy operations for fast computation.
"""

import numpy as np
import os
import time
from configs import global_config
from image_warper_fast import generate_warp_lookup_table_vectorized


def main():
    """Generate warp lookup tables for all three projectors."""
    config = global_config

    # Output directory for lookup tables
    output_dir = "warp_maps"
    os.makedirs(output_dir, exist_ok=True)

    # Projector output resolution
    projector_height = 1080
    projector_width = int(projector_height * (16/9))  # 16/9 aspect ratio

    # Rectilinear camera parameters
    camera_fov_horizontal_deg = 120.0
    camera_aspect = 1/1  # square
    camera_pitch_deg = 0.0

    # Viewer position for off-center viewing correction
    viewer_position = config.viewer_position

    print("Generating warp lookup tables (vectorized)...")
    print(f"Projector resolution: {projector_width}x{projector_height}")
    print(f"Camera FOV: {camera_fov_horizontal_deg}°")
    print(f"Viewer position: {viewer_position}")
    print()

    total_start = time.perf_counter()

    for i, mirror_proj in enumerate(config.mirror_projs):
        projector = mirror_proj.projector
        mirror = mirror_proj.mirror
        dome = mirror_proj.dome

        # Camera yaw matches mirror azimuth
        camera_yaw_deg = mirror_proj.mirror_azimuth_deg

        print(f"Processing projector {i}...")
        print(f"  Mirror azimuth: {camera_yaw_deg}°")
        print(f"  Camera yaw: {camera_yaw_deg}°")

        start_time = time.perf_counter()

        lookup_table = generate_warp_lookup_table_vectorized(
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

        # Save lookup table
        output_path = os.path.join(output_dir, f"projector_{i}_map.npy")
        np.save(output_path, lookup_table)
        print(f"  Saved: {output_path}")

        # Calculate coverage statistics
        valid_pixels = np.sum(lookup_table[:, :, 0] >= 0)
        total_pixels = projector_width * projector_height
        coverage_percent = (valid_pixels / total_pixels) * 100
        print(f"  Coverage: {coverage_percent:.1f}% ({valid_pixels}/{total_pixels} pixels)")
        print()

    total_elapsed = time.perf_counter() - total_start
    print(f"Total time: {total_elapsed:.2f}s")
    print(f"Done! Lookup tables saved to: {output_dir}")
    print()
    print("Usage:")
    print("  1. Generate 3 rectilinear images with 120° FOV at yaw 0°, 120°, 240°")
    print("  2. Load warp maps and apply to corresponding images")
    print("  3. Send warped images to projectors")


if __name__ == "__main__":
    main()
