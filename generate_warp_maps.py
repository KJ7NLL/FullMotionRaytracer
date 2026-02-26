#!/usr/bin/env python3
"""
Generate pre-computed warp lookup tables for all projectors.

This script creates mapping files that transform rectilinear images
(captured from dome center with 120° FOV) into warped images suitable
for projection through spherical mirrors onto the dome.
"""

import numpy as np
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from configs import global_config
from image_warper import trace_backward_ray


def process_row(v, projector_width, projector, mirror, dome,
                camera_yaw_rad, camera_pitch_rad, camera_fov_horizontal_rad,
                camera_aspect, projector_height, viewer_position):
    """Process a single row of the lookup table."""
    row = np.zeros((projector_width, 2), dtype=np.float32)
    for u in range(projector_width):
        source_u, source_v = trace_backward_ray(
            u, v, projector, mirror, dome,
            camera_yaw_rad, camera_pitch_rad,
            camera_fov_horizontal_rad, camera_aspect,
            projector_width, projector_height,
            viewer_position
        )
        row[u, 0] = source_u
        row[u, 1] = source_v
    return v, row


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
    camera_aspect = 1/1 # square
    camera_pitch_deg = 0.0

    # Viewer position for off-center viewing correction
    viewer_position = config.viewer_position

    print("Generating warp lookup tables...")
    print(f"Projector resolution: {projector_width}x{projector_height}")
    print(f"Camera FOV: {camera_fov_horizontal_deg}°")
    print(f"Viewer position: {viewer_position}")
    print()

    num_threads = os.cpu_count() or 4

    for i, mirror_proj in enumerate(config.mirror_projs):
        projector = mirror_proj.projector
        mirror = mirror_proj.mirror
        dome = mirror_proj.dome

        # Camera yaw matches mirror azimuth
        camera_yaw_deg = mirror_proj.mirror_azimuth_deg

        print(f"Processing projector {i}...")
        print(f"  Mirror azimuth: {camera_yaw_deg}°")
        print(f"  Camera yaw: {camera_yaw_deg}°")
        print(f"  Using {num_threads} threads")

        total_pixels = projector_width * projector_height

        lookup_table = np.zeros((projector_height, projector_width, 2), dtype=np.float32)

        camera_yaw_rad = np.radians(camera_yaw_deg)
        camera_pitch_rad = np.radians(camera_pitch_deg)
        camera_fov_horizontal_rad = np.radians(camera_fov_horizontal_deg)

        # Process rows in parallel
        completed_rows = 0
        with ThreadPoolExecutor(max_workers=num_threads) as executor:
            futures = {
                executor.submit(
                    process_row, v, projector_width, projector, mirror, dome,
                    camera_yaw_rad, camera_pitch_rad, camera_fov_horizontal_rad,
                    camera_aspect, projector_height, viewer_position
                ): v for v in range(projector_height)
            }

            for future in as_completed(futures):
                v, row = future.result()
                lookup_table[v] = row
                completed_rows += 1

                if completed_rows % 10 == 0 or completed_rows == projector_height:
                    progress = (completed_rows / projector_height) * 100
                    print(f"\r  Progress: {progress:.1f}%", end="", flush=True)

        print(f"\r  Progress: 100.0%")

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

    print("Done! Lookup tables saved to:", output_dir)
    print()
    print("Usage:")
    print("  1. Generate 3 rectilinear images with 120° FOV at yaw 0°, 120°, 240°")
    print("  2. Load warp maps and apply to corresponding images")
    print("  3. Send warped images to projectors")


if __name__ == "__main__":
    main()
