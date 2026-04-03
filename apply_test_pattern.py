#!/usr/bin/env python3
"""
Apply warp maps to test pattern and save to warped_output.

Generates warped test patterns for each projector to verify warp correctness.
"""

import numpy as np
import matplotlib.pyplot as plt
import os


def create_test_pattern(width, height):
    """
    Create test pattern with grid and color gradient.

    Args:
        width: Image width
        height: Image height

    Returns:
        RGB image array
    """
    img = np.zeros((height, width, 3), dtype=np.float32)

    for y in range(height):
        for x in range(width):
            u = x / width
            v = y / height

            img[y, x, 0] = u
            img[y, x, 1] = v
            img[y, x, 2] = 0.5

    grid_size = width // 10
    for y in range(0, height, grid_size):
        img[y:min(y+4, height), :] = [1.0, 1.0, 1.0]

    for x in range(0, width, grid_size):
        img[:, x:min(x+4, width)] = [1.0, 1.0, 1.0]

    center_y, center_x = height // 2, width // 2
    radius = min(width, height) // 20

    for y in range(max(0, center_y - radius), min(height, center_y + radius)):
        for x in range(max(0, center_x - radius), min(width, center_x + radius)):
            if (x - center_x)**2 + (y - center_y)**2 < radius**2:
                img[y, x] = [1.0, 0.0, 0.0]

    return img


def apply_warp(source_image, lookup_table):
    """
    Apply warp lookup table to source image.

    Args:
        source_image: Source image (H, W, 3)
        lookup_table: Warp map (H_out, W_out, 2)

    Returns:
        Warped image (H_out, W_out, 3)
    """
    source_height, source_width = source_image.shape[:2]
    out_height, out_width = lookup_table.shape[:2]

    warped = np.zeros((out_height, out_width, 3), dtype=np.float32)
    valid_mask = lookup_table[..., 0] >= 0

    u_coords = lookup_table[..., 0] * (source_width - 1)
    v_coords = lookup_table[..., 1] * (source_height - 1)

    u_floor = np.floor(u_coords).astype(np.int32)
    v_floor = np.floor(v_coords).astype(np.int32)
    u_frac = u_coords - u_floor
    v_frac = v_coords - v_floor

    u0 = np.clip(u_floor, 0, source_width - 1)
    u1 = np.clip(u_floor + 1, 0, source_width - 1)
    v0 = np.clip(v_floor, 0, source_height - 1)
    v1 = np.clip(v_floor + 1, 0, source_height - 1)

    color_00 = source_image[v0, u0]
    color_10 = source_image[v0, u1]
    color_01 = source_image[v1, u0]
    color_11 = source_image[v1, u1]

    u_frac_3d = u_frac[..., np.newaxis]
    v_frac_3d = v_frac[..., np.newaxis]

    color_top = (1 - u_frac_3d) * color_00 + u_frac_3d * color_10
    color_bottom = (1 - u_frac_3d) * color_01 + u_frac_3d * color_11
    final_color = (1 - v_frac_3d) * color_top + v_frac_3d * color_bottom

    warped = np.where(valid_mask[..., np.newaxis], final_color, 0.0)

    return warped


def main():
    """Apply test pattern to all warp maps and save to warped_output."""
    warp_dir = 'warp_maps'
    output_dir = 'warped_output'

    os.makedirs(output_dir, exist_ok=True)

    print("Applying test pattern to warp maps...")

    npy_files = sorted([f for f in os.listdir(warp_dir) if f.endswith('_map.npy')])

    if len(npy_files) == 0:
        print(f"No warp map files found in {warp_dir}")
        return

    test_pattern = create_test_pattern(1024, 1024)
    print(f"Created test pattern: 1024x1024")
    print()

    for idx, npy_file in enumerate(npy_files):
        warp_map_path = os.path.join(warp_dir, npy_file)
        print(f"Processing {npy_file}...")

        lookup_table = np.load(warp_map_path)
        out_height, out_width = lookup_table.shape[:2]

        valid_pixels = np.sum(lookup_table[..., 0] >= 0)
        total_pixels = out_width * out_height
        coverage = 100.0 * valid_pixels / total_pixels

        print(f"  Output: {out_width}x{out_height}")
        print(f"  Coverage: {coverage:.1f}%")

        warped = apply_warp(test_pattern, lookup_table)

        output_path = os.path.join(output_dir, f"warped_projector_{idx}.png")
        plt.imsave(output_path, warped, vmin=0, vmax=1)

        print(f"  Saved: {output_path}")
        print()

    print(f"Done! Warped images saved to: {output_dir}/")


if __name__ == "__main__":
    main()
