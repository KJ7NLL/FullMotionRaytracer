#!/usr/bin/env python3
"""
Visualize warp map lookup tables as images.

Creates visual representations of .npy warp maps to show the distortion.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import os
import sys


def create_grid_pattern(width, height, grid_size=64):
    """
    Create a grid pattern for visualization.

    Args:
        width: Image width
        height: Image height
        grid_size: Size of grid cells in pixels

    Returns:
        RGB image with grid pattern
    """
    img = np.ones((height, width, 3), dtype=np.float32) * 0.2

    for y in range(0, height, grid_size):
        img[y:y+2, :] = [1.0, 1.0, 1.0]

    for x in range(0, width, grid_size):
        img[:, x:x+2] = [1.0, 1.0, 1.0]

    return img


def apply_warp(source_image, lookup_table):
    """
    Apply warp lookup table to source image.

    Args:
        source_image: Source image (H, W, 3)
        lookup_table: Warp map (H_out, W_out, 2) with UV coordinates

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


def visualize_warp_map(warp_map_path, output_path):
    """
    Visualize a single warp map file.

    Creates three visualizations:
    1. UV coordinates as colors
    2. Coverage map
    3. Grid pattern warped

    Args:
        warp_map_path: Path to .npy warp map file
        output_path: Path to save visualization PNG
    """
    print(f"Loading {warp_map_path}...")
    lookup_table = np.load(warp_map_path)

    height, width = lookup_table.shape[:2]
    print(f"  Resolution: {width}x{height}")

    valid_mask = lookup_table[..., 0] >= 0
    valid_pixels = np.sum(valid_mask)
    total_pixels = width * height
    coverage = 100.0 * valid_pixels / total_pixels
    print(f"  Coverage: {valid_pixels}/{total_pixels} ({coverage:.1f}%)")

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # 1. UV as RGB
    uv_vis = np.zeros((height, width, 3), dtype=np.float32)
    uv_vis[..., 0] = np.where(valid_mask, lookup_table[..., 0], 0.0)
    uv_vis[..., 1] = np.where(valid_mask, lookup_table[..., 1], 0.0)
    uv_vis[..., 2] = valid_mask.astype(np.float32) * 0.3

    axes[0, 0].imshow(uv_vis)
    axes[0, 0].set_title('UV Coordinates as RGB\n(Red=U, Green=V, Blue=Valid)')
    axes[0, 0].axis('off')

    # 2. Coverage map
    coverage_vis = np.zeros((height, width, 3), dtype=np.float32)
    coverage_vis[valid_mask] = [0.0, 1.0, 0.0]
    coverage_vis[~valid_mask] = [0.2, 0.0, 0.0]

    axes[0, 1].imshow(coverage_vis)
    axes[0, 1].set_title(f'Coverage Map\n({coverage:.1f}% valid pixels)')
    axes[0, 1].axis('off')

    # 3. Grid pattern warped
    grid = create_grid_pattern(width, height, grid_size=width // 20)
    warped_grid = apply_warp(grid, lookup_table)

    axes[1, 0].imshow(warped_grid)
    axes[1, 0].set_title('Warped Grid Pattern')
    axes[1, 0].axis('off')

    # 4. U and V separately
    u_vis = np.zeros((height, width, 3), dtype=np.float32)
    u_vis[..., 0] = np.where(valid_mask, lookup_table[..., 0], 0.0)

    v_vis = np.zeros((height, width, 3), dtype=np.float32)
    v_vis[..., 1] = np.where(valid_mask, lookup_table[..., 1], 0.0)

    combined = u_vis + v_vis
    axes[1, 1].imshow(combined)
    axes[1, 1].set_title('U (Red) + V (Green) Separate')
    axes[1, 1].axis('off')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"  Saved: {output_path}")


def main():
    """Visualize all warp maps in the warp_maps directory."""
    warp_dir = 'warp_maps'

    if len(sys.argv) > 1:
        warp_dir = sys.argv[1]

    if not os.path.exists(warp_dir):
        print(f"Error: Directory '{warp_dir}' not found")
        return

    output_dir = os.path.join(warp_dir, 'visualizations')
    os.makedirs(output_dir, exist_ok=True)

    print(f"Visualizing warp maps from: {warp_dir}")
    print(f"Output directory: {output_dir}\n")

    npy_files = sorted([f for f in os.listdir(warp_dir) if f.endswith('.npy')])

    if len(npy_files) == 0:
        print(f"No .npy files found in {warp_dir}")
        return

    for npy_file in npy_files:
        warp_map_path = os.path.join(warp_dir, npy_file)
        base_name = os.path.splitext(npy_file)[0]
        output_path = os.path.join(output_dir, f"{base_name}_viz.png")

        visualize_warp_map(warp_map_path, output_path)
        print()

    print(f"Done! Visualizations saved to: {output_dir}/")


if __name__ == "__main__":
    main()
