#!/usr/bin/env python3
"""
Apply pre-computed warp maps to rectilinear images.

This script loads lookup tables and warps rectilinear source images
into projector-ready images.
"""

import numpy as np
import argparse
import os
import matplotlib.image as mpimg
from matplotlib import pyplot as plt


def sample_bilinear(image, u, v):
    """
    Sample image at floating-point coordinates (u, v) using bilinear interpolation.

    Args:
        image: numpy array of shape (height, width, channels)
        u: horizontal coordinate [0, width-1]
        v: vertical coordinate [0, height-1]

    Returns:
        interpolated color value
    """
    height, width = image.shape[:2]

    u_floor = int(np.floor(u))
    v_floor = int(np.floor(v))
    u_frac = u - u_floor
    v_frac = v - v_floor

    u0 = np.clip(u_floor, 0, width - 1)
    u1 = np.clip(u_floor + 1, 0, width - 1)
    v0 = np.clip(v_floor, 0, height - 1)
    v1 = np.clip(v_floor + 1, 0, height - 1)

    color_00 = image[v0, u0]
    color_10 = image[v0, u1]
    color_01 = image[v1, u0]
    color_11 = image[v1, u1]

    color_top = (1 - u_frac) * color_00 + u_frac * color_10
    color_bottom = (1 - u_frac) * color_01 + u_frac * color_11
    final_color = (1 - v_frac) * color_top + v_frac * color_bottom

    return final_color


def apply_warp_fast(source_image, lookup_table):
    """
    Apply warp using vectorized operations for better performance.

    Args:
        source_image: numpy array of shape (height, width, 3)
        lookup_table: numpy array of shape (out_height, out_width, 2)

    Returns:
        warped_image: numpy array of shape (out_height, out_width, 3)
    """
    source_height, source_width = source_image.shape[:2]
    out_height, out_width = lookup_table.shape[:2]

    # Extract u and v lookup coordinates
    source_u_norm = lookup_table[:, :, 0]
    source_v_norm = lookup_table[:, :, 1]

    # Create mask for valid pixels
    valid_mask = source_u_norm >= 0

    # Convert normalized coordinates to pixel coordinates
    source_u = source_u_norm * (source_width - 1)
    source_v = source_v_norm * (source_height - 1)

    # Initialize output
    warped_image = np.zeros((out_height, out_width, 3), dtype=source_image.dtype)

    # Bilinear interpolation
    u_floor = np.floor(source_u).astype(int)
    v_floor = np.floor(source_v).astype(int)
    u_frac = source_u - u_floor
    v_frac = source_v - v_floor

    # Clamp to bounds
    u0 = np.clip(u_floor, 0, source_width - 1)
    u1 = np.clip(u_floor + 1, 0, source_width - 1)
    v0 = np.clip(v_floor, 0, source_height - 1)
    v1 = np.clip(v_floor + 1, 0, source_height - 1)

    # Sample corners
    color_00 = source_image[v0, u0]
    color_10 = source_image[v0, u1]
    color_01 = source_image[v1, u0]
    color_11 = source_image[v1, u1]

    # Interpolate
    u_frac = u_frac[:, :, np.newaxis]
    v_frac = v_frac[:, :, np.newaxis]

    color_top = (1 - u_frac) * color_00 + u_frac * color_10
    color_bottom = (1 - u_frac) * color_01 + u_frac * color_11
    final_color = (1 - v_frac) * color_top + v_frac * color_bottom

    # Apply valid mask
    warped_image[valid_mask] = final_color[valid_mask]

    return warped_image


def main():
    parser = argparse.ArgumentParser(
        description="Apply warp maps to rectilinear images"
    )
    parser.add_argument(
        "--source",
        nargs=3,
        required=True,
        help="Three source rectilinear images (yaw 0°, 120°, 240°)"
    )
    parser.add_argument(
        "--maps",
        default="warp_maps",
        help="Directory containing warp maps (default: warp_maps)"
    )
    parser.add_argument(
        "--output",
        default="warped_output",
        help="Output directory for warped images (default: warped_output)"
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Display warped images"
    )

    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    print("Loading warp maps and applying to source images...")
    print()

    for i in range(3):
        source_path = args.source[i]
        map_path = os.path.join(args.maps, f"projector_{i}_map.npy")

        print(f"Projector {i}:")
        print(f"  Source: {source_path}")
        print(f"  Map: {map_path}")

        # Load source image
        if not os.path.exists(source_path):
            print(f"  ERROR: Source image not found!")
            continue

        source_image = mpimg.imread(source_path)
        if source_image.ndim == 2:
            source_image = np.stack([source_image, source_image, source_image], axis=-1)
        elif source_image.shape[2] == 4:
            source_image = source_image[:, :, :3]
        print(f"  Source resolution: {source_image.shape[1]}x{source_image.shape[0]}")

        # Load warp map
        if not os.path.exists(map_path):
            print(f"  ERROR: Warp map not found! Run generate_warp_maps.py first.")
            continue

        lookup_table = np.load(map_path)
        out_height, out_width = lookup_table.shape[:2]
        print(f"  Output resolution: {out_width}x{out_height}")

        # Apply warp
        warped_image = apply_warp_fast(source_image, lookup_table)

        # Save output
        output_path = os.path.join(args.output, f"warped_projector_{i}.png")
        plt.imsave(output_path, np.clip(warped_image, 0, 1))
        print(f"  Saved: {output_path}")
        print()

    print("Done!")

    if args.visualize:
        print("Displaying warped images...")
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        for i in range(3):
            output_path = os.path.join(args.output, f"warped_projector_{i}.png")
            if os.path.exists(output_path):
                img = mpimg.imread(output_path)
                axes[i].imshow(img)
                axes[i].set_title(f"Projector {i} (azimuth {i*120}°)")
                axes[i].axis("off")
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    main()
