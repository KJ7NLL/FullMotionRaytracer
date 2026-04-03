#!/usr/bin/env python3
"""
Convert .npy warp lookup tables to FlightGear screenwarp text format.

Screenwarp format:
screenwarp <version> <rows> <cols> <xsflip> <ysflip> <xdflip> <ydflip>
<xs> <ys> <xd> <yd> <i>
...

Where:
- xs, ys: source texture coordinates [0,1]
- xd, yd: display screen coordinates [0,1]
- i: intensity value [0,1]
"""

import numpy as np
import argparse
import os


def convert_npy_to_warp(npy_path, warp_path, grid_rows, grid_cols):
    """
    Convert dense .npy lookup table to sparse screenwarp grid format.

    Args:
        npy_path: Path to .npy file containing lookup table
        warp_path: Output .warp file path
        grid_rows: Number of rows in output grid
        grid_cols: Number of columns in output grid
    """
    lookup = np.load(npy_path)

    if lookup.ndim != 3 or lookup.shape[2] != 2:
        raise ValueError(f"Expected (height, width, 2), got {lookup.shape}")

    height, width = lookup.shape[:2]

    print(f"Input: {width}x{height}")
    print(f"Grid: {grid_cols}x{grid_rows}")

    valid_mask = (lookup[:, :, 0] >= 0) & (lookup[:, :, 1] >= 0)
    valid_count = np.sum(valid_mask)
    total = height * width
    print(f"Valid: {valid_count}/{total} ({100*valid_count/total:.1f}%)")

    version = 1
    xsflip = xdflip = 0
    ysflip = ydflip = 1

    with open(warp_path, 'w') as f:
        f.write(f"screenwarp {version} {grid_rows} {grid_cols} {xsflip} {ysflip} {xdflip} {ydflip}\n")

        for row_idx in range(grid_rows):
            for col_idx in range(grid_cols):
                xd = col_idx / (grid_cols - 1) if grid_cols > 1 else 0.5
                yd = row_idx / (grid_rows - 1) if grid_rows > 1 else 0.5

                v = int(row_idx * (height - 1) / (grid_rows - 1)) if grid_rows > 1 else 0
                u = int(col_idx * (width - 1) / (grid_cols - 1)) if grid_cols > 1 else 0

                xs = lookup[v, u, 0]
                ys = lookup[v, u, 1]

                if xs < 0 or ys < 0:
                    xs = np.clip(xs, 0.0, 1.0)
                    ys = np.clip(ys, 0.0, 1.0)
                    intensity = 0.0
                else:
                    intensity = 1.0

                f.write(f"{xs} {ys} {xd} {yd} {intensity}\n")

    print(f"Wrote: {warp_path}")


def main():
    parser = argparse.ArgumentParser(description="Convert .npy to screenwarp format")
    parser.add_argument("input", help="Input .npy file or directory")
    parser.add_argument("-o", "--output", help="Output file or directory")
    parser.add_argument("--rows", type=int, default=21, help="Grid rows (default: 21)")
    parser.add_argument("--cols", type=int, default=21, help="Grid cols (default: 21)")

    args = parser.parse_args()

    if os.path.isdir(args.input):
        npy_files = sorted([
            os.path.join(args.input, f)
            for f in os.listdir(args.input)
            if f.endswith('.npy')
        ])

        if not npy_files:
            print(f"No .npy files in {args.input}")
            return

        output_dir = args.output if args.output else args.input
        os.makedirs(output_dir, exist_ok=True)

        for npy_path in npy_files:
            basename = os.path.splitext(os.path.basename(npy_path))[0]
            warp_path = os.path.join(output_dir, f"{basename}.warp")
            print(f"\n{npy_path}")
            convert_npy_to_warp(npy_path, warp_path, args.rows, args.cols)

    else:
        if not args.input.endswith('.npy'):
            raise ValueError(f"Input must be .npy file: {args.input}")

        warp_path = args.output if args.output else args.input.replace('.npy', '.warp')
        convert_npy_to_warp(args.input, warp_path, args.rows, args.cols)

    print("\nDone")


if __name__ == "__main__":
    main()
