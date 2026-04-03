#!/usr/bin/env python3
"""Analyze NPY warp map to determine minimum texture resolution needed."""

import numpy as np
import sys

def analyze_warp(filename):
    warp = np.load(filename)
    print(f"Warp shape: {warp.shape}")

    rows, cols, channels = warp.shape

    u = warp[:, :, 0]
    v = warp[:, :, 1]

    valid = (u >= 0) & (v >= 0)
    valid_count = np.sum(valid)
    print(f"Valid pixels: {valid_count}/{rows*cols} ({100*valid_count/(rows*cols):.1f}%)")

    du_dx = np.abs(np.diff(u, axis=1))
    du_dy = np.abs(np.diff(u, axis=0))
    dv_dx = np.abs(np.diff(v, axis=1))
    dv_dy = np.abs(np.diff(v, axis=0))

    valid_h = valid[:, :-1] & valid[:, 1:]
    valid_v = valid[:-1, :] & valid[1:, :]

    stretch_h = np.sqrt(du_dx**2 + dv_dx**2)
    stretch_v = np.sqrt(du_dy**2 + dv_dy**2)

    min_rows = min(stretch_h.shape[0], stretch_v.shape[0])
    min_cols = min(stretch_h.shape[1], stretch_v.shape[1])
    stretch_max = np.maximum(stretch_h[:min_rows, :min_cols], stretch_v[:min_rows, :min_cols])
    valid_both = valid_h[:min_rows, :min_cols] & valid_v[:min_rows, :min_cols]
    stretch_valid = stretch_max[valid_both]

    if len(stretch_valid) == 0:
        print("No valid stretch data")
        return

    min_stretch = np.min(stretch_valid)
    p5_stretch = np.percentile(stretch_valid, 5)

    print(f"\nStretch (tex coords per output pixel):")
    print(f"  Min: {min_stretch:.6f}, Mean: {np.mean(stretch_valid):.6f}, Max: {np.max(stretch_valid):.6f}")

    print(f"\nMin texture res for 1:1: {1/min_stretch:.0f} (worst), {1/p5_stretch:.0f} (5th %ile)")

    print(f"\nTex pixels per output pixel:")
    for res in [1024, 2048, 4096]:
        eff = res * min_stretch
        print(f"  {res}: {eff:.2f} {'OK' if eff >= 1 else 'BLUR'}")

if __name__ == "__main__":
    filename = sys.argv[1] if len(sys.argv) > 1 else "/home/zeke/FlightGear/warp_maps/projector_0_map.npy"
    analyze_warp(filename)
