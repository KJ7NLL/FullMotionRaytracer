"""
Main entry point for the raytracer.

Renders the scene and launches the visualizer.
"""

import numpy as np
import time

from raytracer_fast import compute_projection
from visualizer import run_visualization
from configs import global_config

if __name__ == "__main__":
    print("Raytracer - Multi-bounce reflection simulation")
    print("=" * 50)

    print("\nComputing projection...")
    start = time.perf_counter()

    dome_image, mesh_face_colors = compute_projection()

    elapsed = time.perf_counter() - start
    print(f"\nRendered in {elapsed:.2f}s")

    # Prepare texture data
    dome_texture = (np.clip(dome_image, 0, 1) * 255).astype(np.uint8)

    # Empty mirror textures for compatibility
    mirror_textures = [np.zeros((64, 64, 3), dtype=np.uint8) for _ in global_config.projectors]

    # Run 3D visualization
    run_visualization(
        dome_texture,
        mirror_textures,
        mesh_face_colors=mesh_face_colors,
        debug_rays=True
    )
