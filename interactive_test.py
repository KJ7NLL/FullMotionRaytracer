"""Interactive testing with real-time tuning of scene parameters."""

import threading
import tkinter as tk
from configs import global_config
from raytracer_fast import compute_projection
from visualizer import run_visualization
from interactive_tuner import run_tuner
import numpy as np


# Shared state
rendering_lock = threading.Lock()
dome_texture = None
mesh_face_colors = None
needs_update = False


def update_rendering():
    """Re-run raytracer with current config."""
    global dome_texture, mesh_face_colors, needs_update

    print("Computing projection with updated parameters...")

    with rendering_lock:
        dome_img, mesh_colors = compute_projection()

        # Convert to uint8
        dome_texture = (np.clip(dome_img, 0, 1) * 255).astype(np.uint8)
        mesh_face_colors = mesh_colors
        needs_update = True

    print("Projection complete. Close and restart visualization to see changes.")
    print("(Auto-update during visualization not yet implemented)")


def main():
    print("Starting interactive tuner...")
    print("Adjust sliders and click 'Update Rendering' to see changes.")
    print()

    # Initial rendering
    update_rendering()

    # Start tuner in separate thread
    tuner_thread = threading.Thread(target=run_tuner, args=(update_rendering,), daemon=True)
    tuner_thread.start()

    # Wait a bit for tuner to initialize
    import time
    time.sleep(1)

    # Run visualization (blocking)
    print("Starting visualization...")
    print("Note: After adjusting sliders and updating, close this window and re-run to see changes.")

    with rendering_lock:
        run_visualization(dome_texture, [], mesh_face_colors=mesh_face_colors, debug_rays=True)


if __name__ == "__main__":
    main()
