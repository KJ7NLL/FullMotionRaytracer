"""Interactive tuner for adjusting scene object positions and rotations."""

import tkinter as tk
from tkinter import ttk
import threading
from configs import global_config
from raytracer_fast import compute_projection
from models.scene_object import Plane


class ObjectTuner:
    def __init__(self, root, update_callback):
        self.root = root
        self.update_callback = update_callback
        self.sliders = {}

        # Get plane objects from config
        self.planes = [obj for obj in global_config.objects if isinstance(obj, Plane)]

        if not self.planes:
            ttk.Label(root, text="No plane objects found in scene").pack()
            return

        # Create notebook for tabs
        notebook = ttk.Notebook(root)
        notebook.pack(fill='both', expand=True, padx=10, pady=10)

        # Create tab for each plane
        for plane in self.planes:
            frame = ttk.Frame(notebook)
            notebook.add(frame, text=plane.name)
            self.create_plane_controls(frame, plane)

        # Add projector controls
        proj_frame = ttk.Frame(notebook)
        notebook.add(proj_frame, text="Projectors")
        self.create_projector_controls(proj_frame)

        # Update button
        update_btn = ttk.Button(root, text="Update Rendering", command=self.trigger_update)
        update_btn.pack(pady=10)

    def create_plane_controls(self, parent, plane):
        """Create sliders for a plane object."""
        # Position sliders
        pos_frame = ttk.LabelFrame(parent, text="Position", padding=10)
        pos_frame.pack(fill='x', padx=5, pady=5)

        self.create_slider(pos_frame, f"{plane.name}_pos_x", "X",
                          plane.position[0], -1.5, 1.5, 0.01,
                          lambda v: self.update_plane_pos(plane, 0, v))

        self.create_slider(pos_frame, f"{plane.name}_pos_y", "Y",
                          plane.position[1], -1.5, 1.5, 0.01,
                          lambda v: self.update_plane_pos(plane, 1, v))

        self.create_slider(pos_frame, f"{plane.name}_pos_z", "Z",
                          plane.position[2], -1.0, 1.0, 0.01,
                          lambda v: self.update_plane_pos(plane, 2, v))

        # Rotation sliders
        rot_frame = ttk.LabelFrame(parent, text="Rotation (degrees)", padding=10)
        rot_frame.pack(fill='x', padx=5, pady=5)

        self.create_slider(rot_frame, f"{plane.name}_rot_roll", "Roll",
                          plane.rotation[0], -180, 180, 1.0,
                          lambda v: self.update_plane_rot(plane, 0, v))

        self.create_slider(rot_frame, f"{plane.name}_rot_pitch", "Pitch",
                          plane.rotation[1], -90, 90, 1.0,
                          lambda v: self.update_plane_rot(plane, 1, v))

        self.create_slider(rot_frame, f"{plane.name}_rot_yaw", "Yaw",
                          plane.rotation[2], -180, 180, 1.0,
                          lambda v: self.update_plane_rot(plane, 2, v))

    def create_projector_controls(self, parent):
        """Create sliders for projector positions."""
        for idx, proj in enumerate(global_config.projectors):
            proj_frame = ttk.LabelFrame(parent, text=f"{proj.name}", padding=10)
            proj_frame.pack(fill='x', padx=5, pady=5)

            self.create_slider(proj_frame, f"proj{idx}_x", "X",
                              proj.position[0], -1.5, 1.5, 0.01,
                              lambda v, p=proj, i=0: self.update_proj_pos(p, i, v))

            self.create_slider(proj_frame, f"proj{idx}_y", "Y",
                              proj.position[1], -1.5, 1.5, 0.01,
                              lambda v, p=proj, i=1: self.update_proj_pos(p, i, v))

            self.create_slider(proj_frame, f"proj{idx}_z", "Z",
                              proj.position[2], -1.0, 1.0, 0.01,
                              lambda v, p=proj, i=2: self.update_proj_pos(p, i, v))

    def create_slider(self, parent, key, label, initial, min_val, max_val, resolution, callback):
        """Create a labeled slider."""
        frame = ttk.Frame(parent)
        frame.pack(fill='x', pady=2)

        label_widget = ttk.Label(frame, text=f"{label}:", width=8)
        label_widget.pack(side='left')

        value_label = ttk.Label(frame, text=f"{initial:.3f}", width=8)
        value_label.pack(side='right')

        slider = tk.Scale(frame, from_=min_val, to=max_val, resolution=resolution,
                         orient='horizontal', showvalue=False,
                         command=lambda v: self.on_slider_change(v, value_label, callback))
        slider.set(initial)
        slider.pack(side='left', fill='x', expand=True)

        self.sliders[key] = slider

    def on_slider_change(self, value, value_label, callback):
        """Handle slider value change."""
        float_val = float(value)
        value_label.config(text=f"{float_val:.3f}")
        callback(float_val)

    def update_plane_pos(self, plane, axis, value):
        """Update plane position."""
        plane.position[axis] = value
        plane._compute_axes()  # Recompute axes after position change

    def update_plane_rot(self, plane, axis, value):
        """Update plane rotation."""
        plane.rotation[axis] = value
        plane._compute_axes()  # Recompute axes after rotation change

    def update_proj_pos(self, proj, axis, value):
        """Update projector position."""
        proj.position[axis] = value
        if axis < 2:  # x or y changed, update orientation
            proj.compute_orientation()

    def trigger_update(self):
        """Trigger scene update."""
        if self.update_callback:
            self.update_callback()


def run_tuner(update_callback=None):
    """Run the interactive tuner in a separate thread."""
    root = tk.Tk()
    root.title("Scene Object Tuner")
    root.geometry("500x700")

    tuner = ObjectTuner(root, update_callback)
    root.mainloop()
