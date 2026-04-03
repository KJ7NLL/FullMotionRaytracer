#!/usr/bin/env python3
"""
Main entry point for the raytracer.

Supports two modes:
    --tuning : Interactive mode with sliders for real-time parameter adjustment
    --final  : High-resolution final render (default)

Usage:
    python "Immersive test.py" --tuning
    python "Immersive test.py" --final
    python "Immersive test.py"
"""

import sys
import argparse
import numpy as np
import time
import threading
import tkinter as tk
from tkinter import ttk
from tkinter import messagebox
import yaml

from raytracer_fast import compute_projection
from visualizer import run_visualization
from configs import global_config
from models.scene_object import Plane, Sphere, Mesh


# Tuning mode state
tuning_state = {
    'last_config_hash': None,
    'texture_needs_update': False,
    'current_dome_texture': None,
    'saved_state': {}
}


def initialize_scene_objects():
    """
    Initialize all scene objects with consistent orientation calculation.

    Derives azimuth/distance from position and computes orientation
    using the standard angle-based system for planes and projectors.
    """
    # Reload config to get correct normal/orientation values before they were overwritten by __post_init__
    with open('config.yaml', 'r') as f:
        config_dict = yaml.safe_load(f)

    # Initialize planes
    for plane in global_config.objects:
        if not isinstance(plane, Plane):
            continue

        # Reload position and normal from config (they may have been overwritten by __post_init__)
        for obj_cfg in config_dict.get('objects', []):
            if obj_cfg.get('name') == plane.name:
                if 'position' in obj_cfg:
                    plane.position = np.array(obj_cfg['position'], dtype=np.float64)
                if 'normal' in obj_cfg:
                    plane.normal = np.array(obj_cfg['normal'], dtype=np.float64)
                    plane.normal = plane.normal / np.linalg.norm(plane.normal)
                break

        # Derive position parameters
        if not hasattr(plane, 'azimuth') or not hasattr(plane, 'distance'):
            plane.distance = np.sqrt(plane.position[0]**2 + plane.position[1]**2)
            plane.azimuth = np.degrees(np.arctan2(plane.position[1], plane.position[0]))

        # Derive orientation angles from normal vector
        if not hasattr(plane, 'local_pitch'):
            normal = plane.normal / np.linalg.norm(plane.normal)

            plane.local_pitch = np.degrees(np.arcsin(np.clip(normal[2], -1.0, 1.0)))

            azimuth_rad = np.radians(plane.azimuth)
            radial_inward = np.array([-np.cos(azimuth_rad), -np.sin(azimuth_rad)])

            if abs(np.cos(np.radians(plane.local_pitch))) > 0.01:
                normal_xy = normal[0:2] / np.cos(np.radians(plane.local_pitch))
                normal_xy = normal_xy / (np.linalg.norm(normal_xy) + 1e-10)

                dot = np.clip(np.dot(radial_inward, normal_xy), -1.0, 1.0)
                cross_z = radial_inward[0] * normal_xy[1] - radial_inward[1] * normal_xy[0]
                plane.local_yaw = np.degrees(np.arctan2(cross_z, dot))
            else:
                plane.local_yaw = 0.0

            plane.local_roll = 0.0

        # Compute orientation from angles (to set u_axis and v_axis)
        update_plane_orientation(plane)

    # Initialize projectors
    for proj in global_config.projectors:
        # Reload position and orientation from config
        for proj_cfg in config_dict.get('projectors', []):
            if proj_cfg.get('name') == proj.name:
                if 'position' in proj_cfg:
                    proj.position = np.array(proj_cfg['position'], dtype=np.float64)
                if 'orientation' in proj_cfg:
                    proj.orientation = np.array(proj_cfg['orientation'], dtype=np.float64)
                    proj.orientation = proj.orientation / np.linalg.norm(proj.orientation)
                break

        # Derive position parameters
        if not hasattr(proj, 'azimuth') or not hasattr(proj, 'distance'):
            proj.distance = np.sqrt(proj.position[0]**2 + proj.position[1]**2)
            proj.azimuth = np.degrees(np.arctan2(proj.position[1], proj.position[0]))

        # Initialize orientation angles from existing orientation vector
        if not hasattr(proj, 'pitch'):
            orientation = proj.orientation / np.linalg.norm(proj.orientation)

            proj.pitch = np.degrees(np.arcsin(np.clip(orientation[2], -1.0, 1.0)))

            azimuth_rad = np.radians(proj.azimuth)
            radial_inward = np.array([-np.cos(azimuth_rad), -np.sin(azimuth_rad)])

            if abs(np.cos(np.radians(proj.pitch))) > 0.01:
                orientation_xy = orientation[0:2] / np.cos(np.radians(proj.pitch))
                orientation_xy = orientation_xy / (np.linalg.norm(orientation_xy) + 1e-10)

                dot = np.clip(np.dot(radial_inward, orientation_xy), -1.0, 1.0)
                cross_z = radial_inward[0] * orientation_xy[1] - radial_inward[1] * orientation_xy[0]
                proj.local_yaw = np.degrees(np.arctan2(cross_z, dot))
            else:
                proj.local_yaw = 0.0

            proj.roll = 0.0

        # Compute orientation from angles
        if not hasattr(proj, 'u_axis') or not hasattr(proj, 'v_axis'):
            update_proj_orientation(proj)

    # Initialize spheres
    for sphere in global_config.objects:
        if not isinstance(sphere, Sphere) or sphere.inside:
            continue

        # Reload position from config
        for obj_cfg in config_dict.get('objects', []):
            if obj_cfg.get('name') == sphere.name:
                if 'position' in obj_cfg:
                    sphere.position = np.array(obj_cfg['position'], dtype=np.float64)
                if 'radius' in obj_cfg:
                    sphere.radius = float(obj_cfg['radius'])
                break

        if not hasattr(sphere, 'azimuth') or not hasattr(sphere, 'distance'):
            sphere.distance = np.sqrt(sphere.position[0]**2 + sphere.position[1]**2)
            sphere.azimuth = np.degrees(np.arctan2(sphere.position[1], sphere.position[0]))


def get_config_hash():
    """Get hash of current config for change detection."""
    import hashlib
    h = hashlib.md5()

    for obj in global_config.objects:
        if isinstance(obj, Plane):
            h.update(obj.position.tobytes())
            h.update(obj.normal.tobytes())
            if hasattr(obj, 'u_axis'):
                h.update(obj.u_axis.tobytes())
            if hasattr(obj, 'v_axis'):
                h.update(obj.v_axis.tobytes())
        elif isinstance(obj, Sphere) and not obj.inside:
            h.update(obj.position.tobytes())
            h.update(np.array([obj.radius]).tobytes())

    for proj in global_config.projectors:
        h.update(proj.position.tobytes())
        h.update(proj.orientation.tobytes())
        if hasattr(proj, 'u_axis'):
            h.update(proj.u_axis.tobytes())
        if hasattr(proj, 'v_axis'):
            h.update(proj.v_axis.tobytes())

    return h.hexdigest()


def recompute_scene():
    """Recompute raytracing with current config (low resolution for tuning)."""
    import visualizer
    visualizer.invalidate_ray_cache()
    print("Recomputing scene...")

    # Save original resolution
    orig_width = global_config.sampling['dome_img_width']
    orig_height = global_config.sampling['dome_img_height']
    orig_proj_u = global_config.sampling['projector_rays_u_samples']
    orig_proj_v = global_config.sampling['projector_rays_v_samples']

    # Use low resolution for fast interactive updates
    global_config.sampling['dome_img_width'] = 256
    global_config.sampling['dome_img_height'] = 256
    global_config.sampling['projector_rays_u_samples'] = 128
    global_config.sampling['projector_rays_v_samples'] = 128

    try:
        dome_img, _ = compute_projection()

        if dome_img is not None:
            tuning_state['current_dome_texture'] = (np.clip(dome_img, 0, 1) * 255).astype(np.uint8)

            if not tuning_state['current_dome_texture'].flags['C_CONTIGUOUS']:
                tuning_state['current_dome_texture'] = np.ascontiguousarray(tuning_state['current_dome_texture'])

            tuning_state['texture_needs_update'] = True
            print(f"Scene recomputed: {tuning_state['current_dome_texture'].shape}")
        else:
            print("ERROR: compute_projection returned None")

    except Exception as e:
        print(f"ERROR during recomputation: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # Restore original resolution
        global_config.sampling['dome_img_width'] = orig_width
        global_config.sampling['dome_img_height'] = orig_height
        global_config.sampling['projector_rays_u_samples'] = orig_proj_u
        global_config.sampling['projector_rays_v_samples'] = orig_proj_v


def timer_callback(value):
    """GLUT timer callback - check for config changes periodically."""
    from OpenGL.GL import glBindTexture, glTexImage2D, GL_TEXTURE_2D, GL_RGB, GL_UNSIGNED_BYTE
    from OpenGL.GLUT import glutPostRedisplay, glutTimerFunc
    import visualizer

    current_hash = get_config_hash()
    if current_hash != tuning_state['last_config_hash']:
        tuning_state['last_config_hash'] = current_hash
        recompute_scene()

    if tuning_state['texture_needs_update'] and tuning_state['current_dome_texture'] is not None:
        glBindTexture(GL_TEXTURE_2D, visualizer.texture_id)
        h, w = tuning_state['current_dome_texture'].shape[:2]
        dome_texture_flipped = np.ascontiguousarray(tuning_state['current_dome_texture'][::-1])
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, w, h, 0, GL_RGB, GL_UNSIGNED_BYTE, dome_texture_flipped)
        tuning_state['texture_needs_update'] = False
        glutPostRedisplay()

    # Reschedule timer (200ms interval)
    glutTimerFunc(200, timer_callback, 0)


def create_slider_with_entry(parent, label_text, initial_value, from_val, to_val, resolution,
                             update_callback, obj, format_str=".1f", width=8):
    """Create a slider with accompanying entry field."""
    slider_frame = ttk.Frame(parent)
    slider_frame.pack(fill='x', pady=2)

    ttk.Label(slider_frame, text=label_text, width=8).pack(side='left')

    entry = ttk.Entry(slider_frame, width=width)
    entry.insert(0, f"{initial_value:{format_str}}")
    entry.pack(side='right')

    slider = tk.Scale(slider_frame, from_=from_val, to=to_val, resolution=resolution,
                     orient='horizontal', showvalue=False)
    slider.set(initial_value)
    slider.pack(side='left', fill='x', expand=True)

    def on_slider_change(value):
        entry.delete(0, tk.END)
        entry.insert(0, f"{float(value):{format_str}}")
        update_callback(obj, value)

    def on_entry_change(event):
        try:
            value = float(entry.get())
            if from_val <= value <= to_val:
                slider.set(value)
                update_callback(obj, value)
        except ValueError:
            pass

    slider.config(command=on_slider_change)
    entry.bind('<Return>', on_entry_change)
    entry.bind('<KP_Enter>', on_entry_change)
    entry.bind('<FocusOut>', on_entry_change)

    return slider, entry


def rotate_around_axis(vector, axis, angle_deg):
    """Rotate a vector around an axis using Rodrigues' rotation formula."""
    angle_rad = np.radians(angle_deg)
    axis = axis / np.linalg.norm(axis)
    cos_a = np.cos(angle_rad)
    sin_a = np.sin(angle_rad)

    rotated = (vector * cos_a +
               np.cross(axis, vector) * sin_a +
               axis * np.dot(axis, vector) * (1 - cos_a))
    return rotated


def update_plane_azimuth(plane, value):
    """Update plane azimuthal angle around origin."""
    plane.azimuth = float(value)
    azimuth_rad = np.radians(plane.azimuth)
    plane.position[0] = plane.distance * np.cos(azimuth_rad)
    plane.position[1] = plane.distance * np.sin(azimuth_rad)
    update_plane_orientation(plane)


def update_plane_distance(plane, value):
    """Update plane radial distance from origin."""
    plane.distance = float(value)
    azimuth_rad = np.radians(plane.azimuth)
    plane.position[0] = plane.distance * np.cos(azimuth_rad)
    plane.position[1] = plane.distance * np.sin(azimuth_rad)
    update_plane_orientation(plane)


def update_plane_z(plane, value):
    """Update plane Z position."""
    plane.position[2] = float(value)


def update_plane_pitch(plane, value):
    """Update plane pitch angle."""
    plane.local_pitch = float(value)
    update_plane_orientation(plane)


def update_plane_yaw(plane, value):
    """Update plane local yaw angle."""
    plane.local_yaw = float(value)
    update_plane_orientation(plane)


def update_plane_roll(plane, value):
    """Update plane roll angle."""
    plane.local_roll = float(value)
    update_plane_orientation(plane)


def update_plane_orientation(plane):
    """Compute plane normal and axes from pitch, yaw, and roll."""
    azimuth_rad = np.radians(plane.azimuth)
    pitch_rad = np.radians(plane.local_pitch)
    local_yaw_rad = np.radians(plane.local_yaw)

    radial_inward = np.array([-np.cos(azimuth_rad), -np.sin(azimuth_rad), 0.0])

    yaw_rotated_x = radial_inward[0] * np.cos(local_yaw_rad) - radial_inward[1] * np.sin(local_yaw_rad)
    yaw_rotated_y = radial_inward[0] * np.sin(local_yaw_rad) + radial_inward[1] * np.cos(local_yaw_rad)
    yaw_rotated = np.array([yaw_rotated_x, yaw_rotated_y, 0.0])
    yaw_rotated = yaw_rotated / np.linalg.norm(yaw_rotated)

    plane.normal = np.array([
        yaw_rotated[0] * np.cos(pitch_rad),
        yaw_rotated[1] * np.cos(pitch_rad),
        np.sin(pitch_rad)
    ])
    plane.normal = plane.normal / np.linalg.norm(plane.normal)

    world_up = np.array([0, 0, 1])
    plane.u_axis = np.cross(world_up, plane.normal)
    if np.linalg.norm(plane.u_axis) < 0.001:
        plane.u_axis = np.array([1, 0, 0])
    else:
        plane.u_axis = plane.u_axis / np.linalg.norm(plane.u_axis)

    plane.v_axis = np.cross(plane.normal, plane.u_axis)
    plane.v_axis = plane.v_axis / np.linalg.norm(plane.v_axis)

    if abs(plane.local_roll) > 0.01:
        plane.u_axis = rotate_around_axis(plane.u_axis, plane.normal, plane.local_roll)
        plane.v_axis = rotate_around_axis(plane.v_axis, plane.normal, plane.local_roll)


def update_sphere_azimuth(sphere, value):
    """Update sphere azimuthal angle around origin."""
    sphere.azimuth = float(value)
    azimuth_rad = np.radians(sphere.azimuth)
    sphere.position[0] = sphere.distance * np.cos(azimuth_rad)
    sphere.position[1] = sphere.distance * np.sin(azimuth_rad)


def update_sphere_distance(sphere, value):
    """Update sphere radial distance from origin."""
    sphere.distance = float(value)
    azimuth_rad = np.radians(sphere.azimuth)
    sphere.position[0] = sphere.distance * np.cos(azimuth_rad)
    sphere.position[1] = sphere.distance * np.sin(azimuth_rad)


def update_sphere_z(sphere, value):
    """Update sphere Z position."""
    sphere.position[2] = float(value)


def update_sphere_radius(sphere, value):
    """Update sphere radius."""
    sphere.radius = float(value)


def update_proj_azimuth(proj, value):
    """Update projector azimuthal angle around origin."""
    proj.azimuth = float(value)
    azimuth_rad = np.radians(proj.azimuth)
    proj.position[0] = proj.distance * np.cos(azimuth_rad)
    proj.position[1] = proj.distance * np.sin(azimuth_rad)
    update_proj_orientation(proj)


def update_proj_distance(proj, value):
    """Update projector radial distance from origin."""
    proj.distance = float(value)
    azimuth_rad = np.radians(proj.azimuth)
    proj.position[0] = proj.distance * np.cos(azimuth_rad)
    proj.position[1] = proj.distance * np.sin(azimuth_rad)
    update_proj_orientation(proj)


def update_proj_z(proj, value):
    """Update projector Z position."""
    proj.position[2] = float(value)


def update_proj_pitch(proj, value):
    """Update projector pitch angle."""
    proj.pitch = float(value)
    update_proj_orientation(proj)


def update_proj_local_yaw(proj, value):
    """Update projector local yaw angle."""
    proj.local_yaw = float(value)
    update_proj_orientation(proj)


def update_proj_roll(proj, value):
    """Update projector roll angle."""
    proj.roll = float(value)
    update_proj_orientation(proj)


def update_proj_orientation(proj):
    """Compute projector orientation and axes from pitch, yaw, and roll."""
    azimuth_rad = np.radians(proj.azimuth)
    pitch_rad = np.radians(proj.pitch)
    local_yaw_rad = np.radians(proj.local_yaw)

    radial_inward = np.array([-np.cos(azimuth_rad), -np.sin(azimuth_rad), 0.0])

    yaw_rotated_x = radial_inward[0] * np.cos(local_yaw_rad) - radial_inward[1] * np.sin(local_yaw_rad)
    yaw_rotated_y = radial_inward[0] * np.sin(local_yaw_rad) + radial_inward[1] * np.cos(local_yaw_rad)
    yaw_rotated = np.array([yaw_rotated_x, yaw_rotated_y, 0.0])
    yaw_rotated = yaw_rotated / np.linalg.norm(yaw_rotated)

    proj.orientation = np.array([
        yaw_rotated[0] * np.cos(pitch_rad),
        yaw_rotated[1] * np.cos(pitch_rad),
        np.sin(pitch_rad)
    ])
    proj.orientation = proj.orientation / np.linalg.norm(proj.orientation)

    world_up = np.array([0, 0, 1])
    proj.u_axis = np.cross(world_up, proj.orientation)
    if np.linalg.norm(proj.u_axis) < 0.001:
        proj.u_axis = np.array([1, 0, 0])
    else:
        proj.u_axis = proj.u_axis / np.linalg.norm(proj.u_axis)

    proj.v_axis = np.cross(proj.orientation, proj.u_axis)
    proj.v_axis = proj.v_axis / np.linalg.norm(proj.v_axis)

    if abs(proj.roll) > 0.01:
        proj.u_axis = rotate_around_axis(proj.u_axis, proj.orientation, proj.roll)
        proj.v_axis = rotate_around_axis(proj.v_axis, proj.orientation, proj.roll)


def save_current_state(root):
    """Save current state to temporary storage."""
    tuning_state['saved_state'] = {}

    for proj in global_config.projectors:
        tuning_state['saved_state'][f'proj_{proj.name}'] = {
            'position': proj.position.copy(),
            'orientation': proj.orientation.copy(),
            'u_axis': proj.u_axis.copy(),
            'v_axis': proj.v_axis.copy(),
            'azimuth': getattr(proj, 'azimuth', 0.0),
            'distance': getattr(proj, 'distance', 1.0),
            'pitch': getattr(proj, 'pitch', 0.0),
            'local_yaw': getattr(proj, 'local_yaw', 0.0),
            'roll': getattr(proj, 'roll', 0.0)
        }

    for obj in global_config.objects:
        if isinstance(obj, Plane):
            tuning_state['saved_state'][f'plane_{obj.name}'] = {
                'position': obj.position.copy(),
                'normal': obj.normal.copy(),
                'u_axis': obj.u_axis.copy(),
                'v_axis': obj.v_axis.copy(),
                'azimuth': getattr(obj, 'azimuth', 0.0),
                'distance': getattr(obj, 'distance', 1.0),
                'local_pitch': getattr(obj, 'local_pitch', 0.0),
                'local_yaw': getattr(obj, 'local_yaw', 0.0),
                'local_roll': getattr(obj, 'local_roll', 0.0)
            }
        elif isinstance(obj, Sphere) and not obj.inside:
            tuning_state['saved_state'][f'sphere_{obj.name}'] = {
                'position': obj.position.copy(),
                'radius': obj.radius,
                'azimuth': getattr(obj, 'azimuth', 0.0),
                'distance': getattr(obj, 'distance', 1.0)
            }

    messagebox.showinfo("State Saved", "Current state saved to temporary storage")


def reset_to_saved_state(root):
    """Reset all objects to saved state."""
    if not tuning_state['saved_state']:
        messagebox.showwarning("No Saved State", "No saved state found. Save state first.")
        return

    for proj in global_config.projectors:
        key = f'proj_{proj.name}'
        if key in tuning_state['saved_state']:
            state = tuning_state['saved_state'][key]
            proj.position = state['position'].copy()
            proj.orientation = state['orientation'].copy()
            proj.u_axis = state['u_axis'].copy()
            proj.v_axis = state['v_axis'].copy()
            proj.azimuth = state['azimuth']
            proj.distance = state['distance']
            proj.pitch = state['pitch']
            proj.local_yaw = state['local_yaw']
            proj.roll = state['roll']

    for obj in global_config.objects:
        if isinstance(obj, Plane):
            key = f'plane_{obj.name}'
            if key in tuning_state['saved_state']:
                state = tuning_state['saved_state'][key]
                obj.position = state['position'].copy()
                obj.normal = state['normal'].copy()
                obj.u_axis = state['u_axis'].copy()
                obj.v_axis = state['v_axis'].copy()
                obj.azimuth = state['azimuth']
                obj.distance = state['distance']
                obj.local_pitch = state['local_pitch']
                obj.local_yaw = state['local_yaw']
                obj.local_roll = state['local_roll']
        elif isinstance(obj, Sphere) and not obj.inside:
            key = f'sphere_{obj.name}'
            if key in tuning_state['saved_state']:
                state = tuning_state['saved_state'][key]
                obj.position = state['position'].copy()
                obj.radius = state['radius']
                obj.azimuth = state['azimuth']
                obj.distance = state['distance']

    root.destroy()
    threading.Thread(target=create_tuner_window, daemon=True).start()

    messagebox.showinfo("State Restored", "Scene reset to saved state")


def save_config():
    """Save current scene parameters to config.yaml."""
    try:
        with open('config.yaml', 'r') as f:
            config = yaml.safe_load(f)

        for idx, proj in enumerate(global_config.projectors):
            config['projectors'][idx]['position'] = proj.position.tolist()
            config['projectors'][idx]['orientation'] = proj.orientation.tolist()
            if 'target' in config['projectors'][idx]:
                del config['projectors'][idx]['target']

        for obj_idx, obj in enumerate(global_config.objects):
            if isinstance(obj, Plane):
                for cfg_idx, cfg_obj in enumerate(config['objects']):
                    if cfg_obj.get('name') == obj.name:
                        config['objects'][cfg_idx]['position'] = obj.position.tolist()
                        config['objects'][cfg_idx]['normal'] = obj.normal.tolist()
                        break
            elif isinstance(obj, Sphere) and not obj.inside:
                for cfg_idx, cfg_obj in enumerate(config['objects']):
                    if cfg_obj.get('name') == obj.name:
                        config['objects'][cfg_idx]['position'] = obj.position.tolist()
                        config['objects'][cfg_idx]['radius'] = float(obj.radius)
                        break

        with open('config.yaml', 'w') as f:
            yaml.dump(config, f, default_flow_style=False, sort_keys=False)

        messagebox.showinfo("Success", "Configuration saved to config.yaml")
    except Exception as e:
        messagebox.showerror("Error", f"Failed to save config: {e}")


def create_tuner_window():
    """Create tkinter tuner window in separate thread."""
    root = tk.Tk()
    root.title("Scene Object Tuner")
    root.geometry("600x800")

    planes = [obj for obj in global_config.objects if isinstance(obj, Plane)]
    spheres = [obj for obj in global_config.objects if isinstance(obj, Sphere) and not obj.inside]

    notebook = ttk.Notebook(root)
    notebook.pack(fill='both', expand=True, padx=10, pady=10)

    # Projector controls
    proj_tab = ttk.Frame(notebook)
    notebook.add(proj_tab, text="Projectors")

    for idx, proj in enumerate(global_config.projectors):
        proj_frame = ttk.LabelFrame(proj_tab, text=proj.name, padding=10)
        proj_frame.pack(fill='x', padx=5, pady=5)

        pos_subframe = ttk.LabelFrame(proj_frame, text="Position", padding=5)
        pos_subframe.pack(fill='x', pady=2)

        create_slider_with_entry(pos_subframe, "Yaw:", proj.azimuth, -180, 180, 1.0,
                                update_proj_azimuth, proj)
        create_slider_with_entry(pos_subframe, "Distance:", proj.distance, 0.1, 2.0, 0.01,
                                update_proj_distance, proj, ".3f")
        create_slider_with_entry(pos_subframe, "Z:", proj.position[2], -1.5, 1.5, 0.01,
                                update_proj_z, proj, ".3f")

        orient_subframe = ttk.LabelFrame(proj_frame, text="Orientation", padding=5)
        orient_subframe.pack(fill='x', pady=2)

        create_slider_with_entry(orient_subframe, "Pitch:", proj.pitch, -90, 90, 1.0,
                                update_proj_pitch, proj)
        create_slider_with_entry(orient_subframe, "Yaw:", proj.local_yaw, -180, 180, 1.0,
                                update_proj_local_yaw, proj)
        create_slider_with_entry(orient_subframe, "Roll:", proj.roll, -180, 180, 1.0,
                                update_proj_roll, proj)

    # Plane controls
    for plane in planes:
        frame = ttk.Frame(notebook)
        notebook.add(frame, text=plane.name)

        pos_frame = ttk.LabelFrame(frame, text="Position", padding=10)
        pos_frame.pack(fill='x', padx=5, pady=5)

        create_slider_with_entry(pos_frame, "Yaw:", plane.azimuth, -180, 180, 1.0,
                                update_plane_azimuth, plane)
        create_slider_with_entry(pos_frame, "Distance:", plane.distance, 0.1, 2.0, 0.01,
                                update_plane_distance, plane, ".3f")
        create_slider_with_entry(pos_frame, "Z:", plane.position[2], -1.5, 1.5, 0.01,
                                update_plane_z, plane, ".3f")

        rot_frame = ttk.LabelFrame(frame, text="Orientation (degrees)", padding=10)
        rot_frame.pack(fill='x', padx=5, pady=5)

        create_slider_with_entry(rot_frame, "Pitch:", plane.local_pitch, -90, 90, 1.0,
                                update_plane_pitch, plane)
        create_slider_with_entry(rot_frame, "Yaw:", plane.local_yaw, -180, 180, 1.0,
                                update_plane_yaw, plane)
        create_slider_with_entry(rot_frame, "Roll:", plane.local_roll, -180, 180, 1.0,
                                update_plane_roll, plane)

    # Sphere controls
    for sphere in spheres:
        frame = ttk.Frame(notebook)
        notebook.add(frame, text=sphere.name)

        pos_frame = ttk.LabelFrame(frame, text="Position", padding=10)
        pos_frame.pack(fill='x', padx=5, pady=5)

        create_slider_with_entry(pos_frame, "Yaw:", sphere.azimuth, -180, 180, 1.0,
                                update_sphere_azimuth, sphere)
        create_slider_with_entry(pos_frame, "Distance:", sphere.distance, 0.1, 2.0, 0.01,
                                update_sphere_distance, sphere, ".3f")
        create_slider_with_entry(pos_frame, "Z:", sphere.position[2], -1.5, 1.5, 0.01,
                                update_sphere_z, sphere, ".3f")

        radius_frame = ttk.LabelFrame(frame, text="Radius", padding=10)
        radius_frame.pack(fill='x', padx=5, pady=5)

        create_slider_with_entry(radius_frame, "Radius:", sphere.radius, 0.01, 0.5, 0.01,
                                update_sphere_radius, sphere, ".3f")

    # Buttons
    button_frame = ttk.Frame(root)
    button_frame.pack(pady=10)

    save_state_btn = ttk.Button(button_frame, text="Save State", command=lambda: save_current_state(root))
    save_state_btn.pack(side='left', padx=5)

    reset_btn = ttk.Button(button_frame, text="Reset to Saved", command=lambda: reset_to_saved_state(root))
    reset_btn.pack(side='left', padx=5)

    save_config_btn = ttk.Button(button_frame, text="Save to config.yaml", command=save_config)
    save_config_btn.pack(side='left', padx=5)

    save_current_state(root)

    root.mainloop()


def run_tuning_mode():
    """Run interactive tuning mode with sliders and live preview."""
    from OpenGL.GLUT import (glutInit, glutInitDisplayMode, glutInitWindowSize,
                              glutCreateWindow, glutDisplayFunc, glutReshapeFunc,
                              glutMouseFunc, glutMotionFunc, glutKeyboardFunc,
                              glutSpecialFunc, glutTimerFunc, glutMainLoop,
                              GLUT_DOUBLE, GLUT_RGB, GLUT_DEPTH)
    import visualizer
    from input_handler import InputHandler

    # Initialize scene objects with consistent orientation
    initialize_scene_objects()

    print("Starting tuning mode...")
    print("Adjust sliders in tuner window to see changes in real-time")
    print()

    # Initial scene computation
    print("Computing initial scene...")
    recompute_scene()
    tuning_state['last_config_hash'] = get_config_hash()

    if tuning_state['current_dome_texture'] is None:
        print("ERROR: Failed to compute initial scene")
        return

    print(f"Initial texture: {tuning_state['current_dome_texture'].shape}")

    # Initialize visualizer globals
    visualizer._projectors = global_config.projectors
    visualizer._mirrors = [o for o in global_config.objects if isinstance(o, Sphere) and not o.inside]
    visualizer._planes = [o for o in global_config.objects if isinstance(o, Plane)]
    visualizer._dome = global_config.dome
    visualizer._models = [o for o in global_config.objects if isinstance(o, Mesh)]
    visualizer._mesh_face_colors = None
    visualizer.first_draw = True
    visualizer.debug_rays = True

    visualizer.input_handler = InputHandler(
        visualizer._dome.radius,
        global_config.viewer_position,
        initial_fov=global_config.sampling['camera_fov_deg'],
        fov_changed_callback=visualizer.update_projection
    )
    visualizer.input_handler.camera_radius = visualizer._dome.radius * global_config.sampling['camera_radius_scale']

    print("Initializing GLUT...")
    glutInit(sys.argv)
    glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGB | GLUT_DEPTH)
    glutInitWindowSize(global_config.sampling['window_size_w'], global_config.sampling['window_size_h'])
    window = glutCreateWindow(b"Tuning Mode - Interactive Scene Viewer")
    print(f"GLUT window created: {window}")

    print("Initializing OpenGL...")
    from OpenGL.GL import glGetString, GL_VERSION, glFlush
    try:
        gl_version = glGetString(GL_VERSION)
        print(f"OpenGL version: {gl_version}")
        glFlush()
    except Exception as e:
        print(f"WARNING: Could not get OpenGL version: {e}")

    try:
        print(f"Initializing textures with shape {tuning_state['current_dome_texture'].shape}")
        visualizer.init(tuning_state['current_dome_texture'], [])
        print("Textures initialized")
    except Exception as e:
        print(f"ERROR initializing textures: {e}")
        import traceback
        traceback.print_exc()
        return

    try:
        visualizer.init_model_display_lists()
        print("Display lists initialized")
    except Exception as e:
        print(f"ERROR initializing display lists: {e}")
        import traceback
        traceback.print_exc()

    print("Setting callbacks...")
    glutDisplayFunc(visualizer.display)
    glutReshapeFunc(visualizer.reshape)
    glutMouseFunc(visualizer.input_handler.mouse)
    glutMotionFunc(visualizer.input_handler.motion)
    glutKeyboardFunc(visualizer.input_handler.keyboard)
    glutSpecialFunc(visualizer.input_handler.special_keyboard)
    glutTimerFunc(200, timer_callback, 0)

    print("Starting tuner thread...")
    tuner_thread = threading.Thread(target=create_tuner_window, daemon=True)
    tuner_thread.start()

    print("Controls:")
    print("  Adjust sliders to modify scene")
    print("  Right mouse drag: Orbit view")
    print("  Mouse wheel: Zoom")
    print("  d: Toggle debug rays")
    print("  q/ESC: Quit")
    print()

    glutMainLoop()


def run_final_mode():
    """Run high-resolution final render mode."""
    # Initialize scene objects with consistent orientation
    initialize_scene_objects()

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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Raytracer with tuning and final render modes",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Modes:
  --tuning    Interactive mode with sliders for real-time adjustment (256x256)
  --final     High-resolution final render using config.yaml settings (default)
        """
    )
    parser.add_argument('--tuning', action='store_true',
                       help='Interactive tuning mode with live preview')
    parser.add_argument('--final', action='store_true',
                       help='High-resolution final render mode')
    args = parser.parse_args()

    if args.tuning:
        run_tuning_mode()
    else:
        run_final_mode()
