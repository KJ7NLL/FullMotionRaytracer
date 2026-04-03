"""Real-time interactive scene viewer with adjustable parameters."""

import sys
import numpy as np
import threading
import tkinter as tk
from tkinter import ttk
from tkinter import messagebox
import yaml

from configs import global_config
from raytracer_fast import compute_projection
from models.scene_object import Plane, Sphere


# Interactive state
config_dirty = False
last_config_hash = None
texture_needs_update = False
current_dome_texture = None


def get_config_hash():
    """Get hash of current config for change detection."""
    import hashlib
    h = hashlib.md5()

    for obj in global_config.objects:
        if isinstance(obj, Plane):
            h.update(obj.position.tobytes())
            h.update(obj.rotation.tobytes())

    for proj in global_config.projectors:
        h.update(proj.position.tobytes())
        h.update(proj.orientation.tobytes())
        if hasattr(proj, 'u_axis'):
            h.update(proj.u_axis.tobytes())
        if hasattr(proj, 'v_axis'):
            h.update(proj.v_axis.tobytes())

    return h.hexdigest()


def recompute_scene():
    """Recompute raytracing with current config."""
    global current_dome_texture, texture_needs_update

    print("Recomputing scene...")

    # Temporarily reduce resolution for speed (interactive mode)
    orig_width = global_config.sampling['dome_img_width']
    orig_height = global_config.sampling['dome_img_height']
    orig_proj_u = global_config.sampling['projector_rays_u_samples']
    orig_proj_v = global_config.sampling['projector_rays_v_samples']

    # Use very low resolution for fast interactive updates
    global_config.sampling['dome_img_width'] = 256
    global_config.sampling['dome_img_height'] = 256
    global_config.sampling['projector_rays_u_samples'] = 128
    global_config.sampling['projector_rays_v_samples'] = 128

    try:
        dome_img, _ = compute_projection()

        # Ensure proper format
        if dome_img is not None:
            current_dome_texture = (np.clip(dome_img, 0, 1) * 255).astype(np.uint8)

            # Ensure C-contiguous for OpenGL
            if not current_dome_texture.flags['C_CONTIGUOUS']:
                current_dome_texture = np.ascontiguousarray(current_dome_texture)

            texture_needs_update = True
            print(f"Scene recomputed: {current_dome_texture.shape}")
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


def idle_callback():
    """GLUT idle callback - check for config changes."""
    from OpenGL.GL import glBindTexture, glTexImage2D, GL_TEXTURE_2D, GL_RGB, GL_UNSIGNED_BYTE
    from OpenGL.GLUT import glutPostRedisplay
    import visualizer

    global last_config_hash, texture_needs_update, current_dome_texture

    current_hash = get_config_hash()

    if current_hash != last_config_hash:
        last_config_hash = current_hash
        recompute_scene()

    if texture_needs_update and current_dome_texture is not None:
        # Update OpenGL texture
        glBindTexture(GL_TEXTURE_2D, visualizer.texture_id)
        h, w = current_dome_texture.shape[:2]
        dome_texture_flipped = np.ascontiguousarray(current_dome_texture[::-1])
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, w, h, 0, GL_RGB, GL_UNSIGNED_BYTE, dome_texture_flipped)
        texture_needs_update = False
        glutPostRedisplay()


def create_tuner_window():
    """Create tkinter tuner window in separate thread."""
    root = tk.Tk()
    root.title("Scene Object Tuner")
    root.geometry("600x800")

    planes = [obj for obj in global_config.objects if isinstance(obj, Plane)]

    if not planes:
        ttk.Label(root, text="No plane objects found").pack()
        root.mainloop()
        return

    notebook = ttk.Notebook(root)
    notebook.pack(fill='both', expand=True, padx=10, pady=10)

    # Projector controls first
    proj_tab = ttk.Frame(notebook)
    notebook.add(proj_tab, text="Projectors")

    for idx, proj in enumerate(global_config.projectors):
        proj_frame = ttk.LabelFrame(proj_tab, text=proj.name, padding=10)
        proj_frame.pack(fill='x', padx=5, pady=5)

        pos_subframe = ttk.LabelFrame(proj_frame, text="Position", padding=5)
        pos_subframe.pack(fill='x', pady=2)

        if not hasattr(proj, 'azimuth') or not hasattr(proj, 'distance'):
            proj.distance = np.sqrt(proj.position[0]**2 + proj.position[1]**2)
            proj.azimuth = np.degrees(np.arctan2(proj.position[1], proj.position[0]))

        slider_frame = ttk.Frame(pos_subframe)
        slider_frame.pack(fill='x', pady=2)
        ttk.Label(slider_frame, text="Yaw:", width=8).pack(side='left')
        azimuth_label = ttk.Label(slider_frame, text=f"{proj.azimuth:.1f}", width=8)
        azimuth_label.pack(side='right')
        azimuth_slider = tk.Scale(slider_frame, from_=-180, to=180, resolution=1.0,
                                  orient='horizontal', showvalue=False,
                                  command=lambda v, p=proj, lbl=azimuth_label: update_proj_azimuth(p, v, lbl))
        azimuth_slider.set(proj.azimuth)
        azimuth_slider.pack(side='left', fill='x', expand=True)

        slider_frame = ttk.Frame(pos_subframe)
        slider_frame.pack(fill='x', pady=2)
        ttk.Label(slider_frame, text="Distance:", width=8).pack(side='left')
        distance_label = ttk.Label(slider_frame, text=f"{proj.distance:.3f}", width=8)
        distance_label.pack(side='right')
        distance_slider = tk.Scale(slider_frame, from_=0.1, to=2.0, resolution=0.01,
                                   orient='horizontal', showvalue=False,
                                   command=lambda v, p=proj, lbl=distance_label: update_proj_distance(p, v, lbl))
        distance_slider.set(proj.distance)
        distance_slider.pack(side='left', fill='x', expand=True)

        slider_frame = ttk.Frame(pos_subframe)
        slider_frame.pack(fill='x', pady=2)
        ttk.Label(slider_frame, text="Z:", width=8).pack(side='left')
        z_label = ttk.Label(slider_frame, text=f"{proj.position[2]:.3f}", width=8)
        z_label.pack(side='right')
        z_slider = tk.Scale(slider_frame, from_=-1.5, to=1.5, resolution=0.01,
                           orient='horizontal', showvalue=False,
                           command=lambda v, p=proj, lbl=z_label: update_proj_z(p, v, lbl))
        z_slider.set(proj.position[2])
        z_slider.pack(side='left', fill='x', expand=True)

        orient_subframe = ttk.LabelFrame(proj_frame, text="Orientation", padding=5)
        orient_subframe.pack(fill='x', pady=2)

        if not hasattr(proj, 'pitch'):
            proj.pitch = 0.0
        if not hasattr(proj, 'u_axis') or not hasattr(proj, 'v_axis'):
            update_proj_orientation(proj)

        slider_frame = ttk.Frame(orient_subframe)
        slider_frame.pack(fill='x', pady=2)
        ttk.Label(slider_frame, text="Pitch:", width=8).pack(side='left')
        pitch_label = ttk.Label(slider_frame, text=f"{proj.pitch:.1f}", width=8)
        pitch_label.pack(side='right')
        pitch_slider = tk.Scale(slider_frame, from_=-90, to=90, resolution=1.0,
                                orient='horizontal', showvalue=False,
                                command=lambda v, p=proj, lbl=pitch_label: update_proj_pitch(p, v, lbl))
        pitch_slider.set(proj.pitch)
        pitch_slider.pack(side='left', fill='x', expand=True)

    # Create controls for each plane
    for plane in planes:
        frame = ttk.Frame(notebook)
        notebook.add(frame, text=plane.name)

        # Position
        pos_frame = ttk.LabelFrame(frame, text="Position", padding=10)
        pos_frame.pack(fill='x', padx=5, pady=5)

        for i, axis_name in enumerate(['X', 'Y', 'Z']):
            slider_frame = ttk.Frame(pos_frame)
            slider_frame.pack(fill='x', pady=2)

            ttk.Label(slider_frame, text=f"{axis_name}:", width=8).pack(side='left')
            value_label = ttk.Label(slider_frame, text=f"{plane.position[i]:.3f}", width=8)
            value_label.pack(side='right')

            slider = tk.Scale(slider_frame, from_=-1.5, to=1.5, resolution=0.01,
                             orient='horizontal', showvalue=False,
                             command=lambda v, p=plane, idx=i, lbl=value_label: update_pos(p, idx, v, lbl))
            slider.set(plane.position[i])
            slider.pack(side='left', fill='x', expand=True)

        # Rotation
        rot_frame = ttk.LabelFrame(frame, text="Rotation (degrees)", padding=10)
        rot_frame.pack(fill='x', padx=5, pady=5)

        rot_ranges = [(-180, 180), (-90, 90), (-180, 180)]
        for i, axis_name in enumerate(['Roll', 'Pitch', 'Yaw']):
            slider_frame = ttk.Frame(rot_frame)
            slider_frame.pack(fill='x', pady=2)

            ttk.Label(slider_frame, text=f"{axis_name}:", width=8).pack(side='left')
            value_label = ttk.Label(slider_frame, text=f"{plane.rotation[i]:.1f}", width=8)
            value_label.pack(side='right')

            slider = tk.Scale(slider_frame, from_=rot_ranges[i][0], to=rot_ranges[i][1], resolution=1.0,
                             orient='horizontal', showvalue=False,
                             command=lambda v, p=plane, idx=i, lbl=value_label: update_rot(p, idx, v, lbl))
            slider.set(plane.rotation[i])
            slider.pack(side='left', fill='x', expand=True)

    save_btn = ttk.Button(root, text="Save to config.yaml", command=save_config)
    save_btn.pack(pady=10)

    root.mainloop()


def update_pos(plane, axis, value, label):
    """Update plane position."""
    plane.position[axis] = float(value)
    plane._compute_axes()
    label.config(text=f"{float(value):.3f}")


def update_rot(plane, axis, value, label):
    """Update plane rotation."""
    plane.rotation[axis] = float(value)
    plane._compute_axes()
    label.config(text=f"{float(value):.1f}")


def update_proj_azimuth(proj, value, label):
    """Update projector azimuthal angle around origin."""
    proj.azimuth = float(value)
    azimuth_rad = np.radians(proj.azimuth)
    proj.position[0] = proj.distance * np.cos(azimuth_rad)
    proj.position[1] = proj.distance * np.sin(azimuth_rad)
    update_proj_orientation(proj)
    label.config(text=f"{float(value):.1f}")


def update_proj_distance(proj, value, label):
    """Update projector radial distance from origin."""
    proj.distance = float(value)
    azimuth_rad = np.radians(proj.azimuth)
    proj.position[0] = proj.distance * np.cos(azimuth_rad)
    proj.position[1] = proj.distance * np.sin(azimuth_rad)
    update_proj_orientation(proj)
    label.config(text=f"{float(value):.3f}")


def update_proj_z(proj, value, label):
    """Update projector Z position."""
    proj.position[2] = float(value)
    label.config(text=f"{float(value):.3f}")


def update_proj_pitch(proj, value, label):
    """Update projector pitch angle."""
    proj.pitch = float(value)
    update_proj_orientation(proj)
    label.config(text=f"{float(value):.1f}")


def update_proj_orientation(proj):
    """Compute projector orientation and axes from pitch and azimuth."""
    azimuth_rad = np.radians(proj.azimuth)
    pitch_rad = np.radians(proj.pitch)

    radial_inward = np.array([-np.cos(azimuth_rad), -np.sin(azimuth_rad), 0.0])

    radial_horizontal = np.array([radial_inward[0], radial_inward[1], 0.0])
    radial_horizontal = radial_horizontal / np.linalg.norm(radial_horizontal)

    proj.orientation = np.array([
        radial_horizontal[0] * np.cos(pitch_rad),
        radial_horizontal[1] * np.cos(pitch_rad),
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
                        config['objects'][cfg_idx]['rotation'] = obj.rotation.tolist()
                        break

        with open('config.yaml', 'w') as f:
            yaml.dump(config, f, default_flow_style=False, sort_keys=False)

        messagebox.showinfo("Success", "Configuration saved to config.yaml")
    except Exception as e:
        messagebox.showerror("Error", f"Failed to save config: {e}")


def main():
    from OpenGL.GLUT import (glutInit, glutInitDisplayMode, glutInitWindowSize,
                              glutCreateWindow, glutDisplayFunc, glutReshapeFunc,
                              glutMouseFunc, glutMotionFunc, glutKeyboardFunc,
                              glutSpecialFunc, glutIdleFunc, glutMainLoop,
                              GLUT_DOUBLE, GLUT_RGB, GLUT_DEPTH)
    import visualizer
    from models.scene_object import Sphere, Plane, Mesh
    from input_handler import InputHandler

    global current_dome_texture, last_config_hash

    print("Starting real-time interactive viewer...")
    print("Adjust sliders in tuner window to see changes in real-time")
    print()

    # Compute scene first (no OpenGL calls)
    print("Computing initial scene...")
    recompute_scene()
    last_config_hash = get_config_hash()

    if current_dome_texture is None:
        print("ERROR: Failed to compute initial scene")
        return

    print(f"Initial texture: {current_dome_texture.shape}, dtype={current_dome_texture.dtype}")

    # Initialize visualizer globals (no OpenGL calls yet)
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
    # Initialize GLUT
    glutInit(sys.argv)
    glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGB | GLUT_DEPTH)
    glutInitWindowSize(global_config.sampling['window_size_w'], global_config.sampling['window_size_h'])
    window = glutCreateWindow(b"Interactive Scene Viewer")
    print(f"GLUT window created: {window}")

    print("Initializing OpenGL...")

    # Force OpenGL context to be current
    from OpenGL.GL import glGetString, GL_VERSION, glFlush
    try:
        gl_version = glGetString(GL_VERSION)
        print(f"OpenGL version: {gl_version}")
        glFlush()
    except Exception as e:
        print(f"WARNING: Could not get OpenGL version: {e}")

    # Initialize OpenGL textures (after GLUT window exists)
    try:
        print(f"Calling visualizer.init with texture shape {current_dome_texture.shape}")
        visualizer.init(current_dome_texture, [])
        print("Textures initialized")
    except Exception as e:
        print(f"ERROR initializing textures: {e}")
        import traceback
        traceback.print_exc()
        print("\nNote: If this is a segfault in PyOpenGL_accelerate, try:")
        print("  pip uninstall PyOpenGL_accelerate")
        return

    try:
        visualizer.init_model_display_lists()
        print("Display lists initialized")
    except Exception as e:
        print(f"ERROR initializing display lists: {e}")
        import traceback
        traceback.print_exc()

    print("Setting callbacks...")
    # Set callbacks
    glutDisplayFunc(visualizer.display)
    glutReshapeFunc(visualizer.reshape)
    glutMouseFunc(visualizer.input_handler.mouse)
    glutMotionFunc(visualizer.input_handler.motion)
    glutKeyboardFunc(visualizer.input_handler.keyboard)
    glutSpecialFunc(visualizer.input_handler.special_keyboard)
    glutIdleFunc(idle_callback)

    print("Starting tuner thread...")
    # Start tuner in background thread (after OpenGL is initialized)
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


if __name__ == "__main__":
    main()
