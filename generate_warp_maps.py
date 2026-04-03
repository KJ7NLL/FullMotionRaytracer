#!/usr/bin/env python3
"""
Generate warp lookup tables for projectors.

Traces backward from each projector pixel through mirror reflections
to determine which source image pixel should be displayed there.
"""

import numpy as np
import os
import yaml
from image_warper_fast import generate_warp_lookup_table_vectorized


class Projector:
    """Simple projector representation for warp generation."""
    def __init__(self, position, orientation, throw_ratio, image_aspect):
        self.position = np.array(position, dtype=np.float64)
        self.orientation = np.array(orientation, dtype=np.float64)
        self.orientation = self.orientation / np.linalg.norm(self.orientation)
        self.image_aspect = float(image_aspect)
        self.throw_ratio = float(throw_ratio)
        self.vert_fov_rad = 2.0 * np.arctan(1.0 / (2.0 * throw_ratio * image_aspect))


class Mirror:
    """Simple mirror representation for warp generation."""
    def __init__(self, position, radius):
        self.position = np.array(position, dtype=np.float64)
        self.radius = float(radius)


class Dome:
    """Simple dome representation for warp generation."""
    def __init__(self, center, radius):
        self.center = np.array(center, dtype=np.float64)
        self.radius = float(radius)


def load_config(config_path='config.yaml'):
    """Load and parse config file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def find_dome(config):
    """Find the dome sphere (has inside: true)."""
    for obj in config.get('objects', []):
        if obj.get('type') == 'sphere' and obj.get('inside', False):
            return Dome(
                center=obj.get('position', [0, 0, 0]),
                radius=obj.get('radius', 1.0)
            )
    raise ValueError("No dome found in config (sphere with inside: true)")


def find_mirror_by_index(config, index):
    """Find mirror by index (mirror_1, mirror_2, etc.)."""
    mirror_name = f"mirror_{index + 1}"
    for obj in config.get('objects', []):
        if obj.get('type') == 'sphere' and obj.get('name') == mirror_name:
            return Mirror(
                position=obj.get('position', [0, 0, 0]),
                radius=obj.get('radius', 0.15)
            )
    raise ValueError(f"Mirror '{mirror_name}' not found in config")


def orientation_to_yaw(orientation):
    """Convert orientation vector to yaw angle in degrees."""
    return np.degrees(np.arctan2(orientation[1], orientation[0]))


def main():
    """Generate warp lookup tables for all projectors."""
    print("Loading config...")
    config = load_config('config.yaml')

    warp_cfg = config.get('warp_generation', {})
    projector_width = int(warp_cfg.get('projector_width', 1920))
    projector_height = int(warp_cfg.get('projector_height', 1080))
    camera_fov_horizontal_deg = float(warp_cfg.get('camera_fov_horizontal_deg', 120.0))
    camera_aspect = float(warp_cfg.get('camera_aspect', 1.0))
    camera_pitch_deg = float(warp_cfg.get('camera_pitch_deg', 0.0))
    output_dir = warp_cfg.get('output_dir', 'warp_maps')

    viewer_position = np.array(config.get('viewer_position', [0, 0, 0]), dtype=np.float64)

    os.makedirs(output_dir, exist_ok=True)

    print(f"Projector resolution: {projector_width}x{projector_height}")
    print(f"Camera FOV: {camera_fov_horizontal_deg}° (1:1 aspect)")
    print(f"Viewer position: {viewer_position}")
    print()

    dome = find_dome(config)
    print(f"Dome: center={dome.center}, radius={dome.radius}")

    proj_configs = config.get('projectors', [])
    print(f"Found {len(proj_configs)} projectors\n")

    for i, proj_cfg in enumerate(proj_configs):
        print(f"Processing projector {i}...")

        position = np.array(proj_cfg.get('position', [0, 0, 0]), dtype=np.float64)
        orientation = np.array(proj_cfg.get('orientation', [0, 0, -1]), dtype=np.float64)
        orientation = orientation / np.linalg.norm(orientation)

        throw_ratio = float(proj_cfg.get('throw_ratio', 1.2))
        image_aspect = float(proj_cfg.get('image_aspect', 1.7778))

        projector = Projector(
            position=position,
            orientation=orientation,
            throw_ratio=throw_ratio,
            image_aspect=image_aspect
        )

        mirror = find_mirror_by_index(config, i)
        print(f"  Mirror: {mirror.position}, radius={mirror.radius}")

        camera_yaw_deg = orientation_to_yaw(orientation)
        print(f"  Camera yaw: {camera_yaw_deg:.1f}°")

        lookup_table, dome_uv = generate_warp_lookup_table_vectorized(
            projector=projector,
            mirror=mirror,
            dome=dome,
            camera_yaw_deg=camera_yaw_deg,
            camera_pitch_deg=camera_pitch_deg,
            camera_fov_horizontal_deg=camera_fov_horizontal_deg,
            camera_aspect=camera_aspect,
            projector_width=projector_width,
            projector_height=projector_height,
            viewer_position=viewer_position,
            normalize_uv=False
        )

        valid_pixels = np.sum(lookup_table[..., 0] >= 0)
        total_pixels = projector_width * projector_height
        coverage = 100.0 * valid_pixels / total_pixels

        print(f"  Coverage: {valid_pixels}/{total_pixels} pixels ({coverage:.1f}%)")

        output_path = os.path.join(output_dir, f"projector_{i}_map.npy")
        np.save(output_path, lookup_table)
        print(f"  Saved: {output_path}\n")

    print(f"Done! Warp maps saved to: {output_dir}/")


if __name__ == "__main__":
    main()
