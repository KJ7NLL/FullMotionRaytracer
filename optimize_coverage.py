#!/usr/bin/env python3
"""
Optimize projector and flat mirror orientation for maximum dome coverage.

Uses Nelder-Mead simplex algorithm to find optimal:
- Projector pitch angle
- Flat mirror z height
- Flat mirror pitch angle

All projectors and flat mirrors use the same parameter values.
Prioritizes coverage of upper half of spherical mirrors.
"""

import numpy as np
import yaml
from scipy.optimize import minimize
from dataclasses import dataclass
from typing import List, Tuple
import argparse


@dataclass
class OptimizationConfig:
    """Configuration for optimization."""
    projector_width: int = 256
    projector_height: int = 144
    upper_half_weight: float = 2.0


def load_config(config_path: str = 'config.yaml') -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def save_config(config: dict, config_path: str = 'config.yaml') -> None:
    """Save configuration to YAML file."""
    with open(config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=None, sort_keys=False)


def normalize(v: np.ndarray) -> np.ndarray:
    """Normalize a vector."""
    norm = np.linalg.norm(v)
    if norm < 1e-10:
        return v
    return v / norm


def get_spherical_mirrors(config: dict) -> List[dict]:
    """Get spherical mirror objects from config."""
    mirrors = []
    for obj in config.get('objects', []):
        if obj.get('type') == 'sphere' and not obj.get('inside', False):
            mirrors.append(obj)
    return mirrors


def get_flat_mirrors(config: dict) -> List[dict]:
    """Get flat mirror (plane) objects from config."""
    planes = []
    for obj in config.get('objects', []):
        if obj.get('type') == 'plane':
            planes.append(obj)
    return planes


def get_projectors(config: dict) -> List[dict]:
    """Get projector objects from config."""
    return config.get('projectors', [])


def apply_parameters(
    config: dict,
    projector_pitch_deg: float,
    flat_mirror_z: float,
    flat_mirror_pitch_deg: float
) -> dict:
    """
    Apply optimization parameters to config.

    Args:
        config: Configuration dictionary
        projector_pitch_deg: Pitch angle for all projectors (degrees from horizontal)
        flat_mirror_z: Z position for all flat mirrors
        flat_mirror_pitch_deg: Pitch angle for all flat mirrors (degrees, affects normal z)

    Returns:
        Modified config dictionary
    """
    config = yaml.safe_load(yaml.dump(config))

    # Set viewer position to dome center for optimization
    dome_center = [0.0, 0.0, 0.0]
    for obj in config.get('objects', []):
        if obj.get('type') == 'sphere' and obj.get('inside', False):
            dome_center = obj.get('position', [0.0, 0.0, 0.0])
            break
    config['viewer_position'] = dome_center

    projectors = get_projectors(config)
    for proj in projectors:
        pos = np.array(proj['position'])

        # Compute horizontal direction from projector position (pointing inward/upward)
        horizontal_dir = -pos[:2]
        horizontal_dir = horizontal_dir / (np.linalg.norm(horizontal_dir) + 1e-10)

        # Apply pitch: rotate from horizontal toward +z
        pitch_rad = np.radians(projector_pitch_deg)
        orientation = np.array([
            horizontal_dir[0] * np.cos(pitch_rad),
            horizontal_dir[1] * np.cos(pitch_rad),
            np.sin(pitch_rad)
        ])
        proj['orientation'] = normalize(orientation).tolist()

    flat_mirrors = get_flat_mirrors(config)
    for plane in flat_mirrors:
        # Update z position
        plane['position'][2] = flat_mirror_z

        # Compute base normal (pointing inward horizontally)
        pos = np.array(plane['position'][:2])
        base_normal_xy = -pos / (np.linalg.norm(pos) + 1e-10)

        # Apply pitch: tilt normal upward
        pitch_rad = np.radians(flat_mirror_pitch_deg)
        normal = np.array([
            base_normal_xy[0] * np.cos(pitch_rad),
            base_normal_xy[1] * np.cos(pitch_rad),
            np.sin(pitch_rad)
        ])
        plane['normal'] = normalize(normal).tolist()

    return config


def intersect_ray_sphere(
    ray_origin: np.ndarray,
    ray_dir: np.ndarray,
    center: np.ndarray,
    radius: float,
    inside: bool = False
) -> Tuple[float, np.ndarray]:
    """Ray-sphere intersection."""
    oc = ray_origin - center
    a = np.dot(ray_dir, ray_dir)
    b = 2.0 * np.dot(oc, ray_dir)
    c = np.dot(oc, oc) - radius * radius
    discriminant = b * b - 4 * a * c

    if discriminant < 0:
        return np.inf, None

    sqrt_disc = np.sqrt(discriminant)

    if inside:
        t = (-b + sqrt_disc) / (2.0 * a)
    else:
        t1 = (-b - sqrt_disc) / (2.0 * a)
        t2 = (-b + sqrt_disc) / (2.0 * a)
        t = t1 if t1 > 0.001 else t2

    if t < 0.001:
        return np.inf, None

    hit_point = ray_origin + t * ray_dir
    return t, hit_point


def intersect_ray_plane(
    ray_origin: np.ndarray,
    ray_dir: np.ndarray,
    plane_pos: np.ndarray,
    plane_normal: np.ndarray,
    half_size: Tuple[float, float]
) -> Tuple[float, np.ndarray]:
    """Ray-plane intersection with bounds checking."""
    denom = np.dot(plane_normal, ray_dir)

    if abs(denom) < 1e-6:
        return np.inf, None

    t = np.dot(plane_pos - ray_origin, plane_normal) / denom

    if t < 0.001:
        return np.inf, None

    hit_point = ray_origin + t * ray_dir

    # Compute local axes
    world_up = np.array([0.0, 0.0, 1.0])
    if np.abs(np.dot(plane_normal, world_up)) > 0.999:
        world_up = np.array([1.0, 0.0, 0.0])

    u_axis = normalize(np.cross(world_up, plane_normal))
    v_axis = normalize(np.cross(plane_normal, u_axis))

    local_point = hit_point - plane_pos
    u_dist = np.dot(local_point, u_axis)
    v_dist = np.dot(local_point, v_axis)

    if abs(u_dist) > half_size[0] or abs(v_dist) > half_size[1]:
        return np.inf, None

    return t, hit_point


def reflect_ray(incident: np.ndarray, normal: np.ndarray) -> np.ndarray:
    """Reflect incident ray off surface."""
    return incident - 2.0 * np.dot(incident, normal) * normal


def trace_ray_to_spherical_mirror(
    ray_origin: np.ndarray,
    ray_dir: np.ndarray,
    flat_mirrors: List[dict],
    spherical_mirrors: List[dict]
) -> Tuple[np.ndarray, bool]:
    """
    Trace ray through flat mirror to spherical mirror.

    Returns:
        hit_point: Point on spherical mirror (or None)
        is_upper_half: Whether hit is on upper half (z > mirror center z)
    """
    # First check flat mirror hit
    closest_t = np.inf
    closest_normal = None
    closest_point = None

    for plane in flat_mirrors:
        pos = np.array(plane['position'])
        normal = np.array(plane['normal'])
        size = plane.get('size', [0.3, 0.3])
        half_size = (size[0] / 2, size[1] / 2)

        t, hit_point = intersect_ray_plane(ray_origin, ray_dir, pos, normal, half_size)
        if t < closest_t:
            closest_t = t
            closest_normal = normal
            closest_point = hit_point

    if closest_point is None:
        return None, False

    # Reflect off flat mirror
    reflected_dir = reflect_ray(ray_dir, closest_normal)
    reflected_origin = closest_point + reflected_dir * 0.001

    # Check spherical mirror hit
    for mirror in spherical_mirrors:
        center = np.array(mirror['position'])
        radius = mirror['radius']

        t, hit_point = intersect_ray_sphere(reflected_origin, reflected_dir, center, radius)
        if hit_point is not None:
            is_upper = hit_point[2] > center[2]
            return hit_point, is_upper

    return None, False


def compute_coverage(
    config: dict,
    opt_config: OptimizationConfig
) -> Tuple[float, float, float]:
    """
    Compute coverage percentage for given configuration.

    Returns:
        total_coverage: Overall coverage percentage
        upper_coverage: Upper half coverage percentage
        weighted_coverage: Weighted coverage for optimization
    """
    projectors = get_projectors(config)
    flat_mirrors = get_flat_mirrors(config)
    spherical_mirrors = get_spherical_mirrors(config)
    dome = None

    for obj in config.get('objects', []):
        if obj.get('type') == 'sphere' and obj.get('inside', False):
            dome = obj
            break

    if dome is None:
        return 0.0, 0.0, 0.0

    dome_center = np.array(dome['position'])
    dome_radius = dome['radius']

    total_rays = 0
    total_hits = 0
    upper_hits = 0

    width = opt_config.projector_width
    height = opt_config.projector_height

    for proj in projectors:
        pos = np.array(proj['position'])
        orientation = normalize(np.array(proj['orientation']))
        throw_ratio = proj.get('throw_ratio', 1.2)
        aspect = proj.get('image_aspect', 1.7778)

        vert_fov_rad = 2.0 * np.arctan(1.0 / (2.0 * throw_ratio * aspect))
        tan_half_fov_v = np.tan(vert_fov_rad / 2.0)
        tan_half_fov_h = tan_half_fov_v * aspect

        # Compute basis vectors
        world_up = np.array([0, 0, 1])
        u_axis = np.cross(world_up, orientation)
        if np.linalg.norm(u_axis) < 0.001:
            u_axis = np.array([1, 0, 0])
        else:
            u_axis = normalize(u_axis)
        v_axis = normalize(np.cross(orientation, u_axis))

        for row in range(height):
            for col in range(width):
                proj_u = (col + 0.5) / width
                proj_v = (row + 0.5) / height

                ndc_u = proj_u * 2.0 - 1.0
                ndc_v = 1.0 - proj_v * 2.0

                local_x = ndc_u * tan_half_fov_h
                local_y = ndc_v * tan_half_fov_v

                ray_dir = normalize(orientation + local_x * u_axis + local_y * v_axis)

                # Trace to spherical mirror via flat mirror
                hit_point, is_upper = trace_ray_to_spherical_mirror(
                    pos, ray_dir, flat_mirrors, spherical_mirrors
                )

                total_rays += 1

                if hit_point is not None:
                    # Reflect off spherical mirror toward dome
                    mirror_center = None
                    for m in spherical_mirrors:
                        c = np.array(m['position'])
                        if np.linalg.norm(hit_point - c) < m['radius'] + 0.01:
                            mirror_center = c
                            break

                    if mirror_center is not None:
                        mirror_normal = normalize(hit_point - mirror_center)
                        reflected_dir = reflect_ray(ray_dir, mirror_normal)
                        reflected_origin = hit_point + reflected_dir * 0.001

                        t_dome, dome_hit = intersect_ray_sphere(
                            reflected_origin, reflected_dir, dome_center, dome_radius, inside=True
                        )

                        if dome_hit is not None:
                            total_hits += 1
                            if is_upper:
                                upper_hits += 1

    if total_rays == 0:
        return 0.0, 0.0, 0.0

    total_coverage = 100.0 * total_hits / total_rays
    upper_coverage = 100.0 * upper_hits / total_rays

    # Weighted coverage prioritizes upper half
    weighted_coverage = total_coverage + opt_config.upper_half_weight * upper_coverage

    return total_coverage, upper_coverage, weighted_coverage


def objective_function(
    params: np.ndarray,
    config: dict,
    opt_config: OptimizationConfig
) -> float:
    """
    Objective function for optimization (to minimize).

    Args:
        params: [projector_pitch_deg, flat_mirror_z, flat_mirror_pitch_deg]
        config: Base configuration
        opt_config: Optimization configuration

    Returns:
        Negative weighted coverage (for minimization)
    """
    projector_pitch_deg = params[0]
    flat_mirror_z = params[1]
    flat_mirror_pitch_deg = params[2]

    modified_config = apply_parameters(
        config, projector_pitch_deg, flat_mirror_z, flat_mirror_pitch_deg
    )

    total_cov, upper_cov, weighted_cov = compute_coverage(modified_config, opt_config)

    print(f"  pitch={projector_pitch_deg:6.2f}° z={flat_mirror_z:6.3f} "
          f"mirror_pitch={flat_mirror_pitch_deg:6.2f}° -> "
          f"total={total_cov:5.1f}% upper={upper_cov:5.1f}% weighted={weighted_cov:5.1f}")

    return -weighted_cov


def optimize(
    config_path: str = 'config.yaml',
    initial_projector_pitch: float = 15.0,
    initial_mirror_z: float = -0.1,
    initial_mirror_pitch: float = 8.0
) -> dict:
    """
    Run simplex optimization to find optimal parameters.

    Returns:
        Optimized configuration dictionary
    """
    config = load_config(config_path)
    opt_config = OptimizationConfig()

    print("Starting coverage optimization...")
    print(f"Resolution: {opt_config.projector_width}x{opt_config.projector_height}")
    print(f"Upper half weight: {opt_config.upper_half_weight}")
    print()

    initial_params = np.array([
        initial_projector_pitch,
        initial_mirror_z,
        initial_mirror_pitch
    ])

    print("Initial parameters:")
    objective_function(initial_params, config, opt_config)
    print()

    print("Optimizing with Nelder-Mead simplex...")
    result = minimize(
        objective_function,
        initial_params,
        args=(config, opt_config),
        method='Nelder-Mead',
        options={
            'maxiter': 100,
            'xatol': 0.5,
            'fatol': 0.1,
            'disp': True
        }
    )

    print()
    print("Optimization complete.")
    print(f"Final parameters:")
    print(f"  Projector pitch: {result.x[0]:.2f}°")
    print(f"  Flat mirror Z: {result.x[1]:.3f}")
    print(f"  Flat mirror pitch: {result.x[2]:.2f}°")
    print(f"  Weighted coverage: {-result.fun:.1f}")

    optimized_config = apply_parameters(
        config, result.x[0], result.x[1], result.x[2]
    )

    return optimized_config


def main():
    parser = argparse.ArgumentParser(
        description="Optimize projector and mirror orientation for maximum coverage"
    )
    parser.add_argument(
        '--config', '-c',
        default='config.yaml',
        help='Path to config file (default: config.yaml)'
    )
    parser.add_argument(
        '--output', '-o',
        default=None,
        help='Output config file (default: overwrite input)'
    )
    parser.add_argument(
        '--projector-pitch', '-p',
        type=float,
        default=15.0,
        help='Initial projector pitch in degrees (default: 15.0)'
    )
    parser.add_argument(
        '--mirror-z', '-z',
        type=float,
        default=-0.1,
        help='Initial flat mirror Z position (default: -0.1)'
    )
    parser.add_argument(
        '--mirror-pitch', '-m',
        type=float,
        default=8.0,
        help='Initial flat mirror pitch in degrees (default: 8.0)'
    )
    parser.add_argument(
        '--dry-run', '-n',
        action='store_true',
        help='Do not save results'
    )

    args = parser.parse_args()

    optimized_config = optimize(
        config_path=args.config,
        initial_projector_pitch=args.projector_pitch,
        initial_mirror_z=args.mirror_z,
        initial_mirror_pitch=args.mirror_pitch
    )

    if not args.dry_run:
        output_path = args.output if args.output else args.config
        save_config(optimized_config, output_path)
        print(f"\nSaved optimized config to: {output_path}")
    else:
        print("\nDry run - config not saved")


if __name__ == "__main__":
    main()
