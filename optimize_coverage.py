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
from ruamel.yaml import YAML
from scipy.optimize import differential_evolution
from dataclasses import dataclass
from typing import List, Tuple
import argparse
import multiprocessing as mp
from functools import partial
import copy


@dataclass
class OptimizationConfig:
    """Configuration for optimization."""
    projector_width: int = 256
    projector_height: int = 144
    upper_half_weight: float = 4.0
    mirror_z_weight: float = 0.1  # Bonus for lower Z (less important than upper coverage)


def get_yaml_instance() -> YAML:
    """Create configured YAML instance for round-trip preservation."""
    yml = YAML()
    yml.preserve_quotes = True
    yml.default_flow_style = False
    yml.width = 4096  # Prevent line wrapping
    return yml


def load_config(config_path: str = 'config.yaml') -> Tuple[dict, YAML]:
    """
    Load configuration from YAML file with format preservation.

    Returns:
        config: Configuration dictionary (ruamel.yaml CommentedMap)
        yml: YAML instance for saving
    """
    yml = get_yaml_instance()
    with open(config_path, 'r') as f:
        return yml.load(f), yml


def save_config(config: dict, config_path: str, yml: YAML) -> None:
    """Save configuration to YAML file preserving original format."""
    with open(config_path, 'w') as f:
        yml.dump(config, f)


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


def extract_current_params(config: dict) -> Tuple[float, float, float]:
    """
    Extract current optimization parameters from config.

    Returns:
        (projector_pitch_deg, flat_mirror_z, flat_mirror_pitch_deg)
    """
    # Get first projector orientation to compute pitch
    projectors = get_projectors(config)
    if projectors:
        orientation = np.array(projectors[0]['orientation'])
        proj_pitch = np.degrees(np.arcsin(orientation[2] / np.linalg.norm(orientation)))
    else:
        proj_pitch = 15.0

    # Get first flat mirror Z and normal to compute pitch
    flat_mirrors = get_flat_mirrors(config)
    if flat_mirrors:
        mirror_z = flat_mirrors[0]['position'][2]
        normal = np.array(flat_mirrors[0]['normal'])
        mirror_pitch = np.degrees(np.arcsin(normal[2] / np.linalg.norm(normal)))
    else:
        mirror_z = -0.1
        mirror_pitch = 8.0

    return proj_pitch, mirror_z, mirror_pitch


def apply_parameters(
    config: dict,
    projector_pitch_deg: float,
    flat_mirror_z: float,
    flat_mirror_pitch_deg: float,
    in_place: bool = False
) -> dict:
    """
    Apply optimization parameters to config.

    Args:
        config: Configuration dictionary
        projector_pitch_deg: Pitch angle for all projectors (degrees from horizontal)
        flat_mirror_z: Z position for all flat mirrors
        flat_mirror_pitch_deg: Pitch angle for all flat mirrors (degrees, affects normal z)
        in_place: If True, modify config in-place (for final save with ruamel.yaml).
                  If False, work on a deep copy (for optimization iterations).

    Returns:
        Modified config dictionary
    """
    if not in_place:
        config = copy.deepcopy(config)

    # Set viewer position to dome center for optimization
    dome_center = [0.0, 0.0, 0.0]
    for obj in config.get('objects', []):
        if obj.get('type') == 'sphere' and obj.get('inside', False):
            pos = obj.get('position', [0.0, 0.0, 0.0])
            dome_center = [float(pos[0]), float(pos[1]), float(pos[2])]
            break

    # Update viewer_position in-place to preserve formatting
    for i in range(3):
        config['viewer_position'][i] = dome_center[i]

    projectors = get_projectors(config)
    for proj in projectors:
        pos = np.array(proj['position'])

        # Compute horizontal direction pointing outward from center (toward flat mirrors)
        horizontal_dir = pos[:2]
        horizontal_dir = horizontal_dir / (np.linalg.norm(horizontal_dir) + 1e-10)

        # Apply pitch: rotate from horizontal toward +z
        pitch_rad = np.radians(projector_pitch_deg)
        orientation = normalize(np.array([
            horizontal_dir[0] * np.cos(pitch_rad),
            horizontal_dir[1] * np.cos(pitch_rad),
            np.sin(pitch_rad)
        ]))

        # Update in-place to preserve ruamel.yaml formatting
        for i in range(3):
            proj['orientation'][i] = float(orientation[i])

    flat_mirrors = get_flat_mirrors(config)
    for plane in flat_mirrors:
        # Update z position in-place
        plane['position'][2] = float(flat_mirror_z)

        # Compute base normal (pointing inward horizontally)
        pos = np.array(plane['position'][:2])
        base_normal_xy = -pos / (np.linalg.norm(pos) + 1e-10)

        # Apply pitch: tilt normal upward
        pitch_rad = np.radians(flat_mirror_pitch_deg)
        normal = normalize(np.array([
            base_normal_xy[0] * np.cos(pitch_rad),
            base_normal_xy[1] * np.cos(pitch_rad),
            np.sin(pitch_rad)
        ]))

        # Update in-place to preserve ruamel.yaml formatting
        for i in range(3):
            plane['normal'][i] = float(normal[i])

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
    target_mirror_center: np.ndarray,
    target_mirror_radius: float
) -> Tuple[np.ndarray, bool]:
    """
    Trace ray through flat mirror to a specific spherical mirror.

    Only counts hits on the target mirror (nearest to projector).

    Args:
        ray_origin: Ray start position
        ray_dir: Ray direction
        flat_mirrors: List of flat mirror objects
        target_mirror_center: Center of the target spherical mirror
        target_mirror_radius: Radius of the target spherical mirror

    Returns:
        hit_point: Point on target spherical mirror (or None)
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

    # Check only the target spherical mirror
    t, hit_point = intersect_ray_sphere(
        reflected_origin, reflected_dir, target_mirror_center, target_mirror_radius
    )
    if hit_point is not None:
        is_upper = hit_point[2] > target_mirror_center[2]
        return hit_point, is_upper

    return None, False


def process_projector_row(
    args: Tuple[int, dict, List[dict], np.ndarray, float, np.ndarray, float, int]
) -> Tuple[int, int]:
    """Process a single row for a projector. Returns (hits, upper_hits)."""
    (row, proj_data, flat_mirrors, target_mirror_center, target_mirror_radius,
     dome_center, dome_radius, width) = args

    pos = proj_data['pos']
    orientation = proj_data['orientation']
    u_axis = proj_data['u_axis']
    v_axis = proj_data['v_axis']
    tan_half_fov_h = proj_data['tan_half_fov_h']
    tan_half_fov_v = proj_data['tan_half_fov_v']
    height = proj_data['height']

    hits = 0
    upper_hits = 0

    for col in range(width):
        proj_u = (col + 0.5) / width
        proj_v = (row + 0.5) / height

        ndc_u = proj_u * 2.0 - 1.0
        ndc_v = 1.0 - proj_v * 2.0

        local_x = ndc_u * tan_half_fov_h
        local_y = ndc_v * tan_half_fov_v

        ray_dir = normalize(orientation + local_x * u_axis + local_y * v_axis)

        hit_point, is_upper = trace_ray_to_spherical_mirror(
            pos, ray_dir, flat_mirrors, target_mirror_center, target_mirror_radius
        )

        if hit_point is not None:
            mirror_normal = normalize(hit_point - target_mirror_center)
            reflected_dir = reflect_ray(ray_dir, mirror_normal)
            reflected_origin = hit_point + reflected_dir * 0.001

            t_dome, dome_hit = intersect_ray_sphere(
                reflected_origin, reflected_dir, dome_center, dome_radius, inside=True
            )

            if dome_hit is not None:
                hits += 1
                if is_upper:
                    upper_hits += 1

    return hits, upper_hits


def compute_coverage(
    config: dict,
    opt_config: OptimizationConfig
) -> Tuple[float, float, float]:
    """
    Compute coverage percentage for given configuration using parallel processing.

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

    width = opt_config.projector_width
    height = opt_config.projector_height

    total_rays = 0
    total_hits = 0
    upper_hits = 0

    num_workers = mp.cpu_count()

    for proj in projectors:
        pos = np.array(proj['position'])
        orientation = normalize(np.array(proj['orientation']))
        throw_ratio = proj.get('throw_ratio', 1.2)
        aspect = proj.get('image_aspect', 1.7778)

        vert_fov_rad = 2.0 * np.arctan(1.0 / (2.0 * throw_ratio * aspect))
        tan_half_fov_v = np.tan(vert_fov_rad / 2.0)
        tan_half_fov_h = tan_half_fov_v * aspect

        world_up = np.array([0, 0, 1])
        u_axis = np.cross(world_up, orientation)
        if np.linalg.norm(u_axis) < 0.001:
            u_axis = np.array([1, 0, 0])
        else:
            u_axis = normalize(u_axis)
        v_axis = normalize(np.cross(orientation, u_axis))

        # Find nearest spherical mirror to this projector
        target_mirror = None
        min_dist = np.inf
        for mirror in spherical_mirrors:
            mirror_pos = np.array(mirror['position'])
            dist = np.linalg.norm(pos - mirror_pos)
            if dist < min_dist:
                min_dist = dist
                target_mirror = mirror

        if target_mirror is None:
            continue

        target_mirror_center = np.array(target_mirror['position'])
        target_mirror_radius = target_mirror['radius']

        proj_data = {
            'pos': pos,
            'orientation': orientation,
            'u_axis': u_axis,
            'v_axis': v_axis,
            'tan_half_fov_h': tan_half_fov_h,
            'tan_half_fov_v': tan_half_fov_v,
            'height': height
        }

        args_list = [
            (row, proj_data, flat_mirrors, target_mirror_center, target_mirror_radius,
             dome_center, dome_radius, width)
            for row in range(height)
        ]

        with mp.Pool(num_workers) as pool:
            results = pool.map(process_projector_row, args_list)

        for hits, upper in results:
            total_hits += hits
            upper_hits += upper

        total_rays += width * height

    if total_rays == 0:
        return 0.0, 0.0, 0.0

    total_coverage = 100.0 * total_hits / total_rays
    upper_coverage = 100.0 * upper_hits / total_rays
    weighted_coverage = total_coverage + opt_config.upper_half_weight * upper_coverage

    return total_coverage, upper_coverage, weighted_coverage


def objective_function(
    params: np.ndarray,
    config: dict,
    opt_config: OptimizationConfig
) -> float:
    """
    Objective function for optimization (to minimize).

    Combines coverage with Z-height penalty. Lower Z is better.

    Args:
        params: [projector_pitch_deg, flat_mirror_z, flat_mirror_pitch_deg]
        config: Base configuration
        opt_config: Optimization configuration

    Returns:
        Negative weighted score (for minimization)
    """
    projector_pitch_deg = params[0]
    flat_mirror_z = params[1]
    flat_mirror_pitch_deg = params[2]

    modified_config = apply_parameters(
        config, projector_pitch_deg, flat_mirror_z, flat_mirror_pitch_deg
    )

    total_cov, upper_cov, weighted_cov = compute_coverage(modified_config, opt_config)

    # Z penalty: lower Z (more negative) is better
    # Negate so that lower Z gives positive contribution
    # Scale by 100 to match coverage percentage scale
    z_bonus = -opt_config.mirror_z_weight * flat_mirror_z * 100.0

    final_score = weighted_cov + z_bonus

    print(f"  pitch={projector_pitch_deg:6.2f}° z={flat_mirror_z:6.3f} "
          f"mirror_pitch={flat_mirror_pitch_deg:6.2f}° -> "
          f"total={total_cov:5.1f}% upper={upper_cov:5.1f}% z_bonus={z_bonus:+5.1f} "
          f"final={final_score:5.1f}")

    return -final_score


def optimize(
    config_path: str = 'config.yaml',
    initial_projector_pitch: float = None,
    initial_mirror_z: float = None,
    initial_mirror_pitch: float = None
) -> Tuple[dict, YAML]:
    """
    Run optimization to find optimal parameters.

    Args:
        config_path: Path to config file
        initial_projector_pitch: Override pitch (None = read from config)
        initial_mirror_z: Override Z (None = read from config)
        initial_mirror_pitch: Override mirror pitch (None = read from config)

    Returns:
        Tuple of (optimized config, YAML instance for saving)
    """
    config, yml = load_config(config_path)
    opt_config = OptimizationConfig()

    # Extract current values from config as defaults
    cfg_pitch, cfg_z, cfg_mirror_pitch = extract_current_params(config)

    initial_params = np.array([
        initial_projector_pitch if initial_projector_pitch is not None else cfg_pitch,
        initial_mirror_z if initial_mirror_z is not None else cfg_z,
        initial_mirror_pitch if initial_mirror_pitch is not None else cfg_mirror_pitch
    ])

    print("Starting coverage optimization...")
    print(f"Resolution: {opt_config.projector_width}x{opt_config.projector_height}")
    print(f"Upper half weight: {opt_config.upper_half_weight}")
    print(f"Mirror Z weight: {opt_config.mirror_z_weight}")
    print()

    # Parameter bounds: (projector_pitch, flat_mirror_z, flat_mirror_pitch)
    bounds = [
        (0.0, 45.0),    # projector pitch: 0° to 45°
        (-0.5, 0.0),    # flat mirror Z: -0.5m to 0m (below origin)
        (-20.0, 45.0),  # flat mirror pitch: -20° to 45°
    ]

    print("Initial parameters:")
    objective_function(initial_params, config, opt_config)
    print()

    print("Optimizing with Differential Evolution (global)...")
    print(f"Bounds: pitch={bounds[0]}, z={bounds[1]}, mirror_pitch={bounds[2]}")
    result = differential_evolution(
        objective_function,
        bounds=bounds,
        args=(config, opt_config),
        maxiter=10000,
        popsize=10,
        mutation=(0.5, 1.0),
        recombination=0.7,
        seed=42,
        disp=True,
        polish=False
    )

    print()
    print("Optimization complete.")
    print(f"Final parameters:")
    print(f"  Projector pitch: {result.x[0]:.2f}°")
    print(f"  Flat mirror Z: {result.x[1]:.3f}")
    print(f"  Flat mirror pitch: {result.x[2]:.2f}°")
    print(f"  Weighted coverage: {-result.fun:.1f}")

    # Apply final parameters in-place to preserve ruamel.yaml formatting
    apply_parameters(
        config, result.x[0], result.x[1], result.x[2], in_place=True
    )

    return config, yml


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
        default=None,
        help='Initial projector pitch in degrees (default: from config)'
    )
    parser.add_argument(
        '--mirror-z', '-z',
        type=float,
        default=None,
        help='Initial flat mirror Z position (default: from config)'
    )
    parser.add_argument(
        '--mirror-pitch', '-m',
        type=float,
        default=None,
        help='Initial flat mirror pitch in degrees (default: from config)'
    )
    parser.add_argument(
        '--dry-run', '-n',
        action='store_true',
        help='Do not save results'
    )

    args = parser.parse_args()

    optimized_config, yml = optimize(
        config_path=args.config,
        initial_projector_pitch=args.projector_pitch,
        initial_mirror_z=args.mirror_z,
        initial_mirror_pitch=args.mirror_pitch
    )

    if not args.dry_run:
        output_path = args.output if args.output else args.config
        save_config(optimized_config, output_path, yml)
        print(f"\nSaved optimized config to: {output_path}")
    else:
        print("\nDry run - config not saved")


if __name__ == "__main__":
    main()
