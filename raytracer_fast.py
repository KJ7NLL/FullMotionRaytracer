"""
Numba-accelerated raytracer.

Uses JIT compilation for maximum performance on CPU.
"""

import numpy as np
from numba import njit, prange
from models.projector import Projector
from models.mirror import Mirror
from models.dome import Dome
from configs import global_config

BLACK_PIXEL_THRESHOLD = 0.01


@njit(fastmath=True)
def normalize_vec3(v):
    """Normalize a 3D vector."""
    norm = np.sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2])
    if norm > 1e-10:
        return v / norm
    return v


@njit(fastmath=True)
def dot3(a, b):
    """Dot product of two 3D vectors."""
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]


@njit(fastmath=True)
def cross3(a, b):
    """Cross product of two 3D vectors."""
    return np.array([
        a[1]*b[2] - a[2]*b[1],
        a[2]*b[0] - a[0]*b[2],
        a[0]*b[1] - a[1]*b[0]
    ], dtype=np.float32)


@njit(fastmath=True)
def reflect3(incident, normal):
    """Reflect incident vector across normal."""
    d = dot3(incident, normal)
    return np.array([
        incident[0] - 2.0*d*normal[0],
        incident[1] - 2.0*d*normal[1],
        incident[2] - 2.0*d*normal[2]
    ], dtype=np.float32)


@njit(fastmath=True)
def ray_sphere_intersect(origin, direction, center, radius):
    """
    Ray-sphere intersection.

    Returns (t, hit) where t is distance and hit is boolean.
    """
    oc = origin - center
    a = dot3(direction, direction)
    b = 2.0 * dot3(oc, direction)
    c = dot3(oc, oc) - radius * radius
    discriminant = b*b - 4*a*c

    if discriminant < 0:
        return np.inf, False

    sqrt_disc = np.sqrt(discriminant)
    inv_2a = 1.0 / (2.0 * a + 1e-10)
    t1 = (-b - sqrt_disc) * inv_2a
    t2 = (-b + sqrt_disc) * inv_2a

    if t1 > 1e-5:
        return t1, True
    if t2 > 1e-5:
        return t2, True
    return np.inf, False


@njit(parallel=True, fastmath=True, cache=True)
def trace_rays_kernel(
    proj_pos, central_dir, u_basis, v_basis, tan_half_fov, aspect,
    mirror_center, mirror_radius,
    dome_center, dome_radius,
    image_data, img_w, img_h,
    u_samples, v_samples,
    dome_h, dome_w,
    mirror_h, mirror_w,
    pole, pole_u, pole_v
):
    """
    Trace all rays for one projector. Parallelized over rays.

    Returns flat arrays of (dome_row, dome_col, color, valid) for accumulation.
    """
    n_rays = u_samples * v_samples

    # Output arrays
    dome_rows = np.empty(n_rays, dtype=np.int32)
    dome_cols = np.empty(n_rays, dtype=np.int32)
    dome_colors = np.empty((n_rays, 3), dtype=np.float32)
    dome_valid = np.zeros(n_rays, dtype=np.bool_)

    mirror_rows = np.empty(n_rays, dtype=np.int32)
    mirror_cols = np.empty(n_rays, dtype=np.int32)
    mirror_colors = np.empty((n_rays, 3), dtype=np.float32)
    mirror_valid = np.zeros(n_rays, dtype=np.bool_)

    for idx in prange(n_rays):
        iu = idx // v_samples
        iv = idx % v_samples

        # Sample coordinates [-1, 1]
        su = 2.0 * (iu + 0.5) / u_samples - 1.0
        sv = 2.0 * (iv + 0.5) / v_samples - 1.0

        # Ray direction
        dx = su * tan_half_fov * aspect
        dy = sv * tan_half_fov

        ray_dir = np.array([
            central_dir[0] + dx*u_basis[0] + dy*v_basis[0],
            central_dir[1] + dx*u_basis[1] + dy*v_basis[1],
            central_dir[2] + dx*u_basis[2] + dy*v_basis[2]
        ], dtype=np.float32)
        ray_dir = normalize_vec3(ray_dir)

        # Sample image color
        u_img = int((su + 1.0) * 0.5 * (img_w - 1))
        v_img = int((1.0 - sv) * 0.5 * (img_h - 1))
        if u_img < 0:
            u_img = 0
        if u_img >= img_w:
            u_img = img_w - 1
        if v_img < 0:
            v_img = 0
        if v_img >= img_h:
            v_img = img_h - 1

        color_r = image_data[v_img, u_img, 0]
        color_g = image_data[v_img, u_img, 1]
        color_b = image_data[v_img, u_img, 2]

        # Skip black pixels
        color_max = color_r
        if color_g > color_max:
            color_max = color_g
        if color_b > color_max:
            color_max = color_b
        if color_max < BLACK_PIXEL_THRESHOLD:
            continue

        # Intersect with mirror
        t_mirror, hit_mirror = ray_sphere_intersect(proj_pos, ray_dir, mirror_center, mirror_radius)
        if not hit_mirror:
            continue

        mirror_hit = np.array([
            proj_pos[0] + t_mirror * ray_dir[0],
            proj_pos[1] + t_mirror * ray_dir[1],
            proj_pos[2] + t_mirror * ray_dir[2]
        ], dtype=np.float32)

        # Mirror normal
        mirror_normal = normalize_vec3(mirror_hit - mirror_center)

        # Front face check
        if dot3(ray_dir, mirror_normal) >= 0:
            continue

        # Mirror texture mapping
        dir_hit = normalize_vec3(mirror_hit - mirror_center)
        dot_p = dot3(dir_hit, pole)
        if dot_p <= 0:
            continue

        phi_m = np.arccos(min(max(dot_p, 0.0), 1.0))
        theta_m = np.arctan2(dot3(dir_hit, pole_v), dot3(dir_hit, pole_u))
        u_tex_m = (theta_m + np.pi) / (2.0 * np.pi)
        v_tex_m = phi_m / np.pi

        col_m = int(u_tex_m * mirror_w)
        row_m = int(v_tex_m * mirror_h)
        if col_m < 0:
            col_m = 0
        if col_m >= mirror_w:
            col_m = mirror_w - 1
        if row_m < 0:
            row_m = 0
        if row_m >= mirror_h:
            row_m = mirror_h - 1

        mirror_rows[idx] = row_m
        mirror_cols[idx] = col_m
        mirror_colors[idx, 0] = color_r
        mirror_colors[idx, 1] = color_g
        mirror_colors[idx, 2] = color_b
        mirror_valid[idx] = True

        # Reflect ray
        reflected_dir = reflect3(ray_dir, mirror_normal)
        reflected_dir = normalize_vec3(reflected_dir)
        reflected_origin = np.array([
            mirror_hit[0] + 1e-4 * reflected_dir[0],
            mirror_hit[1] + 1e-4 * reflected_dir[1],
            mirror_hit[2] + 1e-4 * reflected_dir[2]
        ], dtype=np.float32)

        # Intersect with dome
        t_dome, hit_dome = ray_sphere_intersect(reflected_origin, reflected_dir, dome_center, dome_radius)
        if not hit_dome:
            continue

        dome_hit = np.array([
            reflected_origin[0] + t_dome * reflected_dir[0],
            reflected_origin[1] + t_dome * reflected_dir[1],
            reflected_origin[2] + t_dome * reflected_dir[2]
        ], dtype=np.float32)

        # Dome equirectangular mapping
        r = np.sqrt(dome_hit[0]**2 + dome_hit[1]**2 + dome_hit[2]**2)
        if r < 1e-5:
            continue

        theta_d = np.arctan2(dome_hit[0], -dome_hit[1])
        phi_d = np.arccos(min(max(dome_hit[2] / r, -1.0), 1.0))

        u_tex_d = (theta_d + np.pi) / (2.0 * np.pi)
        v_tex_d = phi_d / np.pi

        col_d = int(u_tex_d * dome_w)
        row_d = int(v_tex_d * dome_h)
        if col_d < 0:
            col_d = 0
        if col_d >= dome_w:
            col_d = dome_w - 1
        if row_d < 0:
            row_d = 0
        if row_d >= dome_h:
            row_d = dome_h - 1

        dome_rows[idx] = row_d
        dome_cols[idx] = col_d
        dome_colors[idx, 0] = color_r
        dome_colors[idx, 1] = color_g
        dome_colors[idx, 2] = color_b
        dome_valid[idx] = True

    return (dome_rows, dome_cols, dome_colors, dome_valid,
            mirror_rows, mirror_cols, mirror_colors, mirror_valid)


def get_ortho_basis(central_dir):
    """Get orthonormal basis vectors perpendicular to central_dir."""
    central_dir = central_dir / np.linalg.norm(central_dir)
    if np.abs(central_dir[2]) < 0.9:
        tmp = np.array([0, 0, 1], dtype=np.float32)
    else:
        tmp = np.array([0, 1, 0], dtype=np.float32)
    u = np.cross(central_dir, tmp)
    u = u / np.linalg.norm(u)
    v = np.cross(central_dir, u)
    v = v / np.linalg.norm(v)
    return u.astype(np.float32), v.astype(np.float32)


def compute_projection_vectorized(projectors: list, mirrors: list, dome: Dome) -> tuple:
    """
    Compute dome and mirror projections using numba-accelerated raytracing.

    Args:
        projectors: List of Projector objects
        mirrors: List of Mirror objects (spherical)
        dome: Dome object

    Returns:
        dome_image: Combined dome texture (H, W, 3)
        mirror_images: List of mirror textures
    """
    num_projectors = len(projectors)
    u_samples = int(global_config.sampling['projector_rays_u_samples'])
    v_samples = int(global_config.sampling['projector_rays_v_samples'])
    dome_h = int(global_config.sampling['dome_img_height'])
    dome_w = int(global_config.sampling['dome_img_width'])
    mirror_h = int(global_config.sampling['mirror_tex_height'])
    mirror_w = int(global_config.sampling['mirror_tex_width'])
    dome_size = dome_h * dome_w
    mirror_size = mirror_h * mirror_w

    dome_center = np.asarray(dome.center, dtype=np.float32)

    # Accumulators (flat for bincount)
    dome_hits_flat = np.zeros(dome_size, dtype=np.int64)
    dome_colors_flat = np.zeros((dome_size, 3), dtype=np.float64)
    mirror_images = []

    for i in range(num_projectors):
        projector = projectors[i]
        mirror = mirrors[i]

        proj_pos = np.asarray(projector.position, dtype=np.float32)
        central_dir = np.asarray(projector.orientation, dtype=np.float32)
        central_dir = central_dir / np.linalg.norm(central_dir)
        mirror_center = np.asarray(mirror.position, dtype=np.float32)

        u_basis, v_basis = get_ortho_basis(central_dir)
        tan_half_fov = np.float32(np.tan(projector.vert_fov_rad / 2))

        pole = -central_dir
        pole_u, pole_v = get_ortho_basis(pole)

        image_data = projector.image_data[:, :, :3].astype(np.float32)

        # Trace rays
        (d_rows, d_cols, d_colors, d_valid,
         m_rows, m_cols, m_colors, m_valid) = trace_rays_kernel(
            proj_pos, central_dir, u_basis, v_basis,
            tan_half_fov, np.float32(projector.image_aspect),
            mirror_center, np.float32(mirror.radius),
            dome_center, np.float32(dome.radius),
            image_data, projector.image_width, projector.image_height,
            u_samples, v_samples,
            dome_h, dome_w,
            mirror_h, mirror_w,
            pole, pole_u, pole_v
        )

        # Accumulate dome
        n_valid_d = np.sum(d_valid)
        print(f"  Projector {i}: {n_valid_d} valid dome hits")

        if n_valid_d > 0:
            flat_idx = d_rows[d_valid].astype(np.int64) * dome_w + d_cols[d_valid].astype(np.int64)
            dome_hits_flat += np.bincount(flat_idx, minlength=dome_size)
            for c in range(3):
                dome_colors_flat[:, c] += np.bincount(
                    flat_idx, weights=d_colors[d_valid, c], minlength=dome_size
                )

        # Mirror image
        m_img = np.zeros((mirror_h, mirror_w, 3), dtype=np.float32)
        n_valid_m = np.sum(m_valid)
        if n_valid_m > 0:
            flat_idx_m = m_rows[m_valid].astype(np.int64) * mirror_w + m_cols[m_valid].astype(np.int64)
            m_hits = np.bincount(flat_idx_m, minlength=mirror_size)
            m_colors_flat = np.zeros((mirror_size, 3), dtype=np.float64)
            for c in range(3):
                m_colors_flat[:, c] = np.bincount(
                    flat_idx_m, weights=m_colors[m_valid, c], minlength=mirror_size
                )
            mask = m_hits > 0
            m_img_flat = m_img.reshape(-1, 3)
            m_img_flat[mask] = (m_colors_flat[mask] / m_hits[mask, np.newaxis]).astype(np.float32)

        mirror_images.append(m_img)

    # Normalize dome
    dome_image = np.zeros((dome_h, dome_w, 3), dtype=np.float32)
    mask = dome_hits_flat > 0
    dome_image_flat = dome_image.reshape(-1, 3)
    dome_image_flat[mask] = (dome_colors_flat[mask] / dome_hits_flat[mask, np.newaxis]).astype(np.float32)
    dome_image = np.clip(dome_image, 0, 1)

    print(f"Total dome hits: {np.sum(dome_hits_flat)}")

    return dome_image, mirror_images
