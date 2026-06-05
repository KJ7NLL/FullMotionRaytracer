"""
Numba-accelerated raytracer with multi-bounce reflections.

Uses JIT compilation for maximum performance.
Supports arbitrary scene objects with reflectivity.
"""

import numpy as np
from numba import njit, prange
from configs import global_config, Projector
from models.scene_object import Sphere, Plane, Mesh

BLACK_PIXEL_THRESHOLD = 0.01
EPSILON = np.float32(1e-5)
NO_HIT = np.float32(1e30)


@njit(fastmath=True, cache=True)
def normalize_vec3(v):
    """Normalize a 3D vector."""
    norm = np.sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2])
    if norm > 1e-10:
        return v / norm
    return v


@njit(fastmath=True, cache=True)
def dot3(a, b):
    """Dot product of two 3D vectors."""
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]


@njit(fastmath=True, cache=True)
def cross3(a, b):
    """Cross product of two 3D vectors."""
    return np.array([
        a[1]*b[2] - a[2]*b[1],
        a[2]*b[0] - a[0]*b[2],
        a[0]*b[1] - a[1]*b[0]
    ], dtype=np.float32)


@njit(fastmath=True, cache=True)
def reflect3(incident, normal):
    """Reflect incident vector across normal."""
    d = dot3(incident, normal)
    return np.array([
        incident[0] - 2.0*d*normal[0],
        incident[1] - 2.0*d*normal[1],
        incident[2] - 2.0*d*normal[2]
    ], dtype=np.float32)


@njit(fastmath=True, cache=True)
def mat3_vec3_mult(m, v):
    """Multiply 3x3 matrix by 3-vector."""
    return np.array([
        m[0, 0]*v[0] + m[0, 1]*v[1] + m[0, 2]*v[2],
        m[1, 0]*v[0] + m[1, 1]*v[1] + m[1, 2]*v[2],
        m[2, 0]*v[0] + m[2, 1]*v[1] + m[2, 2]*v[2]
    ], dtype=np.float32)


@njit(fastmath=True, cache=True)
def ray_sphere_intersect(origin, direction, center, radius, inside):
    """
    Ray-sphere intersection.

    Args:
        inside: If True, return inside intersection (for domes)

    Returns (t, normal) or (NO_HIT, zeros)
    """
    oc = origin - center
    a = dot3(direction, direction)
    b = np.float32(2.0) * dot3(oc, direction)
    c = dot3(oc, oc) - radius * radius
    discriminant = b*b - np.float32(4.0)*a*c

    if discriminant < 0:
        return NO_HIT, np.zeros(3, dtype=np.float32)

    sqrt_disc = np.sqrt(discriminant)
    inv_2a = np.float32(1.0) / (np.float32(2.0) * a + np.float32(1e-10))
    t1 = (-b - sqrt_disc) * inv_2a
    t2 = (-b + sqrt_disc) * inv_2a

    if inside:
        # Want the far intersection (inside sphere)
        t = t2 if t2 > EPSILON else t1
    else:
        # Want the near intersection (outside sphere)
        t = t1 if t1 > EPSILON else t2

    if t < EPSILON:
        return NO_HIT, np.zeros(3, dtype=np.float32)

    hit_pos = np.array([
        origin[0] + t * direction[0],
        origin[1] + t * direction[1],
        origin[2] + t * direction[2]
    ], dtype=np.float32)

    if inside:
        # Normal points inward
        normal = normalize_vec3(center - hit_pos)
    else:
        # Normal points outward
        normal = normalize_vec3(hit_pos - center)

    # Front face check for outside spheres
    if not inside and dot3(direction, normal) >= 0:
        return NO_HIT, np.zeros(3, dtype=np.float32)

    return np.float32(t), normal


@njit(fastmath=True, cache=True)
def ray_ellipsoid_intersect(origin, direction, center, radii, to_local_rot, to_global_rot, inside):
    """
    Ray-ellipsoid intersection with rotation support.

    The ellipsoid is defined by radii (rx, ry, rz) in local coordinates.
    Rotation matrices transform between world and local space.

    Algorithm:
        1. Transform ray to local space (centered at origin)
        2. Scale to unit sphere space (divide by radii)
        3. Intersect with unit sphere
        4. Transform hit point and normal back to world space

    Args:
        origin: Ray origin in world space
        direction: Ray direction in world space
        center: Ellipsoid center in world space
        radii: (rx, ry, rz) ellipsoid radii
        to_local_rot: 3x3 rotation matrix (world to local)
        to_global_rot: 3x3 rotation matrix (local to world)
        inside: If True, return inside intersection (for domes)

    Returns (t, normal) or (NO_HIT, zeros)
    """
    # Transform ray to local space centered at ellipsoid
    oc_world = origin - center
    oc_local = mat3_vec3_mult(to_local_rot, oc_world)
    dir_local = mat3_vec3_mult(to_local_rot, direction)

    # Scale to unit sphere space (divide positions by radii)
    inv_radii = np.array([
        np.float32(1.0) / radii[0],
        np.float32(1.0) / radii[1],
        np.float32(1.0) / radii[2]
    ], dtype=np.float32)

    oc_scaled = np.array([
        oc_local[0] * inv_radii[0],
        oc_local[1] * inv_radii[1],
        oc_local[2] * inv_radii[2]
    ], dtype=np.float32)

    dir_scaled = np.array([
        dir_local[0] * inv_radii[0],
        dir_local[1] * inv_radii[1],
        dir_local[2] * inv_radii[2]
    ], dtype=np.float32)

    # Ray-unit-sphere intersection in scaled space
    a = dot3(dir_scaled, dir_scaled)
    b = np.float32(2.0) * dot3(oc_scaled, dir_scaled)
    c = dot3(oc_scaled, oc_scaled) - np.float32(1.0)
    discriminant = b*b - np.float32(4.0)*a*c

    if discriminant < 0:
        return NO_HIT, np.zeros(3, dtype=np.float32)

    sqrt_disc = np.sqrt(discriminant)
    inv_2a = np.float32(1.0) / (np.float32(2.0) * a + np.float32(1e-10))
    t1 = (-b - sqrt_disc) * inv_2a
    t2 = (-b + sqrt_disc) * inv_2a

    if inside:
        t = t2 if t2 > EPSILON else t1
    else:
        t = t1 if t1 > EPSILON else t2

    if t < EPSILON:
        return NO_HIT, np.zeros(3, dtype=np.float32)

    # Hit point in world space
    hit_pos = np.array([
        origin[0] + t * direction[0],
        origin[1] + t * direction[1],
        origin[2] + t * direction[2]
    ], dtype=np.float32)

    # Compute normal: gradient of ellipsoid equation (x²/rx² + y²/ry² + z²/rz² = 1)
    # Gradient in local space: (2x/rx², 2y/ry², 2z/rz²)
    hit_local = mat3_vec3_mult(to_local_rot, hit_pos - center)
    normal_local = np.array([
        hit_local[0] * inv_radii[0] * inv_radii[0],
        hit_local[1] * inv_radii[1] * inv_radii[1],
        hit_local[2] * inv_radii[2] * inv_radii[2]
    ], dtype=np.float32)

    # Transform normal to world space and normalize
    normal_world = mat3_vec3_mult(to_global_rot, normal_local)

    if inside:
        normal = normalize_vec3(-normal_world)
    else:
        normal = normalize_vec3(normal_world)

    # Front face check for outside ellipsoids
    if not inside and dot3(direction, normal) >= 0:
        return NO_HIT, np.zeros(3, dtype=np.float32)

    return np.float32(t), normal


@njit(fastmath=True, cache=True)
def ray_plane_intersect(origin, direction, plane_pos, plane_normal, half_w, half_h, u_axis, v_axis):
    """Ray-plane intersection for rectangular plane."""
    denom = dot3(direction, plane_normal)

    if abs(denom) < EPSILON:
        return NO_HIT, np.zeros(3, dtype=np.float32)

    t = dot3(plane_pos - origin, plane_normal) / denom

    if t < EPSILON:
        return NO_HIT, np.zeros(3, dtype=np.float32)

    hit_pos = np.array([
        origin[0] + t * direction[0],
        origin[1] + t * direction[1],
        origin[2] + t * direction[2]
    ], dtype=np.float32)

    local_pos = hit_pos - plane_pos
    u_coord = dot3(local_pos, u_axis)
    v_coord = dot3(local_pos, v_axis)

    if abs(u_coord) > half_w or abs(v_coord) > half_h:
        return NO_HIT, np.zeros(3, dtype=np.float32)

    normal = np.array([plane_normal[0], plane_normal[1], plane_normal[2]], dtype=np.float32)

    return np.float32(t), normal


@njit(fastmath=True, cache=True)
def ray_triangle_intersect(origin, direction, v0, v1, v2):
    """Ray-triangle intersection using Möller-Trumbore algorithm."""
    edge1 = v1 - v0
    edge2 = v2 - v0
    h = cross3(direction, edge2)
    a = dot3(edge1, h)

    if abs(a) < EPSILON:
        return NO_HIT

    f = np.float32(1.0) / a
    s = origin - v0
    u = f * dot3(s, h)

    if u < 0.0 or u > 1.0:
        return NO_HIT

    q = cross3(s, edge1)
    v = f * dot3(direction, q)

    if v < 0.0 or u + v > 1.0:
        return NO_HIT

    t = f * dot3(edge2, q)

    if t > EPSILON:
        return np.float32(t)
    return NO_HIT


@njit(fastmath=True, cache=True)
def ray_aabb_intersect_inline(ox, oy, oz, inv_dx, inv_dy, inv_dz,
                               bmin_x, bmin_y, bmin_z, bmax_x, bmax_y, bmax_z):
    """Ray-AABB intersection test without array allocation."""
    t1 = (bmin_x - ox) * inv_dx
    t2 = (bmax_x - ox) * inv_dx
    t3 = (bmin_y - oy) * inv_dy
    t4 = (bmax_y - oy) * inv_dy
    t5 = (bmin_z - oz) * inv_dz
    t6 = (bmax_z - oz) * inv_dz

    tmin = max(max(min(t1, t2), min(t3, t4)), min(t5, t6))
    tmax = min(min(max(t1, t2), max(t3, t4)), max(t5, t6))

    return tmax >= tmin and tmax > 0


@njit(fastmath=True, cache=True)
def ray_aabb_intersect(origin, direction, box_min, box_max):
    """Ray-AABB intersection test."""
    inv_dir = np.array([
        np.float32(1.0) / (direction[0] + np.float32(1e-10)),
        np.float32(1.0) / (direction[1] + np.float32(1e-10)),
        np.float32(1.0) / (direction[2] + np.float32(1e-10))
    ], dtype=np.float32)

    t1 = (box_min[0] - origin[0]) * inv_dir[0]
    t2 = (box_max[0] - origin[0]) * inv_dir[0]
    t3 = (box_min[1] - origin[1]) * inv_dir[1]
    t4 = (box_max[1] - origin[1]) * inv_dir[1]
    t5 = (box_min[2] - origin[2]) * inv_dir[2]
    t6 = (box_max[2] - origin[2]) * inv_dir[2]

    tmin = max(max(min(t1, t2), min(t3, t4)), min(t5, t6))
    tmax = min(min(max(t1, t2), max(t3, t4)), max(t5, t6))

    return tmax >= tmin and tmax > 0


@njit(fastmath=True, cache=True)
def intersect_bvh(origin, direction, bvh_nodes, tri_indices, tri_v0, tri_v1, tri_v2, tri_normals, best_t):
    """Traverse BVH to find closest triangle intersection."""
    if len(bvh_nodes) == 0:
        return NO_HIT, np.zeros(3, dtype=np.float32), -1

    closest_t = best_t
    closest_normal_x = np.float32(0.0)
    closest_normal_y = np.float32(0.0)
    closest_normal_z = np.float32(0.0)
    closest_idx = -1

    # Precompute inverse direction
    ox, oy, oz = origin[0], origin[1], origin[2]
    dx, dy, dz = direction[0], direction[1], direction[2]
    inv_dx = np.float32(1.0) / (dx + np.float32(1e-10))
    inv_dy = np.float32(1.0) / (dy + np.float32(1e-10))
    inv_dz = np.float32(1.0) / (dz + np.float32(1e-10))

    # Stack-based traversal (fixed-size stack)
    stack = np.empty(64, dtype=np.int32)
    stack_ptr = 1
    stack[0] = 0

    while stack_ptr > 0:
        stack_ptr -= 1
        node_idx = stack[stack_ptr]

        node = bvh_nodes[node_idx]

        # AABB test without array allocation
        if not ray_aabb_intersect_inline(
            ox, oy, oz, inv_dx, inv_dy, inv_dz,
            node[0], node[1], node[2], node[3], node[4], node[5]
        ):
            continue

        child1 = np.int32(node[6])
        child2 = np.int32(node[7])

        # Leaf node (positive indices = triangle range)
        if child1 >= 0:
            for i in range(child1, child2):
                tri_idx = tri_indices[i]
                t = ray_triangle_intersect(origin, direction, tri_v0[tri_idx], tri_v1[tri_idx], tri_v2[tri_idx])
                if t < closest_t:
                    closest_t = t
                    n = tri_normals[tri_idx]
                    if dx*n[0] + dy*n[1] + dz*n[2] > 0:
                        closest_normal_x = -n[0]
                        closest_normal_y = -n[1]
                        closest_normal_z = -n[2]
                    else:
                        closest_normal_x = n[0]
                        closest_normal_y = n[1]
                        closest_normal_z = n[2]
                    closest_idx = tri_idx
        else:
            # Internal node - push children
            if stack_ptr < 62:
                stack[stack_ptr] = -child1 - 1
                stack[stack_ptr + 1] = -child2 - 1
                stack_ptr += 2

    return closest_t, np.array([closest_normal_x, closest_normal_y, closest_normal_z], dtype=np.float32), closest_idx


# Hit type constants
HIT_NONE = np.int32(0)
HIT_SPHERE = np.int32(1)
HIT_PLANE = np.int32(2)
HIT_MESH = np.int32(3)


@njit(fastmath=True, cache=False)
def find_closest_hit(
    origin, direction,
    # Spheres/Ellipsoids: (center, radii, rotations, reflectivity, inside)
    sphere_centers, sphere_radii, sphere_all_radii, sphere_to_local, sphere_to_global,
    sphere_reflectivities, sphere_inside, sphere_is_ellipsoid, n_spheres,
    # Planes: (pos, normal, half_size, u_axis, v_axis, reflectivity)
    plane_positions, plane_normals, plane_half_sizes, plane_u_axes, plane_v_axes, plane_reflectivities, n_planes,
    # Meshes: flat triangle arrays
    mesh_tri_v0, mesh_tri_v1, mesh_tri_v2, mesh_tri_normals,
    mesh_reflectivities, mesh_offsets, n_meshes
):
    """Find closest intersection with any scene object.

    Returns: (t, normal, reflectivity, hit_type, hit_index)
        hit_type: HIT_NONE, HIT_SPHERE, HIT_PLANE, or HIT_MESH
        hit_index: index of hit object (triangle index for mesh)
    """
    closest_t = NO_HIT
    hit_normal = np.zeros(3, dtype=np.float32)
    hit_reflectivity = np.float32(0.0)
    hit_type = np.int32(0)  # HIT_NONE
    hit_index = np.int32(-1)

    # Check spheres/ellipsoids (hit_type = 1)
    for i in range(n_spheres):
        if sphere_is_ellipsoid[i]:
            t, normal = ray_ellipsoid_intersect(
                origin, direction,
                sphere_centers[i], sphere_all_radii[i],
                sphere_to_local[i], sphere_to_global[i],
                sphere_inside[i]
            )
        else:
            t, normal = ray_sphere_intersect(
                origin, direction,
                sphere_centers[i], sphere_radii[i], sphere_inside[i]
            )
        if t < closest_t:
            closest_t = t
            hit_normal = normal
            hit_reflectivity = sphere_reflectivities[i]
            hit_type = np.int32(1)  # HIT_SPHERE
            hit_index = np.int32(i)

    # Check planes (hit_type = 2)
    for i in range(n_planes):
        t, normal = ray_plane_intersect(
            origin, direction,
            plane_positions[i], plane_normals[i],
            plane_half_sizes[i, 0], plane_half_sizes[i, 1],
            plane_u_axes[i], plane_v_axes[i]
        )
        if t < closest_t:
            closest_t = t
            hit_normal = normal
            hit_reflectivity = plane_reflectivities[i]
            hit_type = np.int32(2)  # HIT_PLANE
            hit_index = np.int32(i)

    return closest_t, hit_normal, hit_reflectivity, hit_type, hit_index


@njit(fastmath=True, cache=True)
def find_closest_hit_with_bvh(
    origin, direction,
    # Spheres/Ellipsoids
    sphere_centers, sphere_radii, sphere_all_radii, sphere_to_local, sphere_to_global,
    sphere_reflectivities, sphere_inside, sphere_is_ellipsoid, n_spheres,
    # Planes
    plane_positions, plane_normals, plane_half_sizes, plane_u_axes, plane_v_axes, plane_reflectivities, n_planes,
    # Meshes with BVH
    mesh_tri_v0, mesh_tri_v1, mesh_tri_v2, mesh_tri_normals,
    mesh_reflectivities, tri_to_mesh,
    bvh_nodes, bvh_tri_indices, n_meshes
):
    """Find closest intersection using BVH for mesh acceleration.

    Returns: (t, normal, reflectivity, hit_type, hit_index)
    """
    closest_t = NO_HIT
    hit_normal = np.zeros(3, dtype=np.float32)
    hit_reflectivity = np.float32(0.0)
    hit_type = np.int32(0)
    hit_index = np.int32(-1)

    # Check spheres/ellipsoids
    for i in range(n_spheres):
        if sphere_is_ellipsoid[i]:
            t, normal = ray_ellipsoid_intersect(
                origin, direction,
                sphere_centers[i], sphere_all_radii[i],
                sphere_to_local[i], sphere_to_global[i],
                sphere_inside[i]
            )
        else:
            t, normal = ray_sphere_intersect(
                origin, direction,
                sphere_centers[i], sphere_radii[i], sphere_inside[i]
            )
        if t < closest_t:
            closest_t = t
            hit_normal = normal
            hit_reflectivity = sphere_reflectivities[i]
            hit_type = np.int32(1)
            hit_index = np.int32(i)

    # Check planes
    for i in range(n_planes):
        t, normal = ray_plane_intersect(
            origin, direction,
            plane_positions[i], plane_normals[i],
            plane_half_sizes[i, 0], plane_half_sizes[i, 1],
            plane_u_axes[i], plane_v_axes[i]
        )
        if t < closest_t:
            closest_t = t
            hit_normal = normal
            hit_reflectivity = plane_reflectivities[i]
            hit_type = np.int32(2)
            hit_index = np.int32(i)

    # Check meshes via BVH
    if n_meshes > 0 and len(bvh_nodes) > 0:
        mesh_t, mesh_normal, tri_idx = intersect_bvh(
            origin, direction, bvh_nodes, bvh_tri_indices,
            mesh_tri_v0, mesh_tri_v1, mesh_tri_v2, mesh_tri_normals, closest_t
        )
        if mesh_t < closest_t:
            closest_t = mesh_t
            hit_normal = mesh_normal
            mesh_idx = tri_to_mesh[tri_idx]
            hit_reflectivity = mesh_reflectivities[mesh_idx]
            hit_type = np.int32(3)
            hit_index = np.int32(tri_idx)

    return closest_t, hit_normal, hit_reflectivity, hit_type, hit_index


@njit(parallel=True, fastmath=True, cache=False)
def trace_rays_kernel(
    proj_pos, central_dir, u_basis, v_basis, tan_half_fov, aspect,
    image_data, img_w, img_h,
    u_samples, v_samples,
    output_h, output_w,
    max_bounces,
    # Scene data (spheres/ellipsoids)
    sphere_centers, sphere_radii, sphere_all_radii, sphere_to_local, sphere_to_global,
    sphere_reflectivities, sphere_inside, sphere_is_ellipsoid, n_spheres,
    # Planes
    plane_positions, plane_normals, plane_half_sizes, plane_u_axes, plane_v_axes, plane_reflectivities, n_planes,
    # Meshes
    mesh_tri_v0, mesh_tri_v1, mesh_tri_v2, mesh_tri_normals,
    mesh_reflectivities, mesh_offsets, n_meshes,
    n_mesh_tris,
    # Dome info for output mapping
    dome_center, dome_radius
):
    """Trace rays with multi-bounce reflections."""
    n_rays = u_samples * v_samples

    # Dome hit output
    dome_rows = np.empty(n_rays, dtype=np.int32)
    dome_cols = np.empty(n_rays, dtype=np.int32)
    dome_colors = np.empty((n_rays, 3), dtype=np.float32)
    dome_valid = np.zeros(n_rays, dtype=np.bool_)

    # Mesh hit output
    mesh_tri_idx = np.empty(n_rays, dtype=np.int32)
    mesh_tri_colors = np.empty((n_rays, 3), dtype=np.float32)
    mesh_tri_valid = np.zeros(n_rays, dtype=np.bool_)

    for idx in prange(n_rays):
        iu = idx // v_samples
        iv = idx % v_samples

        su = 2.0 * (iu + 0.5) / u_samples - 1.0
        sv = 2.0 * (iv + 0.5) / v_samples - 1.0

        dx = su * tan_half_fov * aspect
        dy = sv * tan_half_fov

        ray_dir = np.array([
            central_dir[0] + dx*u_basis[0] + dy*v_basis[0],
            central_dir[1] + dx*u_basis[1] + dy*v_basis[1],
            central_dir[2] + dx*u_basis[2] + dy*v_basis[2]
        ], dtype=np.float32)
        ray_dir = normalize_vec3(ray_dir)

        # Sample image
        u_img = int((su + 1.0) * 0.5 * (img_w - 1))
        v_img = int((1.0 - sv) * 0.5 * (img_h - 1))
        u_img = max(0, min(u_img, img_w - 1))
        v_img = max(0, min(v_img, img_h - 1))

        color_r = image_data[v_img, u_img, 0]
        color_g = image_data[v_img, u_img, 1]
        color_b = image_data[v_img, u_img, 2]

        if max(color_r, max(color_g, color_b)) < BLACK_PIXEL_THRESHOLD:
            continue

        ray_origin = proj_pos.copy()
        ray_intensity = np.float32(1.0)

        for bounce in range(max_bounces):
            t, hit_normal, refl, hit_type, hit_idx = find_closest_hit(
                ray_origin, ray_dir,
                sphere_centers, sphere_radii, sphere_all_radii, sphere_to_local, sphere_to_global,
                sphere_reflectivities, sphere_inside, sphere_is_ellipsoid, n_spheres,
                plane_positions, plane_normals, plane_half_sizes, plane_u_axes, plane_v_axes, plane_reflectivities, n_planes,
                mesh_tri_v0, mesh_tri_v1, mesh_tri_v2, mesh_tri_normals,
                mesh_reflectivities, mesh_offsets, n_meshes
            )

            if t >= NO_HIT - 1.0:
                break

            hit_pos = np.array([
                ray_origin[0] + t * ray_dir[0],
                ray_origin[1] + t * ray_dir[1],
                ray_origin[2] + t * ray_dir[2]
            ], dtype=np.float32)

            deposit = (1.0 - refl) * ray_intensity

            if deposit > 0.01:
                # Record mesh hit (hit_type == 3)
                if hit_type == 3 and hit_idx >= 0 and hit_idx < n_mesh_tris:
                    mesh_tri_idx[idx] = hit_idx
                    mesh_tri_colors[idx, 0] = color_r * deposit
                    mesh_tri_colors[idx, 1] = color_g * deposit
                    mesh_tri_colors[idx, 2] = color_b * deposit
                    mesh_tri_valid[idx] = True

                # Record dome hit (hit_type == 1, check distance to confirm it's dome not mirror)
                if hit_type == 1:
                    dist_to_dome = np.sqrt(
                        (hit_pos[0] - dome_center[0])**2 +
                        (hit_pos[1] - dome_center[1])**2 +
                        (hit_pos[2] - dome_center[2])**2
                    )
                    if abs(dist_to_dome - dome_radius) < 0.1:
                        r = np.sqrt(hit_pos[0]**2 + hit_pos[1]**2 + hit_pos[2]**2)
                        if r > EPSILON:
                            theta = np.arctan2(hit_pos[0], -hit_pos[1])
                            phi = np.arccos(min(max(hit_pos[2] / r, -1.0), 1.0))

                            u_tex = (theta + np.pi) / (2.0 * np.pi)
                            v_tex = phi / np.pi

                            col = int(u_tex * output_w)
                            row = int(v_tex * output_h)
                            col = max(0, min(col, output_w - 1))
                            row = max(0, min(row, output_h - 1))

                            dome_rows[idx] = row
                            dome_cols[idx] = col
                            dome_colors[idx, 0] = color_r * deposit
                            dome_colors[idx, 1] = color_g * deposit
                            dome_colors[idx, 2] = color_b * deposit
                            dome_valid[idx] = True

            ray_intensity *= refl
            if ray_intensity < 0.01:
                break

            ray_dir = reflect3(ray_dir, hit_normal)
            ray_dir = normalize_vec3(ray_dir)
            ray_origin = np.array([
                hit_pos[0] + EPSILON * ray_dir[0],
                hit_pos[1] + EPSILON * ray_dir[1],
                hit_pos[2] + EPSILON * ray_dir[2]
            ], dtype=np.float32)

    return dome_rows, dome_cols, dome_colors, dome_valid, mesh_tri_idx, mesh_tri_colors, mesh_tri_valid


@njit(parallel=True, fastmath=True, cache=False)
def trace_rays_kernel_bvh(
    proj_pos, central_dir, u_basis, v_basis, tan_half_fov, aspect,
    image_data, img_w, img_h,
    u_samples, v_samples,
    output_h, output_w,
    max_bounces,
    # Scene data (spheres/ellipsoids)
    sphere_centers, sphere_radii, sphere_all_radii, sphere_to_local, sphere_to_global,
    sphere_reflectivities, sphere_inside, sphere_is_ellipsoid, n_spheres,
    # Planes
    plane_positions, plane_normals, plane_half_sizes, plane_u_axes, plane_v_axes, plane_reflectivities, n_planes,
    # Meshes with BVH
    mesh_tri_v0, mesh_tri_v1, mesh_tri_v2, mesh_tri_normals,
    mesh_reflectivities, tri_to_mesh, bvh_nodes, bvh_tri_indices, n_meshes,
    n_mesh_tris,
    # Dome info for output mapping
    dome_center, dome_radius
):
    """Trace rays with BVH-accelerated mesh intersection."""
    n_rays = u_samples * v_samples

    dome_rows = np.empty(n_rays, dtype=np.int32)
    dome_cols = np.empty(n_rays, dtype=np.int32)
    dome_colors = np.empty((n_rays, 3), dtype=np.float32)
    dome_valid = np.zeros(n_rays, dtype=np.bool_)

    mesh_tri_idx = np.empty(n_rays, dtype=np.int32)
    mesh_tri_colors = np.empty((n_rays, 3), dtype=np.float32)
    mesh_tri_valid = np.zeros(n_rays, dtype=np.bool_)

    for idx in prange(n_rays):
        iu = idx // v_samples
        iv = idx % v_samples

        su = 2.0 * (iu + 0.5) / u_samples - 1.0
        sv = 2.0 * (iv + 0.5) / v_samples - 1.0

        dx = su * tan_half_fov * aspect
        dy = sv * tan_half_fov

        ray_dir = np.array([
            central_dir[0] + dx*u_basis[0] + dy*v_basis[0],
            central_dir[1] + dx*u_basis[1] + dy*v_basis[1],
            central_dir[2] + dx*u_basis[2] + dy*v_basis[2]
        ], dtype=np.float32)
        ray_dir = normalize_vec3(ray_dir)

        u_img = int((su + 1.0) * 0.5 * (img_w - 1))
        v_img = int((1.0 - sv) * 0.5 * (img_h - 1))
        u_img = max(0, min(u_img, img_w - 1))
        v_img = max(0, min(v_img, img_h - 1))

        color_r = image_data[v_img, u_img, 0]
        color_g = image_data[v_img, u_img, 1]
        color_b = image_data[v_img, u_img, 2]

        if max(color_r, max(color_g, color_b)) < BLACK_PIXEL_THRESHOLD:
            continue

        ray_origin = proj_pos.copy()
        ray_intensity = np.float32(1.0)

        for bounce in range(max_bounces):
            t, hit_normal, refl, hit_type, hit_idx = find_closest_hit_with_bvh(
                ray_origin, ray_dir,
                sphere_centers, sphere_radii, sphere_all_radii, sphere_to_local, sphere_to_global,
                sphere_reflectivities, sphere_inside, sphere_is_ellipsoid, n_spheres,
                plane_positions, plane_normals, plane_half_sizes, plane_u_axes, plane_v_axes, plane_reflectivities, n_planes,
                mesh_tri_v0, mesh_tri_v1, mesh_tri_v2, mesh_tri_normals,
                mesh_reflectivities, tri_to_mesh, bvh_nodes, bvh_tri_indices, n_meshes
            )

            if t >= NO_HIT - 1.0:
                break

            hit_pos = np.array([
                ray_origin[0] + t * ray_dir[0],
                ray_origin[1] + t * ray_dir[1],
                ray_origin[2] + t * ray_dir[2]
            ], dtype=np.float32)

            deposit = (1.0 - refl) * ray_intensity

            if deposit > 0.01:
                if hit_type == 3 and hit_idx >= 0 and hit_idx < n_mesh_tris:
                    mesh_tri_idx[idx] = hit_idx
                    mesh_tri_colors[idx, 0] = color_r * deposit
                    mesh_tri_colors[idx, 1] = color_g * deposit
                    mesh_tri_colors[idx, 2] = color_b * deposit
                    mesh_tri_valid[idx] = True

                if hit_type == 1:
                    dist_to_dome = np.sqrt(
                        (hit_pos[0] - dome_center[0])**2 +
                        (hit_pos[1] - dome_center[1])**2 +
                        (hit_pos[2] - dome_center[2])**2
                    )
                    if abs(dist_to_dome - dome_radius) < 0.1:
                        r = np.sqrt(hit_pos[0]**2 + hit_pos[1]**2 + hit_pos[2]**2)
                        if r > EPSILON:
                            theta = np.arctan2(hit_pos[0], -hit_pos[1])
                            phi = np.arccos(min(max(hit_pos[2] / r, -1.0), 1.0))

                            u_tex = (theta + np.pi) / (2.0 * np.pi)
                            v_tex = phi / np.pi

                            col = int(u_tex * output_w)
                            row = int(v_tex * output_h)
                            col = max(0, min(col, output_w - 1))
                            row = max(0, min(row, output_h - 1))

                            dome_rows[idx] = row
                            dome_cols[idx] = col
                            dome_colors[idx, 0] = color_r * deposit
                            dome_colors[idx, 1] = color_g * deposit
                            dome_colors[idx, 2] = color_b * deposit
                            dome_valid[idx] = True

            ray_intensity *= refl
            if ray_intensity < 0.01:
                break

            ray_dir = reflect3(ray_dir, hit_normal)
            ray_dir = normalize_vec3(ray_dir)
            ray_origin = np.array([
                hit_pos[0] + EPSILON * ray_dir[0],
                hit_pos[1] + EPSILON * ray_dir[1],
                hit_pos[2] + EPSILON * ray_dir[2]
            ], dtype=np.float32)

    return dome_rows, dome_cols, dome_colors, dome_valid, mesh_tri_idx, mesh_tri_colors, mesh_tri_valid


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


def build_global_bvh(tri_v0, tri_v1, tri_v2):
    """Build BVH acceleration structure over all triangles.

    Returns (bvh_nodes, bvh_tri_indices) arrays for use in intersect_bvh.
    """
    n_tris = len(tri_v0)
    if n_tris == 0:
        return np.zeros((0, 8), dtype=np.float32), np.zeros(0, dtype=np.int32)

    # Compute triangle centroids and bounds
    tri_centers = (tri_v0 + tri_v1 + tri_v2) / 3.0
    tri_mins = np.minimum(np.minimum(tri_v0, tri_v1), tri_v2)
    tri_maxs = np.maximum(np.maximum(tri_v0, tri_v1), tri_v2)
    tri_bounds = np.hstack([tri_mins, tri_maxs])

    indices = np.arange(n_tris, dtype=np.int32)
    nodes = []

    def build_node(start, end, depth=0):
        if start >= end:
            return -1

        node_idx = len(nodes)
        nodes.append([0.0] * 8)

        node_min = tri_bounds[indices[start:end], :3].min(axis=0)
        node_max = tri_bounds[indices[start:end], 3:].max(axis=0)

        n_tris_in_node = end - start

        # Leaf node threshold
        if n_tris_in_node <= 4 or depth > 24:
            nodes[node_idx] = [
                node_min[0], node_min[1], node_min[2],
                node_max[0], node_max[1], node_max[2],
                float(start), float(end)
            ]
            return node_idx

        # Split along longest axis
        extent = node_max - node_min
        axis = np.argmax(extent)

        mid = (start + end) // 2
        order = np.argsort(tri_centers[indices[start:end], axis])
        indices[start:end] = indices[start:end][order]

        left_idx = build_node(start, mid, depth + 1)
        right_idx = build_node(mid, end, depth + 1)

        nodes[node_idx] = [
            node_min[0], node_min[1], node_min[2],
            node_max[0], node_max[1], node_max[2],
            float(-left_idx - 1), float(-right_idx - 1)
        ]
        return node_idx

    build_node(0, n_tris)

    return np.array(nodes, dtype=np.float32), indices


def prepare_scene_data(objects):
    """Convert scene objects to flat arrays for Numba."""
    spheres = [o for o in objects if isinstance(o, Sphere)]
    planes = [o for o in objects if isinstance(o, Plane)]
    meshes = [o for o in objects if isinstance(o, Mesh)]

    # Spheres/Ellipsoids
    n_spheres = len(spheres)
    if n_spheres > 0:
        sphere_centers = np.array([s.position for s in spheres], dtype=np.float32)
        sphere_radii = np.array([s.radius for s in spheres], dtype=np.float32)
        sphere_all_radii = np.array([s.radii for s in spheres], dtype=np.float32)
        sphere_to_local = np.array([s.to_local_rot for s in spheres], dtype=np.float32)
        sphere_to_global = np.array([s.to_global_rot for s in spheres], dtype=np.float32)
        sphere_reflectivities = np.array([s.reflectivity for s in spheres], dtype=np.float32)
        sphere_inside = np.array([s.inside for s in spheres], dtype=np.bool_)
        sphere_is_ellipsoid = np.array([s.is_ellipsoid() for s in spheres], dtype=np.bool_)
    else:
        sphere_centers = np.zeros((0, 3), dtype=np.float32)
        sphere_radii = np.zeros(0, dtype=np.float32)
        sphere_all_radii = np.zeros((0, 3), dtype=np.float32)
        sphere_to_local = np.zeros((0, 3, 3), dtype=np.float32)
        sphere_to_global = np.zeros((0, 3, 3), dtype=np.float32)
        sphere_reflectivities = np.zeros(0, dtype=np.float32)
        sphere_inside = np.zeros(0, dtype=np.bool_)
        sphere_is_ellipsoid = np.zeros(0, dtype=np.bool_)

    # Planes
    n_planes = len(planes)
    if n_planes > 0:
        plane_positions = np.array([p.position for p in planes], dtype=np.float32)
        plane_normals = np.array([p.normal for p in planes], dtype=np.float32)
        plane_half_sizes = np.array([[p.size[0]/2, p.size[1]/2] for p in planes], dtype=np.float32)
        plane_u_axes = np.array([p.u_axis for p in planes], dtype=np.float32)
        plane_v_axes = np.array([p.v_axis for p in planes], dtype=np.float32)
        plane_reflectivities = np.array([p.reflectivity for p in planes], dtype=np.float32)
    else:
        plane_positions = np.zeros((0, 3), dtype=np.float32)
        plane_normals = np.zeros((0, 3), dtype=np.float32)
        plane_half_sizes = np.zeros((0, 2), dtype=np.float32)
        plane_u_axes = np.zeros((0, 3), dtype=np.float32)
        plane_v_axes = np.zeros((0, 3), dtype=np.float32)
        plane_reflectivities = np.zeros(0, dtype=np.float32)

    # Meshes
    n_meshes = len(meshes)
    all_tri_v0, all_tri_v1, all_tri_v2, all_tri_normals = [], [], [], []
    mesh_reflectivities = []
    mesh_offsets = [0]

    for mesh in meshes:
        if len(mesh.faces) == 0:
            mesh_offsets.append(len(all_tri_v0))
            mesh_reflectivities.append(mesh.reflectivity)
            continue

        transformed = mesh.get_transformed_vertices().astype(np.float32)
        for face_idx, face in enumerate(mesh.faces):
            all_tri_v0.append(transformed[face[0]])
            all_tri_v1.append(transformed[face[1]])
            all_tri_v2.append(transformed[face[2]])
            all_tri_normals.append(mesh.face_normals[face_idx])

        mesh_reflectivities.append(mesh.reflectivity)
        mesh_offsets.append(len(all_tri_v0))

    if len(all_tri_v0) > 0:
        mesh_tri_v0 = np.array(all_tri_v0, dtype=np.float32)
        mesh_tri_v1 = np.array(all_tri_v1, dtype=np.float32)
        mesh_tri_v2 = np.array(all_tri_v2, dtype=np.float32)
        mesh_tri_normals = np.array(all_tri_normals, dtype=np.float32)
    else:
        mesh_tri_v0 = np.zeros((0, 3), dtype=np.float32)
        mesh_tri_v1 = np.zeros((0, 3), dtype=np.float32)
        mesh_tri_v2 = np.zeros((0, 3), dtype=np.float32)
        mesh_tri_normals = np.zeros((0, 3), dtype=np.float32)

    mesh_reflectivities = np.array(mesh_reflectivities, dtype=np.float32) if mesh_reflectivities else np.zeros(0, dtype=np.float32)
    mesh_offsets = np.array(mesh_offsets, dtype=np.int32)

    # Build global BVH and tri_to_mesh mapping
    n_tris = len(mesh_tri_v0)
    tri_to_mesh = np.zeros(n_tris, dtype=np.int32)
    for mesh_idx in range(n_meshes):
        start = mesh_offsets[mesh_idx]
        end = mesh_offsets[mesh_idx + 1] if mesh_idx + 1 < len(mesh_offsets) else n_tris
        tri_to_mesh[start:end] = mesh_idx

    bvh_nodes, bvh_tri_indices = build_global_bvh(mesh_tri_v0, mesh_tri_v1, mesh_tri_v2)

    return {
        'sphere_centers': sphere_centers,
        'sphere_radii': sphere_radii,
        'sphere_all_radii': sphere_all_radii,
        'sphere_to_local': sphere_to_local,
        'sphere_to_global': sphere_to_global,
        'sphere_reflectivities': sphere_reflectivities,
        'sphere_inside': sphere_inside,
        'sphere_is_ellipsoid': sphere_is_ellipsoid,
        'n_spheres': np.int32(n_spheres),
        'plane_positions': plane_positions,
        'plane_normals': plane_normals,
        'plane_half_sizes': plane_half_sizes,
        'plane_u_axes': plane_u_axes,
        'plane_v_axes': plane_v_axes,
        'plane_reflectivities': plane_reflectivities,
        'n_planes': np.int32(n_planes),
        'mesh_tri_v0': mesh_tri_v0,
        'mesh_tri_v1': mesh_tri_v1,
        'mesh_tri_v2': mesh_tri_v2,
        'mesh_tri_normals': mesh_tri_normals,
        'mesh_reflectivities': mesh_reflectivities,
        'mesh_offsets': mesh_offsets,
        'n_meshes': np.int32(n_meshes),
        'tri_to_mesh': tri_to_mesh,
        'bvh_nodes': bvh_nodes,
        'bvh_tri_indices': bvh_tri_indices,
    }


def compute_projection():
    """
    Compute dome projection using scene objects and projectors from config.

    Returns:
        dome_image: Dome texture (H, W, 3)
        mesh_colors: List of per-face color arrays for each mesh
    """
    objects = global_config.objects
    projectors = global_config.projectors

    u_samples = int(global_config.sampling.get('projector_rays_u_samples', 1024))
    v_samples = int(global_config.sampling.get('projector_rays_v_samples', 1024))
    output_h = int(global_config.sampling.get('dome_img_height', 2048))
    output_w = int(global_config.sampling.get('dome_img_width', 2048))
    max_bounces = int(global_config.sampling.get('max_bounces', 8))

    # Find dome for output mapping
    dome = global_config.dome
    if dome is None:
        raise ValueError("No dome (inside sphere) found in scene")

    dome_center = np.asarray(dome.position, dtype=np.float32)
    dome_radius = np.float32(dome.radius)

    # Prepare scene data
    scene = prepare_scene_data(objects)

    # Mesh color accumulators
    n_tris = len(scene['mesh_tri_v0'])
    mesh_tri_colors = np.zeros((n_tris, 3), dtype=np.float64)
    mesh_tri_hits = np.zeros(n_tris, dtype=np.int64)

    print(f"Scene: {scene['n_spheres']} spheres, {scene['n_planes']} planes, {scene['n_meshes']} meshes")
    print(f"Triangles: {n_tris}, BVH nodes: {len(scene['bvh_nodes'])}")

    # Debug mesh positions
    meshes = [o for o in objects if isinstance(o, Mesh)]
    for i, mesh in enumerate(meshes):
        raw_z_min, raw_z_max = mesh.vertices[:, 2].min(), mesh.vertices[:, 2].max()
        print(f"Mesh '{mesh.name}': position={mesh.position}, scale={mesh.scale}")
        print(f"  Raw vertex z-range: [{raw_z_min:.2f}, {raw_z_max:.2f}]")

    if n_tris > 0:
        all_verts = np.vstack([scene['mesh_tri_v0'], scene['mesh_tri_v1'], scene['mesh_tri_v2']])
        print(f"Mesh bounds: x=[{all_verts[:,0].min():.2f}, {all_verts[:,0].max():.2f}] "
              f"y=[{all_verts[:,1].min():.2f}, {all_verts[:,1].max():.2f}] "
              f"z=[{all_verts[:,2].min():.2f}, {all_verts[:,2].max():.2f}]")
    print(f"Ray samples: {u_samples}x{v_samples} = {u_samples*v_samples} per projector")
    print(f"Max bounces: {max_bounces}")

    # Accumulators
    output_size = output_h * output_w
    dome_hits = np.zeros(output_size, dtype=np.int64)
    dome_colors = np.zeros((output_size, 3), dtype=np.float64)

    for i, proj in enumerate(projectors):
        print(f"  Projector {i} ({proj.name})...")

        proj_pos = np.asarray(proj.position, dtype=np.float32)
        central_dir = np.asarray(proj.orientation, dtype=np.float32)
        central_dir = central_dir / np.linalg.norm(central_dir)

        u_basis = np.asarray(proj.u_axis, dtype=np.float32)
        v_basis = np.asarray(proj.v_axis, dtype=np.float32)
        tan_half_fov = np.float32(np.tan(proj.vert_fov_rad / 2))

        image_data = proj.image_data[:, :, :3].astype(np.float32)

        result = trace_rays_kernel_bvh(
            proj_pos, central_dir, u_basis, v_basis,
            tan_half_fov, np.float32(proj.image_aspect),
            image_data, proj.image_width, proj.image_height,
            u_samples, v_samples,
            output_h, output_w,
            max_bounces,
            scene['sphere_centers'], scene['sphere_radii'], scene['sphere_all_radii'],
            scene['sphere_to_local'], scene['sphere_to_global'],
            scene['sphere_reflectivities'], scene['sphere_inside'], scene['sphere_is_ellipsoid'], scene['n_spheres'],
            scene['plane_positions'], scene['plane_normals'], scene['plane_half_sizes'], scene['plane_u_axes'], scene['plane_v_axes'], scene['plane_reflectivities'], scene['n_planes'],
            scene['mesh_tri_v0'], scene['mesh_tri_v1'], scene['mesh_tri_v2'], scene['mesh_tri_normals'],
            scene['mesh_reflectivities'], scene['tri_to_mesh'], scene['bvh_nodes'], scene['bvh_tri_indices'], scene['n_meshes'],
            np.int32(n_tris),
            dome_center, dome_radius
        )

        rows, cols, colors, valid, m_tri_idx, m_tri_colors, m_tri_valid = result

        n_dome_valid = np.sum(valid)
        n_mesh_valid = np.sum(m_tri_valid)
        # Debug: check how many rays had any color deposited
        total_rays = u_samples * v_samples
        print(f"    {n_dome_valid} dome hits, {n_mesh_valid} mesh hits (of {total_rays} rays)")

        # Accumulate dome hits
        if n_dome_valid > 0:
            flat_idx = rows[valid].astype(np.int64) * output_w + cols[valid].astype(np.int64)
            dome_hits += np.bincount(flat_idx, minlength=output_size)
            for c in range(3):
                dome_colors[:, c] += np.bincount(flat_idx, weights=colors[valid, c], minlength=output_size)

        # Accumulate mesh hits
        if n_mesh_valid > 0:
            tri_indices = m_tri_idx[m_tri_valid]
            for c in range(3):
                mesh_tri_colors[:, c] += np.bincount(tri_indices, weights=m_tri_colors[m_tri_valid, c], minlength=n_tris)
            mesh_tri_hits += np.bincount(tri_indices, minlength=n_tris)

    # Normalize dome
    dome_image = np.zeros((output_h, output_w, 3), dtype=np.float32)
    mask = dome_hits > 0
    dome_image.reshape(-1, 3)[mask] = (dome_colors[mask] / dome_hits[mask, np.newaxis]).astype(np.float32)
    dome_image = np.clip(dome_image, 0, 1)

    # Fill gaps: propagate colors to black pixels from colored neighbors
    # Compute fill radius based on resolution ratio
    pixels_per_ray = max(output_w / u_samples, output_h / v_samples)
    fill_iterations = int(np.ceil(pixels_per_ray))
    print(f"Gap fill: {fill_iterations} iterations (pixels per ray: {pixels_per_ray:.1f})")

    colored_mask = np.any(dome_image > 0, axis=2)
    for iteration in range(fill_iterations):
        # Find black pixels adjacent to colored pixels
        black_mask = ~colored_mask

        # Pad for neighbor access
        padded_image = np.pad(dome_image, ((1, 1), (1, 1), (0, 0)), mode='edge')
        padded_mask = np.pad(colored_mask, ((1, 1), (1, 1)), mode='constant', constant_values=False)

        # Sum of colored neighbors and count
        neighbor_sum = np.zeros_like(dome_image)
        neighbor_count = np.zeros((output_h, output_w), dtype=np.float32)

        for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]:
            shifted_mask = padded_mask[1+dy:output_h+1+dy, 1+dx:output_w+1+dx]
            shifted_color = padded_image[1+dy:output_h+1+dy, 1+dx:output_w+1+dx]
            neighbor_sum += shifted_color * shifted_mask[:, :, np.newaxis]
            neighbor_count += shifted_mask.astype(np.float32)

        # Fill black pixels that have colored neighbors
        fill_mask = black_mask & (neighbor_count > 0)
        if not np.any(fill_mask):
            break

        dome_image[fill_mask] = (neighbor_sum[fill_mask] / neighbor_count[fill_mask, np.newaxis])
        colored_mask[fill_mask] = True

    # Normalize mesh colors
    mesh_face_colors = np.zeros((n_tris, 3), dtype=np.float32)
    mask = mesh_tri_hits > 0
    mesh_face_colors[mask] = (mesh_tri_colors[mask] / mesh_tri_hits[mask, np.newaxis]).astype(np.float32)
    mesh_face_colors = np.clip(mesh_face_colors, 0, 1)

    print(f"Total dome hits: {np.sum(dome_hits)}")
    print(f"Total mesh hits: {np.sum(mesh_tri_hits)}")
    if n_tris > 0:
        colored_tris = np.sum(mesh_tri_hits > 0)
        print(f"Triangles with color: {colored_tris}/{n_tris}")
        if colored_tris > 0:
            max_color = np.max(mesh_face_colors)
            print(f"Max mesh color value: {max_color:.4f}")

    return dome_image, mesh_face_colors


# Backwards compatibility
def compute_projection_vectorized(projectors=None, mirrors=None, dome=None, flat_mirrors=None, models=None):
    """Legacy interface - uses global_config instead."""
    dome_image, mesh_colors = compute_projection()
    return dome_image, []
