import numpy as np

EPSILON = 1e-7


def normalize(v):
    """Normalize a vector to unit length."""
    norm = np.linalg.norm(v)
    if norm > EPSILON:
        return v / norm
    return v


def get_ortho_basis(central_dir):
    """
    Get orthonormal basis vectors perpendicular to central_dir.

    Args:
        central_dir: Direction vector (will be normalized)

    Returns:
        (u, v): Orthonormal basis vectors
    """
    central_dir = normalize(central_dir)
    if np.abs(central_dir[2]) < 0.9:
        tmp = np.array([0, 0, 1])
    else:
        tmp = np.array([0, 1, 0])
    u = normalize(np.cross(central_dir, tmp))
    v = normalize(np.cross(central_dir, u))
    return u, v


def rotation_matrix(axis, angle_degrees):
    """Generates a rotation matrix for a given axis and angle in degrees."""
    angle_radians = np.radians(angle_degrees)
    c = np.cos(angle_radians)
    s = np.sin(angle_radians)
    if axis == 'x':
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    elif axis == 'y':
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    elif axis == 'z':
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return np.identity(3)


def reflect(incident, normal):
    """Reflect incident vector across normal."""
    return incident - 2.0 * np.dot(incident, normal) * normal


class Ray:
    """A ray with origin and direction."""

    def __init__(self, origin, direction):
        self.origin = np.array(origin, dtype=float)
        self.direction = normalize(np.array(direction, dtype=float))


def ray_sphere_intersect(ray, center, radius):
    """
    Ray-sphere intersection.

    Args:
        ray: Ray object with origin and direction
        center: Sphere center position
        radius: Sphere radius

    Returns:
        (t, hit_pos) if hit, None otherwise
    """
    center = np.array(center, dtype=float)
    oc = ray.origin - center
    a = np.dot(ray.direction, ray.direction)
    b = 2.0 * np.dot(oc, ray.direction)
    c = np.dot(oc, oc) - radius * radius
    discriminant = b * b - 4 * a * c

    if discriminant < 0:
        return None

    sqrt_disc = np.sqrt(discriminant)
    t1 = (-b - sqrt_disc) / (2 * a)
    t2 = (-b + sqrt_disc) / (2 * a)

    tmin = np.inf
    hit_pos = None
    for t in [t1, t2]:
        if t > EPSILON and t < tmin:
            tmin = t
            hit_pos = ray.origin + t * ray.direction

    if hit_pos is not None:
        return tmin, hit_pos
    return None


def ray_plane_intersect(ray, plane_pos, plane_normal, half_width, half_height, u_axis, v_axis):
    """
    Ray-plane intersection for a rectangular plane.

    Args:
        ray: Ray object
        plane_pos: Center position of the plane
        plane_normal: Unit normal vector of the plane
        half_width: Half-width of the rectangle
        half_height: Half-height of the rectangle
        u_axis: Local u-axis of the plane (width direction)
        v_axis: Local v-axis of the plane (height direction)

    Returns:
        (t, hit_pos, normal) if hit within bounds, None otherwise
    """
    denom = np.dot(ray.direction, plane_normal)

    # Ray parallel to plane
    if abs(denom) < EPSILON:
        return None

    t = np.dot(plane_pos - ray.origin, plane_normal) / denom

    # Behind ray origin
    if t < EPSILON:
        return None

    hit_pos = ray.origin + t * ray.direction

    # Check bounds
    local_pos = hit_pos - plane_pos
    u_coord = np.dot(local_pos, u_axis)
    v_coord = np.dot(local_pos, v_axis)

    if abs(u_coord) > half_width or abs(v_coord) > half_height:
        return None

    # Return normal facing the ray
    if denom > 0:
        return t, hit_pos, -plane_normal
    return t, hit_pos, plane_normal


def ray_triangle_intersect(ray_origin, ray_dir, v0, v1, v2):
    """
    Ray-triangle intersection using Möller-Trumbore algorithm.

    Args:
        ray_origin: Ray origin point
        ray_dir: Ray direction (normalized)
        v0, v1, v2: Triangle vertices

    Returns:
        (t, u, v) if hit, None otherwise
        u, v are barycentric coordinates
    """
    edge1 = v1 - v0
    edge2 = v2 - v0
    h = np.cross(ray_dir, edge2)
    a = np.dot(edge1, h)

    # Ray parallel to triangle
    if abs(a) < EPSILON:
        return None

    f = 1.0 / a
    s = ray_origin - v0
    u = f * np.dot(s, h)

    if u < 0.0 or u > 1.0:
        return None

    q = np.cross(s, edge1)
    v = f * np.dot(ray_dir, q)

    if v < 0.0 or u + v > 1.0:
        return None

    t = f * np.dot(edge2, q)

    if t > EPSILON:
        return t, u, v
    return None


def ray_model_intersect(ray, model):
    """
    Ray-model intersection, checking all triangles.

    Args:
        ray: Ray object
        model: Model3D object with vertices, faces, face_normals

    Returns:
        (t, hit_pos, normal) if hit, None otherwise
    """
    # Transform model vertices
    transformed_verts = model.get_transformed_vertices()

    closest_t = np.inf
    closest_hit = None
    closest_normal = None

    for face_idx, face in enumerate(model.faces):
        v0 = transformed_verts[face[0]]
        v1 = transformed_verts[face[1]]
        v2 = transformed_verts[face[2]]

        result = ray_triangle_intersect(ray.origin, ray.direction, v0, v1, v2)
        if result is not None:
            t, u, v = result
            if t < closest_t:
                closest_t = t
                closest_hit = ray.origin + t * ray.direction
                closest_normal = model.face_normals[face_idx]

    if closest_hit is not None:
        # Ensure normal faces the ray
        if np.dot(ray.direction, closest_normal) > 0:
            closest_normal = -closest_normal
        return closest_t, closest_hit, closest_normal
    return None