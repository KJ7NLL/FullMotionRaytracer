"""
Scene object definitions for raytracing.

All objects in the scene inherit from SceneObject and can be
intersected by rays and have reflectivity properties.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Optional, Tuple
from enum import IntEnum


class ObjectType(IntEnum):
    """Object type identifiers for Numba kernel."""
    SPHERE = 0
    PLANE = 1
    MESH = 2


@dataclass
class SceneObject:
    """
    Base class for all scene objects.

    Attributes:
        name: Optional identifier
        reflectivity: 0.0 = diffuse, 1.0 = perfect mirror
        position: World position [x, y, z]
    """
    name: str = ""
    reflectivity: float = 0.5
    position: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def __post_init__(self):
        self.position = np.asarray(self.position, dtype=np.float64)


@dataclass
class Sphere(SceneObject):
    """
    Spherical or ellipsoidal object.

    Attributes:
        radius: Sphere radius (used if radii not specified)
        radii: Ellipsoid radii [rx, ry, rz] in local coordinates
        rotation: Euler angles [roll, pitch, yaw] in degrees
        inside: If True, rays hit from inside (like a dome)
        center: Alias for position (compatibility)
    """
    radius: float = 1.0
    radii: Optional[Tuple[float, float, float]] = None
    rotation: np.ndarray = field(default_factory=lambda: np.zeros(3))
    inside: bool = False

    def __post_init__(self):
        super().__post_init__()
        self.rotation = np.asarray(self.rotation, dtype=np.float64)

        # If radii not specified, use uniform radius
        if self.radii is None:
            self.radii = (self.radius, self.radius, self.radius)
        self.radii = np.asarray(self.radii, dtype=np.float64)

        # Compute rotation matrix (local-to-world)
        self._compute_rotation_matrix()

    def _compute_rotation_matrix(self):
        """Compute rotation matrices from Euler angles (ZXY order)."""
        roll, pitch, yaw = self.rotation
        cr, sr = np.cos(np.radians(roll)), np.sin(np.radians(roll))
        cp, sp = np.cos(np.radians(pitch)), np.sin(np.radians(pitch))
        cy, sy = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))

        # ZXY rotation order: roll(Z) * pitch(X) * yaw(Y)
        Rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]], dtype=np.float64)
        Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], dtype=np.float64)
        Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)

        self.to_global_rot = Rz @ Rx @ Ry
        self.to_local_rot = self.to_global_rot.T  # Inverse = transpose for orthogonal

    @property
    def center(self) -> np.ndarray:
        return self.position

    def get_center(self) -> np.ndarray:
        return self.position

    def is_ellipsoid(self) -> bool:
        """Check if this sphere has non-uniform radii."""
        r = self.radii
        return not (np.abs(r[0] - r[1]) < 1e-9 and np.abs(r[1] - r[2]) < 1e-9)


@dataclass
class Plane(SceneObject):
    """
    Rectangular planar object.

    Attributes:
        normal: Surface normal direction
        size: (width, height) of the rectangle
        rotation: Euler angles [roll, pitch, yaw] in degrees
    """
    normal: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 1.0]))
    size: Tuple[float, float] = (1.0, 1.0)
    rotation: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def __post_init__(self):
        super().__post_init__()
        self.normal = np.asarray(self.normal, dtype=np.float64)
        self.normal = self.normal / np.linalg.norm(self.normal)
        self.rotation = np.asarray(self.rotation, dtype=np.float64)
        self._compute_axes()

    def _compute_axes(self):
        """Compute local u/v axes from normal vector."""
        # Use config normal (already normalized in __post_init__)
        # Compute u_axis and v_axis perpendicular to normal

        world_up = np.array([0.0, 0.0, 1.0])
        if np.abs(np.dot(self.normal, world_up)) > 0.999:
            world_up = np.array([1.0, 0.0, 0.0])

        self.u_axis = np.cross(world_up, self.normal)
        self.u_axis = self.u_axis / np.linalg.norm(self.u_axis)

        self.v_axis = np.cross(self.normal, self.u_axis)
        self.v_axis = self.v_axis / np.linalg.norm(self.v_axis)


@dataclass
class Mesh(SceneObject):
    """
    Triangle mesh object loaded from OBJ file.

    Attributes:
        path: Path to OBJ file
        scale: Uniform scale factor
        rotation: Euler angles [roll, pitch, yaw] in degrees
        vertices: Nx3 array of vertex positions (loaded)
        faces: Mx3 array of face indices (loaded)
        face_normals: Mx3 array of per-face normals (computed)
        display_list_id: OpenGL display list ID (for visualization)
    """
    path: str = ""
    scale: float = 1.0
    rotation: np.ndarray = field(default_factory=lambda: np.zeros(3))
    vertices: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    faces: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.int32))
    face_normals: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    display_list_id: int = 0

    # BVH data (computed after loading)
    bvh_nodes: np.ndarray = field(default_factory=lambda: np.zeros((0, 8)))
    bvh_tri_indices: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int32))

    def __post_init__(self):
        super().__post_init__()
        self.rotation = np.asarray(self.rotation, dtype=np.float64)
        if self.path:
            self._load_obj()
            self._build_bvh()

    def _load_obj(self):
        """Load geometry from OBJ file."""
        vertices = []
        faces = []

        with open(self.path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue

                parts = line.split()
                if not parts:
                    continue

                if parts[0] == 'v' and len(parts) >= 4:
                    vertices.append([float(parts[1]), float(parts[2]), float(parts[3])])

                elif parts[0] == 'f':
                    face_verts = []
                    for vert_str in parts[1:]:
                        indices = vert_str.split('/')
                        v_idx = int(indices[0]) - 1
                        face_verts.append(v_idx)

                    # Triangulate polygon (fan triangulation)
                    for i in range(1, len(face_verts) - 1):
                        faces.append([face_verts[0], face_verts[i], face_verts[i + 1]])

        self.vertices = np.array(vertices, dtype=np.float64)
        self.faces = np.array(faces, dtype=np.int32)
        self._compute_face_normals()

    def _compute_face_normals(self):
        """Compute per-face normals from vertex positions."""
        if len(self.faces) == 0:
            self.face_normals = np.zeros((0, 3))
            return

        transformed = self.get_transformed_vertices()
        v0 = transformed[self.faces[:, 0]]
        v1 = transformed[self.faces[:, 1]]
        v2 = transformed[self.faces[:, 2]]

        edge1 = v1 - v0
        edge2 = v2 - v0
        normals = np.cross(edge1, edge2)

        lengths = np.linalg.norm(normals, axis=1, keepdims=True)
        lengths = np.where(lengths > 1e-10, lengths, 1.0)
        self.face_normals = normals / lengths

    def get_transformed_vertices(self) -> np.ndarray:
        """Get vertices transformed by position, rotation, and scale."""
        from utils import rotation_matrix

        R_roll = rotation_matrix('z', self.rotation[0])
        R_pitch = rotation_matrix('x', self.rotation[1])
        R_yaw = rotation_matrix('y', self.rotation[2])
        R = R_yaw @ R_pitch @ R_roll

        transformed = (R @ (self.vertices * self.scale).T).T + self.position
        return transformed

    def get_bounds(self) -> Tuple[np.ndarray, np.ndarray]:
        """Get axis-aligned bounding box of transformed mesh."""
        transformed = self.get_transformed_vertices()
        if len(transformed) == 0:
            return self.position.copy(), self.position.copy()
        return transformed.min(axis=0), transformed.max(axis=0)

    def _build_bvh(self):
        """Build BVH acceleration structure for triangles."""
        if len(self.faces) == 0:
            return

        transformed = self.get_transformed_vertices()
        n_tris = len(self.faces)

        # Compute triangle centroids and bounds
        tri_centers = np.zeros((n_tris, 3))
        tri_bounds = np.zeros((n_tris, 6))  # min_x, min_y, min_z, max_x, max_y, max_z

        for i, face in enumerate(self.faces):
            v0, v1, v2 = transformed[face[0]], transformed[face[1]], transformed[face[2]]
            tri_centers[i] = (v0 + v1 + v2) / 3.0
            tri_bounds[i, :3] = np.minimum(np.minimum(v0, v1), v2)
            tri_bounds[i, 3:] = np.maximum(np.maximum(v0, v1), v2)

        # Simple BVH: sort by longest axis, split in half recursively
        indices = np.arange(n_tris, dtype=np.int32)
        nodes = []

        def build_node(start, end, depth=0):
            if start >= end:
                return -1

            node_idx = len(nodes)
            nodes.append([0.0] * 8)  # placeholder

            # Compute bounds for this node
            node_min = tri_bounds[indices[start:end], :3].min(axis=0)
            node_max = tri_bounds[indices[start:end], 3:].max(axis=0)

            n_tris_in_node = end - start

            # Leaf node if few triangles
            if n_tris_in_node <= 4 or depth > 20:
                nodes[node_idx] = [
                    node_min[0], node_min[1], node_min[2],
                    node_max[0], node_max[1], node_max[2],
                    float(start), float(end)  # triangle range
                ]
                return node_idx

            # Find split axis (longest)
            extent = node_max - node_min
            axis = np.argmax(extent)

            # Sort by centroid along axis
            mid = (start + end) // 2
            order = np.argsort(tri_centers[indices[start:end], axis])
            indices[start:end] = indices[start:end][order]

            # Build children
            left_idx = build_node(start, mid, depth + 1)
            right_idx = build_node(mid, end, depth + 1)

            # Store as internal node (negative indices indicate children)
            nodes[node_idx] = [
                node_min[0], node_min[1], node_min[2],
                node_max[0], node_max[1], node_max[2],
                float(-left_idx - 1), float(-right_idx - 1)  # negative = child node
            ]
            return node_idx

        build_node(0, n_tris)

        self.bvh_nodes = np.array(nodes, dtype=np.float32)
        self.bvh_tri_indices = indices
