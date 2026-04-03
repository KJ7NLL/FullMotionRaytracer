"""
Simple OBJ file loader for 3D models.

Supports basic OBJ format with vertices and faces.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Model3D:
    """
    A 3D model loaded from an OBJ file.

    Attributes:
        path: Path to the OBJ file
        position: World position [x, y, z]
        scale: Uniform scale factor
        rotation: Euler angles [roll, pitch, yaw] in degrees
        reflectivity: 0.0 = diffuse, 1.0 = perfect mirror
        vertices: Nx3 array of vertex positions
        normals: Nx3 array of vertex normals
        faces: Mx3 array of face indices (triangulated)
        face_normals: Mx3 array of per-face normals
        display_list_id: OpenGL display list ID for fast rendering
    """

    path: str
    position: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.0]))
    scale: float = 1.0
    rotation: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.0]))
    reflectivity: float = 0.5
    vertices: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    normals: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    faces: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.int32))
    face_normals: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    display_list_id: int = 0

    def __post_init__(self):
        self.position = np.asarray(self.position, dtype=np.float64)
        self.rotation = np.asarray(self.rotation, dtype=np.float64)
        if self.path:
            self._load_obj()

    def _load_obj(self):
        """
        Load geometry from OBJ file.

        Parses vertices (v), normals (vn), and faces (f).
        Triangulates polygons with more than 3 vertices.
        """
        vertices = []
        normals = []
        faces = []
        face_normal_indices = []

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

                elif parts[0] == 'vn' and len(parts) >= 4:
                    normals.append([float(parts[1]), float(parts[2]), float(parts[3])])

                elif parts[0] == 'f':
                    face_verts = []
                    face_norms = []
                    for vert_str in parts[1:]:
                        indices = vert_str.split('/')
                        v_idx = int(indices[0]) - 1
                        face_verts.append(v_idx)
                        if len(indices) >= 3 and indices[2]:
                            n_idx = int(indices[2]) - 1
                            face_norms.append(n_idx)

                    # Triangulate polygon (fan triangulation)
                    for i in range(1, len(face_verts) - 1):
                        faces.append([face_verts[0], face_verts[i], face_verts[i + 1]])
                        if face_norms:
                            face_normal_indices.append([face_norms[0], face_norms[i], face_norms[i + 1]])

        self.vertices = np.array(vertices, dtype=np.float64)
        self.normals = np.array(normals, dtype=np.float64) if normals else np.zeros((0, 3))
        self.faces = np.array(faces, dtype=np.int32)

        # Compute face normals from geometry if not provided
        self._compute_face_normals()

    def _compute_face_normals(self):
        """Compute per-face normals from vertex positions."""
        if len(self.faces) == 0:
            self.face_normals = np.zeros((0, 3))
            return

        v0 = self.vertices[self.faces[:, 0]]
        v1 = self.vertices[self.faces[:, 1]]
        v2 = self.vertices[self.faces[:, 2]]

        edge1 = v1 - v0
        edge2 = v2 - v0
        normals = np.cross(edge1, edge2)

        # Normalize
        lengths = np.linalg.norm(normals, axis=1, keepdims=True)
        lengths = np.where(lengths > 1e-10, lengths, 1.0)
        self.face_normals = normals / lengths

    def get_transformed_vertices(self) -> np.ndarray:
        """
        Get vertices transformed by position and scale.

        Returns:
            Transformed vertex positions
        """
        return self.vertices * self.scale + self.position

    def get_bounds(self) -> tuple:
        """
        Get axis-aligned bounding box of transformed model.

        Returns:
            (min_point, max_point) as 3D arrays
        """
        transformed = self.get_transformed_vertices()
        if len(transformed) == 0:
            return self.position.copy(), self.position.copy()
        return transformed.min(axis=0), transformed.max(axis=0)
