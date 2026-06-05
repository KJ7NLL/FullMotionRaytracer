"""
Configuration loader for raytracer.

Parses config.yaml and creates scene objects and projectors.
"""

import yaml
import numpy as np
import matplotlib.image as mpimg
from dataclasses import dataclass, field
from typing import List, Optional

from models.scene_object import Sphere, Plane, Mesh, SceneObject


@dataclass
class Projector:
    """
    Light source that projects an image into the scene.

    Attributes:
        name: Identifier
        position: World position [x, y, z]
        orientation: Direction vector (computed from target)
        image_path: Path to projection image
        throw_ratio: Projector throw ratio
        image_aspect: Image aspect ratio (width/height)
        vert_fov_rad: Vertical FOV in radians (computed)
        image_data: Loaded image array
        image_width: Image width in pixels
        image_height: Image height in pixels
    """
    name: str = ""
    position: np.ndarray = field(default_factory=lambda: np.zeros(3))
    orientation: np.ndarray = field(default_factory=lambda: np.array([0, 0, -1]))
    image_path: str = ""
    throw_ratio: float = 1.4
    image_aspect: float = 1.7778
    vert_fov_rad: float = 0.0
    image_data: np.ndarray = field(default_factory=lambda: np.zeros((1, 1, 3)))
    image_width: int = 1
    image_height: int = 1
    u_axis: np.ndarray = field(default_factory=lambda: np.array([1, 0, 0], dtype=np.float64))
    v_axis: np.ndarray = field(default_factory=lambda: np.array([0, 0, 1], dtype=np.float64))

    def __post_init__(self):
        self.position = np.asarray(self.position, dtype=np.float64)
        self.orientation = np.asarray(self.orientation, dtype=np.float64)
        self.orientation = self.orientation / np.linalg.norm(self.orientation)
        self._compute_axes()

        # Compute FOV from throw ratio
        # throw_ratio = distance / image_width
        # tan(vert_fov/2) = 1 / (2 * throw_ratio * aspect)
        self.vert_fov_rad = 2.0 * np.arctan(1.0 / (2.0 * self.throw_ratio * self.image_aspect))

        # Load image
        if self.image_path:
            try:
                self.image_data = mpimg.imread(self.image_path)
                self.image_height, self.image_width = self.image_data.shape[:2]
                # Normalize to [0, 1] if loaded as uint8
                if self.image_data.dtype == np.uint8:
                    self.image_data = self.image_data.astype(np.float32) / 255.0
                elif self.image_data.max() > 1.0:
                    self.image_data = self.image_data.astype(np.float32) / 255.0
            except Exception as e:
                print(f"Warning: Could not load image {self.image_path}: {e}")
                self.image_data = np.ones((100, 100, 3), dtype=np.float32)
                self.image_height, self.image_width = 100, 100

    def _compute_axes(self):
        """Compute u_axis and v_axis from orientation with v pointing upward."""
        world_up = np.array([0, 0, 1], dtype=np.float64)
        self.u_axis = np.cross(world_up, self.orientation)

        if np.linalg.norm(self.u_axis) < 0.001:
            self.u_axis = np.array([1, 0, 0], dtype=np.float64)
        else:
            self.u_axis = self.u_axis / np.linalg.norm(self.u_axis)

        self.v_axis = np.cross(self.orientation, self.u_axis)
        self.v_axis = self.v_axis / np.linalg.norm(self.v_axis)


class Config:
    """
    Configuration container.

    Loads config.yaml and creates all scene objects and projectors.
    """

    def __init__(self, config_path: str = 'config.yaml'):
        self.config = self._load_config(config_path)
        self.objects = self._create_objects()
        self.projectors = self._create_projectors()
        self.viewer_position = self._get_viewer_position()
        self.sampling = self.config.get('sampling', {})
        self.warp_generation = self.config.get('warp_generation', {})

        # Find dome object (for compatibility)
        self.dome = None
        for obj in self.objects:
            if isinstance(obj, Sphere) and getattr(obj, 'inside', False):
                self.dome = obj
                break

    def _load_config(self, config_path: str) -> dict:
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)

    def _get_viewer_position(self) -> np.ndarray:
        pos = self.config.get('viewer_position', [0.0, 0.0, 0.0])
        return np.array(pos, dtype=np.float64)

    def _create_objects(self) -> List[SceneObject]:
        """Create scene objects from config."""
        objects = []
        objects_config = self.config.get('objects', [])

        for obj_cfg in objects_config:
            obj_type = obj_cfg.get('type', '').lower()

            if obj_type == 'sphere':
                # Parse radii: can be single value or [rx, ry, rz]
                radii_cfg = obj_cfg.get('radii', None)
                if radii_cfg is not None:
                    if isinstance(radii_cfg, (int, float)):
                        radii = (float(radii_cfg), float(radii_cfg), float(radii_cfg))
                    else:
                        radii = tuple(float(r) for r in radii_cfg)
                else:
                    radii = None  # Will default to uniform radius

                obj = Sphere(
                    name=obj_cfg.get('name', ''),
                    position=np.array(obj_cfg.get('position', [0, 0, 0])),
                    radius=float(obj_cfg.get('radius', 1.0)),
                    radii=radii,
                    rotation=np.array(obj_cfg.get('rotation', [0, 0, 0])),
                    reflectivity=float(obj_cfg.get('reflectivity', 0.5)),
                    inside=bool(obj_cfg.get('inside', False))
                )
                objects.append(obj)

            elif obj_type == 'plane':
                obj = Plane(
                    name=obj_cfg.get('name', ''),
                    position=np.array(obj_cfg.get('position', [0, 0, 0])),
                    normal=np.array(obj_cfg.get('normal', [0, 0, 1])),
                    size=tuple(obj_cfg.get('size', [1.0, 1.0])),
                    rotation=np.array(obj_cfg.get('rotation', [0, 0, 0])),
                    reflectivity=float(obj_cfg.get('reflectivity', 0.5))
                )
                objects.append(obj)

            elif obj_type == 'mesh':
                obj = Mesh(
                    name=obj_cfg.get('name', ''),
                    path=obj_cfg.get('path', ''),
                    position=np.array(obj_cfg.get('position', [0, 0, 0])),
                    scale=float(obj_cfg.get('scale', 1.0)),
                    rotation=np.array(obj_cfg.get('rotation', [0, 0, 0])),
                    reflectivity=float(obj_cfg.get('reflectivity', 0.5))
                )
                objects.append(obj)

            else:
                print(f"Warning: Unknown object type '{obj_type}'")

        return objects

    def _create_projectors(self) -> List[Projector]:
        """Create projectors from config."""
        projectors = []
        proj_configs = self.config.get('projectors', [])

        for proj_cfg in proj_configs:
            position = np.array(proj_cfg.get('position', [0, 0, 0]))

            # Compute orientation from target if provided
            if 'target' in proj_cfg:
                target = np.array(proj_cfg['target'])
                orientation = target - position
            elif 'orientation' in proj_cfg:
                orientation = np.array(proj_cfg['orientation'])
            else:
                orientation = np.array([0, 0, -1])

            proj = Projector(
                name=proj_cfg.get('name', ''),
                position=position,
                orientation=orientation,
                image_path=proj_cfg.get('image_path', ''),
                throw_ratio=float(proj_cfg.get('throw_ratio', 1.4)),
                image_aspect=float(proj_cfg.get('image_aspect', 1.7778))
            )
            projectors.append(proj)

        return projectors


# Global config instance
global_config = Config()
