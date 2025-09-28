import yaml
import numpy as np
from models.dome import Dome
from models.mirror import Mirror
from models.projector import Projector
from models.mirror_proj import MirrorProj
from utils import rotation_matrix # Import rotation_matrix for yaw calculation

class Config:
    def __init__(self, config_path='config.yaml'):
        self.config = self._load_config(config_path)
        self.dome = self._create_dome()
        self.mirror_projs = self._create_mirror_projs()
        self.sampling = self.config['sampling']

    def _load_config(self, config_path):
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)

    def _create_dome(self):
        dome_config = self.config['dome']
        return Dome(center=dome_config['center'], radius=dome_config['radius'])

    def _create_mirror_projs(self):
        mirror_projs_list = []
        for mp_config in self.config['mirror_projs']:
            # Adjust mirror_yaw_deg based on projector_vert_fov_rad
            projector_vert_fov_rad = mp_config['projector']['vert_fov_rad']
            adjusted_mirror_yaw_deg = mp_config['mirror']['yaw_deg'] + np.rad2deg(projector_vert_fov_rad / 2)
            mp_config['mirror']['yaw_deg'] = adjusted_mirror_yaw_deg

            mirror_proj_instance = MirrorProj(
                dome=self.dome,
                projector_image_path=mp_config['projector']['image_path'],
                projector_vert_fov_rad=mp_config['projector']['vert_fov_rad'],
                projector_image_aspect=mp_config['projector']['image_aspect'],
                projector_ring_radius=mp_config['projector_ring_radius'],
                mirror_radius=mp_config['mirror']['radius'],
                mirror_azimuth_deg=mp_config['mirror']['azimuth_deg'],
                mirror_pitch_deg=mp_config['mirror']['pitch_deg'],
                mirror_yaw_deg=mp_config['mirror']['yaw_deg'],
                mirror_roll_deg=mp_config['mirror']['roll_deg'],
                mirror_ring_radius=mp_config['mirror_ring_radius']
            )
            mirror_projs_list.append(mirror_proj_instance)
        return mirror_projs_list

















global_config = Config()