import yaml
import numpy as np
from models.dome import Dome
from models.mirror_proj import MirrorProj

class Config:
    def __init__(self, config_path='config.yaml'):
        self.config = self._load_config(config_path)
        self.dome = self._create_dome()
        self.viewer_position = self._get_viewer_position()
        self.mirror_projs = self._create_mirror_projs()
        self.sampling = self.config['sampling']

    def _get_viewer_position(self) -> np.ndarray:
        """Get viewer position from config, defaulting to dome center."""
        pos = self.config.get('viewer_position', [0.0, 0.0, 0.0])
        return np.array(pos, dtype=float)

    def _load_config(self, config_path):
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)

    def _create_dome(self):
        dome_config = self.config['dome']
        return Dome(center=dome_config['center'], radius=dome_config['radius'])

    def _create_mirror_projs(self):
        mirror_projs_list = []
        for mp_config in self.config['mirror_projs']:
            proj_cfg = mp_config['projector']
            orient_cfg = proj_cfg.get('orientation_offset', {})

            orientation_mode = orient_cfg.get('mode', 'fov_fraction')
            orientation_amount = float(orient_cfg.get('amount', 0.5))
            orientation_sign = orient_cfg.get('sign', 'down')

            mirror_cfg = mp_config['mirror']
            mirror_pos = mirror_cfg.get('position', [3.0, 0.0])

            mirror_proj_instance = MirrorProj(
                dome=self.dome,
                projector_image_path=proj_cfg['image_path'],
                projector_vert_fov_rad=proj_cfg['vert_fov_rad'],
                projector_image_aspect=proj_cfg['image_aspect'],
                projector_ring_radius=mp_config['projector_ring_radius'],
                mirror_radius=mirror_cfg['radius'],
                mirror_azimuth_deg=mirror_cfg['azimuth_deg'],
                mirror_pitch_deg=mirror_cfg['pitch_deg'],
                mirror_yaw_deg=mirror_cfg['yaw_deg'],
                mirror_roll_deg=mirror_cfg['roll_deg'],
                mirror_position_x=float(mirror_pos[0]),
                mirror_position_z=float(mirror_pos[1]),
                orientation_mode=orientation_mode,
                orientation_amount=orientation_amount,
                orientation_sign=orientation_sign
            )
            mirror_projs_list.append(mirror_proj_instance)
        return mirror_projs_list

















global_config = Config()