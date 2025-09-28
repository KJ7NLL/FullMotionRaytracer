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

    @property
    def projectors(self):
        return [mp.projector for mp in self.mirror_projs]

    @property
    def mirrors(self):
        return [mp.mirror for mp in self.mirror_projs]

    @property
    def projector_orientations(self):
        return np.array([p.orientation for p in self.projectors])

    @property
    def mirror_positions(self):
        return np.array([m.position for m in self.mirrors])

    @property
    def mirror_orientations(self):
        return np.array([m.normal for m in self.mirrors])

    @property
    def dome_center(self):
        return self.dome.center

    @property
    def dome_radius(self):
        return self.dome.radius

    @property
    def mirror_radius(self):
        # Assuming all mirrors have the same radius for now, or take from first mirror
        return self.mirrors[0].radius

    @property
    def projector_vert_fov(self):
        return self.projectors[0].vert_fov_rad

    @property
    def projector_rays_u_samples(self):
        return self.sampling['projector_rays_u_samples']

    @property
    def projector_rays_v_samples(self):
        return self.sampling['projector_rays_v_samples']

    @property
    def projector_image_aspect(self):
        return self.sampling['projector_image_aspect']

    @property
    def dome_img_height(self):
        return self.sampling['dome_img_height']

    @property
    def dome_img_width(self):
        return self.sampling['dome_img_width']

    @property
    def mirror_tex_height(self):
        return self.sampling['mirror_tex_height']

    @property
    def mirror_tex_width(self):
        return self.sampling['mirror_tex_width']

global_config = Config()