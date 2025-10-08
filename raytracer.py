import numpy as np
from concurrent.futures import ProcessPoolExecutor

from models.projector import Projector
from models.mirror import Mirror
from models.dome import Dome
from utils import normalize, Ray
from configs import global_config # Import global_config

# Constants
BLACK_PIXEL_THRESHOLD = 0.01  # Threshold for skipping black pixels (RGB values below this are considered black)

def reflect(i, n):
    return i - 2 * np.dot(i, n) * n

def ray_sphere_intersect(ray, center, radius):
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
        if t > 1e-5 and t < tmin:
            tmin = t
            hit_pos = ray.origin + t * ray.direction
    if hit_pos is not None:
        return tmin, hit_pos
    return None

def get_ortho_basis(central_dir):
    central_dir = normalize(central_dir)
    if np.abs(central_dir[2]) < 0.9:
        tmp = np.array([0, 0, 1])
    else:
        tmp = np.array([0, 1, 0])
    u = normalize(np.cross(central_dir, tmp))
    v = normalize(np.cross(central_dir, u))
    return u, v

# Global variables for worker processes
_projectors: list[Projector] = None
_mirrors: list[Mirror] = None
_dome: Dome = None

def init_worker(projectors: list[Projector], mirrors: list[Mirror], dome: Dome):
    global _projectors, _mirrors, _dome
    _projectors = projectors
    _mirrors = mirrors
    _dome = dome

def compute_chunk(start: int, size: int):
    local_dome_hits = [np.zeros((int(global_config.sampling['dome_img_height']), int(global_config.sampling['dome_img_width']))) for _ in range(len(_projectors))]
    local_dome_colors = [np.zeros((int(global_config.sampling['dome_img_height']), int(global_config.sampling['dome_img_width']), 3)) for _ in range(len(_projectors))]
    local_mirror_hits = [np.zeros((int(global_config.sampling['mirror_tex_height']), int(global_config.sampling['mirror_tex_width']))) for _ in range(len(_projectors))]
    local_mirror_colors = [np.zeros((int(global_config.sampling['mirror_tex_height']), int(global_config.sampling['mirror_tex_width']), 3)) for _ in range(len(_projectors))]
    
    total_per_proj = global_config.sampling['projector_rays_u_samples'] * global_config.sampling['projector_rays_v_samples']
    
    for gidx in range(start, start + size):
        i = gidx // total_per_proj # Projector index
        lidx = gidx % total_per_proj # Local ray index for this projector
        iu = lidx // global_config.sampling['projector_rays_v_samples']
        iv = lidx % global_config.sampling['projector_rays_v_samples']
        
        projector = _projectors[i]
        mirror = _mirrors[i]

        su = 2 * (iu + 0.5) / global_config.sampling['projector_rays_u_samples'] - 1
        sv = 2 * (iv + 0.5) / global_config.sampling['projector_rays_v_samples'] - 1
        
        proj_pos = projector.position
        proj_orientation = projector.orientation
        mirror_center = mirror.position
        
        central_dir = proj_orientation
        u, v = get_ortho_basis(central_dir)
        
        dx = su * np.tan(projector.vert_fov_rad / 2) * projector.image_aspect
        dy = sv * np.tan(projector.vert_fov_rad / 2)
        local_dir = central_dir + dx * u + dy * v
        ray_dir = normalize(local_dir)
        ray = Ray(proj_pos, ray_dir)
        
        # Intersect with mirror
        mirror_hit = ray_sphere_intersect(ray, mirror_center, mirror.radius)
        if mirror_hit is None:
            continue
        t_m, hit_pos = mirror_hit
        
        # Calculate sphere normal at hit point
        n = normalize(hit_pos - mirror_center)
        
        # Check front face (incident from correct side)
        if np.dot(ray.direction, n) > 0:
            continue  # Back face
        
        # Sample projector image for this ray
        u_img = (su + 1) / 2 * (projector.image_width - 1)
        v_img = (1 - sv) / 2 * (projector.image_height - 1)
        iu_img = int(np.clip(u_img, 0, projector.image_width - 1))
        iv_img = int(np.clip(v_img, 0, projector.image_height - 1))
        color = projector.image_data[iv_img, iu_img][:3] # Ensure color is RGB (3 channels)

        if np.all(color < BLACK_PIXEL_THRESHOLD):
            continue
        
        # Accumulate on mirror
        pole = -central_dir # Use the direction back to the projector as the pole for texture mapping
        dir_hit = normalize(hit_pos - mirror_center)
        dot_p = np.dot(dir_hit, pole)
        if dot_p < 0:
            continue
        phi = np.arccos(np.clip(dot_p, 0, 1))
        u_basis, v_basis = get_ortho_basis(pole)
        theta = np.arctan2(np.dot(dir_hit, v_basis), np.dot(dir_hit, u_basis))
        u_tex = (theta + np.pi) / (2 * np.pi)
        v_tex = phi / np.pi
        col_m = int(np.clip(u_tex * int(global_config.sampling['mirror_tex_width']), 0, int(global_config.sampling['mirror_tex_width']) - 1))
        row_m = int(np.clip(v_tex * int(global_config.sampling['mirror_tex_height']), 0, int(global_config.sampling['mirror_tex_height']) - 1))
        local_mirror_colors[i][row_m, col_m] += color
        local_mirror_hits[i][row_m, col_m] += 1
        
        # Reflect
        reflected_dir = reflect(ray.direction, n)
        new_ray = Ray(hit_pos, reflected_dir)
        
        # Intersect with dome
        dome_hit = ray_sphere_intersect(new_ray, _dome.center, _dome.radius)
        if dome_hit is None:
            continue
        t_d, dome_pos = dome_hit
        
        # Map to equirectangular coordinates
        x, y, z = dome_pos
        r = np.linalg.norm(dome_pos)
        if r < 1e-5:
            continue
        theta = np.arctan2(x, -y)
        phi = np.arccos(np.clip(z / r, -1, 1))
        u_tex = (theta + np.pi) / (2 * np.pi)
        v_tex = phi / np.pi
        col = int(np.clip(u_tex * int(global_config.sampling['dome_img_width']), 0, int(global_config.sampling['dome_img_width']) - 1))
        row = int(np.clip(v_tex * int(global_config.sampling['dome_img_height']), 0, int(global_config.sampling['dome_img_height']) - 1))

        local_dome_colors[i][row, col] += color
        local_dome_hits[i][row, col] += 1

    return local_dome_hits, local_dome_colors, local_mirror_hits, local_mirror_colors

def compute_projection(projectors: list[Projector], mirrors: list[Mirror], dome: Dome, num_workers=28):
    
    total_rays = len(projectors) * global_config.sampling['projector_rays_u_samples'] * global_config.sampling['projector_rays_v_samples']
    num_workers = num_workers
    chunk_size = total_rays // num_workers
    chunks = []
    for w in range(num_workers):
        start = w * chunk_size
        size = chunk_size if w < num_workers - 1 else total_rays - start
        chunks.append((start, size))

    with ProcessPoolExecutor(max_workers=num_workers, initializer=init_worker, initargs=(projectors, mirrors, dome)) as executor:
        futures = [executor.submit(compute_chunk, start, size) for start, size in chunks]
        num_projectors = len(projectors)
        total_dome_hits = [np.zeros((int(global_config.sampling['dome_img_height']), int(global_config.sampling['dome_img_width']))) for _ in range(num_projectors)]
        total_dome_colors = [np.zeros((int(global_config.sampling['dome_img_height']), int(global_config.sampling['dome_img_width']), 3)) for _ in range(num_projectors)]
        total_mirror_hits = [np.zeros((int(global_config.sampling['mirror_tex_height']), int(global_config.sampling['mirror_tex_width']))) for _ in range(num_projectors)]
        total_mirror_colors = [np.zeros((int(global_config.sampling['mirror_tex_height']), int(global_config.sampling['mirror_tex_width']), 3)) for _ in range(num_projectors)]
        for future in futures:
            d_hits, d_cols, m_hits, m_cols = future.result()
            for j in range(num_projectors):
                total_dome_hits[j] += d_hits[j]
                total_dome_colors[j] += d_cols[j]
                total_mirror_hits[j] += m_hits[j]
                total_mirror_colors[j] += m_cols[j]

    # Compute dome image with per-projector normalization, then additive blending
    projector_dome_images = []
    for j in range(num_projectors):
        mask = total_dome_hits[j] > 0
        proj_img = np.zeros((int(global_config.sampling['dome_img_height']), int(global_config.sampling['dome_img_width']), 3))
        proj_img[mask] = total_dome_colors[j][mask] / total_dome_hits[j][mask][:, np.newaxis]
        projector_dome_images.append(proj_img)

    dome_image = np.sum(projector_dome_images, axis=0)
    dome_image = np.clip(dome_image, 0, 1)

    # Compute mirror images
    mirror_images = []
    for j in range(num_projectors):
        m_mask = total_mirror_hits[j] > 0
        m_image = np.zeros((int(global_config.sampling['mirror_tex_height']), int(global_config.sampling['mirror_tex_width']), 3))
        m_image[m_mask] = total_mirror_colors[j][m_mask] / total_mirror_hits[j][m_mask][:, np.newaxis]
        mirror_images.append(m_image)

    return dome_image, mirror_images