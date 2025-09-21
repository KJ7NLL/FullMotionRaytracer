import numpy as np
import matplotlib.image as mpimg
from concurrent.futures import ProcessPoolExecutor

def normalize(v):
    norm = np.linalg.norm(v)
    return v / norm if norm > 0 else v

def reflect(i, n):
    return i - 2 * np.dot(i, n) * n

class Ray:
    def __init__(self, origin, direction):
        self.origin = np.array(origin, dtype=float)
        self.direction = normalize(np.array(direction, dtype=float))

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

projector_images = None
img_proj_hs = None
img_proj_ws = None
projector_positions_global = None
projector_orientations_global = None # New: global for projector orientations
mirror_positions_global = None
mirror_orientations_global = None
dome_center_global = None
dome_radius_global = None
mirror_radius_global = None
fov_global = None
num_u_global = None
num_v_global = None
aspect_global = None
img_height_global = None
img_width_global = None
mirror_h_global = None
mirror_w_global = None

def load_projector_images(projectors):
    global projector_images, img_proj_hs, img_proj_ws
    projector_images = [p.image_data for p in projectors]
    img_proj_hs = [p.image_height for p in projectors]
    img_proj_ws = [p.image_width for p in projectors]

def init_worker(projectors, projector_orientations, mirror_positions, mirror_orientations, dome_center, dome_radius, mirror_radius, fov, num_u, num_v, aspect, img_height, img_width, mirror_h, mirror_w):
    global projector_images, img_proj_hs, img_proj_ws, projector_positions_global, projector_orientations_global, mirror_positions_global, mirror_orientations_global, dome_center_global, dome_radius_global, mirror_radius_global, fov_global, num_u_global, num_v_global, aspect_global, img_height_global, img_width_global, mirror_h_global, mirror_w_global
    load_projector_images(projectors)
    projector_positions_global = [p.position for p in projectors]
    projector_orientations_global = projector_orientations # Assign global projector orientations
    mirror_positions_global = mirror_positions
    mirror_orientations_global = mirror_orientations
    dome_center_global = dome_center
    dome_radius_global = dome_radius
    mirror_radius_global = mirror_radius
    fov_global = fov
    num_u_global = num_u
    num_v_global = num_v
    aspect_global = aspect
    img_height_global = img_height
    img_width_global = img_width
    mirror_h_global = mirror_h
    mirror_w_global = mirror_w

def compute_chunk(start, size):
    local_dome_hits = np.zeros((img_height_global, img_width_global))
    local_dome_colors = np.zeros((img_height_global, img_width_global, 3))
    local_mirror_hits = [np.zeros((mirror_h_global, mirror_w_global)) for _ in range(3)]
    local_mirror_colors = [np.zeros((mirror_h_global, mirror_w_global, 3)) for _ in range(3)]
    total_per_proj = num_u_global * num_v_global
    for gidx in range(start, start + size):
        i = gidx // total_per_proj
        lidx = gidx % total_per_proj
        iu = lidx // num_v_global
        iv = lidx % num_v_global
        su = 2 * (iu + 0.5) / num_u_global - 1
        sv = 2 * (iv + 0.5) / num_v_global - 1
        proj_pos = projector_positions_global[i]
        proj_orientation = projector_orientations_global[i] # Get projector's orientation
        mirror_center = mirror_positions_global[i]
        mirror_orientation = mirror_orientations_global[i]
        
        central_dir = proj_orientation # Use projector's explicit orientation as central direction
        u, v = get_ortho_basis(central_dir)
        
        dx = su * np.tan(fov_global / 2) * aspect_global
        dy = sv * np.tan(fov_global / 2)
        local_dir = central_dir + dx * u + dy * v
        ray_dir = normalize(local_dir)
        ray = Ray(proj_pos, ray_dir)
        
        # Intersect with mirror
        mirror_hit = ray_sphere_intersect(ray, mirror_center, mirror_radius_global)
        if mirror_hit is None:
            continue
        t_m, hit_pos = mirror_hit
        
        # Calculate sphere normal at hit point
        n = normalize(hit_pos - mirror_center)
        
        # Check front face (incident from correct side)
        if np.dot(ray.direction, n) > 0:
            continue  # Back face
        
        # Sample projector image for this ray
        u_img = (su + 1) / 2 * (img_proj_ws[i] - 1)
        v_img = (1 - sv) / 2 * (img_proj_hs[i] - 1)
        iu_img = int(np.clip(u_img, 0, img_proj_ws[i] - 1))
        iv_img = int(np.clip(v_img, 0, img_proj_hs[i] - 1))
        color = projector_images[i][iv_img, iu_img]
        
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
        # Removed explicit flips: u_tex = 1 - u_tex and v_tex = 1 - v_tex
        col_m = int(np.clip(u_tex * mirror_w_global, 0, mirror_w_global - 1))
        row_m = int(np.clip(v_tex * mirror_h_global, 0, mirror_h_global - 1))
        local_mirror_colors[i][row_m, col_m] += color
        local_mirror_hits[i][row_m, col_m] += 1
        
        # Reflect
        reflected_dir = reflect(ray.direction, n)
        new_ray = Ray(hit_pos, reflected_dir)
        
        # Intersect with dome
        dome_hit = ray_sphere_intersect(new_ray, dome_center_global, dome_radius_global)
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
        col = int(np.clip(u_tex * img_width_global, 0, img_width_global - 1))
        row = int(np.clip(v_tex * img_height_global, 0, img_height_global - 1))

        local_dome_colors[row, col] += color
        local_dome_hits[row, col] += 1

    return local_dome_hits, local_dome_colors, local_mirror_hits, local_mirror_colors

def compute_projection(projectors, projector_orientations, mirror_positions, mirror_orientations, dome_center, dome_radius, mirror_radius, fov, num_u, num_v, aspect, img_height, img_width, mirror_h, mirror_w, num_workers=28):
    total_rays = len(projectors) * num_u * num_v
    num_workers = num_workers
    chunk_size = total_rays // num_workers
    chunks = []
    for w in range(num_workers):
        start = w * chunk_size
        size = chunk_size if w < num_workers - 1 else total_rays - start
        chunks.append((start, size))

    with ProcessPoolExecutor(max_workers=num_workers, initializer=init_worker, initargs=(projectors, projector_orientations, mirror_positions, mirror_orientations, dome_center, dome_radius, mirror_radius, fov, num_u, num_v, aspect, img_height, img_width, mirror_h, mirror_w)) as executor:
        futures = [executor.submit(compute_chunk, start, size) for start, size in chunks]
        total_dome_hits = np.zeros((int(img_height), int(img_width)))
        total_dome_colors = np.zeros((int(img_height), int(img_width), 3))
        num_projectors = len(projectors)
        total_mirror_hits = [np.zeros((int(mirror_h), int(mirror_w))) for _ in range(num_projectors)]
        total_mirror_colors = [np.zeros((int(mirror_h), int(mirror_w), 3)) for _ in range(num_projectors)]
        for future in futures:
            d_hits, d_cols, m_hits, m_cols = future.result()
            total_dome_hits += d_hits
            total_dome_colors += d_cols
            for j in range(num_projectors):
                total_mirror_hits[j] += m_hits[j]
                total_mirror_colors[j] += m_cols[j]

    # Compute dome image
    dome_image = np.zeros((int(img_height), int(img_width), 3))
    mask = total_dome_hits > 0
    dome_image[mask] = total_dome_colors[mask] / total_dome_hits[mask][:, np.newaxis]

    # Compute mirror images
    mirror_images = []
    for j in range(num_projectors):
        m_mask = total_mirror_hits[j] > 0
        m_image = np.zeros((int(mirror_h), int(mirror_w), 3))
        m_image[m_mask] = total_mirror_colors[j][m_mask] / total_mirror_hits[j][m_mask][:, np.newaxis]
        mirror_images.append(m_image)

    return dome_image, mirror_images