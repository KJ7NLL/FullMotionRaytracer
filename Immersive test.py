import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
import matplotlib.image as mpimg
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from concurrent.futures import ProcessPoolExecutor

# Vector utility functions
def normalize(v):
    norm = np.linalg.norm(v)
    return v / norm if norm > 0 else v

# Reflection formula: r = i - 2 * (i · n) * n
# where i is the incident direction (towards the surface), n is the surface normal (pointing towards incident side)
def reflect(i, n):
    return i - 2 * np.dot(i, n) * n

# Ray class
class Ray:
    def __init__(self, origin, direction):
        self.origin = np.array(origin, dtype=float)
        self.direction = normalize(np.array(direction, dtype=float))

# Ray-sphere intersection: returns (t, hit_pos) for the nearest positive intersection, or None
def ray_sphere_intersect(ray, center, radius):
    center = np.array(center, dtype=float)
    oc = ray.origin - center
    a = np.dot(ray.direction, ray.direction)  # Should be 1.0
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

# Get orthogonal basis for sampling directions: u (right), v (up) perpendicular to central_dir
def get_ortho_basis(central_dir):
    central_dir = normalize(central_dir)
    if np.abs(central_dir[2]) < 0.9:
        tmp = np.array([0, 0, 1])
    else:
        tmp = np.array([0, 1, 0])
    u = normalize(np.cross(central_dir, tmp))
    v = normalize(np.cross(central_dir, u))
    return u, v

def compute_chunk(start, size):
    local_hits = np.zeros((img_height, img_width))
    local_colors = np.zeros((img_height, img_width, 3))
    total_per_proj = num_u * num_v
    for gidx in range(start, start + size):
        i = gidx // total_per_proj
        lidx = gidx % total_per_proj
        iu = lidx // num_v
        iv = lidx % num_v
        su = 2 * (iu + 0.5) / num_u - 1
        sv = 2 * (iv + 0.5) / num_v - 1
        proj_pos = projector_positions[i]
        mirror_center = mirror_positions[i]
        central_dir = normalize(mirror_center - proj_pos)
        u, v = get_ortho_basis(central_dir)
        
        dx = su * np.tan(fov / 2) * aspect
        dy = sv * np.tan(fov / 2)
        local_dir = central_dir + dx * u + dy * v
        ray_dir = normalize(local_dir)
        ray = Ray(proj_pos, ray_dir)
        
        # Intersect with mirror
        mirror_hit = ray_sphere_intersect(ray, mirror_center, mirror_radius)
        if mirror_hit is None:
            continue
        t_m, hit_pos = mirror_hit
        n = normalize(hit_pos - mirror_center)
        
        # Check front face (incident from correct side)
        if np.dot(ray.direction, n) > 0:
            continue  # Back face
        
        # Reflect
        reflected_dir = reflect(ray.direction, n)
        new_ray = Ray(hit_pos, reflected_dir)
        
        # Intersect with dome
        dome_hit = ray_sphere_intersect(new_ray, dome_center, dome_radius)
        if dome_hit is None:
            continue
        t_d, dome_pos = dome_hit
        
        # Map to equirectangular coordinates
        x, y, z = dome_pos
        r = np.linalg.norm(dome_pos)
        if r < 1e-5:
            continue
        theta = np.arctan2(y, x)
        phi = np.arccos(np.clip(z / r, -1, 1))
        u_tex = (theta + np.pi) / (2 * np.pi)
        v_tex = phi / np.pi
        col = int(np.clip(u_tex * img_width, 0, img_width - 1))
        row = int(np.clip(v_tex * img_height, 0, img_height - 1))

        # Sample projector image
        u_img = (su + 1) / 2 * (img_proj_w - 1)
        v_img = (1 - sv) / 2 * (img_proj_h - 1)
        iu_img = int(np.clip(u_img, 0, img_proj_w - 1))
        iv_img = int(np.clip(v_img, 0, img_proj_h - 1))
        color = projector_image[iv_img, iu_img]
        local_colors[row, col] += color
        local_hits[row, col] += 1

    return local_hits, local_colors

# Scene parameters
dome_center = np.array([0.0, 0.0, 0.0])
dome_radius = 10.0

mirror_radius = 1.0
projector_distance = 2.0
mirror_distance = 0.0

# Positions for 3 projectors and mirrors at 120 degrees
projector_positions = []
mirror_positions = []
for i in range(3):
    ang = 2 * np.pi * i / 3
    dir_vec = np.array([np.cos(ang), np.sin(ang), 0.0])
    proj_pos = projector_distance * dir_vec
    mirror_pos = mirror_distance * dir_vec
    projector_positions.append(proj_pos)
    mirror_positions.append(mirror_pos)

# Simulation parameters
fov = np.pi / 3  # 60 degrees field of view
num_u = 1000  # Samples in u (horizontal)
num_v = 1000  # Samples in v (vertical)
aspect = 1.0  # Square aspect ratio

img_height = 200  # Pixels for latitude (phi: 0 to pi)
img_width = 400   # Pixels for longitude (theta: 0 to 2pi)

if __name__ == "__main__":
    image_path = r'/home/zeke/Documents/Immersive/Raytracer/Python-Raytracer-master/images/Screenshot at 2025-08-23 13-24-18.png'
    projector_image = mpimg.imread(image_path)
    img_proj_h, img_proj_w = projector_image.shape[:2]

    # Accumulators for all projectors
    total_hits = np.zeros((img_height, img_width))
    total_colors = np.zeros((img_height, img_width, 3))

    # Parallel simulation across 28 cores
    total_rays = 3 * num_u * num_v
    num_workers = 28
    chunk_size = total_rays // num_workers
    chunks = []
    for w in range(num_workers):
        start = w * chunk_size
        size = chunk_size if w < num_workers - 1 else total_rays - start
        chunks.append((start, size))

    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = [executor.submit(compute_chunk, start, size) for start, size in chunks]
        for future in futures:
            hits, colors = future.result()
            total_hits += hits
            total_colors += colors

    # Compute dome image
    dome_image = np.zeros((img_height, img_width, 3))
    mask = total_hits > 0
    dome_image[mask] = total_colors[mask] / total_hits[mask][:, np.newaxis]

    # Visualize projected image
    plt.figure(figsize=(10, 5))
    plt.imshow(dome_image, extent=[-180, 180, 90, -90], origin='lower', interpolation='bilinear')
    plt.title('Projected Image on Dome from All Projectors')
    plt.xlabel('Longitude (degrees)')
    plt.ylabel('Latitude (degrees)')
    plt.show()

    # 3D visualization of dome coverage from center view
    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(111, projection='3d')

    theta = np.linspace(0, 2 * np.pi, img_width)
    half_height = img_height // 2
    phi = np.linspace(0, np.pi / 2, half_height)
    THETA, PHI = np.meshgrid(theta, phi)

    X = dome_radius * np.sin(PHI) * np.cos(THETA)
    Y = dome_radius * np.sin(PHI) * np.sin(THETA)
    Z = dome_radius * np.cos(PHI)

    # Use upper half of dome_image for colors
    facecolors = np.dstack((dome_image[:half_height, :, :], np.ones((half_height, img_width, 1))))

    ax.plot_surface(X, Y, Z, facecolors=facecolors, shade=True, antialiased=True, alpha=0.8)

    # Draw FOV triangles for all projectors
    fov_triangles = []
    for i in range(3):
        proj_pos = projector_positions[i]
        mirror_center = mirror_positions[i]
        central_dir = normalize(mirror_center - proj_pos)
        u, v = get_ortho_basis(central_dir)
        dist_to_mirror = np.linalg.norm(mirror_center - proj_pos) - mirror_radius
        tan_half = np.tan(fov / 2)
        wx = dist_to_mirror * tan_half * aspect
        wy = dist_to_mirror * tan_half
        base_center = proj_pos + dist_to_mirror * central_dir
        corners = [
            base_center + wx * u + wy * v,
            base_center + wx * u - wy * v,
            base_center - wx * u - wy * v,
            base_center - wx * u + wy * v
        ]
        for j in range(4):
            p1 = proj_pos
            p2 = corners[j]
            p3 = corners[(j + 1) % 4]
            fov_triangles.append([p1, p2, p3])

    ax.add_collection3d(Poly3DCollection(fov_triangles, facecolors='red', linewidths=1, edgecolors='darkred', alpha=.25))

    # Label projectors
    for i in range(3):
        proj_pos = projector_positions[i]
        ax.text(proj_pos[0], proj_pos[1], proj_pos[2] + 0.1, f'P{i+1}', color='blue', fontsize=12, ha='center')

    # Draw mirrors as full spheres
    mirror_theta = np.linspace(0, 2 * np.pi, 20)
    mirror_phi = np.linspace(0, np.pi, 20)
    MIRROR_THETA, MIRROR_PHI = np.meshgrid(mirror_theta, mirror_phi)
    for i in range(3):
        mirror_center = mirror_positions[i]
        Mx = mirror_center[0] + mirror_radius * np.sin(MIRROR_PHI) * np.cos(MIRROR_THETA)
        My = mirror_center[1] + mirror_radius * np.sin(MIRROR_PHI) * np.sin(MIRROR_THETA)
        Mz = mirror_center[2] + mirror_radius * np.cos(MIRROR_PHI)
        ax.plot_surface(Mx, My, Mz, color='silver', alpha=0.7)

    ax.set_title('3D Dome Projection: Inward Pointing Projectors to Central Mirror')
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')

    # Set view to simulate inside view (looking out)
    ax.view_init(elev=0, azim=0)

    plt.show()
