import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

from concurrent.futures import ProcessPoolExecutor

import sys
from OpenGL.GL import *
from OpenGL.GLU import *
from OpenGL.GLUT import *

# User-configurable image paths for each projector (edit these to use separate images)
image_paths = [
    r'/home/zeke/Documents/Immersive/Raytracer/Python-Raytracer-master/images/image.png', # Projector 1
    r'/home/zeke/Documents/Immersive/Raytracer/Python-Raytracer-master/images/image.png', # Projector 2
    r'/home/zeke/Desktop/Screenshot at 2025-08-23 13-24-18.png'  # Projector 3
]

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

def load_projector_images(image_paths):
    global projector_images, img_proj_hs, img_proj_ws
    projector_images = [mpimg.imread(path) for path in image_paths]
    img_proj_hs = [img.shape[0] for img in projector_images]
    img_proj_ws = [img.shape[1] for img in projector_images]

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
        u_img = (su + 1) / 2 * (img_proj_ws[i] - 1)
        v_img = (1 - sv) / 2 * (img_proj_hs[i] - 1)
        iu_img = int(np.clip(u_img, 0, img_proj_ws[i] - 1))
        iv_img = int(np.clip(v_img, 0, img_proj_hs[i] - 1))
        color = projector_images[i][iv_img, iu_img]
        local_colors[row, col] += color
        local_hits[row, col] += 1

    return local_hits, local_colors


def init():
    global texture_id, dome_texture
    texture_id = glGenTextures(1)
    glBindTexture(GL_TEXTURE_2D, texture_id)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT)
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, img_width, img_height, 0, GL_RGB, GL_UNSIGNED_BYTE, dome_texture)
    glEnable(GL_TEXTURE_2D)
    glEnable(GL_DEPTH_TEST)
    glClearColor(0.0, 0.0, 0.0, 1.0)
    glEnable(GL_BLEND)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)


def reshape(width, height):
    if height == 0:
        height = 1
    glViewport(0, 0, width, height)
    glMatrixMode(GL_PROJECTION)
    glLoadIdentity()
    gluPerspective(60.0, float(width)/float(height), 0.1, 100.0)
    glMatrixMode(GL_MODELVIEW)


def mouse(button, state, x, y):
    global left_button_down, mouse_x, mouse_y, camera_radius
    if button == GLUT_LEFT_BUTTON:
        if state == GLUT_DOWN:
            left_button_down = True
            mouse_x = x
            mouse_y = y
        else:
            left_button_down = False
    elif button == 3:  # Wheel up - zoom in
        if state == GLUT_DOWN:
            camera_radius *= 0.9
            camera_radius = max(dome_radius * 0.1, camera_radius)
            glutPostRedisplay()
    elif button == 4:  # Wheel down - zoom out
        if state == GLUT_DOWN:
            camera_radius *= 1.1
            camera_radius = min(dome_radius * 0.99, camera_radius)
            glutPostRedisplay()


def motion(x, y):
    global camera_theta, camera_phi, mouse_x, mouse_y, left_button_down
    if left_button_down:
        dx = x - mouse_x
        dy = y - mouse_y
        camera_theta += dx * 0.5  # Adjust sensitivity as needed
        camera_phi -= dy * 0.5
        camera_phi = max(0.01, min(np.pi - 0.01, camera_phi))
        mouse_x = x
        mouse_y = y
        glutPostRedisplay()


def keyboard(key, x, y):
    global camera_radius
    if key == b'q' or key == b'\x1b':
        sys.exit(0)
    elif key == b'z':
        camera_radius *= 0.9
        camera_radius = max(dome_radius * 0.1, camera_radius)
        glutPostRedisplay()
    elif key == b'x':
        camera_radius *= 1.1
        camera_radius = min(dome_radius * 0.99, camera_radius)
        glutPostRedisplay()
    glutPostRedisplay()


def special_keyboard(key, x, y):
    global camera_theta, camera_phi
    if key == GLUT_KEY_LEFT:
        camera_theta -= 0.1
    elif key == GLUT_KEY_RIGHT:
        camera_theta += 0.1
    elif key == GLUT_KEY_UP:
        camera_phi -= 0.1
        camera_phi = max(0.01, camera_phi)
    elif key == GLUT_KEY_DOWN:
        camera_phi += 0.1
        camera_phi = min(np.pi - 0.01, camera_phi)
    glutPostRedisplay()


def display():
    global camera_theta, camera_phi, camera_radius
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
    glLoadIdentity()
    # Camera position
    ex = camera_radius * np.sin(camera_phi) * np.cos(camera_theta)
    ey = camera_radius * np.sin(camera_phi) * np.sin(camera_theta)
    ez = camera_radius * np.cos(camera_phi)
    gluLookAt(ex, ey, ez, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    glBindTexture(GL_TEXTURE_2D, texture_id)
    # Draw dome inner surface
    q = gluNewQuadric()
    gluQuadricTexture(q, GL_TRUE)
    gluQuadricOrientation(q, GLU_INSIDE)
    gluQuadricNormals(q, GLU_SMOOTH)

    # Clip to upper hemisphere (z >= 0)
    glEnable(GL_CLIP_PLANE0)
    plane = (GLdouble * 4)(0.0, 0.0, 1.0, 0.0)
    glClipPlane(GL_CLIP_PLANE0, plane)
    gluSphere(q, dome_radius, 64, 32)
    glDisable(GL_CLIP_PLANE0)

    gluDeleteQuadric(q)
    # Draw mirrors
    glDisable(GL_TEXTURE_2D)
    glColor3f(0.7, 0.7, 0.7)
    for i in range(3):
        mirror_center = mirror_positions[i]
        glPushMatrix()
        glTranslated(mirror_center[0], mirror_center[1], mirror_center[2])
        q = gluNewQuadric()
        gluSphere(q, mirror_radius, 20, 20)
        gluDeleteQuadric(q)
        glPopMatrix()
    # Draw projectors
    glColor3f(0.0, 0.0, 1.0)
    glPointSize(8.0)
    glBegin(GL_POINTS)
    for proj_pos in projector_positions:
        glVertex3fv(proj_pos)
    glEnd()

    # Draw projector labels
    glColor3f(1.0, 1.0, 1.0)
    font = GLUT_BITMAP_HELVETICA_12
    glDisable(GL_DEPTH_TEST)
    for i, proj_pos in enumerate(projector_positions):
        label_pos = proj_pos + np.array([0.0, 0.0, 0.5])
        glRasterPos3fv(label_pos)
        label = str(i + 1).encode('ascii')
        glutBitmapString(font, label)
    glEnable(GL_DEPTH_TEST)

    # Draw FOV as wireframe lines
    glDisable(GL_BLEND)
    glColor3f(1.0, 1.0, 1.0)
    glLineWidth(2.0)
    glBegin(GL_LINES)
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
        # Lines from projector to corners
        for corner in corners:
            glVertex3fv(proj_pos)
            glVertex3fv(corner)
        # Quad edges
        for j in range(4):
            glVertex3fv(corners[j])
            glVertex3fv(corners[(j + 1) % 4])
    glEnd()
    glLineWidth(1.0)
    glEnable(GL_TEXTURE_2D)
    glutSwapBuffers()

# Scene parameters
dome_center = np.array([0.0, 0.0, 0.0])
dome_radius = 10.0

mirror_radius = 1.0
projector_distance = 5.0
mirror_distance = 3.0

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

# OpenGL globals
projector_images = None
img_proj_hs = None
img_proj_ws = None
dome_texture = None
texture_id = 0
camera_theta = 0.0
camera_phi = np.pi / 2.0
camera_radius = dome_radius * 0.8
mouse_x = 0
mouse_y = 0
left_button_down = False

if __name__ == "__main__":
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

    with ProcessPoolExecutor(max_workers=num_workers, initializer=load_projector_images, initargs=(image_paths,)) as executor:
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

    # Prepare texture data
    dome_texture = (np.clip(dome_image, 0, 1) * 255).astype(np.uint8)

    # OpenGL visualization with PTZ
    glutInit(sys.argv)
    glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGB | GLUT_DEPTH)
    glutInitWindowSize(1000, 800)
    glutCreateWindow(b"3D Dome Projection with PTZ Controls")
    init()
    glutDisplayFunc(display)
    glutReshapeFunc(reshape)
    glutMouseFunc(mouse)
    glutMotionFunc(motion)
    glutKeyboardFunc(keyboard)
    glutSpecialFunc(special_keyboard)
    print("PTZ Controls:")
    print("- Drag left mouse: Pan / Tilt")
    print("- Mouse wheel: Zoom in / out")
    print("- Keyboard 'z': Zoom in, 'x': Zoom out")
    print("- Arrow keys: Look around")
    print("- 'q' or ESC: Quit")
    glutMainLoop()

