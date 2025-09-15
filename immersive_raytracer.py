import sys
from concurrent.futures import ProcessPoolExecutor
from typing import List, Tuple, Optional

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
from OpenGL.GL import *
from OpenGL.GLU import *
from OpenGL.GLUT import *

# --- Constants ---
# User-configurable image paths for each projector (edit these to use separate images)
IMAGE_PATHS: List[str] = [
    r'/home/zeke/Documents/Immersive/Raytracer/Sonoma-raytracer/images/REDL.png',  # Projector 1
    r'/home/zeke/Documents/Immersive/Raytracer/Sonoma-raytracer/images/BLUEL.png',  # Projector 2
    r'/home/zeke/Documents/Immersive/Raytracer/Sonoma-raytracer/images/GREENL.png'  # Projector 3
]

# Scene parameters
DOME_CENTER: np.ndarray = np.array([0.0, 0.0, 0.0])
DOME_RADIUS: float = 10.0

MIRROR_RADIUS: float = 1.0
PROJECTOR_DISTANCE: float = 5.0
MIRROR_DISTANCE: float = 3.0

# Simulation parameters
FOV: float = np.pi / 3  # 60 degrees field of view
NUM_U_SAMPLES: int = 1000  # Samples in u (horizontal)
NUM_V_SAMPLES: int = 1000  # Samples in v (vertical)
ASPECT_RATIO: float = 1.0  # Square aspect ratio

IMAGE_HEIGHT: int = 200  # Pixels for latitude (phi: 0 to pi)
IMAGE_WIDTH: int = 400  # Pixels for longitude (theta: 0 to 2pi)

MIRROR_HEIGHT: int = 128
MIRROR_WIDTH: int = 256

# --- Global Variables (for OpenGL and interaction) ---
projector_images: Optional[List[np.ndarray]] = None
image_projector_heights: Optional[List[int]] = None
image_projector_widths: Optional[List[int]] = None
dome_texture_data: Optional[np.ndarray] = None
dome_texture_id: int = 0
mirror_texture_data: Optional[List[np.ndarray]] = None
mirror_texture_ids: Optional[List[int]] = None

camera_theta: float = 0.0
camera_phi: float = np.pi / 2.0
camera_radius: float = DOME_RADIUS * 0.8
mouse_x: int = 0
mouse_y: int = 0
left_button_down: bool = False

DEBUG_RAYS: bool = True  # Set to False to disable ray path visualization
first_draw_call: bool = True  # For one-time debug prints

# --- Vector Utility Functions ---
def normalize_vector(v: np.ndarray) -> np.ndarray:
    """
    Normalizes a 3D vector.

    Args:
        v: The input vector.

    Returns:
        The normalized vector. Returns the original vector if its norm is zero.
    """
    norm = np.linalg.norm(v)
    return v / norm if norm > 0 else v


def reflect_vector(incident: np.ndarray, normal: np.ndarray) -> np.ndarray:
    """
    Calculates the reflection vector.

    Args:
        incident: The incident direction vector (towards the surface).
        normal: The surface normal vector (pointing towards the incident side).

    Returns:
        The reflected direction vector.
    """
    return incident - 2 * np.dot(incident, normal) * normal


def get_orthogonal_basis(central_direction: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generates an orthogonal basis (u, v) perpendicular to the central_direction.

    Args:
        central_direction: The central direction vector.

    Returns:
        A tuple containing two orthogonal vectors (u, v).
    """
    central_direction = normalize_vector(central_direction)
    if np.abs(central_direction[2]) < 0.9:
        tmp = np.array([0, 0, 1])
    else:
        tmp = np.array([0, 1, 0])
    u = normalize_vector(np.cross(central_direction, tmp))
    v = normalize_vector(np.cross(central_direction, u))

    return u, v


# --- Ray Tracing Core Classes and Functions ---
class Ray:
    """
    Represents a ray in 3D space with an origin and direction.
    """

    def __init__(self, origin: np.ndarray, direction: np.ndarray):
        self.origin = np.array(origin, dtype=float)
        self.direction = normalize_vector(np.array(direction, dtype=float))


def ray_sphere_intersect(ray: Ray, center: np.ndarray, radius: float) -> Optional[Tuple[float, np.ndarray]]:
    """
    Calculates the intersection of a ray with a sphere.

    Args:
        ray: The ray to intersect.
        center: The center of the sphere.
        radius: The radius of the sphere.

    Returns:
        A tuple (t, hit_position) for the nearest positive intersection, or None if no intersection.
    """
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

    t_min = np.inf
    hit_pos = None

    for t in [t1, t2]:
        if t > 1e-5 and t < t_min:
            t_min = t
            hit_pos = ray.origin + t * ray.direction

    if hit_pos is not None:
        return t_min, hit_pos
    return None


def load_projector_images(paths: List[str]):
    """
    Loads projector images from specified paths and stores their dimensions globally.

    Args:
        paths: A list of file paths to the projector images.
    """
    global projector_images, image_projector_heights, image_projector_widths
    projector_images = [mpimg.imread(path) for path in paths]
    image_projector_heights = [img.shape[0] for img in projector_images]
    image_projector_widths = [img.shape[1] for img in projector_images]


def _get_ray_parameters(gidx: int) -> Tuple[int, float, float, np.ndarray, np.ndarray]:
    """
    Calculates ray parameters (projector index, su, sv, projector position, mirror center)
    for a given global ray index.
    """
    total_per_proj = NUM_U_SAMPLES * NUM_V_SAMPLES
    i = gidx // total_per_proj
    lidx = gidx % total_per_proj
    iu = lidx // NUM_V_SAMPLES
    iv = lidx % NUM_V_SAMPLES
    su = 2 * (iu + 0.5) / NUM_U_SAMPLES - 1
    sv = 2 * (iv + 0.5) / NUM_V_SAMPLES - 1

    projector_positions, mirror_positions = setup_projector_and_mirror_positions()
    proj_pos = projector_positions[i]
    mirror_center = mirror_positions[i]
    return i, su, sv, proj_pos, mirror_center


def _trace_ray_to_mirror(
    proj_pos: np.ndarray,
    mirror_center: np.ndarray,
    su: float,
    sv: float,
) -> Optional[Tuple[Ray, np.ndarray, np.ndarray, np.ndarray]]:
    """
    Traces a ray from a projector to a mirror and returns relevant hit information.
    """
    central_dir = normalize_vector(mirror_center - proj_pos)
    u, v = get_orthogonal_basis(central_dir)

    dx = su * np.tan(FOV / 2) * ASPECT_RATIO
    dy = sv * np.tan(FOV / 2)
    local_dir = central_dir + dx * u + dy * v
    ray_direction = normalize_vector(local_dir)
    ray = Ray(proj_pos, ray_direction)

    mirror_hit = ray_sphere_intersect(ray, mirror_center, MIRROR_RADIUS)
    if mirror_hit is None:
        return None
    t_m, hit_pos = mirror_hit
    n = normalize_vector(hit_pos - mirror_center)

    if np.dot(ray.direction, n) > 0:
        return None  # Back face

    return ray, hit_pos, n, central_dir


def _sample_projector_image(
    proj_idx: int, su: float, sv: float
) -> Optional[np.ndarray]:
    """
    Samples the projector image for a given ray's (su, sv) coordinates.
    """
    if projector_images is None or image_projector_widths is None or image_projector_heights is None:
        load_projector_images(IMAGE_PATHS)

    if projector_images is None or image_projector_widths is None or image_projector_heights is None:
        return None # Should not happen after load_projector_images

    u_img = (su + 1) / 2 * (image_projector_widths[proj_idx] - 1)
    v_img = (1 - sv) / 2 * (image_projector_heights[proj_idx] - 1)
    iu_img = int(np.clip(u_img, 0, image_projector_widths[proj_idx] - 1))
    iv_img = int(np.clip(v_img, 0, image_projector_heights[proj_idx] - 1))
    return projector_images[proj_idx][iv_img, iu_img]


def _accumulate_on_mirror(
    proj_idx: int,
    hit_pos: np.ndarray,
    mirror_center: np.ndarray,
    central_dir: np.ndarray,
    color: np.ndarray,
    local_mirror_hits: List[np.ndarray],
    local_mirror_colors: List[np.ndarray],
):
    """
    Accumulates color and hit count on the mirror texture.
    """
    pole = -central_dir
    dir_hit = normalize_vector(hit_pos - mirror_center)
    dot_p = np.dot(dir_hit, pole)
    if dot_p < 0:
        return
    phi = np.arccos(np.clip(dot_p, 0, 1))
    u_basis, v_basis = get_orthogonal_basis(pole)
    theta = np.arctan2(np.dot(dir_hit, v_basis), np.dot(dir_hit, u_basis))
    u_tex = (theta + np.pi) / (2 * np.pi)
    v_tex = phi / np.pi
    u_tex = 1 - u_tex  # Flip horizontal for correct orientation
    v_tex = 1 - v_tex  # Flip vertical for correct orientation
    col_m = int(np.clip(u_tex * MIRROR_WIDTH, 0, MIRROR_WIDTH - 1))
    row_m = int(np.clip(v_tex * MIRROR_HEIGHT, 0, MIRROR_HEIGHT - 1))
    local_mirror_colors[proj_idx][row_m, col_m] += color
    local_mirror_hits[proj_idx][row_m, col_m] += 1


def _trace_reflected_ray_to_dome(
    hit_pos: np.ndarray,
    reflected_direction: np.ndarray,
    color: np.ndarray,
    local_dome_hits: np.ndarray,
    local_dome_colors: np.ndarray,
):
    """
    Traces a reflected ray to the dome and accumulates color and hit count.
    """
    new_ray = Ray(hit_pos, reflected_direction)
    dome_hit = ray_sphere_intersect(new_ray, DOME_CENTER, DOME_RADIUS)
    if dome_hit is None:
        return
    t_d, dome_pos = dome_hit

    x, y, z = dome_pos
    r = np.linalg.norm(dome_pos)
    if r < 1e-5:
        return
    theta = np.arctan2(x, -y)
    phi = np.arccos(np.clip(z / r, -1, 1))
    u_tex = (theta + np.pi) / (2 * np.pi)
    v_tex = phi / np.pi
    col = int(np.clip(u_tex * IMAGE_WIDTH, 0, IMAGE_WIDTH - 1))
    row = int(np.clip(v_tex * IMAGE_HEIGHT, 0, IMAGE_HEIGHT - 1))

    local_dome_colors[row, col] += color
    local_dome_hits[row, col] += 1


def compute_chunk(start: int, size: int) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray], List[np.ndarray]]:
    """
    Computes ray tracing for a chunk of rays, accumulating hits and colors for the dome and mirrors.

    Args:
        start: The starting global index for this chunk of rays.
        size: The number of rays to process in this chunk.

    Returns:
        A tuple containing:
        - local_dome_hits: A 2D numpy array of hit counts for the dome.
        - local_dome_colors: A 3D numpy array of accumulated colors for the dome.
        - local_mirror_hits: A list of 2D numpy arrays of hit counts for each mirror.
        - local_mirror_colors: A list of 3D numpy arrays of accumulated colors for each mirror.
    """
    local_dome_hits = np.zeros((IMAGE_HEIGHT, IMAGE_WIDTH))
    local_dome_colors = np.zeros((IMAGE_HEIGHT, IMAGE_WIDTH, 3))
    local_mirror_hits = [np.zeros((MIRROR_HEIGHT, MIRROR_WIDTH)) for _ in range(3)]
    local_mirror_colors = [np.zeros((MIRROR_HEIGHT, MIRROR_WIDTH, 3)) for _ in range(3)]

    for gidx in range(start, start + size):
        proj_idx, su, sv, proj_pos, mirror_center = _get_ray_parameters(gidx)

        mirror_trace_result = _trace_ray_to_mirror(proj_pos, mirror_center, su, sv)
        if mirror_trace_result is None:
            continue
        ray, hit_pos, n, central_dir = mirror_trace_result

        color = _sample_projector_image(proj_idx, su, sv)
        if color is None:
            continue

        _accumulate_on_mirror(
            proj_idx, hit_pos, mirror_center, central_dir, color, local_mirror_hits, local_mirror_colors
        )

        reflected_direction = reflect_vector(ray.direction, n)
        _trace_reflected_ray_to_dome(hit_pos, reflected_direction, color, local_dome_hits, local_dome_colors)

    return local_dome_hits, local_dome_colors, local_mirror_hits, local_mirror_colors


# --- OpenGL Visualization Functions ---
def initialize_opengl():
    """
    Initializes OpenGL settings and textures for the dome and mirrors.
    """
    global dome_texture_id, dome_texture_data, mirror_texture_ids, mirror_texture_data

    # Dome texture
    dome_texture_id = glGenTextures(1)
    glBindTexture(GL_TEXTURE_2D, dome_texture_id)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT)
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, IMAGE_WIDTH, IMAGE_HEIGHT, 0, GL_RGB, GL_UNSIGNED_BYTE, dome_texture_data)

    # Mirror textures
    mirror_texture_ids = glGenTextures(3)
    for i in range(3):
        tid = mirror_texture_ids[i]
        glBindTexture(GL_TEXTURE_2D, tid)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT)
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, MIRROR_WIDTH, MIRROR_HEIGHT, 0, GL_RGB, GL_UNSIGNED_BYTE, mirror_texture_data[i])

    glEnable(GL_TEXTURE_2D)
    glEnable(GL_DEPTH_TEST)
    glClearColor(0.0, 0.0, 0.0, 1.0)
    glEnable(GL_BLEND)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)


def reshape_window(width: int, height: int):
    """
    Reshapes the OpenGL viewport and projection matrix when the window is resized.

    Args:
        width: The new width of the window.
        height: The new height of the window.
    """
    if height == 0:
        height = 1
    glViewport(0, 0, width, height)
    glMatrixMode(GL_PROJECTION)
    glLoadIdentity()
    gluPerspective(60.0, float(width) / float(height), 0.1, 100.0)
    glMatrixMode(GL_MODELVIEW)


def handle_mouse_click(button: int, state: int, x: int, y: int):
    """
    Handles mouse click events for camera control (panning and zooming).

    Args:
        button: The mouse button that was pressed or released.
        state: The state of the button (GLUT_DOWN or GLUT_UP).
        x: The x-coordinate of the mouse pointer.
        y: The y-coordinate of the mouse pointer.
    """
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
            camera_radius = max(DOME_RADIUS * 0.1, camera_radius)
            glutPostRedisplay()
    elif button == 4:  # Wheel down - zoom out
        if state == GLUT_DOWN:
            camera_radius *= 1.1
            camera_radius = min(DOME_RADIUS * 0.99, camera_radius)
            glutPostRedisplay()


def handle_mouse_motion(x: int, y: int):
    """
    Handles mouse motion events for camera panning.

    Args:
        x: The current x-coordinate of the mouse pointer.
        y: The current y-coordinate of the mouse pointer.
    """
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


def handle_keyboard_input(key: bytes, x: int, y: int):
    """
    Handles keyboard input for zooming and quitting.

    Args:
        key: The ASCII value of the key pressed.
        x: The x-coordinate of the mouse pointer when the key was pressed.
        y: The y-coordinate of the mouse pointer when the key was pressed.
    """
    global camera_radius
    if key == b'q' or key == b'\x1b':
        sys.exit(0)
    elif key == b'z':
        camera_radius *= 0.9
        camera_radius = max(DOME_RADIUS * 0.1, camera_radius)
        glutPostRedisplay()
    elif key == b'x':
        camera_radius *= 1.1
        camera_radius = min(DOME_RADIUS * 0.99, camera_radius)
        glutPostRedisplay()
    glutPostRedisplay()


def handle_special_keyboard_input(key: int, x: int, y: int):
    """
    Handles special keyboard input (e.g., arrow keys) for camera rotation.

    Args:
        key: The special key pressed (e.g., GLUT_KEY_LEFT).
        x: The x-coordinate of the mouse pointer when the key was pressed.
        y: The y-coordinate of the mouse pointer when the key was pressed.
    """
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


def draw_dome():
    """
    Draws the inner surface of the dome with its texture.
    """
    global dome_texture_id
    glBindTexture(GL_TEXTURE_2D, dome_texture_id)
    q = gluNewQuadric()
    gluQuadricTexture(q, GL_TRUE)
    gluQuadricOrientation(q, GLU_INSIDE)
    gluQuadricNormals(q, GLU_SMOOTH)

    # Clip to upper hemisphere (z >= 0)
    glEnable(GL_CLIP_PLANE0)
    plane = (GLdouble * 4)(0.0, 0.0, 1.0, 0.0)
    glClipPlane(GL_CLIP_PLANE0, plane)
    gluSphere(q, DOME_RADIUS, 64, 32)
    glDisable(GL_CLIP_PLANE0)
    gluDeleteQuadric(q)


def draw_mirrors(projector_positions: List[np.ndarray], mirror_positions: List[np.ndarray]):
    """
    Draws the mirrors with their respective textures.

    Args:
        projector_positions: List of 3D positions for each projector.
        mirror_positions: List of 3D positions for each mirror.
    """
    global mirror_texture_ids
    glColor3f(1.0, 1.0, 1.0)
    for i in range(3):
        proj_pos = projector_positions[i]
        mirror_center = mirror_positions[i]
        central_dir = normalize_vector(mirror_center - proj_pos)
        pole = -central_dir
        glPushMatrix()
        glTranslated(mirror_center[0], mirror_center[1], mirror_center[2])
        # Rotate to align local z with pole
        up = np.array([0.0, 0.0, 1.0])
        dot_up_pole = np.dot(up, pole)
        if abs(dot_up_pole) < 0.999:
            axis = np.cross(up, pole)
            axis_norm = np.linalg.norm(axis)
            if axis_norm > 1e-6:
                axis = axis / axis_norm
                angle = np.arccos(np.clip(dot_up_pole, -1, 1))
                glRotatef(np.degrees(angle), axis[0], axis[1], axis[2])
        glBindTexture(GL_TEXTURE_2D, mirror_texture_ids[i])
        q = gluNewQuadric()
        gluQuadricTexture(q, GL_TRUE)
        gluQuadricOrientation(q, GLU_OUTSIDE)
        gluQuadricNormals(q, GLU_SMOOTH)
        gluSphere(q, MIRROR_RADIUS, 32, 16)
        gluDeleteQuadric(q)
        glPopMatrix()
    glDisable(GL_TEXTURE_2D)


def draw_projectors(projector_positions: List[np.ndarray]):
    """
    Draws the projector points and their labels.

    Args:
        projector_positions: List of 3D positions for each projector.
    """
    glColor3f(0.0, 0.0, 1.0)
    glPointSize(8.0)
    glBegin(GL_POINTS)
    for proj_pos in projector_positions:
        glVertex3fv(proj_pos)
    glEnd()

    # Draw projector labels
    glColor3f(1.0, 1.0, 1.0)
    font = GLUT_BITMAP_8_BY_13 # type: ignore
    glDisable(GL_DEPTH_TEST)
    for i, proj_pos in enumerate(projector_positions):
        label_pos = proj_pos + np.array([0.0, 0.0, 0.5])
        glRasterPos3fv(label_pos)
        label = str(i + 1).encode('ascii')
        glutBitmapString(font, label)
    glEnable(GL_DEPTH_TEST)


def draw_fov_wireframe(projector_positions: List[np.ndarray], mirror_positions: List[np.ndarray]):
    """
    Draws the field of view (FOV) as wireframe lines for each projector.

    Args:
        projector_positions: List of 3D positions for each projector.
        mirror_positions: List of 3D positions for each mirror.
    """
    glDisable(GL_BLEND)
    glColor3f(1.0, 1.0, 1.0)
    glLineWidth(2.0)
    glBegin(GL_LINES)
    for i in range(3):
        proj_pos = projector_positions[i]
        mirror_center = mirror_positions[i]
        central_dir = normalize_vector(mirror_center - proj_pos)
        u, v = get_orthogonal_basis(central_dir)
        dist_to_mirror = np.linalg.norm(mirror_center - proj_pos) - MIRROR_RADIUS
        tan_half = np.tan(FOV / 2)
        wx = dist_to_mirror * tan_half * ASPECT_RATIO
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


def draw_debug_rays(projector_positions: List[np.ndarray], mirror_positions: List[np.ndarray]):
    """
    Draws debug ray paths from a specific projector to the mirror and then to the dome.
    """
    global first_draw_call
    i = 2  # Projector 3
    proj_pos = projector_positions[i]
    mirror_center = mirror_positions[i]
    central_dir = normalize_vector(mirror_center - proj_pos)
    u, v = get_orthogonal_basis(central_dir)
    fov_rad = FOV / 2
    aspect_ratio = ASPECT_RATIO

    # 5 sample points: center and inset edges for angled rays that hit
    samples = [
        (0.0, 0.0),  # Center
        (0.5, 0.5),  # Top-right
        (0.5, -0.5),  # Bottom-right
        (-0.5, 0.5),  # Top-left
        (-0.5, -0.5)  # Bottom-left
    ]

    glDisable(GL_TEXTURE_2D)
    glDisable(GL_BLEND)
    glLineWidth(3.0)

    for su, sv in samples:
        dx = su * np.tan(fov_rad) * aspect_ratio
        dy = sv * np.tan(fov_rad)
        local_dir = central_dir + dx * u + dy * v
        ray_direction = normalize_vector(local_dir)
        ray = Ray(proj_pos, ray_direction)

        # Mirror intersection
        mirror_hit = ray_sphere_intersect(ray, mirror_center, MIRROR_RADIUS)
        if mirror_hit is None:
            if first_draw_call:
                print(f"Debug: Ray with su={su:.2f}, sv={sv:.2f} misses mirror")
            continue
        t_m, hit_pos = mirror_hit
        n = normalize_vector(hit_pos - mirror_center)
        if np.dot(ray.direction, n) > 0:
            if first_draw_call:
                print(f"Debug: Ray with su={su:.2f}, sv={sv:.2f} hits back face (dot={np.dot(ray.direction, n):.3f})")
            continue  # Back face

        # Draw projector to mirror (green)
        glColor3f(0.0, 1.0, 0.0)
        glBegin(GL_LINES)
        glVertex3fv(proj_pos)
        glVertex3fv(hit_pos)
        glEnd()

        # Reflect to dome
        reflected_direction = reflect_vector(ray.direction, n)
        new_ray = Ray(hit_pos, reflected_direction)
        dome_hit = ray_sphere_intersect(new_ray, DOME_CENTER, DOME_RADIUS)
        if dome_hit is None:
            continue
        t_d, dome_pos = dome_hit

        # Draw mirror to dome (blue)
        glColor3f(0.0, 0.0, 1.0)
        glBegin(GL_LINES)
        glVertex3fv(hit_pos)
        glVertex3fv(dome_pos)
        glEnd()

    glLineWidth(1.0)
    glEnable(GL_TEXTURE_2D)
    glEnable(GL_BLEND)

    if first_draw_call:
        first_draw_call = False


def display_scene():
    """
    The main display function for OpenGL, rendering the dome, mirrors, and projectors.
    """
    global camera_theta, camera_phi, camera_radius

    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
    glLoadIdentity()

    # Camera position
    ex = camera_radius * np.sin(camera_phi) * np.cos(camera_theta)
    ey = camera_radius * np.sin(camera_phi) * np.sin(camera_theta)
    ez = camera_radius * np.cos(camera_phi)
    gluLookAt(ex, ey, ez, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)

    projector_positions, mirror_positions = setup_projector_and_mirror_positions()

    draw_dome()
    draw_mirrors(projector_positions, mirror_positions)
    draw_projectors(projector_positions)
    draw_fov_wireframe(projector_positions, mirror_positions)

    if DEBUG_RAYS:
        draw_debug_rays(projector_positions, mirror_positions)

    glutSwapBuffers()


def setup_projector_and_mirror_positions() -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """
    Calculates and returns the positions for the projectors and mirrors.

    Returns:
        A tuple containing two lists:
        - projector_positions: List of 3D positions for each projector.
        - mirror_positions: List of 3D positions for each mirror.
    """
    projector_positions: List[np.ndarray] = []
    mirror_positions: List[np.ndarray] = []
    for i in range(3):
        ang = 2 * np.pi * i / 3
        dir_vec = np.array([np.cos(ang), np.sin(ang), 0.0])
        proj_pos = PROJECTOR_DISTANCE * dir_vec
        mirror_pos = MIRROR_DISTANCE * dir_vec
        projector_positions.append(proj_pos)
        mirror_positions.append(mirror_pos)
    return projector_positions, mirror_positions


if __name__ == "__main__":
    # Accumulators for all projectors
    total_dome_hits = np.zeros((IMAGE_HEIGHT, IMAGE_WIDTH))
    total_dome_colors = np.zeros((IMAGE_HEIGHT, IMAGE_WIDTH, 3))

    total_mirror_hits = [np.zeros((MIRROR_HEIGHT, MIRROR_WIDTH)) for _ in range(3)]
    total_mirror_colors = [np.zeros((MIRROR_HEIGHT, MIRROR_WIDTH, 3)) for _ in range(3)]

    # Parallel simulation across 28 cores
    total_rays = 3 * NUM_U_SAMPLES * NUM_V_SAMPLES
    num_workers = 28
    chunk_size = total_rays // num_workers
    chunks = []
    for w in range(num_workers):
        start = w * chunk_size
        size = chunk_size if w < num_workers - 1 else total_rays - start
        chunks.append((start, size))

    with ProcessPoolExecutor(max_workers=num_workers, initializer=load_projector_images, initargs=(IMAGE_PATHS,)) as executor:
        futures = [executor.submit(compute_chunk, start, size) for start, size in chunks]
        for future in futures:
            d_hits, d_cols, m_hits, m_cols = future.result()
            total_dome_hits += d_hits
            total_dome_colors += d_cols
            for j in range(3):
                total_mirror_hits[j] += m_hits[j]
                total_mirror_colors[j] += m_cols[j]

    # Compute dome image
    dome_image = np.zeros((IMAGE_HEIGHT, IMAGE_WIDTH, 3))
    mask = total_dome_hits > 0
    dome_image[mask] = total_dome_colors[mask] / total_dome_hits[mask][:, np.newaxis]

    # Compute mirror images
    mirror_images = []
    for j in range(3):
        m_mask = total_mirror_hits[j] > 0
        m_image = np.zeros((MIRROR_HEIGHT, MIRROR_WIDTH, 3))
        m_image[m_mask] = total_mirror_colors[j][m_mask] / total_mirror_hits[j][m_mask][:, np.newaxis]
        mirror_images.append(m_image)

    # Visualize projected image
    plt.figure(figsize=(10, 5))
    plt.imshow(dome_image, extent=[-180, 180, 90, -90], origin='lower', interpolation='bilinear')
    plt.title('Projected Image on Dome from All Projectors')
    plt.xlabel('Longitude (degrees)')
    plt.ylabel('Latitude (degrees)')
    plt.show()

    # Prepare texture data
    dome_texture_data = (np.clip(dome_image, 0, 1) * 255).astype(np.uint8)
    mirror_texture_data = [(np.clip(m_img, 0, 1) * 255).astype(np.uint8) for m_img in mirror_images]

    # OpenGL visualization with PTZ
    glutInit(sys.argv)
    glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGB | GLUT_DEPTH)
    glutInitWindowSize(1000, 800)
    glutCreateWindow(b"3D Dome Projection with PTZ Controls")
    initialize_opengl()
    glutDisplayFunc(display_scene)
    glutReshapeFunc(reshape_window)
    glutMouseFunc(handle_mouse_click)
    glutMotionFunc(handle_mouse_motion)
    glutKeyboardFunc(handle_keyboard_input)
    glutSpecialFunc(handle_special_keyboard_input)
    print("PTZ Controls:")
    print("- Drag left mouse: Pan / Tilt")
    print("- Mouse wheel: Zoom in / out")
    print("- Keyboard 'z': Zoom in, 'x': Zoom out")
    print("- Arrow keys: Look around")
    print("- 'q' or ESC: Quit")
    glutMainLoop()

