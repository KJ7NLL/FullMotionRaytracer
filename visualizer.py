import sys
import numpy as np
from OpenGL.GL import *
from OpenGL.GLU import *
from OpenGL.GLUT import *
from OpenGL.GLUT import GLUT_BITMAP_8_BY_13

from utils import normalize, Ray, rotation_matrix, ray_plane_intersect
from utils import ray_sphere_intersect, get_ortho_basis, reflect
from input_handler import InputHandler
from models.projector import Projector
from models.mirror import Mirror
from models.dome import Dome
from models.model_3d import Model3D
from configs import global_config # Import global_config

# Module globals for rendering
texture_id = 0
mirror_texture_ids = None
first_draw = True
debug_rays = True
debug_rays_enabled = True

# Cache for debug ray paths
_cached_ray_paths = None
_cached_ray_hash = None

# Scene globals (set in run_visualization)
_projectors: list[Projector] = None
_mirrors: list[Mirror] = None
_planes: list = None
_dome: Dome = None
_models: list[Model3D] = None
_mesh_face_colors: np.ndarray = None
input_handler = None


def toggle_debug_rays():
    """Toggle debug ray visualization."""
    global debug_rays_enabled
    debug_rays_enabled = not debug_rays_enabled
    from OpenGL.GLUT import glutPostRedisplay
    glutPostRedisplay()
    print(f"Debug rays: {'ON' if debug_rays_enabled else 'OFF'}")


def invalidate_ray_cache():
    """Invalidate the debug ray cache (call when scene changes)."""
    global _cached_ray_hash
    _cached_ray_hash = None


def _compute_scene_hash():
    """Compute hash of scene geometry for cache invalidation."""
    import hashlib
    h = hashlib.md5()

    for proj in _projectors:
        h.update(proj.position.tobytes())
        h.update(proj.orientation.tobytes())
        if hasattr(proj, 'u_axis'):
            h.update(proj.u_axis.tobytes())

    for plane in _planes:
        h.update(plane.position.tobytes())
        h.update(plane.normal.tobytes())

    for mirror in _mirrors:
        h.update(mirror.position.tobytes())
        h.update(np.array([mirror.radius]).tobytes())

    return h.hexdigest()


def _find_extreme_valid_rays(projector):
    """
    Find boundary of FOV region that hits spherical mirror.

    Samples a 2D grid in FOV space, finds all rays that hit spherical mirror,
    then returns only the boundary rays (outline of the valid region).

    Returns list of (su, sv) samples forming the boundary.
    """
    proj_pos = projector.position
    central_dir = normalize(projector.orientation)
    u = normalize(projector.u_axis)
    v = normalize(projector.v_axis)
    fov_rad = projector.vert_fov_rad / 2
    aspect_ratio = projector.image_aspect

    def ray_hits_sphere(su, sv):
        """Check if ray eventually hits a spherical mirror."""
        dx = su * np.tan(fov_rad) * aspect_ratio
        dy = sv * np.tan(fov_rad)
        local_dir = central_dir + dx * u + dy * v
        ray_dir = normalize(local_dir)
        ray_origin = proj_pos.copy()

        max_bounces = 10
        for bounce in range(max_bounces):
            ray = Ray(ray_origin, ray_dir)
            closest_t = float('inf')
            closest_hit = None
            closest_normal = None
            hit_type = None

            # Check planes
            for plane in _planes:
                half_w = plane.size[0] / 2
                half_h = plane.size[1] / 2
                result = ray_plane_intersect(ray, plane.position, plane.normal, half_w, half_h, plane.u_axis, plane.v_axis)
                if result is not None:
                    t, hit_pos, normal = result
                    if t > 0 and t < closest_t:
                        closest_t = t
                        closest_hit = hit_pos
                        closest_normal = normal
                        hit_type = 'plane'

            # Check spherical mirrors
            for mirror in _mirrors:
                mirror_hit = ray_sphere_intersect(ray, mirror.position, mirror.radius)
                if mirror_hit is not None:
                    t_m, hit_pos = mirror_hit
                    n = normalize(hit_pos - mirror.position)
                    if np.dot(ray_dir, n) < 0 and t_m > 0 and t_m < closest_t:
                        closest_t = t_m
                        closest_hit = hit_pos
                        closest_normal = n
                        hit_type = 'sphere'

            if hit_type == 'sphere':
                return True

            if closest_hit is None:
                return False

            # Reflect and continue
            ray_dir = reflect(ray_dir, closest_normal)
            ray_origin = closest_hit + closest_normal * 0.001

        return False

    # Sample 2D grid in FOV space
    grid_res = 40
    hit_grid = np.zeros((grid_res, grid_res), dtype=bool)

    for i in range(grid_res):
        for j in range(grid_res):
            su = -1.0 + 2.0 * i / (grid_res - 1)
            sv = -1.0 + 2.0 * j / (grid_res - 1)
            hit_grid[i, j] = ray_hits_sphere(su, sv)

    # Find boundary pixels (pixels that hit but have neighbor that doesn't)
    boundary_samples = []

    for i in range(grid_res):
        for j in range(grid_res):
            if not hit_grid[i, j]:
                continue

            # Check if on boundary (has a non-hit neighbor)
            is_boundary = False
            for di in [-1, 0, 1]:
                for dj in [-1, 0, 1]:
                    if di == 0 and dj == 0:
                        continue
                    ni, nj = i + di, j + dj
                    if ni < 0 or ni >= grid_res or nj < 0 or nj >= grid_res:
                        is_boundary = True
                        break
                    if not hit_grid[ni, nj]:
                        is_boundary = True
                        break
                if is_boundary:
                    break

            if is_boundary:
                su = -1.0 + 2.0 * i / (grid_res - 1)
                sv = -1.0 + 2.0 * j / (grid_res - 1)
                boundary_samples.append((su, sv))

    return boundary_samples if boundary_samples else [(0.0, 0.0)]


def _compute_debug_ray_paths():
    """Compute debug ray paths and return list of segments to draw."""
    segments = []  # list of (start, end, color)
    spots = []     # list of (pos,) for deposit spots

    if not _projectors:
        return segments, spots

    i = min(global_config.sampling.get('debug_ray_projector_idx', 0), len(_projectors) - 1)
    projector = _projectors[i]

    proj_pos = projector.position
    central_dir = normalize(projector.orientation)
    u = normalize(projector.u_axis)
    v = normalize(projector.v_axis)
    fov_rad = projector.vert_fov_rad / 2
    aspect_ratio = projector.image_aspect

    # Find extreme valid rays automatically
    samples = _find_extreme_valid_rays(projector)

    bounce_colors = [
        (0.0, 1.0, 0.0),  # green
        (1.0, 1.0, 0.0),  # yellow
        (1.0, 0.5, 0.0),  # orange
        (1.0, 0.0, 0.0),  # red
        (1.0, 0.0, 1.0),  # magenta
    ]

    for su, sv in samples:
        dx = su * np.tan(fov_rad) * aspect_ratio
        dy = sv * np.tan(fov_rad)
        local_dir = central_dir + dx * u + dy * v
        ray_dir = normalize(local_dir)

        ray_origin = proj_pos.copy()
        ray_direction = ray_dir.copy()
        ray_intensity = 1.0

        max_bounces = global_config.sampling.get('max_bounces', 8)

        for bounce in range(max_bounces):
            ray = Ray(ray_origin, ray_direction)

            closest_t = float('inf')
            closest_hit = None
            closest_normal = None
            hit_type = None
            hit_reflectivity = 0.0

            # Check planes
            for plane in _planes:
                half_w = plane.size[0] / 2
                half_h = plane.size[1] / 2
                result = ray_plane_intersect(ray, plane.position, plane.normal, half_w, half_h, plane.u_axis, plane.v_axis)
                if result is not None:
                    t, hit_pos, normal = result
                    if t > 0 and t < closest_t:
                        closest_t = t
                        closest_hit = hit_pos
                        closest_normal = normal
                        hit_reflectivity = plane.reflectivity
                        hit_type = 'plane'

            # Check spherical mirrors
            for mirror in _mirrors:
                mirror_hit = ray_sphere_intersect(ray, mirror.position, mirror.radius)
                if mirror_hit is not None:
                    t_m, hit_pos = mirror_hit
                    n = normalize(hit_pos - mirror.position)
                    if np.dot(ray.direction, n) < 0 and t_m < closest_t:
                        closest_t = t_m
                        closest_hit = hit_pos
                        closest_normal = n
                        hit_reflectivity = mirror.reflectivity
                        hit_type = 'sphere'

            # Check meshes
            for model in _models:
                for face in model.faces:
                    v0 = model.vertices[face[0]]
                    v1 = model.vertices[face[1]]
                    v2 = model.vertices[face[2]]

                    edge1 = v1 - v0
                    edge2 = v2 - v0
                    h = np.cross(ray.direction, edge2)
                    a = np.dot(edge1, h)

                    if abs(a) < 1e-8:
                        continue

                    f = 1.0 / a
                    s = ray.origin - v0
                    u_bary = f * np.dot(s, h)

                    if u_bary < 0.0 or u_bary > 1.0:
                        continue

                    q = np.cross(s, edge1)
                    v_bary = f * np.dot(ray.direction, q)

                    if v_bary < 0.0 or u_bary + v_bary > 1.0:
                        continue

                    t_mesh = f * np.dot(edge2, q)

                    if t_mesh > 0 and t_mesh < closest_t:
                        closest_t = t_mesh
                        closest_hit = ray.origin + ray.direction * t_mesh
                        face_normal = normalize(np.cross(edge1, edge2))
                        if np.dot(ray.direction, face_normal) > 0:
                            closest_normal = -face_normal
                        else:
                            closest_normal = face_normal
                        hit_reflectivity = model.reflectivity
                        hit_type = 'mesh'

            # Check dome
            dome_hit = ray_sphere_intersect(ray, _dome.center, _dome.radius)
            if dome_hit is not None:
                t_d, hit_pos = dome_hit
                n = normalize(hit_pos - _dome.center)
                if np.dot(ray.direction, n) > 0 and t_d < closest_t:
                    closest_t = t_d
                    closest_hit = hit_pos
                    closest_normal = n
                    hit_reflectivity = _dome.reflectivity
                    hit_type = 'dome'

            if closest_hit is None:
                break

            # Store segment
            color_idx = min(bounce, len(bounce_colors) - 1)
            base_color = bounce_colors[color_idx]
            color = (base_color[0] * ray_intensity, base_color[1] * ray_intensity, base_color[2] * ray_intensity)
            segments.append((ray_origin.copy(), closest_hit.copy(), color))

            # Store deposit spot
            deposit = (1.0 - hit_reflectivity) * ray_intensity
            if deposit > 0.1:
                spots.append(closest_hit.copy())

            ray_intensity *= hit_reflectivity

            if hit_type == 'dome' or hit_reflectivity < 0.01 or ray_intensity < 0.01:
                break

            ray_direction = reflect(ray_direction, closest_normal)
            ray_origin = closest_hit + closest_normal * 0.001

    return segments, spots


def init(dome_texture: np.ndarray, mirror_textures: list[np.ndarray]):
    global texture_id, mirror_texture_ids
    texture_id = glGenTextures(1)
    glBindTexture(GL_TEXTURE_2D, texture_id)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT)

    h, w = dome_texture.shape[:2]
    dome_texture_flipped = np.ascontiguousarray(dome_texture[::-1])
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, w, h, 0, GL_RGB, GL_UNSIGNED_BYTE, dome_texture_flipped)

    # Mirror textures (for spherical mirror visualization)
    n_mirror_tex = min(len(mirror_textures), len(_mirrors))
    if n_mirror_tex > 0:
        mirror_texture_ids = glGenTextures(n_mirror_tex)
        for i in range(n_mirror_tex):
            tex = mirror_textures[i]
            h, w = tex.shape[:2]
            tid = mirror_texture_ids[i] if n_mirror_tex > 1 else mirror_texture_ids
            glBindTexture(GL_TEXTURE_2D, tid)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT)
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, w, h, 0, GL_RGB, GL_UNSIGNED_BYTE, tex)
    else:
        mirror_texture_ids = None

    glEnable(GL_TEXTURE_2D)
    glEnable(GL_DEPTH_TEST)
    glClearColor(0.0, 0.0, 0.0, 1.0)
    glEnable(GL_BLEND)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

def update_projection():
    """Update projection matrix with current FOV."""
    global input_handler
    viewport = glGetIntegerv(GL_VIEWPORT)
    width = viewport[2]
    height = viewport[3]
    if height == 0:
        height = 1
    glMatrixMode(GL_PROJECTION)
    glLoadIdentity()
    fov = input_handler.camera_fov if input_handler else global_config.sampling['camera_fov_deg']
    gluPerspective(fov, float(width)/float(height), global_config.sampling['camera_near'], global_config.sampling['camera_far'])
    glMatrixMode(GL_MODELVIEW)


def reshape(width: int, height: int):
    if height == 0:
        height = 1
    glViewport(0, 0, width, height)
    update_projection()

def init_model_display_lists():
    """Create OpenGL display lists for all models."""
    if not _models:
        return

    for model in _models:
        if len(model.faces) == 0:
            continue

        model.display_list_id = glGenLists(1)
        glNewList(model.display_list_id, GL_COMPILE)

        glBegin(GL_TRIANGLES)
        for face_idx, face in enumerate(model.faces):
            normal = model.face_normals[face_idx]
            glNormal3fv(normal)
            for vert_idx in face:
                glVertex3fv(model.vertices[vert_idx])
        glEnd()

        glEndList()


def draw_models():
    """Render 3D models with per-face projected colors."""
    global _mesh_face_colors

    if not _models:
        return

    glDisable(GL_TEXTURE_2D)

    tri_offset = 0
    for model in _models:
        if len(model.faces) == 0:
            continue

        transformed = model.get_transformed_vertices()

        glBegin(GL_TRIANGLES)
        for face_idx, face in enumerate(model.faces):
            # Get face color from raytraced results
            if _mesh_face_colors is not None and tri_offset + face_idx < len(_mesh_face_colors):
                color = _mesh_face_colors[tri_offset + face_idx]
                # Use color if it has any projected light, otherwise use dark gray
                if np.max(color) > 0.01:
                    glColor3f(color[0], color[1], color[2])
                else:
                    glColor3f(0.1, 0.1, 0.1)
            else:
                glColor3f(0.1, 0.1, 0.1)

            normal = model.face_normals[face_idx]
            glNormal3fv(normal)
            for vert_idx in face:
                glVertex3fv(transformed[vert_idx])
        glEnd()

        tri_offset += len(model.faces)

    glEnable(GL_TEXTURE_2D)


def draw_planes():
    """Render flat plane mirrors as quads."""
    if not _planes:
        return

    glDisable(GL_TEXTURE_2D)
    glColor3f(0.6, 0.6, 0.8)

    for plane in _planes:
        half_w = plane.size[0] / 2
        half_h = plane.size[1] / 2
        pos = plane.position
        u = plane.u_axis
        v = plane.v_axis

        corners = [
            pos - half_w * u - half_h * v,
            pos + half_w * u - half_h * v,
            pos + half_w * u + half_h * v,
            pos - half_w * u + half_h * v,
        ]

        glBegin(GL_QUADS)
        glNormal3fv(plane.normal)
        for c in corners:
            glVertex3fv(c)
        glEnd()

        # Draw normal as line for debugging
        glColor3f(1.0, 1.0, 0.0)
        glBegin(GL_LINES)
        glVertex3fv(pos)
        glVertex3fv(pos + plane.normal * 0.2)
        glEnd()
        glColor3f(0.6, 0.6, 0.8)

    glEnable(GL_TEXTURE_2D)


def display():
    global input_handler, _projectors, _mirrors, _dome, _dome_img_width, _dome_img_height, _mirror_tex_width, _mirror_tex_height
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
    glLoadIdentity()

    # Camera position relative to target
    target = input_handler.camera_target
    ex = target[0] + input_handler.camera_radius * np.sin(input_handler.camera_phi) * np.cos(input_handler.camera_theta)
    ey = target[1] + input_handler.camera_radius * np.sin(input_handler.camera_phi) * np.sin(input_handler.camera_theta)
    ez = target[2] + input_handler.camera_radius * np.cos(input_handler.camera_phi)
    gluLookAt(ex, ey, ez, target[0], target[1], target[2], 0.0, 0.0, 1.0)
    glBindTexture(GL_TEXTURE_2D, texture_id)
    # Draw dome inner surface
    q = gluNewQuadric()
    gluQuadricTexture(q, GL_TRUE)
    gluQuadricOrientation(q, GLU_INSIDE)
    gluQuadricNormals(q, GLU_SMOOTH)

    gluSphere(q, _dome.radius, 64, 64)

    gluDeleteQuadric(q)
    # Draw mirrors
    glColor3f(1.0, 1.0, 1.0)
    for i, mirror in enumerate(_mirrors):
        glPushMatrix()

        # Create a 4x4 transformation matrix
        model_matrix = np.identity(4)
        model_matrix[:3, :3] = mirror.to_global_rot
        model_matrix[:3, 3] = mirror.position

        glMultMatrixf(model_matrix.T)

        # Bind mirror texture if available
        if mirror_texture_ids is not None and i < len(_mirrors):
            if isinstance(mirror_texture_ids, (list, np.ndarray)) and len(mirror_texture_ids) > i:
                glBindTexture(GL_TEXTURE_2D, mirror_texture_ids[i])
            elif not isinstance(mirror_texture_ids, (list, np.ndarray)):
                glBindTexture(GL_TEXTURE_2D, mirror_texture_ids)

        q = gluNewQuadric()
        gluQuadricTexture(q, GL_TRUE)
        gluQuadricOrientation(q, GLU_OUTSIDE)
        gluQuadricNormals(q, GLU_SMOOTH)
        gluSphere(q, mirror.radius, 32, 16)
        gluDeleteQuadric(q)
        glPopMatrix()

    # Draw 3D models
    draw_models()

    # Draw flat mirrors
    draw_planes()

    glDisable(GL_TEXTURE_2D)

    # Draw projectors
    glColor3f(0.0, 0.0, 1.0)
    glPointSize(global_config.sampling['projector_marker_size'])
    glBegin(GL_POINTS)
    for projector in _projectors: # Iterate over Projector objects
        glVertex3fv(projector.position) # Access position from Projector object
    glEnd()

    # Draw projector labels
    glColor3f(1.0, 1.0, 1.0)
    font = GLUT_BITMAP_8_BY_13
    glDisable(GL_DEPTH_TEST)
    for i, projector in enumerate(_projectors): # Iterate over Projector objects
        label_pos = projector.position + np.array([0.0, 0.0, global_config.sampling['projector_label_offset_z']])
        glRasterPos3fv(label_pos)
        label = str(i + 1).encode('ascii')
        glutBitmapString(font, label)
    glEnable(GL_DEPTH_TEST)

    # Draw FOV as wireframe lines
    glDisable(GL_BLEND)
    glColor3f(1.0, 1.0, 1.0)
    glLineWidth(global_config.sampling['fov_line_width'])
    glBegin(GL_LINES)
    for i, projector in enumerate(_projectors):
        proj_pos = projector.position
        central_dir = normalize(projector.orientation)
        wireframe_u = normalize(projector.u_axis)
        wireframe_v = normalize(projector.v_axis)

        dist = 0.5

        half_width = dist * np.tan(projector.vert_fov_rad / 2) * projector.image_aspect
        half_height = dist * np.tan(projector.vert_fov_rad / 2)
        plane_center = proj_pos + central_dir * dist

        corners = [
            plane_center - half_width * wireframe_u - half_height * wireframe_v,
            plane_center + half_width * wireframe_u - half_height * wireframe_v,
            plane_center + half_width * wireframe_u + half_height * wireframe_v,
            plane_center - half_width * wireframe_u + half_height * wireframe_v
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

    glColor3f(1.0, 1.0, 1.0)
    glLineWidth(3.0)
    glBegin(GL_LINES)
    for projector in _projectors:
        proj_pos = projector.position
        central_dir = normalize(projector.orientation)
        wireframe_v = normalize(projector.v_axis)

        arrow_start = proj_pos + central_dir * 0.5
        arrow_end = arrow_start + wireframe_v * 0.15

        glVertex3fv(arrow_start)
        glVertex3fv(arrow_end)
    glEnd()

    glLineWidth(1.0)
    glEnable(GL_TEXTURE_2D)

    # Debug: Draw ray paths from selected projector (cached)
    if debug_rays and debug_rays_enabled and len(_projectors) > 0:
        global first_draw, _cached_ray_paths, _cached_ray_hash

        # Check if cache needs update
        current_hash = _compute_scene_hash()
        if current_hash != _cached_ray_hash:
            _cached_ray_paths = _compute_debug_ray_paths()
            _cached_ray_hash = current_hash
            if first_draw:
                first_draw = False

        # Draw cached segments
        segments, spots = _cached_ray_paths

        glDisable(GL_TEXTURE_2D)
        glDisable(GL_BLEND)
        glLineWidth(global_config.sampling.get('debug_ray_line_width', 2.0))

        glBegin(GL_LINES)
        for start, end, color in segments:
            glColor3f(color[0], color[1], color[2])
            glVertex3fv(start)
            glVertex3fv(end)
        glEnd()

        # Draw deposit spots
        if spots:
            glPointSize(6.0)
            glColor3f(1.0, 1.0, 1.0)
            glBegin(GL_POINTS)
            for pos in spots:
                glVertex3fv(pos)
            glEnd()
            glPointSize(1.0)

        glLineWidth(1.0)
        glEnable(GL_TEXTURE_2D)
        glEnable(GL_BLEND)

    glutSwapBuffers()

def run_visualization(dome_texture: np.ndarray, mirror_textures: list[np.ndarray], mesh_face_colors: np.ndarray = None, debug_rays: bool = True):

    global input_handler, _projectors, _mirrors, _planes, _dome, _models, _mesh_face_colors, first_draw

    from models.scene_object import Sphere, Plane, Mesh

    _projectors = global_config.projectors
    # Mirrors are spheres that aren't the dome (not inside)
    _mirrors = [o for o in global_config.objects if isinstance(o, Sphere) and not o.inside]
    # Flat mirrors are plane objects
    _planes = [o for o in global_config.objects if isinstance(o, Plane)]
    _dome = global_config.dome
    # Models are mesh objects
    _models = [o for o in global_config.objects if isinstance(o, Mesh)]
    _mesh_face_colors = mesh_face_colors
    first_draw = True
    debug_rays = debug_rays

    input_handler = InputHandler(
        _dome.radius,
        global_config.viewer_position,
        initial_fov=global_config.sampling['camera_fov_deg'],
        fov_changed_callback=update_projection
    )
    input_handler.camera_radius = _dome.radius * global_config.sampling['camera_radius_scale']

    glutInit(sys.argv)
    glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGB | GLUT_DEPTH)
    glutInitWindowSize(global_config.sampling['window_size_w'], global_config.sampling['window_size_h'])
    glutCreateWindow(b"3D Dome Projection with PTZ Controls")
    init(dome_texture, mirror_textures)
    init_model_display_lists()
    glutDisplayFunc(display)
    glutReshapeFunc(reshape)
    glutMouseFunc(input_handler.mouse)
    glutMotionFunc(input_handler.motion)
    glutKeyboardFunc(input_handler.keyboard)
    glutSpecialFunc(input_handler.special_keyboard)
    print("Controls:")
    print("  Right mouse drag:  Orbit (rotate view)")
    print("  Middle mouse drag: Pan (move target)")
    print("  Mouse wheel:       Dolly in/out (move closer/farther)")
    print("  x/X:               Zoom in/out (change FOV)")
    print("  Arrow keys:        Orbit")
    print("  v:                 Jump to viewer position")
    print("  c:                 Reset to dome center")
    print("  d:                 Toggle debug rays")
    print("  q/ESC:             Quit")
    print(f"Viewer position: {global_config.viewer_position}")
    glutMainLoop()