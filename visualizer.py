import sys
import numpy as np
from OpenGL.GL import *
from OpenGL.GLU import *
from OpenGL.GLUT import *
from OpenGL.GLUT import GLUT_BITMAP_8_BY_13

from raytracer import ray_sphere_intersect, get_ortho_basis, reflect # Removed normalize
from utils import normalize, Ray, rotation_matrix # Import normalize, Ray, and rotation_matrix from utils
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

# Scene globals (set in run_visualization)
_projectors: list[Projector] = None
_mirrors: list[Mirror] = None
_dome: Dome = None
_models: list[Model3D] = None
_mesh_face_colors: np.ndarray = None
input_handler = None


def init(dome_texture: np.ndarray, mirror_textures: list[np.ndarray]):
    global texture_id, mirror_texture_ids
    texture_id = glGenTextures(1)
    glBindTexture(GL_TEXTURE_2D, texture_id)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT)
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, int(global_config.sampling['dome_img_width']), int(global_config.sampling['dome_img_height']), 0, GL_RGB, GL_UNSIGNED_BYTE, dome_texture)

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

        # Get orthonormal basis for FOV
        wireframe_u, wireframe_v = get_ortho_basis(central_dir)

        # Distance to draw FOV (use 1.0 or distance to nearest mirror)
        dist = 1.0
        if i < len(_mirrors):
            dist = np.linalg.norm(_mirrors[i].position - proj_pos)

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
    glLineWidth(1.0)
    glEnable(GL_TEXTURE_2D)

    # Debug: Draw ray paths from selected projector
    if debug_rays and len(_projectors) > 0:
        global first_draw
        i = min(global_config.sampling.get('debug_ray_projector_idx', 0), len(_projectors) - 1)
        projector = _projectors[i]

        proj_pos = projector.position
        central_dir = normalize(projector.orientation)
        u, v = get_ortho_basis(central_dir)
        fov_rad = projector.vert_fov_rad / 2
        aspect_ratio = projector.image_aspect

        samples = global_config.sampling.get('debug_ray_samples', [[0, 0]])

        glDisable(GL_TEXTURE_2D)
        glDisable(GL_BLEND)
        glLineWidth(global_config.sampling.get('debug_ray_line_width', 2.0))

        for su, sv in samples:
            dx = su * np.tan(fov_rad) * aspect_ratio
            dy = sv * np.tan(fov_rad)
            local_dir = central_dir + dx * u + dy * v
            ray_dir = normalize(local_dir)
            ray = Ray(proj_pos, ray_dir)

            # Find closest mirror hit
            closest_t = float('inf')
            closest_hit = None
            closest_mirror = None

            for mirror in _mirrors:
                mirror_hit = ray_sphere_intersect(ray, mirror.position, mirror.radius)
                if mirror_hit is not None:
                    t_m, hit_pos = mirror_hit
                    n = normalize(hit_pos - mirror.position)
                    if np.dot(ray.direction, n) < 0 and t_m < closest_t:
                        closest_t = t_m
                        closest_hit = hit_pos
                        closest_mirror = mirror

            if closest_hit is None:
                if first_draw:
                    print(f"Debug: Ray with su={su:.2f}, sv={sv:.2f} misses all mirrors")
                continue

            # Draw projector to mirror (green)
            glColor3f(0.0, 1.0, 0.0)
            glBegin(GL_LINES)
            glVertex3fv(proj_pos)
            glVertex3fv(closest_hit)
            glEnd()

            # Reflect to dome
            n = normalize(closest_hit - closest_mirror.position)
            reflected_dir = reflect(ray.direction, n)
            new_ray = Ray(closest_hit, reflected_dir)
            dome_hit = ray_sphere_intersect(new_ray, _dome.center, _dome.radius)
            if dome_hit is None:
                continue
            t_d, dome_pos = dome_hit

            # Draw mirror to dome (white)
            glColor3f(1.0, 1.0, 1.0)
            glBegin(GL_LINES)
            glVertex3fv(closest_hit)
            glVertex3fv(dome_pos)
            glEnd()

        glLineWidth(1.0)
        glEnable(GL_TEXTURE_2D)
        glEnable(GL_BLEND)

        if first_draw:
            first_draw = False

    glutSwapBuffers()

def run_visualization(dome_texture: np.ndarray, mirror_textures: list[np.ndarray], mesh_face_colors: np.ndarray = None, debug_rays: bool = True):

    global input_handler, _projectors, _mirrors, _dome, _models, _mesh_face_colors, first_draw

    from models.scene_object import Sphere, Mesh

    _projectors = global_config.projectors
    # Mirrors are spheres that aren't the dome (not inside)
    _mirrors = [o for o in global_config.objects if isinstance(o, Sphere) and not o.inside]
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
    print("  q/ESC:             Quit")
    print(f"Viewer position: {global_config.viewer_position}")
    glutMainLoop()