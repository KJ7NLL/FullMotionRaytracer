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

    mirror_texture_ids = glGenTextures(len(_projectors)) # Use actual number of projectors
    for i in range(len(_projectors)): # Iterate based on number of projectors
        tid = mirror_texture_ids[i]
        glBindTexture(GL_TEXTURE_2D, tid)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT)
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, int(global_config.sampling['mirror_tex_width']), int(global_config.sampling['mirror_tex_height']), 0, GL_RGB, GL_UNSIGNED_BYTE, mirror_textures[i])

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
    """Render 3D models using cached display lists."""
    if not _models:
        return

    glDisable(GL_TEXTURE_2D)
    glColor3f(0.8, 0.8, 0.8)

    for model in _models:
        if model.display_list_id == 0:
            continue

        glPushMatrix()

        # Apply transformations: translate, rotate, scale
        glTranslatef(model.position[0], model.position[1], model.position[2])
        glRotatef(model.rotation[2], 0, 0, 1)  # yaw
        glRotatef(model.rotation[1], 0, 1, 0)  # pitch
        glRotatef(model.rotation[0], 1, 0, 0)  # roll
        glScalef(model.scale, model.scale, model.scale)

        glCallList(model.display_list_id)

        glPopMatrix()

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
    for i, mirror in enumerate(_mirrors): # Iterate over Mirror objects
        glPushMatrix()
        
        # Create a 4x4 transformation matrix from the 3x3 rotation matrix and translation vector
        model_matrix = np.identity(4)
        model_matrix[:3, :3] = mirror.to_global_rot
        model_matrix[:3, 3] = mirror.position
        
        glMultMatrixf(model_matrix.T) # Transpose for OpenGL
        
        glBindTexture(GL_TEXTURE_2D, mirror_texture_ids[i])
        q = gluNewQuadric()
        gluQuadricTexture(q, GL_TRUE)
        gluQuadricOrientation(q, GLU_OUTSIDE)
        gluQuadricNormals(q, GLU_SMOOTH)
        gluSphere(q, mirror.radius, 32, 16) # Access radius from Mirror object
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
    for i, projector in enumerate(_projectors): # Iterate over Projector objects
        proj_pos = projector.position
        central_dir = projector.orientation # Access orientation from Projector object

        # Get orientation parameters from the corresponding MirrorProj object
        mp_config = global_config.mirror_projs[i]
        orientation_mode = mp_config.orientation_mode
        orientation_amount = mp_config.orientation_amount
        orientation_sign = mp_config.orientation_sign

        # Calculate the original angle and rotation axis used for the projector's orientation
        mirror = _mirrors[i]
        mirror_center = mirror.position
        original_proj_orientation = normalize(mirror_center - proj_pos)

        temp_up = np.array([0.0, 0.0, 1.0])
        if np.abs(np.dot(original_proj_orientation, temp_up)) > 0.9: # If nearly collinear
            temp_up = np.array([0.0, 1.0, 0.0])
        rotation_axis = normalize(np.cross(original_proj_orientation, temp_up))

        mode = (orientation_mode or 'fov_fraction').lower()
        sign = 1.0 if (orientation_sign or 'down').lower() == 'down' else -1.0

        angle_radians = 0.0
        if mode == 'centered':
            angle_radians = 0.0
        elif mode == 'degrees':
            angle_radians = sign * np.deg2rad(orientation_amount)
        elif mode == 'fov_fraction':
            angle_radians = sign * (orientation_amount * projector.vert_fov_rad)
        else:
            angle_radians = sign * (0.5 * projector.vert_fov_rad)
        
        # Double the angle for the inverse rotation
        angle_radians *= 2.0

        # Apply the inverse rotation to the wireframe's central direction
        K = np.array([
            [0, -rotation_axis[2], rotation_axis[1]],
            [rotation_axis[2], 0, -rotation_axis[0]],
            [-rotation_axis[1], rotation_axis[0], 0]
        ])
        # Use -angle_radians to apply the inverse rotation
        R_undo = np.identity(3) + np.sin(-angle_radians) * K + (1 - np.cos(-angle_radians)) * np.dot(K, K)

        wireframe_central_dir = normalize(R_undo @ central_dir)
        wireframe_u, wireframe_v = get_ortho_basis(wireframe_central_dir)
        
        dist_to_mirror_center = np.linalg.norm(mirror_center - proj_pos)
        
        half_width = dist_to_mirror_center * np.tan(projector.vert_fov_rad / 2) * projector.image_aspect # Access from Projector object
        half_height = dist_to_mirror_center * np.tan(projector.vert_fov_rad / 2) # symmetric about central ray
        plane_center = proj_pos + wireframe_central_dir * dist_to_mirror_center

        corners = [
            plane_center - half_width * wireframe_u - half_height * wireframe_v, # Bottom-left
            plane_center + half_width * wireframe_u - half_height * wireframe_v, # Bottom-right
            plane_center + half_width * wireframe_u + half_height * wireframe_v, # Top-right
            plane_center - half_width * wireframe_u + half_height * wireframe_v  # Top-left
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

    # Debug: Draw 5 ray paths from projector 3 (i=2)
    if debug_rays:
        global first_draw
        i = global_config.sampling['debug_ray_projector_idx']
        projector = _projectors[i]
        mirror = _mirrors[i]

        proj_pos = projector.position
        mirror_center = mirror.position
        central_dir = normalize(mirror_center - proj_pos)
        u, v = get_ortho_basis(central_dir)
        fov_rad = projector.vert_fov_rad / 2 # Access from Projector object
        aspect_ratio = projector.image_aspect # Access from Projector object

        samples = global_config.sampling['debug_ray_samples']

        glDisable(GL_TEXTURE_2D)
        glDisable(GL_BLEND)
        glLineWidth(global_config.sampling['debug_ray_line_width'])

        for su, sv in samples:
            dx = su * np.tan(fov_rad) * aspect_ratio
            dy = sv * np.tan(fov_rad)
            local_dir = central_dir + dx * u + dy * v
            ray_dir = normalize(local_dir)
            ray = Ray(proj_pos, ray_dir)

            # Mirror intersection
            mirror_hit = ray_sphere_intersect(ray, mirror_center, mirror.radius) # Access radius from Mirror object
            if mirror_hit is None:
                if first_draw:
                    print(f"Debug: Ray with su={su:.2f}, sv={sv:.2f} misses mirror")
                continue
            t_m, hit_pos = mirror_hit
            n = normalize(hit_pos - mirror_center)
            if np.dot(ray.direction, n) > 0:
                if first_draw:
                    print(f"Debug: Ray with su={su:.2f}, sv={sv:.2f} hits back face (dot={np.dot(ray.direction, n):.3f})")
                continue  # Back face

            # Draw projector to mirror (green)
            glColor3f(0.0, 1.0, 0.0)
            glBegin(GL_LINES)
            glVertex3fv(proj_pos)
            glVertex3fv(hit_pos)
            glEnd()

            # Reflect to dome
            reflected_dir = reflect(ray.direction, n)
            new_ray = Ray(hit_pos, reflected_dir)
            dome_hit = ray_sphere_intersect(new_ray, _dome.center, _dome.radius) # Access center and radius from _dome object
            if dome_hit is None:
                continue
            t_d, dome_pos = dome_hit

            # Draw mirror to dome (white)
            glColor3f(1.0, 1.0, 1.0)
            glBegin(GL_LINES)
            glVertex3fv(hit_pos)
            glVertex3fv(dome_pos)
            glEnd()

        glLineWidth(1.0)
        glEnable(GL_TEXTURE_2D)
        glEnable(GL_BLEND)

        if first_draw:
            first_draw = False

    glutSwapBuffers()

def run_visualization(dome_texture: np.ndarray, mirror_textures: list[np.ndarray], debug_rays: bool = True):

    global input_handler, _projectors, _mirrors, _dome, _models, first_draw

    _projectors = [mp.projector for mp in global_config.mirror_projs]
    _mirrors = [mp.mirror for mp in global_config.mirror_projs]
    _dome = global_config.dome
    _models = global_config.models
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