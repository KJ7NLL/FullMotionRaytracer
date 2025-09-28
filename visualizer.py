import sys
import numpy as np
from OpenGL.GL import *
from OpenGL.GLU import *
from OpenGL.GLUT import *
from OpenGL.GLUT import GLUT_BITMAP_8_BY_13

from raytracer import normalize, reflect, Ray, ray_sphere_intersect, get_ortho_basis
from input_handler import InputHandler
from models.dome import Dome # Import the Dome class

# Module globals for rendering
texture_id = 0
mirror_texture_ids = None
first_draw = True
debug_rays = True

# Scene globals (set in run_visualization)
projectors_global = None # New global variable for projectors
projector_positions = None
mirror_positions = None
mirror_orientations = None
mirror_to_global_transforms = None # New: global for mirror to global transforms
dome_global = None # Global for Dome object
mirror_radius = None
projector_vert_fov = None
projector_image_aspect = None
dome_img_width = None
dome_img_height = None
mirror_tex_width = None
mirror_tex_height = None

def init(dome_texture, mirror_textures, dome_img_width, dome_img_height, mirror_tex_width, mirror_tex_height):
    global texture_id, mirror_texture_ids
    texture_id = glGenTextures(1)
    glBindTexture(GL_TEXTURE_2D, texture_id)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT)
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, dome_img_width, dome_img_height, 0, GL_RGB, GL_UNSIGNED_BYTE, dome_texture)

    mirror_texture_ids = glGenTextures(3)
    for i in range(3):
        tid = mirror_texture_ids[i]
        glBindTexture(GL_TEXTURE_2D, tid)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT)
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, mirror_tex_width, mirror_tex_height, 0, GL_RGB, GL_UNSIGNED_BYTE, mirror_textures[i])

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



def display():
    global input_handler
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
    glLoadIdentity()
    # Camera position
    ex = input_handler.camera_radius * np.sin(input_handler.camera_phi) * np.cos(input_handler.camera_theta)
    ey = input_handler.camera_radius * np.sin(input_handler.camera_phi) * np.sin(input_handler.camera_theta)
    ez = input_handler.camera_radius * np.cos(input_handler.camera_phi)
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
    gluSphere(q, dome_global.radius, 64, 32)
    glDisable(GL_CLIP_PLANE0)

    gluDeleteQuadric(q)
    # Draw mirrors
    glColor3f(1.0, 1.0, 1.0)
    for i in range(3):
        mirror_center = mirror_positions[i]
        mirror_transform = mirror_to_global_transforms[i] # Get the mirror's local to global transform
        glPushMatrix()
        
        # Apply the mirror's transformation matrix
        # OpenGL matrices are column-major, numpy is row-major. Transpose is needed.
        # The translation part should be applied after rotation, so we need to build a 4x4 matrix.
        
        # Create a 4x4 transformation matrix from the 3x3 rotation matrix and translation vector
        model_matrix = np.identity(4)
        model_matrix[:3, :3] = mirror_transform
        model_matrix[:3, 3] = mirror_center
        
        glMultMatrixf(model_matrix.T) # Transpose for OpenGL
        
        glBindTexture(GL_TEXTURE_2D, mirror_texture_ids[i])
        q = gluNewQuadric()
        gluQuadricTexture(q, GL_TRUE)
        gluQuadricOrientation(q, GLU_OUTSIDE)
        gluQuadricNormals(q, GLU_SMOOTH)
        gluSphere(q, mirror_radius, 32, 16)
        gluDeleteQuadric(q)
        glPopMatrix()
    glDisable(GL_TEXTURE_2D)
    # Draw projectors
    glColor3f(0.0, 0.0, 1.0)
    glPointSize(8.0)
    glBegin(GL_POINTS)
    for proj_pos in projector_positions:
        glVertex3fv(proj_pos)
    glEnd()

    # Draw projector labels
    glColor3f(1.0, 1.0, 1.0)
    font = GLUT_BITMAP_8_BY_13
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
        # Use the adjusted projector orientation as the central direction for the FOV
        central_dir = projectors_global[i].orientation # Access the orientation from the Projector object
        u, v = get_ortho_basis(central_dir)
        v = -v
        
        mirror_center = mirror_positions[i]
        dist_to_mirror_center = np.linalg.norm(mirror_center - proj_pos)
        
        half_width = dist_to_mirror_center * np.tan(projector_vert_fov / 2) * projector_image_aspect
        full_height = dist_to_mirror_center * np.tan(projector_vert_fov)
        
        corners = [
            mirror_center - half_width * u, # Bottom-left
            mirror_center + half_width * u, # Bottom-right
            mirror_center + half_width * u + full_height * v, # Top-right
            mirror_center - half_width * u + full_height * v  # Top-left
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
        i = 0  # Projector 3
        proj_pos = projector_positions[i]
        mirror_center = mirror_positions[i]
        central_dir = normalize(mirror_center - proj_pos)
        u, v = get_ortho_basis(central_dir)
        fov_rad = projector_vert_fov / 2
        aspect_ratio = projector_image_aspect

        samples = [
            (0.0, 0.0),  # Center
            (0.8, 0.8),  # Top-right
            (0.8, -0.8), # Bottom-right
            (-0.8, 0.8), # Top-left
            (-0.0, -1.8) # Bottom-left
        ]

        glDisable(GL_TEXTURE_2D)
        glDisable(GL_BLEND)
        glLineWidth(3.0)

        for su, sv in samples:
            dx = su * np.tan(fov_rad) * aspect_ratio
            dy = sv * np.tan(fov_rad)
            local_dir = central_dir + dx * u + dy * v
            ray_dir = normalize(local_dir)
            ray = Ray(proj_pos, ray_dir)

            # Mirror intersection
            mirror_hit = ray_sphere_intersect(ray, mirror_center, mirror_radius)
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
            dome_hit = ray_sphere_intersect(new_ray, dome_global.center, dome_global.radius)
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

def run_visualization(dome_texture, mirror_textures, p_dome_img_width, p_dome_img_height, p_mirror_tex_width, p_mirror_tex_height, projectors, p_mirror_positions, p_mirror_orientations, dome_obj, p_mirror_radius, p_projector_vert_fov, p_projector_image_aspect, p_debug_rays=True):
    global input_handler, projectors_global, projector_positions, mirror_positions, mirror_orientations, mirror_to_global_transforms, dome_global, mirror_radius, projector_vert_fov, projector_image_aspect, dome_img_width, dome_img_height, mirror_tex_width, mirror_tex_height, first_draw, debug_rays
    projectors_global = projectors # Store the projectors list globally
    projector_positions = [p.position for p in projectors]
    mirror_positions = p_mirror_positions
    mirror_orientations = p_mirror_orientations
    mirror_to_global_transforms = [p.mirror_to_global_transform for p in projectors]
    dome_global = dome_obj # Store the Dome object globally
    mirror_radius = p_mirror_radius
    projector_vert_fov = p_projector_vert_fov
    projector_image_aspect = p_projector_image_aspect
    dome_img_width = p_dome_img_width
    dome_img_height = p_dome_img_height
    mirror_tex_width = p_mirror_tex_width
    mirror_tex_height = p_mirror_tex_height
    first_draw = True
    debug_rays = p_debug_rays

    input_handler = InputHandler(dome_global.radius)
    input_handler.camera_radius = dome_global.radius * 0.8

    glutInit(sys.argv)
    glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGB | GLUT_DEPTH)
    glutInitWindowSize(1000, 800)
    glutCreateWindow(b"3D Dome Projection with PTZ Controls")
    init(dome_texture, mirror_textures, dome_img_width, dome_img_height, mirror_tex_width, mirror_tex_height)
    glutDisplayFunc(display)
    glutReshapeFunc(reshape)
    glutMouseFunc(input_handler.mouse)
    glutMotionFunc(input_handler.motion)
    glutKeyboardFunc(input_handler.keyboard)
    glutSpecialFunc(input_handler.special_keyboard)
    print("PTZ Controls:")
    print("- Drag left mouse: Pan / Tilt")
    print("- Mouse wheel: Zoom in / out")
    print("- Keyboard 'z': Zoom in, 'x': Zoom out")
    print("- Arrow keys: Look around")
    print("- 'q' or ESC: Quit")
    glutMainLoop()