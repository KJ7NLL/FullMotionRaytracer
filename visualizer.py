import sys
import numpy as np
from OpenGL.GL import *
from OpenGL.GLU import *
from OpenGL.GLUT import *
from OpenGL.GLUT import GLUT_BITMAP_8_BY_13

from raytracer import normalize, reflect, Ray, ray_sphere_intersect, get_ortho_basis

# Module globals for camera and rendering
camera_theta = 0.0
camera_phi = np.pi / 2.0
camera_radius = None  # Set in run_visualization
mouse_x = 0
mouse_y = 0
left_button_down = False
texture_id = 0
mirror_texture_ids = None
first_draw = True
debug_rays = True

# Scene globals (set in run_visualization)
projector_positions = None
mirror_positions = None
dome_center = None
dome_radius = None
mirror_radius = None
fov = None
aspect = None
img_width = None
img_height = None
mirror_w = None
mirror_h = None

def init(dome_texture, mirror_textures, img_width, img_height, mirror_w, mirror_h):
    global texture_id, mirror_texture_ids
    texture_id = glGenTextures(1)
    glBindTexture(GL_TEXTURE_2D, texture_id)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT)
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, img_width, img_height, 0, GL_RGB, GL_UNSIGNED_BYTE, dome_texture)

    mirror_texture_ids = glGenTextures(3)
    for i in range(3):
        tid = mirror_texture_ids[i]
        glBindTexture(GL_TEXTURE_2D, tid)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT)
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, mirror_w, mirror_h, 0, GL_RGB, GL_UNSIGNED_BYTE, mirror_textures[i])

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
    glColor3f(1.0, 1.0, 1.0)
    for i in range(3):
        proj_pos = projector_positions[i]
        mirror_center = mirror_positions[i]
        central_dir = normalize(mirror_center - proj_pos)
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

    # Debug: Draw 5 ray paths from projector 3 (i=2)
    if debug_rays:
        global first_draw
        i = 2  # Projector 3
        proj_pos = projector_positions[i]
        mirror_center = mirror_positions[i]
        central_dir = normalize(mirror_center - proj_pos)
        u, v = get_ortho_basis(central_dir)
        fov_rad = fov / 2
        aspect_ratio = aspect

        # 5 sample points: center and inset edges for angled rays that hit
        samples = [
            (0.0, 0.0),  # Center
            (0.5, 0.5),  # Top-right
            (0.5, -0.5), # Bottom-right
            (-0.5, 0.5), # Top-left
            (-0.5, -0.5) # Bottom-left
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
            dome_hit = ray_sphere_intersect(new_ray, dome_center, dome_radius)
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

        if first_draw:
            first_draw = False

    glutSwapBuffers()

def run_visualization(dome_texture, mirror_textures, p_img_width, p_img_height, p_mirror_w, p_mirror_h, p_projector_positions, p_mirror_positions, p_dome_center, p_dome_radius, p_mirror_radius, p_fov, p_aspect, p_debug_rays=True):
    global camera_radius, projector_positions, mirror_positions, dome_center, dome_radius, mirror_radius, fov, aspect, img_width, img_height, mirror_w, mirror_h, first_draw, debug_rays
    camera_radius = p_dome_radius * 0.8
    projector_positions = p_projector_positions
    mirror_positions = p_mirror_positions
    dome_center = p_dome_center
    dome_radius = p_dome_radius
    mirror_radius = p_mirror_radius
    fov = p_fov
    aspect = p_aspect
    img_width = p_img_width
    img_height = p_img_height
    mirror_w = p_mirror_w
    mirror_h = p_mirror_h
    first_draw = True
    debug_rays = p_debug_rays

    glutInit(sys.argv)
    glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGB | GLUT_DEPTH)
    glutInitWindowSize(1000, 800)
    glutCreateWindow(b"3D Dome Projection with PTZ Controls")
    init(dome_texture, mirror_textures, img_width, img_height, mirror_w, mirror_h)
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