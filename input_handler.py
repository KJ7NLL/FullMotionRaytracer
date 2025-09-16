from OpenGL.GLUT import (
    GLUT_LEFT_BUTTON, GLUT_DOWN,
    GLUT_KEY_LEFT, GLUT_KEY_RIGHT,
    GLUT_KEY_UP, GLUT_KEY_DOWN,
    glutPostRedisplay
)
import sys
import numpy as np

class InputHandler:
    def __init__(self, dome_radius):
        self.dome_radius = dome_radius
        self.camera_theta = 0.0
        self.camera_phi = np.pi / 2.0
        self.camera_radius = None
        self.mouse_x = 0
        self.mouse_y = 0
        self.left_button_down = False

    def mouse(self, button, state, x, y):
        if button == GLUT_LEFT_BUTTON:
            if state == GLUT_DOWN:
                self.left_button_down = True
                self.mouse_x = x
                self.mouse_y = y
            else:
                self.left_button_down = False
        elif button == 3:  # Wheel up - zoom in
            if state == GLUT_DOWN:
                self.camera_radius *= 0.9
                self.camera_radius = max(self.dome_radius * 0.1, self.camera_radius)
                glutPostRedisplay()
        elif button == 4:  # Wheel down - zoom out
            if state == GLUT_DOWN:
                self.camera_radius *= 1.1
                self.camera_radius = min(self.dome_radius * 0.99, self.camera_radius)
                glutPostRedisplay()

    def motion(self, x, y):
        if self.left_button_down:
            dx = x - self.mouse_x
            dy = y - self.mouse_y
            self.camera_theta += dx * 0.5  # Adjust sensitivity as needed
            self.camera_phi -= dy * 0.5
            self.camera_phi = max(0.01, min(np.pi - 0.01, self.camera_phi))
            self.mouse_x = x
            self.mouse_y = y
            glutPostRedisplay()

    def keyboard(self, key, x, y):
        if key == b'q' or key == b'\x1b':
            sys.exit(0)
        elif key == b'z':
            self.camera_radius *= 0.9
            self.camera_radius = max(self.dome_radius * 0.1, self.camera_radius)
            glutPostRedisplay()
        elif key == b'x':
            self.camera_radius *= 1.1
            self.camera_radius = min(self.dome_radius * 0.99, self.camera_radius)
            glutPostRedisplay()
        glutPostRedisplay()

    def special_keyboard(self, key, x, y):
        if key == GLUT_KEY_LEFT:
            self.camera_theta -= 0.1
        elif key == GLUT_KEY_RIGHT:
            self.camera_theta += 0.1
        elif key == GLUT_KEY_UP:
            self.camera_phi -= 0.1
            self.camera_phi = max(0.01, self.camera_phi)
        elif key == GLUT_KEY_DOWN:
            self.camera_phi += 0.1
            self.camera_phi = min(np.pi - 0.01, self.camera_phi)
        glutPostRedisplay()