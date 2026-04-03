from OpenGL.GLUT import (
    GLUT_LEFT_BUTTON, GLUT_MIDDLE_BUTTON, GLUT_RIGHT_BUTTON, GLUT_DOWN,
    GLUT_KEY_LEFT, GLUT_KEY_RIGHT,
    GLUT_KEY_UP, GLUT_KEY_DOWN,
    glutPostRedisplay
)
from typing import Callable, Optional
import sys
import numpy as np


class InputHandler:
    """
    Handle mouse and keyboard input for OpenGL visualization.

    Supports orbit rotation, panning, zooming, and jumping to viewer position.
    """

    def __init__(self, dome_radius: float, viewer_position: np.ndarray = None, initial_fov: float = 60.0,
                 fov_changed_callback: Optional[Callable] = None):
        self.dome_radius = dome_radius
        self.viewer_position = viewer_position if viewer_position is not None else np.array([0.0, 0.0, 0.0])

        # Camera orbit parameters
        self.camera_theta = 0.0
        self.camera_phi = np.pi / 2.0
        self.camera_radius = None
        self.camera_fov = initial_fov

        # Camera target (look-at point)
        self.camera_target = np.array([0.0, 0.0, 0.0])

        # Callbacks
        self.fov_changed_callback = fov_changed_callback

        # Mouse state
        self.mouse_x = 0
        self.mouse_y = 0
        self.left_button_down = False
        self.middle_button_down = False
        self.right_button_down = False

    def mouse(self, button: int, state: int, x: int, y: int) -> None:
        """Handle mouse button events."""
        if button == GLUT_LEFT_BUTTON:
            if state == GLUT_DOWN:
                self.left_button_down = True
                self.mouse_x = x
                self.mouse_y = y
            else:
                self.left_button_down = False

        elif button == GLUT_MIDDLE_BUTTON:
            if state == GLUT_DOWN:
                self.middle_button_down = True
                self.mouse_x = x
                self.mouse_y = y
            else:
                self.middle_button_down = False

        elif button == GLUT_RIGHT_BUTTON:
            if state == GLUT_DOWN:
                self.right_button_down = True
                self.mouse_x = x
                self.mouse_y = y
            else:
                self.right_button_down = False

        elif button == 3:  # Wheel up - zoom in
            if state == GLUT_DOWN:
                self.camera_radius *= 0.9
                self.camera_radius = max(0.001, self.camera_radius)
                glutPostRedisplay()

        elif button == 4:  # Wheel down - zoom out
            if state == GLUT_DOWN:
                self.camera_radius *= 1.1
                self.camera_radius = min(self.dome_radius * 5.0, self.camera_radius)
                glutPostRedisplay()

    def motion(self, x: int, y: int) -> None:
        """Handle mouse motion events."""
        dx = x - self.mouse_x
        dy = y - self.mouse_y

        if self.right_button_down:
            # Orbit rotation
            self.camera_theta += dx * 0.005
            self.camera_phi -= dy * 0.005
            self.camera_phi = max(0.01, min(np.pi - 0.01, self.camera_phi))

        elif self.middle_button_down:
            # Pan camera target in view plane
            pan_speed = self.camera_radius * 0.002

            # Camera right vector (perpendicular to view direction in XY plane)
            right = np.array([
                -np.sin(self.camera_theta),
                np.cos(self.camera_theta),
                0.0
            ])

            # Camera up vector (world Z for simplicity)
            up = np.array([0.0, 0.0, 1.0])

            self.camera_target -= right * dx * pan_speed
            self.camera_target += up * dy * pan_speed

        self.mouse_x = x
        self.mouse_y = y
        glutPostRedisplay()

    def keyboard(self, key: bytes, x: int, y: int) -> None:
        """Handle keyboard events."""
        if key == b'q' or key == b'\x1b':
            sys.exit(0)

        elif key == b'd':
            import visualizer
            visualizer.toggle_debug_rays()

        elif key == b'x':
            # Zoom in (decrease FOV)
            self.camera_fov *= 0.9
            self.camera_fov = max(5.0, self.camera_fov)
            if self.fov_changed_callback:
                self.fov_changed_callback()

        elif key == b'X':
            # Zoom out (increase FOV)
            self.camera_fov *= 1.1
            self.camera_fov = min(120.0, self.camera_fov)
            if self.fov_changed_callback:
                self.fov_changed_callback()

        elif key == b'v':
            # Jump to viewer position from config
            self.camera_target = self.viewer_position.copy()
            print(f"Camera target set to viewer position: {self.camera_target}")

        elif key == b'c':
            # Reset to dome center
            self.camera_target = np.array([0.0, 0.0, 0.0])
            print("Camera target reset to dome center")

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