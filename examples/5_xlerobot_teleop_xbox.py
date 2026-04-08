# To Run on the host
'''python
PYTHONPATH=src python -m lerobot.robots.xlerobot_2wheels.xlerobot_2wheels_host --robot.id=my_xlerobot_2wheels
'''

# To Run the teleop:
'''python
PYTHONPATH=src python -m examples.xlerobot_2wheels.teleoperate_XBOX
'''

# Base speed control instructions:
# - When holding any base control button (D-pad), speed will linearly accelerate to maximum speed
# - After releasing the button, speed will linearly decelerate to 0
# - You can adjust the acceleration and deceleration slopes by modifying the following parameters:
#   * BASE_ACCELERATION_RATE: acceleration slope (speed/second)
#   * BASE_DECELERATION_RATE: deceleration slope (speed/second)
#   * BASE_MAX_SPEED: maximum speed multiplier

import time
import numpy as np
import math
import pygame

from lerobot.robots.xlerobot_2wheels import XLerobot2WheelsClient, XLerobot2WheelsClientConfig, XLerobot2WheelsConfig, XLerobot2Wheels
from lerobot.utils.robot_utils import precise_sleep
from lerobot.utils.visualization_utils import init_rerun, log_rerun_data
from lerobot.model.SO101Robot import SO101Kinematics

# Keymaps (semantic action: controller mapping) - Intuitive human control
LEFT_KEYMAP = {
    # Left stick controls left arm XY (when not pressed)
    'x+': 'left_stick_up', 'x-': 'left_stick_down',
    'y+': 'left_stick_right', 'y-': 'left_stick_left',
    # Left stick pressed controls left arm shoulder_pan
    'shoulder_pan+': 'left_stick_pressed_right', 'shoulder_pan-': 'left_stick_pressed_left',
    # LB pressed controls left arm pitch and wrist_roll
    'pitch+': 'lb_up', 'pitch-': 'lb_down',
    'wrist_roll+': 'lb_right', 'wrist_roll-': 'lb_left',
    # Left trigger controls left gripper
    'gripper+': 'left_trigger',
    # Head motors
    "head_motor_1+": 'x', "head_motor_1-": 'b',
    "head_motor_2+": 'a', "head_motor_2-": 'y',
}
RIGHT_KEYMAP = {
    # Right stick controls right arm XY (when not pressed)
    'x+': 'right_stick_up', 'x-': 'right_stick_down',
    'y+': 'right_stick_right', 'y-': 'right_stick_left',
    # Right stick pressed controls right arm shoulder_pan
    'shoulder_pan+': 'right_stick_pressed_right', 'shoulder_pan-': 'right_stick_pressed_left',
    # RB pressed controls right arm pitch and wrist_roll
    'pitch+': 'rb_up', 'pitch-': 'rb_down',
    'wrist_roll+': 'rb_right', 'wrist_roll-': 'rb_left',
    # Right trigger controls right gripper
    'gripper+': 'right_trigger',
}

# Base control keymap - Only forward/backward and rotate left/right
BASE_KEYMAP = {
    'forward': 'dpad_down', 'backward': 'dpad_up',
    'rotate_left': 'dpad_left', 'rotate_right': 'dpad_right',
}

# Global reset key for all components
RESET_KEY = 'back'

LEFT_JOINT_MAP = {
    "shoulder_pan": "left_arm_shoulder_pan",
    "shoulder_lift": "left_arm_shoulder_lift",
    "elbow_flex": "left_arm_elbow_flex",
    "wrist_flex": "left_arm_wrist_flex",
    "wrist_roll": "left_arm_wrist_roll",
    "gripper": "left_arm_gripper",
}
RIGHT_JOINT_MAP = {
    "shoulder_pan": "right_arm_shoulder_pan",
    "shoulder_lift": "right_arm_shoulder_lift",
    "elbow_flex": "right_arm_elbow_flex",
    "wrist_flex": "right_arm_wrist_flex",
    "wrist_roll": "right_arm_wrist_roll",
    "gripper": "right_arm_gripper",
}

HEAD_MOTOR_MAP = {
    "head_motor_1": "head_motor_1",
    "head_motor_2": "head_motor_2",
}

# Base smooth control parameters
BASE_ACCELERATION_RATE = 10.0
BASE_DECELERATION_RATE = 10.0
BASE_MAX_SPEED = 6.0
MIN_VELOCITY_THRESHOLD = 0.02

# Arm smooth control parameters
ARM_ACCELERATION_RATE = 5.0
ARM_DECELERATION_RATE = 8.0
ARM_MAX_SPEED = 2.0
ARM_MIN_VELOCITY_THRESHOLD = 0.1


class RectangularTrajectory:
    """
    Generates a rectangular trajectory on the x-y plane with sinusoidal velocity profiles.
    The rectangle is divided into 4 line segments, each with smooth acceleration/deceleration.
    """
    def __init__(self, width=0.06, height=0.06, segment_duration=1.01):
        self.width = width
        self.height = height
        self.segment_duration = segment_duration
        self.total_duration = 4 * segment_duration

    def get_trajectory_point(self, current_x, current_y, t):
        segment = int(t / self.segment_duration)
        segment_t = t % self.segment_duration
        normalized_t = segment_t / self.segment_duration
        smooth_t = 0.5 * (1 - math.cos(math.pi * normalized_t))

        corners = [
            (current_x, current_y),
            (current_x + self.width, current_y),
            (current_x + self.width, current_y + self.height),
            (current_x, current_y + self.height),
            (current_x, current_y)
        ]

        segment = max(0, min(3, segment))
        start_corner = corners[segment]
        end_corner = corners[segment + 1]

        target_x = start_corner[0] + smooth_t * (end_corner[0] - start_corner[0])
        target_y = start_corner[1] + smooth_t * (end_corner[1] - start_corner[1])

        return target_x, target_y


class SmoothBaseController:
    """Smooth base controller with acceleration/deceleration for differential drive"""

    def __init__(self):
        self.current_speed = 0.0
        self.last_time = time.time()
        self.last_direction = {"x.vel": 0.0, "theta.vel": 0.0}
        self.is_moving = False

    def update(self, pressed_keys, robot):
        """Update smooth control and return base action"""
        current_time = time.time()
        dt = current_time - self.last_time
        self.last_time = current_time

        base_keys = [
            robot.teleop_keys['forward'],
            robot.teleop_keys['backward'],
            robot.teleop_keys['rotate_left'],
            robot.teleop_keys['rotate_right']
        ]
        any_key_pressed = any(key in pressed_keys for key in base_keys)

        base_action = {"x.vel": 0.0, "theta.vel": 0.0}

        if any_key_pressed:
            if not self.is_moving:
                self.is_moving = True
                print("[BASE] Starting acceleration")

            speed_setting = robot.speed_levels[robot.speed_index]
            linear_speed = speed_setting["linear"]
            angular_speed = speed_setting["angular"]

            if robot.teleop_keys["forward"] in pressed_keys:
                base_action["x.vel"] += linear_speed
            if robot.teleop_keys["backward"] in pressed_keys:
                base_action["x.vel"] -= linear_speed
            if robot.teleop_keys["rotate_left"] in pressed_keys:
                base_action["theta.vel"] += angular_speed
            if robot.teleop_keys["rotate_right"] in pressed_keys:
                base_action["theta.vel"] -= angular_speed

            self.last_direction = base_action.copy()

            self.current_speed += BASE_ACCELERATION_RATE * dt
            self.current_speed = min(self.current_speed, BASE_MAX_SPEED)

        else:
            if self.is_moving:
                self.is_moving = False
                print("[BASE] Starting deceleration")

            if self.current_speed > 0.01 and self.last_direction:
                base_action = self.last_direction.copy()

            self.current_speed -= BASE_DECELERATION_RATE * dt
            self.current_speed = max(self.current_speed, 0.0)

        if base_action:
            for key in base_action:
                if 'vel' in key:
                    original_value = base_action[key]
                    base_action[key] *= self.current_speed

                    if self.current_speed > 0.01 and abs(base_action[key]) < MIN_VELOCITY_THRESHOLD:
                        base_action[key] = MIN_VELOCITY_THRESHOLD if original_value > 0 else -MIN_VELOCITY_THRESHOLD

        if any_key_pressed:
            print(f"[BASE] ACCEL: Speed={self.current_speed:.2f}, Action={base_action}")
        elif self.current_speed > 0.01:
            print(f"[BASE] DECEL: Speed={self.current_speed:.2f}, Action={base_action}")
        elif self.current_speed <= 0.01:
            print(f"[BASE] STOPPED: Speed={self.current_speed:.2f}")

        return base_action


class SmoothArmController:
    """Smooth arm controller with acceleration/deceleration for the first three joints"""

    def __init__(self):
        self.current_speeds = {
            "shoulder_pan": 0.0,
            "shoulder_lift": 0.0,
            "elbow_flex": 0.0
        }
        self.last_time = time.time()
        self.last_directions = {
            "shoulder_pan": 0.0,
            "shoulder_lift": 0.0,
            "elbow_flex": 0.0
        }
        self.is_moving = {
            "shoulder_pan": False,
            "shoulder_lift": False,
            "elbow_flex": False
        }

    def update(self, target_positions, current_positions):
        """Update smooth control and return smoothed target positions"""
        current_time = time.time()
        dt = current_time - self.last_time
        self.last_time = current_time

        smoothed_positions = {}

        for joint in ["shoulder_pan", "shoulder_lift", "elbow_flex"]:
            target = target_positions.get(joint, 0.0)
            current = current_positions.get(joint, 0.0)

            error = target - current
            abs_error = abs(error)

            if abs_error > 0.1:
                direction = 1.0 if error > 0 else -1.0

                if not self.is_moving[joint]:
                    self.is_moving[joint] = True
                    print(f"[ARM] Starting {joint} movement")

                self.last_directions[joint] = direction

                self.current_speeds[joint] += ARM_ACCELERATION_RATE * dt
                self.current_speeds[joint] = min(self.current_speeds[joint], ARM_MAX_SPEED)

                movement_step = self.current_speeds[joint] * dt * direction
                smoothed_positions[joint] = current + movement_step

            else:
                if self.is_moving[joint]:
                    self.is_moving[joint] = False
                    print(f"[ARM] Starting {joint} deceleration")

                if self.current_speeds[joint] > 0.01 and self.last_directions[joint] != 0:
                    direction = self.last_directions[joint]
                    movement_step = self.current_speeds[joint] * dt * direction

                    if abs(movement_step) < ARM_MIN_VELOCITY_THRESHOLD:
                        movement_step = ARM_MIN_VELOCITY_THRESHOLD if direction > 0 else -ARM_MIN_VELOCITY_THRESHOLD

                    smoothed_positions[joint] = current + movement_step
                else:
                    smoothed_positions[joint] = current

                self.current_speeds[joint] -= ARM_DECELERATION_RATE * dt
                self.current_speeds[joint] = max(self.current_speeds[joint], 0.0)

        return smoothed_positions


class SimpleHeadControl:
    def __init__(self, initial_obs, kp=0.81):
        self.kp = kp
        self.degree_step = 1
        self.target_positions = {
            "head_motor_1": initial_obs.get("head_motor_1.pos", 0.0),
            "head_motor_2": initial_obs.get("head_motor_2.pos", 0.0),
        }
        self.zero_pos = {"head_motor_1": 0.0, "head_motor_2": 0.0}

    def move_to_zero_position(self, robot):
        self.target_positions = self.zero_pos.copy()
        action = self.p_control_action(robot)
        robot.send_action(action)

    def handle_keys(self, key_state):
        if key_state.get('head_motor_1+'):
            self.target_positions["head_motor_1"] += self.degree_step
            print(f"[HEAD] head_motor_1: {self.target_positions['head_motor_1']}")
        if key_state.get('head_motor_1-'):
            self.target_positions["head_motor_1"] -= self.degree_step
            print(f"[HEAD] head_motor_1: {self.target_positions['head_motor_1']}")
        if key_state.get('head_motor_2+'):
            self.target_positions["head_motor_2"] += self.degree_step
            print(f"[HEAD] head_motor_2: {self.target_positions['head_motor_2']}")
        if key_state.get('head_motor_2-'):
            self.target_positions["head_motor_2"] -= self.degree_step
            print(f"[HEAD] head_motor_2: {self.target_positions['head_motor_2']}")

    def p_control_action(self, robot):
        obs = robot.get_observation()
        action = {}
        for motor in self.target_positions:
            current = obs.get(f"{HEAD_MOTOR_MAP[motor]}.pos", 0.0)
            error = self.target_positions[motor] - current
            control = self.kp * error
            action[f"{HEAD_MOTOR_MAP[motor]}.pos"] = current + control
        return action


class SimpleTeleopArm:
    def __init__(self, kinematics, joint_map, initial_obs, prefix="left", kp=0.81):
        self.kinematics = kinematics
        self.joint_map = joint_map
        self.prefix = prefix
        self.kp = kp

        self.smooth_controller = SmoothArmController()

        self.joint_positions = {
            "shoulder_pan": initial_obs[f"{prefix}_arm_shoulder_pan.pos"],
            "shoulder_lift": initial_obs[f"{prefix}_arm_shoulder_lift.pos"],
            "elbow_flex": initial_obs[f"{prefix}_arm_elbow_flex.pos"],
            "wrist_flex": initial_obs[f"{prefix}_arm_wrist_flex.pos"],
            "wrist_roll": initial_obs[f"{prefix}_arm_wrist_roll.pos"],
            "gripper": initial_obs[f"{prefix}_arm_gripper.pos"],
        }
        self.current_x = 0.1629
        self.current_y = 0.1131
        self.pitch = 0.0
        self.degree_step = 3
        self.xy_step = 0.0081
        self.target_positions = {
            "shoulder_pan": 0.0,
            "shoulder_lift": 0.0,
            "elbow_flex": 0.0,
            "wrist_flex": 0.0,
            "wrist_roll": 0.0,
            "gripper": 0.0,
        }
        self.zero_pos = {
            'shoulder_pan': 0.0,
            'shoulder_lift': 0.0,
            'elbow_flex': 0.0,
            'wrist_flex': 0.0,
            'wrist_roll': 0.0,
            'gripper': 0.0
        }

        self.rectangular_trajectory = RectangularTrajectory(
            width=0.06,
            height=0.06,
            segment_duration=1.01
        )

    def move_to_zero_position(self, robot):
        print(f"[{self.prefix}] Moving to Zero Position: {self.zero_pos} ......")
        self.target_positions = self.zero_pos.copy()

        self.current_x = 0.1629
        self.current_y = 0.1131
        self.pitch = 0.0

        self.target_positions["wrist_flex"] = 0.0

        action = self.p_control_action(robot)
        robot.send_action(action)

    def execute_rectangular_trajectory(self, robot, fps=30):
        """Execute a blocking rectangular trajectory on the x-y plane."""
        print(f"[{self.prefix}] Starting rectangular trajectory...")
        print(f"[{self.prefix}] Rectangle: {self.rectangular_trajectory.width:.3f}m x {self.rectangular_trajectory.height:.3f}m")
        print(f"[{self.prefix}] Duration: {self.rectangular_trajectory.total_duration:.3f}s total")

        start_x = self.current_x
        start_y = self.current_y

        start_time = time.time()

        while True:
            current_time = time.time()
            elapsed_time = current_time - start_time

            if elapsed_time >= self.rectangular_trajectory.total_duration:
                print(f"[{self.prefix}] Rectangular trajectory completed!")
                break

            target_x, target_y = self.rectangular_trajectory.get_trajectory_point(
                start_x, start_y, elapsed_time
            )

            self.current_x = target_x
            self.current_y = target_y

            try:
                joint2, joint3 = self.kinematics.inverse_kinematics(self.current_x, self.current_y)
                self.target_positions["shoulder_lift"] = joint2
                self.target_positions["elbow_flex"] = joint3

                self.target_positions["wrist_flex"] = (
                    -self.target_positions["shoulder_lift"]
                    - self.target_positions["elbow_flex"]
                    + self.pitch
                )

                action = self.p_control_action(robot)
                robot.send_action(action)

                obs = robot.get_observation()
                log_rerun_data(obs, action)

            except Exception as e:
                print(f"[{self.prefix}] IK failed at x={self.current_x:.4f}, y={self.current_y:.4f}: {e}")
                break

        print(f"[{self.prefix}] Trajectory execution finished.")

    def handle_keys(self, key_state):
        if key_state.get('shoulder_pan+'):
            self.target_positions["shoulder_pan"] += self.degree_step
            print(f"[{self.prefix}] shoulder_pan: {self.target_positions['shoulder_pan']}")
        if key_state.get('shoulder_pan-'):
            self.target_positions["shoulder_pan"] -= self.degree_step
            print(f"[{self.prefix}] shoulder_pan: {self.target_positions['shoulder_pan']}")
        if key_state.get('wrist_roll+'):
            self.target_positions["wrist_roll"] += self.degree_step
            print(f"[{self.prefix}] wrist_roll: {self.target_positions['wrist_roll']}")
        if key_state.get('wrist_roll-'):
            self.target_positions["wrist_roll"] -= self.degree_step
            print(f"[{self.prefix}] wrist_roll: {self.target_positions['wrist_roll']}")

        if key_state.get('gripper+'):
            self.target_positions["gripper"] = 2
        else:
            self.target_positions["gripper"] = 90

        if key_state.get('pitch+'):
            self.pitch += self.degree_step
            print(f"[{self.prefix}] pitch: {self.pitch}")
        if key_state.get('pitch-'):
            self.pitch -= self.degree_step
            print(f"[{self.prefix}] pitch: {self.pitch}")

        moved = False
        if key_state.get('x+'):
            self.current_x += self.xy_step
            moved = True
            print(f"[{self.prefix}] x+: {self.current_x:.4f}, y: {self.current_y:.4f}")
        if key_state.get('x-'):
            self.current_x -= self.xy_step
            moved = True
            print(f"[{self.prefix}] x-: {self.current_x:.4f}, y: {self.current_y:.4f}")
        if key_state.get('y+'):
            self.current_y += self.xy_step
            moved = True
            print(f"[{self.prefix}] x: {self.current_x:.4f}, y+: {self.current_y:.4f}")
        if key_state.get('y-'):
            self.current_y -= self.xy_step
            moved = True
            print(f"[{self.prefix}] x: {self.current_x:.4f}, y-: {self.current_y:.4f}")
        if moved:
            joint2, joint3 = self.kinematics.inverse_kinematics(self.current_x, self.current_y)
            self.target_positions["shoulder_lift"] = joint2
            self.target_positions["elbow_flex"] = joint3
            print(f"[{self.prefix}] shoulder_lift: {joint2}, elbow_flex: {joint3}")

        self.target_positions["wrist_flex"] = (
            -self.target_positions["shoulder_lift"]
            - self.target_positions["elbow_flex"]
            + self.pitch
        )

    def p_control_action(self, robot):
        obs = robot.get_observation()
        current = {j: obs[f"{self.prefix}_arm_{j}.pos"] for j in self.joint_map}

        smoothed_positions = self.smooth_controller.update(self.target_positions, current)

        action = {}
        for j in self.target_positions:
            if j in ["shoulder_pan", "shoulder_lift", "elbow_flex"]:
                error = smoothed_positions[j] - current[j]
            else:
                error = self.target_positions[j] - current[j]

            control = self.kp * error
            action[f"{self.joint_map[j]}.pos"] = current[j] + control
        return action


# --- XBOX Controller Mapping ---
def get_xbox_key_state(joystick, keymap):
    """
    Map XBOX controller state to semantic action booleans using the provided keymap.
    """
    axes = [joystick.get_axis(i) for i in range(joystick.get_numaxes())]
    buttons = [joystick.get_button(i) for i in range(joystick.get_numbuttons())]
    hats = joystick.get_hat(0) if joystick.get_numhats() > 0 else (0, 0)

    left_stick_pressed = bool(buttons[9]) if len(buttons) > 9 else False
    right_stick_pressed = bool(buttons[10]) if len(buttons) > 10 else False
    lb_pressed = bool(buttons[4]) if len(buttons) > 4 else False
    rb_pressed = bool(buttons[5]) if len(buttons) > 5 else False

    state = {}
    for action, control in keymap.items():
        if control == 'left_trigger':
            state[action] = axes[2] > 0.5 if len(axes) > 2 else False
        elif control == 'right_trigger':
            state[action] = axes[5] > 0.5 if len(axes) > 5 else False
        elif control == 'a':
            state[action] = bool(buttons[0])
        elif control == 'b':
            state[action] = bool(buttons[1])
        elif control == 'x':
            state[action] = bool(buttons[2])
        elif control == 'y':
            state[action] = bool(buttons[3])
        elif control == 'back':
            state[action] = bool(buttons[6])
        elif control == 'dpad_up':
            state[action] = hats[1] == 1
        elif control == 'dpad_down':
            state[action] = hats[1] == -1
        elif control == 'dpad_left':
            state[action] = hats[0] == -1
        elif control == 'dpad_right':
            state[action] = hats[0] == 1
        elif control == 'left_stick_up':
            state[action] = (not left_stick_pressed) and (not lb_pressed) and (axes[1] < -0.5) if len(axes) > 1 else False
        elif control == 'left_stick_down':
            state[action] = (not left_stick_pressed) and (not lb_pressed) and (axes[1] > 0.5) if len(axes) > 1 else False
        elif control == 'left_stick_left':
            state[action] = (not left_stick_pressed) and (not lb_pressed) and (axes[0] < -0.5) if len(axes) > 0 else False
        elif control == 'left_stick_right':
            state[action] = (not left_stick_pressed) and (not lb_pressed) and (axes[0] > 0.5) if len(axes) > 0 else False
        elif control == 'right_stick_up':
            state[action] = (not right_stick_pressed) and (not rb_pressed) and (axes[4] < -0.5) if len(axes) > 4 else False
        elif control == 'right_stick_down':
            state[action] = (not right_stick_pressed) and (not rb_pressed) and (axes[4] > 0.5) if len(axes) > 4 else False
        elif control == 'right_stick_left':
            state[action] = (not right_stick_pressed) and (not rb_pressed) and (axes[3] < -0.5) if len(axes) > 3 else False
        elif control == 'right_stick_right':
            state[action] = (not right_stick_pressed) and (not rb_pressed) and (axes[3] > 0.5) if len(axes) > 3 else False
        elif control == 'left_stick_pressed_right':
            state[action] = left_stick_pressed and (not lb_pressed) and (axes[0] > 0.5) if len(axes) > 0 else False
        elif control == 'left_stick_pressed_left':
            state[action] = left_stick_pressed and (not lb_pressed) and (axes[0] < -0.5) if len(axes) > 0 else False
        elif control == 'right_stick_pressed_right':
            state[action] = right_stick_pressed and (not rb_pressed) and (axes[3] > 0.5) if len(axes) > 3 else False
        elif control == 'right_stick_pressed_left':
            state[action] = right_stick_pressed and (not rb_pressed) and (axes[3] < -0.5) if len(axes) > 3 else False
        elif control == 'lb_up':
            state[action] = lb_pressed and (abs(axes[1]) > 0.5) and (axes[1] < -0.5) if len(axes) > 1 else False
        elif control == 'lb_down':
            state[action] = lb_pressed and (abs(axes[1]) > 0.5) and (axes[1] > 0.5) if len(axes) > 1 else False
        elif control == 'lb_right':
            state[action] = lb_pressed and (abs(axes[0]) > 0.5) and (axes[0] > 0.5) if len(axes) > 0 else False
        elif control == 'lb_left':
            state[action] = lb_pressed and (abs(axes[0]) > 0.5) and (axes[0] < -0.5) if len(axes) > 0 else False
        elif control == 'rb_up':
            state[action] = rb_pressed and (abs(axes[4]) > 0.5) and (axes[4] < -0.5) if len(axes) > 4 else False
        elif control == 'rb_down':
            state[action] = rb_pressed and (abs(axes[4]) > 0.5) and (axes[4] > 0.5) if len(axes) > 4 else False
        elif control == 'rb_right':
            state[action] = rb_pressed and (abs(axes[3]) > 0.5) and (axes[3] > 0.5) if len(axes) > 3 else False
        elif control == 'rb_left':
            state[action] = rb_pressed and (abs(axes[3]) > 0.5) and (axes[3] < -0.5) if len(axes) > 3 else False
        else:
            state[action] = False
    return state


def get_xbox_base_pressed_keys(joystick, robot):
    """
    Read D-pad state from XBOX controller and return a set of
    teleop key strings for the SmoothBaseController.
    """
    hats = joystick.get_hat(0) if joystick.get_numhats() > 0 else (0, 0)

    pressed_keys = set()
    if hats[1] == 1:
        pressed_keys.add(robot.teleop_keys['forward'])
    if hats[1] == -1:
        pressed_keys.add(robot.teleop_keys['backward'])
    if hats[0] == -1:
        pressed_keys.add(robot.teleop_keys['rotate_left'])
    if hats[0] == 1:
        pressed_keys.add(robot.teleop_keys['rotate_right'])

    return pressed_keys


# Global smooth base controller instance
smooth_base_controller = SmoothBaseController()


def main():
    FPS = 50
    # ip = "192.168.1.123"  # This is for zmq connection
    ip = "localhost"  # This is for local/wired connection
    robot_name = "my_xlerobot_2wheels_lab"

    # For zmq connection
    # robot_config = XLerobot2WheelsClientConfig(remote_ip=ip, id=robot_name)
    # robot = XLerobot2WheelsClient(robot_config)

    # For local/wired connection
    robot_config = XLerobot2WheelsConfig(id=robot_name)
    robot = XLerobot2Wheels(robot_config)

    try:
        robot.connect()
        print(f"[MAIN] Successfully connected to robot")
        if robot.is_calibrated:
            print(f"[MAIN] Robot is calibrated and ready to use!")
        else:
            print(f"[MAIN] Robot requires calibration")
    except Exception as e:
        print(f"[MAIN] Failed to connect to robot: {e}")
        print(f"[MAIN] Robot config: {robot_config}")
        print(f"[MAIN] Robot: {robot}")
        return

    init_rerun(session_name="xlerobot_2wheels_teleop_xbox")

    # Init XBOX controller
    pygame.init()
    pygame.joystick.init()
    if pygame.joystick.get_count() == 0:
        print("No XBOX controller detected!")
        return
    joystick = pygame.joystick.Joystick(0)
    joystick.init()
    print(f"[MAIN] Using controller: {joystick.get_name()}")

    # Init the arm and head instances
    obs = robot.get_observation()
    kin_left = SO101Kinematics()
    kin_right = SO101Kinematics()
    left_arm = SimpleTeleopArm(kin_left, LEFT_JOINT_MAP, obs, prefix="left")
    right_arm = SimpleTeleopArm(kin_right, RIGHT_JOINT_MAP, obs, prefix="right")
    head_control = SimpleHeadControl(obs)

    # Move both arms and head to zero position at start
    left_arm.move_to_zero_position(robot)
    right_arm.move_to_zero_position(robot)
    head_control.move_to_zero_position(robot)

    # Print control instructions
    print("\n" + "="*80)
    print("XLeRobot 2Wheels XBOX Controller Instructions")
    print("="*80)

    print("\nBase Control (Differential Drive) - D-pad:")
    print(f"    D-pad Down:  Forward")
    print(f"    D-pad Up:    Backward")
    print(f"    D-pad Left:  Rotate Left")
    print(f"    D-pad Right: Rotate Right")
    print("    Smooth Control: Linear acceleration when holding, linear deceleration when released")

    print("\nLeft Arm Control:")
    print("    Left Stick:          XY plane (IK)")
    print("    Left Stick Pressed:  Shoulder pan")
    print("    LB + Left Stick:     Pitch / Wrist roll")
    print("    Left Trigger:        Gripper close")

    print("\nRight Arm Control:")
    print("    Right Stick:          XY plane (IK)")
    print("    Right Stick Pressed:  Shoulder pan")
    print("    RB + Right Stick:     Pitch / Wrist roll")
    print("    Right Trigger:        Gripper close")

    print("\nHead Control:")
    print("    X / B:  Head Motor 1 +/-")
    print("    A / Y:  Head Motor 2 +/-")

    print("\nOther:")
    print("    Back:   Reset all to zero position")
    print("    Start:  Execute rectangular trajectory (left arm)")

    print(f"\nRobot Configuration:")
    print(f"    Wheel Radius: {robot.config.wheel_radius:.3f}m")
    print(f"    Wheelbase: {robot.config.wheelbase:.3f}m")
    print(f"    Speed Levels: {len(robot.speed_levels)} levels")
    for i, level in enumerate(robot.speed_levels):
        print(f"        Level {i+1}: Linear {level['linear']:.1f}m/s, Angular {level['angular']:.0f} deg/s")

    print(f"\nSmooth Control Parameters:")
    print(f"    Base Control:")
    print(f"      Acceleration Rate: {BASE_ACCELERATION_RATE:.1f} speed/second")
    print(f"      Deceleration Rate: {BASE_DECELERATION_RATE:.1f} speed/second")
    print(f"      Max Speed Multiplier: {BASE_MAX_SPEED:.1f}x")
    print(f"    Arm Control (shoulder_pan, shoulder_lift, elbow_flex):")
    print(f"      Acceleration Rate: {ARM_ACCELERATION_RATE:.1f} degrees/second")
    print(f"      Deceleration Rate: {ARM_DECELERATION_RATE:.1f} degrees/second")
    print(f"      Max Speed Multiplier: {ARM_MAX_SPEED:.1f}x")

    print("\n" + "="*80)
    print("Control started! Use XBOX controller to control robot")
    print("="*80 + "\n")

    try:
        while True:
            pygame.event.pump()
            left_key_state = get_xbox_key_state(joystick, LEFT_KEYMAP)
            right_key_state = get_xbox_key_state(joystick, RIGHT_KEYMAP)

            # Check for global reset (back button, index 6)
            buttons = [joystick.get_button(i) for i in range(joystick.get_numbuttons())]
            global_reset = bool(buttons[6]) if len(buttons) > 6 else False

            if global_reset:
                print("[MAIN] Global reset triggered!")
                left_arm.move_to_zero_position(robot)
                right_arm.move_to_zero_position(robot)
                head_control.move_to_zero_position(robot)
                continue

            # Start button (index 7) triggers rectangular trajectory for left arm
            start_pressed = bool(buttons[7]) if len(buttons) > 7 else False
            if start_pressed:
                print("[MAIN] Left arm rectangular trajectory triggered!")
                left_arm.execute_rectangular_trajectory(robot, fps=FPS)
                continue

            # Handle both arms and head
            left_arm.handle_keys(left_key_state)
            right_arm.handle_keys(right_key_state)
            head_control.handle_keys(left_key_state)

            left_action = left_arm.p_control_action(robot)
            right_action = right_arm.p_control_action(robot)
            head_action = head_control.p_control_action(robot)

            # Get smooth base action with linear acceleration/deceleration
            base_pressed_keys = get_xbox_base_pressed_keys(joystick, robot)
            smooth_base_action = smooth_base_controller.update(base_pressed_keys, robot)

            # Merge all actions
            action = {**left_action, **right_action, **head_action, **smooth_base_action}
            robot.send_action(action)

            obs = robot.get_observation()
            log_rerun_data(obs, action)
    finally:
        robot.disconnect()
        pygame.quit()
        print("Teleoperation ended.")

if __name__ == "__main__":
    main()
