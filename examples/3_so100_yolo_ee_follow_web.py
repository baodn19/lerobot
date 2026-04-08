#!/usr/bin/env python3
"""
Simplified keyboard control for SO100/SO101 robot
Modified to include a Flask MJPEG stream and Web UI for remote viewing and control over SSH.
"""

import time
import logging
import traceback
import math
import cv2
import threading
from flask import Flask, Response, request, render_template_string, jsonify
from ultralytics import YOLO
import torch





# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# --- FLASK STREAMING & WEB UI SETUP ---
app = Flask(__name__)
latest_frame = None
remote_key = None  # Global variable to store keystrokes from the browser
latest_fps = 0.0
fps_frame_count = 0
fps_window_start = time.perf_counter()

# HTML interface with JavaScript keyboard listener
INDEX_HTML = """
<!DOCTYPE html>
<html>
<head>
    <title>SO100 Web Control</title>
    <style>
        body { text-align: center; background-color: #1e1e1e; color: #ffffff; font-family: monospace; }
        img { max-width: 100%; height: auto; border: 3px solid #444; border-radius: 8px; margin-top: 20px; }
        .status { margin-top: 15px; font-size: 18px; color: #00ff00; }
        .controls { margin-top: 15px; color: #aaa; font-size: 14px; }
    </style>
</head>
<body>
    <h2>YOLO Vision & Remote Teleop</h2>
    <img src="/video_feed" />
    <div class="status" id="status">System Ready. Click here to focus and use keyboard.</div>
    <div class="status" id="fps">FPS: --</div>
    <div class="controls">Keys: Q/A (Pan), W/S/E/D (X/Y), R/F (Pitch), T/G (Roll), Y/H (Gripper), X (Exit)</div>

    <script>
        document.addEventListener('keydown', function(event) {
            const key = event.key.toLowerCase();
            const validKeys = ['q', 'a', 'w', 's', 'e', 'd', 'r', 'f', 't', 'g', 'y', 'h', 'x'];
            
            if (validKeys.includes(key)) {
                fetch('/keypress', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/x-www-form-urlencoded'},
                    body: 'key=' + key
                });
                document.getElementById('status').innerText = 'Last Command: ' + key.toUpperCase();
            }
        });

        // Poll current vision FPS from backend and show in UI.
        setInterval(async function() {
            try {
                const response = await fetch('/stats');
                const data = await response.json();
                document.getElementById('fps').innerText = 'FPS: ' + data.fps.toFixed(1);
            } catch (error) {
                document.getElementById('fps').innerText = 'FPS: --';
            }
        }, 500);
    </script>
</body>
</html>
"""

@app.route('/')
def index():
    return render_template_string(INDEX_HTML)

@app.route('/keypress', methods=['POST'])
def keypress():
    global remote_key
    remote_key = request.form.get('key')
    return "OK"

@app.route('/stats')
def stats():
    return jsonify({'fps': latest_fps})

def generate_frames():
    global latest_frame
    while True:
        if latest_frame is None:
            time.sleep(0.05)
            continue
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + latest_frame + b'\r\n')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

def start_web_server():
    # Suppress default Flask logging for cleaner console output
    log = logging.getLogger('werkzeug')
    log.setLevel(logging.ERROR)
    app.run(host='0.0.0.0', port=5000, threaded=True)
# --------------------------------------

# Joint calibration coefficients
JOINT_CALIBRATION = [
    ['shoulder_pan', 6.0, 1.0],
    ['shoulder_lift', 2.0, 0.97],
    ['elbow_flex', 0.0, 1.05],
    ['wrist_flex', 0.0, 0.94],
    ['wrist_roll', 0.0, 0.5],
    ['gripper', 0.0, 1.0],
]

def apply_joint_calibration(joint_name, raw_position):
    for joint_cal in JOINT_CALIBRATION:
        if joint_cal[0] == joint_name:
            offset = joint_cal[1]
            scale = joint_cal[2]
            return (raw_position - offset) * scale
    return raw_position

def inverse_kinematics(x, y, l1=0.1159, l2=0.1350):
    theta1_offset = math.atan2(0.028, 0.11257)
    theta2_offset = math.atan2(0.0052, 0.1349) + theta1_offset
    
    r = math.sqrt(x**2 + y**2)
    r_max = l1 + l2
    
    if r > r_max:
        scale_factor = r_max / r
        x *= scale_factor
        y *= scale_factor
        r = r_max
    
    r_min = abs(l1 - l2)
    if r < r_min and r > 0:
        scale_factor = r_min / r
        x *= scale_factor
        y *= scale_factor
        r = r_min
    
    cos_theta2 = -(r**2 - l1**2 - l2**2) / (2 * l1 * l2)
    theta2 = math.pi - math.acos(cos_theta2)
    
    beta = math.atan2(y, x)
    gamma = math.atan2(l2 * math.sin(theta2), l1 + l2 * math.cos(theta2))
    theta1 = beta + gamma
    
    joint2 = theta1 + theta1_offset
    joint3 = theta2 + theta2_offset
    
    joint2 = max(-0.1, min(3.45, joint2))
    joint3 = max(-0.2, min(math.pi, joint3))
    
    joint2_deg = 90 - math.degrees(joint2)
    joint3_deg = math.degrees(joint3) - 90
    
    return joint2_deg, joint3_deg

def move_to_zero_position(robot, duration=3.0, kp=0.5):
    print("Using P control to slowly move robot to zero position...")
    current_obs = robot.get_observation()
    current_positions = {}
    for key, value in current_obs.items():
        if key.endswith('.pos'):
            motor_name = key.removesuffix('.pos')
            current_positions[motor_name] = value
    
    zero_positions = {
        'shoulder_pan': 0.0, 'shoulder_lift': 0.0, 'elbow_flex': 0.0,
        'wrist_flex': 0.0, 'wrist_roll': 0.0, 'gripper': 0.0
    }
    
    control_freq = 50
    total_steps = int(duration * control_freq)
    step_time = 1.0 / control_freq
    
    print(f"Will move to zero position in {duration} seconds using P control, control frequency: {control_freq}Hz, proportional gain: {kp}")
    
    for step in range(total_steps):
        current_obs = robot.get_observation()
        current_positions = {}
        for key, value in current_obs.items():
            if key.endswith('.pos'):
                motor_name = key.removesuffix('.pos')
                current_positions[motor_name] = apply_joint_calibration(motor_name, value)
        
        robot_action = {}
        for joint_name, target_pos in zero_positions.items():
            if joint_name in current_positions:
                error = target_pos - current_positions[joint_name]
                robot_action[f"{joint_name}.pos"] = current_positions[joint_name] + (kp * error)
        
        if robot_action:
            robot.send_action(robot_action)
        
        if step % (control_freq // 2) == 0:
            print(f"Moving to zero position progress: {(step / total_steps) * 100:.1f}%")
        
        time.sleep(step_time)
    print("Robot has moved to zero position")

def return_to_start_position(robot, start_positions, kp=0.5, control_freq=50):
    print("Returning to start position...")
    control_period = 1.0 / control_freq
    max_steps = int(5.0 * control_freq)
    
    for step in range(max_steps):
        current_obs = robot.get_observation()
        current_positions = {key.removesuffix('.pos'): value for key, value in current_obs.items() if key.endswith('.pos')}
        
        robot_action = {}
        total_error = 0
        for joint_name, target_pos in start_positions.items():
            if joint_name in current_positions:
                error = target_pos - current_positions[joint_name]
                total_error += abs(error)
                robot_action[f"{joint_name}.pos"] = current_positions[joint_name] + (kp * error)
        
        if robot_action:
            robot.send_action(robot_action)
        
        if total_error < 2.0:
            print("Returned to start position")
            break
        time.sleep(control_period)
    print("Return to start position completed")

K_pan = -0.006
K_y = 0.00004

def vision_control_update(target_positions, current_x, current_y, model, cap, K_pan, K_y, target_objects=["mouse"]):
    global latest_frame, latest_fps, fps_frame_count, fps_window_start
    
    ret, frame = cap.read()
    if not ret:
        print("Camera frame not available")
        return current_x, current_y

    results = model(frame)
    if not results or not hasattr(results[0], 'boxes') or not results[0].boxes:
        annotated_frame = frame
    else:
        annotated_frame = results[0].plot()
        for box in results[0].boxes:
            cls = int(box.cls[0])
            label = results[0].names[cls]
            if label in target_objects:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2
                h, w = frame.shape[:2]
                dx = cx - w // 2
                dy = cy - h // 2
                
                d_current_x = -K_pan * dx
                if abs(d_current_x) < 0.1: d_current_x = 0
                target_positions['shoulder_pan'] += d_current_x
                
                d_current_y = -K_y * dy 
                d_current_y = max(min(d_current_y, 0.005), -0.005)
                if abs(d_current_y) < 0.001: d_current_y = 0
                current_y += d_current_y
                
                joint2_target, joint3_target = inverse_kinematics(current_x, current_y)
                target_positions['shoulder_lift'] = joint2_target
                target_positions['elbow_flex'] = joint3_target
                break

    # Update FPS once per second to keep readings stable and low-overhead.
    fps_frame_count += 1
    now = time.perf_counter()
    elapsed = now - fps_window_start
    if elapsed >= 1.0:
        latest_fps = fps_frame_count / elapsed
        fps_frame_count = 0
        fps_window_start = now

    cv2.putText(
        annotated_frame,
        f"FPS: {latest_fps:.1f}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )

    # Encode frame to JPEG and update global variable for Flask
    ret, buffer = cv2.imencode('.jpg', annotated_frame)
    if ret:
        latest_frame = buffer.tobytes()

    return current_x, current_y

def p_control_loop(robot, keyboard, target_positions, start_positions, current_x, current_y, kp=0.5, control_freq=50, model=None, cap=None, vision_mode=False, target_objects=["mouse"]):
    control_period = 1.0 / control_freq
    pitch = 0.0
    pitch_step = 1
    print(f"Starting P control loop, control frequency: {control_freq}Hz, proportional gain: {kp}")
    
    while True:
        try:
            global remote_key  # Access the web keystrokes
            
            if vision_mode and model is not None and cap is not None:
                current_x, current_y = vision_control_update(
                    target_positions, current_x, current_y, model, cap, K_pan, K_y, target_objects
                )
            
            # Merge local keyboard (if any) and web keyboard inputs
            raw_kb = keyboard.get_action() if keyboard else None
            keyboard_action = raw_kb if raw_kb else {}
            
            if remote_key:
                keyboard_action[remote_key] = 1
                remote_key = None  # Reset after reading
            
            if keyboard_action:
                for key, value in keyboard_action.items():
                    if key == 'x':
                        print("Exit command detected, returning to start position...")
                        return_to_start_position(robot, start_positions, 0.2, control_freq)
                        return
                    
                    joint_controls = {
                        'q': ('shoulder_pan', -1), 'a': ('shoulder_pan', 1),
                        't': ('wrist_roll', -1), 'g': ('wrist_roll', 1),
                        'y': ('gripper', -1), 'h': ('gripper', 1),
                    }
                    
                    xy_controls = {
                        'w': ('x', -0.004), 's': ('x', 0.004),
                        'e': ('y', -0.004), 'd': ('y', 0.004),
                    }
                    
                    if key == 'r': pitch += pitch_step
                    elif key == 'f': pitch -= pitch_step
                    
                    if key in joint_controls:
                        joint_name, delta = joint_controls[key]
                        if joint_name in target_positions:
                            target_positions[joint_name] = int(target_positions[joint_name] + delta)
                    
                    elif key in xy_controls:
                        coord, delta = xy_controls[key]
                        if coord == 'x': current_x += delta
                        elif coord == 'y': current_y += delta
                        joint2_target, joint3_target = inverse_kinematics(current_x, current_y)
                        target_positions['shoulder_lift'] = joint2_target
                        target_positions['elbow_flex'] = joint3_target

            if 'shoulder_lift' in target_positions and 'elbow_flex' in target_positions:
                target_positions['wrist_flex'] = - target_positions['shoulder_lift'] - target_positions['elbow_flex'] + pitch

            current_obs = robot.get_observation()
            current_positions = {key.removesuffix('.pos'): apply_joint_calibration(key.removesuffix('.pos'), value) 
                                 for key, value in current_obs.items() if key.endswith('.pos')}
            
            robot_action = {}
            for joint_name, target_pos in target_positions.items():
                if joint_name in current_positions:
                    robot_action[f"{joint_name}.pos"] = current_positions[joint_name] + (kp * (target_pos - current_positions[joint_name]))
            
            if robot_action:
                robot.send_action(robot_action)
            
            time.sleep(control_period)
            
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"P control loop error: {e}")
            break

def main():
    print("LeRobot Simplified Web Control Example (Vision + Remote Teleop)")
    print("="*50)
    
    try:
        from lerobot.robots.so_follower.so_follower import SO100Follower
        from lerobot.robots.so_follower.config_so_follower import SO100FollowerConfig
        
        port = input("Please enter SO100 robot USB port (e.g.: /dev/ttyACM0): ").strip() or "/dev/ttyACM0"
        
        robot_config = SO100FollowerConfig(port=port)
        robot = SO100Follower(robot_config)
        
        # Explicitly set to None to bypass local inputs via SSH
        keyboard = None
        
        robot.connect()
        print("Devices connected successfully!")
        
        while True:
            calibrate_choice = input("Do you want to recalibrate the robot? (y/n): ").strip().lower()
            if calibrate_choice in ['y', 'yes']:
                robot.calibrate()
                break
            elif calibrate_choice in ['n', 'no']:
                break
        
        start_obs = robot.get_observation()
        start_positions = {key.removesuffix('.pos'): int(value) for key, value in start_obs.items() if key.endswith('.pos')}
        
        move_to_zero_position(robot, duration=3.0)
        
        target_positions = {k: 0.0 for k in ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper']}
        current_x, current_y = 0.1629, 0.1131
        
        model = YOLO("yolo11n.pt")


        target_input = input("Enter objects to detect (separate with commas): ").strip()
        target_objects = [obj.strip() for obj in target_input.split(',')] if target_input else ["mouse"]
        
        def list_cameras(max_index=5):
            return [idx for idx in range(max_index) if cv2.VideoCapture(idx).isOpened() and not cv2.VideoCapture(idx).release()]
        
        cameras = list_cameras()
        if not cameras: 
            print("No cameras found!")
            return
        selected = int(input(f"Select camera index from {cameras}: "))
        cap = cv2.VideoCapture(selected)
        
        # Start web stream thread
        print("\nStarting video stream server...")
        flask_thread = threading.Thread(target=start_web_server, daemon=True)
        flask_thread.start()
        print("="*50)
        print(">>> WEB STREAM ACTIVE: http://<jetson-ip-address>:5000/ <<<")
        print("===============================================================")
        print("Open the link above in your browser to view and control the robot.")
        print("===============================================================")
        
        vision_mode = True
        p_control_loop(robot, keyboard, target_positions, start_positions, current_x, current_y, kp=0.5, control_freq=50, model=model, cap=cap, vision_mode=vision_mode, target_objects=target_objects)
        
        robot.disconnect()
        cap.release()
        
    except Exception as e:
        print(f"Program execution failed: {e}")

if __name__ == "__main__":
    main()