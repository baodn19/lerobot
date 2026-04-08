import time
import json
import os
import traceback
import cv2
import threading
from ultralytics import YOLO
from lerobot.robots.so_follower.so_follower import SO100Follower
from lerobot.robots.so_follower.config_so_follower import SO100FollowerConfig

TRAJECTORY_FILE = "wave_trajectory.json"
CONTROL_FREQ = 50
STEP_TIME = 1.0 / CONTROL_FREQ

def move_to_position(robot, target_positions, duration=2.0):
    """Safely interpolates movement from current state to the start of the trajectory."""
    print("Moving safely to target position...")
    current_obs = robot.get_observation()
    start_positions = {k: current_obs[k] for k in target_positions.keys() if k in current_obs}
    
    total_steps = int(duration * CONTROL_FREQ)

    for step in range(total_steps):
        progress = (step + 1) / total_steps
        action = {}
        for key, target_val in target_positions.items():
            start_val = start_positions.get(key, target_val)
            action[key] = start_val + (target_val - start_val) * progress
        
        robot.send_action(action)
        time.sleep(STEP_TIME)
    print("In position.")

def record_trajectory(robot, duration=5.0):
    """Records joint positions while the user physically moves the arm."""
    print(f"\n--- RECORDING MODE ---")
    print(f"You will have {duration} seconds to physically move the arm.")
    print("Get ready...")
    time.sleep(3)
    
    trajectory = []
    start_time = time.perf_counter()
    
    print("🔴 RECORDING NOW! Move the arm!")
    try:
        with robot.bus.torque_disabled():
            while time.perf_counter() - start_time < duration:
                loop_start = time.perf_counter()
                current_obs = robot.get_observation()
                state = {k: v for k, v in current_obs.items() if k.endswith('.pos')}
                trajectory.append(state)
                process_time = time.perf_counter() - loop_start
                time.sleep(max(0.0, STEP_TIME - process_time))
    except AttributeError:
        print("Warning: Could not automatically disable torque. You may need to manually backdrive.")
        while time.perf_counter() - start_time < duration:
            loop_start = time.perf_counter()
            current_obs = robot.get_observation()
            state = {k: v for k, v in current_obs.items() if k.endswith('.pos')}
            trajectory.append(state)
            process_time = time.perf_counter() - loop_start
            time.sleep(max(0.0, STEP_TIME - process_time))

    print(f"⏹️ Recording stopped. Captured {len(trajectory)} frames.")
    
    with open(TRAJECTORY_FILE, 'w') as f:
        json.dump(trajectory, f, indent=2)
    print(f"Trajectory saved to {TRAJECTORY_FILE}")

def playback_trajectory(robot):
    """Loads and continuously loops the recorded trajectory."""
    if not os.path.exists(TRAJECTORY_FILE):
        print(f"Error: {TRAJECTORY_FILE} not found.")
        return

    print(f"\n--- PLAYBACK MODE ---")
    with open(TRAJECTORY_FILE, 'r') as f:
        trajectory = json.load(f)

    move_to_position(robot, trajectory[0], duration=2.0)
    
    print("▶️ Playing back loop. Press Ctrl+C to stop.")
    try:
        while True:
            for state in trajectory:
                loop_start = time.perf_counter()
                robot.send_action(state)
                process_time = time.perf_counter() - loop_start
                time.sleep(max(0.0, STEP_TIME - process_time))
            time.sleep(1.0) 
            
    except KeyboardInterrupt:
        print("\nPlayback stopped by user.")
        
    zero_state = {k: 0.0 for k in trajectory[0].keys()}
    move_to_position(robot, zero_state, duration=2.0)

# --- NEW: Autonomous Vision Integration ---

def vision_stream_loop(wave_event, stop_event):
    """
    Independent thread that runs YOLO inference.
    Signals the control thread via wave_event when a person is detected.
    """
    print("[Vision] Loading placeholder YOLO model...")
    # Using yolov8n.pt as a fast placeholder. Class 0 is 'person'.
    model = YOLO("yolo11n.engine") 
    cap = cv2.VideoCapture(1)       #Camera 0, 1, 2 corresponds to 0, 2, 4
    
    # Lower resolution to save Orin compute resources
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    if not cap.isOpened():
        print("[Vision] Error: Camera not found.")
        stop_event.set()
        return

    print("[Vision] Camera active. Looking for people...")

    while not stop_event.is_set():
        ret, frame = cap.read()
        if not ret:
            continue

        # Run inference (verbose=False prevents terminal spam)
        results = model(frame, verbose=False)
        person_detected = False

        if results and len(results[0].boxes) > 0:
            for box in results[0].boxes:
                # Class 0 is 'person', adjust confidence as needed
                if int(box.cls[0]) == 0 and float(box.conf[0]) > 0.6:
                    person_detected = True
                    break

        if person_detected:
            wave_event.set()
        else:
            wave_event.clear()

        # Display for debugging
        annotated_frame = results[0].plot()
        cv2.imshow("Vision Trigger Stream", annotated_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            stop_event.set()
            break

    cap.release()
    cv2.destroyAllWindows()
    print("[Vision] Thread terminated.")

def auto_wave_mode(robot):
    """Waits in standby, plays trajectory when a person is detected."""
    if not os.path.exists(TRAJECTORY_FILE):
        print(f"Error: {TRAJECTORY_FILE} not found. Record a trajectory first.")
        return

    with open(TRAJECTORY_FILE, 'r') as f:
        trajectory = json.load(f)

    # Standby position is the first frame of the recorded wave
    standby_pose = trajectory[0]
    move_to_position(robot, standby_pose, duration=2.0)

    wave_event = threading.Event()
    stop_event = threading.Event()

    # Start vision in background
    vision_thread = threading.Thread(
        target=vision_stream_loop, 
        args=(wave_event, stop_event), 
        daemon=True
    )
    vision_thread.start()

    print("\n🤖 AUTONOMOUS MODE ACTIVE")
    print("Robot is in standby. Waiting for people to enter the frame...")
    print("Press Ctrl+C in terminal (or 'q' in video window) to stop.")

    try:
        while not stop_event.is_set():
            if wave_event.is_set():
                print("👋 Person detected! Executing wave...")
                # Play the full trajectory once
                for state in trajectory:
                    loop_start = time.perf_counter()
                    robot.send_action(state)
                    process_time = time.perf_counter() - loop_start
                    time.sleep(max(0.0, STEP_TIME - process_time))
                
                # Brief pause after waving before checking again
                print("Wave complete. Re-evaluating scene...")
                time.sleep(1.0) 
            else:
                # Actively hold the standby pose
                robot.send_action(standby_pose)
                time.sleep(0.05) # Prevent maxing out CPU in idle state

    except KeyboardInterrupt:
        print("\nAutonomous mode stopped by user.")
    finally:
        stop_event.set()
        print("Waiting for vision thread to close...")
        vision_thread.join(timeout=2.0)
        
        print("Returning to zero position...")
        zero_state = {k: 0.0 for k in standby_pose.keys()}
        move_to_position(robot, zero_state, duration=2.0)

# --- MAIN BLOCK ---

def main():
    port = input("Please enter SO100 robot USB port (default: /dev/ttyACM0): ").strip() or "/dev/ttyACM0"
    
    robot_config = SO100FollowerConfig(port=port)
    robot = SO100Follower(robot_config)
    
    try:
        robot.connect()
        print("\nRobot connected successfully!")
        
        while True:
            print("\n" + "="*30)
            print(" SO100 Kinesthetic Wave Tool")
            print("="*30)
            print("1. Record new wave trajectory")
            print("2. Playback existing wave trajectory (Continuous)")
            print("3. Autonomous Waving (Triggered by YOLO Person Detection)")
            print("4. Exit")
            
            choice = input("Select an option (1-4): ").strip()
            
            if choice == '1':
                duration = float(input("Enter recording duration in seconds (default 4.0): ").strip() or "4.0")
                record_trajectory(robot, duration)
            elif choice == '2':
                playback_trajectory(robot)
            elif choice == '3':
                auto_wave_mode(robot)
            elif choice == '4':
                break
            else:
                print("Invalid choice.")
                
    except Exception as e:
        print(f"Hardware execution failed: {e}")
        traceback.print_exc()
    finally:
        robot.disconnect()
        print("Robot disconnected.")

if __name__ == "__main__":
    main()