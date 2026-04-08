import time
import json
import os
import traceback
from lerobot.robots.so_follower.so_follower import SO100Follower
from lerobot.robots.so_follower.config_so_follower import SO100FollowerConfig

TRAJECTORY_FILE = "wave_trajectory.json"
CONTROL_FREQ = 50
STEP_TIME = 1.0 / CONTROL_FREQ

def move_to_position(robot, target_positions, duration=2.0):
    """Safely interpolates movement from current state to the start of the trajectory."""
    print("Moving safely to starting position...")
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
    
    # We must read the observation loop. 
    # Note: If the motors are stiff, torque needs to be disabled. 
    # LeRobot often handles this via the bus context manager if supported.
    try:
        # Attempt to use the torque_disabled context manager seen in your previous error logs
        with robot.bus.torque_disabled():
            while time.perf_counter() - start_time < duration:
                loop_start = time.perf_counter()
                
                # Read current hardware state
                current_obs = robot.get_observation()
                
                # Filter to only save position data (.pos)
                state = {k: v for k, v in current_obs.items() if k.endswith('.pos')}
                trajectory.append(state)
                
                # Maintain exact 50Hz recording rate
                process_time = time.perf_counter() - loop_start
                time.sleep(max(0.0, STEP_TIME - process_time))
    except AttributeError:
        # Fallback if robot.bus.torque_disabled is not exposed directly
        print("Warning: Could not automatically disable torque. You may need to manually backdrive.")
        while time.perf_counter() - start_time < duration:
            loop_start = time.perf_counter()
            current_obs = robot.get_observation()
            state = {k: v for k, v in current_obs.items() if k.endswith('.pos')}
            trajectory.append(state)
            process_time = time.perf_counter() - loop_start
            time.sleep(max(0.0, STEP_TIME - process_time))

    print(f"⏹️ Recording stopped. Captured {len(trajectory)} frames.")
    
    # Save to file
    with open(TRAJECTORY_FILE, 'w') as f:
        json.dump(trajectory, f, indent=2)
    print(f"Trajectory saved to {TRAJECTORY_FILE}")

def playback_trajectory(robot):
    """Loads and continuously loops the recorded trajectory."""
    if not os.path.exists(TRAJECTORY_FILE):
        print(f"Error: {TRAJECTORY_FILE} not found. Please record a trajectory first.")
        return

    print(f"\n--- PLAYBACK MODE ---")
    print(f"Loading trajectory from {TRAJECTORY_FILE}...")
    with open(TRAJECTORY_FILE, 'r') as f:
        trajectory = json.load(f)
        
    if not trajectory:
        print("Error: Trajectory file is empty.")
        return

    print("Interpolating to the start position of the recording...")
    # Safe move to the exact starting frame of the recording
    move_to_position(robot, trajectory[0], duration=2.0)
    
    print("▶️ Playing back loop. Press Ctrl+C to stop.")
    try:
        while True: # Infinite loop for the symposium demo
            for state in trajectory:
                loop_start = time.perf_counter()
                
                robot.send_action(state)
                
                # Maintain exact 50Hz playback rate
                process_time = time.perf_counter() - loop_start
                time.sleep(max(0.0, STEP_TIME - process_time))
            
            # Optional: Add a brief pause between waves
            time.sleep(1.0) 
            
    except KeyboardInterrupt:
        print("\nPlayback stopped by user.")
        
    # Return to a safe zero position before exiting
    print("Returning to zero position...")
    zero_state = {k: 0.0 for k in trajectory[0].keys()}
    move_to_position(robot, zero_state, duration=2.0)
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
            print("2. Playback existing wave trajectory")
            print("3. Exit")
            
            choice = input("Select an option (1-3): ").strip()
            
            if choice == '1':
                duration = float(input("Enter recording duration in seconds (default 4.0): ").strip() or "4.0")
                record_trajectory(robot, duration)
            elif choice == '2':
                playback_trajectory(robot)
            elif choice == '3':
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