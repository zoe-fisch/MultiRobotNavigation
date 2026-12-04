# Cooperative Multi-Robot Exploration

Two MBots explore an unknown maze with a coordinator on a laptop. Each robot runs its own SLAM, navigation, and controller. The coordinator aligns their maps, divides frontier work, tracks progress, and sends each MBot back to its own starting pose. This ROS 2 Jazzy scaffold contains interfaces and TODOs for the project algorithms. [Project proposal](https://docs.google.com/document/d/1eaNfgzHtom_jXU-m0iCHJk8NuuaR2rgYhClqVnO87OY/edit?tab=t.0)

## Implementation order

1. **Align and merge maps** in `cooperative_exploration/src/map_manager.cpp`. Use measured start poses to establish each local map's transform into the shared frame. During fusion, let occupied cells win free/occupied conflicts and leave known cells intact when the other map reports unknown.
2. **Find and route to frontiers** in `cooperative_exploration/cooperative_exploration/frontier_detection.py` and `cooperative_exploration/cooperative_exploration/route_planning.py`. Group connected free cells bordering unknown space and select traversable representative goals. Plan through known free space and rank reachable goals by route length in meters. Track frontier identity across map updates so existing reservations can be matched or released.
3. **Assign and track goals** in `cooperative_exploration/cooperative_exploration/task_allocator.py` and `cooperative_exploration/cooperative_exploration/exploration_coordinator.py`. Give each idle robot its nearest reachable unreserved frontier. Transform goals into the recipient's local map frame. Release reservations when the frontier is mapped or the goal is reached, blocked, or canceled. Ignore status reports for goals that have already been superseded.
4. **Evaluate help requests** when enabled. Keep branch A reserved for the requesting robot and offer branch B to its peer. Estimate marginal coverage by ray-casting within LiDAR range, accounting for walls, and excluding unknown cells already visible from A. An idle peer accepts a reachable B if its coverage gain meets the threshold. A busy peer keeps a valid goal when its remaining travel time is below the configured threshold. Otherwise it switches only if B is worth more than finishing its current goal. Commit the new reservation and release the old one together. A declined offer leaves B available.
5. **Complete the run** in the coordinator. When no reachable frontier or active exploration goal remains, send each participating robot to its configured starting pose. Track homecoming separately from exploration progress and the experiment's coverage target.

## ROS interfaces

Robot-local topics below are relative to `/robot1` or `/robot2`.

| Topic         | Producer → consumer                     | Data                                                                 |
| ------------- | --------------------------------------- | -------------------------------------------------------------------- |
| `scan`        | LiDAR → SLAM                            | `LaserScan`                                                          |
| `odom`        | Odometry → localization and control     | `Odometry`                                                           |
| `map`         | SLAM → map manager and local navigation | `OccupancyGrid`                                                      |
| `goal_pose`   | Coordinator → local navigation          | `PoseStamped` in the robot's map frame                               |
| `waypoints`   | Local navigation → controller           | `Path`                                                               |
| `cmd_vel`     | Controller → motor software             | `Twist`                                                              |
| `goal_status` | Local navigation → coordinator          | `String` carrying a goal ID and reached, blocked, or canceled status |
| `/shared_map` | Map manager → coordinator and RViz      | `OccupancyGrid` in the shared frame                                  |

The scaffold proposes using the goal pose's header stamp as a per-robot correlation ID. Navigation should echo it in status reports so a late cancellation cannot release a newer reservation. Goal message handling and local planning belong in `cooperative_exploration/cooperative_exploration/navigation.py`. Waypoint following belongs in `cooperative_exploration/cooperative_exploration/robot_controller.py`.

## Build and bringup

The repository contains two sibling ROS 2 packages. `cooperative_exploration` builds the C++ map manager and installs the Python nodes, launch files, and configuration with `ament_cmake`. `cooperative_exploration_interfaces` generates `GoalStatus.msg` and `EstimateRoute.srv`. The generated types are available for the planned goal-status topic and route-estimation service. The current goal-status scaffold still uses JSON.

From the ROS 2 workspace containing this repository, source ROS 2 Jazzy and build both packages:

```sh
colcon build --packages-up-to cooperative_exploration
source install/setup.bash
```

### Built-in demo

Run the two simulated robots, navigation, controllers, map fusion, and coordinator together:

```sh
ros2 launch cooperative_exploration two_robot_simulation.launch.py
```

The demo provides odometry and local occupancy maps from a built-in 4 × 4 m maze. It uses a 0.10 m robot radius and an estimated 14 m² of traversable area. Override `robot_radius_m` or `estimated_maze_area_m2` on the launch command to change these assumptions. Coverage and trajectory data are saved to `results/data/exploration.csv` on shutdown.

### Physical MBots

Install the package dependencies with `rosdep install --from-paths src --ignore-src -r -y` from your ROS workspace. Keep the standard ROB330 `mbot_ros2_ws` installed on each Pi. The project launch starts SLAM Toolbox, navigation, control, map fusion, and coordination on the laptop. It bridges the hardware topics and rewrites the MBot's TF frame IDs.

1. Set the hardware drivers and the Pico's micro-ROS connection to a separate ROS domain per robot. The defaults are `41` for robot1 and `42` for robot2. How the micro-ROS domain is set depends on the installed agent and firmware. Confirm each domain sees its own `/odom` publisher and exactly one subscriber on `/cmd_vel` before enabling motion. Keep the laptop exploration domain separate, such as `0`.
2. Connect the laptop and Pi computers to the same Wi-Fi and synchronize their clocks. Set the robots' starting poses in `cooperative_exploration/config/exploration.yaml` or supply a YAML file with `params_file`. Keep the default namespaced map frames.
3. Launch from the laptop, supplying SSH destinations in the same order as `active_robots`. SSH keys and known hosts should already be configured. Omit `robot_hosts` if the hardware bringup is already running.

```sh
ROS_DOMAIN_ID=0 ros2 launch cooperative_exploration explore.launch.py \
  active_robots:=robot1,robot2 hardware_domains:=41,42 \
  robot_hosts:=user@robot1-host,user@robot2-host
```

The SSH option starts `mbot_bringup` on each Pi. The micro-ROS agent and controller firmware must already be running in the matching raw hardware domain. The bridge uses `<robot>/base_footprint` for the ROB330 base. Test one robot first with `active_robots:=robot1 hardware_domains:=41` and one SSH host.

### Read-only Omni map fusion over SSH

For course robots that use localhost-only ROS discovery, run the receiver and map manager on MBot 1. Leave the instructor's LiDAR and SLAM nodes running on both Pis. After building and sourcing the project on both Pis, run on MBot 1:

```sh
ros2 launch cooperative_exploration observe_mbots.launch.py
```

Set measured starting poses in the map manager's YAML before evaluating physical overlap. The default poses share the same origin.

From the laptop, open one SSH tunnel to MBot 1:

```sh
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:18432:127.0.0.1:18432 mbot@67.194.46.107
```

Leave it open. In another laptop terminal, open an SSH session to MBot 2 with a reverse tunnel:

```sh
ssh -o ExitOnForwardFailure=yes -R 127.0.0.1:18432:127.0.0.1:18432 mbot@67.194.42.177
```

In that MBot 2 shell, source the built workspace and start the sender:

```sh
source ~/mbot_ros2_ws/install/setup.bash
ros2 run cooperative_exploration mbot_map_sender --ros-args -p robot_id:=robot2
```

On MBot 1, check `/robot1/pose`, `/robot2/pose`, and `/shared_map`. The receiver publishes pose transforms and maps. This launch provides no route planning or motor command path.

### Autonomous Omni exploration over SSH

Use the same LiDAR, local SLAM, and SSH tunnels as for read-only fusion. Stop the observation launch, the read-only sender, teleoperation, and any standalone navigation or controller nodes before starting the coordinated run. Keep local LiDAR and SLAM running.

On MBot 1, launch the coordinator, map fusion, and MBot 1's local stack. Replace the example values with the two local map origins measured in the shared coordinate frame, as `x,y,yaw` in meters and radians. If each local SLAM starts with the robot at its local origin, these are the measured starting poses of the robots. Take measurements before enabling motion.

```sh
ros2 launch cooperative_exploration omni_coordinated.launch.py \
  robot1_start_pose:=0.0,0.0,0.0 robot2_start_pose:=1.5,0.0,0.0
```

On MBot 2, in the shell opened with the reverse SSH tunnel:

```sh
source ~/mbot_ros2_ws/install/setup.bash
ros2 launch cooperative_exploration omni_robot.launch.py robot_id:=robot2
```

The launch defaults to disabled motion. With both robots in a clear area, the measured poses set, and both operators ready to stop the run, restart the two launches with `motion_enabled:=true` on **both** Pis. The coordinator on MBot 1 assigns goals and receives feedback on `/robot1/goal_status` and `/robot2/goal_status`. A stalled navigation goal reports `blocked`. Stop either launch with Ctrl+C to end the run. The relay requests zero velocity if communication or sensor input goes stale. Keep each robot's power switch accessible during the first hardware run.

## Experiments

| Condition                           | Active robots   | Help |
| ----------------------------------- | --------------- | ---- |
| Single-MBot closest frontier        | `robot1`        | Off  |
| Two-MBot closest frontier           | `robot1,robot2` | Off  |
| Two-MBot closest frontier with help | `robot1,robot2` | On   |

Run all three conditions in the built-in maze from the repository root after building and sourcing ROS:

```sh
python3 experiments/run_experiments.py --repetitions 5 --duration 180
python3 experiments/analyze_results.py results/data/<batch-directory>
```

Use the batch path printed by the runner for the analysis command. Each trial starts with a fresh simulated maze and saves its settings, launch log, coverage and trajectory CSV, and the latest individual and fused maps. The simulator also supplies a reference grid for final map accuracy and trajectory overlays. The analyzer reports runs that miss the coverage target separately and saves charts and a summary CSV in the batch's `analysis/` directory.

Coverage is estimated from the mapped free area divided by the configured traversable area. Keep `--estimated-maze-area-m2`, `--coverage-target`, and `--robot-radius-m` consistent when comparing runs. On physical robots, launch conditions manually so the robots can be reset between runs, use a separate `results_directory` for each run, and supply an aligned, transient-local `/reference_map` occupancy grid if you want map accuracy.

The algorithm tests run without a live ROS graph:

```sh
python3 -m unittest discover -s test
```
