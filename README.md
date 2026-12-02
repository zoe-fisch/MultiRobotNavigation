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

Connect both MBots and the laptop to the same Wi-Fi and set the same `ROS_DOMAIN_ID`. Bring up each robot's LiDAR, odometry, SLAM, navigation, and controller under its own namespace. Fill in the measured starting poses and TF frame names in `cooperative_exploration/config/exploration.yaml`. In RViz, set the fixed frame to the shared frame and check that the two base poses and overlapping walls align.

The laptop launch starts the C++ map manager scaffold and the Python coordinator. The map manager contains TODOs for subscriptions, static transforms, grid fusion, and publishing `/shared_map`. Once those steps are implemented, check the fused grid in RViz with a valid map from every active robot.

```sh
ros2 launch cooperative_exploration explore.launch.py \
  params_file:=/absolute/path/to/cooperative_exploration/config/exploration.yaml \
  active_robots:=robot1,robot2 help_enabled:=false
```

## Experiments

| Condition                           | Active robots   | Help |
| ----------------------------------- | --------------- | ---- |
| Single-MBot closest frontier        | `robot1`        | Off  |
| Two-MBot closest frontier           | `robot1,robot2` | Off  |
| Two-MBot closest frontier with help | `robot1,robot2` | On   |

Use the same maze, measured starting poses, reference grid, and coverage target. In `cooperative_exploration/cooperative_exploration/metrics.py`, capture elapsed time and summed robot distance at the first crossing of that target. Compare the fused map's free and occupied labels against the reference and track unknown cells separately. Save individual and fused maps, shared-frame trajectories, and CSV measurements for the runner and analysis scaffolds in `experiments/`.
