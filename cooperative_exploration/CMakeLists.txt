cmake_minimum_required(VERSION 3.8)
project(cooperative_exploration)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)

find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(rclcpp REQUIRED)
find_package(tf2_ros REQUIRED)

add_executable(map_manager src/map_manager.cpp)
target_compile_features(map_manager PRIVATE cxx_std_17)
ament_target_dependencies(map_manager geometry_msgs nav_msgs rclcpp tf2_ros)
install(TARGETS map_manager DESTINATION lib/${PROJECT_NAME})

ament_python_install_package(${PROJECT_NAME})

function(install_python_node executable python_module)
  set(entry_point "${CMAKE_CURRENT_BINARY_DIR}/nodes/${executable}")
  configure_file(cmake/python_node.in "${entry_point}" @ONLY)
  install(PROGRAMS "${entry_point}" DESTINATION lib/${PROJECT_NAME})
endfunction()

install_python_node(robot_controller robot_controller)
install_python_node(simulated_maze simulated_maze)
install_python_node(mbot_bridge mbot_bridge)
install_python_node(mbot_map_sender mbot_readonly_bridge)
install_python_node(mbot_map_receiver mbot_map_receiver)
install_python_node(navigation navigation)
install_python_node(explorer exploration_coordinator)
install_python_node(robot_communication communication)
install_python_node(exploration_coordinator exploration_coordinator)

install(DIRECTORY launch config DESTINATION share/${PROJECT_NAME})

ament_package()
