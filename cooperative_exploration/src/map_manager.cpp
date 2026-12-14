#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "geometry_msgs/msg/transform_stamped.hpp"
#include "nav_msgs/msg/occupancy_grid.hpp"
#include "rclcpp/rclcpp.hpp"
#include "tf2_ros/static_transform_broadcaster.h"

class MapManager : public rclcpp::Node
{
  using Grid = nav_msgs::msg::OccupancyGrid;

  struct Point
  {
    double x;
    double y;
  };

  struct Pose2D
  {
    double x;
    double y;
    double yaw;

    Point to_parent(double local_x, double local_y) const
    {
      return {
        x + std::cos(yaw) * local_x - std::sin(yaw) * local_y,
        y + std::sin(yaw) * local_x + std::cos(yaw) * local_y};
    }
  };

  struct RobotMap
  {
    std::string frame;
    Pose2D start;
    Grid::ConstSharedPtr grid;
  };

public:
  MapManager()
  : Node("map_manager")
  {
    const std::string active_robots = declare_parameter<std::string>("active_robots", "robot1,robot2");
    shared_frame_ = declare_parameter<std::string>("shared_frame", "shared_map");
    if (shared_frame_.empty()) {
      throw std::invalid_argument("shared_frame must not be empty");
    }

    const rclcpp::QoS map_qos = rclcpp::QoS(1).reliable().transient_local();
    shared_map_pub_ = create_publisher<Grid>("/shared_map", map_qos);
    static_tf_ = std::make_unique<tf2_ros::StaticTransformBroadcaster>(*this);
    std::vector<geometry_msgs::msg::TransformStamped> transforms;
    std::unordered_set<std::string> frames{shared_frame_};
    std::istringstream robot_ids(active_robots);
    std::string robot_id;

    while (std::getline(robot_ids, robot_id, ',')) {
      const std::string::size_type first = robot_id.find_first_not_of(" \t");
      if (first == std::string::npos) {
        throw std::invalid_argument("active_robots contains an empty robot ID");
      }
      robot_id = robot_id.substr(first, robot_id.find_last_not_of(" \t") - first + 1);
      if (robots_.count(robot_id)) {
        throw std::invalid_argument("Duplicate active robot: " + robot_id);
      }

      const std::string frame = declare_parameter<std::string>(robot_id + "_map_frame", robot_id + "/map");
      const std::vector<double> start = declare_parameter<std::vector<double>>(robot_id + "_start_pose", {0.0, 0.0, 0.0});
      if (frame.empty() || !frames.insert(frame).second || start.size() != 3 ||
        !std::all_of(start.begin(), start.end(), [](double value) {return std::isfinite(value);}))
      {
        throw std::invalid_argument("Invalid map frame or start pose for " + robot_id);
      }

      robots_.emplace(robot_id, RobotMap{frame, {start[0], start[1], start[2]}, nullptr});
      subscriptions_.push_back(create_subscription<Grid>(
        "/" + robot_id + "/map", map_qos,
        [this, robot_id](Grid::ConstSharedPtr grid) {receive_map(robot_id, grid);}));

      geometry_msgs::msg::TransformStamped transform;
      transform.header.stamp = now();
      transform.header.frame_id = shared_frame_;
      transform.child_frame_id = frame;
      transform.transform.translation.x = start[0];
      transform.transform.translation.y = start[1];
      transform.transform.rotation.z = std::sin(start[2] / 2.0);
      transform.transform.rotation.w = std::cos(start[2] / 2.0);
      transforms.push_back(transform);
    }

    if (robots_.empty()) {
      throw std::invalid_argument("Configure at least one active robot");
    }
    static_tf_->sendTransform(transforms);
  }

private:
  void receive_map(const std::string & robot_id, Grid::ConstSharedPtr grid)
  {
    RobotMap & robot = robots_.at(robot_id);
    const nav_msgs::msg::MapMetaData & info = grid->info;
    const geometry_msgs::msg::Point & p = info.origin.position;
    const geometry_msgs::msg::Quaternion & q = info.origin.orientation;
    const bool wrong_frame = grid->header.frame_id != robot.frame;
    const bool invalid_resolution =
      !std::isfinite(info.resolution) || info.resolution <= 0;
    const bool invalid_dimensions =
      info.width == 0 || info.height == 0 ||
      grid->data.size() != static_cast<uint64_t>(info.width) * info.height;
    const bool invalid_origin =
      !std::isfinite(p.x) || !std::isfinite(p.y) ||
      !std::isfinite(q.x) || !std::isfinite(q.y) ||
      !std::isfinite(q.z) || !std::isfinite(q.w);

    if (wrong_frame || invalid_resolution || invalid_dimensions || invalid_origin)
    {
      RCLCPP_WARN(get_logger(), "Ignoring invalid map from %s", robot_id.c_str());
      return;
    }

    robot.grid = grid;
    for (const std::pair<const std::string, RobotMap> & entry : robots_) {
      if (!entry.second.grid) {
        return;
      }
    }
    merge_maps();
  }

  static Pose2D aligned_origin(const RobotMap & robot)
  {
    // Compose the grid origin with the configured transform into the shared frame
    const geometry_msgs::msg::Pose & origin = robot.grid->info.origin;
    const geometry_msgs::msg::Quaternion & q = origin.orientation;
    const double yaw = std::atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z));
    const Point position = robot.start.to_parent(origin.position.x, origin.position.y);
    return {position.x, position.y, robot.start.yaw + yaw};
  }

  static constexpr int8_t kOccupiedThreshold = 50;

  static void remove_lone_occupied_cells(Grid & grid)
  {
    const uint32_t width = grid.info.width;
    const uint32_t height = grid.info.height;
    const std::vector<int8_t> source = grid.data;

    for (uint32_t row = 0; row < height; ++row) {
      for (uint32_t col = 0; col < width; ++col) {
        const std::size_t idx = static_cast<std::size_t>(row) * width + col;
        if (source[idx] < kOccupiedThreshold) {
          continue;
        }

        bool has_occupied_neighbor = false;
        int free_neighbors = 0;
        int unknown_neighbors = 0;
        for (int dy = -1; dy <= 1 && !has_occupied_neighbor; ++dy) {
          const int64_t ny = static_cast<int64_t>(row) + dy;
          if (ny < 0 || ny >= height) {
            continue;
          }
          for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) {
              continue;
            }
            const int64_t nx = static_cast<int64_t>(col) + dx;
            if (nx < 0 || nx >= width) {
              continue;
            }
            const int8_t neighbor = source[static_cast<std::size_t>(ny) * width + nx];
            if (neighbor >= kOccupiedThreshold) {
              has_occupied_neighbor = true;
              break;
            }
            if (neighbor >= 0) {
              ++free_neighbors;
            } else {
              ++unknown_neighbors;
            }
          }
        }

        if (!has_occupied_neighbor) {
          grid.data[idx] = (free_neighbors > 0 && free_neighbors >= unknown_neighbors) ? 0 : -1;
        }
      }
    }
  }

  void merge_maps()
  {
    const double infinity = std::numeric_limits<double>::infinity();
    double resolution = infinity;
    double min_x = infinity;
    double min_y = infinity;
    double max_x = -infinity;
    double max_y = -infinity;

    // Bound the shared grid using all four corners of each rotated local grid
    for (const std::pair<const std::string, RobotMap> & entry : robots_) {
      const RobotMap & robot = entry.second;
      const nav_msgs::msg::MapMetaData & info = robot.grid->info;
      const Pose2D origin = aligned_origin(robot);
      resolution = std::min(resolution, static_cast<double>(info.resolution));
      for (const double x : {0.0, info.width * static_cast<double>(info.resolution)}) {
        for (const double y : {0.0, info.height * static_cast<double>(info.resolution)}) {
          const Point corner = origin.to_parent(x, y);
          min_x = std::min(min_x, corner.x);
          min_y = std::min(min_y, corner.y);
          max_x = std::max(max_x, corner.x);
          max_y = std::max(max_y, corner.y);
        }
      }
    }

    const double width = std::ceil((max_x - min_x) / resolution);
    const double height = std::ceil((max_y - min_y) / resolution);
    constexpr std::size_t max_cells = 10'000'000;
    if (!(width >= 1 && height >= 1 && width * height <= max_cells)) {
      RCLCPP_WARN(get_logger(), "Shared map dimensions are invalid or exceed the cell limit");
      return;
    }

    Grid shared;
    shared.info.width = static_cast<uint32_t>(width);
    shared.info.height = static_cast<uint32_t>(height);
    shared.info.resolution = resolution;
    shared.info.origin.position.x = min_x;
    shared.info.origin.position.y = min_y;
    shared.info.origin.orientation.w = 1.0;
    shared.data.assign(static_cast<std::size_t>(shared.info.width) * shared.info.height, -1);

    for (const std::pair<const std::string, RobotMap> & entry : robots_) {
      const RobotMap & robot = entry.second;
      const Pose2D origin = aligned_origin(robot);
      const Grid & local = *robot.grid;
      const double c = std::cos(origin.yaw);
      const double s = std::sin(origin.yaw);

      // Sample each shared cell center in the local grid
      for (uint32_t row = 0; row < shared.info.height; ++row) {
        const double dy = (min_y - origin.y) + (row + 0.5) * resolution;
        for (uint32_t col = 0; col < shared.info.width; ++col) {
          const double dx = (min_x - origin.x) + (col + 0.5) * resolution;
          const double x = std::floor((c * dx + s * dy) / local.info.resolution);
          const double y = std::floor((-s * dx + c * dy) / local.info.resolution);
          if (!(x >= 0 && x < local.info.width && y >= 0 && y < local.info.height)) {
            continue;
          }

          const int8_t value = local.data[static_cast<std::size_t>(y) * local.info.width + static_cast<std::size_t>(x)];
          int8_t & fused = shared.data[static_cast<std::size_t>(row) * shared.info.width + col];
          // Known cells beat unknown cells and higher occupancy wins conflicts
          fused = std::max(fused, value);
        }
      }
    }
    remove_lone_occupied_cells(shared);
    publish_shared_map(shared);
  }

  void publish_shared_map(Grid & shared)
  {
    shared.header.frame_id = shared_frame_;
    shared.header.stamp = now();
    shared_map_pub_->publish(shared);
  }

  std::string shared_frame_;
  std::unordered_map<std::string, RobotMap> robots_;
  std::vector<rclcpp::Subscription<Grid>::SharedPtr> subscriptions_;
  rclcpp::Publisher<Grid>::SharedPtr shared_map_pub_;
  std::unique_ptr<tf2_ros::StaticTransformBroadcaster> static_tf_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<MapManager>());
  rclcpp::shutdown();
  return 0;
}
