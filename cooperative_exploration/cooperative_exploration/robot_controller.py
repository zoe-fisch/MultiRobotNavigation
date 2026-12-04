"""ROS 2 node responsible for controlling one robot."""

from math import atan2, cos, hypot, sin

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry, Path
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from tf2_ros import Buffer, TransformException, TransformListener


class RobotController(Node):
    def __init__(self):
        super().__init__('robot_controller')

        self.linear_speed = self.declare_parameter('linear_speed', 0.15).value
        self.angular_speed = self.declare_parameter('angular_speed', 0.5).value
        self.waypoint_tolerance = self.declare_parameter('waypoint_tolerance', 0.10).value
        self.odom_timeout = self.declare_parameter('odom_timeout', 0.5).value
        waypoints_topic = self.declare_parameter('waypoints_topic', 'waypoints').value
        velocity_topic = self.declare_parameter('velocity_topic', 'cmd_vel').value
        odom_topic = self.declare_parameter('odom_topic', 'odom').value

        self.waypoints = []
        self.waypoint_index = 0
        self.path_frame = ''
        self.odometry = None
        self.last_odom_time = None

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.velocity_publisher = self.create_publisher(Twist, velocity_topic, 10)
        self.waypoint_subscription = self.create_subscription(Path, waypoints_topic, self.receive_waypoints, 10)
        self.odom_subscription = self.create_subscription(Odometry, odom_topic, self.receive_odometry, qos_profile_sensor_data)
        self.control_timer = self.create_timer(0.1, self.control_loop)

    def publish_velocity(self, linear: float, angular: float) -> None:
        """Publish a velocity command to the robot."""
        command = Twist()
        command.linear.x = linear
        command.angular.z = angular
        self.velocity_publisher.publish(command)

    def receive_odometry(self, msg: Odometry) -> None:
        """Store the latest robot pose and when it arrived."""
        self.odometry = msg
        self.last_odom_time = self.get_clock().now()

    def receive_waypoints(self, msg: Path) -> None:
        """Replace the current path and restart at its first waypoint."""
        self.path_frame = msg.header.frame_id
        self.waypoints = msg.poses
        self.waypoint_index = 0

        for waypoint in self.waypoints:
            if waypoint.header.frame_id not in ('', self.path_frame):
                self.waypoints = []
                break

        if not self.waypoints or not self.path_frame:
            self.stop_robot()

    def calculate_velocity(self) -> Twist:
        """Calculate a command for the next waypoint that needs to be reached."""
        command = Twist()
        if self.waypoint_index >= len(self.waypoints) or not self.path_frame:
            return command
        if self.odometry is None:
            return command

        odom_age = (self.get_clock().now() - self.last_odom_time).nanoseconds
        if odom_age < 0 or odom_age > self.odom_timeout * 1_000_000_000:
            return command

        if self.path_frame == self.odometry.header.frame_id:
            position = self.odometry.pose.pose.position
            orientation = self.odometry.pose.pose.orientation
        else:
            if not self.odometry.child_frame_id:
                return command
            try:
                transform = self.tf_buffer.lookup_transform(
                    self.path_frame, self.odometry.child_frame_id, Time()
                ).transform
            except TransformException:
                return command
            position = transform.translation
            orientation = transform.rotation

        yaw = atan2(
            2 * (orientation.w * orientation.z + orientation.x * orientation.y),
            1 - 2 * (orientation.y**2 + orientation.z**2),
        )

        while self.waypoint_index < len(self.waypoints):
            target = self.waypoints[self.waypoint_index].pose.position
            dx = target.x - position.x
            dy = target.y - position.y
            distance = hypot(dx, dy)

            if distance <= self.waypoint_tolerance:
                self.waypoint_index += 1
                continue

            heading_error = atan2(dy, dx) - yaw
            heading_error = atan2(sin(heading_error), cos(heading_error))
            command.angular.z = max(-self.angular_speed, min(self.angular_speed, heading_error))
            if abs(heading_error) < 0.3:
                command.linear.x = min(self.linear_speed, distance)
            break

        return command

    def stop_robot(self) -> None:
        """Stop robot movement."""
        self.publish_velocity(0.0, 0.0)

    def control_loop(self) -> None:
        """Execute periodic movement control."""
        command = self.calculate_velocity()
        self.publish_velocity(command.linear.x, command.angular.z)


def main(args=None):
    rclpy.init(args=args)
    node = RobotController()

    try:
        rclpy.spin(node)
    finally:
        if rclpy.ok():
            node.stop_robot()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
