"""Provide odometry, TF, and locally observed occupancy grids for a demo maze."""

from math import cos, floor, hypot, pi, sin

import rclpy
from geometry_msgs.msg import TransformStamped, Twist
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from tf2_ros import TransformBroadcaster


class SimulatedMaze(Node):
    def __init__(self):
        super().__init__('simulated_maze')
        self.resolution = 0.05
        self.width = 80
        self.radius = self.declare_parameter('robot_radius_m', 0.10).value
        self.start = self.declare_parameter('start_pose', [0.5, 0.5, 0.0]).value
        self.x, self.y, self.yaw = self.start
        prefix = self.get_namespace().strip('/')
        self.map_frame = f'{prefix}/map'
        self.odom_frame = f'{prefix}/odom'
        self.base_frame = f'{prefix}/base_link'
        self.command = Twist()
        self.last_command = self.get_clock().now()
        self.observed = [-1] * (self.width * self.width)
        map_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.map_pub = self.create_publisher(OccupancyGrid, 'map', map_qos)
        if self.declare_parameter('publish_reference', False).value:
            self.reference_pub = self.create_publisher(OccupancyGrid, '/reference_map', map_qos)
            reference = OccupancyGrid()
            reference.header.frame_id = 'shared_map'
            reference.header.stamp = self.get_clock().now().to_msg()
            reference.info.width = self.width
            reference.info.height = self.width
            reference.info.resolution = self.resolution
            reference.info.origin.orientation.w = 1.0
            reference.data = [
                100 if self.occupied(col, row) else 0
                for row in range(self.width) for col in range(self.width)
            ]
            self.reference_pub.publish(reference)
        self.odom_pub = self.create_publisher(Odometry, 'odom', 10)
        self.subscription = self.create_subscription(Twist, 'cmd_vel', self.receive_command, 10)
        self.tf = TransformBroadcaster(self)
        self.motion_timer = self.create_timer(0.05, self.move)
        self.map_timer = self.create_timer(0.25, self.observe)

    def receive_command(self, message):
        self.command = message
        self.last_command = self.get_clock().now()

    def occupied(self, col, row):
        return (
            col <= 0 or row <= 0 or col >= self.width - 1 or row >= self.width - 1
            or (38 <= col <= 40 and (row < 29 or 45 <= row <= 64))
            or (27 <= row <= 29 and 52 <= col < self.width)
        )

    def clear(self, x, y):
        for row in range(floor((y - self.radius) / self.resolution), floor((y + self.radius) / self.resolution) + 1):
            for col in range(floor((x - self.radius) / self.resolution), floor((x + self.radius) / self.resolution) + 1):
                if not self.occupied(col, row):
                    continue
                left, bottom = col * self.resolution, row * self.resolution
                dx = max(left - x, x - left - self.resolution, 0)
                dy = max(bottom - y, y - bottom - self.resolution, 0)
                if hypot(dx, dy) <= self.radius:
                    return False
        return True

    def move(self):
        now = self.get_clock().now()
        if (now - self.last_command).nanoseconds < 500_000_000:
            self.yaw += self.command.angular.z * 0.05
            distance = self.command.linear.x * 0.05
            x, y = self.x + distance * cos(self.yaw), self.y + distance * sin(self.yaw)
            if self.clear(x, y):
                self.x, self.y = x, y

        start_x, start_y, start_yaw = self.start
        dx, dy = self.x - start_x, self.y - start_y
        stamp = now.to_msg()
        odom = Odometry()
        odom.header.stamp = stamp
        odom.header.frame_id = self.odom_frame
        odom.child_frame_id = self.base_frame
        odom.pose.pose.position.x = cos(start_yaw) * dx + sin(start_yaw) * dy
        odom.pose.pose.position.y = -sin(start_yaw) * dx + cos(start_yaw) * dy
        odom.pose.pose.orientation.z = sin((self.yaw - start_yaw) / 2)
        odom.pose.pose.orientation.w = cos((self.yaw - start_yaw) / 2)
        self.odom_pub.publish(odom)

        map_to_odom = TransformStamped()
        map_to_odom.header.stamp = stamp
        map_to_odom.header.frame_id = self.map_frame
        map_to_odom.child_frame_id = self.odom_frame
        map_to_odom.transform.rotation.w = 1.0
        odom_to_base = TransformStamped()
        odom_to_base.header = odom.header
        odom_to_base.child_frame_id = self.base_frame
        odom_to_base.transform.translation.x = odom.pose.pose.position.x
        odom_to_base.transform.translation.y = odom.pose.pose.position.y
        odom_to_base.transform.rotation = odom.pose.pose.orientation
        self.tf.sendTransform([map_to_odom, odom_to_base])

    def observe(self):
        # Trace simulated range readings until a wall or the range limit
        for ray in range(180):
            angle = ray * 2 * pi / 180
            for step in range(61):
                distance = step * self.resolution / 2
                col = floor((self.x + distance * cos(angle)) / self.resolution)
                row = floor((self.y + distance * sin(angle)) / self.resolution)
                if not (0 <= col < self.width and 0 <= row < self.width):
                    break
                wall = self.occupied(col, row)
                self.observed[row * self.width + col] = 100 if wall else 0
                if wall:
                    break

        grid = OccupancyGrid()
        grid.header.frame_id = self.map_frame
        grid.header.stamp = self.get_clock().now().to_msg()
        grid.info.width = self.width
        grid.info.height = self.width
        grid.info.resolution = self.resolution
        x, y, yaw = self.start
        grid.info.origin.position.x = -cos(yaw) * x - sin(yaw) * y
        grid.info.origin.position.y = sin(yaw) * x - cos(yaw) * y
        grid.info.origin.orientation.z = sin(-yaw / 2)
        grid.info.origin.orientation.w = cos(-yaw / 2)
        grid.data = self.observed
        self.map_pub.publish(grid)


def main(args=None):
    rclpy.init(args=args)
    node = SimulatedMaze()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
