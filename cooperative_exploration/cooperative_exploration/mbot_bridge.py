"""Connect one isolated ROB330 MBot domain to the exploration domain."""

from copy import deepcopy
from math import isfinite
from time import monotonic

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.context import Context
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from tf2_msgs.msg import TFMessage


def prefixed_frame(robot, frame):
    """Prefix a hardware frame with this robot's namespace."""
    frame = frame.lstrip('/')
    return f'{robot}/{frame}' if frame else ''


class MBotBridge(Node):
    def __init__(self, raw_context):
        super().__init__('mbot_bridge')
        self.robot = self.get_namespace().strip('/')
        if not self.robot:
            raise ValueError('The MBot bridge requires a robot namespace')

        self.raw = Node(f'{self.robot}_hardware', context=raw_context, use_global_arguments=False)
        self.scan_pub = self.create_publisher(LaserScan, 'scan', qos_profile_sensor_data)
        self.odom_pub = self.create_publisher(Odometry, 'odom', 10)
        self.tf_pub = self.create_publisher(TFMessage, '/tf', 100)
        static_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.static_pub = self.create_publisher(TFMessage, '/tf_static', static_qos)
        self.static_transforms = {}
        self.motor_pub = self.raw.create_publisher(Twist, '/cmd_vel', 1)

        self.raw.create_subscription(LaserScan, '/scan', self.relay_scan, qos_profile_sensor_data)
        self.raw.create_subscription(Odometry, '/odom', self.relay_odometry, qos_profile_sensor_data)
        self.raw.create_subscription(TFMessage, '/tf', self.relay_tf, qos_profile_sensor_data)
        self.raw.create_subscription(TFMessage, '/tf_static', self.relay_static_tf, static_qos)
        self.create_subscription(Twist, 'cmd_vel', self.receive_command, 1)
        self.create_timer(0.1, self.send_command)

        self.command = Twist()
        self.last_command = float('-inf')
        self.last_scan = float('-inf')
        self.last_odom = float('-inf')

    def relay_scan(self, message):
        if not message.header.frame_id or not message.ranges:
            return
        message.header.frame_id = prefixed_frame(self.robot, message.header.frame_id)
        self.last_scan = monotonic()
        self.scan_pub.publish(message)

    def relay_odometry(self, message):
        if message.header.frame_id != 'odom' or message.child_frame_id != 'base_footprint':
            return
        message.header.frame_id = prefixed_frame(self.robot, message.header.frame_id)
        message.child_frame_id = prefixed_frame(self.robot, message.child_frame_id)
        self.last_odom = monotonic()
        self.odom_pub.publish(message)

    def prefix_transforms(self, message):
        transforms = []
        for original in message.transforms:
            if not original.header.frame_id or not original.child_frame_id:
                continue
            transform = deepcopy(original)
            transform.header.frame_id = prefixed_frame(self.robot, transform.header.frame_id)
            transform.child_frame_id = prefixed_frame(self.robot, transform.child_frame_id)
            transforms.append(transform)
        return transforms

    def relay_tf(self, message):
        self.tf_pub.publish(TFMessage(transforms=self.prefix_transforms(message)))

    def relay_static_tf(self, message):
        for transform in self.prefix_transforms(message):
            self.static_transforms[transform.child_frame_id] = transform
        self.static_pub.publish(TFMessage(transforms=list(self.static_transforms.values())))

    def receive_command(self, message):
        if not isfinite(message.linear.x) or not isfinite(message.angular.z):
            self.command = Twist()
            self.last_command = float('-inf')
            return
        self.command = Twist()
        self.command.linear.x = message.linear.x
        self.command.angular.z = message.angular.z
        self.last_command = monotonic()

    def send_command(self):
        # Refuse to move if the raw topic has zero or multiple motor subscribers
        if self.motor_pub.get_subscription_count() != 1:
            self.motor_pub.publish(Twist())
            return
        now = monotonic()
        if now - min(self.last_scan, self.last_odom, self.last_command) > 0.5:
            self.motor_pub.publish(Twist())
            return
        self.motor_pub.publish(self.command)


def main(args=None):
    # Domain IDs are provided by the launch file, before creating the raw node
    import os

    raw_domain = int(os.environ['MBOT_RAW_DOMAIN_ID'])
    shared_domain = int(os.environ.get('ROS_DOMAIN_ID') or '0')
    if not 0 <= raw_domain <= 232 or raw_domain == shared_domain:
        raise ValueError('The MBot raw ROS domain must differ from the exploration domain')

    rclpy.init(args=args)
    raw_context = Context()
    raw_context.init(args=[], domain_id=raw_domain)
    bridge = MBotBridge(raw_context)
    shared_executor = SingleThreadedExecutor()
    raw_executor = SingleThreadedExecutor(context=raw_context)
    shared_executor.add_node(bridge)
    raw_executor.add_node(bridge.raw)
    try:
        while rclpy.ok() and raw_context.ok():
            raw_executor.spin_once(timeout_sec=0.0)
            shared_executor.spin_once(timeout_sec=0.01)
    except KeyboardInterrupt:
        pass
    finally:
        if raw_context.ok():
            bridge.motor_pub.publish(Twist())
        shared_executor.shutdown()
        raw_executor.shutdown()
        bridge.raw.destroy_node()
        bridge.destroy_node()
        raw_context.try_shutdown()
        rclpy.try_shutdown()
