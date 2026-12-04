"""Relay MBot observations and optional navigation goals through SSH."""

import base64
import binascii
import json
import signal
import socket
from collections import deque
from math import atan2, cos, isfinite, sin
from time import monotonic
from socketserver import StreamRequestHandler, ThreadingTCPServer
from threading import Lock, Thread

import rclpy
from geometry_msgs.msg import PoseStamped, TransformStamped, Twist
from nav_msgs.msg import OccupancyGrid
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from rclpy.serialization import deserialize_message, serialize_message
from rclpy.time import Time
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Empty, String
from tf2_ros import Buffer, TransformBroadcaster, TransformException, TransformListener


ROBOT_IDS = ('robot1', 'robot2')
MESSAGE_TYPES = {'map': OccupancyGrid, 'pose': TransformStamped}
MAX_LINE_BYTES = 16 * 1024 * 1024
LINK_TIMEOUT = 1.0


def goal_id(pose):
    stamp = pose.header.stamp
    return f'{stamp.sec}.{stamp.nanosec:09d}'



def encode(robot, kind, payload):
    encoded = base64.b64encode(payload).decode('ascii')
    return json.dumps([robot, kind, encoded], separators=(',', ':')).encode() + b'\n'


class MapRelayHandler(StreamRequestHandler):
    def handle(self):
        self.request.settimeout(10.0)
        try:
            while line := self.rfile.readline(MAX_LINE_BYTES + 1):
                if len(line) > MAX_LINE_BYTES or not line.endswith(b'\n'):
                    return
                robot, kind, encoded = json.loads(line)
                if robot not in ROBOT_IDS or not isinstance(encoded, str):
                    return
                payload = base64.b64decode(encoded, validate=True)
                if kind == 'poll' and self.server.autonomous:
                    if payload not in (b'0', b'1'):
                        return
                    state = self.server.poll(robot, payload == b'1')
                    self.wfile.write(encode(robot, 'state', state))
                elif kind in MESSAGE_TYPES or (kind == 'status' and self.server.autonomous):
                    self.server.receive(robot, kind, payload)
                else:
                    return
        except (OSError, ValueError, TypeError, binascii.Error, RecursionError):
            return


class MapRelayServer(ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, port, autonomous=False):
        self.pending_lock = Lock()
        self.pending = {}
        self.statuses = deque(maxlen=64)
        self.goals = {}
        self.ready = {}
        self.autonomous = autonomous
        super().__init__(('127.0.0.1', port), MapRelayHandler)

    def poll(self, robot, ready):
        with self.pending_lock:
            now = monotonic()
            self.ready[robot] = now if ready else float('-inf')
            enabled = all(now - self.ready.get(peer, float('-inf')) < LINK_TIMEOUT for peer in ROBOT_IDS)
            if not enabled:
                self.clear_goals()
            goal = self.goals.get(robot) if enabled else None
            return json.dumps([enabled, goal[1] if goal else None]).encode()

    def clear_goals(self):
        # Called with the lock held so the goal and its cancellation stay in order
        for robot, (identifier, _) in self.goals.items():
            status = json.dumps({'robot_id': robot, 'goal_id': identifier, 'status': 'canceled'})
            self.statuses.append((robot, status))
        self.goals.clear()

    def set_goal(self, robot, identifier, payload):
        with self.pending_lock:
            self.goals[robot] = (identifier, base64.b64encode(payload).decode('ascii'))

    def cancel(self, robot, identifier):
        with self.pending_lock:
            goal = self.goals.get(robot)
            if goal is not None and goal[0] == identifier:
                del self.goals[robot]

    def receive(self, robot, kind, payload):
        with self.pending_lock:
            if kind != 'status':
                self.pending[(robot, kind)] = payload
                return
            try:
                status = json.loads(payload)
                if (
                    not isinstance(status, dict) or status.get('robot_id') != robot
                    or not isinstance(status.get('goal_id'), str)
                    or status.get('status') not in ('reached', 'blocked', 'canceled')
                ):
                    return
            except (ValueError, RecursionError):
                return
            goal = self.goals.get(robot)
            if goal and status['goal_id'] == goal[0]:
                del self.goals[robot]
            self.statuses.append((robot, payload.decode()))

    def take_updates(self):
        with self.pending_lock:
            if self.autonomous and any(
                monotonic() - self.ready.get(peer, float('-inf')) >= LINK_TIMEOUT for peer in ROBOT_IDS
            ):
                self.clear_goals()
            updates, self.pending = self.pending, {}
            statuses = list(self.statuses)
            self.statuses.clear()
        return updates, statuses


class MapReceiver(Node):
    def __init__(self):
        super().__init__('mbot_map_receiver')
        port = self.declare_parameter('port', 18432).value
        autonomous = self.declare_parameter('autonomous', False).value
        self.server = MapRelayServer(port, autonomous)
        self.server_thread = Thread(target=self.server.serve_forever, daemon=True)
        self.server_thread.start()

        map_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.map_publishers = {
            robot: self.create_publisher(OccupancyGrid, f'/{robot}/map', map_qos) for robot in ROBOT_IDS
        }
        self.pose_publishers = {
            robot: self.create_publisher(PoseStamped, f'/{robot}/pose', 10) for robot in ROBOT_IDS
        }
        self.status_publishers = {}
        if autonomous:
            for robot in ROBOT_IDS:
                self.status_publishers[robot] = self.create_publisher(String, f'/{robot}/goal_status', 10)
                self.create_subscription(
                    PoseStamped, f'/{robot}/goal_pose',
                    lambda goal, rid=robot: self.receive_goal(rid, goal), 10,
                )
                self.create_subscription(
                    String, f'/{robot}/cancel_goal', lambda msg, rid=robot: self.server.cancel(rid, msg.data), 10,
                )
        self.tf = TransformBroadcaster(self)
        self.timer = self.create_timer(0.05, self.publish_updates)

    def receive_goal(self, robot, goal):
        if goal.header.frame_id == f'{robot}/map':
            self.server.set_goal(robot, goal_id(goal), serialize_message(goal))

    def publish_updates(self):
        updates, statuses = self.server.take_updates()
        for robot, status in statuses:
            self.status_publishers[robot].publish(String(data=status))
        for (robot, kind), payload in updates.items():
            try:
                message = deserialize_message(payload, MESSAGE_TYPES[kind])
            except Exception as error:
                self.get_logger().warning(f'Ignoring invalid {kind} from {robot}: {error}')
                continue

            if kind == 'map':
                message.header.frame_id = f'{robot}/map'
                message.header.stamp = self.get_clock().now().to_msg()
                self.map_publishers[robot].publish(message)
            else:
                message.header.frame_id = f'{robot}/map'
                message.child_frame_id = f'{robot}/base_footprint'
                message.header.stamp = self.get_clock().now().to_msg()
                self.tf.sendTransform(message)

                pose = PoseStamped()
                pose.header = message.header
                pose.pose.position.x = message.transform.translation.x
                pose.pose.position.y = message.transform.translation.y
                pose.pose.position.z = message.transform.translation.z
                pose.pose.orientation = message.transform.rotation
                self.pose_publishers[robot].publish(pose)

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.server_thread.join()


class MapSender(Node):
    def __init__(self):
        super().__init__('mbot_map_sender')
        self.robot = self.declare_parameter('robot_id', 'robot1').value
        if self.robot not in ROBOT_IDS:
            raise ValueError('robot_id must be robot1 or robot2')
        self.port = self.declare_parameter('port', 18432).value
        self.connection = None
        self.reader = None
        self.autonomous = self.declare_parameter('autonomous', False).value
        self.robot_radius_m = self.declare_parameter('robot_radius_m', 0.10).value
        self.motion_enabled = self.declare_parameter('motion_enabled', False).value
        self.last_reply = float('-inf')
        self.goal_active = False
        self.last_goal_id = None
        self.allow_motion_after = float('inf')
        self.last_command = float('-inf')
        self.last_sensor = float('-inf')
        self.scan = None
        self.statuses = deque(maxlen=32)
        self.map_packet = None
        self.map_pending = False

        map_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.subscription = self.create_subscription(OccupancyGrid, '/map', self.receive_map, map_qos)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.timer = self.create_timer(0.2, self.send_updates)
        if self.autonomous:
            prefix = f'/{self.robot}'
            self.goal_pub = self.create_publisher(PoseStamped, prefix + '/local_goal_pose', 10)
            self.cancel_pub = self.create_publisher(Empty, prefix + '/local_cancel_goal', 10)
            self.create_subscription(String, prefix + '/local_goal_status', self.receive_status, 10)
            self.create_subscription(Twist, prefix + '/bridge_cmd_vel', self.receive_command, 1)
            self.create_subscription(LaserScan, '/scan', self.receive_scan, qos_profile_sensor_data)
            self.motor_pub = self.create_publisher(Twist, '/cmd_vel', 1)
            self.command = Twist()
            self.motor_timer = self.create_timer(0.1, self.send_motor_command)

    def receive_status(self, message):
        try:
            status = json.loads(message.data)
        except ValueError:
            return
        if not isinstance(status, dict) or status.get('robot_id') != self.robot:
            return
        if status.get('goal_id') == self.last_goal_id:
            self.goal_active = False
        self.statuses.append(message.data.encode())

    def receive_command(self, message):
        self.command = message
        self.last_command = monotonic()

    def receive_scan(self, scan):
        self.scan = scan
        self.last_sensor = monotonic()

    def hardware_ready(self):
        return (
            self.motion_enabled and monotonic() - self.last_sensor < LINK_TIMEOUT
            and monotonic() - self.last_command < LINK_TIMEOUT
            and self.motor_pub.get_subscription_count() == 1
            and self.count_publishers('/cmd_vel') == 1
            and self.goal_pub.get_subscription_count() == 1
            and self.count_publishers(f'/{self.robot}/bridge_cmd_vel') == 1
        )

    def cancel_motion(self):
        if self.goal_active:
            self.goal_active = False
            self.cancel_pub.publish(Empty())

    def send_motor_command(self):
        if monotonic() - self.last_reply >= LINK_TIMEOUT or not self.hardware_ready():
            self.cancel_motion()
            self.motor_pub.publish(Twist())
            return
        if not self.goal_active or self.last_command < self.allow_motion_after:
            self.motor_pub.publish(Twist())
            return

        linear = self.command.linear.x
        angular = self.command.angular.z
        if not isfinite(linear) or not isfinite(angular) or self.obstacle_ahead(linear):
            self.motor_pub.publish(Twist())
            return
        command = Twist()
        command.linear.x = max(0.0, min(0.15, linear))
        command.angular.z = max(-0.5, min(0.5, angular))
        self.motor_pub.publish(command)

    def obstacle_ahead(self, linear):
        if linear <= 0:
            return False
        scan = self.scan
        try:
            tf = self.tf_buffer.lookup_transform('base_footprint', scan.header.frame_id, Time()).transform
        except TransformException:
            return True
        q = tf.rotation
        yaw = atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y**2 + q.z**2))
        for index, distance in enumerate(scan.ranges):
            if not isfinite(distance) or not scan.range_min <= distance <= scan.range_max:
                continue
            angle = scan.angle_min + index * scan.angle_increment + yaw
            x = tf.translation.x + distance * cos(angle)
            y = tf.translation.y + distance * sin(angle)
            if 0 < x < self.robot_radius_m + 0.20 and abs(y) < self.robot_radius_m + 0.08:
                return True
        return False

    def receive_state(self):
        line = self.reader.readline(65537)
        if not line.endswith(b'\n') or len(line) > 65536:
            raise OSError('Missing or oversized coordinator response')
        robot, kind, payload = json.loads(line)
        if robot != self.robot or kind != 'state':
            raise ValueError('Unexpected coordinator response')
        enabled, encoded_goal = json.loads(base64.b64decode(payload, validate=True))
        if not enabled or encoded_goal is None:
            self.cancel_motion()
        elif self.hardware_ready():
            goal = deserialize_message(base64.b64decode(encoded_goal, validate=True), PoseStamped)
            identifier = goal_id(goal)
            if goal.header.frame_id != f'{self.robot}/map':
                raise ValueError('Goal uses the wrong robot map frame')
            if identifier != self.last_goal_id:
                goal.header.frame_id = 'map'
                self.goal_pub.publish(goal)
                self.last_goal_id = identifier
                # Give navigation time to replace the previous waypoint list
                self.allow_motion_after = monotonic() + 0.25
                self.goal_active = True
        self.last_reply = monotonic()


    def receive_map(self, grid):
        if grid.header.frame_id != 'map' or not grid.data:
            return
        packet = encode(self.robot, 'map', serialize_message(grid))
        if len(packet) > MAX_LINE_BYTES:
            self.get_logger().warning('Local map is too large to relay')
            return
        self.map_packet = packet
        self.map_pending = True

    def send_updates(self):
        try:
            if self.connection is None:
                self.connection = socket.create_connection(('127.0.0.1', self.port), timeout=0.25)
                self.map_pending = True
                if self.autonomous:
                    self.reader = self.connection.makefile('rb')
            if self.map_pending and self.map_packet is not None:
                self.connection.sendall(self.map_packet)
                self.map_pending = False

            pose_is_fresh = False
            try:
                pose = self.tf_buffer.lookup_transform('map', 'base_footprint', Time())
                age_ns = self.get_clock().now().nanoseconds - Time.from_msg(pose.header.stamp).nanoseconds
                if age_ns <= 2_000_000_000:
                    pose_is_fresh = True
                    self.connection.sendall(encode(self.robot, 'pose', serialize_message(pose)))
            except TransformException:
                pass

            if self.autonomous:
                while self.statuses:
                    self.connection.sendall(encode(self.robot, 'status', self.statuses[0]))
                    self.statuses.popleft()
                ready = pose_is_fresh and self.hardware_ready()
                self.connection.sendall(encode(self.robot, 'poll', b'1' if ready else b'0'))
                self.receive_state()
        except (OSError, ValueError, TypeError, binascii.Error, RecursionError):
            self.close()

    def close(self):
        if self.reader is not None:
            self.reader.close()
            self.reader = None
        if self.connection is not None:
            self.connection.close()
            self.connection = None
        if self.autonomous:
            self.last_reply = float('-inf')
            if rclpy.ok():
                self.cancel_motion()
                self.motor_pub.publish(Twist())


def spin(node_type, args):
    def stop(*_):
        raise KeyboardInterrupt

    previous_term = signal.signal(signal.SIGTERM, stop)
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    node = None
    try:
        node = node_type()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.close()
            node.destroy_node()
        rclpy.try_shutdown()
        signal.signal(signal.SIGTERM, previous_term)


def main(args=None):
    spin(MapSender, args)
