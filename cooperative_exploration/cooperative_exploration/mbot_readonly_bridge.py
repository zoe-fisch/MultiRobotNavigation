"""Relay MBot maps and poses over a loopback TCP connection carried by SSH."""

import base64
import binascii
import json
import socket
from socketserver import StreamRequestHandler, ThreadingTCPServer
from threading import Lock, Thread

import rclpy
from geometry_msgs.msg import PoseStamped, TransformStamped
from nav_msgs.msg import OccupancyGrid
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.serialization import deserialize_message, serialize_message
from rclpy.time import Time
from tf2_ros import Buffer, TransformBroadcaster, TransformException, TransformListener


ROBOT_IDS = ('robot1', 'robot2')
MESSAGE_TYPES = {'map': OccupancyGrid, 'pose': TransformStamped}
MAX_LINE_BYTES = 16 * 1024 * 1024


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
                if robot not in ROBOT_IDS or kind not in MESSAGE_TYPES or not isinstance(encoded, str):
                    return
                payload = base64.b64decode(encoded, validate=True)
                with self.server.pending_lock:
                    self.server.pending[(robot, kind)] = payload
        except (OSError, ValueError, TypeError, binascii.Error, RecursionError):
            return


class MapRelayServer(ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, port):
        self.pending_lock = Lock()
        self.pending = {}
        super().__init__(('127.0.0.1', port), MapRelayHandler)

    def take_updates(self):
        with self.pending_lock:
            updates, self.pending = self.pending, {}
        return updates


class MapReceiver(Node):
    def __init__(self):
        super().__init__('mbot_map_receiver')
        port = self.declare_parameter('port', 18432).value
        self.server = MapRelayServer(port)
        self.server_thread = Thread(target=self.server.serve_forever, daemon=True)
        self.server_thread.start()

        map_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.map_publishers = {
            robot: self.create_publisher(OccupancyGrid, f'/{robot}/map', map_qos) for robot in ROBOT_IDS
        }
        self.pose_publishers = {
            robot: self.create_publisher(PoseStamped, f'/{robot}/pose', 10) for robot in ROBOT_IDS
        }
        self.tf = TransformBroadcaster(self)
        self.timer = self.create_timer(0.05, self.publish_updates)

    def publish_updates(self):
        for (robot, kind), payload in self.server.take_updates().items():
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
        self.map_packet = None
        self.map_pending = False

        map_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.subscription = self.create_subscription(OccupancyGrid, '/map', self.receive_map, map_qos)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.timer = self.create_timer(0.25, self.send_updates)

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
            if self.map_pending and self.map_packet is not None:
                self.connection.sendall(self.map_packet)
                self.map_pending = False

            try:
                pose = self.tf_buffer.lookup_transform('map', 'base_footprint', Time())
            except TransformException:
                return
            age_ns = self.get_clock().now().nanoseconds - Time.from_msg(pose.header.stamp).nanoseconds
            if age_ns > 2_000_000_000:
                return
            self.connection.sendall(encode(self.robot, 'pose', serialize_message(pose)))
        except OSError:
            self.close()

    def close(self):
        if self.connection is not None:
            self.connection.close()
            self.connection = None


def spin(node_type, args):
    rclpy.init(args=args)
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


def main(args=None):
    spin(MapSender, args)
