"""Handle communication and status sharing between robots."""

from enum import Enum
from typing import List
import json
import rclpy
from rclpy.node import Node
from std_msgs.msg import String


class GoalStatus(str, Enum):
    REACHED = 'reached'
    BLOCKED = 'blocked'
    CANCELED = 'canceled'


class RobotCommunication(Node):
    def __init__(self):
        super().__init__('robot_communication')
        param = self.declare_parameter('active_robots', ['robot1', 'robot2'])
        self.active_robots = param.value
        self.started_at = self.get_clock().now().to_msg()
        self.broadcast_timestamps = {}
        self.robot_status = {}
        self.pubs_status = {}
        self.subs_status = {}
        for robot_id in self.active_robots:
            topic = f'/{robot_id}/goal_status'
            self.subs_status[robot_id] = self.create_subscription(
                String, topic, self.get_status, 10
            )
            self.pubs_status[robot_id] = self.create_publisher(String, topic, 10)

    def publish_status(self, robot_id: str, status: dict) -> None:
        """Publish a robot's current status."""
        publisher = self.pubs_status.get(robot_id)
        if publisher is None:
            return

        msg = String()
        msg.data = json.dumps({**status, 'robot_id': robot_id})
        publisher.publish(msg)

    def get_status(self, msg: String) -> None:
        """Receive another robot's status."""
        status = self._parse_status(msg.data)
        if status is None:
            return
        robot_id = status['robot_id']
        if robot_id not in self.active_robots:
            return
        self.robot_status[robot_id] = status
        self.record_timestamp(robot_id)

    def validate_message(self, message: str) -> bool:
        """Validate incoming communication data."""
        return self._parse_status(message) is not None

    @staticmethod
    def _parse_status(message: str):
        try:
            data = json.loads(message)
        except json.JSONDecodeError:
            return None

        if not isinstance(data, dict):
            return None

        robot_id = data.get('robot_id')
        goal_id = data.get('goal_id')
        if not isinstance(robot_id, str) or not robot_id.strip():
            return None
        if not isinstance(goal_id, str) or not goal_id.strip():
            return None
        if data.get('status') not in (
            GoalStatus.REACHED, GoalStatus.BLOCKED, GoalStatus.CANCELED
        ):
            return None

        return data

    def record_timestamp(self, robot_id: str) -> None:
        """Record the latest communication time."""
        #Store timestamp.
        recorded_time = self.get_clock().now().to_msg()
        self.broadcast_timestamps[robot_id] = recorded_time

    def calculate_latency(self, sent_time) -> float:
        """Calculate communication delay."""
        #Compare current and sent timestamps.
        passed_time = self.get_clock().now().to_msg()
        delay = (passed_time.sec - sent_time.sec) + (passed_time.nanosec - sent_time.nanosec) * 1e-9
        return delay

    def detect_connection_loss(self, timeout: float) -> List[str]:
        """Report goal-status inactivity, measured from startup or the last message.

        Goal status is event-driven. Detecting a disconnect requires a heartbeat
        or another periodic signal.
        """
        now = self.get_clock().now().nanoseconds
        inactive_robots = []
        for robot_id in self.active_robots:
            last_time = self.broadcast_timestamps.get(robot_id, self.started_at)
            last_seen_ns = last_time.sec * 1_000_000_000 + last_time.nanosec
            if (now - last_seen_ns) * 1e-9 > timeout:
                inactive_robots.append(robot_id)
        return inactive_robots

def main(args=None):
    rclpy.init(args=args)
    node = RobotCommunication()

    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
