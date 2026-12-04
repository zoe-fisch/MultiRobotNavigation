"""ROS 2 node for processing robot sensor readings."""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Range
from std_msgs.msg import Bool
import math 

class SensorProcessor(Node):
    def __init__(self):
        super().__init__('sensor_processor')

        # Declare sensor topic parameters.
        self.sensor_topic = self.declare_parameter("sensor_topic", "/robot/sensor").get_parameter_value().string_value
        #Create sensor subscriber.
        self.sensor_sub = self.create_subscription(Range, self.sensor_topic, self.receive_sensor_data, 10)
        #Create obstacle detection publisher.
        self.obstacle_pub = self.create_publisher(Bool, "/robot/obstacle_detected", 10) 
        #Initialize sensor filtering parameters.
        self.sensor_filtering_params = self.declare_parameter("sensor_filtering_params", [0.1, 0.9]).get_parameter_value().double_array_value
        #Initialize validate reading paramters
        
    def receive_sensor_data(self, msg: Range) -> None:
        """Receive raw distance measurements."""
        #Extract sensor measurement.
        distance = msg.range
        # Validate measurement.
        if self.validate_reading(msg):
            # Filter measurement.
            filtered_distance = self.filter_reading(distance)
            # Detect obstacle.
            obstacle_detected = self.detect_obstacle(filtered_distance)
            # Publish obstacle status.
            self.publish_obstacle_status(obstacle_detected)
        # Pass measurement to filtering function.

    def filter_reading(self, distance: float) -> float:
        """Filter invalid or noisy sensor readings."""
        #intilizae filtered distance variable
        alpha = self.sensor_filtering_params[0]
        new_distance = distance   # Weight for new measurement
       
        # Implement filtering.
        if hasattr(self, 'previous_distance'):
            previous = self.previous_distance  # Previous filtered value
            filtered = alpha *(new_distance) + (1 - alpha)*(previous)
       
        if not hasattr(self, 'previous_distance'):
            filtered = distance
            
        self.previous_distance = filtered 
        return filtered 
        
    def detect_obstacle(self, distance: float) -> bool:
        """Determine whether an obstacle is within safety distance."""
        #Compare distance with configurable threshold.
        threshold = 0.5 
        return distance < threshold
    
    def publish_obstacle_status(self, detected: bool) -> None:
        """Publish obstacle detection status."""
        # Publish Bool message.
        self.obstacle_pub.publish(Bool(data=detected))

    def validate_reading(self, msg: Range) -> bool: 
        
        return math.isfinite(msg.range) and msg.range >= msg.min_range and msg.range <= msg.max_range
    
     
        
def main(args=None):
    rclpy.init(args=args)
    node = SensorProcessor()

    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
