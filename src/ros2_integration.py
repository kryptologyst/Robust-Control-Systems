"""Robust Control Systems - ROS 2 Integration.

This module provides ROS 2 integration for the robust control systems package.
"""

from __future__ import annotations

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from geometry_msgs.msg import Twist, PoseStamped
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64, Bool
from nav_msgs.msg import Path
import numpy as np
from typing import Optional, Dict, Any

from ..systems import SystemParameters, create_system
from ..controllers import create_controller
from ..simulation import ControlSimulator, SimulationConfig
from ..utils import set_random_seed


class RobustControlNode(Node):
    """ROS 2 node for robust control systems."""
    
    def __init__(self, system_type: str = "mass_spring_damper", controller_type: str = "h_infinity"):
        """Initialize ROS 2 node.
        
        Args:
            system_type: Type of system to control
            controller_type: Type of controller to use
        """
        super().__init__('robust_control_node')
        
        # Set random seed
        set_random_seed(42)
        
        # Create system and controller
        self.params = SystemParameters()
        self.system = create_system(system_type, self.params)
        self.controller = create_controller(controller_type, self.system)
        self.controller.design()
        
        # ROS 2 setup
        self.setup_qos()
        self.setup_publishers()
        self.setup_subscribers()
        self.setup_timers()
        
        # State variables
        self.current_state = np.zeros(self.system.state_dim)
        self.reference = np.zeros(self.system.control_dim)
        self.emergency_stop = False
        self.simulation_mode = True  # Start in simulation mode
        
        self.get_logger().info(f"Robust Control Node initialized with {system_type} system and {controller_type} controller")
    
    def setup_qos(self):
        """Setup QoS profiles."""
        self.qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
            depth=10
        )
    
    def setup_publishers(self):
        """Setup ROS 2 publishers."""
        # Control output
        self.control_pub = self.create_publisher(
            Float64,
            'control_output',
            self.qos_profile
        )
        
        # System state
        self.state_pub = self.create_publisher(
            JointState,
            'system_state',
            self.qos_profile
        )
        
        # Performance metrics
        self.metrics_pub = self.create_publisher(
            Float64,
            'performance_metrics',
            self.qos_profile
        )
        
        # Safety status
        self.safety_pub = self.create_publisher(
            Bool,
            'safety_status',
            self.qos_profile
        )
    
    def setup_subscribers(self):
        """Setup ROS 2 subscribers."""
        # Reference input
        self.reference_sub = self.create_subscription(
            Float64,
            'reference_input',
            self.reference_callback,
            self.qos_profile
        )
        
        # Emergency stop
        self.emergency_sub = self.create_subscription(
            Bool,
            'emergency_stop',
            self.emergency_callback,
            self.qos_profile
        )
        
        # System state feedback
        self.state_feedback_sub = self.create_subscription(
            JointState,
            'state_feedback',
            self.state_feedback_callback,
            self.qos_profile
        )
    
    def setup_timers(self):
        """Setup ROS 2 timers."""
        # Main control loop (100 Hz)
        self.control_timer = self.create_timer(0.01, self.control_callback)
        
        # State publishing (50 Hz)
        self.state_timer = self.create_timer(0.02, self.state_callback)
        
        # Safety monitoring (10 Hz)
        self.safety_timer = self.create_timer(0.1, self.safety_callback)
    
    def reference_callback(self, msg: Float64):
        """Handle reference input."""
        self.reference[0] = msg.data
        self.get_logger().debug(f"Reference updated: {msg.data}")
    
    def emergency_callback(self, msg: Bool):
        """Handle emergency stop."""
        self.emergency_stop = msg.data
        if self.emergency_stop:
            self.get_logger().warn("Emergency stop activated!")
        else:
            self.get_logger().info("Emergency stop deactivated")
    
    def state_feedback_callback(self, msg: JointState):
        """Handle state feedback from sensors."""
        if len(msg.position) >= self.system.state_dim:
            self.current_state[:len(msg.position)] = msg.position[:self.system.state_dim]
        if len(msg.velocity) >= self.system.state_dim:
            self.current_state[len(msg.position):] = msg.velocity[:self.system.state_dim]
    
    def control_callback(self):
        """Main control loop."""
        if self.emergency_stop:
            # Send zero control
            control_msg = Float64()
            control_msg.data = 0.0
            self.control_pub.publish(control_msg)
            return
        
        try:
            # Compute control input
            control = self.controller.control(self.current_state, self.reference)
            
            # Apply safety limits
            control = self.apply_safety_limits(control)
            
            # Publish control output
            control_msg = Float64()
            control_msg.data = float(control[0])
            self.control_pub.publish(control_msg)
            
            # Update system state (in simulation mode)
            if self.simulation_mode:
                self.current_state = self.system.step(control, self.params.dt)
            
        except Exception as e:
            self.get_logger().error(f"Control computation failed: {e}")
            # Send zero control on error
            control_msg = Float64()
            control_msg.data = 0.0
            self.control_pub.publish(control_msg)
    
    def state_callback(self):
        """Publish system state."""
        state_msg = JointState()
        state_msg.header.stamp = self.get_clock().now().to_msg()
        state_msg.header.frame_id = "base_link"
        
        # Position and velocity
        state_msg.position = [float(self.current_state[0])]  # Position
        state_msg.velocity = [float(self.current_state[1])]  # Velocity
        
        self.state_pub.publish(state_msg)
    
    def safety_callback(self):
        """Monitor safety constraints."""
        safety_violation = False
        
        # Check velocity limits
        if abs(self.current_state[1]) > 5.0:  # Max velocity
            safety_violation = True
            self.get_logger().warn(f"Velocity limit exceeded: {self.current_state[1]}")
        
        # Check position limits
        if abs(self.current_state[0]) > 10.0:  # Max position
            safety_violation = True
            self.get_logger().warn(f"Position limit exceeded: {self.current_state[0]}")
        
        # Publish safety status
        safety_msg = Bool()
        safety_msg.data = not safety_violation
        self.safety_pub.publish(safety_msg)
    
    def apply_safety_limits(self, control: np.ndarray) -> np.ndarray:
        """Apply safety limits to control input."""
        # Limit control effort
        max_control = 10.0
        control = np.clip(control, -max_control, max_control)
        
        return control
    
    def run_simulation(self, duration: float = 10.0):
        """Run simulation mode."""
        self.get_logger().info(f"Starting simulation for {duration} seconds")
        
        config = SimulationConfig(
            t_final=duration,
            dt=self.params.dt,
            add_disturbance=True,
            disturbance_magnitude=0.5,
            reference_value=1.0
        )
        
        simulator = ControlSimulator(self.system, self.controller, config)
        results = simulator.run()
        
        self.get_logger().info("Simulation completed")
        return results


def main():
    """Main function for ROS 2 node."""
    rclpy.init()
    
    try:
        # Create node
        node = RobustControlNode(
            system_type="mass_spring_damper",
            controller_type="h_infinity"
        )
        
        # Run node
        rclpy.spin(node)
        
    except KeyboardInterrupt:
        print("Node interrupted by user")
    except Exception as e:
        print(f"Node failed: {e}")
    finally:
        rclpy.shutdown()


if __name__ == "__main__":
    main()
