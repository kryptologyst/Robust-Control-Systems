"""
Project 656: Robust Control Systems - Modernized Implementation

This is the modernized version of the original robust control implementation.
The code has been refactored to use the new package structure with proper
type hints, error handling, and comprehensive evaluation capabilities.

Original Description:
Robust control focuses on designing control systems that can handle uncertainties 
in the system dynamics or disturbances in the environment without sacrificing 
performance. This implementation uses H∞ control method, which aims to minimize 
the worst-case performance of the system, making it robust to uncertainties.

Modernized Features:
- Object-oriented design with proper abstractions
- Type hints and comprehensive documentation
- Safety features and error handling
- Performance evaluation and benchmarking
- Interactive visualization capabilities
- Extensible architecture for different control methods
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, Any
import time

# Import the modernized robust control package
from src.systems import SystemParameters, create_system
from src.controllers import create_controller
from src.simulation import ControlSimulator, SimulationConfig
from src.evaluation import ControlEvaluator
from src.utils import set_random_seed, Timer


def main():
    """Main demonstration of the modernized robust control system."""
    print("🤖 Project 656: Robust Control Systems - Modernized Implementation")
    print("=" * 70)
    
    # Set random seed for reproducibility
    set_random_seed(42)
    
    # 1. Define system parameters (equivalent to original A, B, C matrices)
    print("\n1. Setting up system parameters...")
    params = SystemParameters(
        mass=1.0,      # Equivalent to original system dynamics
        spring=2.0,    # Spring constant (affects A matrix)
        damping=0.5,   # Damping coefficient (affects A matrix)
        dt=0.01        # Time step for simulation
    )
    
    # 2. Create system model (equivalent to original system dynamics)
    print("2. Creating system model...")
    system = create_system("mass_spring_damper", params)
    print(f"   System matrices:")
    print(f"   A = {system.A}")
    print(f"   B = {system.B}")
    print(f"   C = {system.C}")
    
    # 3. Design H∞ controller (equivalent to original h_infinity_control function)
    print("\n3. Designing H∞ controller...")
    controller = create_controller("h_infinity", system, gamma=1.0)
    controller.design()
    print(f"   Controller gain matrix K = {controller.K}")
    
    # 4. Set up simulation (equivalent to original simulation loop)
    print("\n4. Configuring simulation...")
    config = SimulationConfig(
        t_final=10.0,           # Equivalent to original time range
        dt=0.01,                # Equivalent to original time step
        add_disturbance=True,   # Add external disturbance for robustness testing
        disturbance_type="step",
        disturbance_magnitude=0.5,
        disturbance_time=5.0,
        reference_type="step",
        reference_value=1.0,    # Equivalent to original desired_position
        safety_limits={
            'max_velocity': 5.0,
            'max_control': 10.0
        }
    )
    
    # 5. Run simulation (equivalent to original simulation loop)
    print("5. Running simulation...")
    simulator = ControlSimulator(system, controller, config)
    
    with Timer("Simulation execution"):
        results = simulator.run()
    
    print(f"   Simulation completed with {len(results['time'])} time steps")
    
    # 6. Display results (enhanced version of original plotting)
    print("\n6. Performance Results:")
    metrics = results['metrics']
    print(f"   RMSE: {metrics['rmse']:.4f}")
    print(f"   Max Error: {metrics['max_error']:.4f}")
    print(f"   Settling Time: {metrics['settling_time']:.3f} s")
    print(f"   Control Effort: {metrics['control_effort']:.4f}")
    print(f"   Safety Violations: {len(results['safety_violations'])}")
    
    # 7. Plot results (enhanced version of original plotting)
    print("\n7. Generating plots...")
    simulator.plot_results(save_path="assets/modernized_results.png")
    print("   Plot saved to assets/modernized_results.png")
    
    # 8. Compare with original implementation
    print("\n8. Comparing with original implementation...")
    compare_with_original(system, controller, config)
    
    # 9. Demonstrate additional capabilities
    print("\n9. Demonstrating additional capabilities...")
    demonstrate_advanced_features(system)
    
    print("\n✅ Modernized implementation completed successfully!")
    print("\nKey improvements over original:")
    print("  - Object-oriented design with proper abstractions")
    print("  - Type hints and comprehensive documentation")
    print("  - Safety features and error handling")
    print("  - Performance evaluation and benchmarking")
    print("  - Interactive visualization capabilities")
    print("  - Extensible architecture for different control methods")


def compare_with_original(system, controller, config):
    """Compare modernized implementation with original approach."""
    print("   Running comparison with original implementation...")
    
    # Run original-style simulation
    time_original = np.arange(0, config.t_final, config.dt)
    position_history = []
    velocity_history = []
    
    # Reset system to initial state
    system.reset()
    
    for t in time_original:
        # Apply control (equivalent to original apply_control method)
        control = controller.control(system.state, np.array([config.reference_value]))
        system.step(control, config.dt)
        
        position_history.append(system.state[0])
        velocity_history.append(system.state[1])
    
    # Plot comparison
    plt.figure(figsize=(12, 8))
    
    # Plot 1: Position comparison
    plt.subplot(2, 2, 1)
    plt.plot(time_original, position_history, 'b-', label='Modernized', linewidth=2)
    plt.axhline(y=config.reference_value, color='r', linestyle='--', label='Reference')
    plt.title('Position vs Time (Modernized)')
    plt.xlabel('Time (s)')
    plt.ylabel('Position (m)')
    plt.legend()
    plt.grid(True)
    
    # Plot 2: Velocity comparison
    plt.subplot(2, 2, 2)
    plt.plot(time_original, velocity_history, 'g-', label='Modernized', linewidth=2)
    plt.title('Velocity vs Time (Modernized)')
    plt.xlabel('Time (s)')
    plt.ylabel('Velocity (m/s)')
    plt.legend()
    plt.grid(True)
    
    # Plot 3: Phase portrait
    plt.subplot(2, 2, 3)
    plt.plot(position_history, velocity_history, 'b-', linewidth=2)
    plt.plot(position_history[0], velocity_history[0], 'go', markersize=8, label='Start')
    plt.plot(position_history[-1], velocity_history[-1], 'ro', markersize=8, label='End')
    plt.xlabel('Position (m)')
    plt.ylabel('Velocity (m/s)')
    plt.title('Phase Portrait (Modernized)')
    plt.legend()
    plt.grid(True)
    
    # Plot 4: Control input
    plt.subplot(2, 2, 4)
    control_history = []
    system.reset()
    for t in time_original:
        control = controller.control(system.state, np.array([config.reference_value]))
        control_history.append(control[0])
        system.step(control, config.dt)
    
    plt.plot(time_original, control_history, 'm-', linewidth=2)
    plt.title('Control Input (Modernized)')
    plt.xlabel('Time (s)')
    plt.ylabel('Control (N)')
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('assets/comparison_with_original.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("   Comparison plot saved to assets/comparison_with_original.png")


def demonstrate_advanced_features(system):
    """Demonstrate advanced features not available in original implementation."""
    print("   Demonstrating advanced features...")
    
    # Test multiple controllers
    controllers = {
        "H∞ Control": create_controller("h_infinity", system, gamma=1.0),
        "Robust PID": create_controller("robust_pid", system, kp=2.0, ki=0.5, kd=0.1),
        "Disturbance Observer": create_controller("disturbance_observer", system, observer_gain=15.0)
    }
    
    # Run evaluation
    evaluator = ControlEvaluator(system)
    config = SimulationConfig(t_final=5.0, dt=0.01, add_disturbance=True)
    
    for name, controller in controllers.items():
        print(f"     Testing {name}...")
        evaluator.evaluate_controller(controller, config)
    
    # Create leaderboard
    leaderboard = evaluator.create_leaderboard()
    print("\n   Performance Leaderboard:")
    print(leaderboard[['Controller', 'Overall_Score', 'rmse', 'settling_time']].to_string(index=False))
    
    # Generate report
    report = evaluator.generate_report()
    print(f"\n   Evaluation Report:\n{report}")
    
    # Save comparison plot
    evaluator.plot_comparison(save_path="assets/advanced_features_comparison.png")
    print("   Advanced features comparison saved to assets/advanced_features_comparison.png")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️ Demo interrupted by user")
    except Exception as e:
        print(f"\n\n❌ Demo failed with error: {e}")
        import traceback
        traceback.print_exc()
