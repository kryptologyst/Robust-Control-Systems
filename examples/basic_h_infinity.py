"""Modernized Robust Control Systems - Main Example.

This script demonstrates the modernized robust control implementation
with proper structure, type hints, and comprehensive evaluation.
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, Any
import time

from src.systems import SystemParameters, create_system
from src.controllers import create_controller
from src.simulation import ControlSimulator, SimulationConfig
from src.evaluation import ControlEvaluator


def main():
    """Main demonstration of robust control systems."""
    print("🤖 Robust Control Systems Demo")
    print("=" * 50)
    
    # Set random seed for reproducibility
    np.random.seed(42)
    
    # 1. Define system parameters
    print("\n1. Setting up system parameters...")
    params = SystemParameters(
        mass=1.0,
        spring=2.0,
        damping=0.5,
        dt=0.01
    )
    
    # 2. Create system model
    print("2. Creating system model...")
    system = create_system("mass_spring_damper", params)
    print(f"   System type: {type(system).__name__}")
    print(f"   State dimension: {system.state_dim}")
    print(f"   Control dimension: {system.control_dim}")
    
    # 3. Create H∞ controller
    print("\n3. Designing H∞ controller...")
    controller = create_controller("h_infinity", system, gamma=1.0)
    controller.design()
    print(f"   Controller type: {type(controller).__name__}")
    print(f"   Controller initialized: {controller.is_initialized}")
    
    # 4. Set up simulation
    print("\n4. Configuring simulation...")
    config = SimulationConfig(
        t_final=10.0,
        dt=0.01,
        add_disturbance=True,
        disturbance_type="step",
        disturbance_magnitude=0.5,
        disturbance_time=5.0,
        reference_type="step",
        reference_value=1.0,
        safety_limits={
            'max_velocity': 5.0,
            'max_control': 10.0
        }
    )
    
    # 5. Run simulation
    print("5. Running simulation...")
    simulator = ControlSimulator(system, controller, config)
    
    start_time = time.time()
    results = simulator.run()
    simulation_time = time.time() - start_time
    
    print(f"   Simulation completed in {simulation_time:.3f} seconds")
    print(f"   Simulation time: {config.t_final} seconds")
    print(f"   Time steps: {len(results['time'])}")
    
    # 6. Display performance metrics
    print("\n6. Performance Metrics:")
    metrics = results['metrics']
    print(f"   RMSE: {metrics['rmse']:.4f}")
    print(f"   Max Error: {metrics['max_error']:.4f}")
    print(f"   Settling Time: {metrics['settling_time']:.3f} s")
    print(f"   Control Effort: {metrics['control_effort']:.4f}")
    print(f"   Max Control: {metrics['max_control']:.4f}")
    
    # 7. Safety information
    safety_violations = results['safety_violations']
    emergency_stop = results['emergency_stop']
    
    print(f"\n7. Safety Status:")
    print(f"   Safety violations: {len(safety_violations)}")
    print(f"   Emergency stop: {'Yes' if emergency_stop else 'No'}")
    
    if safety_violations:
        print("   Violations:")
        for violation in safety_violations:
            print(f"     - {violation}")
    
    # 8. Plot results
    print("\n8. Generating plots...")
    simulator.plot_results(save_path="assets/simulation_results.png")
    print("   Plot saved to assets/simulation_results.png")
    
    # 9. Benchmark multiple controllers
    print("\n9. Running controller benchmark...")
    benchmark_controllers(system, config)
    
    print("\n✅ Demo completed successfully!")


def benchmark_controllers(system, config: SimulationConfig):
    """Benchmark multiple controllers."""
    print("   Testing multiple controllers...")
    
    # Create different controllers
    controllers = {
        "H∞ Control": create_controller("h_infinity", system, gamma=1.0),
        "Robust PID": create_controller("robust_pid", system, kp=1.0, ki=0.1, kd=0.01),
        "Disturbance Observer": create_controller("disturbance_observer", system, observer_gain=10.0)
    }
    
    # Run evaluation
    evaluator = ControlEvaluator(system)
    
    for name, controller in controllers.items():
        print(f"     Evaluating {name}...")
        evaluator.evaluate_controller(controller, config)
    
    # Create leaderboard
    leaderboard = evaluator.create_leaderboard()
    print("\n   Performance Leaderboard:")
    print(leaderboard[['Controller', 'Overall_Score', 'rmse', 'settling_time', 'stability_margin']].to_string(index=False))
    
    # Generate report
    report = evaluator.generate_report()
    print(f"\n   Evaluation Report:\n{report}")
    
    # Save comparison plot
    evaluator.plot_comparison(save_path="assets/controller_comparison.png")
    print("   Comparison plot saved to assets/controller_comparison.png")


def demonstrate_robustness():
    """Demonstrate robustness under different conditions."""
    print("\n🔬 Robustness Analysis")
    print("=" * 30)
    
    # Create system
    params = SystemParameters(mass=1.0, spring=2.0, damping=0.5)
    system = create_system("mass_spring_damper", params)
    
    # Test scenarios
    scenarios = {
        "Nominal": SimulationConfig(add_disturbance=False, add_noise=False),
        "With Disturbance": SimulationConfig(add_disturbance=True, disturbance_magnitude=0.5),
        "With Noise": SimulationConfig(add_noise=True, noise_level=0.01),
        "High Uncertainty": SimulationConfig(
            add_disturbance=True, 
            disturbance_magnitude=1.0,
            add_noise=True, 
            noise_level=0.05
        )
    }
    
    # Create H∞ controller
    controller = create_controller("h_infinity", system, gamma=1.0)
    
    print("Testing H∞ controller under different conditions:")
    
    for scenario_name, scenario_config in scenarios.items():
        simulator = ControlSimulator(system, controller, scenario_config)
        results = simulator.run()
        
        metrics = results['metrics']
        print(f"\n{scenario_name}:")
        print(f"  RMSE: {metrics['rmse']:.4f}")
        print(f"  Settling Time: {metrics['settling_time']:.3f} s")
        print(f"  Safety Violations: {len(results['safety_violations'])}")


if __name__ == "__main__":
    try:
        main()
        demonstrate_robustness()
    except KeyboardInterrupt:
        print("\n\n⚠️ Demo interrupted by user")
    except Exception as e:
        print(f"\n\n❌ Demo failed with error: {e}")
        import traceback
        traceback.print_exc()
