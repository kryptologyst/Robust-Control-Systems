"""Robust Control Systems - Disturbance Rejection Example.

This script demonstrates robust control with disturbance rejection
using H∞ control and disturbance observers.
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, Any
import time

from src.systems import SystemParameters, create_system
from src.controllers import create_controller
from src.simulation import ControlSimulator, SimulationConfig
from src.evaluation import ControlEvaluator
from src.utils import set_random_seed, Timer


def main():
    """Demonstrate disturbance rejection capabilities."""
    print("🛡️ Robust Control Systems - Disturbance Rejection Demo")
    print("=" * 60)
    
    # Set random seed for reproducibility
    set_random_seed(42)
    
    # Create system with uncertain parameters
    print("\n1. Setting up system with parameter uncertainty...")
    params = SystemParameters(
        mass=1.0,      # Nominal mass
        spring=2.0,    # Nominal spring constant
        damping=0.5,   # Nominal damping
        dt=0.01
    )
    system = create_system("mass_spring_damper", params)
    
    # Test different disturbance scenarios
    scenarios = {
        "No Disturbance": SimulationConfig(
            t_final=10.0,
            dt=0.01,
            add_disturbance=False,
            reference_type="step",
            reference_value=1.0
        ),
        "Step Disturbance": SimulationConfig(
            t_final=10.0,
            dt=0.01,
            add_disturbance=True,
            disturbance_type="step",
            disturbance_magnitude=0.5,
            disturbance_time=5.0,
            reference_type="step",
            reference_value=1.0
        ),
        "Sinusoidal Disturbance": SimulationConfig(
            t_final=10.0,
            dt=0.01,
            add_disturbance=True,
            disturbance_type="sinusoid",
            disturbance_magnitude=0.3,
            reference_type="step",
            reference_value=1.0
        ),
        "Random Disturbance": SimulationConfig(
            t_final=10.0,
            dt=0.01,
            add_disturbance=True,
            disturbance_type="random",
            disturbance_magnitude=0.4,
            reference_type="step",
            reference_value=1.0
        )
    }
    
    # Test different controllers
    controllers = {
        "H∞ Control": create_controller("h_infinity", system, gamma=1.0),
        "Robust PID": create_controller("robust_pid", system, kp=2.0, ki=0.5, kd=0.1),
        "Disturbance Observer": create_controller("disturbance_observer", system, observer_gain=15.0)
    }
    
    # Run comprehensive evaluation
    print("\n2. Running disturbance rejection evaluation...")
    evaluator = ControlEvaluator(system)
    
    all_results = {}
    
    for scenario_name, scenario_config in scenarios.items():
        print(f"\n   Testing scenario: {scenario_name}")
        scenario_results = {}
        
        for controller_name, controller in controllers.items():
            print(f"     Evaluating {controller_name}...")
            
            with Timer(f"      {controller_name} evaluation"):
                metrics = evaluator.evaluate_controller(controller, scenario_config)
                scenario_results[controller_name] = metrics.to_dict()
        
        all_results[scenario_name] = scenario_results
    
    # Display results
    print("\n3. Disturbance Rejection Results:")
    print("=" * 40)
    
    for scenario_name, scenario_results in all_results.items():
        print(f"\n{scenario_name}:")
        print("-" * len(scenario_name))
        
        for controller_name, metrics in scenario_results.items():
            print(f"  {controller_name}:")
            print(f"    RMSE: {metrics['rmse']:.4f}")
            print(f"    Settling Time: {metrics['settling_time']:.3f} s")
            print(f"    Disturbance Rejection: {metrics['disturbance_rejection']:.3f}")
            print(f"    Safety Violations: {metrics['safety_violations']}")
    
    # Find best controller for each scenario
    print("\n4. Best Controller Analysis:")
    print("=" * 30)
    
    for scenario_name, scenario_results in all_results.items():
        best_controller = min(
            scenario_results.items(),
            key=lambda x: x[1]['rmse']  # Best RMSE
        )
        print(f"{scenario_name}: {best_controller[0]} (RMSE: {best_controller[1]['rmse']:.4f})")
    
    # Plot comparison
    print("\n5. Generating comparison plots...")
    plot_disturbance_rejection_comparison(all_results)
    
    # Test robustness to parameter variations
    print("\n6. Testing robustness to parameter variations...")
    test_parameter_robustness(system)
    
    print("\n✅ Disturbance rejection demo completed!")


def plot_disturbance_rejection_comparison(results: Dict[str, Dict[str, Dict[str, float]]]) -> None:
    """Plot disturbance rejection comparison."""
    scenarios = list(results.keys())
    controllers = list(next(iter(results.values())).keys())
    
    # Create subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Plot 1: RMSE comparison
    rmse_data = []
    for scenario in scenarios:
        rmse_values = [results[scenario][controller]['rmse'] for controller in controllers]
        rmse_data.append(rmse_values)
    
    rmse_data = np.array(rmse_data)
    x = np.arange(len(scenarios))
    width = 0.25
    
    for i, controller in enumerate(controllers):
        axes[0, 0].bar(x + i*width, rmse_data[:, i], width, label=controller)
    
    axes[0, 0].set_xlabel('Disturbance Scenario')
    axes[0, 0].set_ylabel('RMSE')
    axes[0, 0].set_title('Tracking Error Comparison')
    axes[0, 0].set_xticks(x + width)
    axes[0, 0].set_xticklabels(scenarios, rotation=45)
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot 2: Disturbance rejection capability
    rejection_data = []
    for scenario in scenarios:
        rejection_values = [results[scenario][controller]['disturbance_rejection'] for controller in controllers]
        rejection_data.append(rejection_values)
    
    rejection_data = np.array(rejection_data)
    
    for i, controller in enumerate(controllers):
        axes[0, 1].bar(x + i*width, rejection_data[:, i], width, label=controller)
    
    axes[0, 1].set_xlabel('Disturbance Scenario')
    axes[0, 1].set_ylabel('Disturbance Rejection Ratio')
    axes[0, 1].set_title('Disturbance Rejection Capability')
    axes[0, 1].set_xticks(x + width)
    axes[0, 1].set_xticklabels(scenarios, rotation=45)
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot 3: Settling time comparison
    settling_data = []
    for scenario in scenarios:
        settling_values = [results[scenario][controller]['settling_time'] for controller in controllers]
        settling_data.append(settling_values)
    
    settling_data = np.array(settling_data)
    
    for i, controller in enumerate(controllers):
        axes[1, 0].bar(x + i*width, settling_data[:, i], width, label=controller)
    
    axes[1, 0].set_xlabel('Disturbance Scenario')
    axes[1, 0].set_ylabel('Settling Time (s)')
    axes[1, 0].set_title('Response Speed Comparison')
    axes[1, 0].set_xticks(x + width)
    axes[1, 0].set_xticklabels(scenarios, rotation=45)
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Plot 4: Safety violations
    safety_data = []
    for scenario in scenarios:
        safety_values = [results[scenario][controller]['safety_violations'] for controller in controllers]
        safety_data.append(safety_values)
    
    safety_data = np.array(safety_data)
    
    for i, controller in enumerate(controllers):
        axes[1, 1].bar(x + i*width, safety_data[:, i], width, label=controller)
    
    axes[1, 1].set_xlabel('Disturbance Scenario')
    axes[1, 1].set_ylabel('Safety Violations')
    axes[1, 1].set_title('Safety Performance')
    axes[1, 1].set_xticks(x + width)
    axes[1, 1].set_xticklabels(scenarios, rotation=45)
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('assets/disturbance_rejection_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()


def test_parameter_robustness(system) -> None:
    """Test robustness to parameter variations."""
    print("   Testing parameter robustness...")
    
    # Parameter variations
    mass_variations = [0.8, 1.0, 1.2]  # ±20% variation
    spring_variations = [1.6, 2.0, 2.4]  # ±20% variation
    damping_variations = [0.3, 0.5, 0.7]  # ±40% variation
    
    # Create H∞ controller for nominal system
    nominal_controller = create_controller("h_infinity", system, gamma=1.0)
    
    # Test configuration
    config = SimulationConfig(
        t_final=5.0,
        dt=0.01,
        add_disturbance=True,
        disturbance_magnitude=0.5,
        reference_value=1.0
    )
    
    robustness_results = []
    
    for mass in mass_variations:
        for spring in spring_variations:
            for damping in damping_variations:
                # Create system with varied parameters
                varied_params = SystemParameters(
                    mass=mass,
                    spring=spring,
                    damping=damping,
                    dt=0.01
                )
                varied_system = create_system("mass_spring_damper", varied_params)
                
                # Run simulation with nominal controller
                simulator = ControlSimulator(varied_system, nominal_controller, config)
                results = simulator.run()
                
                robustness_results.append({
                    'mass': mass,
                    'spring': spring,
                    'damping': damping,
                    'rmse': results['metrics']['rmse'],
                    'settling_time': results['metrics']['settling_time'],
                    'safety_violations': len(results['safety_violations'])
                })
    
    # Analyze robustness
    rmse_values = [r['rmse'] for r in robustness_results]
    settling_times = [r['settling_time'] for r in robustness_results]
    safety_violations = [r['safety_violations'] for r in robustness_results]
    
    print(f"     RMSE - Mean: {np.mean(rmse_values):.4f}, Std: {np.std(rmse_values):.4f}")
    print(f"     Settling Time - Mean: {np.mean(settling_times):.3f}s, Std: {np.std(settling_times):.3f}s")
    print(f"     Safety Violations - Max: {max(safety_violations)}, Total: {sum(safety_violations)}")
    
    # Find worst case
    worst_case = max(robustness_results, key=lambda x: x['rmse'])
    print(f"     Worst Case: Mass={worst_case['mass']}, Spring={worst_case['spring']}, "
          f"Damping={worst_case['damping']}, RMSE={worst_case['rmse']:.4f}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️ Demo interrupted by user")
    except Exception as e:
        print(f"\n\n❌ Demo failed with error: {e}")
        import traceback
        traceback.print_exc()
