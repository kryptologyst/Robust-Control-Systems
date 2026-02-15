"""Robust Control Systems - Main Entry Point.

This module provides the main entry point for the robust control systems package.
"""

from __future__ import annotations

import sys
import argparse
from pathlib import Path

from src.systems import SystemParameters, create_system
from src.controllers import create_controller
from src.simulation import ControlSimulator, SimulationConfig
from src.evaluation import ControlEvaluator
from src.utils import set_random_seed, Timer


def main():
    """Main entry point for the robust control systems package."""
    parser = argparse.ArgumentParser(
        description="Robust Control Systems for Robotics",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m src.main --demo                    # Run basic demo
  python -m src.main --benchmark               # Run controller benchmark
  python -m src.main --system two_link_arm     # Use two-link arm system
  python -m src.main --controller robust_pid   # Use robust PID controller
  python -m src.main --interactive             # Launch interactive demo
        """
    )
    
    # System options
    parser.add_argument(
        '--system', 
        choices=['mass_spring_damper', 'two_link_arm'],
        default='mass_spring_damper',
        help='System type to control'
    )
    
    # Controller options
    parser.add_argument(
        '--controller',
        choices=['h_infinity', 'robust_pid', 'disturbance_observer', 'mu_synthesis'],
        default='h_infinity',
        help='Controller type to use'
    )
    
    # Simulation options
    parser.add_argument(
        '--t-final',
        type=float,
        default=10.0,
        help='Simulation final time (seconds)'
    )
    
    parser.add_argument(
        '--dt',
        type=float,
        default=0.01,
        help='Simulation time step (seconds)'
    )
    
    parser.add_argument(
        '--reference',
        type=float,
        default=1.0,
        help='Reference value'
    )
    
    # Disturbance options
    parser.add_argument(
        '--disturbance',
        action='store_true',
        help='Add external disturbance'
    )
    
    parser.add_argument(
        '--disturbance-magnitude',
        type=float,
        default=0.5,
        help='Disturbance magnitude'
    )
    
    # Demo options
    parser.add_argument(
        '--demo',
        action='store_true',
        help='Run basic demonstration'
    )
    
    parser.add_argument(
        '--benchmark',
        action='store_true',
        help='Run controller benchmark'
    )
    
    parser.add_argument(
        '--interactive',
        action='store_true',
        help='Launch interactive Streamlit demo'
    )
    
    # Output options
    parser.add_argument(
        '--save-results',
        action='store_true',
        help='Save simulation results'
    )
    
    parser.add_argument(
        '--output-dir',
        type=str,
        default='assets',
        help='Output directory for results'
    )
    
    # Random seed
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed for reproducibility'
    )
    
    args = parser.parse_args()
    
    # Set random seed
    set_random_seed(args.seed)
    
    # Create output directory
    Path(args.output_dir).mkdir(exist_ok=True)
    
    try:
        if args.interactive:
            launch_interactive_demo()
        elif args.benchmark:
            run_benchmark(args)
        elif args.demo:
            run_demo(args)
        else:
            run_single_simulation(args)
            
    except KeyboardInterrupt:
        print("\n⚠️ Operation interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Error: {e}")
        sys.exit(1)


def run_single_simulation(args):
    """Run a single simulation."""
    print("🤖 Robust Control Systems - Single Simulation")
    print("=" * 50)
    
    with Timer("Simulation Setup"):
        # Create system
        params = SystemParameters(dt=args.dt)
        system = create_system(args.system, params)
        print(f"System: {type(system).__name__}")
        
        # Create controller
        controller = create_controller(args.controller, system)
        print(f"Controller: {type(controller).__name__}")
        
        # Create simulation configuration
        config = SimulationConfig(
            t_final=args.t_final,
            dt=args.dt,
            add_disturbance=args.disturbance,
            disturbance_magnitude=args.disturbance_magnitude,
            reference_value=args.reference
        )
    
    with Timer("Simulation Run"):
        # Run simulation
        simulator = ControlSimulator(system, controller, config)
        results = simulator.run()
    
    # Display results
    print("\n📊 Results:")
    metrics = results['metrics']
    print(f"  RMSE: {metrics['rmse']:.4f}")
    print(f"  Settling Time: {metrics['settling_time']:.3f} s")
    print(f"  Control Effort: {metrics['control_effort']:.4f}")
    print(f"  Safety Violations: {len(results['safety_violations'])}")
    
    # Save results if requested
    if args.save_results:
        output_file = Path(args.output_dir) / "simulation_results.json"
        import json
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        print(f"\n💾 Results saved to {output_file}")
    
    # Plot results
    plot_file = Path(args.output_dir) / "simulation_plot.png"
    simulator.plot_results(save_path=str(plot_file))
    print(f"📈 Plot saved to {plot_file}")


def run_demo(args):
    """Run comprehensive demonstration."""
    print("🤖 Robust Control Systems - Comprehensive Demo")
    print("=" * 50)
    
    # Import demo functions
    from examples.basic_h_infinity import main as demo_main, demonstrate_robustness
    
    demo_main()
    demonstrate_robustness()


def run_benchmark(args):
    """Run controller benchmark."""
    print("🤖 Robust Control Systems - Controller Benchmark")
    print("=" * 50)
    
    with Timer("Benchmark Setup"):
        # Create system
        params = SystemParameters(dt=args.dt)
        system = create_system(args.system, params)
        
        # Create multiple controllers
        controllers = {
            "H∞ Control": create_controller("h_infinity", system, gamma=1.0),
            "Robust PID": create_controller("robust_pid", system, kp=1.0, ki=0.1, kd=0.01),
            "Disturbance Observer": create_controller("disturbance_observer", system, observer_gain=10.0)
        }
        
        # Create simulation configuration
        config = SimulationConfig(
            t_final=args.t_final,
            dt=args.dt,
            add_disturbance=args.disturbance,
            disturbance_magnitude=args.disturbance_magnitude,
            reference_value=args.reference
        )
    
    with Timer("Benchmark Execution"):
        # Run evaluation
        evaluator = ControlEvaluator(system)
        
        for name, controller in controllers.items():
            print(f"  Evaluating {name}...")
            evaluator.evaluate_controller(controller, config)
    
    # Display results
    leaderboard = evaluator.create_leaderboard()
    print("\n📊 Performance Leaderboard:")
    print(leaderboard[['Controller', 'Overall_Score', 'rmse', 'settling_time', 'stability_margin']].to_string(index=False))
    
    # Generate report
    report = evaluator.generate_report()
    print(f"\n📋 Evaluation Report:\n{report}")
    
    # Save results
    if args.save_results:
        # Save leaderboard
        leaderboard_file = Path(args.output_dir) / "leaderboard.csv"
        leaderboard.to_csv(leaderboard_file, index=False)
        print(f"\n💾 Leaderboard saved to {leaderboard_file}")
        
        # Save report
        report_file = Path(args.output_dir) / "evaluation_report.txt"
        with open(report_file, 'w') as f:
            f.write(report)
        print(f"📋 Report saved to {report_file}")
    
    # Plot comparison
    comparison_file = Path(args.output_dir) / "controller_comparison.png"
    evaluator.plot_comparison(save_path=str(comparison_file))
    print(f"📈 Comparison plot saved to {comparison_file}")


def launch_interactive_demo():
    """Launch interactive Streamlit demo."""
    print("🚀 Launching interactive demo...")
    print("Opening browser to http://localhost:8501")
    
    import subprocess
    import sys
    
    try:
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", 
            "demo/robust_control_demo.py",
            "--server.port", "8501",
            "--server.headless", "true"
        ], check=True)
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to launch Streamlit demo: {e}")
        print("Make sure Streamlit is installed: pip install streamlit")
    except FileNotFoundError:
        print("❌ Streamlit not found. Install with: pip install streamlit")


if __name__ == "__main__":
    main()
