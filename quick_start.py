#!/usr/bin/env python3
"""Robust Control Systems - Quick Start Script.

This script provides a quick way to run the modernized robust control systems
with different options and configurations.
"""

import argparse
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))


def run_basic_demo():
    """Run the basic demonstration."""
    print("🚀 Running Basic Demo...")
    try:
        from examples.basic_h_infinity import main
        main()
    except ImportError:
        print("❌ Basic demo not available. Running fallback demo...")
        run_fallback_demo()


def run_disturbance_demo():
    """Run the disturbance rejection demonstration."""
    print("🛡️ Running Disturbance Rejection Demo...")
    try:
        from examples.disturbance_rejection import main
        main()
    except ImportError:
        print("❌ Disturbance demo not available. Running fallback demo...")
        run_fallback_demo()


def run_interactive_demo():
    """Run the interactive Streamlit demo."""
    print("🎮 Launching Interactive Demo...")
    try:
        import subprocess
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", 
            "demo/robust_control_demo.py",
            "--server.port", "8501"
        ], check=True)
    except subprocess.CalledProcessError:
        print("❌ Streamlit not available. Install with: pip install streamlit")
    except FileNotFoundError:
        print("❌ Streamlit not found. Install with: pip install streamlit")


def run_benchmark():
    """Run controller benchmark."""
    print("📊 Running Controller Benchmark...")
    try:
        from src.systems import SystemParameters, create_system
        from src.controllers import create_controller
        from src.simulation import ControlSimulator, SimulationConfig
        from src.evaluation import ControlEvaluator
        
        # Create system
        params = SystemParameters()
        system = create_system("mass_spring_damper", params)
        
        # Create controllers
        controllers = {
            "H∞ Control": create_controller("h_infinity", system, gamma=1.0),
            "Robust PID": create_controller("robust_pid", system, kp=1.0, ki=0.1, kd=0.01),
            "Disturbance Observer": create_controller("disturbance_observer", system, observer_gain=10.0)
        }
        
        # Run evaluation
        evaluator = ControlEvaluator(system)
        config = SimulationConfig(t_final=5.0, dt=0.01, add_disturbance=True)
        
        for name, controller in controllers.items():
            print(f"  Evaluating {name}...")
            evaluator.evaluate_controller(controller, config)
        
        # Display results
        leaderboard = evaluator.create_leaderboard()
        print("\n📊 Performance Leaderboard:")
        print(leaderboard[['Controller', 'Overall_Score', 'rmse', 'settling_time']].to_string(index=False))
        
    except Exception as e:
        print(f"❌ Benchmark failed: {e}")


def run_fallback_demo():
    """Run a simple fallback demonstration."""
    print("🔄 Running Fallback Demo...")
    
    try:
        from src.systems import SystemParameters, create_system
        from src.controllers import create_controller
        from src.simulation import ControlSimulator, SimulationConfig
        
        # Create system
        params = SystemParameters(mass=1.0, spring=2.0, damping=0.5)
        system = create_system("mass_spring_damper", params)
        print(f"✅ System created: {type(system).__name__}")
        
        # Create controller
        controller = create_controller("h_infinity", system, gamma=1.0)
        controller.design()
        print(f"✅ Controller created: {type(controller).__name__}")
        
        # Run simulation
        config = SimulationConfig(t_final=5.0, dt=0.01, add_disturbance=True)
        simulator = ControlSimulator(system, controller, config)
        results = simulator.run()
        
        # Display results
        metrics = results['metrics']
        print(f"\n📊 Results:")
        print(f"  RMSE: {metrics['rmse']:.4f}")
        print(f"  Settling Time: {metrics['settling_time']:.3f} s")
        print(f"  Control Effort: {metrics['control_effort']:.4f}")
        print(f"  Safety Violations: {len(results['safety_violations'])}")
        
        print("✅ Fallback demo completed successfully!")
        
    except Exception as e:
        print(f"❌ Fallback demo failed: {e}")
        import traceback
        traceback.print_exc()


def run_original_demo():
    """Run the original 0656.py demonstration."""
    print("📜 Running Original Demo...")
    try:
        import subprocess
        subprocess.run([sys.executable, "0656.py"], check=True)
    except subprocess.CalledProcessError as e:
        print(f"❌ Original demo failed: {e}")


def main():
    """Main function."""
    parser = argparse.ArgumentParser(
        description="Robust Control Systems - Quick Start",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python quick_start.py --demo                    # Run basic demo
  python quick_start.py --disturbance            # Run disturbance rejection demo
  python quick_start.py --interactive            # Launch interactive demo
  python quick_start.py --benchmark              # Run controller benchmark
  python quick_start.py --original               # Run original 0656.py demo
  python quick_start.py --test                   # Run package tests
        """
    )
    
    parser.add_argument('--demo', action='store_true', help='Run basic demonstration')
    parser.add_argument('--disturbance', action='store_true', help='Run disturbance rejection demo')
    parser.add_argument('--interactive', action='store_true', help='Launch interactive Streamlit demo')
    parser.add_argument('--benchmark', action='store_true', help='Run controller benchmark')
    parser.add_argument('--original', action='store_true', help='Run original 0656.py demo')
    parser.add_argument('--test', action='store_true', help='Run package tests')
    parser.add_argument('--all', action='store_true', help='Run all demonstrations')
    
    args = parser.parse_args()
    
    print("🤖 Robust Control Systems - Quick Start")
    print("=" * 50)
    
    if args.all:
        print("🚀 Running all demonstrations...")
        run_basic_demo()
        print("\n" + "="*50 + "\n")
        run_disturbance_demo()
        print("\n" + "="*50 + "\n")
        run_benchmark()
        print("\n" + "="*50 + "\n")
        run_original_demo()
    elif args.demo:
        run_basic_demo()
    elif args.disturbance:
        run_disturbance_demo()
    elif args.interactive:
        run_interactive_demo()
    elif args.benchmark:
        run_benchmark()
    elif args.original:
        run_original_demo()
    elif args.test:
        print("🧪 Running package tests...")
        try:
            import subprocess
            subprocess.run([sys.executable, "test_package.py"], check=True)
        except subprocess.CalledProcessError as e:
            print(f"❌ Tests failed: {e}")
    else:
        print("No option specified. Running fallback demo...")
        run_fallback_demo()
    
    print("\n✅ Quick start completed!")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️ Quick start interrupted by user")
    except Exception as e:
        print(f"\n\n❌ Quick start failed: {e}")
        import traceback
        traceback.print_exc()
