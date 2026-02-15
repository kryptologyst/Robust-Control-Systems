#!/usr/bin/env python3
"""Robust Control Systems - Quick Test Script.

This script provides a quick test to verify that the modernized
robust control systems package is working correctly.
"""

import sys
import os
import traceback
from pathlib import Path

# Add src to path for testing
sys.path.insert(0, str(Path(__file__).parent / "src"))

def test_imports():
    """Test that all modules can be imported."""
    print("🔍 Testing imports...")
    
    try:
        from src.systems import SystemParameters, MassSpringDamper, create_system
        print("  ✅ Systems module imported successfully")
        
        from src.controllers import HInfinityController, RobustPIDController, create_controller
        print("  ✅ Controllers module imported successfully")
        
        from src.simulation import ControlSimulator, SimulationConfig
        print("  ✅ Simulation module imported successfully")
        
        from src.evaluation import ControlEvaluator, EvaluationMetrics
        print("  ✅ Evaluation module imported successfully")
        
        from src.estimators import LuenbergerObserver, KalmanFilter, create_observer
        print("  ✅ Estimators module imported successfully")
        
        from src.utils import set_random_seed, Timer, compute_rmse
        print("  ✅ Utils module imported successfully")
        
        from src.visualization import plot_time_response, plot_phase_portrait
        print("  ✅ Visualization module imported successfully")
        
        return True
        
    except Exception as e:
        print(f"  ❌ Import failed: {e}")
        traceback.print_exc()
        return False


def test_basic_functionality():
    """Test basic functionality."""
    print("\n🧪 Testing basic functionality...")
    
    try:
        # Test system creation
        from src.systems import SystemParameters, create_system
        params = SystemParameters(mass=1.0, spring=2.0, damping=0.5)
        system = create_system("mass_spring_damper", params)
        print("  ✅ System creation successful")
        
        # Test controller creation
        from src.controllers import create_controller
        controller = create_controller("h_infinity", system, gamma=1.0)
        print("  ✅ Controller creation successful")
        
        # Test controller design
        controller.design()
        print("  ✅ Controller design successful")
        
        # Test simulation setup
        from src.simulation import ControlSimulator, SimulationConfig
        config = SimulationConfig(t_final=1.0, dt=0.01)
        simulator = ControlSimulator(system, controller, config)
        print("  ✅ Simulation setup successful")
        
        # Test short simulation
        results = simulator.run()
        print("  ✅ Simulation execution successful")
        
        # Test metrics
        metrics = results['metrics']
        print(f"  ✅ Metrics computed: RMSE={metrics['rmse']:.4f}")
        
        return True
        
    except Exception as e:
        print(f"  ❌ Functionality test failed: {e}")
        traceback.print_exc()
        return False


def test_advanced_features():
    """Test advanced features."""
    print("\n🚀 Testing advanced features...")
    
    try:
        from src.systems import SystemParameters, create_system
        from src.controllers import create_controller
        from src.simulation import ControlSimulator, SimulationConfig
        from src.evaluation import ControlEvaluator
        
        # Create system
        params = SystemParameters()
        system = create_system("mass_spring_damper", params)
        
        # Test multiple controllers
        controllers = {
            "H∞ Control": create_controller("h_infinity", system, gamma=1.0),
            "Robust PID": create_controller("robust_pid", system, kp=1.0, ki=0.1, kd=0.01),
            "Disturbance Observer": create_controller("disturbance_observer", system, observer_gain=10.0)
        }
        
        print("  ✅ Multiple controllers created successfully")
        
        # Test evaluation
        evaluator = ControlEvaluator(system)
        config = SimulationConfig(t_final=0.5, dt=0.01)
        
        for name, controller in controllers.items():
            evaluator.evaluate_controller(controller, config)
        
        print("  ✅ Controller evaluation successful")
        
        # Test leaderboard
        leaderboard = evaluator.create_leaderboard()
        print(f"  ✅ Leaderboard created with {len(leaderboard)} entries")
        
        # Test report generation
        report = evaluator.generate_report()
        print("  ✅ Evaluation report generated successfully")
        
        return True
        
    except Exception as e:
        print(f"  ❌ Advanced features test failed: {e}")
        traceback.print_exc()
        return False


def test_utilities():
    """Test utility functions."""
    print("\n🔧 Testing utility functions...")
    
    try:
        from src.utils import set_random_seed, Timer, compute_rmse, normalize_vector, saturate
        import numpy as np
        
        # Test random seed
        set_random_seed(42)
        print("  ✅ Random seed set successfully")
        
        # Test timer
        with Timer("Test Operation") as timer:
            import time
            time.sleep(0.001)  # Small delay
        print("  ✅ Timer context manager working")
        
        # Test RMSE computation
        signal1 = np.array([1.0, 2.0, 3.0])
        signal2 = np.array([1.1, 1.9, 3.1])
        rmse = compute_rmse(signal1, signal2)
        print(f"  ✅ RMSE computation: {rmse:.4f}")
        
        # Test vector normalization
        vec = np.array([3.0, 4.0])
        normalized = normalize_vector(vec, norm=1.0)
        print(f"  ✅ Vector normalization: norm={np.linalg.norm(normalized):.4f}")
        
        # Test saturation
        saturated = saturate(5.0, 0.0, 3.0)
        print(f"  ✅ Saturation: {saturated}")
        
        return True
        
    except Exception as e:
        print(f"  ❌ Utility functions test failed: {e}")
        traceback.print_exc()
        return False


def test_configuration():
    """Test configuration loading."""
    print("\n⚙️ Testing configuration...")
    
    try:
        import yaml
        from pathlib import Path
        
        config_file = Path("config/default.yaml")
        if config_file.exists():
            with open(config_file, 'r') as f:
                config = yaml.safe_load(f)
            print("  ✅ Configuration file loaded successfully")
            print(f"  ✅ System type: {config['system']['type']}")
            print(f"  ✅ Controller type: {config['controller']['type']}")
        else:
            print("  ⚠️ Configuration file not found, skipping test")
        
        return True
        
    except Exception as e:
        print(f"  ❌ Configuration test failed: {e}")
        traceback.print_exc()
        return False


def main():
    """Run all tests."""
    print("🤖 Robust Control Systems - Quick Test")
    print("=" * 50)
    
    tests = [
        ("Import Test", test_imports),
        ("Basic Functionality", test_basic_functionality),
        ("Advanced Features", test_advanced_features),
        ("Utility Functions", test_utilities),
        ("Configuration", test_configuration)
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        try:
            if test_func():
                passed += 1
                print(f"✅ {test_name} PASSED")
            else:
                print(f"❌ {test_name} FAILED")
        except Exception as e:
            print(f"❌ {test_name} FAILED with exception: {e}")
    
    print(f"\n📊 Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! The package is working correctly.")
        return 0
    else:
        print("⚠️ Some tests failed. Please check the errors above.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
