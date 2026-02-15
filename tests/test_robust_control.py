"""Robust Control Systems - Test Suite.

This module contains unit tests for the robust control systems package.
"""

import pytest
import numpy as np
from unittest.mock import Mock, patch

from src.systems import SystemParameters, MassSpringDamper, TwoLinkArm, create_system
from src.controllers import HInfinityController, RobustPIDController, create_controller
from src.simulation import SimulationConfig, ControlSimulator
from src.evaluation import ControlEvaluator, EvaluationMetrics
from src.estimators import LuenbergerObserver, KalmanFilter, create_observer
from src.utils import normalize_vector, saturate, compute_rmse, Timer


class TestSystemParameters:
    """Test SystemParameters class."""
    
    def test_valid_parameters(self):
        """Test valid parameter initialization."""
        params = SystemParameters(mass=1.0, spring=2.0, damping=0.5, dt=0.01)
        assert params.mass == 1.0
        assert params.spring == 2.0
        assert params.damping == 0.5
        assert params.dt == 0.01
    
    def test_invalid_mass(self):
        """Test invalid mass parameter."""
        with pytest.raises(ValueError, match="Mass must be positive"):
            SystemParameters(mass=-1.0)
    
    def test_invalid_spring(self):
        """Test invalid spring parameter."""
        with pytest.raises(ValueError, match="Spring constant must be positive"):
            SystemParameters(spring=0.0)
    
    def test_invalid_damping(self):
        """Test invalid damping parameter."""
        with pytest.raises(ValueError, match="Damping coefficient must be non-negative"):
            SystemParameters(damping=-0.1)
    
    def test_invalid_dt(self):
        """Test invalid time step."""
        with pytest.raises(ValueError, match="Time step must be positive"):
            SystemParameters(dt=0.0)


class TestMassSpringDamper:
    """Test MassSpringDamper system."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.params = SystemParameters(mass=1.0, spring=2.0, damping=0.5)
        self.system = MassSpringDamper(self.params)
    
    def test_initialization(self):
        """Test system initialization."""
        assert self.system.state_dim == 2
        assert self.system.control_dim == 1
        assert np.allclose(self.system.state, np.zeros(2))
    
    def test_dynamics(self):
        """Test system dynamics."""
        state = np.array([1.0, 0.5])
        control = np.array([0.2])
        
        state_dot = self.system.dynamics(state, control)
        
        assert len(state_dot) == 2
        assert isinstance(state_dot, np.ndarray)
    
    def test_output(self):
        """Test system output."""
        state = np.array([1.0, 0.5])
        output = self.system.output(state)
        
        assert len(output) == 1
        assert output[0] == 1.0  # Position is first state
    
    def test_step(self):
        """Test system integration step."""
        initial_state = np.array([0.0, 0.0])
        self.system.reset(initial_state)
        
        control = np.array([1.0])
        new_state = self.system.step(control)
        
        assert len(new_state) == 2
        assert not np.allclose(new_state, initial_state)  # State should change
    
    def test_reset(self):
        """Test system reset."""
        self.system.state = np.array([1.0, 2.0])
        self.system.reset()
        
        assert np.allclose(self.system.state, np.zeros(2))
        assert self.system.time == 0.0


class TestHInfinityController:
    """Test HInfinityController."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.params = SystemParameters()
        self.system = MassSpringDamper(self.params)
        self.controller = HInfinityController(self.system, gamma=1.0)
    
    def test_initialization(self):
        """Test controller initialization."""
        assert self.controller.gamma == 1.0
        assert not self.controller.is_initialized
        assert self.controller.K is None
    
    def test_design(self):
        """Test controller design."""
        self.controller.design()
        
        assert self.controller.is_initialized
        assert self.controller.K is not None
        assert self.controller.K.shape == (1, 2)  # Control dim x State dim
    
    def test_control(self):
        """Test control computation."""
        self.controller.design()
        
        state = np.array([1.0, 0.5])
        control = self.controller.control(state)
        
        assert len(control) == 1
        assert isinstance(control, np.ndarray)
    
    def test_control_with_reference(self):
        """Test control with reference tracking."""
        self.controller.design()
        
        state = np.array([0.0, 0.0])
        reference = np.array([1.0])
        control = self.controller.control(state, reference)
        
        assert len(control) == 1
        assert isinstance(control, np.ndarray)


class TestRobustPIDController:
    """Test RobustPIDController."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.params = SystemParameters()
        self.system = MassSpringDamper(self.params)
        self.controller = RobustPIDController(self.system, kp=1.0, ki=0.1, kd=0.01)
    
    def test_initialization(self):
        """Test controller initialization."""
        assert self.controller.kp == 1.0
        assert self.controller.ki == 0.1
        assert self.controller.kd == 0.01
        assert not self.controller.is_initialized
    
    def test_design(self):
        """Test controller design."""
        self.controller.design()
        assert self.controller.is_initialized
    
    def test_control(self):
        """Test control computation."""
        self.controller.design()
        
        state = np.array([1.0, 0.5])
        control = self.controller.control(state)
        
        assert len(control) == 1
        assert isinstance(control, np.ndarray)


class TestSimulationConfig:
    """Test SimulationConfig."""
    
    def test_valid_config(self):
        """Test valid configuration."""
        config = SimulationConfig(t_final=10.0, dt=0.01)
        assert config.t_final == 10.0
        assert config.dt == 0.01
    
    def test_invalid_t_final(self):
        """Test invalid final time."""
        with pytest.raises(ValueError, match="Final time must be positive"):
            SimulationConfig(t_final=-1.0)
    
    def test_invalid_dt(self):
        """Test invalid time step."""
        with pytest.raises(ValueError, match="Time step must be positive"):
            SimulationConfig(dt=0.0)
    
    def test_dt_too_large(self):
        """Test time step larger than final time."""
        with pytest.raises(ValueError, match="Time step must be less than final time"):
            SimulationConfig(t_final=1.0, dt=2.0)


class TestControlSimulator:
    """Test ControlSimulator."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.params = SystemParameters()
        self.system = MassSpringDamper(self.params)
        self.controller = HInfinityController(self.system)
        self.config = SimulationConfig(t_final=1.0, dt=0.01)
        self.simulator = ControlSimulator(self.system, self.controller, self.config)
    
    def test_initialization(self):
        """Test simulator initialization."""
        assert self.simulator.system == self.system
        assert self.simulator.controller == self.controller
        assert self.simulator.config == self.config
        assert not self.simulator.emergency_stop
    
    def test_run_simulation(self):
        """Test simulation run."""
        results = self.simulator.run()
        
        assert 'time' in results
        assert 'state' in results
        assert 'control' in results
        assert 'reference' in results
        assert 'output' in results
        assert 'metrics' in results
        
        assert len(results['time']) > 0
        assert len(results['state']) > 0
        assert len(results['control']) > 0
    
    def test_safety_violations(self):
        """Test safety violation detection."""
        # Create a configuration that will trigger safety violations
        config = SimulationConfig(
            t_final=1.0, 
            dt=0.01,
            safety_limits={'max_velocity': 0.1}  # Very low limit
        )
        simulator = ControlSimulator(self.system, self.controller, config)
        results = simulator.run()
        
        # Should detect safety violations
        assert len(results['safety_violations']) > 0


class TestEvaluationMetrics:
    """Test EvaluationMetrics."""
    
    def test_initialization(self):
        """Test metrics initialization."""
        metrics = EvaluationMetrics()
        assert metrics.rmse == 0.0
        assert metrics.mae == 0.0
        assert metrics.safety_violations == 0
    
    def test_to_dict(self):
        """Test conversion to dictionary."""
        metrics = EvaluationMetrics(rmse=0.1, settling_time=2.0)
        metrics_dict = metrics.to_dict()
        
        assert isinstance(metrics_dict, dict)
        assert metrics_dict['rmse'] == 0.1
        assert metrics_dict['settling_time'] == 2.0


class TestControlEvaluator:
    """Test ControlEvaluator."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.params = SystemParameters()
        self.system = MassSpringDamper(self.params)
        self.evaluator = ControlEvaluator(self.system)
    
    def test_initialization(self):
        """Test evaluator initialization."""
        assert self.evaluator.system == self.system
        assert len(self.evaluator.results) == 0
    
    def test_evaluate_controller(self):
        """Test controller evaluation."""
        controller = HInfinityController(self.system)
        config = SimulationConfig(t_final=1.0, dt=0.01)
        
        metrics = self.evaluator.evaluate_controller(controller, config)
        
        assert isinstance(metrics, EvaluationMetrics)
        assert len(self.evaluator.results) == 1
    
    def test_create_leaderboard(self):
        """Test leaderboard creation."""
        # Add some dummy results
        self.evaluator.results = {
            'controller_1': EvaluationMetrics(rmse=0.1, settling_time=2.0),
            'controller_2': EvaluationMetrics(rmse=0.2, settling_time=1.5)
        }
        
        leaderboard = self.evaluator.create_leaderboard()
        
        assert len(leaderboard) == 2
        assert 'Overall_Score' in leaderboard.columns


class TestUtilityFunctions:
    """Test utility functions."""
    
    def test_normalize_vector(self):
        """Test vector normalization."""
        vec = np.array([3.0, 4.0])
        normalized = normalize_vector(vec, norm=1.0)
        
        assert np.isclose(np.linalg.norm(normalized), 1.0)
        assert np.allclose(normalized, np.array([0.6, 0.8]))
    
    def test_saturate(self):
        """Test saturation function."""
        assert saturate(5.0, 0.0, 3.0) == 3.0
        assert saturate(-2.0, -1.0, 1.0) == -1.0
        assert saturate(0.5, -1.0, 1.0) == 0.5
    
    def test_compute_rmse(self):
        """Test RMSE computation."""
        signal1 = np.array([1.0, 2.0, 3.0])
        signal2 = np.array([1.1, 1.9, 3.1])
        
        rmse = compute_rmse(signal1, signal2)
        expected = np.sqrt(np.mean([0.1**2, 0.1**2, 0.1**2]))
        
        assert np.isclose(rmse, expected)
    
    def test_timer(self):
        """Test Timer context manager."""
        with Timer("Test Operation") as timer:
            import time
            time.sleep(0.01)  # Small delay
        
        assert timer.elapsed > 0


class TestFactoryFunctions:
    """Test factory functions."""
    
    def test_create_system(self):
        """Test system factory function."""
        params = SystemParameters()
        
        # Test mass-spring-damper
        system1 = create_system("mass_spring_damper", params)
        assert isinstance(system1, MassSpringDamper)
        
        # Test two-link arm
        system2 = create_system("two_link_arm", params)
        assert isinstance(system2, TwoLinkArm)
        
        # Test invalid type
        with pytest.raises(ValueError):
            create_system("invalid_type", params)
    
    def test_create_controller(self):
        """Test controller factory function."""
        params = SystemParameters()
        system = MassSpringDamper(params)
        
        # Test H∞ controller
        controller1 = create_controller("h_infinity", system, gamma=1.0)
        assert isinstance(controller1, HInfinityController)
        
        # Test robust PID
        controller2 = create_controller("robust_pid", system, kp=1.0)
        assert isinstance(controller2, RobustPIDController)
        
        # Test invalid type
        with pytest.raises(ValueError):
            create_controller("invalid_type", system)
    
    def test_create_observer(self):
        """Test observer factory function."""
        params = SystemParameters()
        system = MassSpringDamper(params)
        
        # Test Luenberger observer
        observer1 = create_observer("luenberger", system)
        assert isinstance(observer1, LuenbergerObserver)
        
        # Test Kalman filter
        observer2 = create_observer("kalman", system)
        assert isinstance(observer2, KalmanFilter)
        
        # Test invalid type
        with pytest.raises(ValueError):
            create_observer("invalid_type", system)


if __name__ == "__main__":
    pytest.main([__file__])
