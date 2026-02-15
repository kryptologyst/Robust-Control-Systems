"""Robust Control Systems - Package Initialization.

This module initializes the robust control systems package.
"""

from __future__ import annotations

__version__ = "1.0.0"
__author__ = "Robotics Control Team"
__email__ = "team@robotics-control.com"
__description__ = "Robust Control Systems for Robotics - H∞ Control Implementation"

# Import main classes for easy access
from .systems import SystemParameters, MassSpringDamper, TwoLinkArm, create_system
from .controllers import HInfinityController, RobustPIDController, DisturbanceObserver, create_controller
from .simulation import ControlSimulator, SimulationConfig
from .evaluation import ControlEvaluator, EvaluationMetrics
from .estimators import LuenbergerObserver, KalmanFilter, create_observer
from .utils import set_random_seed, Timer
from .visualization import plot_time_response, plot_phase_portrait, create_interactive_plot

__all__ = [
    # Version info
    "__version__",
    "__author__",
    "__email__",
    "__description__",
    
    # Systems
    "SystemParameters",
    "MassSpringDamper", 
    "TwoLinkArm",
    "create_system",
    
    # Controllers
    "HInfinityController",
    "RobustPIDController",
    "DisturbanceObserver",
    "create_controller",
    
    # Simulation
    "ControlSimulator",
    "SimulationConfig",
    
    # Evaluation
    "ControlEvaluator",
    "EvaluationMetrics",
    
    # Estimators
    "LuenbergerObserver",
    "KalmanFilter",
    "create_observer",
    
    # Utils
    "set_random_seed",
    "Timer",
    
    # Visualization
    "plot_time_response",
    "plot_phase_portrait", 
    "create_interactive_plot",
]
