"""Robust Control Systems - Simulation Environment.

This module provides simulation capabilities for testing robust control systems.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List, Optional, Tuple, Any
import time
from dataclasses import dataclass

from ..systems import SystemModel, SystemParameters
from ..controllers import Controller


@dataclass
class SimulationConfig:
    """Configuration for simulation runs."""
    
    t_final: float = 10.0
    dt: float = 0.01
    add_noise: bool = True
    noise_level: float = 0.01
    add_disturbance: bool = True
    disturbance_type: str = "step"  # "step", "sinusoid", "random"
    disturbance_magnitude: float = 0.5
    disturbance_time: float = 5.0
    reference_type: str = "step"  # "step", "sinusoid", "ramp"
    reference_value: float = 1.0
    safety_limits: Optional[Dict[str, float]] = None
    
    def __post_init__(self) -> None:
        """Validate configuration."""
        if self.t_final <= 0:
            raise ValueError("Final time must be positive")
        if self.dt <= 0:
            raise ValueError("Time step must be positive")
        if self.dt >= self.t_final:
            raise ValueError("Time step must be less than final time")


class ControlSimulator:
    """Simulator for robust control systems."""
    
    def __init__(
        self, 
        system: SystemModel, 
        controller: Controller,
        config: Optional[SimulationConfig] = None
    ) -> None:
        """Initialize simulator.
        
        Args:
            system: System model to simulate
            controller: Controller to use
            config: Simulation configuration
        """
        self.system = system
        self.controller = controller
        self.config = config if config is not None else SimulationConfig()
        
        # Results storage
        self.results: Dict[str, List[float]] = {
            'time': [],
            'state': [],
            'control': [],
            'reference': [],
            'disturbance': [],
            'output': []
        }
        
        # Safety monitoring
        self.safety_violations: List[str] = []
        self.emergency_stop = False
        
    def run(self, initial_state: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """Run simulation.
        
        Args:
            initial_state: Initial system state
            
        Returns:
            Simulation results dictionary
        """
        # Reset system and controller
        self.system.reset(initial_state)
        self.controller.reset()
        
        # Clear previous results
        for key in self.results:
            self.results[key].clear()
        self.safety_violations.clear()
        self.emergency_stop = False
        
        # Generate time vector
        time_vec = np.arange(0, self.config.t_final, self.config.dt)
        
        # Initialize reference and disturbance
        reference = self._generate_reference(time_vec)
        disturbance = self._generate_disturbance(time_vec)
        
        # Simulation loop
        for i, t in enumerate(time_vec):
            if self.emergency_stop:
                break
                
            # Get current state
            current_state = self.system.state.copy()
            
            # Compute control input
            try:
                control = self.controller.control(current_state, reference[i])
                
                # Apply safety limits
                control = self._apply_safety_limits(control, current_state)
                
            except Exception as e:
                print(f"Control computation failed at t={t}: {e}")
                control = np.zeros(self.system.control_dim)
            
            # Add disturbance
            if self.config.add_disturbance:
                self.system.add_disturbance(disturbance[i])
            
            # Step system
            new_state = self.system.step(control, self.config.dt)
            
            # Add noise
            if self.config.add_noise:
                noise = np.random.normal(0, self.config.noise_level, new_state.shape)
                new_state += noise
                self.system.state = new_state
            
            # Store results
            self.results['time'].append(t)
            self.results['state'].append(current_state.copy())
            self.results['control'].append(control.copy())
            self.results['reference'].append(reference[i].copy())
            self.results['disturbance'].append(disturbance[i].copy())
            self.results['output'].append(self.system.output(current_state).copy())
            
            # Check safety constraints
            self._check_safety_constraints(current_state, control, t)
        
        return self._process_results()
    
    def _generate_reference(self, time_vec: np.ndarray) -> List[np.ndarray]:
        """Generate reference signal."""
        reference = []
        
        for t in time_vec:
            if self.config.reference_type == "step":
                ref_val = self.config.reference_value if t >= 1.0 else 0.0
            elif self.config.reference_type == "sinusoid":
                ref_val = self.config.reference_value * np.sin(0.5 * t)
            elif self.config.reference_type == "ramp":
                ref_val = self.config.reference_value * min(t / 5.0, 1.0)
            else:
                ref_val = 0.0
            
            reference.append(np.array([ref_val]))
        
        return reference
    
    def _generate_disturbance(self, time_vec: np.ndarray) -> List[np.ndarray]:
        """Generate disturbance signal."""
        disturbance = []
        
        for t in time_vec:
            if self.config.disturbance_type == "step":
                dist_val = self.config.disturbance_magnitude if t >= self.config.disturbance_time else 0.0
            elif self.config.disturbance_type == "sinusoid":
                dist_val = self.config.disturbance_magnitude * np.sin(2.0 * t)
            elif self.config.disturbance_type == "random":
                dist_val = self.config.disturbance_magnitude * np.random.normal(0, 1)
            else:
                dist_val = 0.0
            
            disturbance.append(np.array([dist_val]))
        
        return disturbance
    
    def _apply_safety_limits(self, control: np.ndarray, state: np.ndarray) -> np.ndarray:
        """Apply safety limits to control input."""
        if self.config.safety_limits is None:
            return control
        
        # Velocity limits
        if 'max_velocity' in self.config.safety_limits:
            max_vel = self.config.safety_limits['max_velocity']
            if np.any(np.abs(state[1::2]) > max_vel):  # Check velocity components
                self.safety_violations.append(f"Velocity limit exceeded at t={self.system.time}")
                control *= 0.5  # Reduce control effort
        
        # Control effort limits
        if 'max_control' in self.config.safety_limits:
            max_control = self.config.safety_limits['max_control']
            control = np.clip(control, -max_control, max_control)
        
        return control
    
    def _check_safety_constraints(self, state: np.ndarray, control: np.ndarray, t: float) -> None:
        """Check safety constraints."""
        # Check for instability (simplified)
        if np.any(np.abs(state) > 100):
            self.safety_violations.append(f"System unstable at t={t}")
            self.emergency_stop = True
        
        # Check for excessive control effort
        if np.any(np.abs(control) > 50):
            self.safety_violations.append(f"Excessive control effort at t={t}")
    
    def _process_results(self) -> Dict[str, Any]:
        """Process simulation results."""
        # Convert lists to numpy arrays
        results = {}
        for key, value in self.results.items():
            if key == 'time':
                results[key] = np.array(value)
            else:
                results[key] = np.array(value)
        
        # Compute performance metrics
        results['metrics'] = self._compute_metrics(results)
        
        # Add safety information
        results['safety_violations'] = self.safety_violations.copy()
        results['emergency_stop'] = self.emergency_stop
        
        return results
    
    def _compute_metrics(self, results: Dict[str, np.ndarray]) -> Dict[str, float]:
        """Compute performance metrics."""
        metrics = {}
        
        # Tracking error
        if len(results['reference']) > 0 and len(results['output']) > 0:
            error = results['reference'] - results['output']
            metrics['rmse'] = np.sqrt(np.mean(error**2))
            metrics['max_error'] = np.max(np.abs(error))
            metrics['steady_state_error'] = np.abs(error[-1]) if len(error) > 0 else 0.0
        
        # Control effort
        if len(results['control']) > 0:
            metrics['control_effort'] = np.sqrt(np.mean(results['control']**2))
            metrics['max_control'] = np.max(np.abs(results['control']))
        
        # Settling time (simplified)
        if len(results['output']) > 0:
            output = results['output'].flatten()
            final_value = output[-1]
            settling_threshold = 0.02 * abs(final_value)
            
            settling_time = self.config.t_final
            for i, val in enumerate(output):
                if abs(val - final_value) < settling_threshold:
                    settling_time = results['time'][i]
                    break
            
            metrics['settling_time'] = settling_time
        
        return metrics
    
    def plot_results(self, save_path: Optional[str] = None) -> None:
        """Plot simulation results."""
        if not self.results['time']:
            print("No simulation results to plot. Run simulation first.")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        
        # Plot 1: Position tracking
        axes[0, 0].plot(self.results['time'], [r[0] for r in self.results['reference']], 
                        'r--', label='Reference', linewidth=2)
        axes[0, 0].plot(self.results['time'], [r[0] for r in self.results['output']], 
                        'b-', label='Output', linewidth=2)
        axes[0, 0].set_xlabel('Time (s)')
        axes[0, 0].set_ylabel('Position (m)')
        axes[0, 0].set_title('Position Tracking')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Plot 2: Control input
        axes[0, 1].plot(self.results['time'], [c[0] for c in self.results['control']], 
                        'g-', label='Control', linewidth=2)
        axes[0, 1].set_xlabel('Time (s)')
        axes[0, 1].set_ylabel('Control Input (N)')
        axes[0, 1].set_title('Control Input')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Plot 3: Disturbance
        axes[1, 0].plot(self.results['time'], [d[0] for d in self.results['disturbance']], 
                        'm-', label='Disturbance', linewidth=2)
        axes[1, 0].set_xlabel('Time (s)')
        axes[1, 0].set_ylabel('Disturbance (N)')
        axes[1, 0].set_title('External Disturbance')
        axes[1, 0].legend()
        axes[1, 0].grid(True)
        
        # Plot 4: State trajectory
        if len(self.results['state']) > 0 and len(self.results['state'][0]) >= 2:
            positions = [s[0] for s in self.results['state']]
            velocities = [s[1] for s in self.results['state']]
            axes[1, 1].plot(positions, velocities, 'b-', linewidth=2)
            axes[1, 1].set_xlabel('Position (m)')
            axes[1, 1].set_ylabel('Velocity (m/s)')
            axes[1, 1].set_title('Phase Portrait')
            axes[1, 1].grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def benchmark(self, controllers: List[Controller], configs: Optional[List[SimulationConfig]] = None) -> Dict[str, Any]:
        """Benchmark multiple controllers.
        
        Args:
            controllers: List of controllers to benchmark
            configs: List of configurations for each controller
            
        Returns:
            Benchmark results
        """
        if configs is None:
            configs = [self.config] * len(controllers)
        
        benchmark_results = {}
        
        for i, (controller, config) in enumerate(zip(controllers, configs)):
            print(f"Benchmarking controller {i+1}/{len(controllers)}: {type(controller).__name__}")
            
            # Create new simulator for this controller
            sim = ControlSimulator(self.system, controller, config)
            results = sim.run()
            
            benchmark_results[f"controller_{i}"] = {
                'type': type(controller).__name__,
                'metrics': results['metrics'],
                'safety_violations': results['safety_violations'],
                'emergency_stop': results['emergency_stop']
            }
        
        return benchmark_results
