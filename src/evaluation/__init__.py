"""Robust Control Systems - Performance Evaluation.

This module provides comprehensive evaluation metrics and leaderboards
for robust control systems.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
import matplotlib.pyplot as plt
import seaborn as sns

from ..systems import SystemModel
from ..controllers import Controller
from ..simulation import ControlSimulator, SimulationConfig


@dataclass
class EvaluationMetrics:
    """Comprehensive evaluation metrics for control systems."""
    
    # Tracking Performance
    rmse: float = 0.0
    mae: float = 0.0
    max_error: float = 0.0
    steady_state_error: float = 0.0
    
    # Transient Response
    settling_time: float = 0.0
    rise_time: float = 0.0
    overshoot: float = 0.0
    peak_time: float = 0.0
    
    # Control Performance
    control_effort: float = 0.0
    max_control: float = 0.0
    control_variance: float = 0.0
    
    # Robustness Metrics
    stability_margin: float = 0.0
    disturbance_rejection: float = 0.0
    noise_sensitivity: float = 0.0
    
    # Safety Metrics
    safety_violations: int = 0
    emergency_stops: int = 0
    
    def to_dict(self) -> Dict[str, float]:
        """Convert metrics to dictionary."""
        return {
            'rmse': self.rmse,
            'mae': self.mae,
            'max_error': self.max_error,
            'steady_state_error': self.steady_state_error,
            'settling_time': self.settling_time,
            'rise_time': self.rise_time,
            'overshoot': self.overshoot,
            'peak_time': self.peak_time,
            'control_effort': self.control_effort,
            'max_control': self.max_control,
            'control_variance': self.control_variance,
            'stability_margin': self.stability_margin,
            'disturbance_rejection': self.disturbance_rejection,
            'noise_sensitivity': self.noise_sensitivity,
            'safety_violations': self.safety_violations,
            'emergency_stops': self.emergency_stops
        }


class ControlEvaluator:
    """Comprehensive evaluator for control systems."""
    
    def __init__(self, system: SystemModel) -> None:
        """Initialize evaluator.
        
        Args:
            system: System model to evaluate
        """
        self.system = system
        self.results: Dict[str, EvaluationMetrics] = {}
        
    def evaluate_controller(
        self,
        controller: Controller,
        config: SimulationConfig,
        test_scenarios: Optional[List[str]] = None
    ) -> EvaluationMetrics:
        """Evaluate a single controller.
        
        Args:
            controller: Controller to evaluate
            config: Simulation configuration
            test_scenarios: List of test scenarios to run
            
        Returns:
            Evaluation metrics
        """
        if test_scenarios is None:
            test_scenarios = ['nominal', 'disturbance', 'noise', 'uncertainty']
        
        all_metrics = []
        
        for scenario in test_scenarios:
            scenario_config = self._create_scenario_config(config, scenario)
            metrics = self._run_scenario(controller, scenario_config, scenario)
            all_metrics.append(metrics)
        
        # Aggregate metrics across scenarios
        aggregated_metrics = self._aggregate_metrics(all_metrics)
        
        # Store results
        controller_name = f"{type(controller).__name__}_{id(controller)}"
        self.results[controller_name] = aggregated_metrics
        
        return aggregated_metrics
    
    def _create_scenario_config(self, base_config: SimulationConfig, scenario: str) -> SimulationConfig:
        """Create configuration for specific test scenario."""
        config = SimulationConfig(
            t_final=base_config.t_final,
            dt=base_config.dt,
            add_noise=scenario in ['noise', 'uncertainty'],
            noise_level=base_config.noise_level * (2.0 if scenario == 'uncertainty' else 1.0),
            add_disturbance=scenario in ['disturbance', 'uncertainty'],
            disturbance_type=base_config.disturbance_type,
            disturbance_magnitude=base_config.disturbance_magnitude * (1.5 if scenario == 'uncertainty' else 1.0),
            disturbance_time=base_config.disturbance_time,
            reference_type=base_config.reference_type,
            reference_value=base_config.reference_value,
            safety_limits=base_config.safety_limits
        )
        return config
    
    def _run_scenario(
        self, 
        controller: Controller, 
        config: SimulationConfig, 
        scenario: str
    ) -> EvaluationMetrics:
        """Run a single test scenario."""
        simulator = ControlSimulator(self.system, controller, config)
        results = simulator.run()
        
        # Extract metrics from simulation results
        metrics = self._extract_metrics(results, scenario)
        
        return metrics
    
    def _extract_metrics(self, results: Dict[str, Any], scenario: str) -> EvaluationMetrics:
        """Extract metrics from simulation results."""
        metrics = EvaluationMetrics()
        
        # Tracking performance
        if 'reference' in results and 'output' in results:
            error = results['reference'] - results['output']
            metrics.rmse = np.sqrt(np.mean(error**2))
            metrics.mae = np.mean(np.abs(error))
            metrics.max_error = np.max(np.abs(error))
            metrics.steady_state_error = np.abs(error[-1]) if len(error) > 0 else 0.0
        
        # Transient response
        if 'output' in results and 'time' in results:
            output = results['output'].flatten()
            time = results['time']
            
            # Settling time (2% criterion)
            if len(output) > 0:
                final_value = output[-1]
                settling_threshold = 0.02 * abs(final_value)
                
                for i, val in enumerate(output):
                    if abs(val - final_value) < settling_threshold:
                        metrics.settling_time = time[i]
                        break
                
                # Rise time (10% to 90%)
                if len(output) > 10:
                    start_val = output[0]
                    target_val = final_value
                    rise_range = abs(target_val - start_val)
                    
                    if rise_range > 0:
                        rise_10 = start_val + 0.1 * rise_range
                        rise_90 = start_val + 0.9 * rise_range
                        
                        t_10 = None
                        t_90 = None
                        
                        for i, val in enumerate(output):
                            if t_10 is None and val >= rise_10:
                                t_10 = time[i]
                            if t_90 is None and val >= rise_90:
                                t_90 = time[i]
                                break
                        
                        if t_10 is not None and t_90 is not None:
                            metrics.rise_time = t_90 - t_10
                
                # Overshoot
                if len(output) > 0:
                    peak_value = np.max(output)
                    if peak_value > final_value:
                        metrics.overshoot = (peak_value - final_value) / abs(final_value) * 100
        
        # Control performance
        if 'control' in results:
            control = results['control']
            metrics.control_effort = np.sqrt(np.mean(control**2))
            metrics.max_control = np.max(np.abs(control))
            metrics.control_variance = np.var(control)
        
        # Robustness metrics (simplified)
        metrics.stability_margin = self._compute_stability_margin(results)
        metrics.disturbance_rejection = self._compute_disturbance_rejection(results)
        metrics.noise_sensitivity = self._compute_noise_sensitivity(results)
        
        # Safety metrics
        metrics.safety_violations = len(results.get('safety_violations', []))
        metrics.emergency_stops = 1 if results.get('emergency_stop', False) else 0
        
        return metrics
    
    def _compute_stability_margin(self, results: Dict[str, Any]) -> float:
        """Compute stability margin (simplified)."""
        # Simplified stability margin based on control effort
        if 'control' in results:
            control = results['control']
            return 1.0 / (1.0 + np.sqrt(np.mean(control**2)))
        return 0.0
    
    def _compute_disturbance_rejection(self, results: Dict[str, Any]) -> float:
        """Compute disturbance rejection capability."""
        if 'disturbance' in results and 'output' in results:
            disturbance = results['disturbance']
            output = results['output']
            
            # Simple measure: how much output changes relative to disturbance
            disturbance_rms = np.sqrt(np.mean(disturbance**2))
            output_rms = np.sqrt(np.mean(output**2))
            
            if disturbance_rms > 0:
                return 1.0 - (output_rms / disturbance_rms)
        
        return 0.0
    
    def _compute_noise_sensitivity(self, results: Dict[str, Any]) -> float:
        """Compute noise sensitivity."""
        # Simplified noise sensitivity based on control variance
        if 'control' in results:
            control_variance = np.var(results['control'])
            return 1.0 / (1.0 + control_variance)
        return 0.0
    
    def _aggregate_metrics(self, metrics_list: List[EvaluationMetrics]) -> EvaluationMetrics:
        """Aggregate metrics across multiple scenarios."""
        if not metrics_list:
            return EvaluationMetrics()
        
        # Simple averaging (could be weighted)
        aggregated = EvaluationMetrics()
        
        for metrics in metrics_list:
            aggregated.rmse += metrics.rmse
            aggregated.mae += metrics.mae
            aggregated.max_error += metrics.max_error
            aggregated.steady_state_error += metrics.steady_state_error
            aggregated.settling_time += metrics.settling_time
            aggregated.rise_time += metrics.rise_time
            aggregated.overshoot += metrics.overshoot
            aggregated.peak_time += metrics.peak_time
            aggregated.control_effort += metrics.control_effort
            aggregated.max_control += metrics.max_control
            aggregated.control_variance += metrics.control_variance
            aggregated.stability_margin += metrics.stability_margin
            aggregated.disturbance_rejection += metrics.disturbance_rejection
            aggregated.noise_sensitivity += metrics.noise_sensitivity
            aggregated.safety_violations += metrics.safety_violations
            aggregated.emergency_stops += metrics.emergency_stops
        
        # Average
        n = len(metrics_list)
        for field in aggregated.__dataclass_fields__:
            if field != 'safety_violations' and field != 'emergency_stops':
                setattr(aggregated, field, getattr(aggregated, field) / n)
        
        return aggregated
    
    def create_leaderboard(self) -> pd.DataFrame:
        """Create performance leaderboard."""
        if not self.results:
            return pd.DataFrame()
        
        # Convert results to DataFrame
        data = []
        for controller_name, metrics in self.results.items():
            row = {'Controller': controller_name}
            row.update(metrics.to_dict())
            data.append(row)
        
        df = pd.DataFrame(data)
        
        # Sort by overall performance (weighted combination)
        df['Overall_Score'] = (
            0.3 * (1.0 / (1.0 + df['rmse'])) +  # Tracking
            0.2 * (1.0 / (1.0 + df['settling_time'])) +  # Speed
            0.2 * df['stability_margin'] +  # Robustness
            0.2 * df['disturbance_rejection'] +  # Disturbance rejection
            0.1 * (1.0 / (1.0 + df['control_effort']))  # Efficiency
        )
        
        df = df.sort_values('Overall_Score', ascending=False)
        
        return df
    
    def plot_comparison(self, save_path: Optional[str] = None) -> None:
        """Plot comparison of controllers."""
        if not self.results:
            print("No results to plot. Run evaluations first.")
            return
        
        df = self.create_leaderboard()
        
        # Create subplots
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        # Plot 1: RMSE comparison
        axes[0, 0].bar(df['Controller'], df['rmse'])
        axes[0, 0].set_title('Root Mean Square Error')
        axes[0, 0].set_ylabel('RMSE')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # Plot 2: Settling time comparison
        axes[0, 1].bar(df['Controller'], df['settling_time'])
        axes[0, 1].set_title('Settling Time')
        axes[0, 1].set_ylabel('Time (s)')
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # Plot 3: Control effort comparison
        axes[0, 2].bar(df['Controller'], df['control_effort'])
        axes[0, 2].set_title('Control Effort')
        axes[0, 2].set_ylabel('RMS Control')
        axes[0, 2].tick_params(axis='x', rotation=45)
        
        # Plot 4: Stability margin comparison
        axes[1, 0].bar(df['Controller'], df['stability_margin'])
        axes[1, 0].set_title('Stability Margin')
        axes[1, 0].set_ylabel('Margin')
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        # Plot 5: Disturbance rejection comparison
        axes[1, 1].bar(df['Controller'], df['disturbance_rejection'])
        axes[1, 1].set_title('Disturbance Rejection')
        axes[1, 1].set_ylabel('Rejection Ratio')
        axes[1, 1].tick_params(axis='x', rotation=45)
        
        # Plot 6: Overall score comparison
        axes[1, 2].bar(df['Controller'], df['Overall_Score'])
        axes[1, 2].set_title('Overall Performance Score')
        axes[1, 2].set_ylabel('Score')
        axes[1, 2].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def generate_report(self) -> str:
        """Generate evaluation report."""
        if not self.results:
            return "No evaluation results available."
        
        df = self.create_leaderboard()
        
        report = "Robust Control Systems Evaluation Report\n"
        report += "=" * 50 + "\n\n"
        
        report += f"Number of controllers evaluated: {len(self.results)}\n"
        report += f"System type: {type(self.system).__name__}\n\n"
        
        report += "Performance Rankings:\n"
        report += "-" * 20 + "\n"
        
        for i, (_, row) in enumerate(df.iterrows(), 1):
            report += f"{i}. {row['Controller']}\n"
            report += f"   Overall Score: {row['Overall_Score']:.3f}\n"
            report += f"   RMSE: {row['rmse']:.3f}\n"
            report += f"   Settling Time: {row['settling_time']:.3f}s\n"
            report += f"   Stability Margin: {row['stability_margin']:.3f}\n"
            report += f"   Safety Violations: {row['safety_violations']}\n\n"
        
        # Best performer analysis
        best = df.iloc[0]
        report += f"Best Performer: {best['Controller']}\n"
        report += f"Strengths: "
        
        strengths = []
        if best['rmse'] == df['rmse'].min():
            strengths.append("Low tracking error")
        if best['settling_time'] == df['settling_time'].min():
            strengths.append("Fast response")
        if best['stability_margin'] == df['stability_margin'].max():
            strengths.append("High stability")
        if best['disturbance_rejection'] == df['disturbance_rejection'].max():
            strengths.append("Good disturbance rejection")
        
        report += ", ".join(strengths) + "\n"
        
        return report
