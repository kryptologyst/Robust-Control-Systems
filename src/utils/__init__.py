"""Robust Control Systems - Utility Functions.

This module contains utility functions for robust control applications.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, Optional, List, Dict, Any
import json
import yaml
from pathlib import Path


def set_random_seed(seed: int = 42) -> None:
    """Set random seed for reproducibility.
    
    Args:
        seed: Random seed value
    """
    np.random.seed(seed)
    # Note: In a full implementation, you would also set seeds for other libraries
    # like torch, tensorflow, etc.


def normalize_vector(vec: np.ndarray, norm: float = 1.0) -> np.ndarray:
    """Normalize a vector to specified norm.
    
    Args:
        vec: Input vector
        norm: Target norm value
        
    Returns:
        Normalized vector
    """
    current_norm = np.linalg.norm(vec)
    if current_norm == 0:
        return vec
    return vec * (norm / current_norm)


def saturate(value: float, min_val: float, max_val: float) -> float:
    """Saturate a value between min and max bounds.
    
    Args:
        value: Input value
        min_val: Minimum bound
        max_val: Maximum bound
        
    Returns:
        Saturated value
    """
    return np.clip(value, min_val, max_val)


def deadzone(value: float, threshold: float) -> float:
    """Apply deadzone to a value.
    
    Args:
        value: Input value
        threshold: Deadzone threshold
        
    Returns:
        Value with deadzone applied
    """
    if abs(value) < threshold:
        return 0.0
    return value - np.sign(value) * threshold


def low_pass_filter(
    input_signal: np.ndarray, 
    previous_output: float, 
    cutoff_freq: float, 
    dt: float
) -> float:
    """Apply low-pass filter to input signal.
    
    Args:
        input_signal: Current input value
        previous_output: Previous filter output
        cutoff_freq: Cutoff frequency in Hz
        dt: Time step
        
    Returns:
        Filtered output
    """
    alpha = dt * cutoff_freq / (1 + dt * cutoff_freq)
    return alpha * input_signal + (1 - alpha) * previous_output


def compute_rmse(signal1: np.ndarray, signal2: np.ndarray) -> float:
    """Compute root mean square error between two signals.
    
    Args:
        signal1: First signal
        signal2: Second signal
        
    Returns:
        RMSE value
    """
    return np.sqrt(np.mean((signal1 - signal2)**2))


def compute_mae(signal1: np.ndarray, signal2: np.ndarray) -> float:
    """Compute mean absolute error between two signals.
    
    Args:
        signal1: First signal
        signal2: Second signal
        
    Returns:
        MAE value
    """
    return np.mean(np.abs(signal1 - signal2))


def find_settling_time(
    signal: np.ndarray, 
    time: np.ndarray, 
    final_value: float, 
    threshold: float = 0.02
) -> float:
    """Find settling time of a signal.
    
    Args:
        signal: Signal values
        time: Time vector
        final_value: Final steady-state value
        threshold: Settling threshold (percentage)
        
    Returns:
        Settling time
    """
    settling_threshold = threshold * abs(final_value)
    
    for i, val in enumerate(signal):
        if abs(val - final_value) < settling_threshold:
            return time[i]
    
    return time[-1]  # Return final time if not settled


def find_rise_time(
    signal: np.ndarray, 
    time: np.ndarray, 
    start_value: float, 
    final_value: float
) -> float:
    """Find rise time of a signal (10% to 90%).
    
    Args:
        signal: Signal values
        time: Time vector
        start_value: Initial value
        final_value: Final value
        
    Returns:
        Rise time
    """
    rise_range = abs(final_value - start_value)
    if rise_range == 0:
        return 0.0
    
    rise_10 = start_value + 0.1 * rise_range
    rise_90 = start_value + 0.9 * rise_range
    
    t_10 = None
    t_90 = None
    
    for i, val in enumerate(signal):
        if t_10 is None and val >= rise_10:
            t_10 = time[i]
        if t_90 is None and val >= rise_90:
            t_90 = time[i]
            break
    
    if t_10 is not None and t_90 is not None:
        return t_90 - t_10
    
    return 0.0


def compute_overshoot(signal: np.ndarray, final_value: float) -> float:
    """Compute overshoot percentage.
    
    Args:
        signal: Signal values
        final_value: Final steady-state value
        
    Returns:
        Overshoot percentage
    """
    peak_value = np.max(signal)
    if peak_value > final_value and final_value != 0:
        return (peak_value - final_value) / abs(final_value) * 100
    return 0.0


def save_results(results: Dict[str, Any], filepath: str) -> None:
    """Save simulation results to file.
    
    Args:
        results: Results dictionary
        filepath: Output file path
    """
    # Convert numpy arrays to lists for JSON serialization
    serializable_results = {}
    for key, value in results.items():
        if isinstance(value, np.ndarray):
            serializable_results[key] = value.tolist()
        elif isinstance(value, dict):
            serializable_results[key] = {}
            for subkey, subvalue in value.items():
                if isinstance(subvalue, np.ndarray):
                    serializable_results[key][subkey] = subvalue.tolist()
                else:
                    serializable_results[key][subkey] = subvalue
        else:
            serializable_results[key] = value
    
    with open(filepath, 'w') as f:
        json.dump(serializable_results, f, indent=2)


def load_results(filepath: str) -> Dict[str, Any]:
    """Load simulation results from file.
    
    Args:
        filepath: Input file path
        
    Returns:
        Results dictionary
    """
    with open(filepath, 'r') as f:
        return json.load(f)


def save_config(config: Dict[str, Any], filepath: str) -> None:
    """Save configuration to YAML file.
    
    Args:
        config: Configuration dictionary
        filepath: Output file path
    """
    with open(filepath, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, indent=2)


def load_config(filepath: str) -> Dict[str, Any]:
    """Load configuration from YAML file.
    
    Args:
        filepath: Input file path
        
    Returns:
        Configuration dictionary
    """
    with open(filepath, 'r') as f:
        return yaml.safe_load(f)


def create_assets_directory() -> None:
    """Create assets directory if it doesn't exist."""
    Path("assets").mkdir(exist_ok=True)


def format_time(seconds: float) -> str:
    """Format time duration in human-readable format.
    
    Args:
        seconds: Time in seconds
        
    Returns:
        Formatted time string
    """
    if seconds < 1:
        return f"{seconds*1000:.1f} ms"
    elif seconds < 60:
        return f"{seconds:.2f} s"
    elif seconds < 3600:
        minutes = int(seconds // 60)
        secs = seconds % 60
        return f"{minutes}m {secs:.1f}s"
    else:
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = seconds % 60
        return f"{hours}h {minutes}m {secs:.1f}s"


def print_progress_bar(iteration: int, total: int, prefix: str = '', suffix: str = '', length: int = 50) -> None:
    """Print progress bar.
    
    Args:
        iteration: Current iteration
        total: Total iterations
        prefix: Prefix string
        suffix: Suffix string
        length: Bar length
    """
    percent = ("{0:.1f}").format(100 * (iteration / float(total)))
    filled_length = int(length * iteration // total)
    bar = '█' * filled_length + '-' * (length - filled_length)
    print(f'\r{prefix} |{bar}| {percent}% {suffix}', end='\r')
    
    if iteration == total:
        print()


class Timer:
    """Simple timer context manager."""
    
    def __init__(self, name: str = "Operation"):
        """Initialize timer.
        
        Args:
            name: Timer name
        """
        self.name = name
        self.start_time = None
        self.end_time = None
    
    def __enter__(self):
        """Start timer."""
        self.start_time = time.time()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Stop timer and print duration."""
        self.end_time = time.time()
        duration = self.end_time - self.start_time
        print(f"{self.name} completed in {format_time(duration)}")
    
    @property
    def elapsed(self) -> float:
        """Get elapsed time."""
        if self.start_time is None:
            return 0.0
        end_time = self.end_time if self.end_time is not None else time.time()
        return end_time - self.start_time
