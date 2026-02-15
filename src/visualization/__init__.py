"""Robust Control Systems - Visualization Tools.

This module provides visualization tools for robust control analysis.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from typing import Dict, List, Optional, Tuple, Any
import seaborn as sns

from ..utils import create_assets_directory


def plot_time_response(
    time: np.ndarray,
    reference: np.ndarray,
    output: np.ndarray,
    control: np.ndarray,
    disturbance: Optional[np.ndarray] = None,
    title: str = "System Response",
    save_path: Optional[str] = None
) -> None:
    """Plot time response of the system.
    
    Args:
        time: Time vector
        reference: Reference signal
        output: System output
        control: Control input
        disturbance: Disturbance signal (optional)
        title: Plot title
        save_path: Path to save plot
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    
    # Plot 1: Position tracking
    axes[0, 0].plot(time, reference, 'r--', label='Reference', linewidth=2)
    axes[0, 0].plot(time, output, 'b-', label='Output', linewidth=2)
    axes[0, 0].set_xlabel('Time (s)')
    axes[0, 0].set_ylabel('Position (m)')
    axes[0, 0].set_title('Position Tracking')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # Plot 2: Control input
    axes[0, 1].plot(time, control, 'g-', label='Control', linewidth=2)
    axes[0, 1].set_xlabel('Time (s)')
    axes[0, 1].set_ylabel('Control Input (N)')
    axes[0, 1].set_title('Control Input')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    # Plot 3: Disturbance (if provided)
    if disturbance is not None:
        axes[1, 0].plot(time, disturbance, 'm-', label='Disturbance', linewidth=2)
        axes[1, 0].set_xlabel('Time (s)')
        axes[1, 0].set_ylabel('Disturbance (N)')
        axes[1, 0].set_title('External Disturbance')
        axes[1, 0].legend()
        axes[1, 0].grid(True)
    else:
        axes[1, 0].text(0.5, 0.5, 'No Disturbance', ha='center', va='center', transform=axes[1, 0].transAxes)
        axes[1, 0].set_title('Disturbance')
    
    # Plot 4: Tracking error
    error = reference - output
    axes[1, 1].plot(time, error, 'r-', label='Tracking Error', linewidth=2)
    axes[1, 1].set_xlabel('Time (s)')
    axes[1, 1].set_ylabel('Error (m)')
    axes[1, 1].set_title('Tracking Error')
    axes[1, 1].legend()
    axes[1, 1].grid(True)
    
    plt.suptitle(title, fontsize=16)
    plt.tight_layout()
    
    if save_path:
        create_assets_directory()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def plot_phase_portrait(
    positions: np.ndarray,
    velocities: np.ndarray,
    title: str = "Phase Portrait",
    save_path: Optional[str] = None
) -> None:
    """Plot phase portrait of the system.
    
    Args:
        positions: Position values
        velocities: Velocity values
        title: Plot title
        save_path: Path to save plot
    """
    plt.figure(figsize=(8, 6))
    plt.plot(positions, velocities, 'b-', linewidth=2, label='Trajectory')
    plt.plot(positions[0], velocities[0], 'go', markersize=8, label='Start')
    plt.plot(positions[-1], velocities[-1], 'ro', markersize=8, label='End')
    
    plt.xlabel('Position (m)')
    plt.ylabel('Velocity (m/s)')
    plt.title(title)
    plt.legend()
    plt.grid(True)
    
    if save_path:
        create_assets_directory()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def plot_frequency_response(
    frequencies: np.ndarray,
    magnitude: np.ndarray,
    phase: np.ndarray,
    title: str = "Frequency Response",
    save_path: Optional[str] = None
) -> None:
    """Plot frequency response of the system.
    
    Args:
        frequencies: Frequency vector
        magnitude: Magnitude response
        phase: Phase response
        title: Plot title
        save_path: Path to save plot
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
    
    # Magnitude plot
    ax1.semilogx(frequencies, 20 * np.log10(magnitude))
    ax1.set_xlabel('Frequency (rad/s)')
    ax1.set_ylabel('Magnitude (dB)')
    ax1.set_title('Magnitude Response')
    ax1.grid(True)
    
    # Phase plot
    ax2.semilogx(frequencies, phase * 180 / np.pi)
    ax2.set_xlabel('Frequency (rad/s)')
    ax2.set_ylabel('Phase (degrees)')
    ax2.set_title('Phase Response')
    ax2.grid(True)
    
    plt.suptitle(title, fontsize=16)
    plt.tight_layout()
    
    if save_path:
        create_assets_directory()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def plot_controller_comparison(
    results: Dict[str, Dict[str, Any]],
    metrics: List[str] = None,
    title: str = "Controller Comparison",
    save_path: Optional[str] = None
) -> None:
    """Plot comparison of multiple controllers.
    
    Args:
        results: Dictionary of controller results
        metrics: List of metrics to compare
        title: Plot title
        save_path: Path to save plot
    """
    if metrics is None:
        metrics = ['rmse', 'settling_time', 'control_effort', 'stability_margin']
    
    n_metrics = len(metrics)
    n_controllers = len(results)
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()
    
    controller_names = list(results.keys())
    
    for i, metric in enumerate(metrics):
        if i >= len(axes):
            break
            
        values = [results[name].get(metric, 0) for name in controller_names]
        
        bars = axes[i].bar(controller_names, values)
        axes[i].set_title(f'{metric.replace("_", " ").title()}')
        axes[i].set_ylabel(metric)
        axes[i].tick_params(axis='x', rotation=45)
        
        # Color bars based on performance (lower is better for most metrics)
        if metric in ['rmse', 'settling_time', 'control_effort']:
            colors = plt.cm.RdYlGn_r(np.linspace(0, 1, len(values)))
        else:
            colors = plt.cm.RdYlGn(np.linspace(0, 1, len(values)))
        
        for bar, color in zip(bars, colors):
            bar.set_color(color)
    
    # Hide unused subplots
    for i in range(len(metrics), len(axes)):
        axes[i].set_visible(False)
    
    plt.suptitle(title, fontsize=16)
    plt.tight_layout()
    
    if save_path:
        create_assets_directory()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def plot_robustness_analysis(
    scenarios: Dict[str, Dict[str, float]],
    title: str = "Robustness Analysis",
    save_path: Optional[str] = None
) -> None:
    """Plot robustness analysis across different scenarios.
    
    Args:
        scenarios: Dictionary of scenario results
        title: Plot title
        save_path: Path to save plot
    """
    scenario_names = list(scenarios.keys())
    metrics = ['rmse', 'settling_time', 'stability_margin']
    
    fig, axes = plt.subplots(1, len(metrics), figsize=(15, 5))
    
    for i, metric in enumerate(metrics):
        values = [scenarios[name].get(metric, 0) for name in scenario_names]
        
        bars = axes[i].bar(scenario_names, values)
        axes[i].set_title(f'{metric.replace("_", " ").title()}')
        axes[i].set_ylabel(metric)
        axes[i].tick_params(axis='x', rotation=45)
        
        # Color bars
        colors = plt.cm.viridis(np.linspace(0, 1, len(values)))
        for bar, color in zip(bars, colors):
            bar.set_color(color)
    
    plt.suptitle(title, fontsize=16)
    plt.tight_layout()
    
    if save_path:
        create_assets_directory()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def create_interactive_plot(
    time: np.ndarray,
    reference: np.ndarray,
    output: np.ndarray,
    control: np.ndarray,
    title: str = "Interactive System Response"
) -> go.Figure:
    """Create interactive Plotly plot.
    
    Args:
        time: Time vector
        reference: Reference signal
        output: System output
        control: Control input
        title: Plot title
        
    Returns:
        Plotly figure
    """
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=('Position Tracking', 'Control Input', 'Tracking Error', 'Phase Portrait'),
        specs=[[{"secondary_y": False}, {"secondary_y": False}],
               [{"secondary_y": False}, {"secondary_y": False}]]
    )
    
    # Position tracking
    fig.add_trace(
        go.Scatter(x=time, y=reference, mode='lines', name='Reference',
                  line=dict(dash='dash', color='red')),
        row=1, col=1
    )
    fig.add_trace(
        go.Scatter(x=time, y=output, mode='lines', name='Output',
                  line=dict(color='blue')),
        row=1, col=1
    )
    
    # Control input
    fig.add_trace(
        go.Scatter(x=time, y=control, mode='lines', name='Control',
                  line=dict(color='green')),
        row=1, col=2
    )
    
    # Tracking error
    error = reference - output
    fig.add_trace(
        go.Scatter(x=time, y=error, mode='lines', name='Error',
                  line=dict(color='red')),
        row=2, col=1
    )
    
    # Phase portrait (if we have state information)
    if len(output) > 1:
        # Approximate velocity from position (for demo purposes)
        velocity = np.gradient(output, time)
        fig.add_trace(
            go.Scatter(x=output, y=velocity, mode='lines', name='Trajectory',
                      line=dict(color='orange')),
            row=2, col=2
        )
    
    fig.update_layout(
        height=600,
        title_text=title,
        showlegend=True
    )
    
    return fig


def plot_heatmap(
    data: np.ndarray,
    x_labels: List[str],
    y_labels: List[str],
    title: str = "Performance Heatmap",
    save_path: Optional[str] = None
) -> None:
    """Plot performance heatmap.
    
    Args:
        data: 2D data array
        x_labels: X-axis labels
        y_labels: Y-axis labels
        title: Plot title
        save_path: Path to save plot
    """
    plt.figure(figsize=(10, 8))
    sns.heatmap(data, annot=True, fmt='.3f', cmap='RdYlGn_r',
                xticklabels=x_labels, yticklabels=y_labels)
    plt.title(title)
    plt.tight_layout()
    
    if save_path:
        create_assets_directory()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()
