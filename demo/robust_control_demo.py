"""Robust Control Systems - Interactive Demo.

This module provides an interactive Streamlit demo for exploring
robust control systems.
"""

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from typing import Dict, List, Optional
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

from ..systems import SystemModel, SystemParameters, create_system
from ..controllers import Controller, create_controller
from ..simulation import ControlSimulator, SimulationConfig
from ..evaluation import ControlEvaluator


def main():
    """Main Streamlit application."""
    st.set_page_config(
        page_title="Robust Control Systems Demo",
        page_icon="🤖",
        layout="wide"
    )
    
    st.title("🤖 Robust Control Systems Demo")
    st.markdown("**Interactive exploration of robust control algorithms for robotics**")
    
    # Sidebar for configuration
    with st.sidebar:
        st.header("Configuration")
        
        # System selection
        system_type = st.selectbox(
            "System Type",
            ["mass_spring_damper", "two_link_arm"],
            help="Choose the system to control"
        )
        
        # System parameters
        st.subheader("System Parameters")
        mass = st.slider("Mass", 0.1, 5.0, 1.0, 0.1)
        spring = st.slider("Spring Constant", 0.1, 10.0, 2.0, 0.1)
        damping = st.slider("Damping Coefficient", 0.0, 2.0, 0.5, 0.01)
        
        # Controller selection
        st.subheader("Controller")
        controller_type = st.selectbox(
            "Controller Type",
            ["h_infinity", "robust_pid", "disturbance_observer"],
            help="Choose the control algorithm"
        )
        
        # Controller parameters
        if controller_type == "h_infinity":
            gamma = st.slider("H∞ Performance Level (γ)", 0.1, 5.0, 1.0, 0.1)
            controller_params = {"gamma": gamma}
        elif controller_type == "robust_pid":
            kp = st.slider("Proportional Gain (Kp)", 0.1, 10.0, 1.0, 0.1)
            ki = st.slider("Integral Gain (Ki)", 0.0, 2.0, 0.1, 0.01)
            kd = st.slider("Derivative Gain (Kd)", 0.0, 1.0, 0.01, 0.001)
            controller_params = {"kp": kp, "ki": ki, "kd": kd}
        else:
            observer_gain = st.slider("Observer Gain", 1.0, 50.0, 10.0, 1.0)
            controller_params = {"observer_gain": observer_gain}
        
        # Simulation parameters
        st.subheader("Simulation")
        t_final = st.slider("Simulation Time (s)", 1.0, 20.0, 10.0, 0.5)
        dt = st.slider("Time Step (s)", 0.001, 0.1, 0.01, 0.001)
        
        # Disturbance settings
        add_disturbance = st.checkbox("Add Disturbance", value=True)
        disturbance_type = st.selectbox("Disturbance Type", ["step", "sinusoid", "random"])
        disturbance_magnitude = st.slider("Disturbance Magnitude", 0.0, 2.0, 0.5, 0.1)
        
        # Reference settings
        reference_type = st.selectbox("Reference Type", ["step", "sinusoid", "ramp"])
        reference_value = st.slider("Reference Value", -2.0, 2.0, 1.0, 0.1)
        
        # Safety settings
        st.subheader("Safety")
        max_velocity = st.slider("Max Velocity", 0.1, 10.0, 5.0, 0.1)
        max_control = st.slider("Max Control Effort", 0.1, 20.0, 10.0, 0.1)
    
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.header("Simulation Results")
        
        # Create system and controller
        try:
            params = SystemParameters(mass=mass, spring=spring, damping=damping, dt=dt)
            system = create_system(system_type, params)
            controller = create_controller(controller_type, system, **controller_params)
            
            # Create simulation configuration
            config = SimulationConfig(
                t_final=t_final,
                dt=dt,
                add_disturbance=add_disturbance,
                disturbance_type=disturbance_type,
                disturbance_magnitude=disturbance_magnitude,
                reference_type=reference_type,
                reference_value=reference_value,
                safety_limits={
                    'max_velocity': max_velocity,
                    'max_control': max_control
                }
            )
            
            # Run simulation
            simulator = ControlSimulator(system, controller, config)
            results = simulator.run()
            
            # Plot results
            plot_simulation_results(results)
            
        except Exception as e:
            st.error(f"Simulation failed: {str(e)}")
    
    with col2:
        st.header("Performance Metrics")
        
        if 'results' in locals():
            display_metrics(results)
        
        st.header("Controller Info")
        if 'controller' in locals():
            display_controller_info(controller)


def plot_simulation_results(results: Dict[str, np.ndarray]) -> None:
    """Plot simulation results using Plotly."""
    time = results['time']
    
    # Create subplots
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=('Position Tracking', 'Control Input', 'Disturbance', 'Phase Portrait'),
        specs=[[{"secondary_y": False}, {"secondary_y": False}],
               [{"secondary_y": False}, {"secondary_y": False}]]
    )
    
    # Plot 1: Position tracking
    reference = results['reference'].flatten()
    output = results['output'].flatten()
    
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
    
    # Plot 2: Control input
    control = results['control'].flatten()
    fig.add_trace(
        go.Scatter(x=time, y=control, mode='lines', name='Control',
                  line=dict(color='green')),
        row=1, col=2
    )
    
    # Plot 3: Disturbance
    disturbance = results['disturbance'].flatten()
    fig.add_trace(
        go.Scatter(x=time, y=disturbance, mode='lines', name='Disturbance',
                  line=dict(color='purple')),
        row=2, col=1
    )
    
    # Plot 4: Phase portrait
    if len(results['state']) > 0 and len(results['state'][0]) >= 2:
        positions = [s[0] for s in results['state']]
        velocities = [s[1] for s in results['state']]
        fig.add_trace(
            go.Scatter(x=positions, y=velocities, mode='lines', name='Trajectory',
                      line=dict(color='orange')),
            row=2, col=2
        )
    
    # Update layout
    fig.update_layout(
        height=600,
        showlegend=True,
        title_text="Simulation Results"
    )
    
    # Update axes labels
    fig.update_xaxes(title_text="Time (s)", row=1, col=1)
    fig.update_yaxes(title_text="Position (m)", row=1, col=1)
    fig.update_xaxes(title_text="Time (s)", row=1, col=2)
    fig.update_yaxes(title_text="Control (N)", row=1, col=2)
    fig.update_xaxes(title_text="Time (s)", row=2, col=1)
    fig.update_yaxes(title_text="Disturbance (N)", row=2, col=1)
    fig.update_xaxes(title_text="Position (m)", row=2, col=2)
    fig.update_yaxes(title_text="Velocity (m/s)", row=2, col=2)
    
    st.plotly_chart(fig, use_container_width=True)


def display_metrics(results: Dict[str, np.ndarray]) -> None:
    """Display performance metrics."""
    metrics = results.get('metrics', {})
    
    # Create metrics DataFrame
    metrics_data = {
        'Metric': ['RMSE', 'Max Error', 'Settling Time', 'Control Effort', 'Max Control'],
        'Value': [
            f"{metrics.get('rmse', 0):.3f}",
            f"{metrics.get('max_error', 0):.3f}",
            f"{metrics.get('settling_time', 0):.3f} s",
            f"{metrics.get('control_effort', 0):.3f}",
            f"{metrics.get('max_control', 0):.3f}"
        ]
    }
    
    df = pd.DataFrame(metrics_data)
    st.dataframe(df, use_container_width=True)
    
    # Safety information
    safety_violations = results.get('safety_violations', [])
    emergency_stop = results.get('emergency_stop', False)
    
    if safety_violations:
        st.warning(f"⚠️ {len(safety_violations)} safety violations detected")
        with st.expander("Safety Violations"):
            for violation in safety_violations:
                st.text(violation)
    
    if emergency_stop:
        st.error("🚨 Emergency stop activated!")


def display_controller_info(controller: Controller) -> None:
    """Display controller information."""
    st.subheader(f"{type(controller).__name__}")
    
    # Controller parameters
    if hasattr(controller, 'gamma'):
        st.metric("H∞ Performance Level (γ)", f"{controller.gamma:.2f}")
    
    if hasattr(controller, 'kp'):
        st.metric("Proportional Gain (Kp)", f"{controller.kp:.2f}")
        st.metric("Integral Gain (Ki)", f"{controller.ki:.2f}")
        st.metric("Derivative Gain (Kd)", f"{controller.kd:.2f}")
    
    if hasattr(controller, 'observer_gain'):
        st.metric("Observer Gain", f"{controller.observer_gain:.2f}")
    
    # Controller status
    status = "✅ Initialized" if controller.is_initialized else "❌ Not Initialized"
    st.metric("Status", status)


def benchmark_page():
    """Benchmark multiple controllers."""
    st.header("Controller Benchmark")
    
    # Controller selection
    controllers_to_test = st.multiselect(
        "Select Controllers to Benchmark",
        ["h_infinity", "robust_pid", "disturbance_observer"],
        default=["h_infinity", "robust_pid"]
    )
    
    if st.button("Run Benchmark"):
        # Create system
        params = SystemParameters()
        system = create_system("mass_spring_damper", params)
        
        # Create controllers
        controllers = []
        for controller_type in controllers_to_test:
            controller = create_controller(controller_type, system)
            controllers.append(controller)
        
        # Run evaluation
        evaluator = ControlEvaluator(system)
        config = SimulationConfig()
        
        progress_bar = st.progress(0)
        for i, controller in enumerate(controllers):
            evaluator.evaluate_controller(controller, config)
            progress_bar.progress((i + 1) / len(controllers))
        
        # Display results
        leaderboard = evaluator.create_leaderboard()
        st.subheader("Performance Leaderboard")
        st.dataframe(leaderboard, use_container_width=True)
        
        # Generate report
        report = evaluator.generate_report()
        st.subheader("Evaluation Report")
        st.text(report)


if __name__ == "__main__":
    # Add navigation
    page = st.sidebar.selectbox(
        "Select Page",
        ["Demo", "Benchmark"]
    )
    
    if page == "Demo":
        main()
    else:
        benchmark_page()
