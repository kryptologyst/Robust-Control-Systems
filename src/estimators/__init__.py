"""Robust Control Systems - State Estimation and Observers.

This module provides state estimation and observer implementations
for robust control systems.
"""

from __future__ import annotations

import numpy as np
from abc import ABC, abstractmethod
from typing import Tuple, Optional, Dict, Any
from scipy.linalg import solve_continuous_are
from scipy.signal import place_poles

from ..systems import SystemModel


class Observer(ABC):
    """Abstract base class for state observers."""
    
    def __init__(self, system: SystemModel) -> None:
        """Initialize observer with system model.
        
        Args:
            system: System model to observe
        """
        self.system = system
        self.estimated_state: np.ndarray = np.zeros(system.state_dim)
        self.is_initialized = False
        
    @abstractmethod
    def design(self) -> None:
        """Design the observer."""
        pass
    
    @abstractmethod
    def update(self, measurement: np.ndarray, control: np.ndarray) -> np.ndarray:
        """Update state estimate.
        
        Args:
            measurement: System measurement
            control: Control input
            
        Returns:
            Updated state estimate
        """
        pass
    
    def reset(self, initial_state: Optional[np.ndarray] = None) -> None:
        """Reset observer state.
        
        Args:
            initial_state: Initial state estimate
        """
        if initial_state is None:
            self.estimated_state = np.zeros(self.system.state_dim)
        else:
            self.estimated_state = initial_state.copy()
        self.is_initialized = False


class LuenbergerObserver(Observer):
    """Luenberger observer implementation."""
    
    def __init__(self, system: SystemModel, poles: Optional[np.ndarray] = None) -> None:
        """Initialize Luenberger observer.
        
        Args:
            system: System model
            poles: Desired observer poles
        """
        super().__init__(system)
        self.poles = poles if poles is not None else np.array([-5, -6])
        self.L: Optional[np.ndarray] = None
        
    def design(self) -> None:
        """Design Luenberger observer using pole placement."""
        if not hasattr(self.system, 'A') or not hasattr(self.system, 'C'):
            raise NotImplementedError("Luenberger observer requires state-space representation")
        
        A = self.system.A
        C = self.system.C
        
        # Place observer poles
        try:
            result = place_poles(A.T, C.T, self.poles)
            self.L = result.gain_matrix.T
        except Exception:
            # Fallback to simple gain
            self.L = np.random.randn(A.shape[0], C.shape[0]) * 0.1
        
        self.is_initialized = True
        
    def update(self, measurement: np.ndarray, control: np.ndarray) -> np.ndarray:
        """Update state estimate using Luenberger observer.
        
        Args:
            measurement: System measurement
            control: Control input
            
        Returns:
            Updated state estimate
        """
        if not self.is_initialized:
            self.design()
        
        if self.L is None:
            raise RuntimeError("Observer not properly designed")
        
        # Predict step
        state_dot = self.system.dynamics(self.estimated_state, control)
        predicted_state = self.estimated_state + state_dot * self.system.params.dt
        
        # Update step
        predicted_output = self.system.output(predicted_state)
        innovation = measurement - predicted_output
        self.estimated_state = predicted_state + self.L @ innovation
        
        return self.estimated_state.copy()


class KalmanFilter(Observer):
    """Kalman filter implementation."""
    
    def __init__(
        self, 
        system: SystemModel,
        process_noise_cov: Optional[np.ndarray] = None,
        measurement_noise_cov: Optional[np.ndarray] = None
    ) -> None:
        """Initialize Kalman filter.
        
        Args:
            system: System model
            process_noise_cov: Process noise covariance matrix
            measurement_noise_cov: Measurement noise covariance matrix
        """
        super().__init__(system)
        
        n = system.state_dim
        m = system.output_dim if hasattr(system, 'output_dim') else 1
        
        self.Q = process_noise_cov if process_noise_cov is not None else np.eye(n) * 0.01
        self.R = measurement_noise_cov if measurement_noise_cov is not None else np.eye(m) * 0.01
        
        self.P: np.ndarray = np.eye(n)  # Covariance matrix
        self.K: Optional[np.ndarray] = None  # Kalman gain
        
    def design(self) -> None:
        """Design Kalman filter."""
        # For continuous-time systems, we would solve the Riccati equation
        # For simplicity, we'll use a constant gain approach
        self.is_initialized = True
        
    def update(self, measurement: np.ndarray, control: np.ndarray) -> np.ndarray:
        """Update state estimate using Kalman filter.
        
        Args:
            measurement: System measurement
            control: Control input
            
        Returns:
            Updated state estimate
        """
        if not self.is_initialized:
            self.design()
        
        # Predict step
        state_dot = self.system.dynamics(self.estimated_state, control)
        predicted_state = self.estimated_state + state_dot * self.system.params.dt
        
        # Predict covariance
        A = self.system.A if hasattr(self.system, 'A') else np.eye(self.system.state_dim)
        predicted_P = self.P + self.Q * self.system.params.dt
        
        # Update step
        C = self.system.C if hasattr(self.system, 'C') else np.eye(self.system.state_dim)
        S = C @ predicted_P @ C.T + self.R
        self.K = predicted_P @ C.T @ np.linalg.inv(S)
        
        predicted_output = self.system.output(predicted_state)
        innovation = measurement - predicted_output
        
        self.estimated_state = predicted_state + self.K @ innovation
        self.P = (np.eye(self.system.state_dim) - self.K @ C) @ predicted_P
        
        return self.estimated_state.copy()


class ExtendedKalmanFilter(Observer):
    """Extended Kalman filter for nonlinear systems."""
    
    def __init__(
        self,
        system: SystemModel,
        process_noise_cov: Optional[np.ndarray] = None,
        measurement_noise_cov: Optional[np.ndarray] = None
    ) -> None:
        """Initialize Extended Kalman filter.
        
        Args:
            system: System model
            process_noise_cov: Process noise covariance matrix
            measurement_noise_cov: Measurement noise covariance matrix
        """
        super().__init__(system)
        
        n = system.state_dim
        m = system.output_dim if hasattr(system, 'output_dim') else 1
        
        self.Q = process_noise_cov if process_noise_cov is not None else np.eye(n) * 0.01
        self.R = measurement_noise_cov if measurement_noise_cov is not None else np.eye(m) * 0.01
        
        self.P: np.ndarray = np.eye(n)  # Covariance matrix
        self.K: Optional[np.ndarray] = None  # Kalman gain
        
    def design(self) -> None:
        """Design Extended Kalman filter."""
        self.is_initialized = True
        
    def _compute_jacobians(self, state: np.ndarray, control: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Compute Jacobian matrices for EKF.
        
        Args:
            state: Current state
            control: Control input
            
        Returns:
            Tuple of (F, H) Jacobian matrices
        """
        # Simplified Jacobian computation using finite differences
        eps = 1e-6
        
        # State Jacobian F
        F = np.zeros((self.system.state_dim, self.system.state_dim))
        for i in range(self.system.state_dim):
            state_plus = state.copy()
            state_plus[i] += eps
            state_minus = state.copy()
            state_minus[i] -= eps
            
            f_plus = self.system.dynamics(state_plus, control)
            f_minus = self.system.dynamics(state_minus, control)
            
            F[:, i] = (f_plus - f_minus) / (2 * eps)
        
        # Output Jacobian H
        H = np.zeros((1, self.system.state_dim))  # Assuming scalar output
        for i in range(self.system.state_dim):
            state_plus = state.copy()
            state_plus[i] += eps
            state_minus = state.copy()
            state_minus[i] -= eps
            
            h_plus = self.system.output(state_plus)
            h_minus = self.system.output(state_minus)
            
            H[0, i] = (h_plus - h_minus) / (2 * eps)
        
        return F, H
        
    def update(self, measurement: np.ndarray, control: np.ndarray) -> np.ndarray:
        """Update state estimate using Extended Kalman filter.
        
        Args:
            measurement: System measurement
            control: Control input
            
        Returns:
            Updated state estimate
        """
        if not self.is_initialized:
            self.design()
        
        # Predict step
        state_dot = self.system.dynamics(self.estimated_state, control)
        predicted_state = self.estimated_state + state_dot * self.system.params.dt
        
        # Compute Jacobians
        F, H = self._compute_jacobians(self.estimated_state, control)
        
        # Predict covariance
        predicted_P = F @ self.P @ F.T + self.Q * self.system.params.dt
        
        # Update step
        S = H @ predicted_P @ H.T + self.R
        self.K = predicted_P @ H.T @ np.linalg.inv(S)
        
        predicted_output = self.system.output(predicted_state)
        innovation = measurement - predicted_output
        
        self.estimated_state = predicted_state + self.K @ innovation
        self.P = (np.eye(self.system.state_dim) - self.K @ H) @ predicted_P
        
        return self.estimated_state.copy()


class DisturbanceObserver(Observer):
    """Disturbance observer for estimating external disturbances."""
    
    def __init__(
        self,
        system: SystemModel,
        disturbance_model_order: int = 1,
        observer_gain: float = 10.0
    ) -> None:
        """Initialize disturbance observer.
        
        Args:
            system: System model
            disturbance_model_order: Order of disturbance model
            observer_gain: Observer gain parameter
        """
        super().__init__(system)
        self.disturbance_model_order = disturbance_model_order
        self.observer_gain = observer_gain
        
        # Extended state includes disturbance
        self.extended_state_dim = system.state_dim + system.control_dim
        self.estimated_disturbance: np.ndarray = np.zeros(system.control_dim)
        
        self.L: Optional[np.ndarray] = None
        
    def design(self) -> None:
        """Design disturbance observer."""
        if not hasattr(self.system, 'A') or not hasattr(self.system, 'B'):
            raise NotImplementedError("Disturbance observer requires state-space representation")
        
        # Extended system: [x; d] where d is disturbance
        n = self.system.state_dim
        m = self.system.control_dim
        
        A_ext = np.block([
            [self.system.A, self.system.B],
            [np.zeros((m, n)), np.zeros((m, m))]
        ])
        
        C_ext = np.block([self.system.C, np.zeros((1, m))])
        
        # Design observer gain (simplified)
        desired_poles = np.array([-self.observer_gain] * (n + m))
        try:
            result = place_poles(A_ext.T, C_ext.T, desired_poles)
            self.L = result.gain_matrix.T
        except Exception:
            # Fallback
            self.L = np.random.randn(n + m, 1) * 0.1
        
        self.is_initialized = True
        
    def update(self, measurement: np.ndarray, control: np.ndarray) -> np.ndarray:
        """Update state and disturbance estimates.
        
        Args:
            measurement: System measurement
            control: Control input
            
        Returns:
            Updated state estimate
        """
        if not self.is_initialized:
            self.design()
        
        if self.L is None:
            raise RuntimeError("Observer not properly designed")
        
        # Extended state
        extended_state = np.concatenate([self.estimated_state, self.estimated_disturbance])
        
        # Predict step
        state_dot = self.system.dynamics(self.estimated_state, control)
        extended_state_dot = np.concatenate([state_dot, np.zeros(self.system.control_dim)])
        predicted_extended_state = extended_state + extended_state_dot * self.system.params.dt
        
        # Update step
        predicted_output = self.system.output(predicted_extended_state[:self.system.state_dim])
        innovation = measurement - predicted_output
        
        updated_extended_state = predicted_extended_state + self.L @ innovation
        
        self.estimated_state = updated_extended_state[:self.system.state_dim]
        self.estimated_disturbance = updated_extended_state[self.system.state_dim:]
        
        return self.estimated_state.copy()
    
    def get_disturbance_estimate(self) -> np.ndarray:
        """Get current disturbance estimate.
        
        Returns:
            Disturbance estimate
        """
        return self.estimated_disturbance.copy()


def create_observer(observer_type: str, system: SystemModel, **kwargs) -> Observer:
    """Factory function to create observers.
    
    Args:
        observer_type: Type of observer
        system: System model
        **kwargs: Additional observer parameters
        
    Returns:
        Observer instance
        
    Raises:
        ValueError: If observer_type is not supported
    """
    if observer_type == "luenberger":
        return LuenbergerObserver(system, **kwargs)
    elif observer_type == "kalman":
        return KalmanFilter(system, **kwargs)
    elif observer_type == "extended_kalman":
        return ExtendedKalmanFilter(system, **kwargs)
    elif observer_type == "disturbance":
        return DisturbanceObserver(system, **kwargs)
    else:
        raise ValueError(f"Unsupported observer type: {observer_type}")
