"""Robust Control Systems - Core System Models.

This module contains system models and dynamics for robust control applications.
"""

from __future__ import annotations

import numpy as np
from abc import ABC, abstractmethod
from typing import Tuple, Optional, Dict, Any
from dataclasses import dataclass


@dataclass
class SystemParameters:
    """Parameters for system models."""
    
    mass: float = 1.0
    spring: float = 2.0
    damping: float = 0.5
    dt: float = 0.01
    
    def __post_init__(self) -> None:
        """Validate parameters after initialization."""
        if self.mass <= 0:
            raise ValueError("Mass must be positive")
        if self.spring <= 0:
            raise ValueError("Spring constant must be positive")
        if self.damping < 0:
            raise ValueError("Damping coefficient must be non-negative")
        if self.dt <= 0:
            raise ValueError("Time step must be positive")


class SystemModel(ABC):
    """Abstract base class for system models."""
    
    def __init__(self, params: SystemParameters) -> None:
        """Initialize system model with parameters.
        
        Args:
            params: System parameters including mass, spring, damping, etc.
        """
        self.params = params
        self.state: np.ndarray = np.zeros(self.state_dim)
        self.time: float = 0.0
        
    @property
    @abstractmethod
    def state_dim(self) -> int:
        """Return the dimension of the state vector."""
        pass
    
    @property
    @abstractmethod
    def control_dim(self) -> int:
        """Return the dimension of the control input vector."""
        pass
    
    @abstractmethod
    def dynamics(self, state: np.ndarray, control: np.ndarray) -> np.ndarray:
        """Compute system dynamics.
        
        Args:
            state: Current state vector
            control: Control input vector
            
        Returns:
            State derivative vector
        """
        pass
    
    @abstractmethod
    def output(self, state: np.ndarray) -> np.ndarray:
        """Compute system output.
        
        Args:
            state: Current state vector
            
        Returns:
            Output vector
        """
        pass
    
    def step(self, control: np.ndarray, dt: Optional[float] = None) -> np.ndarray:
        """Integrate system dynamics one time step.
        
        Args:
            control: Control input vector
            dt: Time step (uses default if None)
            
        Returns:
            New state vector
        """
        if dt is None:
            dt = self.params.dt
            
        # Integrate dynamics using Euler method
        state_dot = self.dynamics(self.state, control)
        self.state = self.state + state_dot * dt
        self.time += dt
        
        return self.state.copy()
    
    def reset(self, initial_state: Optional[np.ndarray] = None) -> None:
        """Reset system to initial state.
        
        Args:
            initial_state: Initial state vector (zeros if None)
        """
        if initial_state is None:
            self.state = np.zeros(self.state_dim)
        else:
            if len(initial_state) != self.state_dim:
                raise ValueError(f"Initial state dimension {len(initial_state)} "
                               f"does not match system state dimension {self.state_dim}")
            self.state = initial_state.copy()
        self.time = 0.0


class MassSpringDamper(SystemModel):
    """Mass-spring-damper system model.
    
    This is a second-order system with state [position, velocity] and
    dynamics: m*x'' + c*x' + k*x = u
    """
    
    def __init__(self, params: SystemParameters) -> None:
        """Initialize mass-spring-damper system.
        
        Args:
            params: System parameters including mass, spring, damping
        """
        super().__init__(params)
        
        # System matrices for state-space representation
        # x' = A*x + B*u
        self.A = np.array([
            [0, 1],
            [-self.params.spring / self.params.mass, 
             -self.params.damping / self.params.mass]
        ])
        self.B = np.array([[0], [1 / self.params.mass]])
        self.C = np.array([[1, 0]])  # Output is position
        
    @property
    def state_dim(self) -> int:
        """Return state dimension (position, velocity)."""
        return 2
    
    @property
    def control_dim(self) -> int:
        """Return control dimension (force)."""
        return 1
    
    def dynamics(self, state: np.ndarray, control: np.ndarray) -> np.ndarray:
        """Compute mass-spring-damper dynamics.
        
        Args:
            state: State vector [position, velocity]
            control: Control input [force]
            
        Returns:
            State derivative [velocity, acceleration]
        """
        if len(state) != self.state_dim:
            raise ValueError(f"State dimension {len(state)} does not match {self.state_dim}")
        if len(control) != self.control_dim:
            raise ValueError(f"Control dimension {len(control)} does not match {self.control_dim}")
            
        return self.A @ state + self.B @ control
    
    def output(self, state: np.ndarray) -> np.ndarray:
        """Compute system output (position).
        
        Args:
            state: State vector [position, velocity]
            
        Returns:
            Output vector [position]
        """
        return self.C @ state
    
    def add_disturbance(self, disturbance: np.ndarray) -> None:
        """Add external disturbance to the system.
        
        Args:
            disturbance: Disturbance force
        """
        if len(disturbance) != self.control_dim:
            raise ValueError(f"Disturbance dimension {len(disturbance)} "
                           f"does not match control dimension {self.control_dim}")
        
        # Add disturbance as additional control input
        self.state = self.state + self.B @ disturbance * self.params.dt


class TwoLinkArm(SystemModel):
    """Two-link robotic arm system model.
    
    This system models a two-link planar arm with revolute joints.
    State: [theta1, theta2, omega1, omega2] (joint angles and velocities)
    Control: [tau1, tau2] (joint torques)
    """
    
    def __init__(self, params: SystemParameters) -> None:
        """Initialize two-link arm system.
        
        Args:
            params: System parameters (mass, spring, damping used for link properties)
        """
        super().__init__(params)
        
        # Link properties
        self.l1 = 1.0  # Length of first link
        self.l2 = 0.8  # Length of second link
        self.m1 = self.params.mass  # Mass of first link
        self.m2 = self.params.mass * 0.8  # Mass of second link
        self.I1 = self.m1 * self.l1**2 / 12  # Moment of inertia of first link
        self.I2 = self.m2 * self.l2**2 / 12  # Moment of inertia of second link
        
        # Gravity
        self.g = 9.81
        
    @property
    def state_dim(self) -> int:
        """Return state dimension (theta1, theta2, omega1, omega2)."""
        return 4
    
    @property
    def control_dim(self) -> int:
        """Return control dimension (tau1, tau2)."""
        return 2
    
    def dynamics(self, state: np.ndarray, control: np.ndarray) -> np.ndarray:
        """Compute two-link arm dynamics.
        
        Args:
            state: State vector [theta1, theta2, omega1, omega2]
            control: Control input [tau1, tau2]
            
        Returns:
            State derivative [omega1, omega2, alpha1, alpha2]
        """
        if len(state) != self.state_dim:
            raise ValueError(f"State dimension {len(state)} does not match {self.state_dim}")
        if len(control) != self.control_dim:
            raise ValueError(f"Control dimension {len(control)} does not match {self.control_dim}")
        
        theta1, theta2, omega1, omega2 = state
        tau1, tau2 = control
        
        # Compute inertia matrix M(q)
        c2 = np.cos(theta2)
        s2 = np.sin(theta2)
        
        m11 = self.I1 + self.I2 + self.m2 * self.l1**2 + 2 * self.m2 * self.l1 * self.l2/2 * c2
        m12 = self.I2 + self.m2 * self.l1 * self.l2/2 * c2
        m21 = m12
        m22 = self.I2
        
        M = np.array([[m11, m12], [m21, m22]])
        
        # Compute Coriolis and centrifugal terms C(q, qdot)
        c11 = -self.m2 * self.l1 * self.l2/2 * s2 * omega2
        c12 = -self.m2 * self.l1 * self.l2/2 * s2 * (omega1 + omega2)
        c21 = self.m2 * self.l1 * self.l2/2 * s2 * omega1
        c22 = 0
        
        C = np.array([[c11, c12], [c21, c22]])
        
        # Compute gravity terms G(q)
        g1 = (self.m1 * self.l1/2 + self.m2 * self.l1) * self.g * np.cos(theta1) + \
             self.m2 * self.l2/2 * self.g * np.cos(theta1 + theta2)
        g2 = self.m2 * self.l2/2 * self.g * np.cos(theta1 + theta2)
        
        G = np.array([g1, g2])
        
        # Compute accelerations: M * qddot = tau - C * qdot - G
        qdot = np.array([omega1, omega2])
        qddot = np.linalg.solve(M, control - C @ qdot - G)
        
        return np.array([omega1, omega2, qddot[0], qddot[1]])
    
    def output(self, state: np.ndarray) -> np.ndarray:
        """Compute end-effector position.
        
        Args:
            state: State vector [theta1, theta2, omega1, omega2]
            
        Returns:
            End-effector position [x, y]
        """
        theta1, theta2 = state[:2]
        
        x = self.l1 * np.cos(theta1) + self.l2 * np.cos(theta1 + theta2)
        y = self.l1 * np.sin(theta1) + self.l2 * np.sin(theta1 + theta2)
        
        return np.array([x, y])


def create_system(system_type: str, params: SystemParameters) -> SystemModel:
    """Factory function to create system models.
    
    Args:
        system_type: Type of system ('mass_spring_damper', 'two_link_arm')
        params: System parameters
        
    Returns:
        System model instance
        
    Raises:
        ValueError: If system_type is not supported
    """
    if system_type == "mass_spring_damper":
        return MassSpringDamper(params)
    elif system_type == "two_link_arm":
        return TwoLinkArm(params)
    else:
        raise ValueError(f"Unsupported system type: {system_type}")
