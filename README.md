# Robust Control Systems

**DISCLAIMER: This software is for research and educational purposes only. Do not use on real hardware without expert review and proper safety measures.**

A comprehensive implementation of robust control systems for robotics, focusing on H∞ control methods for handling uncertainties and disturbances in robotic systems.

## Features

- **H∞ Control Implementation**: Complete H∞ control design with Riccati equation solving
- **Robust Control Variants**: Multiple robust control methods including μ-synthesis and disturbance observers
- **Simulation Environment**: PyBullet integration for realistic robot simulation
- **Performance Evaluation**: Comprehensive metrics and leaderboard for control performance
- **Interactive Demos**: Streamlit-based visualization and analysis tools
- **ROS 2 Integration**: Optional ROS 2 support for real robot deployment
- **Safety Features**: Built-in safety limits and emergency stop capabilities

## Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/kryptologyst/Robust-Control-Systems.git
cd Robust-Control-Systems

# Install dependencies
pip install -e .

# Optional: Install ROS 2 dependencies
pip install -e ".[ros2]"

# Optional: Install learning dependencies
pip install -e ".[learning]"
```

### Basic Usage

```python
from src.controllers import HInfinityController
from src.systems import MassSpringDamper
from src.simulation import ControlSimulator

# Define system dynamics
system = MassSpringDamper(mass=1.0, spring=2.0, damping=0.5)

# Design H∞ controller
controller = HInfinityController(system, gamma=1.0)

# Run simulation
simulator = ControlSimulator(system, controller)
results = simulator.run(t_final=10.0, dt=0.01)

# Visualize results
simulator.plot_results()
```

### Interactive Demo

```bash
# Launch Streamlit demo
streamlit run demo/robust_control_demo.py
```

## Project Structure

```
src/
├── controllers/          # Control algorithms (H∞, μ-synthesis, etc.)
├── systems/             # System models and dynamics
├── estimators/          # State estimation and observers
├── simulation/          # Simulation environment and tools
├── evaluation/          # Performance metrics and evaluation
├── utils/              # Utility functions and helpers
└── visualization/       # Plotting and visualization tools

robots/
├── urdf/               # Robot descriptions
├── meshes/             # 3D models
└── config/             # Robot-specific configurations

launch/                 # ROS 2 launch files
config/                 # Configuration files (YAML)
data/                   # Datasets and recorded data
scripts/                # Utility scripts
notebooks/              # Jupyter notebooks for analysis
tests/                  # Unit tests
assets/                 # Generated plots, videos, and artifacts
demo/                   # Interactive demos
```

## Control Methods

### H∞ Control
- **Purpose**: Minimize worst-case performance under uncertainties
- **Applications**: Robust tracking, disturbance rejection
- **Implementation**: Riccati equation solving, state feedback

### μ-Synthesis
- **Purpose**: Handle structured uncertainties
- **Applications**: Multi-variable robust control
- **Implementation**: D-K iteration, structured singular values

### Disturbance Observers
- **Purpose**: Estimate and compensate for external disturbances
- **Applications**: Force control, vibration suppression
- **Implementation**: Extended state observers, feedforward compensation

## Performance Metrics

### Control Performance
- **Tracking Error**: RMSE of position/velocity tracking
- **Settling Time**: Time to reach 2% of final value
- **Overshoot**: Maximum overshoot percentage
- **Control Effort**: RMS control input magnitude
- **Robustness Margins**: Gain and phase margins

### Robustness Analysis
- **Stability Margins**: Minimum distance to instability
- **Performance Degradation**: Worst-case performance loss
- **Disturbance Rejection**: Attenuation at different frequencies
- **Uncertainty Handling**: Performance under model variations

## Safety Features

- **Velocity Limits**: Maximum velocity constraints
- **Effort Limits**: Maximum control input constraints
- **Emergency Stop**: Immediate system shutdown capability
- **Safety Monitoring**: Real-time safety constraint checking
- **Dry-run Mode**: Simulation-only operation for testing

## Configuration

Configuration is managed through YAML files in the `config/` directory:

```yaml
# config/default.yaml
system:
  type: "mass_spring_damper"
  mass: 1.0
  spring: 2.0
  damping: 0.5

controller:
  type: "h_infinity"
  gamma: 1.0
  Q: [[1.0, 0.0], [0.0, 1.0]]
  R: [[1.0]]

simulation:
  dt: 0.01
  t_final: 10.0
  disturbance: true
  noise_level: 0.1
```

## Examples

### Basic H∞ Control
```python
# See examples/basic_h_infinity.py
```

### Robust Tracking Control
```python
# See examples/robust_tracking.py
```

### Disturbance Rejection
```python
# See examples/disturbance_rejection.py
```

## Testing

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=src

# Run specific test file
pytest tests/test_controllers.py
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Ensure all tests pass
6. Submit a pull request

## License

MIT License - see LICENSE file for details.

## Citation

If you use this software in your research, please cite:

```bibtex
@software{robust_control_systems,
  title={Robust Control Systems for Robotics},
  author={Kryptologyst},
  year={2026},
  url={https://github.com/kryptologyst/Robust-Control-Systems}
}
```
# Robust-Control-Systems
