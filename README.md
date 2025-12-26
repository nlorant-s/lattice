# Project Lattice

**Software-Native Neural Middleware**

Lattice is a hardware-agnostic, low-latency engine that transforms noisy raw neural data into clean, actionable intent using Riemannian geometry.

## Features

- **Real-time LSL Ingestion**: Connects to any LSL-compatible device (OpenBCI, Muse, etc.).
- **Riemannian Geometry Core**: Uses Covariance Matrices and Tangent Space Mapping for robust signal representation.
- **Manifold Alignment**: Calibrates to the user's resting state.
- **Low Latency**: Designed for <50ms processing.

## Installation

1. Create a virtual environment:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### 1. Run with Mock Data (Testing)

To test the pipeline without a headset, use the `--mock` flag:

```bash
python run.py --mock
```

Follow the on-screen instructions to record "Rest" and "Active" states (simulated) and see the inference output.

### 2. Run with Real Hardware

Ensure your headset is streaming to LSL (e.g., using OpenBCI GUI). Note the stream name.

```bash
python run.py --stream "OpenBCI_EEG"
```

## Project Structure

- `lattice/`: Core package
  - `ingestion.py`: LSL data buffering.
  - `processing.py`: Riemannian manifold engine.
  - `pipeline.py`: Main integration pipeline.
- `run.py`: CLI entry point.
- `validate_manifold.py`: Script to validate the theory on sample data.
- `mock_lsl_stream.py`: Script to generate mock LSL data.

## Architecture

1. **Ingestion**: Data is pulled from LSL into a ring buffer.
2. **Epoching**: Data is sliced into overlapping windows (e.g., 1s).
3. **Covariance**: Spatial Covariance Matrices are computed (with regularization).
4. **Tangent Space**: Matrices are projected to the Tangent Space of the calibrated manifold.
5. **Inference**: LDA classifier predicts the intent.
