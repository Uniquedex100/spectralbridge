# Spectral Bridge: Signal In-Painting

## Final Submission Code

This project contains the full source code to reproduce the ensemble pipeline for few-shot audio signal reconstruction. The solution explores 15 different models, including:

- **Neural Models**: Neural Transformers, Attentive Neural Processes (ANP), Conditional Neural Processes (CNP)
- **Robust Mathematical Baselines**: Cubic Splines, PCHIP, Akima, Fourier Basis Regression, RBF Interpolation
- **Tree-Based Models**: Gradient Boosted Trees (GBM)

## Overview

The goal of this project is to accurately reconstruct (in-paint) missing audio signals. Each sample represents an independent 100ms audio clip sampled at 1kHz (100 time steps). The challenge is to predict 80 unobserved "target" values given only 20 observed "context" values.

## Files
- `spectral_bridge_submission.ipynb`: The primary Jupyter Notebook containing the full pipeline. Everything from data loading, model architectures (Transformers, CNP, ANP), fast mathematical interpolation baselines, and evaluation scripts are neatly structured within this file.
- `submission_test.csv`: The test dataset containing the audio samples.
- `Spectral Bridge Team.xlsx`: Team information or supplementary data.

## Performance & Fast-Path

Because GBM models take significant time to evaluate, the default prediction ensemble fast-paths using **Ridge Stacking** on the neural and baseline models. This approach allows the ensemble to score extremely fast while maintaining a highly accurate output (~MSE 0.0018 - 0.0019). The GBM code is included in the notebook for completeness.

## Getting Started

1. Open `spectral_bridge_submission.ipynb` using Jupyter Notebook or your preferred IDE (e.g., VS Code).
2. Ensure you have the required dependencies installed (e.g., `torch`, `numpy`, `pandas`, `scipy`).
3. Update any input data paths if necessary.
4. Run the notebook to evaluate the mathematical baselines, train the neural models, and build the final ensemble.
