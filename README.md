# World Models for Robotic Autonomy

An incremental exploration of learned dynamics, representation learning, world models, and model-based robotic autonomy.

The objective of this project is to investigate how robots can learn predictive models of their environment from experience and eventually use these models for planning and decision-making.

## Phase 1: State-Space Dynamics Learning

The initial implementation consists of a simulated 2D point-mass robot controlled through acceleration commands.

A neural network learns to predict the next physical state from the current state and action using supervised learning on simulated trajectories.

### Current implementation

- Discrete-time physics simulator
- Synthetic trajectory generation with diverse control inputs
- State-action transition dataset
- PyTorch-based dynamics prediction model
- Training, validation, and checkpointing
- Autoregressive trajectory prediction
- Position and velocity error analysis

### Initial observations

The learned dynamics model captures the general motion of the simulated robot. However, small one-step prediction errors accumulate during long-horizon autoregressive rollouts, highlighting a fundamental challenge in learned predictive models.

## Getting Started

Install dependencies:

```bash
pip install -r requirements.txt
```

Generate training data:

```bash
python generate_data.py
```

Train the dynamics model:

```bash
python train.py
```

Evaluate autoregressive predictions:

```bash
python evaluate.py
```

## Roadmap

- [x] Physics simulator and trajectory generation
- [x] Supervised state-space dynamics learning
- [x] Autoregressive rollouts and error analysis
- [ ] Residual dynamics learning
- [ ] Nonlinear physical dynamics
- [ ] Visual observation generation
- [ ] Learned latent representations
- [ ] Action-conditioned latent dynamics
- [ ] Temporal modeling and partial observability
- [ ] Planning through imagined trajectories
- [ ] Integration with robotic autonomy
