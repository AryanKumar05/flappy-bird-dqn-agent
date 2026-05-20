# Flappy Bird DQN Agent

A PyTorch-based Deep Q-Network agent trained to play Flappy Bird in the `flappy-bird-gymnasium` environment.

This project showcases a compact end-to-end reinforcement learning pipeline: environment interaction, replay memory, target-network synchronization, epsilon-greedy exploration, checkpointing, and evaluation. It is intentionally lightweight and readable, making it a strong portfolio repo for discussing RL fundamentals and implementation choices.

## Why this repo is worth showing

- Implements a DQN agent from scratch in PyTorch instead of relying on a higher-level RL framework.
- Uses standard RL training stabilizers: replay memory and a target network.
- Separates model, memory, training loop, and configuration into small focused modules.
- Supports both training and visual evaluation from the command line.
- Maps cleanly to my broader AI/ML experience while staying understandable in an interview setting.

## Project structure

```text
flappy-bird-dqn-agent/
|-- agent.py
|-- dqn.py
|-- experience_replay.py
|-- game_flappy_bird.py
|-- parameters.yaml
|-- requirements.txt
`-- README.md
```

## Environment and approach

The agent interacts with `FlappyBird-v0`, where each state is fed into a small feedforward network that estimates Q-values for the available actions:

- `0`: no flap
- `1`: flap

Training uses:

- epsilon-greedy exploration
- replay memory for decorrelated updates
- a target network for more stable Q-learning targets
- Adam optimization with mean-squared-error loss

## Installation

Create a virtual environment and install dependencies:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Training

Train the agent with the parameter set defined in `parameters.yaml`:

```bash
python agent.py flappybirdv0 --train --episodes 500
```

This writes:

- model checkpoints to `runs/flappybirdv0.pt`
- reward logs to `runs/flappybirdv0.log`

## Evaluation

Run a saved model with rendering enabled:

```bash
python agent.py flappybirdv0 --render
```

You can also limit evaluation episodes:

```bash
python agent.py flappybirdv0 --episodes 5 --render
```

## Manual environment play

To manually interact with the environment and sanity-check controls:

```bash
python game_flappy_bird.py
```

Press `Space` to flap.

## Configuration

Hyperparameters are stored in `parameters.yaml`. The current configuration includes:

- learning rate (`alpha`)
- discount factor (`gamma`)
- epsilon initialization and decay
- replay memory size
- minibatch size
- network synchronization rate
- reward threshold

## Implementation notes

- Device selection supports Apple MPS, CUDA, and CPU.
- Model checkpoints are saved when a new best episode reward is achieved.
- Evaluation loads the saved model and renders the environment without exploration noise.

## Possible improvements

- Add reward-curve plotting after training
- Track episode length and moving-average rewards
- Add experiment folders with timestamps
- Expand to Double DQN or Dueling DQN variants
- Add unit tests for replay memory and config loading

## Resume-ready summary

Built a Deep Q-Network agent in PyTorch for Flappy Bird using replay memory, target network synchronization, and epsilon-greedy exploration; trained and evaluated the model in a custom Gymnasium environment while structuring the project for reproducible experimentation.
