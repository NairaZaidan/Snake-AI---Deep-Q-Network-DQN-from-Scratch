# 🐍 Snake AI — Deep Q-Network (DQN) from Scratch

A reinforcement learning agent that learns to play the classic Snake game using a Deep Q-Network (DQN) built entirely from scratch with PyTorch.

---

## 📖 Overview

This project trains an AI agent to play Snake using **Deep Q-Learning**. The agent observes an 11-dimensional state vector describing its surroundings, and learns — through trial and error — to eat food while avoiding walls and its own body.

No pre-trained weights, no shortcuts: every RL component is implemented by hand.

---

## 🧠 How It Works

The agent uses the standard DQN algorithm with the following components:

| Component | Description |
|---|---|
| **Q-Network** | A 2-layer MLP (PyTorch) mapping 11-dim state → 3 Q-values |
| **Replay Buffer** | FIFO deque storing `(s, a, r, s', done)` transitions to break correlations |
| **Target Network** | A second Q-network synced periodically to stabilise training |
| **Exploration** | ε-greedy policy with linear decay from 1.0 → 0.01 |

### State Representation (11 features)
- **Danger straight / right / left** — is there a collision one step ahead in each relative direction?
- **Current direction** — one-hot encoded (left, right, up, down)
- **Food location** — relative to head (left, right, up, down)

### Action Space (3 actions)
- `[1, 0, 0]` — go straight
- `[0, 1, 0]` — turn right
- `[0, 0, 1]` — turn left

### Reward Design
| Event | Reward |
|---|---|
| Eating food | +10 |
| Collision / timeout | −10 |
| Each step | −0.1 (encourages efficiency) |

---

## 🗂️ Project Structure

```
Snakegame.ipynb     # Main notebook (environment + agent + training + evaluation)
snake_dqn.pth       # Saved policy network weights (generated after training)
```

---

## ⚙️ Requirements

```bash
pip install torch pygame numpy matplotlib
```

| Library | Purpose |
|---|---|
| `torch` | Q-network, training, GPU support |
| `pygame` | Snake game environment & rendering |
| `numpy` | State vectors and numerical ops |
| `matplotlib` | Training curve visualisation |

---

## 🚀 Getting Started

1. **Clone the repository**
   ```bash
   git clone https://github.com/NairaZaidan/snake-dqn.git
   cd snake-dqn
   ```

2. **Install dependencies**
   ```bash
   pip install torch pygame numpy matplotlib
   ```

3. **Open and run the notebook**
   ```bash
   jupyter notebook Snakegame.ipynb
   ```

   Run cells in order:
   - **Cell 1** — Snake environment (`SnakeGameAI`)
   - **Cell 2** — DQN components (`QNetwork`, `ReplayBuffer`, `DQNAgent`)
   - **Cell 3** — Training loop (600 episodes, headless)
   - **Cell 4** — Plot training curves
   - **Cell 5** — Evaluate DQN vs random policy
   - **Cell 6** — Save weights to `snake_dqn.pth`
   - **Cell 7** *(optional)* — Watch the trained agent play in a Pygame window

---

## 📊 Training Details

| Hyperparameter | Value |
|---|---|
| Episodes | 600 |
| Learning rate | 1e-4 |
| Discount factor (γ) | 0.9 |
| Batch size | 64 |
| Replay buffer capacity | 100,000 |
| ε start / end | 1.0 / 0.01 |
| ε decay episodes | 200 |
| Target network sync | every 10 episodes |
| Hidden layer size | 256 |

Training runs **headless** (no Pygame window) for speed. A GPU will be used automatically if available.

---

## 📈 Results

After training, three plots are generated:

- **Score per episode** with a 50-episode rolling mean
- **Total episode reward**
- **Mean MSE loss of the Q-network**

A final evaluation compares the trained DQN against a random policy over 30 episodes, displayed as a box plot.

---

## 👀 Watching the Agent Play

After training, run the last notebook cell to open a Pygame window and watch the agent play 3 episodes in real time.

> **Note:** This requires a display. Skip this cell on headless servers.

---

## 💾 Loading Saved Weights

```python
import torch
from your_module import QNetwork

model = QNetwork(state_dim=11, action_dim=3)
model.load_state_dict(torch.load("snake_dqn.pth"))
model.eval()
```
