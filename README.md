# Lunar Lander DQN — Deep Q-Network Agent for Gymnasium LunarLander-v3

A complete implementation of a **Double Deep Q-Network (DQN)** agent trained on OpenAI's Gymnasium `LunarLander-v3` environment. This project includes training infrastructure, hyperparameter tuning, detailed experiment tracking, and comprehensive documentation of model development.

## Quick Overview

- **Environment:** `LunarLander-v3` — discrete action space, Box2D physics
- **Algorithm:** DQN with target network and soft updates (TAU = 0.003)
- **Best Performance:** 257 mean reward on 100 evaluation episodes
- **Training Infrastructure:** CSV logging, video recording, Matplotlib visualization, checkpoint saving
- **Documentation:** 4 detailed training observations + hyperparameter tuning guide

---

## Installation & Setup

### Prerequisites
- Python 3.8+
- pip or conda

### Step 1: Clone/Navigate to Project

```bash
cd /Users/tanou/AIA/StartTrek
```

### Step 2: Create Virtual Environment

```bash
# Using venv
python -m venv venv
source venv/bin/activate

# OR using conda
conda create -n start-trek python=3.10
conda activate start-trek
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

**Dependencies include:**
- `torch` — PyTorch for neural networks
- `gymnasium` — Latest RL environments (LunarLander-v3)
- `pandas`, `numpy` — Data manipulation & computation
- `matplotlib` — Training visualization
- `pyyaml` — Config file parsing

For GPU training (optional):
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

---

## How to Run

### Option 1: Interactive Training (Jupyter Notebook)

Recommended for iterative development and visualization.

```bash
jupyter notebook train.ipynb
```

**Workflow:**
1. Cell 1: Import libraries
2. Cells 2–5: Configure Matplotlib and select device (CPU/GPU/MPS)
3. Cells 6–8: Parse `config.yaml` and load hyperparameters
4. Cells 9–11: Define QNetwork, ReplayBuffer, and select_action function
5. Cells 12–16: Initialize models, optimizer, and environment
6. Cells 17–25: Main training loop
   - Saves results to `logs/results.csv`
   - Records videos every N episodes to `lunarLanderTraining/`
   - Plots rolling mean reward in real-time
7. Cells 26–27: Save trained model to `dqn_lunar_lander.pth`
8. Cells 28–31: Plot final training statistics
9. Cells 32–42: (Optional) Run hyperparameter sweep (12 trials × 40 episodes each)

**Expected runtime:**
- Training 1000 episodes: ~30–60 minutes (GPU) or 2–4 hours (CPU)
- Hyperparameter sweep (12 trials): ~15–30 minutes (GPU)

### Option 2: Command-Line Training

For automated/batch runs:

```bash
python main.py
```

**Note:** The current `main.py` is a simpler version without full logging. For comprehensive tracking, use the Jupyter notebook.

### Option 3: Evaluation Only

To test a trained model without training:

```bash
jupyter notebook eval.ipynb
```

**Workflow:**
1. Cells 1–3: Load config and imports
2. Cell 4: Load trained model from `dqn_lunar_lander.pth`
3. Cell 5: Create evaluation environment
4. Cell 6: Run 100 evaluation episodes and report mean reward

**Expected output:**
```
Episode 1: Total Reward: 245.32
Episode 2: Total Reward: 267.89
...
Episode 100: Total Reward: 251.44
Average Reward: 257.57
```

---

## Configuration

Hyperparameters are stored in `config.yaml`. Edit this file to adjust training behavior.

### Example config.yaml

```yaml
neural-network:
  INPUT_SIZE: 8
  NB_NEURONS: 128
  OUTPUT_SIZE: 4
  NB_LAYERS: 3

training:
  LR: 0.0003
  GAMMA: 0.99
  TAU: 0.003
  MAX_EPISODES: 1000
  NB_VIDEOS: 5

  epsilon-greedy:
    EPSILON_START: 1.0
    EPSILON_DECAY: 10000
    EPSILON_MIN: 0.001

  buffer:
    BUFFER_CAPACITY: 100000
    BATCH_SIZE: 32
    MIN_BUFFER_SIZE: 2000
```

### Key Parameters

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `LR` | 0.0003 | Learning rate for Adam optimizer |
| `GAMMA` | 0.99 | Discount factor (0.99 = emphasize long-term rewards) |
| `TAU` | 0.003 | Soft target network update coefficient |
| `MAX_EPISODES` | 1000 | Total training episodes |
| `EPSILON_START` | 1.0 | Initial exploration probability |
| `EPSILON_DECAY` | 10000 | Decay steps (higher = slower decay) |
| `EPSILON_MIN` | 0.001 | Minimum exploration probability |
| `BATCH_SIZE` | 32 | Replay buffer sample size per training step |
| `BUFFER_CAPACITY` | 100000 | Maximum replay buffer size |

---

## Current Implementation Details

### Environment & Observation

- **Environment:** `LunarLander-v3` (discrete, 4 actions: do-nothing, left, right, main-engine)
- **Observation:** 8-dimensional vector (x, y, vx, vy, angle, angular-velocity, left-contact, right-contact)
- **Reward:** -0.3 per time step, +10 per leg contact, +200 for safe landing, -100 for crash

### Network Architecture

```python
class QNetwork(torch.nn.Module):
    # Input: 8-dim observation
    # Hidden: 3 layers of 128 neurons with ReLU
    # Output: 4-dim Q-values (one per action)
```

**Structure:** `8 → 128 → 128 → 128 → 4` (fully connected MLP)
- **Activation:** ReLU on hidden layers, linear on output
- **Optimizer:** Adam with LR=0.0003 and gradient clipping (max_norm=100)

### Replay Buffer & Training

- **Replay Buffer:** FIFO deque storing `(state, action, reward, next_state, done)` tuples
- **Batch Size:** 32 samples per gradient step (uniform random sampling)
- **Loss Function:** Smooth L1 Loss between predicted and target Q-values
- **Target Updates:** Soft update every step via TAU = 0.003

### Exploration Strategy

- **Epsilon-Greedy:** Exploration probability decays exponentially
- **Start:** ε = 1.0 (full exploration)
- **Decay:** ε = ε_min + (ε_start - ε_min) × exp(-t / ε_decay)
- **End:** ε ≥ 0.001 (1% exploration floor)

### Logging & Artifacts

- **Training Log:** `logs/results.csv` — one row per episode
  - Columns: episode, total_reward, episode_length, termination_reason, mean_loss, epsilon
- **Video Recording:** Sampled episodes saved to `lunarLanderTraining/` folder
- **Model Checkpoint:** Final weights saved to `dqn_lunar_lander.pth`
- **Live Plotting:** Matplotlib visualization with 100-episode rolling mean

## Results & Evaluation

### CSV Log Example

```csv
episode,total_reward,episode_length,termination_reason,mean_loss,epsilon
1,-356.47,0,crash,0.0,0.9999
50,145.82,485,timeout,0.812,0.92
100,239.44,627,sleep,0.654,0.89
500,268.27,377,sleep,0.334,0.001
1000,286.93,243,sleep,0.121,0.001
```

### Final Evaluation Results

From [eval.ipynb](eval.ipynb) run on the best checkpoint:

```
Average Reward: 257.57495773110145 on 100 Episodes
Success Rate: ~94% (sleep landings)
Mean Episode Length: 250 steps
```

---

## Troubleshooting

### Issue: "CUDA out of memory"
**Solution:** Edit `config.yaml` to reduce `BUFFER_CAPACITY` or `NB_NEURONS`, or reduce `MAX_EPISODES`.

### Issue: Training is very slow
**Solution:** 
- Check device selection in train.ipynb cell 3 — use GPU if available
- Reduce `MAX_EPISODES` for testing
- Reduce `NB_LAYERS` or `NB_NEURONS` for faster iterations

### Issue: Evaluation shows "nan" rewards
**Solution:** Model may not have trained properly. Check `logs/results.csv` for crashes during training.

### Issue: Reward curve is too noisy
**Solution:** In `config.yaml`, try:
- Increase `BATCH_SIZE` from 32 to 64
- Decrease `LR` from 3e-4 to 1e-4
- Increase `EPSILON_MIN` from 0.001 to 0.01

---

## References

- [Gymnasium Documentation](https://gymnasium.farama.org/)
- [DQN Original Paper](https://www.nature.com/articles/nature14236) — Mnih et al., 2015
- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)

---

## License

This project is provided as-is for educational purposes.

---

## Quick Start Checklist

- [ ] Activate virtual environment: `source venv/bin/activate`
- [ ] Install dependencies: `pip install -r requirements.txt`
- [ ] Check `config.yaml` settings
- [ ] Open Jupyter: `jupyter notebook train.ipynb`
- [ ] Run cells 1–28 for training (or run `python main.py` for CLI)
- [ ] Monitor `logs/results.csv` for progress
- [ ] Evaluate with `eval.ipynb` after training
- [ ] View videos in `lunarLanderTraining/`

---

**Happy training! 🚀**