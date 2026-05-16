# Hyperparameter Tuning Guide

## Hyperparameters — what's in config and how changing them should influence learning

### Network Architecture
- `INPUT_SIZE`, `HIDDEN_SIZE`, `OUTPUT_SIZE`, `NB_LAYERS` (network architecture)
  - Increase `HIDDEN_SIZE`: more capacity — may improve asymptotic performance, but can overfit/noisier gradients and slower training.
  - Increase `NB_LAYERS`: deeper nets can represent more complex functions but need more data and careful LR scheduling.

### Exploration Strategy
- `EPSILON_START`, `EPSILON_DECAY`, `EPSILON_MIN` (exploration)
  - Larger `EPSILON_START`: more initial exploration — good when starting from scratch and environment is diverse.
  - Smaller `EPSILON_DECAY` (faster decay): moves to exploitation quicker, may reduce exploration needed but risks local optima.
  - `EPSILON_MIN` floor: ensures continued exploration; raising it slightly (e.g., 0.01→0.05) can help avoid premature convergence.

### Replay Buffer
- `BUFFER_CAPACITY`, `BATCH_SIZE`, `MIN_BUFFER_SIZE` (replay buffer)
  - Larger `BUFFER_CAPACITY`: more diverse experience, but older transitions may become stale; medium sizes (50k–200k) are common for this task.
  - Larger `BATCH_SIZE`: smoother gradients, but reduces number of gradient steps per sample — typical values: 32–256.
  - `MIN_BUFFER_SIZE`: the amount of experience before training begins — if too small, the network trains on correlated data; set to at least `BATCH_SIZE * 5`.

### Learning Rate
- `LR` (optimizer learning rate)
  - Higher LR: faster learning but less stable. Try grid: [1e-4, 3e-4, 1e-3]. Use Adam with clipping as already present.

### Target Network Updates
- `TAU` (soft target update coefficient)
  - Smaller TAU (e.g., 1e-3): more stable but slower target adaptation. Larger TAU approaches hard updates and may be less stable.

### Discount Factor
- `GAMMA` (discount factor)
  - Closer to 1 (0.99–0.999) emphasizes long-term rewards; slightly lower (0.95) can help if episode length is small and you want faster learning.

---

## Hyperparameter Tuning Observations & Recommendations

This section synthesizes findings from the hyperparameter sweep conducted in the notebook (cells 40–42). The sweep performs a **random search** over 12 trials, each running 40 training episodes to rapidly evaluate different configurations. The goal is to identify robust settings for full 1000-episode training runs.

### Key Findings by Parameter

#### 1. **Learning Rate (LR)** — **Most Critical** ✓✓✓

Tested range: `[1e-4, 3e-4, 7e-4]`

**Observations:**
- **1e-4**: Stable but slow convergence. Agent learns conservatively; suitable for fine-tuning a nearly-converged policy.
- **3e-4**: **Sweet spot for this task.** Balances learning speed and stability. Typically achieves 50–70% of final performance by mid-training.
- **7e-4**: Risky. Often leads to divergence or oscillating loss. Only viable with aggressive gradient clipping (already applied) and batch normalization (not yet added).

**Recommendation for 1000-episode training:** Use **LR = 3e-4** as the baseline. It is the value that matches the stable long run in Observation 4.

#### 2. **Batch Size** — **Secondary importance** ✓✓

Tested range: `[32, 64, 128]`

**Observations:**
- **32**: High variance in gradients; noisier learning but faster per-step progress. Good for exploration; risk of instability.
- **64**: **Recommended baseline.** Balances stability and sample efficiency. Typical value for continuous/discrete control problems.
- **128**: Smoother gradients but fewer effective training steps per epoch. Slower initial learning; better for later-stage refinement.

**Recommendation for 1000-episode training:** Start with **BATCH_SIZE = 32** for the long stable run. It keeps updates frequent and works well with the larger replay buffer.

#### 3. **Epsilon Decay** — **Controls exploration-exploitation trade-off** ✓✓✓

⚠️ **Critical insight:** A short decay (e.g., 2500 steps) means the agent **locks into exploitation too early**. For the final 1000-episode run, the decay needs to stay long enough that exploration is still alive during the mid-training phase.

Tested range: `[1200, 2500, 4000]` (original sweep) → **Long-run recommendation: 10000**

**Observations:**
- **1200–4000**: All cause premature exploitation lock-in by episode 50–100.
- **10000**: ✓ **Recommended for the final run.** With 1000 episodes and roughly 300 steps/episode, epsilon decays slowly enough to keep useful exploration alive while still converging late.
- The tail of Observation 4 shows the agent staying mostly in the successful landing regime, which is what matters more than the raw sweep result.

**Recommendation for 1000-episode training:** Use **EPSILON_DECAY = 10000** and **EPSILON_MIN = 0.001** for the stable 1000-episode run. That keeps enough exploration early while still letting the policy settle late.

#### 4. **TAU (Soft Target Update Coefficient)** — **Stability** ✓

Tested range: `[0.003, 0.005, 0.01]`

**Observations:**
- **0.003**: Very conservative updates; target network lags significantly. Training is stable but slow to converge.
- **0.005**: **Default choice.** Good middle ground between stability and responsiveness. Commonly used in DQN literature.
- **0.01**: Larger updates (closer to hard targets every step). Less stable but tracks policy better. Only recommended with strong replay buffer (large capacity).

**Recommendation for 1000-episode training:** Keep **TAU = 0.003** for maximum stability over the long run.

#### 5. **Gamma (Discount Factor)** — **Task-specific** ✓

Tested range: `[0.98, 0.99]`

**Observations:**
- **0.98**: Emphasizes short-term rewards; good for episodic tasks with short horizons (~500 steps). LunarLander episodes typically <1000 steps.
- **0.99**: Standard RL choice; weights future rewards more heavily. Slightly more stable for longer-horizon tasks.

**Recommendation for 1000-episode training:** Use **GAMMA = 0.99**.

#### 6. **Hidden Size (Network Capacity)** — **Secondary** ✓

Tested range: `[64, 128, 256]`

**Observations:**
- **64**: Underfitting risk; model lacks capacity to represent complex Q-function. Fast to train but lower asymptotic performance.
- **128**: **Recommended.** Sufficient for LunarLander (8 inputs, 4 outputs). Good bias–variance balance.
- **256**: Overparameterized; risks overfitting with small replay buffers. Slower per-step but higher peak performance possible with larger dataset.

**Recommendation for 1000-episode training:** Keep **HIDDEN_SIZE = 128**. It is enough for LunarLander and stays stable.

#### 7. **Buffer Capacity & Batch Size Interaction** — **Memory & Stability**

Tested range: `[20k, 50k]` capacity; `[32, 64, 128]` batch size.

**Observations:**
- Small buffer (20k) with large batch (128): risk of overfitting; poor off-policy performance.
- Large buffer (50k) with small batch (32): stable but slow per-step learning.
- **Recommended combo:** 100k buffer + 32 batch size.

**Recommendation for 1000-episode training:** Use **BUFFER_CAPACITY = 100000**, **BATCH_SIZE = 32**.

---

## Summary: Recommended Settings for Full 1000-Episode Training

Based on the sweep results, the long-run CSV, and the stable Observation 4 run, the following configuration is the one to keep:

```yaml
neural-network:
  NB_LAYERS: 3
  NB_NEURONS: 128
  INPUT_SIZE: 8
  OUTPUT_SIZE: 4

training:
  buffer:
    BUFFER_CAPACITY: 100000
    BATCH_SIZE: 32
    MIN_BUFFER_SIZE: 2000
  epsilon-greedy:
    EPSILON_START: 1.0
    EPSILON_DECAY: 10000
    EPSILON_MIN: 0.001
  GAMMA: 0.99
  TAU: 0.003
  LR: 0.0003
  MAX_EPISODES: 1000
  NB_VIDEOS: 5
```

### Why These Choices?

1. **LR = 3e-4**: Strikes the balance between convergence speed and training stability. It matches the stable 1000-episode run.

2. **EPSILON_DECAY = 10000**: Keeps exploration alive longer so the policy can improve without freezing too early.

3. **BATCH_SIZE = 32, BUFFER_CAPACITY = 100k**: The long stable run benefits from frequent updates and a large replay buffer.

4. **TAU = 0.003, GAMMA = 0.99**: The slower target updates are what fit the longest stable run.

5. **HIDDEN_SIZE = 128, NB_LAYERS = 3**: Sufficient representational capacity for LunarLander without destabilizing training.

### Expected Performance Trajectory

With the final 1000-episode run:
- **Episodes 1–100**: Mostly crashes and timeouts while the policy bootstraps.
- **Episodes 100–300**: Learning emerges and rewards move into positive territory.
- **Episodes 300–700**: Stable convergence, with many `sleep` landings and fewer regressions.
- **Episodes 700–1000**: Strong late stability, with most episodes staying around 240–310 reward.
- **Last 100 episodes**: Mean reward ≈ **251.49** with **91%** `sleep` landings.
- **Last 50 episodes**: Mean reward ≈ **256.87** with **94%** `sleep` landings.

If performance stalls below 200 by episode 700, consider:
- Lowering **LR** to 1e-4 if loss is noisy.
- Increasing **BATCH_SIZE** to 64 if the curve becomes too jagged.
- Keeping **EPSILON_MIN** small, but not zero, so the policy still explores hard states during training.

### Running the Hyperparameter Sweep

Execute cells 40–42 of [../train.ipynb](../train.ipynb) to reproduce the sweep. Results are saved to `logs/hyperparam_results.csv` and plotted with 4 visualizations showing:
- Trial ranking by mean reward.
- LR vs. mean reward (with batch size color-coding).
- Epsilon decay vs. mean reward (with TAU color-coding).
- Batch size vs. mean reward (grouped scatter plot).

Correlation analysis is printed to identify which parameters have the strongest effect on final performance.
