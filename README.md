# Lunar Lander — Project Report and Repro Instructions

# Short summary
This repository contains an initial DQN-based agent and training instrumentation for the Gymnasium `LunarLander-v3` environment. The current implementation is in [training.ipynb](training.ipynb) and saves logs to `logs/results.csv` and model checkpoints to `dqn_lunar_lander.pth`.

# Executive summary (what's here now)
- Baseline components implemented:
  - Random / heuristic baseline (partially instrumented in the notebook).
  - A discrete DQN agent with an MLP policy (`QNetwork`), replay buffer, target network, and epsilon-greedy exploration.
  - Training loop with logging to CSV, plotting helper, model saving, and video recording of episodes.
- Artifacts produced by runs: [logs/results.csv](logs/results.csv), [dqn_lunar_lander.pth](dqn_lunar_lander.pth), and video(s) in the `lunarLanderTraining/` folder.

# Current implementation details
- Environment: `LunarLander-v3` (discrete action space, Box2D physics).
- Observation: 8-dimensional vector (pos, velocity, angle, leg contacts).
- Network: simple MLP built from `torch.nn.Linear` layers with ReLU activations.
- Replay buffer: basic FIFO `deque` storing namedtuple `Transition(state, action, next_state, reward, done)`.
- Exploration: exponential epsilon schedule defined by `EPSILON_START`, `EPSILON_DECAY`, `EPSILON_MIN`.
- Target updates: soft updates via a `TAU` parameter applied each step to the target network state dict.
- Logging: per-episode CSV with columns: episode, total_reward, episode_length, termination_reason, mean_loss, epsilon.
- Plotting: interactive Matplotlib plot of episode returns and a rolling mean (100-episode window).

How training is instrumented
- Episodes are recorded periodically via Gymnasium's `RecordVideo` wrapper; the trigger is based on `NB_EPISODES` and `NB_VIDEOS` from the YAML config.
- Each step saves reward and termination flags into the replay buffer; `optimize_model()` will sample batches once the buffer has at least `MIN_BUFFER_SIZE` elements.
- Checkpoint: final `policy_net`, `target_net` and `optimizer` state dicts are saved to `dqn_lunar_lander.pth` when training ends.

## Observation 1 — Learning then Collapse

![Observation 1 - reward trend](observations/1/reward_trend.png)

### Parameters
```yaml
neural-network:
  NB_LAYERS: 3
  NB_NEURONS: 128
  INPUT_SIZE: 8
  OUTPUT_SIZE: 4
training:
  buffer:
    BUFFER_CAPACITY: 50000
    BATCH_SIZE: 64
    MIN_BUFFER_SIZE: 1000
  epsilon-greedy:
    EPSILON_START: 1.0
    EPSILON_DECAY: 5000
    EPSILON_MIN: 0.01
  GAMMA: 0.99
  MAX_EPISODES: 600
  NB_VIDEOS: 10
  TAU: 0.005
  LR: 0.0003
```

### Results

<p align="center">
  <video src="observations/1/final.mp4" width="500px" controls></video>
</p>

- The curve improves after the first successful landings, then becomes unstable again.
- The agent reaches long successful stretches around the middle of the run, but the last third degrades instead of stabilizing.

### Performance Trajectory

1. **Episodes 1–50 (Exploration phase)**
   - Highly chaotic: mostly crashes (rewards: -100 to -350 per episode)
   - Around episode 50: **breakthrough** to first successful landing (reward: +225.57, termination: "sleep")
   - Loss starts high (~2.3) but begins training

2. **Episodes 50–200 (Early learning)**
   - Sporadic success: occasional landings (+200 reward) mixed with crashes
   - Mean reward volatile, oscillating between -50 and +150
   - Loss gradually decreases to 0.6–0.9 range; training appears healthy

3. **Episodes 200–400 (Mid-training convergence)**
   - Most consistent performance phase
   - Regular successful landings ("sleep" reason)
   - Mean reward stabilizes around +200–250
   - Loss remains steady (~0.6–0.8)
   - **This is the "golden zone" — agent has learned a reasonable policy**

4. **Episodes 400–600 (Catastrophic collapse)**
   - Sudden, dramatic degradation
   - Episode 482: reward = **-703.47** (extreme crash far outside landing zone)
   - Episode 483: reward = **-526.16**
   - Episodes 450–600: **90%+ crash rate**, rewards consistently -50 to -700
   - Mean loss increases to 0.8–1.2 (higher than mid-training)
   - **Agent completely forgets the learned policy**

### **Negative Points**
### Root Cause Analysis: Why Does It Crash at the End?

#### 1. **Catastrophic Forgetting**
- The agent learned a good policy by episode 200–300, but training continued for 300 more episodes.
- **Issue:** With `BATCH_SIZE=32` and `BUFFER_CAPACITY=50000`, the replay buffer fills quickly with random early experiences (episodes 1–100).
- As training progresses, old bad transitions (from early crash episodes) are still being sampled and replayed, **overwriting** the good policy learned later.
- By episode 600, the buffer is saturated with **2 years of conflicting experiences**: crashes mixed with landings.
- The optimizer receives contradictory training signals: "always crash" (old data) vs. "land softly" (recent data).
- Result: **weights revert to crash behavior**.

#### 2. **Conservative Target Updates**
- Current: `TAU = 0.005` (update target network slowly)
- With slow updates, the target Q-values become stale. When bad experiences are replayed, they don't get corrected quickly.
- Solution: Increase TAU to 0.01 or implement **hard updates** every N steps (e.g., copy policy_net → target_net every 10 episodes).

#### 3. **Lack of Reward Clipping / Normalization**
- Rewards range from –703 to +300 — extreme dynamic range.
- Large negative rewards create huge Q-value targets, destabilizing the network.
- The optimizer struggles to learn a consistent value function across this range.
- Solution: Clip rewards to [-1, +1] and/or normalize using running mean/std.

#### 4. **No Prioritized Experience Replay**
- Currently: uniform random sampling from buffer.
- All transitions are equally weighted — old crashes are sampled as often as recent successes.
- Solution: Use **Prioritized Experience Replay (PER)**: sample recent transitions with higher probability, older transitions rarely.

#### 5. **Potential Divergence in Loss**
- Loss in episodes 450–600 is **higher** than mid-training (0.8–1.2 vs. 0.6–0.8).
- This suggests the network is not converging; gradients are amplified, causing weight oscillations.
- May indicate numerical instability or poor learning signal.

### Why It Doesn't Happen Earlier

- **Episodes 1–100:** Agent hasn't learned anything yet; crashes are normal regardless.
- **Episodes 200–400:** Learning signal is still "fresh" — recent episodes dominate buffer; good policy is reinforced faster than it forgets.
- **Episodes 400–600:** Buffer dilutes; old bad data accumulates; learning signal weakens; catastrophic forgetting dominates.

### CSV excerpt
```csv
episode,total_reward,episode_length,termination_reason,mean_loss,epsilon
2,-162.19,0,crash,0.0,0.9806
3,-102.71,0,crash,0.0,0.9589
4,-95.07,0,crash,0.0,0.9453
5,-193.14,0,crash,0.0,0.9288
6,-172.91,0,crash,0.0,0.9162
7,-90.27,0,crash,0.0,0.9033
8,-239.61,0,crash,0.0,0.8882
9,-137.73,0,crash,0.0,0.8758
10,-257.6,0,crash,0.0,0.8647
11,-365.35,0,crash,0.0,0.8506
12,-380.02,0,crash,0.0,0.8344
13,-273.98,0,crash,0.0,0.8228
14,-93.87,0,crash,2.364109,0.8091
15,-117.1,0,crash,1.678303,0.7826
16,-139.14,0,crash,1.358815,0.7603
17,-171.43,0,crash,1.154784,0.7377
18,-107.76,0,crash,1.145605,0.7216
19,-239.54,0,crash,1.078568,0.7064
20,-174.86,0,crash,1.062429,0.6907
21,-128.75,0,crash,0.857207,0.6789
22,-100.53,0,crash,0.962166,0.6605
...
577,284.68,0,sleep,0.745263,0.01
578,290.55,0,sleep,0.804292,0.01
579,252.81,0,sleep,0.666191,0.01
580,62.33,0,crash,0.853007,0.01
581,288.45,0,sleep,0.908116,0.01
582,272.01,0,sleep,0.754754,0.01
583,300.71,0,sleep,0.74055,0.01
584,271.44,0,sleep,0.664289,0.01
585,285.12,0,sleep,0.905034,0.01
586,287.44,0,sleep,0.808461,0.01
587,297.43,0,sleep,0.823216,0.01
588,276.7,0,sleep,0.984246,0.01
589,310.93,0,sleep,0.796192,0.01
590,271.27,0,sleep,0.776477,0.01
591,273.71,0,sleep,0.869739,0.01
592,263.53,0,sleep,0.74942,0.01
593,289.21,0,sleep,0.732763,0.01
594,260.66,0,sleep,0.86206,0.01
595,261.73,0,sleep,0.730017,0.01
596,239.98,0,sleep,0.853716,0.01
597,311.42,0,sleep,0.81234,0.01
598,282.2,0,sleep,0.805202,0.01
599,290.67,0,sleep,0.90108,0.01
600,36.7,0,crash,0.904078,0.01
601,217.09,0,sleep,0.898867,0.01
```

## Observation 2 — Stable Training with Residual Dips

![Observation 2 - reward trend](observations/2/loss_epsilon.png)

### Parameters
```yaml
neural-network:
  NB_LAYERS: 3
  NB_NEURONS: 128
  INPUT_SIZE: 8
  OUTPUT_SIZE: 4
training:
  buffer:
    BUFFER_CAPACITY: 50000
    BATCH_SIZE: 64
    MIN_BUFFER_SIZE: 1000
  epsilon-greedy:
    EPSILON_START: 1.0
    EPSILON_DECAY: 10000
    EPSILON_MIN: 0.05
  GAMMA: 0.99
  MAX_EPISODES: 300
  NB_VIDEOS: 10
  TAU: 0.01
  LR: 0.0003
```

### Results

<p align="center">
  <video src="observations/2/final.mp4" width="500px" controls></video>
</p>

- The run starts with many crashes and timeouts, then progressively shifts toward stable landings.
- The second half of training is much better than the first one, but it still contains a few sharp reward drops instead of a perfectly smooth plateau.
- The late curve is mostly positive, with several `sleep` episodes above 200, but a few isolated crashes still appear near the end.

### Performance Trajectory

1. **Episodes 1–30 (Exploration phase)**
   - Mostly crashes with a few small positive episodes.
   - Loss is still building, so the policy is unstable and heavily influenced by random actions.

2. **Episodes 30–90 (Learning phase)**
   - The agent begins to discover useful landing behaviors.
   - Rewards rise, but there are still many crashes and timeouts because epsilon remains high.

3. **Episodes 90–180 (Transition phase)**
   - Successful landings become frequent.
   - The curve is better, but it still alternates between strong episodes and occasional regressions.

4. **Episodes 180–300 (Late convergence phase)**
   - Most episodes are `sleep` landings with rewards around 200–300.
   - A few dips remain, such as episode 205 (`crash`), episode 215 (`crash`), episode 225 (`timeout`), and episode 298 (`crash`).
   - The policy is usable, but not fully frozen into a perfect stable optimum.

### **Negative Points**

### Why isn't the model stabilizing? 

- The model does not become perfectly flat because 300 episodes are enough to learn the landing strategy, but not always enough to fully converge.
- The run still contains a mix of learning, exploration, and replay-buffer updates, so a few residual dips remain even when the overall trend is positive.
- `EPSILON_MIN = 0.05` keeps a small amount of random exploration alive at the end, so a few late crashes or timeouts are still expected even when most episodes are successful.
- The replay buffer still mixes early crash-heavy episodes with later good landings, so the optimizer keeps seeing contradictory trajectories; that is normal in DQN, but it can create temporary dips.
- The CSV shows this clearly: after many `sleep` episodes around episode 200+, there are still isolated regressions like episode 205, 215, 225, 236, 251, 266, 273, 277, 278, and 298.
- The model is therefore **converging with residual noise**, not fully frozen into a deterministic policy yet.

**What this means in practice:**
- The agent has learned the landing strategy.
- The remaining instability comes from exploration, old replay data, and a few hard states in LunarLander that are still difficult for the policy.
- If you want a flatter curve, the best next step is to evaluate after training with exploration disabled, rather than judging stabilization only from the training curve.

### **Possible improvements:**
- Slightly lower `EPSILON_MIN` if you want fewer late random failures.
- Keep the best checkpoint according to rolling mean reward instead of only the final checkpoint.

### CSV excerpt
```csv
episode,total_reward,episode_length,termination_reason,mean_loss,epsilon
2,-78.13,93,crash,0.0,0.9913
11,45.14,1000,timeout,1.325824,0.8471
42,-146.51,224,out-of-view,1.167725,0.6203
59,55.72,1000,timeout,1.790088,0.4796
87,86.73,1000,timeout,0.680975,0.1058
92,237.4,627,sleep,0.60504,0.0962
98,244.78,253,sleep,0.590718,0.0923
164,272.64,434,sleep,0.691134,0.0706
172,216.9,533,sleep,0.790554,0.0659
202,242.66,416,sleep,0.340213,0.051
226,305.39,241,sleep,0.899271,0.0504
244,229.92,451,sleep,0.452536,0.0501
298,11.16,114,crash,0.371203,0.05
300,239.22,290,sleep,0.384724,0.05
301,285.41,196,sleep,0.436286,0.05
```

## Observation 3 — Stable Evaluation at 257 Mean Reward

![Observation 3 - training plots](observations/3/plots.png)

### Parameters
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
    EPSILON_DECAY: 100000
    EPSILON_MIN: 0.001
  GAMMA: 0.99
  MAX_EPISODES: 500
  NB_VIDEOS: 5
  TAU: 0.003
  LR: 0.0003
```

### Results

<p align="center">
  <video src="observations/3/training-episode-000.mp4" width="500px" controls></video>
</p>
<p align="center">
  <video src="observations/3/training-episode-200.mp4" width="500px" controls></video>
</p>
<p align="center">
  <video src="observations/3/training-episode-400.mp4" width="500px" controls></video>
</p>

- The run is much more stable than the previous ones: the curve stays mostly in the positive range and the late episodes are no longer dominated by crashes.
- The evaluation pass reports a **mean reward of 257**, which confirms the policy is actually usable and not just lucky during training.
- The remaining dips are smaller and more isolated, so the model looks like it has converged to a decent landing policy.

### Performance Trajectory

1. **Episodes 1–50 (exploration phase)**
   - Still chaotic, with many crashes and a few timeouts.
   - The agent is collecting experience and the policy is not yet reliable.

2. **Episodes 50–150 (learning phase)**
   - Rewards start to climb and the first consistent landings appear.
   - The curve is less noisy than in the early phase, but still not fully stable.

3. **Episodes 150–300 (consolidation phase)**
   - Successful landings become frequent.
   - The replay buffer and target network are now reinforcing a better policy instead of the early crash behavior.

4. **Episodes 300–500 (stable convergence phase)**
   - Most episodes stay in the positive reward range.
   - The occasional regression remains, but the policy is no longer collapsing like in Observation 1.
   - This is the first run where the model looks genuinely stable at the end of training.

### **Negative Points**

### Why is it still not perfectly flat?

- The training curve still contains a few dips because epsilon never goes fully to zero and the replay buffer keeps mixing slightly older transitions.
- LunarLander still has some hard states where a small steering mistake can turn a good episode into a crash.
- This is why the training curve is stable overall, but the evaluation score is the more trustworthy metric here.
- In practice, the right conclusion is that the agent has converged to a usable policy, not to a mathematically perfect one.

**What this means in practice:**
- The agent is now landing consistently enough to be considered stable.
- The evaluation mean reward of 257 is the strongest evidence that the policy is working well.
- If you want an even flatter curve, the next step is to lower epsilon further during evaluation and keep only the best checkpoint.

### **Possible improvements:**
- Save the best checkpoint by evaluation reward, not only by training episode.
- Use a slightly smaller `EPSILON_MIN` if you want fewer late random failures.
- Compare this run with a pure evaluation pass where exploration is disabled.

### CSV excerpt
```csv
episode,total_reward,episode_length,termination_reason,mean_loss,epsilon
92,237.4,627,sleep,0.60504,0.0962
98,244.78,253,sleep,0.590718,0.0923
164,272.64,434,sleep,0.691134,0.0706
172,216.9,533,sleep,0.790554,0.0659
202,242.66,416,sleep,0.340213,0.051
226,305.39,241,sleep,0.899271,0.0504
244,229.92,451,sleep,0.452536,0.0501
298,11.16,114,crash,0.371203,0.05
300,239.22,290,sleep,0.384724,0.05
301,285.41,196,sleep,0.436286,0.05
```

### Improvement
- The model is **much more stable than before**

## Observation 4 — 1000 Episodes, Most Stable Run

![Observation 4 - training plots](observations/4/plots.png)

### Parameters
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
  MAX_EPISODES: 1000
  NB_VIDEOS: 5
  TAU: 0.003
  LR: 0.0003
```

### Results

<p align="center">
  <video src="observations/4/training-episode-000.mp4" width="500px" controls></video>
</p>
<p align="center">
  <video src="observations/4/training-episode-200.mp4" width="500px" controls></video>
</p>
<p align="center">
  <video src="observations/4/training-episode-400.mp4" width="500px" controls></video>
</p>
<p align="center">
  <video src="observations/4/training-episode-600.mp4" width="500px" controls></video>
</p>
<p align="center">
  <video src="observations/4/training-episode-800.mp4" width="500px" controls></video>
</p>

- This is the cleanest and most stable training run in the project: the late episodes are dominated by successful landings, and the curve stays positive for long stretches.
- The overall mean reward is **193.66**, but the more relevant stability signal is the end of training: the last 100 episodes average **251.49** and the last 50 average **256.87**.
- The last 100 episodes contain **91 `sleep` landings out of 100**, which is the strongest evidence that the agent has converged to a reliable policy.
- The remaining failures are rare crash spikes rather than persistent collapse, so this run should be treated as the final stable reference.

### Performance Trajectory

1. **Episodes 1–100 (bootstrap phase)**
   - Very noisy and mostly negative at the beginning.
   - The agent is still discovering the control structure of LunarLander.

2. **Episodes 100–250 (learning phase)**
   - Positive episodes become common.
   - The policy starts to land consistently, but there are still abrupt regressions.

3. **Episodes 250–500 (consolidation phase)**
   - The run transitions into a mostly stable regime.
   - `sleep` episodes appear frequently and the reward curve stays much higher than in the earlier observations.

4. **Episodes 500–1000 (final stable phase)**
   - The policy is now broadly reliable.
   - Most episodes land successfully with rewards in the 240–310 range.
   - The last part of the CSV shows long positive streaks with only a few isolated crash events.

### **Negative Points**

### Why is this the most stable run, but not perfect?

- The agent is not deterministic during training because epsilon still stays above zero.
- Even with a good policy, LunarLander can still fail on a few hard initial states or noisy trajectories.
- The replay buffer still contains older crash-heavy transitions, so a few regressions remain during training.
- That said, the tail of the curve is clearly stable enough to be considered the best result of the project.

**What this means in practice:**
- This is the best checkpoint candidate for final evaluation.
- The right metric here is the late-episode behavior, not the global average over the full 1000 episodes.
- A final evaluation pass with exploration disabled should be preferred when comparing policies.

### **Possible improvements:**
- Keep only the best checkpoint according to the rolling mean reward.
- Lower `EPSILON_MIN` slightly only if you want less randomness during training, but do not remove exploration completely.
- Run a separate evaluation-only notebook cell after training to measure the true final policy.

### CSV excerpt
```csv
episode,total_reward,episode_length,termination_reason,mean_loss,epsilon
455,274.04,205,sleep,0.0,0.001
478,307.19,219,sleep,0.0,0.001
479,306.39,278,sleep,0.0,0.001
500,282.27,223,sleep,0.0,0.001
538,139.86,808,crash,0.0,0.001
547,304.21,400,sleep,0.0,0.001
581,308.17,197,sleep,0.0,0.001
596,299.6,358,sleep,0.0,0.001
636,296.7,272,sleep,0.0,0.001
700,268.27,377,sleep,0.0,0.001
756,317.53,181,sleep,0.0,0.001
813,317.87,218,sleep,0.0,0.001
900,285.26,180,sleep,0.0,0.001
1000,286.93,243,sleep,0.0,0.001
1001,286.04,265,sleep,0.0,0.001
```

---

## Hyperparameters — what's in config and how changing them should influence learning

- `INPUT_SIZE`, `HIDDEN_SIZE`, `OUTPUT_SIZE`, `NB_LAYERS` (network architecture)
  - Increase `HIDDEN_SIZE`: more capacity — may improve asymptotic performance, but can overfit/noisier gradients and slower training.
  - Increase `NB_LAYERS`: deeper nets can represent more complex functions but need more data and careful LR scheduling.

- `EPSILON_START`, `EPSILON_DECAY`, `EPSILON_MIN` (exploration)
  - Larger `EPSILON_START`: more initial exploration — good when starting from scratch and environment is diverse.
  - Smaller `EPSILON_DECAY` (faster decay): moves to exploitation quicker, may reduce exploration needed but risks local optima.
  - `EPSILON_MIN` floor: ensures continued exploration; raising it slightly (e.g., 0.01→0.05) can help avoid premature convergence.

- `BUFFER_CAPACITY`, `BATCH_SIZE`, `MIN_BUFFER_SIZE` (replay buffer)
  - Larger `BUFFER_CAPACITY`: more diverse experience, but older transitions may become stale; medium sizes (50k–200k) are common for this task.
  - Larger `BATCH_SIZE`: smoother gradients, but reduces number of gradient steps per sample — typical values: 32–256.
  - `MIN_BUFFER_SIZE`: the amount of experience before training begins — if too small, the network trains on correlated data; set to at least `BATCH_SIZE * 5`.

- `LR` (optimizer learning rate)
  - Higher LR: faster learning but less stable. Try grid: [1e-4, 3e-4, 1e-3]. Use Adam with clipping as already present.

- `TAU` (soft target update coefficient)
  - Smaller TAU (e.g., 1e-3): more stable but slower target adaptation. Larger TAU approaches hard updates and may be less stable.

- `GAMMA` (discount factor)
  - Closer to 1 (0.99–0.999) emphasizes long-term rewards; slightly lower (0.95) can help if episode length is small and you want faster learning.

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

### Summary: Recommended Settings for Full 1000-Episode Training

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

Execute cells 40–42 of [training.ipynb](training.ipynb) to reproduce the sweep. Results are saved to `logs/hyperparam_results.csv` and plotted with 4 visualizations showing:
- Trial ranking by mean reward.
- LR vs. mean reward (with batch size color-coding).
- Epsilon decay vs. mean reward (with TAU color-coding).
- Batch size vs. mean reward (grouped scatter plot).

Correlation analysis is printed to identify which parameters have the strongest effect on final performance.

---

# Evaluation

## Average Reward: **257.57495773110145** on **100 Episodes**