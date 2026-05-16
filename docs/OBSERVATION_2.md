# Observation 2 — Stable Training with Residual Dips

![Observation 2 - reward trend](../observations/2/loss_epsilon.png)

## Parameters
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

## Results

![Observation 2 video](../observations/2/final.gif)

- The run starts with many crashes and timeouts, then progressively shifts toward stable landings.
- The second half of training is much better than the first one, but it still contains a few sharp reward drops instead of a perfectly smooth plateau.
- The late curve is mostly positive, with several `sleep` episodes above 200, but a few isolated crashes still appear near the end.

## Performance Trajectory

### 1. **Episodes 1–30 (Exploration phase)**
- Mostly crashes with a few small positive episodes.
- Loss is still building, so the policy is unstable and heavily influenced by random actions.

### 2. **Episodes 30–90 (Learning phase)**
- The agent begins to discover useful landing behaviors.
- Rewards rise, but there are still many crashes and timeouts because epsilon remains high.

### 3. **Episodes 90–180 (Transition phase)**
- Successful landings become frequent.
- The curve is better, but it still alternates between strong episodes and occasional regressions.

### 4. **Episodes 180–300 (Late convergence phase)**
- Most episodes are `sleep` landings with rewards around 200–300.
- A few dips remain, such as episode 205 (`crash`), episode 215 (`crash`), episode 225 (`timeout`), and episode 298 (`crash`).
- The policy is usable, but not fully frozen into a perfect stable optimum.

## Negative Points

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

## CSV excerpt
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
