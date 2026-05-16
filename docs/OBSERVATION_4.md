# Observation 4 — 1000 Episodes, Most Stable Run

![Observation 4 - training plots](../observations/4/plots.png)

## Parameters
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

## Results

| ![000](../observations/4/training-episode-0.gif) | ![200](../observations/4/training-episode-200.gif) |
|---|---|
| ![400](../observations/4/training-episode-400.gif) | ![800](../observations/4/training-episode-800.gif) |

- This is the cleanest and most stable training run in the project: the late episodes are dominated by successful landings, and the curve stays positive for long stretches.
- The overall mean reward is **193.66**, but the more relevant stability signal is the end of training: the last 100 episodes average **251.49** and the last 50 average **256.87**.
- The last 100 episodes contain **91 `sleep` landings out of 100**, which is the strongest evidence that the agent has converged to a reliable policy.
- The remaining failures are rare crash spikes rather than persistent collapse, so this run should be treated as the final stable reference.

## Performance Trajectory

### 1. **Episodes 1–100 (bootstrap phase)**
- Very noisy and mostly negative at the beginning.
- The agent is still discovering the control structure of LunarLander.

### 2. **Episodes 100–250 (learning phase)**
- Positive episodes become common.
- The policy starts to land consistently, but there are still abrupt regressions.

### 3. **Episodes 250–500 (consolidation phase)**
- The run transitions into a mostly stable regime.
- `sleep` episodes appear frequently and the reward curve stays much higher than in the earlier observations.

### 4. **Episodes 500–1000 (final stable phase)**
- The policy is now broadly reliable.
- Most episodes land successfully with rewards in the 240–310 range.
- The last part of the CSV shows long positive streaks with only a few isolated crash events.

## Negative Points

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

## CSV excerpt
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
