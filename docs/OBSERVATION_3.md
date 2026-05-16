# Observation 3 — Stable Evaluation at 257 Mean Reward

![Observation 3 - training plots](../observations/3/plots.png)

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
    EPSILON_DECAY: 100000
    EPSILON_MIN: 0.001
  GAMMA: 0.99
  MAX_EPISODES: 500
  NB_VIDEOS: 5
  TAU: 0.003
  LR: 0.0003
```

## Results

| ![000](../observations/3/training-episode-0.gif) | ![200](../observations/3/training-episode-200.gif) |
|---|---|
| ![400](../observations/3/training-episode-400.gif) | |

- The run is much more stable than the previous ones: the curve stays mostly in the positive range and the late episodes are no longer dominated by crashes.
- The evaluation pass reports a **mean reward of 257**, which confirms the policy is actually usable and not just lucky during training.
- The remaining dips are smaller and more isolated, so the model looks like it has converged to a decent landing policy.

## Performance Trajectory

### 1. **Episodes 1–50 (exploration phase)**
- Still chaotic, with many crashes and a few timeouts.
- The agent is collecting experience and the policy is not yet reliable.

### 2. **Episodes 50–150 (learning phase)**
- Rewards start to climb and the first consistent landings appear.
- The curve is less noisy than in the early phase, but still not fully stable.

### 3. **Episodes 150–300 (consolidation phase)**
- Successful landings become frequent.
- The replay buffer and target network are now reinforcing a better policy instead of the early crash behavior.

### 4. **Episodes 300–500 (stable convergence phase)**
- Most episodes stay in the positive reward range.
- The occasional regression remains, but the policy is no longer collapsing like in Observation 1.
- This is the first run where the model looks genuinely stable at the end of training.

## Negative Points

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

## CSV excerpt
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

## Improvement
- The model is **much more stable than before**
