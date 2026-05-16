# Observation 1 — Learning then Collapse

![Observation 1 - reward trend](../observations/1/reward_trend.png)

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
    EPSILON_DECAY: 5000
    EPSILON_MIN: 0.01
  GAMMA: 0.99
  MAX_EPISODES: 600
  NB_VIDEOS: 10
  TAU: 0.005
  LR: 0.0003
```

## Results

![final.gif](../observations/1/final.gif)

- The curve improves after the first successful landings, then becomes unstable again.
- The agent reaches long successful stretches around the middle of the run, but the last third degrades instead of stabilizing.

## Performance Trajectory

### 1. **Episodes 1–50 (Exploration phase)**
- Highly chaotic: mostly crashes (rewards: -100 to -350 per episode)
- Around episode 50: **breakthrough** to first successful landing (reward: +225.57, termination: "sleep")
- Loss starts high (~2.3) but begins training

### 2. **Episodes 50–200 (Early learning)**
- Sporadic success: occasional landings (+200 reward) mixed with crashes
- Mean reward volatile, oscillating between -50 and +150
- Loss gradually decreases to 0.6–0.9 range; training appears healthy

### 3. **Episodes 200–400 (Mid-training convergence)**
- Most consistent performance phase
- Regular successful landings ("sleep" reason)
- Mean reward stabilizes around +200–250
- Loss remains steady (~0.6–0.8)
- **This is the "golden zone" — agent has learned a reasonable policy**

### 4. **Episodes 400–600 (Catastrophic collapse)**
- Sudden, dramatic degradation
- Episode 482: reward = **-703.47** (extreme crash far outside landing zone)
- Episode 483: reward = **-526.16**
- Episodes 450–600: **90%+ crash rate**, rewards consistently -50 to -700
- Mean loss increases to 0.8–1.2 (higher than mid-training)
- **Agent completely forgets the learned policy**

## Negative Points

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

## CSV excerpt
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
