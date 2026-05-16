# Documentation Index

This folder contains detailed analysis and guides for the Lunar Lander DQN project.

## Training Observations

Each observation documents a complete training run with specific hyperparameters and includes:
- Parameter configuration
- Training trajectory analysis
- Results and evaluation metrics
- Lessons learned and improvements

### [Observation 1: Learning then Collapse](OBSERVATION_1.md)
600-episode run showing early learning success followed by catastrophic forgetting.
**Key Issue:** Replay buffer mixing causes the agent to "unlearn" the landing strategy.

### [Observation 2: Stable Training with Residual Dips](OBSERVATION_2.md)
300-episode run with improved hyperparameters (longer epsilon decay, better target updates).
**Key Lesson:** Training noise is normal; evaluation without exploration is the real metric.

### [Observation 3: Stable Evaluation at 257 Mean Reward](OBSERVATION_3.md)
500-episode run achieving first genuinely stable policy with **257 mean evaluation reward**.
**Key Improvement:** Larger replay buffer + longer epsilon decay + lower epsilon_min.

### [Observation 4: 1000 Episodes, Most Stable Run](OBSERVATION_4.md)
1000-episode run - the final, most stable training run in the project.
**Performance:** Last 100 episodes avg 251.49; **91% success rate** (sleep landings).
**Recommendation:** Use Observation 4 as the best checkpoint for deployment.

---

## Guides

### [Hyperparameter Tuning Guide](HYPERPARAMETER_TUNING.md)

Complete guide to all hyperparameters, including:
- Individual parameter effects on training
- Tuning recommendations based on the hyperparameter sweep
- Key findings from the 12-trial random search
- Expected performance trajectories
- Troubleshooting guides

**Recommended Configuration (for 1000 episodes):**
```yaml
LR: 0.0003
EPSILON_DECAY: 10000
BATCH_SIZE: 32
BUFFER_CAPACITY: 100000
TAU: 0.003
GAMMA: 0.99
```

---

## Quick Reference

### To Run Training
```bash
jupyter notebook ../train.ipynb
```
See cells 1–28 for standard training, cells 32–42 for hyperparameter sweep.

### To Evaluate Trained Model
```bash
jupyter notebook ../eval.ipynb
```
Expects `../dqn_lunar_lander.pth` to exist.

### To View Results
Check `../logs/results.csv` for per-episode metrics.
Check `../logs/hyperparam_results.csv` for hyperparameter sweep results.

---

## Navigation

- **Main README:** [../README.md](../README.md) — Project overview, installation, quick start
- **Training Notebook:** [../train.ipynb](../train.ipynb) — Full training implementation
- **Evaluation Notebook:** [../eval.ipynb](../eval.ipynb) — Model evaluation script
- **Config File:** [../config.yaml](../config.yaml) — Hyperparameter settings
