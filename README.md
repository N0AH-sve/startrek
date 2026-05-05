# Lunar Lander — Project Report and Repro Instructions

Version: 0.0.1

**Short summary**
- This repository contains an initial DQN-based agent and training instrumentation for the Gymnasium `LunarLander-v3` environment. The current implementation is in [training.ipynb](training.ipynb) and saves logs to `logs/results.csv` and model checkpoints to `dqn_lunar_lander.pth`.

**Executive summary (what's here now)**
- Baseline components implemented:
  - Random / heuristic baseline (partially instrumented in the notebook).
  - A discrete DQN agent with an MLP policy (`QNetwork`), replay buffer, target network, and epsilon-greedy exploration.
  - Training loop with logging to CSV, plotting helper, model saving, and video recording of episodes.
- Artifacts produced by runs: [logs/results.csv](logs/results.csv), [dqn_lunar_lander.pth](dqn_lunar_lander.pth), and video(s) in the `lunarLanderTraining/` folder.

Videos
- Available recorded video(s):
  - [lunarLanderTraining/training-episode-0.mp4](lunarLanderTraining/training-episode-0.mp4)

Current implementation details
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

Observed limitations (current run-time behaviour)
- The notebook shows the core DQN pipeline but several practical improvements are not yet implemented or tuned (see "Axes for improvement").
- Reward scaling/normalization and observation normalization are not applied; this can slow learning or destabilize optimization.
- The replay sampler is uniform (no prioritized experience replay).
- Network architecture and hyperparameters are a reasonable default but not sweeped.

Axes for improvement (prioritized, ranked list)
1. Observation normalization and input scaling
   - Why: normalized inputs reduce gradient variance, improve training stability, and make hyperparameters more portable across seeds.
   - How: keep running mean/std or use `torch` BatchNorm/LayerNorm on inputs.
2. Reward processing and clipping
   - Why: very large/small rewards can destabilize Q-value targets; clipping or shaping (e.g., scaling engine penalties) improves robustness.
   - How: clip rewards to a bounded range or apply a reward scale factor.
3. Double DQN
   - Why: reduces overestimation bias of Q-values by decoupling action selection and evaluation.
   - How: use policy_net to select argmax action and target_net to estimate its Q-value.
4. Dueling architecture
   - Why: separates value and advantage streams, often improves sample efficiency and performance on control tasks.
5. Prioritized Replay
   - Why: focuses learning on transitions with large TD error; accelerates convergence in many settings.
6. Multi-seed experiments and statistical reporting
   - Why: RL runs have high variance — report mean ± 95% CI across ≥5 seeds.
7. Hyperparameter sweeps & automated logging
   - Why: systematic sweeps of `LR`, `BATCH_SIZE`, `BUFFER_CAPACITY`, `TAU`, `GAMMA`, and network size are required to find stable configurations.
8. Checkpointing and evaluation script
   - Why: separate `eval.py` to deterministically evaluate the saved policy across seeds and to produce final plots and videos.

Hyperparameters — what's in config and how changing them should influence learning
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

Suggested hyperparameter experiments (small matrix to try)
- Sweep 1 (stability): LR in [1e-4, 3e-4, 1e-3], BATCH_SIZE in [32, 64, 128]
- Sweep 2 (exploration): EPSILON_DECAY set to values producing half-life at [5k, 25k, 100k] steps
- Sweep 3 (buffer): BUFFER_CAPACITY in [50_000, 100_000, 200_000]
- Ablation: enable Double DQN vs baseline vs Dueling + Prioritized Replay.

Metrics to report (required for the defense)
- Per-run: episode reward, episode length, termination reason per episode (crash/sleep/out-of-view/timeout), mean loss, epsilon trajectory.
- Aggregated: mean ± 95% CI of returns over 100 consecutive episodes (requirement: mean ≥ 200).

One-click reproduction and commands
- Re-run the training notebook (simplest):

  1. Open `training.ipynb` in Jupyter and run all cells.
  2. Or from command line, convert the notebook to a script and run (example):

     python -m pip install -r requirements.txt
     jupyter nbconvert --to script training.ipynb --output training_run
     python training_run.py

- Deterministic seeds: set `random.seed(SEED)`, `numpy.random.seed(SEED)`, `torch.manual_seed(SEED)` and pass `seed` to `env.reset(seed=SEED)` as needed. Run with seeds 0..4 and aggregate results.

Files of interest
- Notebook: [training.ipynb](training.ipynb)
- Config: `config.yaml` (used by the notebook)
- Logs: [logs/results.csv](logs/results.csv)
- Checkpoint: [dqn_lunar_lander.pth](dqn_lunar_lander.pth)
- Video folder: [lunarLanderTraining/](lunarLanderTraining)


Run a small hyperparameter sweep for `LR` and `BATCH_SIZE` and collect CSV results into `logs/` for plotting.

