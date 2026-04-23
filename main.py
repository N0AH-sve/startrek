import torch
import torch.nn as nn
import torch.nn.functional as F
import gymnasium as gym
import random
from collections import deque
import yaml

class QNetwork(torch.nn.Module):
    def __init__(self, input_size, hidden_size, output_size, nb_layers=2):
        super(QNetwork, self).__init__()
        self.layers = nn.ModuleList(
            [nn.Linear(input_size, hidden_size)] +
            [nn.Linear(hidden_size, hidden_size) for _ in range(nb_layers - 1)] +
            [nn.Linear(hidden_size, output_size)]
        )

    def forward(self, x):
        for layer in self.layers[:-1]:
            x = F.relu(layer(x))
        return self.layers[-1](x)

class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    # FIX: Added 'done' flag
    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            torch.tensor(states, dtype=torch.float32),
            torch.tensor(actions, dtype=torch.long),
            torch.tensor(rewards, dtype=torch.float32),
            torch.tensor(next_states, dtype=torch.float32),
            torch.tensor(dones, dtype=torch.float32) # FIX: Return dones
        )

    def __len__(self):
        return len(self.buffer)

if __name__ == "__main__":
    with open("config.yaml") as file:
        data = yaml.load(file, Loader=yaml.FullLoader)
    print(data)

    nn_cfg = data.get("neural-network")
    if not nn_cfg:
        raise ValueError("Missing neural-network section in config.yaml") 

    INPUT_SIZE = nn_cfg.get("INPUT_SIZE")
    if not INPUT_SIZE:
        raise ValueError("Missing INPUT_SIZE in neural-network section of config.yaml")
    HIDDEN_SIZE = nn_cfg.get("NB_NEURONS")
    if not HIDDEN_SIZE:
        raise ValueError("Missing NB_NEURONS in neural-network section of config.yaml")
    OUTPUT_SIZE = nn_cfg.get("OUTPUT_SIZE")
    if not OUTPUT_SIZE:
        raise ValueError("Missing OUTPUT_SIZE in neural-network section of config.yaml")
    NB_LAYERS = nn_cfg.get("NB_LAYERS")
    if not NB_LAYERS:
        raise ValueError("Missing NB_LAYERS in neural-network section of config.yaml")

    train_cfg = data.get("training")

    TARGET_UPDATE_FREQ = train_cfg.get("TARGET_UPDATE_FREQ")
    if not TARGET_UPDATE_FREQ:
        raise ValueError("Missing TARGET_UPDATE_FREQ in training section of config.yaml")

    espilong_cfg = train_cfg.get("epsilon-greedy")
    EPSILON = espilong_cfg.get("EPSILON")
    if not EPSILON:
        raise ValueError("Missing EPSILON in epsilon-greedy section of training section in config.yaml")
    EPSILON_DECAY = espilong_cfg.get("EPSILON_DECAY")
    if not EPSILON_DECAY:
        raise ValueError("Missing EPSILON_DECAY in epsilon-greedy section of training section in config.yaml")
    EPSILON_MIN = espilong_cfg.get("EPSILON_MIN")
    if not EPSILON_MIN:
        raise ValueError("Missing EPSILON_MIN in epsilon-greedy section of training section in config.yaml")

    buffer_cfg = train_cfg.get("buffer")
    BUFFER_CAPACITY = buffer_cfg.get("BUFFER_CAPACITY")
    if not BUFFER_CAPACITY:
        raise ValueError("Missing BUFFER_CAPACITY in buffer section of training section in config.yaml")
    BATCH_SIZE = buffer_cfg.get("BATCH_SIZE")
    if not BATCH_SIZE:
        raise ValueError("Missing BATCH_SIZE in buffer section of training section in config.yaml")
    MIN_BUFFER_SIZE = buffer_cfg.get("MIN_BUFFER_SIZE")
    if not MIN_BUFFER_SIZE:
        raise ValueError("Missing MIN_BUFFER_SIZE in buffer section of training section in config.yaml")

    NB_EPISODES = train_cfg.get("MAX_EPISODES")
    if not NB_EPISODES:
        raise ValueError("Missing MAX_EPISODES in training section of config.yaml")
    if NB_EPISODES <= 0:
        raise ValueError("MAX_EPISODES must be greater than 0 in training section of config.yaml")
    NB_VIDEOS = train_cfg.get("NB_VIDEOS")
    if not NB_VIDEOS:
        raise ValueError("Missing NB_VIDEOS in training section of config.yaml")

    replay_buffer = ReplayBuffer(BUFFER_CAPACITY)
    gamma = train_cfg.get("GAMMA")
    if not gamma:
        raise ValueError("Missing GAMMA in training section of config.yaml")

    q_model = QNetwork(INPUT_SIZE, HIDDEN_SIZE, OUTPUT_SIZE, NB_LAYERS)
    target_model = QNetwork(INPUT_SIZE, HIDDEN_SIZE, OUTPUT_SIZE, NB_LAYERS)
    target_model.load_state_dict(q_model.state_dict())

    q_model.train()
    target_model.eval()

    optimizer = torch.optim.Adam(q_model.parameters(), lr=1e-3)

    env = gym.make("LunarLander-v3", render_mode="human")

    state, info = env.reset(seed=42)

    for i in range(1, NB_EPISODES):
        input_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0)

        if random.random() < EPSILON:
            q_action = env.action_space.sample()
        else:
            with torch.no_grad():
                q_action = torch.argmax(q_model(input_tensor), dim=1).item()

        next_state, reward, terminated, truncated, info = env.step(q_action)
        done = terminated or truncated

        replay_buffer.push(state, q_action, reward, next_state, float(terminated))

        if len(replay_buffer) >= MIN_BUFFER_SIZE:
            states, actions, rewards, next_states, dones = replay_buffer.sample(BATCH_SIZE)

            with torch.no_grad():
                target_max = target_model(next_states).max(dim=1).values
                target_values = rewards + gamma * target_max * (1 - dones)

            q_values = q_model(states).gather(1, actions.unsqueeze(1)).squeeze(1)
            loss = F.mse_loss(q_values, target_values)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        if i % TARGET_UPDATE_FREQ == 0:
            target_model.load_state_dict(q_model.state_dict())

        if done:
            state, info = env.reset()
        else:
            state = next_state

        EPSILON = max(EPSILON_MIN, EPSILON * EPSILON_DECAY)

        if i % (NB_EPISODES // NB_VIDEOS) == 0:
            print(f"Step: {i}, Epsilon: {EPSILON:.3f}")

    env.close()

    torch.save({
        'q_model_state_dict': q_model.state_dict(),
        'target_model_state_dict': target_model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'epsilon': EPSILON,
    }, 'dqn_lunar_lander.pth')