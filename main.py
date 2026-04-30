import torch
import torch.nn as nn
import torch.nn.functional as F
import gymnasium as gym
import random
from collections import namedtuple, deque
import yaml
import math
from itertools import count
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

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


Transition = namedtuple('Transition',
                        ('state', 'action', 'next_state', 'reward', 'done'))

class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    # FIX: Added 'done' flag
    def push(self, state, action, reward, next_state, done):
        self.buffer.append(Transition(state, action, next_state, reward, done))

    # def sample(self, batch_size):
    #     batch = random.sample(self.buffer, batch_size)
    #     states, actions, rewards, next_states, dones = zip(*batch)
    #     return (
    #         torch.stack(states).to(device),
    #         torch.stack(actions).to(device),
    #         torch.stack(rewards).to(device),
    #         next_states,  # Keep as tuple so None values can be detected
    #         torch.tensor(dones, dtype=torch.float32, device=device)
    #     )
    def sample(self, batch_size):
        return random.sample(self.buffer, batch_size)

    def __len__(self):
        return len(self.buffer)

steps_done = 0

def select_action(state, policy_net, action_space):
    global steps_done
    sample = random.random()
    eps_threshold = EPSILON_MIN + (EPSILON_START - EPSILON_MIN) * \
        math.exp(-1. * steps_done / EPSILON_DECAY)
    steps_done += 1
    if sample > eps_threshold:
        with torch.no_grad():
            return policy_net(state).max(1).indices.view(1, 1)
    else:
        return torch.tensor([[action_space.sample()]], device=device, dtype=torch.long)

def optimize_model():
    if len(replay_buffer) < max(BATCH_SIZE, MIN_BUFFER_SIZE):
        return
    transitions = replay_buffer.sample(BATCH_SIZE)
    batch = Transition(*zip(*transitions))

    non_final_mask = torch.tensor(tuple(map(lambda s: s is not None,
                                          batch.next_state)), device=device, dtype=torch.bool)
    non_final_next_states = torch.cat([s for s in batch.next_state
                                                if s is not None])
    state_batch = torch.cat(batch.state)
    action_batch = torch.cat(batch.action)
    reward_batch = torch.cat(batch.reward)

    state_action_values = q_model(state_batch).gather(1, action_batch)

    next_state_values = torch.zeros(BATCH_SIZE, device=device)
    with torch.no_grad():
        next_state_values[non_final_mask] = target_model(non_final_next_states).max(1).values

    expected_state_action_values = (next_state_values * GAMMA) + reward_batch

    criterion = nn.SmoothL1Loss()
    loss = criterion(state_action_values, expected_state_action_values.unsqueeze(1))

    optimizer.zero_grad()
    loss.backward()

    torch.nn.utils.clip_grad_value_(q_model.parameters(), 100)
    optimizer.step()

episode_rewards = []


def plot_durations(show_result=False):
    plt.figure(1)
    rewards_t = torch.tensor(episode_rewards, dtype=torch.float)
    if show_result:
        plt.title('Result')
    else:
        plt.clf()
        plt.title('Training...')
    plt.xlabel('Episode')
    plt.ylabel('Total Reward')
    plt.plot(rewards_t.numpy())
    if len(rewards_t) >= 100:
        means = rewards_t.unfold(0, 100, 1).mean(1).view(-1)
        means = torch.cat((torch.zeros(99), means))
        plt.plot(means.numpy())

    plt.pause(0.001)
    if is_ipython:
        if not show_result:
            display.display(plt.gcf())
            display.clear_output(wait=True)
        else:
            display.display(plt.gcf())

if __name__ == "__main__":

    is_ipython = 'inline' in matplotlib.get_backend()
    if is_ipython:
        from IPython import display
    
    plt.ion()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else
        "mps" if torch.backends.mps.is_available() else
        "cpu"
    )

    with open("config.yaml") as file:
        data = yaml.safe_load(file)
    nn_cfg = data.get("neural-network")
    if nn_cfg is None:
        raise ValueError("Missing neural-network section in config.yaml") 

    INPUT_SIZE = nn_cfg.get("INPUT_SIZE")
    if INPUT_SIZE is None:
        raise ValueError("Missing INPUT_SIZE in neural-network section of config.yaml")
    HIDDEN_SIZE = nn_cfg.get("NB_NEURONS")
    if HIDDEN_SIZE is None:
        raise ValueError("Missing NB_NEURONS in neural-network section of config.yaml")
    OUTPUT_SIZE = nn_cfg.get("OUTPUT_SIZE")
    if OUTPUT_SIZE is None:
        raise ValueError("Missing OUTPUT_SIZE in neural-network section of config.yaml")
    NB_LAYERS = nn_cfg.get("NB_LAYERS")
    if NB_LAYERS is None:
        raise ValueError("Missing NB_LAYERS in neural-network section of config.yaml")

    train_cfg = data.get("training")
    if train_cfg is None:
        raise ValueError("Missing training section in config.yaml")

    TARGET_UPDATE_FREQ = train_cfg.get("TARGET_UPDATE_FREQ")
    if TARGET_UPDATE_FREQ is None:
        raise ValueError("Missing TARGET_UPDATE_FREQ in training section of config.yaml")

    epsilon_cfg = train_cfg.get("epsilon-greedy")
    if epsilon_cfg is None:
        raise ValueError("Missing epsilon-greedy section in training section of config.yaml")
    EPSILON_START = epsilon_cfg.get("EPSILON_START")
    if EPSILON_START is None:
        raise ValueError("Missing EPSILON_START in epsilon-greedy section of training section in config.yaml")
    EPSILON_DECAY = epsilon_cfg.get("EPSILON_DECAY")
    if EPSILON_DECAY is None:
        raise ValueError("Missing EPSILON_DECAY in epsilon-greedy section of training section in config.yaml")
    EPSILON_MIN = epsilon_cfg.get("EPSILON_MIN")
    if EPSILON_MIN is None:
        raise ValueError("Missing EPSILON_MIN in epsilon-greedy section of training section in config.yaml")

    buffer_cfg = train_cfg.get("buffer")
    if buffer_cfg is None:
        raise ValueError("Missing buffer section in training section of config.yaml")
    BUFFER_CAPACITY = buffer_cfg.get("BUFFER_CAPACITY")
    if BUFFER_CAPACITY is None:
        raise ValueError("Missing BUFFER_CAPACITY in buffer section of training section in config.yaml")
    BATCH_SIZE = buffer_cfg.get("BATCH_SIZE")
    if BATCH_SIZE is None:
        raise ValueError("Missing BATCH_SIZE in buffer section of training section in config.yaml")
    MIN_BUFFER_SIZE = buffer_cfg.get("MIN_BUFFER_SIZE")
    if MIN_BUFFER_SIZE is None:
        raise ValueError("Missing MIN_BUFFER_SIZE in buffer section of training section in config.yaml")

    NB_EPISODES = train_cfg.get("MAX_EPISODES")
    if NB_EPISODES is None:
        raise ValueError("Missing MAX_EPISODES in training section of config.yaml")
    if NB_EPISODES <= 0:
        raise ValueError("MAX_EPISODES must be greater than 0 in training section of config.yaml")
    NB_VIDEOS = train_cfg.get("NB_VIDEOS")
    if NB_VIDEOS is None:
        raise ValueError("Missing NB_VIDEOS in training section of config.yaml")
    
    LR = 3e-4
    if LR is None:
        raise ValueError("Missing LR in training section of config.yaml")
    if LR <= 0:
        raise ValueError("LR must be greater than 0 in training section of config.yaml")
    
    TAU = train_cfg.get("TAU")
    if TAU is None:
        raise ValueError("Missing TAU in training section of config.yaml")

    GAMMA = train_cfg.get("GAMMA")
    if GAMMA is None:
        raise ValueError("Missing GAMMA in training section of config.yaml")

    q_model = QNetwork(INPUT_SIZE, HIDDEN_SIZE, OUTPUT_SIZE, NB_LAYERS).to(device)
    target_model = QNetwork(INPUT_SIZE, HIDDEN_SIZE, OUTPUT_SIZE, NB_LAYERS).to(device)
    target_model.load_state_dict(q_model.state_dict())

    q_model.train()
    target_model.eval()

    optimizer = torch.optim.Adam(q_model.parameters(), lr=LR)
    replay_buffer = ReplayBuffer(BUFFER_CAPACITY)

    env = gym.make("LunarLander-v3")

    for i in range(1, NB_EPISODES):
        state, info = env.reset()
        state = torch.tensor(state, device=device, dtype=torch.float32).unsqueeze(0)
        episode_reward = 0.0
        for t in count():
            q_action = select_action(state, q_model, env.action_space)
            observation, reward, terminated, truncated, _ = env.step(q_action.item())
            reward = torch.tensor([reward], device=device, dtype=torch.float32)
            done = terminated or truncated

            if terminated:
                next_state = None
            else:
                next_state = torch.tensor(observation, device=device, dtype=torch.float32).unsqueeze(0)

            replay_buffer.push(state, q_action, reward, next_state, float(terminated))
            episode_reward += reward.item()
            state = next_state
            optimize_model()

            target_net_state_dict = target_model.state_dict()
            policy_net_state_dict = q_model.state_dict()
            for key in policy_net_state_dict:
                target_net_state_dict[key] = policy_net_state_dict[key]*TAU + target_net_state_dict[key]*(1-TAU)
            target_model.load_state_dict(target_net_state_dict)

            if done:
                episode_rewards.append(episode_reward)
                plot_durations()
                break
        print_interval = NB_EPISODES // NB_VIDEOS
        if print_interval > 0 and i % print_interval == 0:
            print(f"Step: {i}, Epsilon: {EPSILON_START:.3f}")

    env.close()

    torch.save({
        'q_model_state_dict': q_model.state_dict(),
        'target_model_state_dict': target_model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'epsilon': EPSILON_START,
    }, 'dqn_lunar_lander.pth')