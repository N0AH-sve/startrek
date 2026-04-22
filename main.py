import torch
import torch.nn as nn
import torch.nn.functional as F
import gymnasium as gym
import random
from collections import deque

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
    INPUT_SIZE = 8
    HIDDEN_SIZE = 256
    OUTPUT_SIZE = 4
    NB_LAYERS = 3

    TARGET_UPDATE_FREQ = 100

    EPSILON = 1.0
    EPSILON_DECAY = 0.9995
    EPSILON_MIN = 0.01

    BUFFER_CAPACITY = 50000
    BATCH_SIZE = 64
    MIN_BUFFER_SIZE = 1000

    replay_buffer = ReplayBuffer(BUFFER_CAPACITY)
    gamma = 0.99

    q_model = QNetwork(INPUT_SIZE, HIDDEN_SIZE, OUTPUT_SIZE, NB_LAYERS)
    target_model = QNetwork(INPUT_SIZE, HIDDEN_SIZE, OUTPUT_SIZE, NB_LAYERS)
    target_model.load_state_dict(q_model.state_dict())

    q_model.train()
    target_model.eval()

    optimizer = torch.optim.Adam(q_model.parameters(), lr=1e-3)

    env = gym.make("LunarLander-v3", render_mode="human")

    state, info = env.reset(seed=42)

    for i in range(1, 100000):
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

        if i % 1000 == 0:
            print(f"Step: {i}, Epsilon: {EPSILON:.3f}")

    env.close()

    torch.save({
        'q_model_state_dict': q_model.state_dict(),
        'target_model_state_dict': target_model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'epsilon': EPSILON,
    }, 'dqn_lunar_lander.pth')