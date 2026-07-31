import numpy as np
import random
import copy
import os
from collections import namedtuple, deque

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

# --- Configuration & Hyperparameters ---
# Buffer size and batch size are tuned for high-throughput learning
BUFFER_SIZE = int(1e6)
BATCH_SIZE = 256
GAMMA = 0.99
TAU = 1e-3
LR_ACTOR = 1e-4
LR_CRITIC = 1e-3  # Slightly faster critic convergence often stabilizes the actor's learning signal
WEIGHT_DECAY = 1e-2 # L2 weight decay for the critic to prevent Q-value overestimation

# Exploration Noise settings
NOISE_START = 1.0
NOISE_DECAY = 0.9999
NOISE_MIN = 0.05

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

def hidden_init(layer):
    fan_in = layer.weight.data.size()[0]
    lim = 1. / np.sqrt(fan_in)
    return (-lim, lim)

class Actor(nn.Module):
    """Actor (Policy) Model: Maps states to optimal continuous actions."""
    def __init__(self, state_size, action_size, seed, fc1_units=400, fc2_units=300):
        super(Actor, self).__init__()
        self.seed = torch.manual_seed(seed)
        self.fc1 = nn.Linear(state_size, fc1_units)
        self.ln1 = nn.LayerNorm(fc1_units) # Added LayerNorm for stability
        self.fc2 = nn.Linear(fc1_units, fc2_units)
        self.ln2 = nn.LayerNorm(fc2_units) # Added LayerNorm for stability
        self.fc3 = nn.Linear(fc2_units, action_size)
        self.reset_parameters()

    def reset_parameters(self):
        self.fc1.weight.data.uniform_(*hidden_init(self.fc1))
        self.fc2.weight.data.uniform_(*hidden_init(self.fc2))
        self.fc3.weight.data.uniform_(-3e-3, 3e-3)

    def forward(self, state):
        x = F.relu(self.ln1(self.fc1(state)))
        x = F.relu(self.ln2(self.fc2(x)))
        return torch.tanh(self.fc3(x))

class Critic(nn.Module):
    """Critic (Value) Model: Evaluates the (state, joint_action) pair."""
    def __init__(self, state_size, action_size, seed, fcs1_units=400, fc2_units=300):
        super(Critic, self).__init__()
        self.seed = torch.manual_seed(seed)
        self.fcs1 = nn.Linear(state_size, fcs1_units)
        self.ln1 = nn.LayerNorm(fcs1_units) # Added LayerNorm for stability
        self.fc2 = nn.Linear(fcs1_units + action_size, fc2_units)
        self.fc3 = nn.Linear(fc2_units, 1)
        self.reset_parameters()

    def reset_parameters(self):
        self.fcs1.weight.data.uniform_(*hidden_init(self.fcs1))
        self.fc2.weight.data.uniform_(*hidden_init(self.fc2))
        self.fc3.weight.data.uniform_(-3e-3, 3e-3)

    def forward(self, state, action):
        xs = F.relu(self.ln1(self.fcs1(state)))
        x = torch.cat((xs, action), dim=1)
        x = F.relu(self.fc2(x))
        return self.fc3(x)

class MADDPGAgent:
    """Agent implementing individual MADDPG logic."""
    def __init__(self, state_size, action_size, agent_id, num_agents, random_seed):
        self.state_size = state_size
        self.action_size = action_size
        self.agent_id = agent_id
        
        # Local and Target Actor Networks
        self.actor_local = Actor(state_size, action_size, random_seed).to(device)
        self.actor_target = Actor(state_size, action_size, random_seed).to(device)
        self.actor_optimizer = optim.Adam(self.actor_local.parameters(), lr=LR_ACTOR)

        # Local and Target Critic Networks (Centralized Input)
        # Note: Critic receives global state and joint actions
        critic_input_size = state_size * num_agents
        critic_action_size = action_size * num_agents
        self.critic_local = Critic(critic_input_size, critic_action_size, random_seed).to(device)
        self.critic_target = Critic(critic_input_size, critic_action_size, random_seed).to(device)
        self.critic_optimizer = optim.Adam(self.critic_local.parameters(), lr=LR_CRITIC, weight_decay=WEIGHT_DECAY)

        self.noise_scale = NOISE_START
        self.hard_copy_weights(self.actor_target, self.actor_local)
        self.hard_copy_weights(self.critic_target, self.critic_local)
        
    def hard_copy_weights(self, target, source):
        for target_param, param in zip(target.parameters(), source.parameters()):
            target_param.data.copy_(param.data)

    def act(self, state, add_noise=True):
        """Returns actions for given state as per current policy."""
        state = torch.from_numpy(state).float().to(device)
        self.actor_local.eval()
        with torch.no_grad():
            action = self.actor_local(state).cpu().data.numpy()
        self.actor_local.train()
        
        if add_noise:
            # Gaussian exploration noise
            action += np.random.normal(0, 0.1, size=action.shape) * self.noise_scale
            
        return np.clip(action, -1, 1)

    def decay_noise(self):
        """Decay the scale of exploration noise over time."""
        self.noise_scale = max(NOISE_MIN, self.noise_scale * NOISE_DECAY)

    def learn(self, experiences, gamma, all_next_actions, all_actions):
        """Update policy and value parameters using given batch of experiences."""
        states, _, rewards, next_states, dones = experiences
        
        # Reshape for centralized training
        full_states = states.view(BATCH_SIZE, -1)
        full_next_states = next_states.view(BATCH_SIZE, -1)
        
        # --- Update Critic ---
        # Get Q values for next states using target networks
        Q_targets_next = self.critic_target(full_next_states, all_next_actions)
        # Compute Q targets for current states (Bellman equation)
        Q_targets = rewards + (gamma * Q_targets_next * (1 - dones))
        # Compute Critic Loss (MSE)
        Q_expected = self.critic_local(full_states, all_actions)
        critic_loss = F.mse_loss(Q_expected, Q_targets)
        
        # Minimize Critic Loss
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic_local.parameters(), 1.0) # Gradient clipping for stability
        self.critic_optimizer.step()

        # --- Update Actor ---
        # Get the predicted actions for the current agent
        local_states = states[:, self.agent_id*self.state_size:(self.agent_id+1)*self.state_size]
        actions_pred = self.actor_local(local_states)
        
        # Replace the current agent's actions in the joint actions tensor
        all_actions_clone = all_actions.clone()
        all_actions_clone[:, self.agent_id*self.action_size:(self.agent_id+1)*self.action_size] = actions_pred
        
        # Actor objective: maximize the Critic's evaluation (hence the negative sign for Gradient Descent)
        actor_loss = -self.critic_local(full_states, all_actions_clone).mean()
        
        # Minimize Actor Loss
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        # --- Soft Update Target Networks ---
        self.soft_update(self.critic_local, self.critic_target, TAU)
        self.soft_update(self.actor_local, self.actor_target, TAU)

        return actor_loss.item(), critic_loss.item()

    def soft_update(self, local_model, target_model, tau):
        """Soft update model parameters: θ_target = τ*θ_local + (1 - τ)*θ_target"""
        for target_param, local_param in zip(target_model.parameters(), local_model.parameters()):
            target_param.data.copy_(tau*local_param.data + (1.0-tau)*target_param.data)

class ReplayBuffer:
    """Efficient buffer to store and sample agent experiences."""
    def __init__(self, action_size, buffer_size, batch_size, seed):
        self.memory = deque(maxlen=buffer_size)
        self.batch_size = batch_size
        self.experience = namedtuple("Experience", field_names=["state", "action", "reward", "next_state", "done"])
        random.seed(seed)
    
    def add(self, state, action, reward, next_state, done):
        """Add a new experience to memory."""
        e = self.experience(state, action, reward, next_state, done)
        self.memory.append(e)
    
    def sample(self):
        """Randomly sample a batch of experiences from memory."""
        experiences = random.sample(self.memory, k=self.batch_size)
        
        states = torch.from_numpy(np.vstack([e.state for e in experiences if e is not None])).float().to(device)
        actions = torch.from_numpy(np.vstack([e.action for e in experiences if e is not None])).float().to(device)
        rewards = torch.from_numpy(np.vstack([e.reward for e in experiences if e is not None])).float().to(device)
        next_states = torch.from_numpy(np.vstack([e.next_state for e in experiences if e is not None])).float().to(device)
        dones = torch.from_numpy(np.vstack([e.done for e in experiences if e is not None]).astype(np.uint8)).float().to(device)
        
        return (states, actions, rewards, next_states, dones)

    def __len__(self):
        """Return the current size of internal memory."""
        return len(self.memory)