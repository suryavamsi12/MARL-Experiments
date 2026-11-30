import torch
from torch.distributions import Normal
import torch.nn as nn

class Actor(nn.Module):
    def __init__(self, input_dim, hidden_dim=128):
        super().__init__()
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.layer2 = nn.Linear(hidden_dim, hidden_dim)
        self.layer3 = nn.Linear(hidden_dim, 2)
        self.log_std = nn.Parameter(torch.zeros(2))

    def forward(self, x):
        x = self.layer1(x)
        x = torch.tanh(x)
        x = self.layer2(x)
        x = torch.tanh(x)
        x = self.layer3(x)
        std = torch.exp(self.log_std)
        return x, std

    def sample_action(self, x):
        mean, std = self(x)
        dist = Normal(mean, std)
        z = dist.sample()
        action = torch.tanh(z)
        return z, action

actor = Actor(input_dim=56)
obs = torch.randn(256, 56)
z, action = actor.sample_action(obs)

print(z.shape)
print(action.shape)

print("Raw sample range:", z.min(), z.max())
print("Action range:", action.min(), action.max())