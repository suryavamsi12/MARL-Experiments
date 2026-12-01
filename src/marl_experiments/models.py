import torch
from torch.distributions import Normal, TanhTransform 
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
        log_prob = (dist.log_prob(z) - TanhTransform().log_abs_det_jacobian(z, action)).sum(dim=-1)
        return z, action, log_prob

    def evaluate_action(self, x, z):
        mean, std = self(x)
        dist = Normal(mean, std)
        action = torch.tanh(z)
        new_log_prob = (dist.log_prob(z) - TanhTransform().log_abs_det_jacobian(z, action)).sum(dim=-1)
        return new_log_prob


class Critic(nn.Module):
    def __init__(self, input_dim, hidden_dim=128):
        super().__init__()
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.layer2 = nn.Linear(hidden_dim, hidden_dim)
        self.layer3 = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        value = torch.tanh(self.layer1(x))
        value = torch.tanh(self.layer2(value))
        value = self.layer3(value)
        return value.squeeze(dim=-1)

# actor = Actor(input_dim=56)
# obs = torch.randn(256, 56)

# with torch.no_grad():
#     z, action, old_log_prob = actor.sample_action(obs)
#     new_log_prob = actor.evaluate_action(obs, z)

#     print(torch.allclose(old_log_prob, new_log_prob))
#     print(old_log_prob.shape)

# ratio = torch.exp(new_log_prob - old_log_prob)
# print(f"Ratio min: {ratio.min()}, Ratio max : {ratio.max()}")

# critic = Critic(input_dim=56)
# obs = torch.randn(256, 56)

# with torch.no_grad():
#     values = critic(obs)
#     print(values.shape)