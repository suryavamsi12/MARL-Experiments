import vmas
import torch
from .models import Actor, Critic
from .buffer import Buffer
from .rollout import collect_rollout
from .ppo import ppo_update
from .metrics import EpisodeTracker
from .checkpoint import save_checkpoint, load_checkpoint

device = "cpu"

num_envs = 256
rollout_length = 128
num_agents = 3
action_dim = 2
max_steps = 500

num_iterations = 100
num_epochs = 4
minibatch_size = 1024

env = vmas.make_env(
    scenario="transport",
    num_envs=256,
    device=device,
    continuous_actions=True,
    n_agents=num_agents,
    max_steps=max_steps,
    terminated_truncated=True
)

obs = env.reset()
obs_dim = obs[0].shape[-1]
actor = Actor(input_dim=obs_dim).to(device)
critic = Critic(input_dim=obs_dim).to(device)
tracker = EpisodeTracker(num_envs, device)

buffer = Buffer(
    rollout_length=rollout_length,
    num_envs=num_envs,
    num_agents=num_agents,
    obs_dim=obs_dim,
    action_dim=action_dim,
    device=device
)

actor_optimizer = torch.optim.Adam(
    actor.parameters(),
    lr=3e-4
)

critic_optimizer = torch.optim.Adam(
    critic.parameters(),
    lr=3e-4
)

for it in range(num_iterations):
    obs = collect_rollout(env, actor, critic, buffer, obs, tracker)

    metrics = ppo_update(
        actor,
        critic,
        actor_optimizer,
        critic_optimizer,
        buffer,
        num_epochs=num_epochs,
        minibatch_size=minibatch_size
    )

    if (it + 1) % 5 == 0:
        save_checkpoint(
            actor,
            critic,
            actor_optimizer,
            critic_optimizer,
            it + 1,
            f"checkpoints/iteration_{it + 1}.pt"
        )

    episode_metrics = tracker.get_metrics()
    print(episode_metrics)
    print(
        f"Iteration: {it + 1}",
        f"Reward: {buffer.rewards.mean().item():.4f}",
        metrics
    )