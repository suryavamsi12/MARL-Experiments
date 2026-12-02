import vmas
import torch
from .models import Actor, Critic
from .buffer import Buffer
from .rollout import collect_rollout
from .ppo import ppo_update

device = "cpu"

num_envs = 256
rollout_length = 128
num_agents = 3
obs_dim = 56
action_dim = 2
max_steps = 500

num_iterations = 100
num_epochs = 4
minibatch_size = 1024

env = vmas.make_env(
    scenario="football",
    num_envs=num_envs,
    device=device,
    continuous_actions=True,
    n_blue_agents=num_agents,
    n_red_agents=num_agents,
    ai_blue_agents=False,
    ai_red_agents=True,
    max_steps=max_steps,
    dict_obs=False,
    terminated_truncated=True
)

# obs = env.reset()

# import imageio.v2 as imageio

# frames = []

# for t in range(500):
#     actions = env.get_random_actions()
#     obs, rewards, terminated, truncated, info = env.step(actions)

#     frames.append(
#         env.render(
#             mode="rgb_array",
#             env_index=0
#         )
#     )

#     if dones.any():
#         break

# imageio.mimsave("match.mp4", frames, fps=10)

obs = env.reset()
actor = Actor(input_dim=56).to(device)
critic = Critic(input_dim=56).to(device)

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
    obs = collect_rollout(env, actor, critic, buffer, obs)

    metrics = ppo_update(
        actor,
        critic,
        actor_optimizer,
        critic_optimizer,
        buffer,
        num_epochs=num_epochs,
        minibatch_size=minibatch_size
    )

    print(
        f"Iteration: {it + 1}",
        f"Reward: {buffer.rewards.mean().item():.4f}",
        metrics
    )