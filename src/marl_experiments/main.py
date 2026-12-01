import vmas
import torch
from .models import Actor, Critic
from .buffer import Buffer
from .rollout import collect_rollout

device = "cuda"

env = vmas.make_env(
    scenario="football",
    num_envs=4,
    device=device,
    continuous_actions=True,
    n_blue_agents=3,
    n_red_agents=3,
    ai_blue_agents=False,
    ai_red_agents=True,
    max_steps=5,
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
    rollout_length=128,
    num_envs=4,
    num_agents=3,
    obs_dim=56,
    action_dim=2,
    device=device
)

obs = collect_rollout(env, actor, critic, buffer, obs)

print("Buffer pointer:", buffer.ptr)
print("Advantages:", buffer.advantages.shape)
print("Returns:", buffer.returns.shape)

print("Terminations:", buffer.terminated.sum().item())
print("Truncations:", buffer.truncated.sum().item())
