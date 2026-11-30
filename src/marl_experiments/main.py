import vmas
import torch

env = vmas.make_env(
    scenario="football",
    num_envs=1,
    device="cuda",
    continuous_actions=True,
    n_blue_agents=3,
    n_red_agents=3,
    ai_blue_agents=False,
    ai_red_agents=True,
    max_steps=500,
    dict_obs=True,
)

obs = env.reset()

import imageio.v2 as imageio

frames = []

for t in range(500):
    actions = env.get_random_actions()
    obs, rewards, dones, info = env.step(actions)

    frames.append(
        env.render(
            mode="rgb_array",
            env_index=0
        )
    )

    if dones.any():
        break

imageio.mimsave("match.mp4", frames, fps=10)