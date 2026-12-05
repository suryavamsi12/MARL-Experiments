import imageio.v2 as imageio
import vmas
import torch
from .models import Actor

device = "cpu"
num_envs = 1
rollout_length = 128
num_agents = 3
action_dim = 2
max_steps = 500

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

checkpoint = torch.load(
    "checkpoints/iteration_30.pt",
    map_location=device,
    weights_only=True
)

actor.load_state_dict(checkpoint["actor"])
actor.eval()

@torch.no_grad()
def record_match(
    env,
    actor,
    output_path,
    deterministic=False,
    seed=42
):
    torch.manual_seed(seed)
    obs = env.reset(seed=seed)

    frames = []
    episode_return = 0

    for t in range(max_steps):
        observations = torch.stack(obs, dim=1)

        if deterministic:
            mean, std = actor(observations)
            actions = torch.tanh(mean)
        else:
            _, actions, _ = actor.sample_action(observations)

        env_actions = list(actions.unbind(dim=1))
        obs, rewards, terminated, truncated, info = env.step(env_actions)

        episode_return += torch.stack(rewards, dim=1)[0].mean().item()

        frames.append(
            env.render(
                mode="rgb_array",
                env_index=0
            )
        )

        if terminated[0] or truncated[0]:
            break

    imageio.mimsave(output_path, frames, fps=10)
    print("Episode return:", episode_return)
    print("Episode length:", t + 1)


if __name__ == "__main__":
    torch.manual_seed(42)

    untrained_actor = Actor(input_dim=obs_dim).to(device)
    untrained_actor.eval()

    record_match(
        env, untrained_actor,
        "untrained.mp4",
        deterministic=False
    )

    record_match(
        env, actor,
        "trained_stochastic.mp4",
        deterministic=False
    )

    record_match(
        env, actor,
        "trained_deterministic.mp4",
        deterministic=True
    )

    print("Policy log std:", actor.log_std.detach())
    print("Policy std:", actor.log_std.detach().exp())