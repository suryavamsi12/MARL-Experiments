import torch

@torch.no_grad()
def collect_rollout(env, actor, critic, buffer, obs, tracker):
    buffer.reset()

    for t in range(buffer.rollout_length):
        observations = torch.stack(obs, dim=1)
        z, actions, log_probs = actor.sample_action(observations)
        values = critic(observations)

        env_actions = list(actions.unbind(dim=1))

        obs, rewards, terminated, truncated, info = env.step(env_actions)

        # get wins, losses and draws
        # goal_rewards = env.scenario._sparse_reward_blue

        next_observations = torch.stack(obs, dim=1)
        rewards = torch.stack(rewards, dim=1)

        # tracker.update(rewards, terminated, truncated, goal_rewards)

        next_values = critic(next_observations)

        buffer.add(observations, z, log_probs, rewards, values, next_values, terminated, truncated)

        done = terminated | truncated
        done_indices = done.nonzero(as_tuple=True)[0]

        for idx in done_indices.tolist():
            obs = env.reset_at(idx)

    buffer.compute_gae()

    return obs

