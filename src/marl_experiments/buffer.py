import torch

class Buffer:
    def __init__(
        self,
        rollout_length,
        num_envs,
        num_agents,
        obs_dim,
        action_dim,
        device="cpu"
    ):
        self.rollout_length = rollout_length
        self.num_envs = num_envs
        self.num_agents = num_agents
        self.device = device
        self.ptr = 0

        shape = (rollout_length, num_envs, num_agents)
        self.observations = torch.zeros(
            (*shape, obs_dim),
            dtype=torch.float32,
            device=device
        )

        self.rewards = torch.zeros(
            shape,
            dtype=torch.float32,
            device=device
        )

        self.actions = torch.zeros(
            (*shape, action_dim),
            dtype=torch.float32,
            device=device
        )

        self.log_probs = torch.zeros(
            shape,
            dtype=torch.float32,
            device=device
        )

        self.values = torch.zeros(
            shape,
            dtype=torch.float32,
            device=device
        )

        self.next_values = torch.zeros(
            shape,
            dtype=torch.float32,
            device=device
        )

        self.terminated = torch.zeros(
            shape[:-1],
            dtype=torch.bool,
            device=device
        )

        self.truncated = torch.zeros(
            shape[:-1],
            dtype=torch.bool,
            device=device
        )

        self.advantages = torch.zeros(
            shape,
            dtype=torch.float32,
            device=device
        )

        self.returns = torch.zeros(
            shape,
            dtype=torch.float32,
            device=device
        )

    def add(
        self,
        observations,
        actions,
        log_probs,
        rewards,
        values,
        next_values,
        terminated,
        truncated
    ):
        assert self.ptr < self.rollout_length, "Rollout buffer is full"
        self.observations[self.ptr] = observations
        self.actions[self.ptr] = actions
        self.log_probs[self.ptr] = log_probs
        self.rewards[self.ptr] = rewards
        self.values[self.ptr] = values
        self.next_values[self.ptr] = next_values
        self.terminated[self.ptr] = terminated
        self.truncated[self.ptr] = truncated
        self.ptr += 1

    def reset(self):
        self.ptr = 0

    def compute_gae(self, gamma=0.99, lam=0.95):
        assert self.ptr == self.rollout_length

        gae = torch.zeros(
            (self.num_envs, self.num_agents),
            device=self.device
        )

        with torch.no_grad():
            for t in reversed(range(self.rollout_length)):
                m_bootstrap = 1 - self.terminated[t].float().unsqueeze(-1)
                m_continuation = 1 - (self.terminated[t] | self.truncated[t]).float().unsqueeze(-1)

                td_error = self.rewards[t] + gamma*m_bootstrap*self.next_values[t] - self.values[t]
                gae = td_error + gamma*lam*m_continuation*gae
                self.advantages[t] = gae

            self.returns = self.advantages + self.values 


    def get_batches(self, minibatch_size):
        assert self.ptr == self.rollout_length

        observations = self.observations.reshape(-1, self.observations.shape[-1])
        actions = self.actions.reshape(-1, self.actions.shape[-1])
        log_probs = self.log_probs.reshape(-1)
        advantages = self.advantages.reshape(-1)
        returns = self.returns.reshape(-1)

        total_samples = returns.shape[0]
        indices = torch.randperm(total_samples, device=self.device)

        for start in range(0, total_samples, minibatch_size):
            batch_indices = indices[start : start+minibatch_size]

            yield(
                observations[batch_indices],
                actions[batch_indices],
                log_probs[batch_indices],
                advantages[batch_indices],
                returns[batch_indices]
            )


