import torch

class EpisodeTracker:
    def __init__(self, num_envs, device="cpu"):
        self.num_envs = num_envs
        self.episode_returns = torch.zeros(
            num_envs, device=device
        )
        self.episode_lengths = torch.zeros(
            num_envs, dtype=torch.long, device=device
        )
        self.wins = 0
        self.losses = 0
        self.draws = 0

        self.completed_returns = []
        self.completed_lengths = []

    def update(self, rewards, terminated, truncated, goal_rewards):
        team_rewards = rewards.mean(dim=-1)
        self.episode_returns += team_rewards
        self.episode_lengths += 1
        done = terminated | truncated

        wins = terminated & (goal_rewards > 0)
        losses = terminated & (goal_rewards < 0)
        draws = truncated & ~terminated

        self.wins += wins.sum().item()
        self.losses += losses.sum().item()
        self.draws += draws.sum().item()

        self.completed_returns.extend(
            self.episode_returns[done].tolist()
        )
        self.completed_lengths.extend(
            self.episode_lengths[done].tolist()
        )
        self.episode_returns[done] = 0
        self.episode_lengths[done] = 0

    def get_metrics(self):
        metrics = {
            "completed_episodes": len(self.completed_lengths),
            "mean_episode_return": sum(self.completed_returns) / len(self.completed_returns) if len(self.completed_returns) else None,
            "mean_episode_length": sum(self.completed_lengths) / len(self.completed_lengths) if len(self.completed_lengths) else None,
            "win_rate": self.wins / len(self.completed_lengths) if len(self.completed_lengths) else None,
            "loss_rate": self.losses / len(self.completed_lengths) if len(self.completed_lengths) else None,
            "draw_rate": self.draws / len(self.completed_lengths) if len(self.completed_lengths) else None
        }

        self.completed_returns.clear()
        self.completed_lengths.clear()
        self.wins = 0
        self.losses = 0
        self.draws = 0

        return metrics
