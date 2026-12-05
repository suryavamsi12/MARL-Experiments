import torch
from pathlib import Path

def save_checkpoint(
    actor,
    critic,
    actor_optimizer,
    critic_optimizer,
    iteration,
    path
):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "iteration": iteration,
        "actor": actor.state_dict(),
        "critic": critic.state_dict(),
        "actor_optimizer": actor_optimizer.state_dict(),
        "critic_optimizer": critic_optimizer.state_dict()
    }

    torch.save(checkpoint, path)

def load_checkpoint(
    actor,
    critic,
    actor_optimizer,
    critic_optimizer,
    path,
    device="cpu"
):
    checkpoint = torch.load(
        path, 
        map_location=device,
        weights_only=True
    )

    actor.load_state_dict(checkpoint["actor"])
    critic.load_state_dict(checkpoint["critic"])
    actor_optimizer.load_state_dict(checkpoint["actor_optimizer"])
    critic_optimizer.load_state_dict(checkpoint["critic_optimizer"])
    iteration = checkpoint[iteration]

    return iteration
