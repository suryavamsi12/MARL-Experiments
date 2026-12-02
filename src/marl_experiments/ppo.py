import torch

def ppo_update(
    actor,
    critic,
    actor_optimizer,
    critic_optimizer,
    buffer,
    num_epochs=4,
    minibatch_size=1024,
    clip_eps=0.2,
    max_grad_norm=0.5
):
    actor_losses = []
    critic_losses = []
    approx_kls = []
    clip_fractions = [] 

    for epoch in range(num_epochs):
        for batch in buffer.get_batches(minibatch_size):
            (
                observations,
                actions,
                old_log_probs,
                advantages,
                returns
            ) = batch

            normalized_advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
            new_log_probs = actor.evaluate_action(observations, actions)
            ratio = torch.exp(new_log_probs - old_log_probs)

            # actor loss
            surr1 = ratio*normalized_advantages
            surr2 = torch.clamp(ratio, 1-clip_eps, 1+clip_eps) * normalized_advantages
            actor_loss = -torch.min(surr1, surr2).mean()

            # critic loss
            values = critic(observations)
            critic_loss = ((returns - values)**2).mean()

            actor_optimizer.zero_grad()
            critic_optimizer.zero_grad()

            actor_loss.backward()
            critic_loss.backward()

            torch.nn.utils.clip_grad_norm_(
                actor.parameters(),
                max_norm=max_grad_norm
            )

            torch.nn.utils.clip_grad_norm_(
                critic.parameters(),
                max_norm=max_grad_norm
            )

            actor_optimizer.step()
            critic_optimizer.step()

            with torch.no_grad():
                clip_fraction = (
                    (ratio - 1).abs() > clip_eps
                ).float().mean()

                log_ratio = new_log_probs - old_log_probs
                approx_kl = (
                    (ratio - 1) - log_ratio
                ).mean()

                actor_losses.append(actor_loss.item())
                critic_losses.append(critic_loss.item())
                approx_kls.append(approx_kl.item())
                clip_fractions.append(clip_fraction.item())

    return {
        "actor_loss": sum(actor_losses) / len(actor_losses),
        "critic_loss": sum(critic_losses) / len(critic_losses),
        "approx_kl": sum(approx_kls) / len(approx_kls),
        "clip_fraction": sum(clip_fractions) / len(clip_fractions)
    }
