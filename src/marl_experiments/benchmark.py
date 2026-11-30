import time
import torch
import vmas


def benchmark(num_envs, device, steps=100):
    env = vmas.make_env(
        scenario="football",
        num_envs=num_envs,
        device=device,
        continuous_actions=True,
        n_blue_agents=3,
        n_red_agents=3,
        ai_blue_agents=False,
        ai_red_agents=True,
        dict_obs=False,
        max_steps=500
    )

    env.reset()

    # Warmup
    for _ in range(10):
        env.step(env.get_random_actions())

    if device == "cuda":
        torch.cuda.synchronize()

    start = time.perf_counter()

    for _ in range(steps):
        env.step(env.get_random_actions())

    if device == "cuda":
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    throughput = num_envs * steps / elapsed

    print(
        f"{device:4} | "
        f"Envs: {num_envs:4} | "
        f"Time: {elapsed:2.2f}s | "
        f"Throughput: {throughput:.0f} steps/s"
    )


for device in ["cpu", "cuda"]:
    for n in [1, 32, 128, 256, 512, 1024]:
        benchmark(n, device)