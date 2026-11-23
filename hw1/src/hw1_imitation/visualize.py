"""Render a Push-T rollout that pauses at every replan to show the flow denoising,
then the final action chunk as dots, then the agent following them.

uv run python -m hw1_imitation.visualize CHECKPOINT.pkl --out rollout.mp4 --seed 0
"""

import argparse
from pathlib import Path

import cv2
import gym_pusht  # noqa: F401
import gymnasium as gym
import imageio.v2 as imageio
import numpy as np
import torch

from hw1_imitation.data import Normalizer, download_pusht, load_pusht_zarr
from hw1_imitation.model import FlowMatchingPolicy

SIZE = 512  # render at native resolution, so action coords == pixel coords


@torch.no_grad()
def denoise_steps(model, state: torch.Tensor, num_steps: int) -> list[np.ndarray]:
    """Every intermediate chunk of the Euler integration (same loop as sample_actions)."""
    if not isinstance(model, FlowMatchingPolicy):
        return [model.sample_actions(state)[0].numpy()]
    x = torch.randn(1, model.chunk_size, model.action_dim)
    out = [x[0].numpy().copy()]
    dt = 1.0 / num_steps
    for k in range(num_steps):
        tau = torch.full((1, 1), k * dt)
        x = x + dt * model.net(torch.cat([state, x.flatten(1), tau], -1)).view_as(x)
        out.append(x[0].numpy().copy())
    return out


def palette(n, t=1.0):
    """Per-index colors along the chunk (early -> late), blended with grey by noise level t."""
    cmap = cv2.applyColorMap(np.linspace(0, 255, n).astype(np.uint8)[:, None], cv2.COLORMAP_PLASMA)
    rgb = cmap[:, 0, ::-1].astype(float) * 0.85  # BGR -> RGB, slightly darker so yellow reads on white
    return [tuple(int(v) for v in (1 - t) * np.array([175, 175, 175]) + t * c) for c in rgb]


def draw_chunk(frame, chunk, t=1.0, done=0):
    img = frame.copy()
    pts = [tuple(int(v) for v in p) for p in np.clip(chunk, -50, SIZE + 50)]
    cols = palette(len(pts), t)
    for i in range(max(done, 1), len(pts)):  # segment colored by its endpoint
        cv2.line(img, pts[i - 1], pts[i], cols[i], 3, cv2.LINE_AA)
    for i, (p, c) in enumerate(zip(pts, cols)):
        if i < done:  # already executed: small faded dot
            cv2.circle(img, p, 4, (215, 215, 215), -1, cv2.LINE_AA)
            continue
        cv2.circle(img, p, 8, c, -1, cv2.LINE_AA)
        cv2.circle(img, p, 8, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--out", type=Path, default=Path("rollout_denoise.mp4"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--flow-num-steps", type=int, default=10)
    p.add_argument("--hold", type=int, default=3, help="frames per denoising step")
    p.add_argument("--fps", type=int, default=20)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    model = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = getattr(model, "_orig_mod", model).eval()  # unwrap torch.compile

    normalizer = Normalizer.from_data(*load_pusht_zarr(download_pusht(Path("data")))[:2])
    env = gym.make(
        "gym_pusht/PushT-v0", obs_type="state", render_mode="rgb_array",
        visualization_width=SIZE, visualization_height=SIZE,
    )
    obs, _ = env.reset(seed=args.seed)
    frames, done, max_reward = [], False, 0.0

    while not done:
        state = torch.from_numpy(normalizer.normalize_state(obs)).float()[None]
        chunks = [normalizer.denormalize_action(c) for c in denoise_steps(model, state, args.flow_num_steps)]
        base = env.render()

        # 1) trajectory forming out of noise
        for k, c in enumerate(chunks):
            frames += [draw_chunk(base, c, k / max(len(chunks) - 1, 1))] * args.hold
        # 2) pause on the final "balls"
        final = np.clip(chunks[-1], 0, SIZE)
        frames += [draw_chunk(base, final)] * (3 * args.hold)
        # 3) agent follows them
        for i, a in enumerate(final):
            obs, reward, term, trunc, _ = env.step(a.astype(np.float32))
            max_reward = max(max_reward, float(reward))
            frames.append(draw_chunk(env.render(), final, done=i + 1))
            done = term or trunc
            if done:
                break

    env.close()
    imageio.mimsave(args.out, frames, fps=args.fps, macro_block_size=1)
    print(f"max reward {max_reward:.3f}, {len(frames)} frames -> {args.out}")


if __name__ == "__main__":
    main()
