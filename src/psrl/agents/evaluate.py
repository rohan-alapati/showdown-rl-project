
import os
import argparse
import yaml
import numpy as np
from stable_baselines3 import PPO

from psrl.envs.showdown_mock_env import MockShowdownEnv
from psrl.utils.metrics import EpisodeMetrics, summarize

def run_episode(model, env, epi_idx: int):
    obs, info = env.reset()
    done = False
    trunc = False
    turns = 0
    damage_for = 0.0
    damage_against = 0.0
    faints_for = 0
    faints_against = 0
    win = 0

    while not (done or trunc):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, trunc, info = env.step(int(action))
        ev = info.get("events", {})
        damage_for += float(ev.get("damage_for", 0.0))
        damage_against += float(ev.get("damage_against", 0.0))
        faints_for = int(ev.get("faint_for", faints_for))
        faints_against = int(ev.get("faint_against", faints_against))
        turns += 1

    did_win = bool(info.get("did_win", False))
    win = 1 if did_win else 0

    return EpisodeMetrics(
        episode=epi_idx,
        win=win,
        turns=turns,
        damage_for=damage_for,
        damage_against=damage_against,
        faints_for=faints_for,
        faints_against=faints_against,
    )

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--episodes", type=int, default=None)
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    env = MockShowdownEnv(
        n_moves=cfg["env"]["n_moves"],
        n_switches=cfg["env"]["n_switches"],
        observation_dim=cfg["env"]["observation_dim"],
        max_turns=cfg["env"]["max_turns"],
        illegal_penalty=cfg["env"]["illegal_penalty"],
        opponent=cfg["env"]["opponent"],
        seed=cfg["seed"] + 1337
    )

    model = PPO.load(args.model_path)

    episodes = args.episodes or cfg["eval"]["episodes"]
    results = []
    for i in range(episodes):
        results.append(run_episode(model, env, i+1))

    summary = summarize(results)
    print("=== Evaluation Summary ===")
    for k, v in summary.items():
        print(f"{k}: {v}")

if __name__ == "__main__":
    main()
