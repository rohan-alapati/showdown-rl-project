
import os
import argparse
import yaml
import numpy as np
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from stable_baselines3.common.callbacks import BaseCallback

from psrl.envs.showdown_mock_env import MockShowdownEnv
from psrl.utils.rewards import Rewarder
from psrl.utils.metrics import append_csv

class MetricsCallback(BaseCallback):
    def __init__(self, cfg, rewarder, verbose=0):
        super().__init__(verbose)
        self.cfg = cfg
        self.rewarder = rewarder
        self.csv_path = cfg["paths"]["metrics_csv"]
        os.makedirs(os.path.dirname(self.csv_path), exist_ok=True)
        self.header_written = False

    def _on_step(self) -> bool:
        # Log simple training stats (timesteps and mean reward if available)
        row = {
            "timesteps": self.num_timesteps,
            "lr": float(self.model.lr_schedule(self.num_timesteps)),
        }
        append_csv(self.csv_path, row, header=(not self.header_written))
        self.header_written = True
        return True

def make_env(cfg, seed_offset=0):
    def _init():
        env = MockShowdownEnv(
            n_moves=cfg["env"]["n_moves"],
            n_switches=cfg["env"]["n_switches"],
            observation_dim=cfg["env"]["observation_dim"],
            max_turns=cfg["env"]["max_turns"],
            illegal_penalty=cfg["env"]["illegal_penalty"],
            opponent=cfg["env"]["opponent"],
            seed=cfg["seed"] + seed_offset
        )
        return env
    return _init

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    np.random.seed(cfg["seed"])
    rewarder = Rewarder(cfg)

    n_envs = cfg["ppo"]["n_envs"]
    if n_envs > 1:
        env = SubprocVecEnv([make_env(cfg, i) for i in range(n_envs)])
    else:
        env = DummyVecEnv([make_env(cfg, 0)])

    model = PPO(
        policy=cfg["ppo"]["policy"],
        env=env,
        gamma=cfg["ppo"]["gamma"],
        gae_lambda=cfg["ppo"]["gae_lambda"],
        n_steps=cfg["ppo"]["n_steps"],
        batch_size=cfg["ppo"]["batch_size"],
        n_epochs=cfg["ppo"]["n_epochs"],
        learning_rate=cfg["ppo"]["learning_rate"],
        clip_range=cfg["ppo"]["clip_range"],
        ent_coef=cfg["ppo"]["ent_coef"],
        verbose=1,
        tensorboard_log=cfg["paths"]["logs_dir"],
    )

    os.makedirs(cfg["paths"]["checkpoints_dir"], exist_ok=True)
    cb = MetricsCallback(cfg, rewarder)
    model.learn(total_timesteps=cfg["ppo"]["total_timesteps"], callback=cb)
    save_path = os.path.join(cfg["paths"]["checkpoints_dir"], "best_model.zip")
    model.save(save_path)
    print(f"Saved model to {save_path}")

if __name__ == "__main__":
    main()
