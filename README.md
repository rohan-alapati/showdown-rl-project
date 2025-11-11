
# PS Reinforcement Learning Agent (Mock Showdown/NOT READY FOR USE)

Features to showcase upon completion:
- PPO-based training with custom reward shaping and (soft) action masking
- Parallel self-play in a **mock Pokémon Showdown-like** turn-based environment
- Heuristic baseline opponent
- YAML-driven configuration
- Automated evaluation (win rate, damage efficiency, adaptation proxy)

## Quickstart

```bash
# (Optional) python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Train with default config
python -m psrl.agents.train --config configs/default.yaml

# Evaluate a trained model (win rate vs heuristic)
python -m psrl.agents.evaluate --config configs/default.yaml --model_path checkpoints/best_model.zip
```

## Config
Edit `configs/default.yaml` to change model, PPO hyperparams, reward shaping, and env size.

## Repo Highlights
- `psrl/envs/showdown_mock_env.py`: Turn-based 3v3/6v6 mock with legal action masks.
- `psrl/bots/heuristic_bot.py`: Greedy damage + safe-switch heuristic baseline.
- `psrl/utils/metrics.py`: Win rate, efficiency, and simple adaptation metric.
- `psrl/agents/train.py`: Loads YAML, trains PPO, saves checkpoints & metrics CSV.
- `psrl/agents/evaluate.py`: Loads model, runs evaluation episodes, prints summary.

## NOTE TO SELF
Replace the `MockShowdownEnv` with a Gymnasium-compatible env
