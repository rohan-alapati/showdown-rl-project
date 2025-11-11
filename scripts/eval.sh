
#!/usr/bin/env bash
set -euo pipefail
python -m psrl.agents.evaluate --config configs/default.yaml --model_path checkpoints/best_model.zip
