
import csv
from dataclasses import dataclass, asdict
from typing import List

@dataclass
class EpisodeMetrics:
    episode: int
    win: int
    turns: int
    damage_for: float
    damage_against: float
    faints_for: int
    faints_against: int

def summarize(metrics: List[EpisodeMetrics]):
    n = len(metrics)
    wins = sum(m.win for m in metrics)
    wr = wins / max(1, n)
    avg_turns = sum(m.turns for m in metrics) / max(1, n)
    dmg_eff = (sum(m.damage_for for m in metrics) - sum(m.damage_against for m in metrics)) / max(1, n)
    adapt_proxy = sum(m.faints_for - m.faints_against for m in metrics) / max(1, n)
    return {
        "episodes": n,
        "win_rate": wr,
        "avg_turns": avg_turns,
        "avg_damage_efficiency": dmg_eff,
        "avg_adaptation_proxy": adapt_proxy,
    }

def append_csv(path: str, row: dict, header: bool = False):
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=row.keys())
        if header:
            w.writeheader()
        w.writerow(row)
