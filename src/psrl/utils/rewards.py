
import numpy as np

class Rewarder:
    def __init__(self, cfg):
        self.win = cfg["rewards"]["win"]
        self.loss = cfg["rewards"]["loss"]
        self.faint_for = cfg["rewards"]["faint_for"]
        self.faint_against = cfg["rewards"]["faint_against"]
        self.damage_scale = cfg["rewards"]["damage_scale"]
        self.per_turn_penalty = cfg["env"]["per_turn_penalty"]

    def step_reward(self, events):
        # events: dict with keys: damage_for, damage_against, faint_for, faint_against
        r = 0.0
        r += self.faint_for * events.get("faint_for", 0)
        r += self.faint_against * events.get("faint_against", 0)
        delta = float(events.get("damage_for", 0.0) - events.get("damage_against", 0.0))
        r += np.clip(self.damage_scale * delta, -0.05, 0.05)
        r += self.per_turn_penalty
        return float(r)

    def terminal(self, did_win: bool):
        return self.win if did_win else self.loss
