
import gymnasium as gym
import numpy as np
from gymnasium import spaces

# A simple turn-based mock battle:
# - Discrete actions: [0..(n_moves+n_switches-1)]
# - Mask indicates legal moves/switches (randomly varies but respects fainted slots)
# - Damage and faints are simulated; opponent is heuristic or random
# - Episode ends on team faint or max_turns

class MockShowdownEnv(gym.Env):
    metadata = {"render.modes": []}

    def __init__(self, n_moves=4, n_switches=5, observation_dim=64, max_turns=200,
                 illegal_penalty=-0.02, opponent="heuristic", seed=42):
        super().__init__()
        self.n_moves = n_moves
        self.n_switches = n_switches
        self.action_size = n_moves + n_switches
        self.observation_dim = observation_dim
        self.max_turns = max_turns
        self.illegal_penalty = illegal_penalty
        self.opponent_name = opponent

        self.observation_space = spaces.Box(low=-1.0, high=1.0,
                                            shape=(observation_dim,), dtype=np.float32)
        self.action_space = spaces.Discrete(self.action_size)

        self.rng = np.random.default_rng(seed)
        self.turn = 0
        self.hp_self = np.ones(3)  # 3v3 by default; can extend to 6
        self.hp_opp = np.ones(3)
        self.mask = np.ones(self.action_size, dtype=bool)

    def _gen_obs(self):
        # Construct a simple numeric feature vector
        v = np.zeros(self.observation_dim, dtype=np.float32)
        v[0:3] = self.hp_self
        v[3:6] = self.hp_opp
        v[6] = self.turn / max(1, self.max_turns)
        # add random noise/features to simulate state variance
        v[7:] = self.rng.normal(0, 0.1, size=self.observation_dim - 7)
        return v

    def _legal_mask(self):
        # Simple: some actions illegal based on random constraints and fainted team slots
        mask = np.ones(self.action_size, dtype=bool)
        # Disallow switches if all bench fainted (approx by hp sum threshold)
        bench_alive = (self.hp_self[1:] > 0.0).any()
        if not bench_alive:
            mask[self.n_moves:] = False
        # Randomly disable some moves to mimic disable/PP/choice-lock effects
        disabled = self.rng.choice(self.n_moves, size=self.rng.integers(0, 2), replace=False)
        mask[disabled] = False
        if not mask[:self.n_moves].any():
            mask[0] = True
        return mask

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.turn = 0
        self.hp_self[:] = 1.0
        self.hp_opp[:] = 1.0
        self.mask = self._legal_mask()
        obs = self._gen_obs()
        info = {
            "action_mask": self.mask.copy(),
            "predicted_damage": self._predict_damage_vector()
        }
        return obs, info

    def _predict_damage_vector(self):
        # Fake per-action predicted damage to help heuristic bot decisions
        dmg = self.rng.uniform(0.0, 0.3, size=self.action_size)
        # Switches do zero direct damage
        dmg[self.n_moves:] = 0.0
        return dmg

    def _opponent_action(self):
        # Opponent sample: random legal move preference to simulate heuristic
        # Opp chooses among moves first then switches
        legal_moves = np.where(self.mask[:self.n_moves])[0]
        if legal_moves.size:
            return int(self.rng.choice(legal_moves))
        legal = np.where(self.mask)[0]
        return int(self.rng.choice(legal))

    def step(self, action):
        terminated = False
        truncated = False
        reward = 0.0

        legal = self.mask[action] if 0 <= action < self.action_size else False
        if not legal:
            # apply illegal penalty and auto-correct to first legal
            reward += self.illegal_penalty
            action = int(np.argmax(self.mask))

        # Simulate simultaneous turn:
        # Agent deals damage if choosing a move, switches adjust future damage (not modeled fully)
        agent_damage = 0.0
        opp_damage = 0.0

        if action < self.n_moves:
            agent_damage = float(self.rng.uniform(0.05, 0.25))
            # Inflict damage to an opponent slot
            idx = int(self.rng.integers(0, self.hp_opp.size))
            self.hp_opp[idx] = max(0.0, self.hp_opp[idx] - agent_damage)

        opp_action = self._opponent_action()
        if opp_action < self.n_moves:
            opp_damage = float(self.rng.uniform(0.03, 0.22))
            idx = int(self.rng.integers(0, self.hp_self.size))
            self.hp_self[idx] = max(0.0, self.hp_self[idx] - opp_damage)

        # Faints
        faint_for = int((self.hp_opp <= 0).sum())
        faint_against = int((self.hp_self <= 0).sum())

        # Termination conditions
        if (self.hp_opp <= 0).all():
            terminated = True
            did_win = True
        elif (self.hp_self <= 0).all():
            terminated = True
            did_win = False
        else:
            did_win = None

        self.turn += 1
        if self.turn >= self.max_turns:
            truncated = True
            # tie-breaker on total HP
            did_win = self.hp_self.sum() >= self.hp_opp.sum()

        obs = self._gen_obs()
        self.mask = self._legal_mask()
        info = {
            "action_mask": self.mask.copy(),
            "predicted_damage": self._predict_damage_vector(),
            "events": {
                "damage_for": agent_damage,
                "damage_against": opp_damage,
                "faint_for": faint_for,
                "faint_against": faint_against,
            },
            "did_win": did_win if terminated or truncated else None
        }
        return obs, float(reward), terminated, truncated, info
