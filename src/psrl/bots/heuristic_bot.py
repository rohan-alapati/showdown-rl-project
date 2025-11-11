
import numpy as np

class HeuristicBot:
    """Greedy damage + safe-switch heuristic for the mock env.
    Expects env-provided 'legal mask' and 'predicted damages' in info.
    """
    def act(self, obs, info):
        mask = info.get("action_mask")
        dmg = info.get("predicted_damage", np.zeros(mask.shape[0], dtype=float))
        # Choose legal action with highest predicted damage; fallback first legal
        dmg_masked = np.where(mask, dmg, -1e9)
        a = int(np.argmax(dmg_masked))
        if not mask[a]:
            a = int(np.argmax(mask))
        return a
