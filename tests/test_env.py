
from psrl.envs.showdown_mock_env import MockShowdownEnv

def test_env_step_reset():
    env = MockShowdownEnv()
    obs, info = env.reset()
    assert obs.shape[0] == env.observation_dim
    a = 0
    obs, r, d, t, info = env.step(a)
    assert "action_mask" in info
