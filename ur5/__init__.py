from gymnasium.envs.registration import register

ENV_IDS = ["MyUr5eCatch-v0"]

register(
    id = "MyUr5eCatch-v0",
    entry_point = "ur5.envs:MyUr5eEnv",
    max_episode_steps = 200,
)
