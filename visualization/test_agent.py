import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from sb3_contrib import RecurrentPPO
from env.maze_env import DynamicMazeEnv
import time


env = DynamicMazeEnv(difficulty=4)

model = RecurrentPPO.load("explorer_policy")

obs,_ = env.reset()

lstm_states = None
episode_starts = True

while True:

    action, lstm_states = model.predict(
        obs,
        state=lstm_states,
        episode_start=episode_starts,
        deterministic=True
    )

    obs,reward,done,_,_ = env.step(action)

    print(
        "Explorer:",env.explorer,
        "Predator:",env.predator,
        "Exit:",env.exit
    )

    time.sleep(0.2)

    episode_starts = done

    if done:
        obs,_ = env.reset()
        lstm_states = None