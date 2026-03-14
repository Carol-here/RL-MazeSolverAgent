import sys
import os
import torch
import multiprocessing
import glob

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from sb3_contrib import RecurrentPPO
from env.maze_env import DynamicMazeEnv

from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback


# --------------------------------------------------
# CPU configuration
# --------------------------------------------------

torch.set_num_threads(4)
torch.set_num_interop_threads(2)


# --------------------------------------------------
# Environment factory
# --------------------------------------------------

def make_env(difficulty):

    def _init():
        env = DynamicMazeEnv(difficulty=difficulty)
        env = Monitor(env)
        return env

    return _init


# --------------------------------------------------
# Find latest checkpoint automatically
# --------------------------------------------------

def get_latest_checkpoint():

    checkpoints = glob.glob("./checkpoints/maze_agent_*_steps.zip")

    if len(checkpoints) == 0:
        return None

    checkpoints.sort(
        key=lambda x: int(x.split("_")[-2])
    )

    return checkpoints[-1]


# --------------------------------------------------
# Main training
# --------------------------------------------------

def main():

    checkpoint_dir = "./checkpoints"
    log_dir = "./logs"

    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    cpu_cores = multiprocessing.cpu_count()

    num_envs = min(cpu_cores - 4, 16)

    print("Detected CPU cores:", cpu_cores)
    print("Using parallel environments:", num_envs)


    # ----------------------------------------------
    # Checkpoint saving
    # ----------------------------------------------

    checkpoint_freq = max(200000 // num_envs, 1)

    checkpoint_callback = CheckpointCallback(
        save_freq=checkpoint_freq,
        save_path=checkpoint_dir,
        name_prefix="maze_agent"
    )


    # ----------------------------------------------
    # Curriculum (ONLY difficulty 4 now)
    # ----------------------------------------------

    curriculum = [4]


    latest_checkpoint = get_latest_checkpoint()

    if latest_checkpoint:
        print("Resuming from checkpoint:", latest_checkpoint)
    else:
        print("No checkpoint found. Starting new training.")


    model = None


    for difficulty in curriculum:

        print("\n==============================")
        print("Training difficulty:", difficulty)
        print("==============================\n")

        env = SubprocVecEnv(
            [make_env(difficulty) for _ in range(num_envs)]
        )


        if model is None:

            if latest_checkpoint:

                model = RecurrentPPO.load(
                    latest_checkpoint,
                    env=env,
                    device="cpu",
                    tensorboard_log=log_dir
                )

            else:

                model = RecurrentPPO(
                    "MlpLstmPolicy",
                    env,
                    verbose=1,
                    device="cpu",
                    tensorboard_log=log_dir,
                    n_steps=256,
                    batch_size=256,
                    learning_rate=3e-4,
                    gamma=0.99
                )

        else:
            model.set_env(env)


        # ------------------------------------------
        # Continue training
        # ------------------------------------------

        model.learn(
            total_timesteps=4_000_000,
            callback=checkpoint_callback,
            progress_bar=True,
            reset_num_timesteps=False
        )

        env.close()


    model.save("explorer_policy")

    print("\nTraining finished. Final model saved.")


if __name__ == "__main__":
    main()