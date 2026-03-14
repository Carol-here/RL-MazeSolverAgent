import sys
import os
import time
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pybullet as p
import pybullet_data

from sb3_contrib import RecurrentPPO
from env.maze_env import DynamicMazeEnv


MODEL_PATH = "../agents/maze_agent_15000000_steps.zip"

model = RecurrentPPO.load(MODEL_PATH, device="cpu")
model.policy.eval()

print("Loaded trained model")


env = DynamicMazeEnv(difficulty=4)
obs,_ = env.reset()


p.connect(p.GUI)
p.setAdditionalSearchPath(pybullet_data.getDataPath())

p.setGravity(0,0,-9.8)

p.configureDebugVisualizer(p.COV_ENABLE_GUI,0)
p.configureDebugVisualizer(p.COV_ENABLE_SHADOWS,1)

p.loadURDF("plane.urdf")


p.resetDebugVisualizerCamera(
    cameraDistance=28,
    cameraYaw=45,
    cameraPitch=-65,
    cameraTargetPosition=[env.size/2, env.size/2, 0]
)


wall_ids = []
boundary_ids = []
size = env.size


def build_boundaries():

    global boundary_ids
    global size

    for x in range(size):

        boundary_ids.append(
            p.loadURDF("cube.urdf",[x,-1,0.5],globalScaling=1)
        )

        boundary_ids.append(
            p.loadURDF("cube.urdf",[x,size,0.5],globalScaling=1)
        )

    for y in range(size):

        boundary_ids.append(
            p.loadURDF("cube.urdf",[-1,y,0.5],globalScaling=1)
        )

        boundary_ids.append(
            p.loadURDF("cube.urdf",[size,y,0.5],globalScaling=1)
        )


def build_maze():

    global wall_ids
    global size

    size = env.size

    for x in range(size):
        for y in range(size):

            if env.maze[x,y] == 1:

                wall = p.loadURDF(
                    "cube.urdf",
                    [x,y,0.5],
                    globalScaling=1
                )

                wall_ids.append(wall)


agent = p.loadURDF(
    "r2d2.urdf",
    [env.explorer[0], env.explorer[1], 0.3],
    globalScaling=0.8
)


exit_cube = p.loadURDF(
    "cube.urdf",
    [env.exit[0], env.exit[1], 0.4],
    globalScaling=0.7
)

p.changeVisualShape(exit_cube,-1,rgbaColor=[0,1,0,1])


predator_id = None

if env.predator_enabled:

    predator_id = p.loadURDF(
        "sphere2.urdf",
        [env.predator[0], env.predator[1], 0.5],
        globalScaling=0.9
    )

    p.changeVisualShape(predator_id,-1,rgbaColor=[1,0,0,1])


build_boundaries()
build_maze()


while True:

    action,_ = model.predict(obs)
    action = int(action)

    obs,reward,done,trunc,_ = env.step(action)


    yaw = action * 1.57
    orientation = p.getQuaternionFromEuler([0,0,yaw])


    p.resetBasePositionAndOrientation(
        agent,
        [env.explorer[0], env.explorer[1], 0.3],
        orientation
    )


    if predator_id is not None:

        p.resetBasePositionAndOrientation(
            predator_id,
            [env.predator[0], env.predator[1], 0.5],
            [0,0,0,1]
        )


    p.stepSimulation()

    time.sleep(0.08)


    if done or trunc:

        print("Resetting maze")

        obs,_ = env.reset()

        for wall in wall_ids:
            p.removeBody(wall)

        wall_ids.clear()

        build_maze()

        p.resetBasePositionAndOrientation(
            exit_cube,
            [env.exit[0], env.exit[1], 0.4],
            [0,0,0,1]
        )