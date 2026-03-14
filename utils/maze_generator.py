import numpy as np

def generate_maze(size=15, wall_prob=0.2):

    maze = np.zeros((size, size))

    for i in range(size):
        for j in range(size):

            if np.random.rand() < wall_prob:
                maze[i, j] = 1

    # keep important areas free
    maze[1,1] = 0
    maze[size-2,size-2] = 0

    # also clear around start
    maze[1,2] = 0
    maze[2,1] = 0

    return maze