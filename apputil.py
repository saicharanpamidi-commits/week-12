import numpy as np
from IPython.display import clear_output
import time
import seaborn as sns
import matplotlib.pyplot as plt


def update_board(current_board):
    """
    Run one step of Conway's Game of Life.

    Parameters
    ----------
    current_board : numpy.ndarray
        A binary 2D array, where 1 is a "living" cell and 0 is a "dead" cell.

    Returns
    -------
    numpy.ndarray
        A new array with the board after one step.
    """
    # get the size of the board
    n_rows, n_cols = current_board.shape

    # start with a new board where every cell is dead
    updated_board = np.zeros((n_rows, n_cols), dtype=int)

    # add a border of dead cells, so edge cells also have 8 neighbors
    padded_board = np.pad(current_board, 1)

    # go through every cell on the board
    for row in range(n_rows):
        for col in range(n_cols):
            # get the 3x3 block around this cell (shifted by the border)
            block = padded_board[row:row + 3, col:col + 3]

            # add up the block, but don't count the cell itself
            n_neighbors = np.sum(block) - current_board[row, col]

            # a live cell with 2 or 3 live neighbors stays alive
            if current_board[row, col] == 1 and n_neighbors in (2, 3):
                updated_board[row, col] = 1

            # a dead cell with exactly 3 live neighbors becomes alive
            elif current_board[row, col] == 0 and n_neighbors == 3:
                updated_board[row, col] = 1

    return updated_board


def show_game(game_board, n_steps=10, pause=0.5):
    """
    Show `n_steps` of Conway's Game of Life, given the `update_board` function.

    Parameters
    ----------
    game_board : numpy.ndarray
        A binary array representing the initial starting conditions for
        Conway's Game of Life. In this array, 1 represents a "living" cell
        and 0 represents a "dead" cell.
    n_steps : int, optional
        Number of game steps to run through, by default 10
    pause : float, optional
        Number of seconds to wait between steps, by default 0.5
    """
    for step in range(n_steps):
        clear_output(wait=True)

        # update board
        game_board = update_board(game_board)

        # show board
        sns.heatmap(game_board, cmap='tab20c_r',
                    cbar=False, square=True, linewidths=1)
        plt.title(f'Board State at Step {step + 1}')
        plt.show()

        # wait for the next step
        if step + 1 < n_steps:
            time.sleep(pause)
