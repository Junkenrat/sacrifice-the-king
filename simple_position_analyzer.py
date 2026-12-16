import random
from position import Piece, Board, save_pgn
import numpy as np
from copy import deepcopy
from collections import Counter

def mse(y_true, y_pred):
    return np.mean((y_pred - y_true) ** 2)

def predict(x, w, b):
    return x @ w + b

def gradients(x, y, w, b):
    e = predict(x, w, b) - y
    return 2 * e * x, 2 * e

def material_features(board):
    kinds = ("pawn", "knight", "bishop", "rook", "queen")
    x = [0] * 5
    for row in board.cells:
        for piece in row:
            if piece is not None and piece.kind in kinds:
                index = kinds.index(piece.kind)
                x[index] += 1 if piece.color == "white" else -1
    return x

def play_random_game(seed=None, max_plies=300, agent_color=None, w=None):
    rng = random.Random(seed)
    board = Board()
    board.setup_starting_position()
    color = "white"
    history = []
    X = []

    while True:
        moves = board.all_legal_moves(color)
        if not moves:
            if board.is_in_check(color):
                result = "0-1" if color == "white" else "1-0"
                label = -1 if color == "white" else 1
                return history, result, "checkmate", X, [label] * len(X)

            return history, "1/2-1/2", "stalemate", X, [0] * len(X)

        if board.has_insufficient_material():
            return history, "1/2-1/2", "insufficient_material", X, [0] * len(X)

        if len(history) >= max_plies:
            return history, "*", "reached plies limit", [], []

        if color == agent_color:
            move = choose_material_move(board, color, moves, w, rng)
        else:
            move = rng.choice(moves)
        start, end, promotion = move

        history.append(board.move_to_san(move))
        board.make_move(*start, *end, promotion)
        X.append(material_features(board))

        color = "black" if color == "white" else "white"

def choose_material_move(board, color, moves, w, rng):
    best_score = float("-inf")
    best_moves = []

    for move in moves:
        start, end, promotion = move

        trial = deepcopy(board)
        trial.make_move(*start, *end, promotion)

        x = material_features(trial)
        score = np.dot(x, w)
        if color == "black":
            score = -score

        if score > best_score:
            best_score = score
            best_moves = [move]
        elif score == best_score:
            best_moves.append(move)

    return rng.choice(best_moves)

material_diff = []
game_result = []

for i in range(150):
    history, result, reason, xs, ys = play_random_game(seed=i)
    material_diff.extend(xs)
    game_result.extend(ys)
    print(str(i) + "%")

X = np.asarray(material_diff, dtype=float)
Y = np.asarray(game_result, dtype=float)

'''w = np.zeros(5)
b = 0.0
lr = 0.01
loss_history = [mse(Y, predict(X, w, b))]

for epoch in range(1000):
    errors = predict(X, w, b) - Y
    dw = 2 * (X.T @ errors) / len(Y)
    db = 2 * errors.mean()
    w -= lr * dw
    b -= lr * db
    loss_history.append(mse(Y, predict(X, w, b)))
    print(epoch)'''

A = np.column_stack((X, np.ones(len(X))))
params, *_ = np.linalg.lstsq(A, Y, rcond=None)

weights = params[:-1]
stats = Counter()

weights = [1, 3, 3, 5, 9]
for seed in range(20):
    for agent_color in ("white", "black"):
        _, result, _, _, _ = play_random_game(
            seed=seed, agent_color=agent_color, w=weights
        )

        winning_result = "1-0" if agent_color == "white" else "0-1"

        if result == "*":
            stats["move limit"] += 1
        elif result == "1/2-1/2":
            stats["draws"] += 1
        elif result == winning_result:
            stats["model wins"] += 1
        else:
            stats["model losses"] += 1

print(stats)

save_pgn(history, result, "model_vs_random.pgn")
