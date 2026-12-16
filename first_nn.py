import os
import random
import time
from collections import Counter
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch.nn as nn
import torch
from position import Piece, Board, save_pgn

PIECES = {
        "white_pawn": 0,
        "white_knight": 1,
        "white_bishop": 2,
        "white_rook": 3,
        "white_queen": 4,
        "white_king": 5,
        "black_pawn": 6,
        "black_knight": 7,
        "black_bishop": 8,
        "black_rook": 9,
        "black_queen": 10,
        "black_king": 11
    }

MODELS_DIR = Path(__file__).resolve().parent / "models"
CHECKPOINT_PATH = "new_model.pt"
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

print("Using device:", DEVICE)
loss_fn = nn.MSELoss()

def model_path(path):
    path = Path(path)
    return MODELS_DIR / path if path.parent == Path(".") else path


def repetition_key(board, color, legal_moves=None):
    pieces = tuple(
        PIECES[f"{piece.color}_{piece.kind}"] if piece else -1
        for row in board.cells for piece in row
    )
    en_passant = board.en_passant_target
    if en_passant is not None and legal_moves is None:
        legal_moves = board.all_legal_moves(color)
    if en_passant is not None and not any(
        end == en_passant and col != end[1] and board.cells[row][col].kind == "pawn"
        for (row, col), end, _ in legal_moves
    ):
        en_passant = None
    return (pieces, color, board.white_short_castle_available,
            board.white_long_castle_available, board.black_short_castle_available,
            board.black_long_castle_available, en_passant)


def format_stats(name, wins, losses, draws, unfinished, reasons):
    games = wins + losses + draws + unfinished
    decisive = wins + losses
    winrate = wins / decisive if decisive else 0.0
    total_winrate = wins / games if games else 0.0
    return (f"{name}: {wins}/{losses}/{draws}/{unfinished}, "
            f"stalemates: {reasons['stalemate']}, 3 pos reps: {reasons['threefold']}, "
            f"insufficient material: {reasons['insufficient_material']}, "
            f"50 moves rule: {reasons['fifty_moves']}; "
            f"winrate: {winrate:.0%}, total winrate: {total_winrate:.0%}")


def play_random_game(seed=None, max_plies=300, agent_color=None, cur_model=None):
    rng = random.Random(seed)
    board = Board()
    board.setup_starting_position()
    color = "white"
    history = []
    positions = []
    occurrences = Counter()
    quiet_plies = 0

    while True:
        moves = board.all_legal_moves(color)
        if not moves:
            if board.is_in_check(color):
                result = "0-1" if color == "white" else "1-0"
                label = -1 if color == "white" else 1
                return history, result, "checkmate", positions, [label] * len(positions)

            return history, "1/2-1/2", "stalemate", positions, [0] * len(positions)

        if board.has_insufficient_material():
            return history, "1/2-1/2", "insufficient_material", positions, [0] * len(positions)

        key = repetition_key(board, color, moves)
        occurrences[key] += 1
        if occurrences[key] == 3:
            return history, "1/2-1/2", "threefold", positions, [0] * len(positions)
        if quiet_plies >= 100:
            return history, "1/2-1/2", "fifty_moves", positions, [0] * len(positions)

        if len(history) >= max_plies:
            return history, "*", "reached plies limit", [], []

        position = gather_position_data(board, color)
        positions.append(position)

        next_color = "black" if color == "white" else "white"

        if agent_color is None or color != agent_color:
            move = rng.choice(moves)
        else:
            positions_after_moves = []
            forced = {}
            for k, move in enumerate(moves):
                start, end, promotion = move
                candidate = board.copy()
                candidate.make_move(*start, *end, promotion)
                replies = candidate.all_legal_moves(next_color)
                if not replies:
                    win = 2.0 if color == "white" else -2.0
                    forced[k] = win if candidate.is_in_check(next_color) else 0.0
                elif candidate.has_insufficient_material() or occurrences[repetition_key(candidate, next_color, replies)] >= 2:
                    forced[k] = 0.0
                positions_after_moves.append(gather_position_data(candidate, next_color))

            batch = torch.from_numpy(np.stack(positions_after_moves)).to(DEVICE)
            with torch.no_grad():
                scores = cur_model(batch).squeeze(1)
            for k, value in forced.items():
                scores[k] = value
            best_move_index = scores.argmax().item() if color == "white" else scores.argmin().item()
            move = moves[best_move_index]

        start, end, promotion = move

        history.append(board.move_to_san(move))
        pawn_move = board.cells[start[0]][start[1]].kind == "pawn"
        captured, _, _ = board.make_move(*start, *end, promotion)
        quiet_plies = 0 if pawn_move or captured is not None else quiet_plies + 1

        color = "black" if color == "white" else "white"


def choose_move(board, model, color, occurrences):
    positions = []
    move_indices = []
    forced = {}
    moves = board.all_legal_moves(color)
    move_scores = [[] for _ in moves]
    next_color = "white" if color == "black" else "black"
    for k, move in enumerate(moves):
        start, end, promotion = move
        candidate = board.copy()
        candidate.make_move(*start, *end, promotion)
        replies = candidate.all_legal_moves(next_color)
        if not replies:
            if candidate.is_in_check(next_color):
                return move
            else:
                move_scores[k].append(0.0)
                continue
        elif candidate.has_insufficient_material() or occurrences[repetition_key(candidate, next_color, replies)] >= 2:
            move_scores[k].append(0.0)
            continue

        found_reply = False
        in_check = candidate.is_in_check(next_color)
        for reply in replies:
            start, end, promotion = reply
            response = candidate.copy()
            captured, _, _ = response.make_move(*start, *end, promotion)
            gives_check = response.is_in_check(color)
            if in_check or captured is not None or promotion is not None or gives_check:
                found_reply = True
                if not response.has_legal_move(color):
                    if gives_check:
                        forced[k] = -2.0 if color == "white" else 2.0
                        break
                    move_scores[k].append(0.0)
                    continue

                if response.has_insufficient_material() or occurrences[repetition_key(response, color)] >= 2:
                    move_scores[k].append(0.0)
                    continue
                positions.append(gather_position_data(response, color))
                move_indices.append(k)
        if not found_reply:
            positions.append(gather_position_data(candidate, next_color))
            move_indices.append(k)

    scores = []
    if positions:
        batch = torch.from_numpy(np.stack(positions)).to(DEVICE)
        with torch.inference_mode():
            scores = model(batch).squeeze(1).tolist()

    for k, score in zip(move_indices, scores):
        move_scores[k].append(score)

    final_scores = []
    for k in range(len(moves)):
        if k in forced:
            final_scores.append(forced[k])
        elif color == "white":
            final_scores.append(min(move_scores[k]))
        else:
            final_scores.append(max(move_scores[k]))
    if color == "white":
        best_index = final_scores.index(max(final_scores))
    else:
        best_index = final_scores.index(min(final_scores))

    return moves[best_index]


def material_analyze(board, color):
    diff = 0
    worth = {
        "pawn": 1.0,
        "knight": 3.0,
        "bishop": 3.0,
        "rook": 5.0,
        "queen": 9.0,
        "king": 0.0
    }
    for i in range(8):
        for j in range(8):
            target = board.cells[i][j]
            if target is not None:
                coef = 1 if target.color == color else -1
                diff += coef * worth[target.kind]
    return diff


def greedy_move(board, color, occurrences):
    moves = board.all_legal_moves(color)
    next_color = "white" if color == "black" else "black"
    scores = [0.0] * len(moves)
    for k, move in enumerate(moves):
        start, end, promotion = move
        candidate = board.copy()
        candidate.make_move(*start, *end, promotion)
        replies = candidate.all_legal_moves(next_color)
        if not replies:
            scores[k] = 1000.0 if candidate.is_in_check(next_color) else 0.0
        elif candidate.has_insufficient_material() or occurrences[repetition_key(candidate, next_color, replies)] >= 2:
            scores[k] = 0.0
        else:
            scores[k] = material_analyze(candidate, color)
    best_score = max(scores)
    best_moves = [i for i, score in enumerate(scores) if score == best_score]
    best_move_index = random.choice(best_moves)
    return moves[best_move_index]


def play_4_bots_game(opponent, cur_model, old_model, elder_model, seed=None, max_plies=300, agent_color=None):
    # 1 - greedy bot: always captures
    # 2 - random bot
    # 3 - old agent version
    # 4 - elder agent version
    rng = random.Random(seed)
    board = Board()
    board.setup_starting_position()
    color = "white"
    history = []
    positions = []
    occurrences = Counter()
    quiet_plies = 0

    while True:
        moves = board.all_legal_moves(color)
        if not moves:
            if board.is_in_check(color):
                result = "0-1" if color == "white" else "1-0"
                label = -1 if color == "white" else 1
                return history, result, "checkmate", positions, [label] * len(positions)

            return history, "1/2-1/2", "stalemate", positions, [0] * len(positions)

        if board.has_insufficient_material():
            return history, "1/2-1/2", "insufficient_material", positions, [0] * len(positions)

        key = repetition_key(board, color, moves)
        occurrences[key] += 1
        if occurrences[key] == 3:
            return history, "1/2-1/2", "threefold", positions, [0] * len(positions)
        if quiet_plies >= 100:
            return history, "1/2-1/2", "fifty_moves", positions, [0] * len(positions)

        if len(history) >= max_plies:
            return history, "*", "reached plies limit", [], []

        position = gather_position_data(board, color)
        positions.append(position)

        next_color = "black" if color == "white" else "white"

        if agent_color is None or color != agent_color:
            if opponent == "greedy":
                move = greedy_move(board, color, occurrences)
            elif opponent == "random":
                move = rng.choice(moves)
            elif opponent == "old_agent":
                move = choose_move(board, old_model, color, occurrences)
            else:
                move = choose_move(board, elder_model, color, occurrences)
        else:
            if rng.random() < 0.05:
                move = rng.choice(moves)
            else:
                move = choose_move(board, cur_model, color, occurrences)

        start, end, promotion = move

        history.append(board.move_to_san(move))
        pawn_move = board.cells[start[0]][start[1]].kind == "pawn"
        captured, _, _ = board.make_move(*start, *end, promotion)
        quiet_plies = 0 if pawn_move or captured is not None else quiet_plies + 1

        color = "black" if color == "white" else "white"


def gather_position_data(board, turn_color):
    data = np.zeros((18, 8, 8), dtype=np.float32)
    for i in range(8):
        for j in range(8):
            target = board.cells[i][j]
            if target is not None:
                data[PIECES[target.color + "_" + target.kind],i, j] = 1
    if board.en_passant_target is not None:
        data[12, board.en_passant_target[0], board.en_passant_target[1]] = 1
    if board.white_short_castle_available: data[13] = 1
    if board.white_long_castle_available: data[14] = 1
    if board.black_short_castle_available: data[15] = 1
    if board.black_long_castle_available: data[16] = 1
    data[17] = 1 if turn_color == "white" else 0
    return data


def create_model():
    return nn.Sequential(
        nn.Conv2d(18, 32, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.Conv2d(32, 32, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.Flatten(),
        nn.Linear(32 * 8 * 8, 64),
        nn.ReLU(),
        nn.Linear(64, 1),
        nn.Tanh(),
    ).to(DEVICE)


def train(model, optimizer, positions_data, game_results, steps=80):
    X = torch.tensor(
        np.asarray(positions_data),
        dtype=torch.float32,
        device=DEVICE
    )
    Y = torch.tensor(
        game_results,
        dtype=torch.float32,
        device=DEVICE
    ).unsqueeze(1)

    for _ in range(steps):
        pred = model(X)
        loss = loss_fn(pred, Y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


def play_and_learn_cycle(
    model,
    optimizer,
    positions_data,
    game_results,
    old_model,
    elder_model,
    number=100,
    cur_cycle=0
):
    if DEVICE.type == "mps":
        torch.mps.synchronize()
    games_start = time.perf_counter()
    # wins, losses, draws, unfinished, draw_reasons
    weights = {"greedy": 40, "random": 0, "old_agent": 30, "elder_agent": 30}
    stats = {name: [0, 0, 0, 0, Counter()] for name in weights}
    rng = random.Random()
    schedule = rng.choices(list(weights), weights=list(weights.values()), k=number)
    for i, agent_name in enumerate(schedule):
        color = "white" if i % 2 == 0 else "black"
        new_history, new_result, new_reason, new_xs, new_ys = play_4_bots_game(
            agent_name, model, old_model, elder_model, agent_color=color
        )
        if new_result == "*":
            stats[agent_name][3] += 1
        elif new_result == "1/2-1/2":
            stats[agent_name][2] += 1
            stats[agent_name][4][new_reason] += 1
        elif new_result == ("1-0" if color == "white" else "0-1"):
            stats[agent_name][0] += 1
        else:
            stats[agent_name][1] += 1
        positions_data.extend(new_xs)
        game_results.extend(new_ys)
        del positions_data[:-10_000]
        del game_results[:-10_000]
        if i > 95 and cur_cycle % 10 == 0:
            agent = f"new_model (gen {cur_cycle + 1})"
            opponent = agent_name.replace("_", " ").title()
            white, black = (agent, opponent) if color == "white" else (opponent, agent)
            save_pgn(new_history, new_result, f'game_gen{cur_cycle + 1}_{i + 1}_{agent_name}.pgn', white, black)

    if DEVICE.type == "mps":
        torch.mps.synchronize()
    games_time = time.perf_counter() - games_start

    if number:
        rows = list(stats.values())
        total = [sum(row[k] for row in rows) for k in range(4)]
        total.append(sum((row[4] for row in rows), Counter()))

        print(f"Generation {cur_cycle + 1}:")
        print(format_stats("Total", *total))
        for name, row in stats.items():
            print(format_stats(name.replace("_", " ").title(), *row))
    training_start = time.perf_counter()
    train(model, optimizer, positions_data, game_results)
    if DEVICE.type == "mps":
        torch.mps.synchronize()
    training_time = time.perf_counter() - training_start
    print(f"Playing: {games_time:.2f}s, Learning: {training_time:.2f}s\n")
    return model


def recreate_model(random_games=100, path="new_model.pt"):
    positions_data = []
    game_results = []
    for i in range(1, random_games + 1):
        _, _, _, xs, ys = play_random_game()
        positions_data.extend(xs)
        game_results.extend(ys)
        print(f"random games: {i}/{random_games}")

    model = create_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    train(model, optimizer, positions_data, game_results)
    save_model(model, path, positions_data, optimizer, game_results)
    return model, optimizer, positions_data, game_results, 0


def load_and_continue(path=CHECKPOINT_PATH):
    checkpoint = torch.load(model_path(path), weights_only=True)

    model = create_model()
    model.load_state_dict(checkpoint["model"])

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    optimizer.load_state_dict(checkpoint["optimizer"])
    for group in optimizer.param_groups:
        group["lr"] = 1e-4

    positions_data = list(checkpoint["positions"].numpy())
    game_results = list(checkpoint["results"])
    return model, optimizer, positions_data, game_results, checkpoint["generation"]


def load_model(path):
    model = create_model()
    checkpoint = torch.load(model_path(path), weights_only=True, map_location="cpu")
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model


def save_model(model, path, positions_data, optimizer, game_results, generation=0):
    path = model_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save({
        "generation": generation,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "positions": torch.from_numpy(np.stack(positions_data)),
        "results": game_results,
    }, temporary)
    os.replace(temporary, path)


def learn(
    model,
    optimizer,
    positions_data,
    game_results,
    old_path="model_gen1300.pt",
    elder_path="old_model_gen198.pt",
    generation=0,
    cycles=None,
    games=100,
    path=CHECKPOINT_PATH,
):
    done = 0
    old_model = load_model(old_path)
    elder_model = load_model(elder_path)
    while cycles is None or done < cycles:
        play_and_learn_cycle(model, optimizer, positions_data, game_results, old_model, elder_model, number=games, cur_cycle=generation)
        generation += 1
        if generation % 100 == 0:
            save_model(
                model,
                f"model_gen{generation}.pt",
                positions_data,
                optimizer,
                game_results,
                generation
            )
        done += 1
        save_model(model, path, positions_data, optimizer, game_results, generation)

    return model, optimizer, positions_data, game_results, generation


if __name__ == "__main__":
    cur_model, optimizer, pos_data, game_results, gen = load_and_continue()
    learn(cur_model, optimizer, pos_data, game_results, generation=gen)
