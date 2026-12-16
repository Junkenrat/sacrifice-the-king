"""Fixed evaluation. Run python exam.py [checkpoint] [--one-ply]."""
import argparse
import random
from collections import Counter
from statistics import mean

import numpy as np
import torch

from first_nn import (Board, CHECKPOINT_PATH, DEVICE, choose_move, create_model, gather_position_data,
                      greedy_move, material_analyze, model_path, repetition_key)

GAMES = 50  # per opponent, alternating colors
SEED = 42000
MAX_PLIES = 300


def one_ply_move(board, model, color, occurrences):
    """Score positions after our move, retaining the immediate end-of-game checks."""
    moves = board.all_legal_moves(color)
    other = "black" if color == "white" else "white"
    positions = []
    draws = []
    for index, (start, end, promotion) in enumerate(moves):
        trial = board.copy()
        trial.make_move(*start, *end, promotion)
        replies = trial.all_legal_moves(other)
        if not replies and trial.is_in_check(other):
            return moves[index]
        if (not replies or trial.has_insufficient_material()
                or occurrences[repetition_key(trial, other, replies)] >= 2):
            draws.append(index)
        positions.append(gather_position_data(trial, other))

    scores = model(torch.from_numpy(np.stack(positions)).to(DEVICE)).flatten().tolist()
    for index in draws:
        scores[index] = 0.0
    best = max(scores) if color == "white" else min(scores)
    return moves[scores.index(best)]


def play(model, opponent, index, select_move=choose_move):
    # greedy_move uses the module-level random generator to break ties.
    random.seed(SEED + index)
    agent = "white" if index % 2 == 0 else "black"
    board = Board()
    board.setup_starting_position()
    color = "white"
    occurrences = Counter()
    quiet = 0
    led = False
    material = {}
    outcome = "draw"
    for ply in range(MAX_PLIES + 1):
        moves = board.all_legal_moves(color)
        if not moves:
            if board.is_in_check(color):
                outcome = "loss" if color == agent else "win"
            break
        key = repetition_key(board, color, moves)
        occurrences[key] += 1
        if board.has_insufficient_material() or occurrences[key] >= 3 or quiet >= 100:
            break
        if ply == MAX_PLIES:
            outcome = "limit"
            break

        if color == agent:
            move = select_move(board, model, color, occurrences)
        elif opponent == "Greedy":
            move = greedy_move(board, color, occurrences)
        else:
            move = random.choice(moves)

        start, end, promotion = move
        pawn = board.cells[start[0]][start[1]].kind == "pawn"
        captured, _, _ = board.make_move(*start, *end, promotion)
        quiet = 0 if pawn or captured is not None else quiet + 1
        diff = material_analyze(board, agent)
        led |= diff >= 3
        if ply + 1 in (60, 120):
            material[(ply + 1) // 2] = diff
        color = "black" if color == "white" else "white"

    early = outcome in ("win", "loss") and ply <= 38
    return outcome, led, material, early


def report(title, games):
    counts = Counter(g[0] for g in games)
    leads = [g for g in games if g[1]]
    converted = sum(g[0] == "win" for g in leads)
    conversion = f"{converted / len(leads):.1%}" if leads else "N/A"
    print(f"{title} ({len(games)} games)")
    if not games:
        return
    print(f"  W/L/D/limit: {counts['win']}/{counts['loss']}/{counts['draw']}/{counts['limit']}"
          f" | Win rate: {counts['win'] / len(games):.1%}")
    print(f"  Led by 3+: {len(leads)} | Converted: {converted}/{len(leads)} ({conversion})")
    for turn in (30, 60):
        values = [g[2][turn] for g in games if turn in g[2]]
        avg = f"{mean(values):+.2f}" if values else "N/A"
        print(f"  Mean material after move {turn}: {avg} (n={len(values)})")


@torch.inference_mode()
def main(path, one_ply=False):
    torch.set_num_threads(1)
    checkpoint = torch.load(model_path(path), map_location="cpu", weights_only=True)
    model = create_model()
    model.load_state_dict(checkpoint["model"])
    model.eval()
    print(f"Checkpoint: {path} | Generation: {checkpoint.get('generation', 'unknown')} | Seed: {SEED}")
    del checkpoint
    select_move = one_ply_move if one_ply else choose_move
    if one_ply:
        print("Search: one ply (no tactical replies)")
    for opponent in ("Greedy", "Random"):
        games = [play(model, opponent, i, select_move) for i in range(GAMES)]
        report(opponent, games)
        early = Counter(g[0] for g in games if g[3])
        print(f"  Mates before move 20: {sum(early.values())} (W/L: {early['win']}/{early['loss']})")
        report(f"{opponent} excluding early mates", [g for g in games if not g[3]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", nargs="?", default=CHECKPOINT_PATH)
    parser.add_argument("--one-ply", action="store_true", help="Disable tactical reply search")
    args = parser.parse_args()
    main(args.checkpoint, args.one_ply)
