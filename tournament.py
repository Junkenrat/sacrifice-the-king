"""Round robin with paired colors. Run .venv/bin/python tournament.py."""
import csv
import io
from collections import Counter
from itertools import combinations
from multiprocessing import get_context
from pathlib import Path

import torch
import first_nn as engine

ROOT = Path(__file__).resolve().parent
GENERATIONS = (1300, 1500, 1550, 1600, 1700, 1800, 1865)
OPENINGS = {
    "Italian": "e2e4 e7e5 g1f3 b8c6 f1c4 f8c5",
    "Sicilian": "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6",
    "French": "e2e4 e7e6 d2d4 d7d5 e4e5 c7c5",
    "Queens Gambit": "d2d4 d7d5 c2c4 e7e6 b1c3 g8f6",
    "Kings Indian": "d2d4 g8f6 c2c4 g7g6 b1c3 f8g7",
    "English": "c2c4 e7e5 b1c3 g8f6 g2g3 d7d5",
}
LIMIT = 300


def load_weights():
    weights = {}
    for gen in GENERATIONS:
        path = ROOT / "models" / f"model_gen{gen}.pt"
        if gen in (1550, 1865):
            path = ROOT / f"examples/weights/gen{gen}.pt"
        if gen == 1865 and not path.exists():
            path = ROOT / "models/new_model.pt"
        data = torch.load(path, weights_only=True, map_location="cpu")
        if data['generation'] != gen:
            raise ValueError(f"Expected generation {gen} in {path}")
        weights[gen] = data['model']
    return weights


def init(payload):
    global models
    torch.set_num_threads(1)
    engine.DEVICE = torch.device("cpu")
    models = {}
    for gen, state in torch.load(io.BytesIO(payload), weights_only=True).items():
        model = engine.create_model()
        model.load_state_dict(state)
        models[gen] = model.eval()


def square(s):
    return int(s[1]) - 1, ord(s[0]) - ord('a')


@torch.inference_mode()
def play(task):
    opening, white, black = task
    line = OPENINGS[opening].split()
    board = engine.Board()
    board.setup_starting_position()
    seen = Counter()
    quiet = 0
    result = "1/2-1/2"
    for ply in range(LIMIT + 1):
        color = "black" if ply % 2 else "white"
        moves = board.all_legal_moves(color)
        if not moves:
            reason = "stalemate"
            if board.is_in_check(color):
                result = "1-0" if color == "black" else "0-1"
                reason = "checkmate"
            break
        key = engine.repetition_key(board, color, moves)
        seen[key] += 1
        if board.has_insufficient_material():
            reason = "insufficient_material"
            break
        if seen[key] >= 3:
            reason = "threefold"
            break
        if quiet >= 100:
            reason = "fifty_moves"
            break
        if ply == LIMIT:
            reason, result = "limit", "*"
            break
        if ply < len(line):
            uci = line[ply]
            move = square(uci[:2]), square(uci[2:]), None
        else:
            model = models[black if ply % 2 else white]
            move = engine.choose_move(board, model, color, seen)
        if move not in moves:
            raise ValueError((task, ply, move))
        start, end, promotion = move
        pawn = board.cells[start[0]][start[1]].kind == "pawn"
        captured, _, _ = board.make_move(*start, *end, promotion)
        quiet = 0 if pawn or captured is not None else quiet + 1
    return opening, white, black, result, reason, ply


def main():
    tasks = [(name, w, b) for name in OPENINGS for a, z in combinations(GENERATIONS, 2)
             for w, b in ((a, z), (z, a))]
    buffer = io.BytesIO()
    torch.save(load_weights(), buffer)
    weights = buffer.getvalue()
    stats = {g: Counter() for g in GENERATIONS}
    path = ROOT / "reports/data/tournament-1865.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with get_context("spawn").Pool(4, init, (weights,)) as pool, path.open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow("opening white black result reason plies".split())
        for i, row in enumerate(pool.imap_unordered(play, tasks), 1):
            writer.writerow(row)
            out.flush()
            _, w, b, result, _, _ = row
            x, y = {"1-0":"WL", "0-1":"LW", "1/2-1/2":"DD", "*":"UU"}[result]
            stats[w][x] += 1
            stats[b][y] += 1
            if i % 21 == 0:
                print(f"{i}/{len(tasks)} games", flush=True)
    print("Generation W L D Limit Points (limits count as half)")
    for points, g in sorted(((s['W'] + (s['D'] + s['U']) / 2, g)
                             for g, s in stats.items()), reverse=True):
        print(g, *(stats[g][k] for k in "WLDU"), points)


if __name__ == "__main__":
    main()
