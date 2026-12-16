import random
import re
from pathlib import Path

import numpy as np
import torch

from first_nn import CHECKPOINT_PATH, DEVICE, gather_position_data, load_model
from position import Board

GAMES = Path(__file__).resolve().parent / "games"
LETTERS = {"pawn": "", "knight": "N", "bishop": "B", "rook": "R", "queen": "Q", "king": "K"}
SAN = re.compile(r"([KQRBN]?)([a-h]?)([1-8]?)x?([a-h])([1-8])(?:=([QRBN]))?")


def replay_move(board, color, token):
    token = token.rstrip("+#")
    if token in ("O-O", "O-O-O"):
        row = 0 if color == "white" else 7
        board.make_move(row, 4, row, 6 if token == "O-O" else 2)
        return
    match = SAN.fullmatch(token)
    if not match:
        raise ValueError(token)
    piece, file_hint, rank_hint, file, rank, promotion = match.groups()
    dest = (int(rank) - 1, ord(file) - ord("a"))
    matches = []
    for (r, c), end, promote in board.all_legal_moves(color):
        if end != dest or LETTERS[board.cells[r][c].kind] != piece:
            continue
        if file_hint and file_hint != "abcdefgh"[c]:
            continue
        if rank_hint and rank_hint != str(r + 1):
            continue
        if LETTERS.get(promote) == promotion:
            matches.append((r, c, *end, promote))
    if len(matches) != 1:
        raise ValueError(token)
    board.make_move(*matches[0])


def sample_position(moves, rng):
    board = Board()
    board.setup_starting_position()
    color = "white"
    for token in moves[:rng.randrange(10, len(moves))]:
        replay_move(board, color, token)
        color = "black" if color == "white" else "white"
    if board.en_passant_target or board.is_in_check(color):
        return None
    variants = []
    for r, row in enumerate(board.cells):
        for c, piece in enumerate(row):
            if piece is None or piece.kind == "king":
                continue
            candidate = board.copy()
            candidate.cells[r][c] = None
            if piece.kind == "rook" and r == (0 if piece.color == "white" else 7) and c in (0, 7):
                side = "long" if c == 0 else "short"
                setattr(candidate, f"{piece.color}_{side}_castle_available", False)
            if candidate.is_in_check("white") or candidate.is_in_check("black"):
                continue
            if candidate.all_legal_moves(color):
                sign = 1 if piece.color == "white" else -1
                variants.append((piece.kind, sign, gather_position_data(candidate, color)))
    if variants:
        return gather_position_data(board, color), variants
    return None


@torch.inference_mode()
def measure(model, count=1000, seed=42):
    rng = random.Random(seed)
    files = sorted(GAMES.glob("*.pgn"))
    rng.shuffle(files)
    seen = set()
    positions, removals = [], []
    games = 0
    for path in files:
        text = path.read_text().split("\n\n")[-1]
        moves = tuple(re.sub(r"\d+\.", "", text).split()[:-1])
        if len(moves) <= 10 or moves in seen:
            continue
        seen.add(moves)
        try:
            sample = sample_position(moves, rng)
        except ValueError as error:
            print(f"Skipping {path.name}: ambiguous or invalid move {error}")
            continue
        if sample is None:
            continue
        before, variants = sample
        base = len(positions)
        positions.append(before)
        for kind, sign, after in variants:
            removals.append((kind, sign, base, len(positions)))
            positions.append(after)
        games += 1
        if games == count:
            break
    if games < count:
        raise ValueError(f"Only {games} eligible games found out of {count} requested")

    predictions = []
    for start in range(0, len(positions), 1024):
        batch = torch.from_numpy(np.stack(positions[start:start + 1024])).to(DEVICE)
        predictions.append(model(batch).flatten().cpu().numpy())
    scores = np.concatenate(predictions)
    deltas = {kind: [] for kind in ("pawn", "knight", "bishop", "rook", "queen")}
    for kind, sign, base, removed in removals:
        deltas[kind].append(sign * (scores[base] - scores[removed]))

    if not deltas["pawn"]:
        raise ValueError("No eligible pawn removals")
    pawn_value = np.mean(deltas["pawn"])
    if pawn_value <= 0:
        raise ValueError("Mean pawn value must be positive for normalization")
    print(f"Games: {games} | Removals: {len(removals)}")
    print(f"{'Piece':<10}{'Count':>8}{'Mean':>12}{'Pawns':>10}{'Positive':>12}")
    for kind, values in deltas.items():
        if values:
            mean = np.mean(values)
            positive = np.mean(np.asarray(values) > 0)
            print(f"{kind:<10}{len(values):>8}{mean:>12.6f}{mean / pawn_value:>10.2f}{positive:>12.1%}")
    return pawn_value


if __name__ == "__main__":
    measure(load_model(CHECKPOINT_PATH))
