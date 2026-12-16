import numpy as np
import torch

from first_nn import CHECKPOINT_PATH, DEVICE, gather_position_data, load_model
from position import Board


@torch.inference_mode()
def evaluate_material(model):
    board = Board()
    board.setup_starting_position()
    turns = ("white", "black")
    positions = [gather_position_data(board, turn) for turn in turns]
    labels = ["Starting position"]

    for row in (7, 6, 0, 1):
        for col, piece in enumerate(board.cells[row]):
            if piece.kind == "king":
                continue
            candidate = Board()
            candidate.setup_starting_position()
            candidate.cells[row][col] = None
            if piece.kind == "rook":
                side = "long" if col == 0 else "short"
                setattr(candidate, f"{piece.color}_{side}_castle_available", False)

            square = "abcdefgh"[col] + str(row + 1)
            labels.append(f"{piece.color} {piece.kind} {square}")
            positions.extend(gather_position_data(candidate, turn) for turn in turns)

    batch = torch.from_numpy(np.stack(positions)).to(DEVICE)
    scores = model(batch).reshape(-1, 2).cpu().numpy()
    print("Scores from White's perspective. Delta relative to starting position.")
    print(f"{'Removed piece':<20} {'White to move':>14} {'Delta':>9} {'Black to move':>14} {'Delta':>9}")
    for label, score in zip(labels, scores):
        delta = score - scores[0]
        print(f"{label:<20} {score[0]:+14.4f} {delta[0]:+9.4f} {score[1]:+14.4f} {delta[1]:+9.4f}")


if __name__ == "__main__":
    evaluate_material(load_model(CHECKPOINT_PATH))
