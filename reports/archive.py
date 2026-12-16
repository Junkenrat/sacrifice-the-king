"""Summarize ChessEngine's training PGNs, excluding ambiguous game numbers."""
import argparse
import csv
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path


def summarize(directory, first, last):
    slots = defaultdict(list)
    for path in directory.glob("game_gen*.pgn"):
        match = re.fullmatch(r"game_gen(\d+)_(\d+)_(\w+)\.pgn", path.name)
        if not match:
            continue
        generation, index, opponent = match.groups()
        if first <= int(generation) <= last:
            slots[int(generation), int(index)].append((path, opponent))

    if not slots:
        raise ValueError(f"No training games in {directory} for {first}–{last}")
    totals = defaultdict(Counter)
    lines = defaultdict(set)
    conflicts = 0
    for (generation, _), records in slots.items():
        if len(records) != 1:
            conflicts += 1
            continue
        path, opponent = records[0]
        headers, body = path.read_text(encoding="utf-8").split("\n\n", 1)
        tags = dict(re.findall(r'\[(\w+) "([^"]+)"\]', headers))
        players = (tags["White"], tags["Black"])
        agent = f"new_model (gen {generation})"
        other = opponent.replace("_", " ").title()
        moves = re.sub(r"\d+\.", "", body).split()
        result = moves.pop()
        if set(players) != {agent, other} or result != tags["Result"]:
            raise ValueError(f"Inconsistent PGN: {path}")
        white = players[0] == agent
        outcome = {"1-0": "wins" if white else "losses",
                   "0-1": "losses" if white else "wins",
                   "1/2-1/2": "draws", "*": "limits"}[result]
        counts = totals[opponent]
        counts[outcome] += 1
        counts["games"] += 1
        counts["white"] += white
        counts["h4"] += white and moves[:1] == ["h4"]
        lines[opponent].add((white, tuple(moves)))

    for name in sorted(totals):
        row = totals[name]
        yield [first, last, conflicts, name, row["games"], row["wins"], row["losses"],
               row["draws"], row["limits"], len(lines[name]), row["white"], row["h4"]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ends", type=int, nargs="+", help="Inclusive generation cutoffs")
    parser.add_argument("--first", type=int, default=111)
    parser.add_argument("--games", type=Path, default=Path(__file__).resolve().parents[1] / "games")
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["first", "last", "conflicts_in_interval", "opponent", "games", "wins",
                     "losses", "draws", "limits", "unique_lines", "white", "white_h4"])
    start = args.first
    for end in args.ends:
        writer.writerows(summarize(args.games, start, end))
        start = end + 1
