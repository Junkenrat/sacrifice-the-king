from pathlib import Path
from copy import deepcopy
from datetime import date
from textwrap import fill

class Piece:
    def __init__(self, kind, color):
        self.kind = kind
        self.color = color

class Board:
    def __init__(self):
        self.king_positions = {"white": None, "black": None}
        self.cells: list[list[Piece | None]] = [[None] * 8 for _ in range(8)]
        self.en_passant_target = None
        self.white_short_castle_available = True
        self.white_long_castle_available = True
        self.black_short_castle_available = True
        self.black_long_castle_available = True

    def __str__(self) -> str:
        lines = []
        for row in reversed(self.cells):
            pieces_dict = {
                "pawn": "p", "knight": "k",
                "bishop": "b", "rook": "r",
                "queen": "Q", "king": "K"
            }
            symbols = []
            for cell in row:
                if cell is None:
                    symbols.append(" . ")
                else:
                    symbols.append(("w_" if cell.color == "white" else "b_") + pieces_dict.get(cell.kind))
            lines.append(" ".join(symbols))
        return "\n".join(lines)

    def copy(self):
        new_board = Board()
        new_board.king_positions = self.king_positions.copy()
        new_board.cells = [row.copy() for row in self.cells]

        new_board.en_passant_target = self.en_passant_target
        new_board.white_short_castle_available = self.white_short_castle_available
        new_board.white_long_castle_available = self.white_long_castle_available
        new_board.black_short_castle_available = self.black_short_castle_available
        new_board.black_long_castle_available = self.black_long_castle_available

        return new_board

    def is_placeable(self, row, col, moving_color):
        if not (0 <= row <= 7 and 0 <= col <= 7): return False
        target = self.cells[row][col]
        return target is None or target.color != moving_color

    def make_move(self, from_row, from_col, to_row, to_col, promotion="queen"):
        piece = self.cells[from_row][from_col]
        color = self.cells[from_row][from_col].color

        if piece.kind == "pawn" and (to_row, to_col) == self.en_passant_target:
            captured_row, captured_col = from_row, to_col
        else:
            captured_row, captured_col = to_row, to_col

        captured = self.cells[captured_row][captured_col]
        self.cells[captured_row][captured_col] = None
        self.cells[from_row][from_col] = None
        self.cells[to_row][to_col] = piece

        last_row = 7 if piece.color == "white" else 0
        if piece.kind == "pawn" and to_row == last_row:
            self.cells[to_row][to_col] = Piece(promotion, piece.color)

        self.en_passant_target = None
        if piece.kind == "pawn" and abs(to_row - from_row) == 2:
            self.en_passant_target = ((from_row + to_row) // 2, from_col)

        if captured is not None and captured.kind == "rook":
            if captured_row == 0 and captured_col == 0 and captured.color == "white":
                self.white_long_castle_available = False
            elif captured_row == 0 and captured_col == 7 and captured.color == "white":
                self.white_short_castle_available = False
            elif captured_row == 7 and captured_col == 7 and captured.color == "black":
                self.black_short_castle_available = False
            elif captured_row == 7 and captured_col == 0 and captured.color == "black":
                self.black_long_castle_available = False

        if piece.kind == "king" and abs(to_col - from_col) == 2:
            if to_col == 6:
                rook_from, rook_to = 7, 5
            else:
                rook_from, rook_to = 0, 3

            self.cells[from_row][rook_to] = self.cells[from_row][rook_from]
            self.cells[from_row][rook_from] = None

        if piece.kind == "king":
            self.king_positions[color] = (to_row, to_col)
            if color == "white":
                self.white_short_castle_available = False
                self.white_long_castle_available = False
            else:
                self.black_short_castle_available = False
                self.black_long_castle_available = False

        if piece.kind == "rook":
            if color == "white":
                if from_row == 0 and from_col == 0:
                    self.white_long_castle_available = False
                elif from_row == 0 and from_col == 7:
                    self.white_short_castle_available = False
            else:
                if from_row == 7 and from_col == 0:
                    self.black_long_castle_available = False
                elif from_row == 7 and from_col == 7:
                    self.black_short_castle_available = False

        return captured, captured_row, captured_col

    def has_insufficient_material(self):
        bishop_square_color = None
        has_knight = False
        for row, rank in enumerate(self.cells):
            for col, piece in enumerate(rank):
                if piece is None or piece.kind == "king":
                    continue
                if piece.kind == "knight":
                    if has_knight or bishop_square_color is not None:
                        return False
                    has_knight = True
                elif piece.kind == "bishop":
                    square_color = (row + col) % 2
                    if has_knight or bishop_square_color not in (None, square_color):
                        return False
                    bishop_square_color = square_color
                else:
                    return False
        return True

    def game_status(self, color):
        if self.has_insufficient_material():
            return "insufficient_material"
        if self.has_legal_move(color):
            return "ongoing"
        if self.is_in_check(color):
            return "checkmate"
        return "stalemate"

    def knight_moves(self, row, col) -> list[tuple[int, int]]:
        candidates = [(row+1, col+2), (row+1, col-2), (row-1, col+2), (row-1, col-2),
                  (row+2, col+1), (row+2, col-1), (row-2, col+1), (row-2, col-1)]
        result = []
        moving_color = self.cells[row][col].color
        for cell in candidates:
            if self.is_placeable(cell[0], cell[1], moving_color):
                result.append(cell)
        return result

    def bishop_moves(self, row, col) -> list[tuple[int, int]]:
        result = []
        moving_color = self.cells[row][col].color
        nw, ne, sw, se = True, True, True, True
        for i in range(1, 8):
            if self.is_placeable(row + i, col + i, moving_color) and ne:
                if self.cells[row + i][col + i] is not None:
                    if self.cells[row + i][col + i].color != moving_color:
                        result.append((row + i, col + i))
                    ne = False
                else:
                    result.append((row + i, col + i))
            else:
                ne = False
            if self.is_placeable(row - i, col + i, moving_color) and nw:
                if self.cells[row - i][col + i] is not None:
                    if self.cells[row - i][col + i].color != moving_color:
                        result.append((row - i, col + i))
                    nw = False
                else:
                    result.append((row - i, col + i))
            else:
                nw = False
            if self.is_placeable(row - i, col - i, moving_color) and sw:
                if self.cells[row - i][col - i] is not None:
                    if self.cells[row - i][col - i].color != moving_color:
                        result.append((row - i, col - i))
                    sw = False
                else:
                    result.append((row - i, col - i))
            else:
                sw = False
            if self.is_placeable(row+i, col-i, moving_color) and se:
                if self.cells[row + i][col - i] is not None:
                    if self.cells[row + i][col - i].color != moving_color:
                        result.append((row + i, col - i))
                    se = False
                else:
                    result.append((row + i, col - i))
            else:
                se = False
        return result

    def rook_moves(self, row, col) -> list[tuple[int, int]]:
        result = []
        moving_color = self.cells[row][col].color
        n, s, w, e = True, True, True, True
        for i in range(1, 8):
            if self.is_placeable(row + i, col, moving_color) and n:
                if self.cells[row + i][col] is not None:
                    if self.cells[row + i][col].color != moving_color:
                        result.append((row + i, col))
                    n = False
                else:
                    result.append((row + i, col))
            else:
                n = False
            if self.is_placeable(row - i, col, moving_color) and s:
                if self.cells[row - i][col] is not None:
                    if self.cells[row - i][col].color != moving_color:
                        result.append((row - i, col))
                    s = False
                else:
                    result.append((row - i, col))
            else:
                s = False
            if self.is_placeable(row, col + i, moving_color) and w:
                if self.cells[row][col + i] is not None:
                    if self.cells[row][col + i].color != moving_color:
                        result.append((row, col + i))
                    w = False
                else:
                    result.append((row, col + i))
            else:
                w = False
            if self.is_placeable(row, col - i, moving_color) and e:
                if self.cells[row][col - i] is not None:
                    if self.cells[row][col - i].color != moving_color:
                        result.append((row, col - i))
                    e = False
                else:
                    result.append((row, col - i))
            else:
                e = False
        return result

    def king_moves(self, row, col) -> list[tuple[int, int]]:
        candidates = [(row + 1, col + 1), (row + 1, col), (row, col + 1), (row - 1, col + 1),
                      (row + 1, col - 1), (row - 1, col - 1), (row - 1, col), (row, col - 1)]
        result = []
        moving_color = self.cells[row][col].color
        for cell in candidates:
            if self.is_placeable(cell[0], cell[1], moving_color):
                result.append(cell)
        home_row = 0 if moving_color == "white" else 7
        if (row, col) == (home_row, 4):
            if self.is_castle_available(moving_color, "short"):
                result.append((row, 6))
            if self.is_castle_available(moving_color, "long"):
                result.append((row, 2))
        return result

    def queen_moves(self, row, col) -> list[tuple[int, int]]:
        return self.bishop_moves(row, col) + self.rook_moves(row, col)

    def pawn_moves(self, row, col) -> list[tuple[int, int]]:
        result = []
        moving_color = self.cells[row][col].color
        coef = (1 if moving_color == "white" else -1)
        if 0 <= row + coef * 1 <= 7 and 0 <= col + 1 <= 7:
            if self.cells[row + coef * 1][col + 1] is not None:
                if self.cells[row + coef * 1][col + 1].color != moving_color:
                    result.append((row + coef * 1, col + 1))
        if 0 <= row + coef * 1 <= 7 and 0 <= col - 1 <= 7:
            if self.cells[row + coef * 1][col - 1] is not None:
                if self.cells[row + coef * 1][col - 1].color != moving_color:
                    result.append((row + coef * 1, col - 1))
        if 0 <= row + coef * 1 <= 7:
            if self.cells[row + coef * 1][col] is None:
                result.append((row + coef * 1, col))
                start_row = 1 if moving_color == "white" else 6
                if row == start_row and self.cells[row + 2 * coef][col] is None:
                    result.append((row + 2 * coef, col))
        for dc in (-1, 1):
            destination = (row + coef, col + dc)
            if destination == self.en_passant_target:
                result.append(destination)
        return result

    def is_square_attacked(self, row, col, by_color):
        knight_candidates = [(row+1, col+2), (row+1, col-2), (row-1, col+2), (row-1, col-2),
            (row+2, col+1), (row+2, col-1), (row-2, col+1), (row-2, col-1)]
        king_candidates = [(row + 1, col + 1), (row + 1, col), (row, col + 1), (row - 1, col + 1),
                      (row + 1, col - 1), (row - 1, col - 1), (row - 1, col), (row, col - 1)]
        for line_direction in range(1, 8):
            if row + line_direction > 7: break
            if self.cells[row + line_direction][col] is not None:
                if (self.cells[row + line_direction][col].kind in ["queen", "rook"] and
                        self.cells[row + line_direction][col].color == by_color):
                    return True
                break
        for line_direction in range(1, 8):
            if row - line_direction < 0: break
            if self.cells[row - line_direction][col] is not None:
                if (self.cells[row - line_direction][col].kind in ["queen", "rook"] and
                        self.cells[row - line_direction][col].color == by_color):
                    return True
                break
        for line_direction in range(1, 8):
            if col + line_direction > 7: break
            if self.cells[row][col + line_direction] is not None:
                if (self.cells[row][col + line_direction].kind in ["queen", "rook"] and
                        self.cells[row][col + line_direction].color == by_color):
                    return True
                break
        for line_direction in range(1, 8):
            if col - line_direction < 0: break
            if self.cells[row][col - line_direction] is not None:
                if (self.cells[row][col - line_direction].kind in ["queen", "rook"] and
                        self.cells[row][col - line_direction].color == by_color):
                    return True
                break
        for diag_direction in range(1, 8):
            if row + diag_direction > 7 or col + diag_direction > 7: break
            if self.cells[row + diag_direction][col + diag_direction] is not None:
                if (self.cells[row + diag_direction][col + diag_direction].kind in ["bishop", "queen"] and
                        self.cells[row + diag_direction][col + diag_direction].color == by_color):
                    return True
                break
        for diag_direction in range(1, 8):
            if row + diag_direction > 7 or col - diag_direction < 0: break
            if self.cells[row + diag_direction][col - diag_direction] is not None:
                if (self.cells[row + diag_direction][col - diag_direction].kind in ["bishop", "queen"] and
                        self.cells[row + diag_direction][col - diag_direction].color == by_color):
                    return True
                break
        for diag_direction in range(1, 8):
            if row - diag_direction < 0 or col - diag_direction < 0: break
            if self.cells[row - diag_direction][col - diag_direction] is not None:
                if (self.cells[row - diag_direction][col - diag_direction].kind in ["bishop", "queen"] and
                        self.cells[row - diag_direction][col - diag_direction].color == by_color):
                    return True
                break
        for diag_direction in range(1, 8):
            if row - diag_direction < 0 or col + diag_direction > 7: break
            if self.cells[row - diag_direction][col + diag_direction] is not None:
                if (self.cells[row - diag_direction][col + diag_direction].kind in ["bishop", "queen"] and
                        self.cells[row - diag_direction][col + diag_direction].color == by_color):
                    return True
                break
        for candidate in knight_candidates:
            if 0 <= candidate[0] <= 7 and 0 <= candidate[1] <= 7:
                target = self.cells[candidate[0]][candidate[1]]
                if target is not None:
                    if target.kind == "knight" and target.color == by_color:
                        return True
        for candidate in king_candidates:
            if 0 <= candidate[0] <= 7 and 0 <= candidate[1] <= 7:
                target = self.cells[candidate[0]][candidate[1]]
                if target is not None:
                    if target.kind == "king" and target.color == by_color:
                        return True
        if by_color == "white":
            if col - 1 >= 0 and row - 1 >= 0:
                target = self.cells[row - 1][col - 1]
                if target is not None:
                    if target.kind == "pawn" and target.color == "white":
                        return True
            if col + 1 <= 7 and row - 1 >= 0:
                target = self.cells[row - 1][col + 1]
                if target is not None:
                    if target.kind == "pawn" and target.color == "white":
                        return True
        else:
            if col - 1 >= 0 and row + 1 <= 7:
                target = self.cells[row + 1][col - 1]
                if target is not None:
                    if target.kind == "pawn" and target.color == "black":
                        return True
            if col + 1 <= 7 and row + 1 <= 7:
                target = self.cells[row + 1][col + 1]
                if target is not None:
                    if target.kind == "pawn" and target.color == "black":
                        return True
        return False

    def is_in_check(self, color):
        enemy_color = "white" if color == "black" else "black"
        square = self.king_positions[color]
        if square is not None:
            row, col = square
            king = self.cells[row][col]
            if king is not None and king.kind == "king" and king.color == color:
                return self.is_square_attacked(row, col, enemy_color)

        # Positions can also be set up manually through cells.
        for row in range(8):
            for col in range(8):
                piece = self.cells[row][col]
                if piece is not None:
                    if piece.kind == "king" and piece.color == color:
                        self.king_positions[color] = (row, col)
                        return self.is_square_attacked(row, col, enemy_color)
        raise ValueError(f"There is no {color} king on the board")

    def filter_legal_moves(self, row, col, candidates, *, first_only=False):
        piece = self.cells[row][col]
        legal = []
        for to_row, to_col in candidates:
            old_target = self.en_passant_target
            old_castle_statuses = [
                self.white_short_castle_available,
                self.white_long_castle_available,
                self.black_long_castle_available,
                self.black_short_castle_available
            ]
            captured, captured_row, captured_col = self.make_move(row, col, to_row, to_col)
            try:
                in_check = self.is_in_check(piece.color)
            finally:
                self.cells[to_row][to_col] = None
                self.cells[row][col] = piece
                self.cells[captured_row][captured_col] = captured
                self.en_passant_target = old_target
                self.white_short_castle_available, self.white_long_castle_available = old_castle_statuses[0], old_castle_statuses[1]
                self.black_short_castle_available, self.black_long_castle_available = old_castle_statuses[3], old_castle_statuses[2]
                if piece.kind == "king":
                    self.king_positions[piece.color] = (row, col)
                if piece.kind == "king" and abs(to_col - col) == 2:
                    corner, transit = (7, 5) if to_col == 6 else (0, 3)
                    self.cells[row][corner] = self.cells[row][transit]
                    self.cells[row][transit] = None
            if not in_check:
                legal.append((to_row, to_col))
                if first_only:
                    break
        return legal

    def is_castle_available(self, color, castle_type):
        k_lr_rr = ((0, 4), (0, 7), (0, 0)) if color == "white" else ((7, 4), (7, 7), (7, 0))
        if color == "white":
            king_target = self.cells[k_lr_rr[0][0]][k_lr_rr[0][1]]
            if castle_type == "short":
                if not self.white_short_castle_available: return False
                left_rook_target = self.cells[k_lr_rr[1][0]][k_lr_rr[1][1]]
                if king_target is not None and left_rook_target is not None:
                    if (king_target.kind == "king" and left_rook_target.kind == "rook" and
                            king_target.color == color and left_rook_target.color == color):
                        if all(c is None for c in [self.cells[0][5], self.cells[0][6]]):
                            if (not self.is_in_check("white") and not self.is_square_attacked(0, 5, "black")
                                and not self.is_square_attacked(0, 6, "black")):
                                return True
            else:
                if not self.white_long_castle_available: return False
                right_rook_target = self.cells[k_lr_rr[2][0]][k_lr_rr[2][1]]
                if king_target is not None and right_rook_target is not None:
                    if (king_target.kind == "king" and right_rook_target.kind == "rook" and
                            king_target.color == color and right_rook_target.color == color):
                        if all(c is None for c in [self.cells[0][1], self.cells[0][2], self.cells[0][3]]):
                            if (not self.is_in_check("white") and not self.is_square_attacked(0, 3, "black")
                                and not self.is_square_attacked(0, 2, "black")):
                                return True
        else:
            king_target = self.cells[k_lr_rr[0][0]][k_lr_rr[0][1]]
            if castle_type == "short":
                if not self.black_short_castle_available: return False
                left_rook_target = self.cells[k_lr_rr[1][0]][k_lr_rr[1][1]]
                if king_target is not None and left_rook_target is not None:
                    if (king_target.kind == "king" and left_rook_target.kind == "rook" and
                            king_target.color == color and left_rook_target.color == color):
                        if all(c is None for c in [self.cells[7][5], self.cells[7][6]]):
                            if (not self.is_in_check("black") and not self.is_square_attacked(7, 5, "white")
                                    and not self.is_square_attacked(7, 6, "white")):
                                return True
            else:
                if not self.black_long_castle_available: return False
                right_rook_target = self.cells[k_lr_rr[2][0]][k_lr_rr[2][1]]
                if king_target is not None and right_rook_target is not None:
                    if (king_target.kind == "king" and right_rook_target.kind == "rook" and
                            king_target.color == color and right_rook_target.color == color):
                        if all(c is None for c in [self.cells[7][1], self.cells[7][2], self.cells[7][3]]):
                            if (not self.is_in_check("black") and not self.is_square_attacked(7, 3, "white")
                                    and not self.is_square_attacked(7, 2, "white")):
                                return True
        return False

    def has_legal_move(self, color):
        return next(self._legal_moves(color, first_only=True), None) is not None

    def all_legal_moves(self, color):
        return list(self._legal_moves(color))

    def _legal_moves(self, color, *, first_only=False):
        last_row = 7 if color == "white" else 0
        for i, rank in enumerate(self.cells):
            for j, piece in enumerate(rank):
                if piece is None or piece.color != color:
                    continue
                candidates = getattr(self, piece.kind + "_moves")(i, j)
                for move in self.filter_legal_moves(i, j, candidates, first_only=first_only):
                    if piece.kind == "pawn" and move[0] == last_row:
                        for promotion in ("queen", "rook", "bishop", "knight"):
                            yield (i, j), move, promotion
                    else:
                        yield (i, j), move, None

    def move_to_san(self, move):
        start, end, promotion = move
        row, col = start
        to_row, to_col = end
        piece = self.cells[row][col]
        if piece is None:
            raise ValueError("No piece on the starting square")
        legal_moves = self.all_legal_moves(piece.color)
        if move not in legal_moves:
            raise ValueError("Illegal move")

        files = "abcdefgh"
        letters = {"knight": "N", "bishop": "B", "rook": "R", "queen": "Q", "king": "K"}
        if piece.kind == "king" and abs(to_col - col) == 2:
            san = "O-O" if to_col == 6 else "O-O-O"
        else:
            capture = self.cells[to_row][to_col] is not None
            if piece.kind == "pawn":
                capture = col != to_col
                san = files[col] if capture else ""
            else:
                san = letters[piece.kind]
                others = [
                    (r, c) for (r, c), dest, _ in legal_moves
                    if dest == end and (r, c) != start and self.cells[r][c].kind == piece.kind
                ]
                if others:
                    if all(c != col for r, c in others):
                        san += files[col]
                    elif all(r != row for r, c in others):
                        san += str(row + 1)
                    else:
                        san += files[col] + str(row + 1)
            if capture:
                san += "x"
            san += files[to_col] + str(to_row + 1)
            if promotion is not None:
                san += "=" + letters[promotion]

        trial = self.copy()
        trial.make_move(row, col, to_row, to_col, promotion)
        enemy = "black" if piece.color == "white" else "white"
        if trial.is_in_check(enemy):
            san += "+" if trial.has_legal_move(enemy) else "#"
        return san

    def setup_starting_position(self):
        self.cells = [[None] * 8 for _ in range(8)]
        self.king_positions = {"white": (0, 4), "black": (7, 4)}
        back_rank = ("rook", "knight", "bishop", "queen",
                     "king", "bishop", "knight", "rook")

        for col, kind in enumerate(back_rank):
            self.cells[0][col] = Piece(kind, "white")
            self.cells[1][col] = Piece("pawn", "white")
            self.cells[6][col] = Piece("pawn", "black")
            self.cells[7][col] = Piece(kind, "black")

        self.en_passant_target = None
        self.white_short_castle_available = True
        self.white_long_castle_available = True
        self.black_short_castle_available = True
        self.black_long_castle_available = True



def save_pgn(history, result, filename="game.pgn", white="Random White", black="Random Black"):
    turns = []
    for i in range(0, len(history), 2):
        number = i // 2 + 1
        moves = " ".join(history[i:i + 2])
        turns.append(f"{number}. {moves}")

    turns.append(result)
    movetext = fill(" ".join(turns), width=79, break_on_hyphens=False)

    filename = Path(filename)
    if filename.parent == Path("."):
        filename = Path(__file__).resolve().parent / "games" / filename
    filename.parent.mkdir(parents=True, exist_ok=True)
    with open(filename, "w", encoding="utf-8") as file:
        file.write('[Event "Random self-play"]\n')
        file.write('[Site "Local"]\n')
        file.write(f'[Date "{date.today():%Y.%m.%d}"]\n')
        file.write('[Round "1"]\n')
        file.write(f'[White "{white}"]\n')
        file.write(f'[Black "{black}"]\n')
        file.write(f'[Result "{result}"]\n\n')
        file.write(movetext + "\n")
