from agents.agent import Agent
from store import register_agent
from helpers import (get_valid_moves, copy_state, execute_move, check_endgame, top_view,
                     check_move_validity, LINES)
import constants
from constants import OBSTACLE, MAX_PLIES
import time

TIME_BUDGET = 1.4          # leaving some margin here for 2s limit
DEPTH = 2
WIN_SCORE = 1_000_000

LINE_W_BY_MISSING = {1: 80, 2: 12, 3: 2}


class TimeUp(Exception):
    pass


@register_agent("student_agent")
class StudentAgent(Agent):
    def __init__(self):
        super().__init__()
        self.name = "StudentAgent"
        self.calls = 0
        self.live_lines = None
        self.stats = {}

    # score lines based on how close they are to completion
    def evaluate(self, board):
        owners, _ = top_view(board)
        own = owners.tolist()
        me, opp = self.me, 3 - self.me
        win_len = constants.WIN_LENGTH
        score = 0
        for line in self.live_lines:
            a = b = 0
            for (r, c) in line:
                v = own[r][c]
                if v == me:
                    a += 1
                elif v == opp:
                    b += 1
            if a and not b:
                score += LINE_W_BY_MISSING.get(win_len - a, 0)
            elif b and not a:
                score -= LINE_W_BY_MISSING.get(win_len - b, 0)
        return score

    # minimax with alpha-beta pruning
    def alphabeta(self, board, reserves, depth, alpha, beta, to_move, ply):
        self.nodes += 1
        if time.perf_counter() > self.deadline:
            raise TimeUp

        over, winner, _ = check_endgame(board, reserves, to_move, self.root_ply + ply)
        if over:
            if winner == 0:
                return 0
            return (WIN_SCORE - ply) if winner == self.me else -(WIN_SCORE - ply)

        if depth <= 0:
            return self.evaluate(board)

        moves = get_valid_moves(board, reserves, to_move)
        other = 3 - to_move
        if not moves:
            return self.alphabeta(board, reserves, depth - 1, alpha, beta, other, ply + 1)

        if to_move == self.me:
            best = -2 * WIN_SCORE
            for m in moves:
                b, r = copy_state(board, reserves)
                execute_move(b, r, to_move, m)
                val = self.alphabeta(b, r, depth - 1, alpha, beta, other, ply + 1)
                if val > best:
                    best = val
                if best > alpha:
                    alpha = best
                if alpha >= beta:
                    break
        else:
            best = 2 * WIN_SCORE
            for m in moves:
                b, r = copy_state(board, reserves)
                execute_move(b, r, to_move, m)
                val = self.alphabeta(b, r, depth - 1, alpha, beta, other, ply + 1)
                if val < best:
                    best = val
                if best < beta:
                    beta = best
                if alpha >= beta:
                    break
        return best

    def step(self, board, reserves, player, opponent):
        start = time.perf_counter()
        self.deadline = start + TIME_BUDGET
        self.root_ply = 2 * self.calls + player - 1
        self.calls += 1
        self.me = player
        self.nodes = 0

        # exclude lines containing the obstacle
        if self.live_lines is None:
            self.live_lines = [line for line in LINES[constants.WIN_LENGTH]
                               if all(board[r, c, 0] != OBSTACLE for (r, c) in line)]

        moves = get_valid_moves(board, reserves, player)
        best_move, best_val = moves[0], None
        complete = True
        alpha, beta = -2 * WIN_SCORE, 2 * WIN_SCORE
        try:
            for m in moves:
                if time.perf_counter() > self.deadline:
                    raise TimeUp
                b, r = copy_state(board, reserves)
                execute_move(b, r, player, m)
                val = self.alphabeta(b, r, DEPTH - 1, alpha, beta, 3 - player, 1)
                if best_val is None or val > best_val:
                    best_val, best_move = val, m
                if best_val > alpha:
                    alpha = best_val
        except TimeUp:
            # keep best move searched so far
            complete = False

        self.stats = {"depth": DEPTH if complete else 0, "nodes": self.nodes,
                      "value": best_val, "complete": complete,
                      "fallback": best_val is None,
                      "elapsed": time.perf_counter() - start}
        if check_move_validity(board, reserves, player, best_move):
            return best_move
        return moves[0]