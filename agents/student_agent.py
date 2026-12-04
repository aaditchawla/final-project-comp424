from agents.agent import Agent
from store import register_agent
from helpers import Move, get_valid_moves, check_move_validity, LINES
import constants
from constants import BOARD_SIZE, SMALL, MEDIUM, LARGE, PLAYER_1, PLAYER_2, OBSTACLE, MAX_PLIES
import time


TIME_BUDGET = 1.4          # leaving some margin here for 2s limit
NODE_CHECK = 512           # check time every 512 nodes
MAX_DEPTH = 30
WIN_SCORE = 1_000_000


LINE_W_BY_MISSING = {1: 80, 2: 12, 3: 2}


ORDER_WIN = 1000
ORDER_BLOCK = 500
ORDER_COVER = 50

NUM_CELLS = BOARD_SIZE * BOARD_SIZE
FULL = (1 << NUM_CELLS) - 1


class TimeUp(Exception):
    pass


BITS = None


# store the cell indices for each bitmask
def build_bits_table():
    table = []
    for mask in range(1 << NUM_CELLS):
        cells = []
        for i in range(NUM_CELLS):
            if mask & (1 << i):
                cells.append(i)
        table.append(tuple(cells))
    return table


@register_agent("student_agent")
class StudentAgent(Agent):
    def __init__(self):
        super().__init__()
        self.name = "StudentAgent"
        self.calls = 0
        self.ready = False
        global BITS
        if BITS is None:
            BITS = build_bits_table()
        self.stats = {}

    # precompute lines that do not contain the obstacle
    def setup_tables(self, obstacle_mask):
        win_len = constants.WIN_LENGTH
        lines = []
        for line in LINES[win_len]:
            m = 0
            for (r, c) in line:
                m |= 1 << (r * BOARD_SIZE + c)
            if m & obstacle_mask == 0:
                lines.append(m)
        self.lines = lines
        self.lines_through = [[m for m in lines if m & (1 << i)] for i in range(NUM_CELLS)]
        self.line_w = [0] * (win_len + 1)
        for k in range(1, win_len):
            self.line_w[k] = LINE_W_BY_MISSING.get(win_len - k, 0)
        self.obstacle = obstacle_mask
        self.ready = True

    # bb[player][size] stores the positions of pieces
    def convert_board(self, board, reserves):
        bb = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
        obstacle = 0
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                bit = 1 << (r * BOARD_SIZE + c)
                for s in (SMALL, MEDIUM, LARGE):
                    v = int(board[r, c, s])
                    if v == PLAYER_1 or v == PLAYER_2:
                        bb[v][s] |= bit
                    elif v == OBSTACLE:
                        obstacle |= bit
        res = [[0, 0, 0], [int(x) for x in reserves[1]], [int(x) for x in reserves[2]]]
        return bb, res, obstacle

    # src = -1 means the piece comes from reserve
    def to_helper_move(self, m):
        src, dest, size = m
        if src < 0:
            src_cell = None
        else:
            src_cell = (src // BOARD_SIZE, src % BOARD_SIZE)
        dest_cell = (dest // BOARD_SIZE, dest % BOARD_SIZE)
        return Move(src_cell, dest_cell, size)

    # find visible pieces for both players
    def get_tops(self, player):
        bb = self.bb
        a, b = bb[player], bb[3 - player]
        large = a[2] | b[2]
        med_or_large = large | a[1] | b[1]
        my_top = a[2] | (a[1] & ~large) | (a[0] & ~med_or_large)
        opp_top = b[2] | (b[1] & ~large) | (b[0] & ~med_or_large)
        return my_top, opp_top

    # visible pieces by size
    def get_own_tops(self, player):
        a, b = self.bb[player], self.bb[3 - player]
        large = a[2] | b[2]
        med_or_large = large | a[1] | b[1]
        return (a[0] & ~med_or_large, a[1] & ~large, a[2])

    # valid destinations for each piece size
    def get_dest_masks(self):
        b1, b2 = self.bb[1], self.bb[2]
        large = b1[2] | b2[2]
        med_or_large = large | b1[1] | b2[1]
        anything = med_or_large | b1[0] | b2[0]
        free = FULL & ~self.obstacle
        return (free & ~anything, free & ~med_or_large, free & ~large)

    # generate reserve and board moves
    def get_moves(self, player):
        res = self.res[player]
        dests = self.get_dest_masks()
        moves = []
        for s in (SMALL, MEDIUM, LARGE):
            if res[s] > 0:
                for d in BITS[dests[s]]:
                    moves.append((-1, d, s))
        if constants.ALLOW_MOVES:
            tops = self.get_own_tops(player)
            for s in (SMALL, MEDIUM, LARGE):
                ds = BITS[dests[s]]
                for src in BITS[tops[s]]:
                    for d in ds:
                        moves.append((src, d, s))
        return moves

    # check if a legal move exists without generating all moves
    def has_move(self, player):
        res = self.res[player]
        dests = self.get_dest_masks()
        for s in (SMALL, MEDIUM, LARGE):
            if res[s] > 0 and dests[s]:
                return True
        if constants.ALLOW_MOVES:
            tops = self.get_own_tops(player)
            for s in (SMALL, MEDIUM, LARGE):
                if tops[s] and dests[s]:
                    return True
        return False

    # update the board without copying it
    def do_move(self, player, m):
        src, dest, s = m
        if src < 0:
            self.res[player][s] -= 1
        else:
            self.bb[player][s] &= ~(1 << src)
        self.bb[player][s] |= 1 << dest

    # restore the board after searching a move
    def undo_move(self, player, m):
        src, dest, s = m
        self.bb[player][s] &= ~(1 << dest)
        if src < 0:
            self.res[player][s] += 1
        else:
            self.bb[player][s] |= 1 << src

    # check opponent first in case moving a piece uncovers their line
    def winner_after(self, mover, m):
        src, dest, _ = m
        my_top, opp_top = self.get_tops(mover)
        if src >= 0:
            for ln in self.lines_through[src]:
                if opp_top & ln == ln:
                    return 3 - mover
            for ln in self.lines_through[src]:
                if my_top & ln == ln:
                    return mover
        for ln in self.lines_through[dest]:
            if my_top & ln == ln:
                return mover
        return 0

    # score lines based on how close they are to completion
    def evaluate(self, my_top, opp_top):
        line_w = self.line_w
        score = 0
        for ln in self.lines:
            a = (my_top & ln).bit_count()
            b = (opp_top & ln).bit_count()
            if b == 0:
                score += line_w[a]
            elif a == 0:
                score -= line_w[b]
        return score

    # prioritize potential wins, blocks and covers
    def ordered_moves(self, player):
        moves = self.get_moves(player)
        my_top, opp_top = self.get_tops(player)
        win_cells = 0
        block_cells = 0
        for ln in self.lines:
            miss = ln & ~my_top
            if miss.bit_count() == 1:
                win_cells |= miss
            miss = ln & ~opp_top
            if miss.bit_count() == 1:
                block_cells |= miss | (ln & opp_top)
        scored = []
        for m in moves:
            dest = m[1]
            bit = 1 << dest
            score = len(self.lines_through[dest])
            if bit & win_cells:
                score += ORDER_WIN
            if bit & block_cells:
                score += ORDER_BLOCK
            if bit & opp_top:
                score += ORDER_COVER
            scored.append((score, m))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [m for _, m in scored]

    # minimax with alpha-beta pruning
    def alphabeta(self, depth, alpha, beta, to_move, ply):
        self.nodes += 1
        if self.nodes % NODE_CHECK == 0 and time.perf_counter() > self.deadline:
            raise TimeUp

        maximizing = to_move == self.me
        other = 3 - to_move

        if depth <= 0:
            if not self.has_move(to_move):
                if constants.ALLOW_MOVES:
                    return -(WIN_SCORE - ply) if maximizing else (WIN_SCORE - ply)
                if not self.has_move(other):
                    return 0
            my_top, opp_top = self.get_tops(self.me)
            return self.evaluate(my_top, opp_top)

        best_move = None
        if maximizing:
            best = -WIN_SCORE * 2
        else:
            best = WIN_SCORE * 2

        for m in self.ordered_moves(to_move):
            self.do_move(to_move, m)
            try:
                w = self.winner_after(to_move, m)
                if w:
                    val = (WIN_SCORE - ply - 1) if w == self.me else -(WIN_SCORE - ply - 1)
                elif self.root_ply + ply + 1 >= MAX_PLIES:
                    val = 0
                else:
                    val = self.alphabeta(depth - 1, alpha, beta, other, ply + 1)
            finally:
                self.undo_move(to_move, m)

            if maximizing:
                if val > best:
                    best, best_move = val, m
                if best > alpha:
                    alpha = best
            else:
                if val < best:
                    best, best_move = val, m
                if best < beta:
                    beta = best
            if alpha >= beta:
                break

        if best_move is None:
            if constants.ALLOW_MOVES:
                return -(WIN_SCORE - ply) if maximizing else (WIN_SCORE - ply)
            if not self.get_moves(other) or self.root_ply + ply + 1 >= MAX_PLIES:
                return 0
            return self.alphabeta(depth - 1, alpha, beta, other, ply + 1)
        return best

    # iterative deepening until time runs out
    def find_best_move(self, start):
        me = self.me
        self.deadline = start + TIME_BUDGET
        self.nodes = 0
        moves = self.get_moves(me)

        best_move = moves[0]
        best_val = None
        depth_done = 0
        for depth in range(1, MAX_DEPTH + 1):
            try:
                val, mv = self.search_at_depth(moves, depth)
            except TimeUp:
                break
            best_move, best_val, depth_done = mv, val, depth

            # search previous best move first at next depth
            moves.remove(mv)
            moves.insert(0, mv)
            if abs(val) >= WIN_SCORE - 100:
                break
            if time.perf_counter() > self.deadline:
                break
        self.stats = {"depth": depth_done, "nodes": self.nodes, "value": best_val,
                      "fallback": depth_done == 0,
                      "elapsed": time.perf_counter() - start}
        return best_move

    # search root moves at a given depth
    def search_at_depth(self, moves, depth):
        me = self.me
        alpha, beta = -WIN_SCORE * 2, WIN_SCORE * 2
        best_val, best_move = -WIN_SCORE * 2, moves[0]
        for m in moves:
            self.do_move(me, m)
            try:
                w = self.winner_after(me, m)
                if w:
                    val = WIN_SCORE - 1 if w == me else -(WIN_SCORE - 1)
                elif self.root_ply + 1 >= MAX_PLIES:
                    val = 0
                else:
                    val = self.alphabeta(depth - 1, alpha, beta, 3 - me, 1)
            finally:
                self.undo_move(me, m)
            if val > best_val:
                best_val, best_move = val, m
            if best_val > alpha:
                alpha = best_val
        return best_val, best_move

    def step(self, board, reserves, player, opponent):
        start = time.perf_counter()
        self.root_ply = 2 * self.calls + player - 1
        self.calls += 1
        bb, res, obstacle = self.convert_board(board, reserves)
        # set up line masks on the first turn
        if not self.ready:
            self.setup_tables(obstacle)
        self.bb, self.res, self.me = bb, res, player
        best = self.find_best_move(start)
        move = self.to_helper_move(best)
        if check_move_validity(board, reserves, player, move):
            return move
        return get_valid_moves(board, reserves, player)[0]

