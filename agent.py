"""
agent.py -- AI Chessathon entry.

Search:    negamax alpha-beta, iterative deepening, quiescence search,
           transposition table, null-move pruning, late move reductions
Eval:      material + piece-square tables (king table tapered by game phase)
Ordering:  hash move, MVV-LVA captures, promotions, killers, history

Public API:
    get_move(fen: str, time_left_ms: int) -> str      # UCI, e.g. "e2e4"

Single file, stdlib + python-chess.
"""

import math
import sys
import time
import chess

# One compact line per move on stderr. The rules point fd 1 at stderr before
# importing the agent and keep the output in the per-team log, so this is safe.
# Set False to silence it.
DEBUG_LOG = True

# ===========================================================================
# 1. Constants
# ===========================================================================

INF = 1 << 20
MATE = 100_000                  # score for "I am mated right now"
MATE_THRESHOLD = MATE - 1000    # any |score| above this is a forced mate
MAX_PLY = 96                    # absolute recursion guard
QS_MAX_DEPTH = 8                # cap on quiescence recursion depth
MAX_EXTENSIONS = 4              # cap on check extensions along one line
HISTORY_CAP = 700_000           # keep history scores below the killer band

# Transposition table. Fixed-size bucket array so memory is bounded regardless
# of how long the game runs; the process serves one game and the table is kept
# across moves, so work done on move 20 still helps on move 21.
TT_BITS = 19
TT_SIZE = 1 << TT_BITS
TT_MASK = TT_SIZE - 1
TT_EXACT, TT_LOWER, TT_UPPER = 0, 1, 2

NMP_MIN_DEPTH = 3               # shallowest depth that tries a null move
LMR_MIN_DEPTH = 3               # shallowest depth that reduces late moves
LMR_MIN_MOVE = 4                # how many moves to search at full depth first

# Positional evaluation weights, middlegame and endgame. Passed pawns are
# indexed by the rank the pawn stands on, from its own side's point of view.
PASSED_MG = (0, 5, 10, 20, 35, 60, 100, 0)
PASSED_EG = (0, 10, 20, 40, 70, 120, 200, 0)
DOUBLED_MG, DOUBLED_EG = -10, -20
ISOLATED_MG, ISOLATED_EG = -14, -18
BISHOP_PAIR_MG, BISHOP_PAIR_EG = 30, 50
ROOK_OPEN_MG, ROOK_OPEN_EG = 25, 12
ROOK_SEMI_MG, ROOK_SEMI_EG = 12, 6
MOBILITY_N = 3                  # centipawns per reachable square
MOBILITY_B = 3

# Reverse futility / static null move: if the static score is far enough above
# beta that even giving up material would not drop below it, stop.
RFP_MAX_DEPTH = 6
RFP_MARGIN = 110

# Futility at frontier nodes: quiet moves cannot rescue a position this far
# below alpha at depth 1 or 2.
FUTILITY_MARGIN = (0, 200, 350)

# Late move pruning: how many quiet moves to try before giving up at low depth.
LMP_MAX_DEPTH = 4
LMP_COUNT = (0, 6, 10, 16, 24)

IIR_MIN_DEPTH = 4               # reduce a node with no hash move by one ply

TEMPO = 10                      # small bonus for having the move
ROOK_7TH_MG, ROOK_7TH_EG = 25, 16
OUTPOST_N_MG, OUTPOST_N_EG = 26, 14
PROTECTED_PASSER = 18           # passer defended by one of its own pawns
PASSER_KING_DIST = 5            # per square of king proximity, endgame only
KING_SHIELD_MISSING = -12       # per missing pawn directly in front of the king
KING_FILE_HALF_OPEN = -20       # no friendly pawn on a file beside the king
KING_FILE_OPEN = -32            # no pawn of either colour on it

# Pawn structure is expensive and depends only on the two pawn bitboards, so
# it is cached. Positions repeat their pawn skeleton for many plies at a time.
PAWN_TT_BITS = 16
PAWN_TT_MASK = (1 << PAWN_TT_BITS) - 1

# Logarithmic late-move reduction table, indexed [depth][move number].
_LMR = [[0] * 64 for _ in range(64)]
for _d in range(1, 64):
    for _mn in range(1, 64):
        _LMR[_d][_mn] = int(0.75 + math.log(_d) * math.log(_mn) / 2.25)

# Standard piece values, indexed by chess.PAWN(1) .. chess.KING(6).
# The king is 0 because both sides always have exactly one.
PIECE_VALUES = (0, 100, 320, 330, 500, 900, 0)

# Game-phase weights, same indexing. Full opening material sums to 24.
_PHASE_WEIGHT = (0, 0, 1, 1, 2, 4, 0)
_PHASE_MAX = 24

# ===========================================================================
# 2. Piece-square tables
#
# Written from White's point of view, reading like a printed board:
# index 0 is a8 (top-left), index 63 is h1 (bottom-right). The build step
# below converts them to python-chess square indices (0 = a1) and produces
# a mirrored copy for Black.
# ===========================================================================

_PST_PAWN = (
      0,   0,   0,   0,   0,   0,   0,   0,
     50,  50,  50,  50,  50,  50,  50,  50,
     10,  10,  20,  30,  30,  20,  10,  10,
      5,   5,  10,  25,  25,  10,   5,   5,
      0,   0,   0,  20,  20,   0,   0,   0,
      5,  -5, -10,   0,   0, -10,  -5,   5,
      5,  10,  10, -20, -20,  10,  10,   5,
      0,   0,   0,   0,   0,   0,   0,   0,
)

_PST_KNIGHT = (
    -50, -40, -30, -30, -30, -30, -40, -50,
    -40, -20,   0,   0,   0,   0, -20, -40,
    -30,   0,  10,  15,  15,  10,   0, -30,
    -30,   5,  15,  20,  20,  15,   5, -30,
    -30,   0,  15,  20,  20,  15,   0, -30,
    -30,   5,  10,  15,  15,  10,   5, -30,
    -40, -20,   0,   5,   5,   0, -20, -40,
    -50, -40, -30, -30, -30, -30, -40, -50,
)

_PST_BISHOP = (
    -20, -10, -10, -10, -10, -10, -10, -20,
    -10,   0,   0,   0,   0,   0,   0, -10,
    -10,   0,   5,  10,  10,   5,   0, -10,
    -10,   5,   5,  10,  10,   5,   5, -10,
    -10,   0,  10,  10,  10,  10,   0, -10,
    -10,  10,  10,  10,  10,  10,  10, -10,
    -10,   5,   0,   0,   0,   0,   5, -10,
    -20, -10, -10, -10, -10, -10, -10, -20,
)

_PST_ROOK = (
      0,   0,   0,   0,   0,   0,   0,   0,
      5,  10,  10,  10,  10,  10,  10,   5,
     -5,   0,   0,   0,   0,   0,   0,  -5,
     -5,   0,   0,   0,   0,   0,   0,  -5,
     -5,   0,   0,   0,   0,   0,   0,  -5,
     -5,   0,   0,   0,   0,   0,   0,  -5,
     -5,   0,   0,   0,   0,   0,   0,  -5,
      0,   0,   0,   5,   5,   0,   0,   0,
)

_PST_QUEEN = (
    -20, -10, -10,  -5,  -5, -10, -10, -20,
    -10,   0,   0,   0,   0,   0,   0, -10,
    -10,   0,   5,   5,   5,   5,   0, -10,
     -5,   0,   5,   5,   5,   5,   0,  -5,
      0,   0,   5,   5,   5,   5,   0,  -5,
    -10,   5,   5,   5,   5,   5,   0, -10,
    -10,   0,   5,   0,   0,   0,   0, -10,
    -20, -10, -10,  -5,  -5, -10, -10, -20,
)

# Middlegame king: stay tucked behind pawns, castled.
_PST_KING_MG = (
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -20, -30, -30, -40, -40, -30, -30, -20,
    -10, -20, -20, -20, -20, -20, -20, -10,
     20,  20,   0,   0,   0,   0,  20,  20,
     20,  30,  10,   0,   0,  10,  30,  20,
)

# Endgame king: walk to the centre. Without this the engine cannot
# convert simple won endings.
_PST_KING_EG = (
    -50, -40, -30, -20, -20, -30, -40, -50,
    -30, -20, -10,   0,   0, -10, -20, -30,
    -30, -10,  20,  30,  30,  20, -10, -30,
    -30, -10,  30,  40,  40,  30, -10, -30,
    -30, -10,  30,  40,  40,  30, -10, -30,
    -30, -10,  20,  30,  30,  20, -10, -30,
    -30, -30,   0,   0,   0,   0, -30, -30,
    -50, -30, -30, -30, -30, -30, -30, -50,
)


def _build_tables(raw, base):
    """Convert a printed-board table into White and Black lookup lists.

    python-chess numbers a1 = 0 and h8 = 63, so the printed index for a
    White piece standing on `sq` is `sq ^ 56` (that XOR flips the rank and
    leaves the file alone). Black's table is the vertical mirror, which is
    just the raw table indexed directly. `base` folds the material value
    into the same list so evaluation is one array read per piece.
    """
    white = [base + raw[sq ^ 56] for sq in range(64)]
    black = [base + raw[sq] for sq in range(64)]
    return white, black


_W_TAB = [None] * 7     # indexed by piece type; material + PST, White
_B_TAB = [None] * 7     # same for Black

for _pt, _raw in (
    (chess.PAWN, _PST_PAWN),
    (chess.KNIGHT, _PST_KNIGHT),
    (chess.BISHOP, _PST_BISHOP),
    (chess.ROOK, _PST_ROOK),
    (chess.QUEEN, _PST_QUEEN),
):
    _W_TAB[_pt], _B_TAB[_pt] = _build_tables(_raw, PIECE_VALUES[_pt])

# File masks and passed-pawn front spans, built once at import.
_FILE_BB = list(chess.BB_FILES)
_ADJ_FILE_BB = [((_FILE_BB[f - 1] if f > 0 else 0) |
                 (_FILE_BB[f + 1] if f < 7 else 0)) for f in range(8)]

_FRONT_SPAN_W = [0] * 64        # own + adjacent files, strictly ahead (White)
_FRONT_SPAN_B = [0] * 64
for _sq in range(64):
    _f = _sq & 7
    _r = _sq >> 3
    _files = _FILE_BB[_f] | _ADJ_FILE_BB[_f]
    _aw = 0
    for _rr in range(_r + 1, 8):
        _aw |= chess.BB_RANKS[_rr]
    _ab = 0
    for _rr in range(0, _r):
        _ab |= chess.BB_RANKS[_rr]
    _FRONT_SPAN_W[_sq] = _files & _aw
    _FRONT_SPAN_B[_sq] = _files & _ab

# Adjacent files ahead of a square: where an enemy pawn could come from to
# challenge a piece standing there. Used for outposts.
_ATTACK_SPAN_W = [0] * 64
_ATTACK_SPAN_B = [0] * 64
# Squares a friendly pawn would have to stand on to defend this square.
_PAWN_GUARD_W = [0] * 64
_PAWN_GUARD_B = [0] * 64
# The three files around the king, on the two ranks in front of it.
_KING_SHIELD_W = [0] * 64
_KING_SHIELD_B = [0] * 64
for _sq in range(64):
    _f = _sq & 7
    _r = _sq >> 3
    _adj = _ADJ_FILE_BB[_f]
    _aw = 0
    for _rr in range(_r + 1, 8):
        _aw |= chess.BB_RANKS[_rr]
    _ab = 0
    for _rr in range(0, _r):
        _ab |= chess.BB_RANKS[_rr]
    _ATTACK_SPAN_W[_sq] = _adj & _aw
    _ATTACK_SPAN_B[_sq] = _adj & _ab
    _g = 0
    if _r > 0:
        if _f > 0:
            _g |= chess.BB_SQUARES[_sq - 9]
        if _f < 7:
            _g |= chess.BB_SQUARES[_sq - 7]
    _PAWN_GUARD_W[_sq] = _g
    _g = 0
    if _r < 7:
        if _f > 0:
            _g |= chess.BB_SQUARES[_sq + 7]
        if _f < 7:
            _g |= chess.BB_SQUARES[_sq + 9]
    _PAWN_GUARD_B[_sq] = _g
    _band = _FILE_BB[_f] | _adj
    _sh = 0
    for _rr in (_r + 1, _r + 2):
        if _rr < 8:
            _sh |= chess.BB_RANKS[_rr]
    _KING_SHIELD_W[_sq] = _band & _sh
    _sh = 0
    for _rr in (_r - 1, _r - 2):
        if _rr >= 0:
            _sh |= chess.BB_RANKS[_rr]
    _KING_SHIELD_B[_sq] = _band & _sh

_KING_MG_W, _KING_MG_B = _build_tables(_PST_KING_MG, 0)
_KING_EG_W, _KING_EG_B = _build_tables(_PST_KING_EG, 0)


# ===========================================================================
# 3. Evaluation
# ===========================================================================

class _Timeout(Exception):
    """Raised deep in the search when the clock runs out."""


# Search state. Reset at the top of every get_move call.
_deadline = 0.0
_nodes = 0
_killers = [[None, None] for _ in range(MAX_PLY + QS_MAX_DEPTH + 8)]
# History heuristic: how often a quiet from-square/to-square pair has caused a
# beta cutoff, weighted by the depth at which it did. Used to order quiet moves
# that are not killers.
_history = [[0] * 64 for _ in range(64)]
_root_best = None

# Positions seen in the actual game, as counts keyed by _position_key. Holds
# both the positions handed to get_move and the ones our own chosen move
# produces, which together are every position from our first move onward.
_seen = {}
_last_fullmove = -1

# Each slot holds (key, depth, flag, score, move) or None.
_tt = [None] * TT_SIZE
_eval_stack = [-INF] * (MAX_PLY + 8)
_pawn_tt = [None] * (1 << PAWN_TT_BITS)
_SEE_GAIN = [0] * 32          # scratch for _see, reused to avoid allocation


def _position_key(board):
    """Cheap repetition key. Black's occupancy is implied by the piece
    bitboards and White's, so it is left out."""
    return (board.pawns, board.knights, board.bishops, board.rooks,
            board.queens, board.kings, board.occupied_co[chess.WHITE],
            board.castling_rights, board.ep_square, board.turn)
_depth_reached = 0


def _pawn_structure(wp, bp):
    """Pawn-only evaluation: table values, passed, doubled and isolated pawns.

    Returns (pst, mg, eg, white_passers, black_passers). Keyed on the two pawn
    bitboards alone, so the result is reusable for every position sharing the
    same pawn skeleton, which in practice is most of a search tree.
    """
    idx = hash((wp, bp)) & PAWN_TT_MASK
    e = _pawn_tt[idx]
    if e is not None and e[0] == wp and e[1] == bp:
        return e[2], e[3], e[4], e[5], e[6]

    pst = 0
    mg = 0
    eg = 0
    w_pass = 0
    b_pass = 0

    wt = _W_TAB[chess.PAWN]
    w = wp
    while w:
        lsb = w & -w
        sq = lsb.bit_length() - 1
        w ^= lsb
        pst += wt[sq]
        f = sq & 7
        if not (bp & _FRONT_SPAN_W[sq]):
            r = sq >> 3
            mg += PASSED_MG[r]
            eg += PASSED_EG[r]
            w_pass |= lsb
            if wp & _PAWN_GUARD_W[sq]:
                mg += PROTECTED_PASSER
                eg += PROTECTED_PASSER
        if not (wp & _ADJ_FILE_BB[f]):
            mg += ISOLATED_MG
            eg += ISOLATED_EG
        if wp & _FILE_BB[f] & ~lsb:
            mg += DOUBLED_MG
            eg += DOUBLED_EG

    bt = _B_TAB[chess.PAWN]
    b = bp
    while b:
        lsb = b & -b
        sq = lsb.bit_length() - 1
        b ^= lsb
        pst -= bt[sq]
        f = sq & 7
        if not (wp & _FRONT_SPAN_B[sq]):
            r = 7 - (sq >> 3)
            mg -= PASSED_MG[r]
            eg -= PASSED_EG[r]
            b_pass |= lsb
            if bp & _PAWN_GUARD_B[sq]:
                mg -= PROTECTED_PASSER
                eg -= PROTECTED_PASSER
        if not (bp & _ADJ_FILE_BB[f]):
            mg -= ISOLATED_MG
            eg -= ISOLATED_EG
        if bp & _FILE_BB[f] & ~lsb:
            mg -= DOUBLED_MG
            eg -= DOUBLED_EG

    _pawn_tt[idx] = (wp, bp, pst, mg, eg, w_pass, b_pass)
    return pst, mg, eg, w_pass, b_pass


def _king_safety(king_sq, own_pawns, enemy_pawns, shield_tab):
    """Middlegame-only danger score for one king: missing shield pawns and
    open or half-open files beside it."""
    s = (chess.popcount(own_pawns & shield_tab[king_sq]) - 3) * -KING_SHIELD_MISSING
    f = king_sq & 7
    lo = f - 1 if f > 0 else 0
    hi = f + 1 if f < 7 else 7
    for ff in range(lo, hi + 1):
        fbb = _FILE_BB[ff]
        if not (own_pawns & fbb):
            s += KING_FILE_HALF_OPEN if (enemy_pawns & fbb) else KING_FILE_OPEN
    return s


def evaluate(board):
    """Static score in centipawns, from the side-to-move's point of view.

    Material and piece-square tables, plus pawn structure, the bishop pair,
    rook placement and minor-piece mobility. The positional terms are held in
    separate middlegame and endgame accumulators and blended by game phase,
    because a passed pawn matters far more with the queens off than on.
    """
    occ_w = board.occupied_co[chess.WHITE]
    occ_b = board.occupied_co[chess.BLACK]
    occupied = board.occupied
    pawns = board.pawns
    wp = pawns & occ_w
    bp = pawns & occ_b

    score = 0          # material + PST, phase independent
    mg = 0             # positional terms, middlegame weighting
    eg = 0             # positional terms, endgame weighting
    phase = 0

    # ---- pawns: cached structure evaluation ---------------------------
    ppst, pmg, peg, w_pass, b_pass = _pawn_structure(wp, bp)
    score += ppst
    mg += pmg
    eg += peg

    # ---- knights and bishops: PST, mobility, bishop pair ---------------
    attacks_mask = board.attacks_mask
    for pt, coeff in ((chess.KNIGHT, MOBILITY_N), (chess.BISHOP, MOBILITY_B)):
        bb = board.knights if pt == chess.KNIGHT else board.bishops
        if not bb:
            continue
        wtab = _W_TAB[pt]
        btab = _B_TAB[pt]
        w = bb & occ_w
        while w:
            lsb = w & -w
            sq = lsb.bit_length() - 1
            w ^= lsb
            score += wtab[sq]
            # Squares the piece can actually reach. A piece with none of them
            # is close to worthless however good its table square looks.
            m = chess.popcount(attacks_mask(sq) & ~occ_w) * coeff
            mg += m
            eg += m
            # A knight a pawn defends and no enemy pawn can ever evict.
            if (pt == chess.KNIGHT and (sq >> 3) >= 3
                    and (wp & _PAWN_GUARD_W[sq]) and not (bp & _ATTACK_SPAN_W[sq])):
                mg += OUTPOST_N_MG
                eg += OUTPOST_N_EG
        b = bb & occ_b
        while b:
            lsb = b & -b
            sq = lsb.bit_length() - 1
            b ^= lsb
            score -= btab[sq]
            m = chess.popcount(attacks_mask(sq) & ~occ_b) * coeff
            mg -= m
            eg -= m
            if (pt == chess.KNIGHT and (sq >> 3) <= 4
                    and (bp & _PAWN_GUARD_B[sq]) and not (wp & _ATTACK_SPAN_B[sq])):
                mg -= OUTPOST_N_MG
                eg -= OUTPOST_N_EG
        phase += _PHASE_WEIGHT[pt] * chess.popcount(bb)

    if chess.popcount(board.bishops & occ_w) > 1:
        mg += BISHOP_PAIR_MG
        eg += BISHOP_PAIR_EG
    if chess.popcount(board.bishops & occ_b) > 1:
        mg -= BISHOP_PAIR_MG
        eg -= BISHOP_PAIR_EG

    # ---- rooks: PST, open and semi-open files --------------------------
    rooks = board.rooks
    if rooks:
        wtab = _W_TAB[chess.ROOK]
        btab = _B_TAB[chess.ROOK]
        w = rooks & occ_w
        while w:
            lsb = w & -w
            sq = lsb.bit_length() - 1
            w ^= lsb
            score += wtab[sq]
            if (sq >> 3) == 6 and (bp & chess.BB_RANK_7 or board.kings & occ_b & chess.BB_RANK_8):
                mg += ROOK_7TH_MG
                eg += ROOK_7TH_EG
            fbb = _FILE_BB[sq & 7]
            if not (wp & fbb):
                if bp & fbb:
                    mg += ROOK_SEMI_MG
                    eg += ROOK_SEMI_EG
                else:
                    mg += ROOK_OPEN_MG
                    eg += ROOK_OPEN_EG
        b = rooks & occ_b
        while b:
            lsb = b & -b
            sq = lsb.bit_length() - 1
            b ^= lsb
            score -= btab[sq]
            if (sq >> 3) == 1 and (wp & chess.BB_RANK_2 or board.kings & occ_w & chess.BB_RANK_1):
                mg -= ROOK_7TH_MG
                eg -= ROOK_7TH_EG
            fbb = _FILE_BB[sq & 7]
            if not (bp & fbb):
                if wp & fbb:
                    mg -= ROOK_SEMI_MG
                    eg -= ROOK_SEMI_EG
                else:
                    mg -= ROOK_OPEN_MG
                    eg -= ROOK_OPEN_EG
        phase += _PHASE_WEIGHT[chess.ROOK] * chess.popcount(rooks)

    # ---- queens: PST only ----------------------------------------------
    queens = board.queens
    if queens:
        wtab = _W_TAB[chess.QUEEN]
        btab = _B_TAB[chess.QUEEN]
        w = queens & occ_w
        while w:
            lsb = w & -w
            score += wtab[lsb.bit_length() - 1]
            w ^= lsb
        b = queens & occ_b
        while b:
            lsb = b & -b
            score -= btab[lsb.bit_length() - 1]
            b ^= lsb
        phase += _PHASE_WEIGHT[chess.QUEEN] * chess.popcount(queens)

    # ---- blend the positional terms and place the kings ----------------
    if phase > _PHASE_MAX:
        phase = _PHASE_MAX
    egw = _PHASE_MAX - phase

    score += (mg * phase + eg * egw) // _PHASE_MAX

    wk = board.king(chess.WHITE)
    bk = board.king(chess.BLACK)

    # Passed pawns care about where the kings are, but only once the pieces
    # that would punish a king walk are gone.
    if egw and (w_pass or b_pass):
        pk = 0
        if bk is not None and wk is not None:
            p = w_pass
            while p:
                lsb = p & -p
                sq = lsb.bit_length() - 1
                p ^= lsb
                pk += (chess.square_distance(bk, sq)
                       - chess.square_distance(wk, sq)) * PASSER_KING_DIST
            p = b_pass
            while p:
                lsb = p & -p
                sq = lsb.bit_length() - 1
                p ^= lsb
                pk -= (chess.square_distance(wk, sq)
                       - chess.square_distance(bk, sq)) * PASSER_KING_DIST
        score += pk * egw // _PHASE_MAX

    if wk is not None:
        ks = _KING_MG_W[wk] + _king_safety(wk, wp, bp, _KING_SHIELD_W)
        score += (ks * phase + _KING_EG_W[wk] * egw) // _PHASE_MAX
    if bk is not None:
        ks = _KING_MG_B[bk] + _king_safety(bk, bp, wp, _KING_SHIELD_B)
        score -= (ks * phase + _KING_EG_B[bk] * egw) // _PHASE_MAX

    score += TEMPO if board.turn == chess.WHITE else -TEMPO

    return score if board.turn == chess.WHITE else -score


# ===========================================================================
# 4. Move ordering
#
# Good ordering is where most of the alpha-beta speedup comes from. Priority:
#   1. the best move from the previous iteration (root only)
#   2. captures, sorted by MVV-LVA
#   3. promotions
#   4. killer moves (quiet moves that caused a cutoff at this ply before)
#   5. everything else
# ===========================================================================

def _order_moves(board, moves, ply, pv_move=None, see_split=False):
    """Return `moves` sorted best-first."""
    if len(moves) < 2:
        return list(moves)

    if ply < len(_killers):
        k1, k2 = _killers[ply]
    else:
        k1 = k2 = None

    piece_type_at = board.piece_type_at
    ep_square = board.ep_square
    # Squares holding an enemy piece. Testing a move against this bitboard is
    # one integer AND, versus two piece_type_at calls, and most moves in a
    # typical position are quiet, so this is the common path.
    theirs = board.occupied_co[not board.turn]
    bb_sq = chess.BB_SQUARES
    scored = []

    for i, m in enumerate(moves):
        to_sq = m.to_square

        if m == pv_move:
            s = 2_000_000
        elif bb_sq[to_sq] & theirs:
            # MVV-LVA: grab the fattest victim with the cheapest attacker.
            vic = piece_type_at(to_sq)
            att = piece_type_at(m.from_square)
            s = 1_000_000 + PIECE_VALUES[vic] * 16 - att
            # A capture that loses material on the exchange belongs behind the
            # quiet moves, not in front of them. Only worth simulating when the
            # attacker is the dearer piece.
            if see_split and PIECE_VALUES[att] > PIECE_VALUES[vic] and _see(board, m) < 0:
                s -= 2_000_000
        elif to_sq == ep_square and piece_type_at(m.from_square) == chess.PAWN:
            # En passant: destination is empty but a pawn is taken.
            s = 1_000_000 + PIECE_VALUES[chess.PAWN] * 16 - chess.PAWN
        elif m.promotion:
            s = 900_000 + PIECE_VALUES[m.promotion]
        elif m == k1:
            s = 800_000
        elif m == k2:
            s = 790_000
        else:
            s = _history[m.from_square][to_sq]
            if s > HISTORY_CAP:
                s = HISTORY_CAP

        # -i keeps the generator's original order for equal scores and stops
        # the sort from ever trying to compare two Move objects.
        scored.append((s, -i, m))

    scored.sort(reverse=True)
    return [t[2] for t in scored]


def _tactical_moves(board):
    """Captures (including en passant and capture-promotions) plus quiet
    promotions. This is the move set quiescence search looks at."""
    moves = list(board.generate_legal_captures())

    pawns = board.pawns & board.occupied_co[board.turn]
    last_rank = chess.BB_RANK_7 if board.turn == chess.WHITE else chess.BB_RANK_2
    from_mask = pawns & last_rank
    if from_mask:
        empty = chess.BB_ALL & ~board.occupied
        moves.extend(board.generate_legal_moves(from_mask, empty))

    return moves


# ===========================================================================
# 5. Quiescence search
#
# Called at the leaves of the main search. It keeps playing captures until
# the position is quiet, so the engine never evaluates a position in the
# middle of a trade and thinks it is up a queen.
# ===========================================================================

def _see(board, move):
    """Static exchange evaluation for a capture: the material the side to move
    ends up ahead if both sides keep recapturing on the target square with
    their cheapest available attacker.

    X-ray attackers behind a moved piece are not re-scanned, so the result can
    understate a battery. That only ever makes it more pessimistic, and it is
    used to reject clearly losing captures, so a missed x-ray costs nothing.
    """
    to_sq = move.to_square
    victim = board.piece_type_at(to_sq)
    if victim is None:
        if to_sq == board.ep_square and board.piece_type_at(move.from_square) == chess.PAWN:
            victim = chess.PAWN
        else:
            return 0                       # not a capture

    gain = _SEE_GAIN
    gain[0] = PIECE_VALUES[victim]
    attacker = board.piece_type_at(move.from_square)
    if move.promotion:
        gain[0] += PIECE_VALUES[move.promotion] - PIECE_VALUES[chess.PAWN]
        attacker = move.promotion

    piece_bbs = (board.pawns, board.knights, board.bishops,
                 board.rooks, board.queens, board.kings)
    used = chess.BB_SQUARES[move.from_square]
    side = not board.turn
    attackers_mask = board.attackers_mask
    d = 0

    while True:
        d += 1
        atk = attackers_mask(side, to_sq) & ~used
        if not atk:
            break
        # Cheapest attacker still available.
        lva_sq = -1
        for pt in range(6):
            bb = atk & piece_bbs[pt]
            if bb:
                lva_sq = (bb & -bb).bit_length() - 1
                lva_pt = pt + 1
                break
        if lva_sq < 0:
            break
        gain[d] = PIECE_VALUES[attacker] - gain[d - 1]
        if -gain[d - 1] > gain[d] and gain[d] < 0:
            break                          # already refuted, stop early
        used |= chess.BB_SQUARES[lva_sq]
        attacker = lva_pt
        side = not side
        if d >= 30:
            break

    while d > 1:
        d -= 1
        gain[d - 1] = -max(-gain[d - 1], gain[d])
    return gain[0]


def _quiescence(board, alpha, beta, ply, qdepth):
    global _nodes

    _nodes += 1
    if not (_nodes & 1023) and time.perf_counter() >= _deadline:
        raise _Timeout

    if qdepth <= 0 or ply >= MAX_PLY:
        return evaluate(board)

    # When in check there is nothing quiet about the position, so search all
    # legal replies rather than just captures.
    if board.is_check():
        moves = list(board.legal_moves)
        if not moves:
            return -MATE + ply                       # checkmate
        best = -INF
        for m in _order_moves(board, moves, ply):
            board.push(m)
            try:
                s = -_quiescence(board, -beta, -alpha, ply + 1, qdepth - 1)
            finally:
                board.pop()
            if s > best:
                best = s
                if s > alpha:
                    alpha = s
                    if alpha >= beta:
                        break
        return best

    # Stand pat: we are allowed to stop capturing, so the static score is a
    # lower bound on what we can get.
    stand_pat = evaluate(board)
    if stand_pat >= beta:
        return stand_pat
    if stand_pat > alpha:
        alpha = stand_pat

    moves = _tactical_moves(board)
    if not moves:
        return stand_pat

    piece_type_at = board.piece_type_at
    for m in _order_moves(board, moves, ply):
        # Delta pruning: if winning the piece outright still leaves us far
        # below alpha, the capture cannot save the position.
        victim = piece_type_at(m.to_square)
        gain = PIECE_VALUES[victim] if victim is not None else PIECE_VALUES[chess.PAWN]
        if m.promotion:
            gain += PIECE_VALUES[m.promotion] - PIECE_VALUES[chess.PAWN]
        if stand_pat + gain + 150 < alpha:
            continue

        # Reject captures that lose material outright. Only worth checking
        # when the attacker is worth more than what it takes -- a pawn taking
        # a queen never needs the exchange simulated.
        if victim is not None and not m.promotion:
            att = piece_type_at(m.from_square)
            if PIECE_VALUES[att] > PIECE_VALUES[victim] and _see(board, m) < 0:
                continue

        board.push(m)
        try:
            s = -_quiescence(board, -beta, -alpha, ply + 1, qdepth - 1)
        finally:
            board.pop()

        if s > alpha:
            alpha = s
            if alpha >= beta:
                return alpha

    return alpha


# ===========================================================================
# 6. Main search: negamax with alpha-beta
# ===========================================================================

def _negamax(board, depth, alpha, beta, ply, extensions=0, after_null=False):
    global _nodes

    _nodes += 1
    if not (_nodes & 1023) and time.perf_counter() >= _deadline:
        raise _Timeout

    # Draw detection. Only below the root -- at the root we must return a move.
    # Skipped straight after a null move, where the position is not one that
    # can actually occur.
    if ply > 0 and not after_null:
        if board.halfmove_clock >= 100:
            return 0
        if board.halfmove_clock >= 4:
            # Repetition inside the search tree.
            if board.is_repetition(2):
                return 0
            # Repetition of a position already played in the real game. The
            # referee claims these, so reaching one is a draw whether we like
            # it or not. Guarded by the halfmove clock because a position from
            # before the last capture or pawn move is unreachable anyway.
            if _seen and _position_key(board) in _seen:
                return 0
        if chess.popcount(board.occupied) <= 4 and board.is_insufficient_material():
            return 0

    is_pv = beta - alpha > 1

    if ply >= MAX_PLY:
        return evaluate(board)

    # Check extension: searching one ply deeper when in check costs almost
    # nothing (few legal replies) and avoids stopping inside a forcing line.
    # Capped per line, otherwise a long forcing sequence can extend far enough
    # to swallow the entire time budget on one branch.
    in_check = board.is_check()
    if in_check and extensions < MAX_EXTENSIONS:
        depth += 1
        extensions += 1

    if depth <= 0:
        return _quiescence(board, alpha, beta, ply, QS_MAX_DEPTH)

    # ---- transposition table probe -------------------------------------
    # The stored move is worth having even when the stored score is too
    # shallow to use, because trying it first is what makes the rest of the
    # search cheap.
    key = _position_key(board)
    idx = hash(key) & TT_MASK
    entry = _tt[idx]
    tt_move = None
    tt_eval = None
    if entry is not None and entry[0] == key:
        tt_move = entry[4]
        tt_eval = entry[5]
        if entry[1] >= depth:
            ts = entry[3]
            # Mate scores are stored relative to the node they were found at,
            # so they have to be re-based onto the current ply.
            if ts > MATE_THRESHOLD:
                ts -= ply
            elif ts < -MATE_THRESHOLD:
                ts += ply
            tf = entry[2]
            if tf == TT_EXACT:
                return ts
            if tf == TT_LOWER:
                if ts >= beta:
                    return ts
            elif ts <= alpha:
                return ts

    # ---- static evaluation, cached on the hash entry ---------------------
    # Needed by reverse futility, frontier futility and the improving flag.
    # Reusing the stored value avoids paying for evaluate() twice.
    if in_check:
        static = -INF
        improving = False
    else:
        static = evaluate(board) if tt_eval is None else tt_eval
        _eval_stack[ply] = static
        # Is our position better than it was two plies ago? If so we can
        # afford to prune harder, because the trend is in our favour.
        improving = ply >= 2 and _eval_stack[ply - 2] != -INF and static > _eval_stack[ply - 2]

    # ---- reverse futility pruning ---------------------------------------
    if (not is_pv and not in_check and depth <= RFP_MAX_DEPTH
            and beta < MATE_THRESHOLD and static - RFP_MARGIN * depth >= beta):
        return static

    # ---- null move pruning ----------------------------------------------
    # Give the opponent a free move. If the position is still good enough to
    # beat beta after that, it is good enough to stop searching. Disabled when
    # in check (a null would be illegal) and when the side to move has only
    # pawns, which is where zugzwang makes the assumption false.
    if (not after_null and not in_check and depth >= NMP_MIN_DEPTH
            and beta < MATE_THRESHOLD
            and (board.occupied_co[board.turn] & ~(board.pawns | board.kings))):
        r = 3 if depth >= 6 else 2
        board.push(chess.Move.null())
        try:
            ns = -_negamax(board, depth - 1 - r, -beta, -beta + 1,
                           ply + 1, extensions, True)
        finally:
            board.pop()
        if ns >= beta:
            # Never return a mate score that only the null search believes in.
            return beta if ns > MATE_THRESHOLD else ns

    # ---- internal iterative reduction -----------------------------------
    # No hash move means this node has never been searched properly, so the
    # move ordering here is guesswork. Spend one ply less on it.
    if tt_move is None and depth >= IIR_MIN_DEPTH:
        depth -= 1

    moves = list(board.legal_moves)
    if not moves:
        # Mate scores are offset by ply so the engine prefers the fastest mate
        # and the most drawn-out defence.
        return -MATE + ply if in_check else 0

    alpha_orig = alpha
    best = -INF
    best_move = None
    searched = 0
    theirs = board.occupied_co[not board.turn]
    bb_sq = chess.BB_SQUARES
    k1, k2 = _killers[ply] if ply < len(_killers) else (None, None)

    for m in _order_moves(board, moves, ply, tt_move, True):
        # Late move reductions: once the well-ordered moves have been tried,
        # the rest are unlikely to be best, so search them shallower and only
        # pay full depth if one surprises us. Captures, promotions, killers and
        # replies to check keep full depth.
        quiet = not (bb_sq[m.to_square] & theirs) and not m.promotion

        if quiet and searched and not in_check and not is_pv:
            # Late move pruning: past a certain move count at low depth the
            # remaining quiet moves are very unlikely to be best.
            if depth <= LMP_MAX_DEPTH and searched >= LMP_COUNT[depth] + (2 if improving else 0):
                continue
            # Frontier futility: a quiet move cannot make up this much ground
            # with only a ply or two left to prove it.
            if depth <= 2 and static + FUTILITY_MARGIN[depth] <= alpha:
                continue

        red = 0
        if (quiet and searched >= LMR_MIN_MOVE and depth >= LMR_MIN_DEPTH
                and not in_check and m != k1 and m != k2):
            red = _LMR[depth if depth < 64 else 63][searched if searched < 64 else 63]
            if is_pv:
                red -= 1
            if improving:
                red -= 1
            if red < 0:
                red = 0
            elif red > depth - 2:
                red = depth - 2

        board.push(m)
        try:
            # A move that gives check is forcing, and reducing it is how LMR
            # goes tactically blind. Only knowable after the move is made.
            if red and board.is_check():
                red = 0

            if searched == 0:
                # Principal variation: search the first move with the full
                # window, since ordering says it is most likely best.
                s = -_negamax(board, depth - 1, -beta, -alpha, ply + 1, extensions)
            else:
                # Everything after it only has to be proved worse, which a
                # null window does far more cheaply.
                s = -_negamax(board, depth - 1 - red, -alpha - 1, -alpha,
                              ply + 1, extensions)
                # A reduced move that beat alpha has not really been tested,
                # so redo it at full depth before trusting it.
                if red and s > alpha:
                    s = -_negamax(board, depth - 1, -alpha - 1, -alpha,
                                  ply + 1, extensions)
                # Re-search at full width only if it beats alpha for real.
                if alpha < s < beta:
                    s = -_negamax(board, depth - 1, -beta, -alpha, ply + 1,
                                  extensions)
        finally:
            board.pop()
        searched += 1

        if s > best:
            best = s
            best_move = m
            if s > alpha:
                alpha = s
                if alpha >= beta:
                    # Beta cutoff. The board has already been popped, so
                    # piece_type_at(to_square) reads the pre-move position and
                    # None there means the move was quiet.
                    if board.piece_type_at(m.to_square) is None and not m.promotion:
                        # Killers: quiet cutoffs at this exact ply.
                        if ply < len(_killers):
                            slot = _killers[ply]
                            if slot[0] != m:
                                slot[1] = slot[0]
                                slot[0] = m
                        # History: quiet cutoffs anywhere in the tree, weighted
                        # by depth because deep cutoffs are stronger evidence.
                        _history[m.from_square][m.to_square] += depth * depth
                    break

    # ---- transposition table store --------------------------------------
    if best <= alpha_orig:
        flag = TT_UPPER          # never beat alpha: the score is a ceiling
    elif best >= beta:
        flag = TT_LOWER          # cut off: the score is a floor
    else:
        flag = TT_EXACT
    ss = best
    if ss > MATE_THRESHOLD:
        ss += ply
    elif ss < -MATE_THRESHOLD:
        ss -= ply
    _tt[idx] = (key, depth, flag, ss, best_move,
                None if static == -INF else static)

    return best


def _search_root(board, depth, root_moves):
    """One full iteration at the given depth.

    Publishes to _root_best as soon as a move finishes searching and beats
    everything before it, so a timeout mid-iteration still keeps whatever
    improvement we already proved. Reorders root_moves best-first for the
    next iteration.
    """
    global _root_best

    alpha = -INF
    best_score = -INF
    best_move = root_moves[0]
    scored = []
    first = True

    for m in root_moves:
        board.push(m)
        try:
            if first:
                s = -_negamax(board, depth - 1, -INF, -alpha, 1, 0)
            else:
                s = -_negamax(board, depth - 1, -alpha - 1, -alpha, 1, 0)
                if s > alpha:
                    s = -_negamax(board, depth - 1, -INF, -alpha, 1, 0)
        finally:
            board.pop()
        first = False

        # Reached only if the search above completed, so the score is real.
        scored.append((s, m))
        if s > best_score:
            best_score = s
            best_move = m
            _root_best = m
            if s > alpha:
                alpha = s

    # Reorder for the next iteration by this iteration's scores. Moves that
    # failed low only have an upper bound, but that is still a better ordering
    # signal than the static MVV-LVA order they started with.
    scored.sort(key=lambda t: t[0], reverse=True)
    root_moves[:] = [t[1] for t in scored]
    return best_score


# ===========================================================================
# 7. Time management and entry point
# ===========================================================================

def _choose_move(board, time_left_ms):
    """Search `board` and return the chosen Move."""
    global _deadline, _nodes, _root_best, _depth_reached

    start = time.perf_counter()

    legal = list(board.legal_moves)
    if not legal:
        return None
    if len(legal) == 1:
        return legal[0]                # forced, do not burn clock on it

    # Emergency: too little clock left to search at all. The node-count time
    # check only fires every 1024 nodes (~20ms), so below this we do not even
    # start -- returning the best statically ordered move instead.
    if time_left_ms < 150:
        _depth_reached = 0
        return _order_moves(board, legal, 0)[0]

    # Target spend for this move, and a hard ceiling we will not cross.
    # The 1/30 fraction decays geometrically, so we can never run the clock
    # to zero; the +500 matches the increment.
    budget_ms = time_left_ms / 30.0 + 500.0
    hard_ms = min(budget_ms * 3.0, time_left_ms * 0.25, time_left_ms - 200.0)
    if hard_ms < 10.0:
        hard_ms = 10.0                 # emergency: still return something legal

    _deadline = start + hard_ms / 1000.0
    _nodes = 0
    _depth_reached = 0
    # Killers are indexed by ply and the tree shifts two plies between our
    # moves, so they are cleared. History is not ply-indexed, so it carries
    # over, aged down to let the new position's cutoffs dominate.
    for slot in _killers:
        slot[0] = slot[1] = None
    for row in _history:
        for i in range(64):
            row[i] >>= 3

    # Fallback answer before any search has run.
    root_moves = _order_moves(board, legal, 0)
    _root_best = root_moves[0]

    # Iterative deepening. Each iteration is cheap relative to the next, and
    # the move it returns is used to order the root for the following depth.
    # How much of the budget to spend depends on how settled the answer looks:
    # a root move that keeps changing, or a score that just fell, is worth more
    # thinking time; a move that has survived several iterations is not.
    prev_best = None
    prev_score = None
    stable = 0

    for depth in range(1, MAX_PLY):
        try:
            score = _search_root(board, depth, root_moves)
        except _Timeout:
            break

        _depth_reached = depth
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        # A forced mate is found; no deeper search will improve on it.
        if abs(score) >= MATE_THRESHOLD:
            break

        if _root_best == prev_best:
            stable += 1
        else:
            stable = 0
        prev_best = _root_best

        if stable == 0:
            factor = 0.75          # the answer just moved, keep looking
        elif stable >= 3:
            factor = 0.35          # settled, bank the clock for later
        else:
            factor = 0.50
        if prev_score is not None and score < prev_score - 40:
            factor = 0.85          # something went wrong, find out what
        prev_score = score

        # Do not start a depth we almost certainly cannot finish. The next
        # iteration typically costs two to four times the current one.
        if elapsed_ms > budget_ms * factor:
            break

    if DEBUG_LOG:
        print("d=%d n=%d ms=%d" % (_depth_reached, _nodes,
                                   (time.perf_counter() - start) * 1000),
              file=sys.stderr)
    return _root_best


def get_move(fen: str, time_left_ms: int) -> str:
    """Pick a move for the position in `fen`. Always returns a legal UCI move.

    A thrown exception is scored as a loss, so nothing is allowed to escape.
    """
    global _seen, _last_fullmove

    try:
        board = chess.Board(fen)
    except Exception:
        return "0000"

    # Record the position we were handed. If the move number went backwards
    # this is a different game in the same process, so the old history is void.
    try:
        if board.fullmove_number < _last_fullmove:
            _seen.clear()
        _last_fullmove = board.fullmove_number
        key = _position_key(board)
        _seen[key] = _seen.get(key, 0) + 1
    except Exception:
        pass

    try:
        move = _choose_move(board, time_left_ms)
    except Exception:
        # Fall back to whatever the search had already proved, then to any
        # legal move. Losing a little strength beats forfeiting the game.
        move = _root_best if _root_best in board.legal_moves else None
        if move is None:
            for m in board.legal_moves:
                move = m
                break

    if move is None:
        return "0000"

    # Record the position our move produces, so the opponent's reply is not
    # the first time we learn about it.
    try:
        board.push(move)
        key = _position_key(board)
        _seen[key] = _seen.get(key, 0) + 1
        board.pop()
    except Exception:
        pass

    return move.uci()