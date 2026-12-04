"""Dataset reader for the Jungle NNUE self-play shards.

Shard format (68 bytes per position, little endian) -- written by
``engine/tools/selfplay.cpp``:

    [0:63]   board: 0 empty, 1..8 Red piece (type), 9..16 Black piece (type)
    [63]     meta: bit0 = side to move (0 Red, 1 Black)
                     bits 2..3 = game result from the side-to-move's view
                                (0 loss, 1 draw, 2 win)
    [64]     MCTS value quantised from [-1,1] to [0,255]
    [65:67]  ply (uint16)
    [67]     ending cause: 0 den entry, 1 no legal moves, 2 repetition, 3 length
"""
import glob
import os

import numpy as np

RECORD_SIZE = 68
RESULT_CODES = {0: -1.0, 1: 0.0, 2: 1.0}

# 72-byte Student distillation shard format written by teacher/generate_student_data.py.
JBIN_DTYPE = np.dtype([
    ("board", np.uint8, (63,)),
    ("stm", np.uint8),
    ("result", np.int8),
    ("flags", np.uint8),
    ("ply", "<u2"),
    ("wdl_win", np.uint8),
    ("wdl_draw", np.uint8),
    ("teacher_q", "<i2"),
])
JBIN_RECORD_SIZE = JBIN_DTYPE.itemsize  # 72


def assign_game_ids(ply: np.ndarray) -> np.ndarray:
    """Assign a unique game ID to each position by detecting ply resets."""
    n = len(ply)
    if n == 0:
        return np.empty(0, dtype=np.int64)
    starts = np.zeros(n, dtype=np.int64)
    starts[1:] = (ply[1:] <= ply[:-1]).astype(np.int64)
    return np.cumsum(starts)


def load_student_shards(pattern: str, skip_tactical: bool = True,
                        skip_random: bool = True, min_ply: int = 0):
    """Load `.jbin` (72-byte Teacher shards) and/or legacy `.bin` (68-byte) shards.

    Returns dict with keys:
      board (N,63) uint8, stm (N,) int64, result (N,) float32 in {-1,0,+1},
      teacher_q (N,) float32 in [-1,1], teacher_wdl_expected (N,) float32 in [0,1],
      ply (N,) int32, flags (N,) uint8, game_ids (N,) int64
    """
    patterns = [p.strip() for p in pattern.split(",") if p.strip()]
    files = []
    for pat in patterns:
        files.extend(sorted(glob.glob(pat, recursive=True)))
    files = sorted({p for p in files if "policy" not in os.path.basename(p)})
    if not files:
        raise FileNotFoundError(f"no shards matched {pattern!r}")

    boards, stms, results, tqs, twdls, plys, flagss, gids = [], [], [], [], [], [], [], []
    gid_offset = 0

    for path in files:
        if path.endswith(".jbin"):
            raw = np.fromfile(path, dtype=np.uint8)
            n = raw.size // JBIN_RECORD_SIZE
            if n == 0:
                continue
            rec = raw[: n * JBIN_RECORD_SIZE].view(JBIN_DTYPE)
            b = rec["board"].copy()
            s = rec["stm"].astype(np.int64)
            r = rec["result"].astype(np.float32)
            fl = rec["flags"].copy()
            pl = rec["ply"].astype(np.int32)
            q = rec["teacher_q"].astype(np.float32) / 10000.0
            # Expected WDL score in [0, 1] from Teacher's (win, draw, loss) probs.
            w_prob = rec["wdl_win"].astype(np.float32) / 255.0
            d_prob = rec["wdl_draw"].astype(np.float32) / 255.0
            wdl_exp = np.clip(w_prob + 0.5 * d_prob, 0.0, 1.0)
        else:
            raw = np.fromfile(path, dtype=np.uint8)
            n = raw.size // RECORD_SIZE
            if n == 0:
                continue
            rec = raw[: n * RECORD_SIZE].reshape(n, RECORD_SIZE)
            b = rec[:, 0:63].copy()
            s = (rec[:, 63] & 1).astype(np.int64)
            code = (rec[:, 63] >> 2) & 3
            lut = np.array([-1.0, 0.0, 1.0, 0.0], dtype=np.float32)
            r = lut[code]
            q = rec[:, 64].astype(np.float32) / 127.5 - 1.0
            wdl_exp = np.clip(0.5 * (q + 1.0), 0.0, 1.0)
            pl = rec[:, 65:67].copy().view(np.uint16).reshape(n).astype(np.int32)
            fl = np.zeros(n, dtype=np.uint8)

        g = assign_game_ids(pl) + gid_offset
        gid_offset = int(g[-1]) + 1

        # Apply Stockfish quiet/opening filters AFTER assigning game IDs so
        # game boundaries stay 100% accurate.
        keep = np.ones(len(s), dtype=bool)
        if skip_tactical:
            keep &= ((fl & 1) == 0)
        if skip_random:
            keep &= ((fl & 2) == 0)
        if min_ply > 0:
            keep &= (pl >= min_ply)

        if not keep.any():
            continue
        boards.append(b[keep])
        stms.append(s[keep])
        results.append(r[keep])
        tqs.append(q[keep])
        twdls.append(wdl_exp[keep])
        plys.append(pl[keep])
        flagss.append(fl[keep])
        gids.append(g[keep])

    if not boards:
        raise ValueError(f"all positions filtered out from {pattern!r}")

    return {
        "board": np.concatenate(boards, axis=0),
        "stm": np.concatenate(stms),
        "result": np.concatenate(results),
        "teacher_q": np.concatenate(tqs),
        "teacher_wdl": np.concatenate(twdls),
        "ply": np.concatenate(plys),
        "flags": np.concatenate(flagss),
        "game_ids": np.concatenate(gids),
    }


def split_by_games(game_ids: np.ndarray, val_fraction: float = 0.05, seed: int = 0):
    """Game-level train/val split with ZERO trajectory leakage between train and val."""
    unique_g = np.unique(game_ids)
    n = len(game_ids)
    if len(unique_g) < 2:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n)
        n_val = max(1, int(n * val_fraction))
        return perm[n_val:], perm[:n_val]
    rng = np.random.default_rng(seed)
    perm_g = rng.permutation(unique_g)
    n_val_g = min(len(unique_g) - 1, max(1, int(round(len(unique_g) * val_fraction))))
    val_mask = np.isin(game_ids, perm_g[:n_val_g])
    val_idx = np.flatnonzero(val_mask)
    tr_idx = np.flatnonzero(~val_mask)
    if len(tr_idx) == 0:
        return val_idx, val_idx
    return tr_idx, val_idx


def load_shards(pattern):
    """Load every shard matching ``pattern`` into flat numpy arrays.

    The pattern is matched recursively, so ``data/**/*.bin`` picks up the
    shards of every round of data generation, not just the ones in the
    top-level directory.  Shards that hold a policy target rather than a
    value are skipped: they are not in this format.
    """
    files = sorted(glob.glob(pattern, recursive=True))
    files = [p for p in files if "policy" not in os.path.basename(p)]
    if not files:
        raise FileNotFoundError(f"no shards matched {pattern!r}")

    boards, stm, result, value, ply, cause = [], [], [], [], [], []
    for path in files:
        raw = np.fromfile(path, dtype=np.uint8)
        if raw.size % RECORD_SIZE:
            raw = raw[: (raw.size // RECORD_SIZE) * RECORD_SIZE]
        n = raw.size // RECORD_SIZE
        if n == 0:
            continue
        rec = raw.reshape(n, RECORD_SIZE)
        boards.append(rec[:, 0:63])
        stm.append(rec[:, 63] & 1)
        code = (rec[:, 63] >> 2) & 3
        result.append(np.array([RESULT_CODES.get(int(c), 0.0) for c in code], dtype=np.float32))
        value.append(rec[:, 64].astype(np.float32) / 127.5 - 1.0)
        ply.append(rec[:, 65:67].copy().view(np.uint16).reshape(n).astype(np.int32))
        cause.append(rec[:, 67].copy())

    board = np.concatenate(boards, axis=0)
    stm = np.concatenate(stm).astype(np.int64)
    result = np.concatenate(result)
    value = np.concatenate(value)
    ply = np.concatenate(ply)
    cause = np.concatenate(cause)
    return board, stm, result, value, ply, cause


def split_indices(n, val_fraction=0.02, seed=0, ply=None):
    """Split indices into train and validation.

    When `ply` is provided, splits by complete games so positions from the same
    game never leak across train and validation.
    """
    if ply is not None and len(ply) == n:
        return split_by_games(assign_game_ids(ply), val_fraction=val_fraction, seed=seed)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_val = max(1, int(n * val_fraction))
    return perm[n_val:], perm[:n_val]
