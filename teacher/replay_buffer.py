"""Sliding-window replay buffer for AlphaZero/KataGo Teacher RL training.

Stores compact samples in RAM (with optional disk save/load for Colab resume)
and supports game-level train/val separation so validation metrics measure true
generalization rather than trajectory memorization.
"""
import os
import numpy as np

from teacher.model import NUM_ACTIONS


class TeacherReplayBuffer:
    """Fixed-capacity ring buffer of self-play positions."""

    def __init__(self, capacity: int = 1_000_000):
        self.capacity = int(capacity)
        self.boards = np.zeros((self.capacity, 63), dtype=np.uint8)
        self.stms = np.zeros((self.capacity,), dtype=np.uint8)
        self.plies = np.zeros((self.capacity,), dtype=np.uint16)
        self.reps = np.zeros((self.capacity,), dtype=np.uint8)
        self.results = np.zeros((self.capacity,), dtype=np.int8)
        self.flags = np.zeros((self.capacity,), dtype=np.uint8)
        self.root_wdl = np.zeros((self.capacity, 3), dtype=np.float16)
        self.aux_mat = np.zeros((self.capacity,), dtype=np.float16)
        self.policies = np.zeros((self.capacity, NUM_ACTIONS), dtype=np.float16)
        self.game_ids = np.zeros((self.capacity,), dtype=np.int64)

        self.size = 0
        self.write_pos = 0
        self.next_game_uid = 1

    def add_samples(self, samples: np.ndarray):
        """Append structured SAMPLE_DTYPE array into the ring buffer."""
        n = len(samples)
        if n == 0:
            return

        # Assign monotonic game IDs by detecting ply drops (new game start).
        plies = samples["ply"]
        gids = np.empty(n, dtype=np.int64)
        cur_gid = self.next_game_uid
        prev_ply = -1
        for i in range(n):
            p = int(plies[i])
            if p <= prev_ply and i > 0:
                cur_gid += 1
            gids[i] = cur_gid
            prev_ply = p
        self.next_game_uid = cur_gid + 1

        # Insert into ring buffer (handle wrap-around cleanly).
        if n >= self.capacity:
            sl = slice(n - self.capacity, n)
            self._write_slice(0, self.capacity, samples[sl], gids[sl])
            self.size = self.capacity
            self.write_pos = 0
            return

        end = self.write_pos + n
        if end <= self.capacity:
            self._write_slice(self.write_pos, end, samples, gids)
        else:
            first = self.capacity - self.write_pos
            self._write_slice(self.write_pos, self.capacity, samples[:first], gids[:first])
            self._write_slice(0, n - first, samples[first:], gids[first:])
        self.write_pos = end % self.capacity
        self.size = min(self.capacity, self.size + n)

    def _write_slice(self, lo: int, hi: int, samples: np.ndarray, gids: np.ndarray):
        self.boards[lo:hi] = samples["board"]
        self.stms[lo:hi] = samples["stm"]
        self.plies[lo:hi] = samples["ply"]
        self.reps[lo:hi] = samples["rep_count"]
        self.results[lo:hi] = samples["game_result"]
        self.flags[lo:hi] = samples["flags"]
        self.root_wdl[lo:hi] = samples["root_wdl"].astype(np.float16)
        self.aux_mat[lo:hi] = samples["aux_material"].astype(np.float16)
        self.policies[lo:hi] = samples["policy"].astype(np.float16)
        self.game_ids[lo:hi] = gids

    def split_train_val_indices(self, val_frac: float = 0.05, seed: int = 0):
        """Deterministic game-level train/val split with ZERO cross-iteration leakage.

        Membership depends solely on `(game_id, seed)` via a 64-bit hash, so a
        game assigned to validation stays in validation across all RL iterations
        and is never leaked into training (and vice versa).
        """
        n = self.size
        if n <= 1:
            idx = np.arange(n)
            return idx, idx
        gids = self.game_ids[:n]
        unique_g = np.unique(gids)
        if len(unique_g) < 2:
            cut = max(1, min(n - 1, int(round(n * val_frac))))
            return np.arange(cut, n), np.arange(0, cut)

        # SplitMix64-style deterministic hash of game_id + seed.
        with np.errstate(over="ignore"):
            z = unique_g.astype(np.uint64) + np.uint64(seed) * np.uint64(0x9E3779B97F4A7C15)
            z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
            z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
            z = z ^ (z >> np.uint64(31))
        # Map to [0, 1) using top 32 bits.
        u = (z >> np.uint64(32)).astype(np.float64) / float(1 << 32)

        val_g = unique_g[u < float(val_frac)]
        if len(val_g) == 0:
            # Ensure at least one validation game when total games is small.
            val_g = unique_g[int(np.argmin(u)) : int(np.argmin(u)) + 1]
        elif len(val_g) == len(unique_g):
            # Ensure at least one training game.
            keep_tr = int(np.argmax(u))
            val_g = np.delete(unique_g, keep_tr)

        is_val = np.isin(gids, val_g)
        val_idx = np.flatnonzero(is_val)
        tr_idx = np.flatnonzero(~is_val)
        return tr_idx, val_idx

    def save(self, path: str):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        n = self.size
        tmp_path = path + ".tmp"
        try:
            with open(tmp_path, "wb") as f:
                np.savez(
                    f,
                    capacity=np.int64(self.capacity),
                    size=np.int64(n),
                    write_pos=np.int64(self.write_pos),
                    next_game_uid=np.int64(self.next_game_uid),
                    boards=self.boards[:n],
                    stms=self.stms[:n],
                    plies=self.plies[:n],
                    reps=self.reps[:n],
                    results=self.results[:n],
                    flags=self.flags[:n],
                    root_wdl=self.root_wdl[:n],
                    aux_mat=self.aux_mat[:n],
                    policies=self.policies[:n],
                    game_ids=self.game_ids[:n],
                )
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, path)
        except BaseException:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
            raise

    def load(self, path: str) -> bool:
        if not os.path.exists(path):
            return False
        with np.load(path) as d:
            n = min(int(d["size"]), self.capacity)
            self.boards[:n] = d["boards"][:n]
            self.stms[:n] = d["stms"][:n]
            self.plies[:n] = d["plies"][:n]
            self.reps[:n] = d["reps"][:n]
            self.results[:n] = d["results"][:n]
            self.flags[:n] = d["flags"][:n]
            self.root_wdl[:n] = d["root_wdl"][:n]
            self.aux_mat[:n] = d["aux_mat"][:n]
            self.policies[:n] = d["policies"][:n]
            self.game_ids[:n] = d["game_ids"][:n]
            self.size = n
            self.write_pos = int(d["write_pos"]) % self.capacity
            self.next_game_uid = int(d["next_game_uid"])
        return True
