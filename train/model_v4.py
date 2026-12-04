"""Stockfish-style SCReLU + PSQT NNUE (version 4) for Jungle Chess.

Architecture (matched bit-for-bit to ``nnue_forward_v4`` in ``engine/src/nnue.hpp``):

    Two perspectives (RED as-is, BLACK vertically flipped):
      1008 sparse features -> FT(1008 -> ft_hidden) + PSQT(1008 -> 1)
    Side-to-move perspective concatenation + Squared Clipped ReLU (SCReLU):
      x0 = [SCReLU(acc_stm), SCReLU(acc_opp)]    (2 * ft_hidden)
      x1 = SCReLU(H1(x0))                        (h1_hidden, e.g. 32)
      x2 = SCReLU(H2(x1))                        (h2_hidden, e.g. 32)
      eval_cp = Out(x2) * eval_scale + (psqt_stm - psqt_opp)

Why this is dramatically stronger and faster than legacy v3:
  1. Cross-perspective interaction in H1 (instead of running H1/H2 separately
     on each perspective and only combining linearly at the final output).
  2. Squared Clipped ReLU (SCReLU) activation (Stockfish SF15+ standard).
  3. Direct Piece-Square Table (PSQT) residual head for instant material +
     square calibration while hidden layers specialize in tactics/traps/river.
  4. Fixed-point Stockfish quantization (QA=128 int16 FT accumulators, QB=64
     int8 hidden weights) with simple weight clipping -- no unstable dynamic
     per-row gain/LR scaling loops, and ALL biases properly trained.
  5. Tiny MAC count: (1008->256)x2 -> 32 -> 32 -> 1 uses only ~17.5k MACs
     with incremental int16 accumulator updates, matching or beating the
     speed of the handcrafted evaluator!
"""
import math
import os
import struct

import numpy as np
import torch
import torch.nn as nn

from model import FT_INPUT, HEIGHT, NUM_BUCKETS, NUM_SQ, WIDTH, make_features

MAGIC = b"JNNUE\x00\x00\x00"
VERSION_V4 = 4


# Precomputed horizontal mirror permutation for 63 squares: (r, c) -> (r, 6 - c).
_HFLIP_SQ = np.array(
    [r * WIDTH + (WIDTH - 1 - c) for r in range(HEIGHT) for c in range(WIDTH)],
    dtype=np.int64,
)


def flip_boards_horizontal(board: torch.Tensor) -> torch.Tensor:
    """Exact horizontal mirror symmetry across column 3 for (B, 63) board tensors."""
    perm = torch.as_tensor(_HFLIP_SQ, device=board.device, dtype=torch.long)
    return board.index_select(1, perm)


def screlu(x: torch.Tensor) -> torch.Tensor:
    """Squared Clipped ReLU: clamp(x, 0, 1)^2."""
    c = torch.clamp(x, 0.0, 1.0)
    return c * c


class StockfishJungleNNUE(nn.Module):
    """Stockfish-style SCReLU + PSQT NNUE (version 4)."""

    def __init__(self, ft_hidden: int = 256, h1_hidden: int = 32,
                 h2_hidden: int = 32, qa: int = 128, qb: int = 64,
                 eval_scale: float = 400.0):
        super().__init__()
        self.ft_hidden = int(ft_hidden)
        self.h1_hidden = int(h1_hidden)
        self.h2_hidden = int(h2_hidden)
        self.qa = int(qa)
        self.qb = int(qb)
        self.eval_scale = float(eval_scale)

        self.ft = nn.Linear(FT_INPUT, self.ft_hidden, bias=True)
        # Direct PSQT residual in centipawns per active feature.
        self.psqt = nn.Parameter(torch.zeros(FT_INPUT, dtype=torch.float32))
        self.h1 = nn.Linear(2 * self.ft_hidden, self.h1_hidden, bias=True)
        self.h2 = nn.Linear(self.h1_hidden, self.h2_hidden, bias=True)
        self.out = nn.Linear(self.h2_hidden, 1, bias=True)

        self._init_weights()

    def _init_weights(self):
        # Initialize so hidden activations start comfortably inside (0, 1)
        # with healthy gradients through SCReLU from step 0.
        nn.init.normal_(self.ft.weight, mean=0.0, std=0.12)
        nn.init.constant_(self.ft.bias, 0.25)
        nn.init.zeros_(self.psqt)

        nn.init.normal_(self.h1.weight, mean=0.0, std=1.0 / math.sqrt(2 * self.ft_hidden))
        nn.init.constant_(self.h1.bias, 0.20)
        nn.init.normal_(self.h2.weight, mean=0.0, std=1.0 / math.sqrt(self.h1_hidden))
        nn.init.constant_(self.h2.bias, 0.20)
        nn.init.normal_(self.out.weight, mean=0.0, std=0.05 / math.sqrt(self.h2_hidden))
        nn.init.zeros_(self.out.bias)

    @torch.no_grad()
    def clip_weights(self):
        """Stockfish-style weight clipping so int8/int16 export never saturates."""
        max_w = 127.0 / float(self.qb)  # 1.984375 for QB=64
        self.h1.weight.clamp_(-max_w, max_w)
        self.h2.weight.clamp_(-max_w, max_w)
        self.out.weight.clamp_(-max_w, max_w)
        self.h1.bias.clamp_(-100.0, 100.0)
        self.h2.bias.clamp_(-100.0, 100.0)
        self.out.bias.clamp_(-100.0, 100.0)
        # Keep FT weights safely within int16 accumulator range even with 16 pieces.
        self.ft.weight.clamp_(-8.0, 8.0)
        self.ft.bias.clamp_(-8.0, 8.0)
        self.psqt.clamp_(-2000.0, 2000.0)

    def forward_features(self, feat_red: torch.Tensor, feat_black: torch.Tensor,
                         stm: torch.Tensor) -> torch.Tensor:
        """Float forward pass returning centipawn eval from stm's perspective."""
        acc_red = self.ft(feat_red)
        acc_black = self.ft(feat_black)

        stm_red = (stm == 0).unsqueeze(1)
        acc_us = torch.where(stm_red, acc_red, acc_black)
        acc_them = torch.where(stm_red, acc_black, acc_red)

        x0 = torch.cat([screlu(acc_us), screlu(acc_them)], dim=1)
        x1 = screlu(self.h1(x0))
        x2 = screlu(self.h2(x1))
        pos_cp = self.out(x2).squeeze(-1) * self.eval_scale

        with torch.amp.autocast("cuda", enabled=False):
            psqt_red = feat_red.float() @ self.psqt.float()
            psqt_black = feat_black.float() @ self.psqt.float()
            psqt_cp = torch.where(stm == 0, psqt_red - psqt_black, psqt_black - psqt_red)
        return pos_cp.float() + psqt_cp

    def forward(self, board: torch.Tensor, stm: torch.Tensor) -> torch.Tensor:
        fr, fb = make_features(board, stm)
        return self.forward_features(fr, fb, stm)

    @torch.no_grad()
    def quantised_tensors(self):
        """Quantize weights exactly as written to JNNUE v4 and read by C++."""
        qa = self.qa
        qb = self.qb
        qab = qa * qb

        ft_w_q = torch.round(self.ft.weight.detach().t() * qa).clamp(-32767, 32767).to(torch.int16)
        ft_b_q = torch.round(self.ft.bias.detach() * qa).clamp(-32767, 32767).to(torch.int16)
        psqt_q = torch.round(self.psqt.detach() * 16.0).clamp(-32767, 32767).to(torch.int16)

        h1_w_q = torch.round(self.h1.weight.detach() * qb).clamp(-127, 127).to(torch.int8)
        h1_b_q = torch.round(self.h1.bias.detach() * qab).to(torch.int32)
        h2_w_q = torch.round(self.h2.weight.detach() * qb).clamp(-127, 127).to(torch.int8)
        h2_b_q = torch.round(self.h2.bias.detach() * qab).to(torch.int32)
        out_w_q = torch.round(self.out.weight.detach().squeeze(0) * qb).clamp(-127, 127).to(torch.int8)
        out_b_q = torch.round(self.out.bias.detach().squeeze(0) * qab).to(torch.int32)
        return (ft_w_q, ft_b_q, psqt_q, h1_w_q, h1_b_q, h2_w_q, h2_b_q, out_w_q, out_b_q)

    @torch.no_grad()
    def forward_quantized(self, board: torch.Tensor, stm: torch.Tensor) -> torch.Tensor:
        """Exact integer simulation of C++ `nnue_forward_v4` (bit-identical!).

        Runs the exact int32 matmuls on CPU so CUDA devices (which do not
        implement `mm_cuda`/`mv_cuda` for `int32` and may have TF32 enabled)
        never fail or lose bit-exact parity, then moves the result back to
        `board.device`.
        """
        dev = board.device
        b_cpu = board.detach().to("cpu")
        s_cpu = stm.detach().to("cpu")
        fr, fb = make_features(b_cpu, s_cpu)
        fr_i = fr.to(torch.int32)
        fb_i = fb.to(torch.int32)

        ft_w_q, ft_b_q, psqt_q, h1_w_q, h1_b_q, h2_w_q, h2_b_q, out_w_q, out_b_q = (
            t.detach().to("cpu") for t in self.quantised_tensors()
        )
        qa = self.qa
        qb = self.qb

        def screlu_i32(v):
            if qa == 128:
                c = torch.clamp(v, 0, 127)
                return torch.bitwise_right_shift(c * c, 7)
            c = torch.clamp(v, 0, qa)
            return torch.div(c * c, qa, rounding_mode="trunc")

        acc_red = (fr_i @ ft_w_q.to(torch.int32)) + ft_b_q.to(torch.int32)
        acc_black = (fb_i @ ft_w_q.to(torch.int32)) + ft_b_q.to(torch.int32)

        stm_red = (s_cpu == 0).unsqueeze(1)
        acc_us = torch.where(stm_red, acc_red, acc_black)
        acc_them = torch.where(stm_red, acc_black, acc_red)

        x0 = torch.cat([screlu_i32(acc_us), screlu_i32(acc_them)], dim=1)
        s1 = (x0 @ h1_w_q.to(torch.int32).t()) + h1_b_q
        x1 = screlu_i32(torch.where(s1 > 0, torch.div(s1, qb, rounding_mode="trunc"), torch.zeros_like(s1)))
        s2 = (x1 @ h2_w_q.to(torch.int32).t()) + h2_b_q
        x2 = screlu_i32(torch.where(s2 > 0, torch.div(s2, qb, rounding_mode="trunc"), torch.zeros_like(s2)))

        out_sum = (x2 @ out_w_q.to(torch.int32)) + out_b_q
        pos_cp = (out_sum.to(torch.float32) / float(qa * qb)) * self.eval_scale

        psqt_r = fr_i @ psqt_q.to(torch.int32)
        psqt_b = fb_i @ psqt_q.to(torch.int32)
        psqt_diff = torch.where(s_cpu == 0, psqt_r - psqt_b, psqt_b - psqt_r)
        psqt_cp = psqt_diff.to(torch.float32) / 16.0
        return (pos_cp + psqt_cp).to(dev)

    def export_v4(self, path: str) -> dict:
        """Write binary JNNUE v4 file read directly by C++ `engine/src/nnue.hpp`."""
        ft_w_q, ft_b_q, psqt_q, h1_w_q, h1_b_q, h2_w_q, h2_b_q, out_w_q, out_b_q = (
            t.cpu().numpy() for t in self.quantised_tensors()
        )
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        tmp_path = path + ".tmp"
        try:
            with open(tmp_path, "wb") as f:
                f.write(MAGIC)
                f.write(struct.pack(
                    "<8If",
                    VERSION_V4,
                    self.ft_hidden,
                    self.h1_hidden,
                    self.h2_hidden,
                    NUM_BUCKETS,
                    NUM_SQ,
                    self.qa,
                    self.qb,
                    float(self.eval_scale),
                ))
                f.write(np.ascontiguousarray(ft_w_q, dtype="<i2").tobytes())
                f.write(np.ascontiguousarray(ft_b_q, dtype="<i2").tobytes())
                f.write(np.ascontiguousarray(psqt_q, dtype="<i2").tobytes())
                f.write(np.ascontiguousarray(h1_w_q, dtype=np.int8).tobytes())
                f.write(np.ascontiguousarray(h1_b_q, dtype="<i4").tobytes())
                f.write(np.ascontiguousarray(h2_w_q, dtype=np.int8).tobytes())
                f.write(np.ascontiguousarray(h2_b_q, dtype="<i4").tobytes())
                f.write(np.ascontiguousarray(out_w_q, dtype=np.int8).tobytes())
                f.write(struct.pack("<i", int(out_b_q)))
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

        return {
            "version": VERSION_V4,
            "ft_hidden": self.ft_hidden,
            "h1_hidden": self.h1_hidden,
            "h2_hidden": self.h2_hidden,
            "qa": self.qa,
            "qb": self.qb,
            "eval_scale": self.eval_scale,
            "bytes": os.path.getsize(path),
        }

    def config_dict(self) -> dict:
        return {
            "version": VERSION_V4,
            "ft_hidden": self.ft_hidden,
            "h1_hidden": self.h1_hidden,
            "h2_hidden": self.h2_hidden,
            "qa": self.qa,
            "qb": self.qb,
            "eval_scale": self.eval_scale,
        }


def load_nnue_v4(path: str) -> StockfishJungleNNUE:
    """Load a binary JNNUE v4 file back into a StockfishJungleNNUE PyTorch module."""
    with open(path, "rb") as f:
        blob = f.read()
    off = 0

    def take(n):
        nonlocal off
        chunk = blob[off:off + n]
        off += n
        return chunk

    if take(8) != MAGIC:
        raise ValueError(f"{path}: bad magic")
    version, ft_h, h1_h, h2_h, buckets, squares, qa, qb, eval_scale = struct.unpack(
        "<8If", take(36)
    )
    if version != VERSION_V4 or buckets != NUM_BUCKETS or squares != NUM_SQ:
        raise ValueError(f"{path}: not a valid v4 JNNUE (version={version})")

    ft_w_q = np.frombuffer(take(2 * FT_INPUT * ft_h), dtype="<i2").reshape(FT_INPUT, ft_h).copy()
    ft_b_q = np.frombuffer(take(2 * ft_h), dtype="<i2").copy()
    psqt_q = np.frombuffer(take(2 * FT_INPUT), dtype="<i2").copy()
    h1_w_q = np.frombuffer(take(h1_h * 2 * ft_h), dtype=np.int8).reshape(h1_h, 2 * ft_h).copy()
    h1_b_q = np.frombuffer(take(4 * h1_h), dtype="<i4").copy()
    h2_w_q = np.frombuffer(take(h2_h * h1_h), dtype=np.int8).reshape(h2_h, h1_h).copy()
    h2_b_q = np.frombuffer(take(4 * h2_h), dtype="<i4").copy()
    out_w_q = np.frombuffer(take(h2_h), dtype=np.int8).reshape(1, h2_h).copy()
    (out_b_q,) = struct.unpack("<i", take(4))

    model = StockfishJungleNNUE(ft_h, h1_h, h2_h, qa=qa, qb=qb, eval_scale=eval_scale)
    qab = float(qa * qb)
    with torch.no_grad():
        model.ft.weight.copy_(torch.from_numpy(ft_w_q.T.astype(np.float32) / float(qa)))
        model.ft.bias.copy_(torch.from_numpy(ft_b_q.astype(np.float32) / float(qa)))
        model.psqt.copy_(torch.from_numpy(psqt_q.astype(np.float32) / 16.0))
        model.h1.weight.copy_(torch.from_numpy(h1_w_q.astype(np.float32) / float(qb)))
        model.h1.bias.copy_(torch.from_numpy(h1_b_q.astype(np.float32) / qab))
        model.h2.weight.copy_(torch.from_numpy(h2_w_q.astype(np.float32) / float(qb)))
        model.h2.bias.copy_(torch.from_numpy(h2_b_q.astype(np.float32) / qab))
        model.out.weight.copy_(torch.from_numpy(out_w_q.astype(np.float32) / float(qb)))
        model.out.bias.copy_(torch.tensor([float(out_b_q) / qab], dtype=torch.float32))
    model.eval()
    return model
