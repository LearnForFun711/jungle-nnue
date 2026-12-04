"""Python ctypes bridge to the C++ Batched AlphaZero/KataGo MCTS engine
(`engine/build/libteacher_mcts.{so,dylib}`).

Zero custom CUDA kernels needed: C++ executes all board logic, Zobrist hashing,
3-fold repetition, PUCT, Dirichlet noise, virtual loss, and multi-threaded tree
traversal, while PyTorch runs batched BF16/TF32 GPU inference on `JungleTeacherNet`.
"""
import ctypes
import os
import platform
import subprocess
import time

import numpy as np
import torch

from teacher.model import BOARD_H, BOARD_W, NUM_ACTIONS, OBS_CHANNELS

NUM_SQ = BOARD_H * BOARD_W
OBS_SIZE = OBS_CHANNELS * NUM_SQ

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


class CTeacherConfig(ctypes.Structure):
    _fields_ = [
        ("num_slots", ctypes.c_int32),
        ("total_games", ctypes.c_int32),
        ("full_sims", ctypes.c_int32),
        ("fast_sims", ctypes.c_int32),
        ("full_search_prob", ctypes.c_float),
        ("leaves_per_game", ctypes.c_int32),
        ("c_puct", ctypes.c_float),
        ("fpu_reduction", ctypes.c_float),
        ("virtual_loss", ctypes.c_float),
        ("dirichlet_alpha", ctypes.c_float),
        ("dirichlet_eps", ctypes.c_float),
        ("temp_init", ctypes.c_float),
        ("temp_moves", ctypes.c_int32),
        ("temp_final", ctypes.c_float),
        ("random_plies", ctypes.c_int32),
        ("random_move_prob", ctypes.c_float),
        ("max_ply", ctypes.c_int32),
        ("resign_enabled", ctypes.c_int32),
        ("resign_threshold", ctypes.c_float),
        ("resign_check_frac", ctypes.c_float),
        ("mode", ctypes.c_int32),
        ("ab_time_limit", ctypes.c_double),
        ("ab_node_limit", ctypes.c_uint64),
        ("num_threads", ctypes.c_int32),
        ("seed", ctypes.c_uint64),
    ]


class CTeacherSample(ctypes.Structure):
    _fields_ = [
        ("board", ctypes.c_uint8 * NUM_SQ),
        ("stm", ctypes.c_uint8),
        ("ply", ctypes.c_uint16),
        ("rep_count", ctypes.c_uint8),
        ("game_result", ctypes.c_int8),
        ("end_cause", ctypes.c_uint8),
        ("flags", ctypes.c_uint8),
        ("pad", ctypes.c_uint8 * 2),
        ("root_q", ctypes.c_float),
        ("root_wdl", ctypes.c_float * 3),
        ("aux_material", ctypes.c_float),
        ("policy", ctypes.c_float * NUM_ACTIONS),
    ]


class CTeacherStats(ctypes.Structure):
    _fields_ = [
        ("games_completed", ctypes.c_int32),
        ("a_wins", ctypes.c_int32),
        ("b_wins", ctypes.c_int32),
        ("draws", ctypes.c_int32),
        ("end_den", ctypes.c_int32),
        ("end_no_moves", ctypes.c_int32),
        ("end_repetition", ctypes.c_int32),
        ("end_length", ctypes.c_int32),
        ("end_resign", ctypes.c_int32),
        ("false_resign_games", ctypes.c_int32),
        ("resign_checked_games", ctypes.c_int32),
        ("total_plies", ctypes.c_int32),
        ("total_evals", ctypes.c_int64),
        ("samples_available", ctypes.c_int32),
    ]


# Structured NumPy dtype matching CTeacherSample byte-for-byte.
SAMPLE_DTYPE = np.dtype([
    ("board", np.uint8, (NUM_SQ,)),
    ("stm", np.uint8),
    ("ply", np.uint16),
    ("rep_count", np.uint8),
    ("game_result", np.int8),
    ("end_cause", np.uint8),
    ("flags", np.uint8),
    ("pad", np.uint8, (2,)),
    ("root_q", np.float32),
    ("root_wdl", np.float32, (3,)),
    ("aux_material", np.float32),
    ("policy", np.float32, (NUM_ACTIONS,)),
])


_LIB_CACHE = None


def load_teacher_lib(auto_build: bool = True):
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE

    ext = ".dylib" if platform.system() == "Darwin" else ".so"
    lib_path = os.path.join(ROOT, "engine", "build", f"libteacher_mcts{ext}")
    if not os.path.exists(lib_path) and auto_build:
        subprocess.run(["make", "-C", os.path.join(ROOT, "engine"), "-j4"],
                       check=True)
    if not os.path.exists(lib_path):
        raise FileNotFoundError(f"missing {lib_path} -- run 'make -C engine'")

    lib = ctypes.CDLL(lib_path)
    lib.tmcts_config_size.restype = ctypes.c_int
    lib.tmcts_sample_size.restype = ctypes.c_int
    lib.tmcts_stats_size.restype = ctypes.c_int
    lib.tmcts_obs_channels.restype = ctypes.c_int
    lib.tmcts_num_actions.restype = ctypes.c_int

    assert lib.tmcts_config_size() == ctypes.sizeof(CTeacherConfig), (
        f"CTeacherConfig ABI mismatch: C={lib.tmcts_config_size()} vs Py={ctypes.sizeof(CTeacherConfig)}"
    )
    assert lib.tmcts_sample_size() == ctypes.sizeof(CTeacherSample) == SAMPLE_DTYPE.itemsize, (
        f"CTeacherSample ABI mismatch: C={lib.tmcts_sample_size()} vs Py={ctypes.sizeof(CTeacherSample)} "
        f"vs np={SAMPLE_DTYPE.itemsize}"
    )
    assert lib.tmcts_stats_size() == ctypes.sizeof(CTeacherStats), (
        f"CTeacherStats ABI mismatch: C={lib.tmcts_stats_size()} vs Py={ctypes.sizeof(CTeacherStats)}"
    )
    assert lib.tmcts_obs_channels() == OBS_CHANNELS
    assert lib.tmcts_num_actions() == NUM_ACTIONS

    lib.tmcts_runner_create.argtypes = [ctypes.POINTER(CTeacherConfig)]
    lib.tmcts_runner_create.restype = ctypes.c_void_p
    lib.tmcts_runner_destroy.argtypes = [ctypes.c_void_p]
    lib.tmcts_runner_destroy.restype = None

    lib.tmcts_runner_collect.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
    ]
    lib.tmcts_runner_collect.restype = ctypes.c_int

    lib.tmcts_runner_apply.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
    ]
    lib.tmcts_runner_apply.restype = None

    lib.tmcts_runner_pop_samples.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
    ]
    lib.tmcts_runner_pop_samples.restype = ctypes.c_int

    lib.tmcts_runner_stats.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(CTeacherStats),
    ]
    lib.tmcts_runner_stats.restype = None

    lib.tmcts_runner_all_done.argtypes = [ctypes.c_void_p]
    lib.tmcts_runner_all_done.restype = ctypes.c_int

    lib.tmcts_encode_boards.argtypes = [
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.tmcts_encode_boards.restype = None

    lib.tmcts_legal_masks.argtypes = [
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.tmcts_legal_masks.restype = None

    lib.tmcts_verify_action_bijection.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_uint64
    ]
    lib.tmcts_verify_action_bijection.restype = ctypes.c_int

    _LIB_CACHE = lib
    return lib


def encode_boards_cpp(boards: np.ndarray, stms: np.ndarray,
                      plies: np.ndarray = None, reps: np.ndarray = None,
                      max_ply: int = 200) -> np.ndarray:
    """Encode (B, 63) uint8 boards into (B, 26, 9, 7) float32 observations in C++."""
    lib = load_teacher_lib()
    b = np.ascontiguousarray(boards, dtype=np.uint8)
    s = np.ascontiguousarray(stms, dtype=np.uint8)
    n = b.shape[0]
    p = np.ascontiguousarray(plies, dtype=np.uint16) if plies is not None else None
    r = np.ascontiguousarray(reps, dtype=np.uint8) if reps is not None else None
    out = np.empty((n, OBS_CHANNELS, BOARD_H, BOARD_W), dtype=np.float32)
    lib.tmcts_encode_boards(
        b.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        s.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        p.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)) if p is not None else None,
        r.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if r is not None else None,
        int(n), int(max_ply),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    return out


def legal_masks_cpp(boards: np.ndarray, stms: np.ndarray) -> np.ndarray:
    """Compute exact (B, 252) uint8 legal action masks in C++."""
    lib = load_teacher_lib()
    b = np.ascontiguousarray(boards, dtype=np.uint8)
    s = np.ascontiguousarray(stms, dtype=np.uint8)
    n = b.shape[0]
    out = np.empty((n, NUM_ACTIONS), dtype=np.uint8)
    lib.tmcts_legal_masks(
        b.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        s.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        int(n),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
    )
    return out


def make_config(**kwargs) -> CTeacherConfig:
    defaults = dict(
        num_slots=64,
        total_games=128,
        full_sims=400,
        fast_sims=80,
        full_search_prob=0.25,
        leaves_per_game=2,
        c_puct=1.5,
        fpu_reduction=0.25,
        virtual_loss=1.0,
        dirichlet_alpha=0.30,
        dirichlet_eps=0.25,
        temp_init=1.0,
        temp_moves=20,
        temp_final=0.0,
        random_plies=0,
        random_move_prob=0.0,
        max_ply=200,
        resign_enabled=0,
        resign_threshold=-0.95,
        resign_check_frac=0.10,
        mode=0,
        ab_time_limit=0.05,
        ab_node_limit=0,
        num_threads=min(8, os.cpu_count() or 4),
        seed=12345,
    )
    defaults.update(kwargs)
    return CTeacherConfig(**defaults)


def stats_to_dict(st: CTeacherStats) -> dict:
    return {name: int(getattr(st, name)) for name, _ in st._fields_}


def run_batched_games(model_a, cfg: CTeacherConfig, device,
                      model_b=None, use_amp: bool = True,
                      collect_samples: bool = True,
                      on_samples=None):
    """Drive the C++ Batched MCTS runner with PyTorch GPU inference.

    Returns (samples_np, stats_dict, elapsed_seconds).
    If `on_samples` callback is provided, samples are flushed incrementally
    every few thousand records so memory stays bounded during huge generation runs.
    """
    lib = load_teacher_lib()
    model_a.eval()
    if model_b is not None:
        model_b.eval()

    max_batch = max(1, int(cfg.num_slots) * max(1, int(cfg.leaves_per_game)))
    use_pinned = (isinstance(device, torch.device) and device.type == "cuda") or (
        isinstance(device, str) and device.startswith("cuda")
    )
    if use_pinned:
        obs_host = torch.empty((max_batch, OBS_CHANNELS, BOARD_H, BOARD_W),
                               dtype=torch.float32, pin_memory=True)
        mask_host = torch.empty((max_batch, NUM_ACTIONS),
                                dtype=torch.uint8, pin_memory=True)
        obs_buf = obs_host.numpy()
        mask_buf = mask_host.numpy()
    else:
        obs_host = None
        mask_host = None
        obs_buf = np.empty((max_batch, OBS_CHANNELS, BOARD_H, BOARD_W), dtype=np.float32)
        mask_buf = np.empty((max_batch, NUM_ACTIONS), dtype=np.uint8)
    net_ids_buf = np.empty((max_batch,), dtype=np.int32)
    pol_out_buf = np.empty((max_batch, NUM_ACTIONS), dtype=np.float32)
    wdl_out_buf = np.empty((max_batch, 3), dtype=np.float32)

    pop_chunk = np.empty((8192,), dtype=SAMPLE_DTYPE)
    collected = []

    handle = lib.tmcts_runner_create(ctypes.byref(cfg))
    if not handle:
        raise RuntimeError("tmcts_runner_create failed")

    t0 = time.time()
    try:
        with torch.inference_mode():
            while True:
                bsz = lib.tmcts_runner_collect(
                    handle,
                    obs_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    mask_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    net_ids_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    max_batch,
                )
                if bsz <= 0:
                    if lib.tmcts_runner_all_done(handle):
                        break
                    continue

                if model_b is None or cfg.mode != 1:
                    if use_pinned:
                        obs_t = obs_host[:bsz].to(device, non_blocking=True)
                        mask_t = mask_host[:bsz].to(device, non_blocking=True)
                    else:
                        obs_t = torch.from_numpy(obs_buf[:bsz]).to(device)
                        mask_t = torch.from_numpy(mask_buf[:bsz]).to(device)
                    pol_p, wdl_p = model_a.predict_batched(obs_t, mask_t, use_amp=use_amp)
                    pol_out_buf[:bsz] = pol_p.cpu().numpy()
                    wdl_out_buf[:bsz] = wdl_p.cpu().numpy()
                else:
                    ids = net_ids_buf[:bsz]
                    for nid, mdl in ((0, model_a), (1, model_b)):
                        idx = np.flatnonzero(ids == nid)
                        if idx.size == 0:
                            continue
                        obs_t = torch.from_numpy(obs_buf[idx]).to(device)
                        mask_t = torch.from_numpy(mask_buf[idx]).to(device)
                        pol_p, wdl_p = mdl.predict_batched(obs_t, mask_t, use_amp=use_amp)
                        pol_out_buf[idx] = pol_p.cpu().numpy()
                        wdl_out_buf[idx] = wdl_p.cpu().numpy()

                lib.tmcts_runner_apply(
                    handle,
                    pol_out_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    wdl_out_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    bsz,
                )

                if collect_samples:
                    while True:
                        got = lib.tmcts_runner_pop_samples(
                            handle, pop_chunk.ctypes.data, len(pop_chunk)
                        )
                        if got <= 0:
                            break
                        chunk_copy = pop_chunk[:got].copy()
                        if on_samples is not None:
                            on_samples(chunk_copy)
                        else:
                            collected.append(chunk_copy)

        # Drain any remaining samples after completion.
        if collect_samples:
            while True:
                got = lib.tmcts_runner_pop_samples(
                    handle, pop_chunk.ctypes.data, len(pop_chunk)
                )
                if got <= 0:
                    break
                chunk_copy = pop_chunk[:got].copy()
                if on_samples is not None:
                    on_samples(chunk_copy)
                else:
                    collected.append(chunk_copy)

        st = CTeacherStats()
        lib.tmcts_runner_stats(handle, ctypes.byref(st))
        stats = stats_to_dict(st)
    finally:
        lib.tmcts_runner_destroy(handle)

    elapsed = time.time() - t0
    if collect_samples and on_samples is None:
        samples = np.concatenate(collected, axis=0) if collected else np.empty((0,), dtype=SAMPLE_DTYPE)
    else:
        samples = np.empty((0,), dtype=SAMPLE_DTYPE)
    return samples, stats, elapsed
