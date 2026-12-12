"""Layer-streamed full fine-tune (Milestone B): per-layer weights and optimizer state
live on an EXTERNAL SSD and are streamed in and out per decoder layer.

Correctness first. This file is the code for the streamed step; it makes no speed claims.

Hard rule: every store path is checked with arena.harness.require_external_disk, which
refuses the internal SSD. There is no CLI flag to bypass it. The only bypass is the
Python-level `test_only_internal_tiny=True` of StreamStore, for unit tests: it accepts
only a path inside the system temp directory and caps the bytes the store may write at
TEST_ONLY_CAP_BYTES (16 MiB; the TINY config writes well under 1 MiB per step).

Store layout (one directory, e.g. /Volumes/T9/metal-arena/stream/<run>):

  layer000.w.<slot>.shard   layer 0's weights (model dtype, bf16 by default)
  layer000.o.<slot>.shard   layer 0's optimizer state (8-bit Adam codes + fp32 scales,
                            8-/4-bit Muon momentum, or any optimizer whose state is a
                            tree of arrays)
  ...
  embed.{w,o}.<slot>.shard  norm.{w,o}.<slot>.shard  [lm_head.{w,o}.<slot>.shard]
  manifest.<slot>.json      the commit record of one step
  store.lock                the trainer's lock (see below)

Step-atomic commits (A/B slots). The weights after s optimizer steps are in slot s % 2.
Step s+1 reads slot s % 2 and writes slot (s+1) % 2 only, so the committed step is never
touched while a step runs. When every shard of the step is written (and synced, see
fsync below), manifest.<(s+1)%2>.json is written; that write is the commit. Opening a
store takes the valid manifest with the highest step; a torn manifest (bad JSON or CRC)
falls back to the other one, whose slot is intact. Costs 2x the store size on disk.

Each file is written atomically: data to `<name>.tmp-<pid>`, sync, unlink the old file
of that (uncommitted) slot, rename. The unlink-then-rename avoids rename-over-existing,
which exFAT (the T9 is exFAT) does not promise to do atomically; it is safe because the
slot being written is not referenced by the committed manifest.

fsync policy (`fsync=`):
  "full"  (default) F_FULLFSYNC on every shard and manifest before the rename: the drive
          flushes its own write cache too, so an unplug or power loss after the commit
          loses nothing. macOS fsync() alone does not ask the drive to flush.
  "fsync" os.fsync: survives a process crash and OS-level failures, not necessarily a
          drive power loss.
  "none"  no sync: survives a process crash (the kernel holds the data), not power loss.
The directory is fsync'ed after each rename where the filesystem allows it.

Page cache: every shard file descriptor (read and write) gets F_NOCACHE, so reads come
from the drive, not from RAM cached by an earlier write or read. Without it a step that
re-reads what it just wrote could be served from the unified-memory page cache and the
measured read time would be fake (and the cached pages would compete with training
memory on a 16 GB machine).

Integrity: each shard has a JSON header (name, step, tensors) and the CRC32 of its data
region; the manifest records each shard's CRC. Reads check that the header's CRC equals
the manifest's (catches a stale or mixed-up file) and, with verify=True (default),
recompute the data CRC (catches corruption). Every write also checks the new file's
st_dev against the store directory's device (recorded when require_external_disk
passed), so writes cannot silently land on another volume (for example if the drive is
unmounted and a directory of the same name appears on the internal disk).

The step (StreamTrainer) is LayerwiseTrainer's step (arena/big_ft.py) with the decoder
layers streamed: forward reads layer i's weights, computes, drops them, keeping only the
layer input (activation checkpoint); backward reads layer i's weights + optimizer state,
recomputes, takes gradients, runs the same optimizer update, and writes layer i's new
weights + state back. A background thread reads ahead along the step's read schedule
(double buffering: by default 2 files, i.e. one layer's weights + state) and another
writes back (at most 2 layers queued). The last layer's weights are kept from the
forward for the backward (one read fewer per step). The embedding, final norm and an
untied lm_head (and their optimizer states) stay resident in RAM and are written to the
store each step. One optimizer instance serves every decoder layer: each layer's state
(including its step counter) is swapped in and out, which gives the same updates as one
instance per layer (tests/test_stream_ft.py checks bitwise equality with
LayerwiseTrainer). save_every > 1 is not supported (the segment recompute would need
extra reads).

Gradient accumulation inside the layer loop (StreamTrainer(accum=K)): the batch is split
into K micro-batches; each layer is read once per step and run on all of them, so the
step's I/O does not grow with the tokens per step. accum=1 is the original step.

Direct reads: a shard whose layout this StreamStore already knows (it wrote it, or read
it before) is read straight into MLX buffers: the main thread allocates one mx.empty
array per tensor ahead of the read, and the reader thread fills their memory (unified
memory: the numpy views of those buffers point at the same pages) with one scatter
preadv; there is no numpy -> MLX copy. The first read of a shard after the store is
opened (e.g. the forward of the first resumed step) uses the copy path.

Store lock: an open StreamStore holds an exclusive flock on <store>/store.lock (released
by close() or the process exit), so two trainers can't train one store. lock=False
opens read-only.

Per-step instrumentation (StreamTrainer.last_stats / CLI JSON): step_s, read_stall_s
(main thread waiting for a read), write_stall_s (waiting for the write queue or the end
of step flush + commit), host_copy_s (numpy <-> MLX copies on the main thread),
compute_s (the rest), read_busy_s / write_busy_s (worker threads; fsync_s is the sync
part of write_busy_s), bytes and files read / written (headers, padding and the manifest
included: the bytes that hit the drive, before filesystem overhead), files_read_direct,
tokens, model FLOPs and MFU (arena/mfu.py: model FLOPs / step time / the measured bf16
peak; meaningless with --cpu), read / write MB/s, and projected TB written per day at
this step time. The CLI prints one line per step to stderr with these.

  python -m arena.stream_ft --config 0.6b --store /Volumes/T9/metal-arena/stream/0.6b --init \
      --seq 256 --steps 2
  python -m arena.stream_ft --arith --config 7b      # bytes / RAM / step-time ARITHMETIC tables
  scripts/stream_bench.py                            # the speed phase (refuses below 5 Gb/s)
"""
import argparse
import concurrent.futures as cf
import fcntl
import json
import math
import os
import tempfile
import time
import zlib

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten, tree_map, tree_unflatten

from arena.big_ft import (
    Adam8bit, AdamTyped, LayerwiseTrainer, _call_factory, ce_loss, configs, metal_cce_loss, muon_factory,
)

FORMAT = 1
MAGIC = b"MASHARD1"
ALIGN = 4096  # data region start (page aligned, for uncached I/O)
TALIGN = 64  # tensor alignment inside the data region
TEST_ONLY_CAP_BYTES = 16 * 2**20
FSYNC_MODES = ("full", "fsync", "none")

_DTYPES = {  # name -> (mlx dtype, numpy dtype of the stored bytes)
    "bfloat16": (mx.bfloat16, np.uint16), "float16": (mx.float16, np.float16),
    "float32": (mx.float32, np.float32), "int8": (mx.int8, np.int8), "uint8": (mx.uint8, np.uint8),
    "int16": (mx.int16, np.int16), "uint16": (mx.uint16, np.uint16), "int32": (mx.int32, np.int32),
    "uint32": (mx.uint32, np.uint32), "int64": (mx.int64, np.int64), "uint64": (mx.uint64, np.uint64),
    "bool": (mx.bool_, np.bool_),
}


# "7B (Qwen3 architecture, Qwen2.5-7B dimensions)": the Qwen3 block (q/k RMSNorm, no qkv
# bias) with the sizes of Qwen/Qwen2.5-7B's config.json, checked against the file on
# huggingface.co on 2026-12-12 (hidden 3584, 28 layers, intermediate 18944, 28 heads, 4 KV
# heads, vocab 152064, untied embeddings, rope_theta 1e6, rms_norm_eps 1e-6, max positions
# 131072; head_dim = 3584 / 28 = 128). Random init only (no pretrained weights with these
# exact shapes). Parameter count from these shapes (big_ft.param_counts): 7,615,494,656 =
# 28 layers x 233,053,440 + embedding 544,997,376 + untied lm_head 544,997,376 + final norm
# 3,584 (6.53 B non-embedding). Qwen2.5-7B itself is 7.61 B (qkv biases instead of q/k
# norms: a difference of ~0.2 M).
QWEN3_ARCH_7B = dict(
    model_type="qwen3", hidden_size=3584, num_hidden_layers=28, intermediate_size=18944,
    num_attention_heads=28, num_key_value_heads=4, head_dim=128, rms_norm_eps=1e-6,
    vocab_size=152064, max_position_embeddings=131072, rope_theta=1000000.0,
    tie_word_embeddings=False,
)


def stream_configs():
    """big_ft's configs plus the 7B (defined here so big_ft.py stays untouched)."""
    return dict(configs(), **{"7b": QWEN3_ARCH_7B})


def _dtype_name(dt):
    return str(dt).split(".")[-1]


def _round_up(n, a):
    return (n + a - 1) // a * a


# ---------------------------------------------------------------------------
# Host conversion (MLX <-> numpy)
# ---------------------------------------------------------------------------

def to_host(arrs):
    """[(key, evaluated mx.array)] -> [(key, dtype name, C-contiguous numpy array)].
    Zero-copy where the MLX buffer is contiguous (the numpy array keeps the MLX array
    alive through the buffer protocol; MLX then never updates that buffer in place)."""
    out = []
    for k, a in arrs:
        name = _dtype_name(a.dtype)
        if name not in _DTYPES:
            raise TypeError(f"{k}: unsupported dtype {a.dtype}")
        if name == "bfloat16":
            a = a.view(mx.uint16)
            mx.eval(a)
        n = np.asarray(a)
        if not n.flags.c_contiguous:
            n = n.copy(order="C")  # (np.ascontiguousarray would turn 0-d into 1-d)
        out.append((k, name, n))
    return out


def to_device(items):
    """[(key, dtype name, numpy array or mx.array)] -> {key: mx.array}. numpy arrays are
    copied into MLX memory; mx.arrays (direct reads, see StreamStore.alloc) pass through."""
    out = {}
    for k, name, n in items:
        if isinstance(n, mx.array):
            out[k] = n
            continue
        a = mx.array(n)
        if name == "bfloat16":
            a = a.view(mx.bfloat16)
        out[k] = a
    return out


# ---------------------------------------------------------------------------
# Low-level file I/O (F_NOCACHE, atomic writes)
# ---------------------------------------------------------------------------

def _nocache(fd):
    try:
        fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
        return True
    except (AttributeError, OSError):  # not macOS: no equivalent used here
        return False


def _write_all(fd, mv):
    """Write a whole byte memoryview (tests monkeypatch this to simulate a torn write)."""
    while mv.nbytes:
        n = os.write(fd, mv)
        mv = mv[n:]


def _read_into(fd, mv, offset):
    while mv.nbytes:
        n = os.preadv(fd, [mv], offset)
        if n <= 0:
            raise IOError("short read (truncated shard?)")
        mv, offset = mv[n:], offset + n


_IOV_BATCH = 512  # buffers per preadv call (IOV_MAX is 1024 on macOS)


def _readv_all(fd, mvs, offset):
    """Fill the byte memoryviews `mvs` from consecutive file bytes starting at `offset`
    (scatter read: one preadv per up to _IOV_BATCH buffers, short reads resumed)."""
    mvs = [m for m in mvs if m.nbytes]
    while mvs:
        n = os.preadv(fd, mvs[:_IOV_BATCH], offset)
        if n <= 0:
            raise IOError("short read (truncated shard?)")
        offset += n
        while n and mvs:
            if n >= mvs[0].nbytes:
                n -= mvs[0].nbytes
                mvs.pop(0)
            else:
                mvs[0], n = mvs[0][n:], 0


def _byte_view(n):
    """Writable/readable flat byte memoryview of a C-contiguous numpy array."""
    return memoryview(n.reshape(-1)).cast("B") if n.nbytes else memoryview(b"")


def _sync(fd, mode):
    if mode == "full":
        try:
            fcntl.fcntl(fd, fcntl.F_FULLFSYNC)
            return
        except (AttributeError, OSError):
            pass  # filesystem without F_FULLFSYNC: fall back to fsync
    if mode in ("full", "fsync"):
        os.fsync(fd)


def _sync_dir(path, mode):
    if mode == "none":
        return
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass  # some filesystems refuse fsync on a directory
    finally:
        os.close(fd)


class _Stats:
    def __init__(self):
        self.reset()

    def reset(self):
        self.read_busy_s = self.write_busy_s = self.fsync_s = 0.0
        self.bytes_read = self.bytes_written = self.files_read = self.files_written = 0
        self.files_read_direct = 0  # read straight into MLX buffers (no numpy -> MLX copy)


class StoreLocked(RuntimeError):
    """Another process (or another StreamStore in this one) holds the store's lock."""


LOCK_FILE = "store.lock"


def _acquire_lock(path):
    """Exclusive advisory lock (flock) on <store>/store.lock; returns its fd. The kernel
    drops it when the process exits, so a crash never leaves a stale lock. Checked on
    the T9 (exFAT): a second process gets EWOULDBLOCK."""
    fd = os.open(os.path.join(path, LOCK_FILE), os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        try:
            holder = os.pread(fd, 200, 0).decode(errors="replace").strip() or "?"
        except OSError:
            holder = "?"
        os.close(fd)
        raise StoreLocked(f"store {path} is locked by another trainer ({holder}); "
                          f"two processes must not train one store") from None
    except OSError as e:  # filesystem without flock support: refuse rather than run unlocked
        os.close(fd)
        raise StoreLocked(f"cannot lock {path} ({e}); refusing to train it unlocked") from None
    import socket

    os.ftruncate(fd, 0)
    os.pwrite(fd, f"pid {os.getpid()} on {socket.gethostname()}\n".encode(), 0)
    return fd


# ---------------------------------------------------------------------------
# The store
# ---------------------------------------------------------------------------

class StreamStore:
    """A directory of per-layer shards on an external drive (see the module docstring).

    StreamStore.create(path, meta) makes a new one; StreamStore(path) opens one. Both
    refuse a path that is not on an external drive. test_only_internal_tiny: unit tests
    only; allows a path inside the system temp directory, capped at TEST_ONLY_CAP_BYTES
    written.

    lock: (default) take the store's exclusive lock (see _acquire_lock) for as long as
    this object is open; a second trainer, in this or another process, gets StoreLocked.
    lock=False opens the store read-only (inspection): no cleanup, every write refused.
    direct_read: read shards straight into MLX buffers allocated beforehand (see alloc);
    False: read into numpy, then copy into MLX (to_device)."""

    def __init__(self, path, fsync="full", verify=True, test_only_internal_tiny=False, lock=True,
                 direct_read=True, _create=None):
        if fsync not in FSYNC_MODES:
            raise ValueError(f"fsync must be one of {FSYNC_MODES}")
        self.fsync, self.verify, self.direct_read = fsync, verify, direct_read
        self.cap = TEST_ONLY_CAP_BYTES if test_only_internal_tiny else None
        self.written_total = 0
        self.stats = _Stats()
        self._lock_fd = None
        self.layouts = {}  # file name -> (data start, data bytes, tensors) of what is on disk
        path = os.path.abspath(path)
        if test_only_internal_tiny:
            tmp = os.path.realpath(tempfile.gettempdir())
            real = os.path.realpath(path if os.path.exists(path) else os.path.dirname(path))
            if os.path.commonpath([tmp, real]) != tmp:
                raise SystemExit(f"test_only_internal_tiny store must be inside {tmp} (got {path})")
        else:
            from arena.harness import require_external_disk

            # check before creating anything: the nearest existing ancestor, then the store
            anc = path
            while not os.path.exists(anc):
                anc = os.path.dirname(anc)
            require_external_disk(anc)
        if _create is not None:
            if os.path.exists(os.path.join(path, "manifest.0.json")) or \
                    os.path.exists(os.path.join(path, "manifest.1.json")):
                raise FileExistsError(f"{path} already holds a store (open it to resume)")
            os.makedirs(path, exist_ok=True)
        if not os.path.isdir(path):
            raise FileNotFoundError(f"no store at {path}")
        if not test_only_internal_tiny:
            from arena.harness import require_external_disk

            require_external_disk(path)
        self.path = os.path.realpath(path)
        self.dev = os.stat(self.path).st_dev
        if lock:
            self._lock_fd = _acquire_lock(self.path)
            for f in os.listdir(self.path):  # garbage from an interrupted write
                if ".tmp-" in f:
                    os.unlink(os.path.join(self.path, f))
        try:
            if _create is not None:
                self.meta, self.step, self.has_state, self.crcs = dict(_create), None, {}, {}
            else:
                self._load_manifest()
        except BaseException:
            self.close()
            raise

    @classmethod
    def create(cls, path, meta, **kw):
        return cls(path, _create=meta, **kw)

    @property
    def locked(self):
        return self._lock_fd is not None

    def close(self):
        """Release the lock (the store stays readable through this object)."""
        if self._lock_fd is not None:
            os.close(self._lock_fd)
            self._lock_fd = None

    def __del__(self):
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass

    # --- names ---
    @staticmethod
    def fname(group, kind, slot):
        return f"{group}.{kind}.{slot}.shard"

    def _p(self, f):
        return os.path.join(self.path, f)

    # --- manifest ---
    def _load_manifest(self):
        best = None
        for slot in (0, 1):
            try:
                with open(self._p(f"manifest.{slot}.json")) as fh:
                    doc = json.load(fh)
                body = doc["body"]
                if zlib.crc32(json.dumps(body, sort_keys=True).encode()) != doc["crc32"]:
                    continue
                if body["format"] != FORMAT or body["slot"] != body["step"] % 2 or body["slot"] != slot:
                    continue
            except (OSError, ValueError, KeyError, TypeError):
                continue
            if best is None or body["step"] > best["step"]:
                best = body
        if best is None:
            raise FileNotFoundError(f"no valid manifest in {self.path}")
        self.meta, self.step = best["meta"], best["step"]
        self.has_state, self.crcs = best["has_state"], best["crcs"]

    def commit(self, step, has_state, crcs):
        """Write manifest.<step%2>.json (atomically): the step is committed."""
        body = dict(format=FORMAT, step=step, slot=step % 2, meta=self.meta, has_state=has_state,
                    crcs=crcs)
        doc = json.dumps(dict(body=body, crc32=zlib.crc32(json.dumps(body, sort_keys=True).encode())),
                         indent=1).encode()
        self._atomic_write(f"manifest.{step % 2}.json", [memoryview(doc)])
        self.step, self.has_state, self.crcs = step, dict(has_state), dict(crcs)

    # --- shards ---
    def _atomic_write(self, f, chunks):
        if self._lock_fd is None:
            raise RuntimeError(f"store {self.path} is not locked by this object (opened with lock=False "
                               f"or closed): refusing to write {f}")
        final, tmp = self._p(f), self._p(f + f".tmp-{os.getpid()}")
        nbytes = sum(c.nbytes for c in chunks)
        if self.cap is not None and self.written_total + nbytes > self.cap:
            raise RuntimeError(f"test-only store cap: writing {f} would exceed {self.cap} bytes")
        t0 = time.perf_counter()
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        try:
            if os.fstat(fd).st_dev != self.dev:
                raise SystemExit(f"refusing to write {tmp}: not on the store's (external) volume")
            _nocache(fd)
            for c in chunks:
                _write_all(fd, c)
            t1 = time.perf_counter()
            _sync(fd, self.fsync)
            self.stats.fsync_s += time.perf_counter() - t1
        except BaseException:
            os.close(fd)
            os.unlink(tmp)
            raise
        os.close(fd)
        if os.path.exists(final):
            os.unlink(final)  # the uncommitted slot's old file (see module docstring)
        os.rename(tmp, final)
        _sync_dir(self.path, self.fsync)
        self.written_total += nbytes
        self.stats.bytes_written += nbytes
        self.stats.files_written += 1
        self.stats.write_busy_s += time.perf_counter() - t0

    def write_shard(self, group, kind, slot, step, host_items):
        """host_items: [(key, dtype name, C-contiguous numpy array)] (see to_host).
        Returns (file name, data CRC32)."""
        tensors, off = [], 0
        for k, name, n in host_items:
            tensors.append(dict(key=k, dtype=name, shape=list(n.shape), offset=off, nbytes=int(n.nbytes)))
            off = _round_up(off + n.nbytes, TALIGN)
        data_bytes = off
        crc, pos = 0, 0
        chunks = []
        for t, (_, _, n) in zip(tensors, host_items):
            if t["offset"] > pos:
                pad = memoryview(bytes(t["offset"] - pos))
                crc = zlib.crc32(pad, crc)
                chunks.append(pad)
            mv = memoryview(n.reshape(-1)).cast("B") if n.nbytes else memoryview(b"")
            crc = zlib.crc32(mv, crc)
            chunks.append(mv)
            pos = t["offset"] + t["nbytes"]
        if data_bytes > pos:
            pad = memoryview(bytes(data_bytes - pos))
            crc = zlib.crc32(pad, crc)
            chunks.append(pad)
        f = self.fname(group, kind, slot)
        header = json.dumps(dict(name=f"{group}.{kind}", step=step, data_bytes=data_bytes, crc32=crc,
                                 tensors=tensors)).encode()
        start = _round_up(16 + len(header), ALIGN)
        head = MAGIC + len(header).to_bytes(8, "little") + header + bytes(start - 16 - len(header))
        self.layouts.pop(f, None)
        self._atomic_write(f, [memoryview(head)] + chunks)
        self.layouts[f] = (start, data_bytes, tensors)
        return f, crc

    # --- direct reads into MLX memory ---
    def alloc(self, group, kind, slot):
        """MAIN THREAD ONLY (it calls MLX). If the layout of the shard file is known (this
        object wrote or read it before), allocate one uninitialized MLX array per tensor
        (mx.empty, evaluated) and return (mx arrays, writable numpy views of their
        buffers) for read_shard(dst=...); else None (read_shard then reads into numpy).
        The background reader only writes bytes into those views; it makes no MLX call."""
        lay = self.layouts.get(self.fname(group, kind, slot)) if self.direct_read else None
        if lay is None:
            return None
        arrs = []
        for t in lay[2]:
            dt = _DTYPES[t["dtype"]]
            storage = mx.uint16 if t["dtype"] == "bfloat16" else dt[0]
            arrs.append(mx.empty(tuple(t["shape"]), storage))
        mx.eval(arrs)
        views = [np.asarray(a) for a in arrs]
        for v in views:
            if not (v.flags.writeable and v.flags.c_contiguous):
                return None  # (not expected) fall back to the copy path
        return arrs, views

    @staticmethod
    def as_mlx(items, arrs):
        """read_shard items whose arrays are views of `arrs` (from alloc) -> the same items
        holding the MLX arrays (bf16 storage reinterpreted: a view, no copy). Main thread."""
        out = []
        for (k, name, _), a in zip(items, arrs):
            out.append((k, name, a.view(mx.bfloat16) if name == "bfloat16" else a))
        return out

    def read_shard(self, group, kind, slot, step):
        """-> [(key, dtype name, numpy array view)]; checks name, step and CRC against the
        manifest (and the data CRC if verify)."""
        return self.read_shard_into(group, kind, slot, step, None)[0]

    def read_shard_into(self, group, kind, slot, step, dst):
        """read_shard; dst: None, or the numpy views from alloc(). If the header's tensors
        are the ones alloc() expected, the data is read straight into them (one scatter
        read: tensors and the padding between them, in file order) and the returned
        arrays are those views. Otherwise the shard is read into numpy as without dst.
        -> (items, dst used?). Safe on a worker thread (no MLX calls)."""
        f = self.fname(group, kind, slot)
        t0 = time.perf_counter()
        fd = os.open(self._p(f), os.O_RDONLY)
        used = False
        try:
            _nocache(fd)
            first = np.empty(ALIGN, np.uint8)
            n = os.preadv(fd, [memoryview(first)], 0)
            if n < 16 or bytes(first[:8]) != MAGIC:
                raise IOError(f"{f}: not a shard")
            hlen = int.from_bytes(bytes(first[8:16]), "little")
            if 16 + hlen <= n:
                hb = bytes(first[16:16 + hlen])
            else:
                rest = np.empty(16 + hlen - n, np.uint8)
                _read_into(fd, memoryview(rest), n)
                hb = bytes(first[16:n]) + bytes(rest)
            hdr = json.loads(hb)
            if hdr["name"] != f"{group}.{kind}" or hdr["step"] != step:
                raise IOError(f"{f}: holds {hdr['name']} at step {hdr['step']}, want step {step}")
            want = self.crcs.get(f)
            if want is not None and want != hdr["crc32"]:
                raise IOError(f"{f}: CRC {hdr['crc32']} differs from the manifest's {want}")
            start, tensors = _round_up(16 + hlen, ALIGN), hdr["tensors"]
            lay = self.layouts.get(f)
            if dst is not None and lay is not None and lay[2] == tensors and len(dst) == len(tensors) and \
                    all(v.nbytes == t["nbytes"] for v, t in zip(dst, tensors)):
                mvs, pos = [], 0
                for v, t in zip(dst, tensors):
                    if t["offset"] > pos:
                        mvs.append(memoryview(np.empty(t["offset"] - pos, np.uint8)))
                    mvs.append(_byte_view(v))
                    pos = t["offset"] + t["nbytes"]
                if hdr["data_bytes"] > pos:
                    mvs.append(memoryview(np.empty(hdr["data_bytes"] - pos, np.uint8)))
                _readv_all(fd, mvs, start)
                used = True
            else:
                buf = np.empty(hdr["data_bytes"], np.uint8)
                _read_into(fd, memoryview(buf), start)
        finally:
            os.close(fd)
        if self.verify:
            if used:
                crc = 0
                for m in mvs:
                    crc = zlib.crc32(m, crc)
            else:
                crc = zlib.crc32(memoryview(buf))
            if crc != hdr["crc32"]:
                raise IOError(f"{f}: data CRC mismatch (corrupted)")
        out = []
        for i, t in enumerate(tensors):
            npdt = _DTYPES[t["dtype"]][1]
            if used:
                arr = dst[i]
            else:
                cnt = t["nbytes"] // np.dtype(npdt).itemsize
                arr = np.frombuffer(buf, npdt, cnt, t["offset"]).reshape(t["shape"])
            out.append((t["key"], t["dtype"], arr))
        self.layouts[f] = (start, hdr["data_bytes"], tensors)
        self.stats.bytes_read += start + hdr["data_bytes"]
        self.stats.files_read += 1
        self.stats.files_read_direct += int(used)
        self.stats.read_busy_s += time.perf_counter() - t0
        return out, used


# ---------------------------------------------------------------------------
# Models: lazy init, skeleton
# ---------------------------------------------------------------------------

def _placeholders(module):
    module.update(tree_map(lambda p: mx.zeros((0,), p.dtype), module.parameters()))


def lazy_model(config, dtype=mx.bfloat16, seed=0):
    """build_model's model (same seed -> same values) with nothing evaluated: each layer
    can be evaluated, written and dropped one at a time."""
    from mlx_lm.models.qwen3 import Model, ModelArgs

    mx.random.seed(seed)
    model = Model(ModelArgs(**config))
    model.set_dtype(dtype)
    return model


def _resident_groups(model):
    inner = model.model
    g = {"embed": inner.embed_tokens, "norm": inner.norm}
    if not model.args.tie_word_embeddings:
        g["lm_head"] = model.lm_head
    return g


def init_store(path, config, opt, dtype="bfloat16", seed=0, model=None, **store_kw):
    """Create a store at step 0 from `model` (left unchanged) or, if None, from a lazily
    built random model (build_model's values for `seed`), written one layer at a time.
    No optimizer state is written: step 1 starts every group from a fresh state."""
    meta = dict(config=config, dtype=dtype, opt=opt, seed=seed)
    store = StreamStore.create(path, meta, **store_kw)
    lazy = model is None
    if lazy:
        model = lazy_model(config, getattr(mx, dtype), seed)
    crcs = {}
    for i, layer in enumerate(model.model.layers):
        arrs = tree_flatten(layer.parameters())
        mx.eval([a for _, a in arrs])
        f, c = store.write_shard(f"layer{i:03d}", "w", 0, 0, to_host(arrs))
        crcs[f] = c
        del arrs
        if lazy:
            _placeholders(layer)
    for g, mod in _resident_groups(model).items():
        arrs = tree_flatten(mod.parameters())
        mx.eval([a for _, a in arrs])
        f, c = store.write_shard(g, "w", 0, 0, to_host(arrs))
        crcs[f] = c
    names = [f"layer{i:03d}" for i in range(config["num_hidden_layers"])] + list(_resident_groups(model))
    store.commit(0, {n: False for n in names}, crcs)
    return store


# ---------------------------------------------------------------------------
# Background I/O
# ---------------------------------------------------------------------------

class _Prefetcher:
    """Reads the step's shards in schedule order on one background thread, at most
    `depth` files ahead of the one being consumed (depth 0: read on demand). The
    schedule must be consumed in order (a layer's weights appear twice: forward and
    backward)."""

    def __init__(self, store, pool, schedule, slot, step, depth):
        self.store, self.pool, self.schedule = store, pool, list(schedule)
        self.slot, self.step, self.depth = slot, step, depth
        self.next, self.pos, self.futs = 0, 0, {}

    def _fill(self, upto):  # main thread: alloc() calls MLX
        while self.next < len(self.schedule) and self.next <= upto:
            g, k = self.schedule[self.next]
            dst = self.store.alloc(g, k, self.slot)
            fut = self.pool.submit(self.store.read_shard_into, g, k, self.slot, self.step,
                                   None if dst is None else dst[1])
            self.futs[self.next] = (fut, None if dst is None else dst[0])
            self.next += 1

    def start(self):
        self._fill(self.depth - 1)

    def get(self, key, stats):
        idx = self.pos
        if idx >= len(self.schedule) or self.schedule[idx] != key:
            raise RuntimeError(f"read schedule out of order: want {key}, next is "
                               f"{self.schedule[idx] if idx < len(self.schedule) else None}")
        self.pos += 1
        self._fill(idx)
        t0 = time.perf_counter()
        fut, arrs = self.futs.pop(idx)
        items, used = fut.result()
        stats["read_stall_s"] += time.perf_counter() - t0
        if used:
            items = StreamStore.as_mlx(items, arrs)
        del arrs
        self._fill(idx + self.depth)
        return items

    def cancel(self):
        futs = [f for f, _ in self.futs.values()]
        for f in futs:
            f.cancel()
        for f in futs:
            try:
                f.result()
            except BaseException:  # noqa: BLE001
                pass
        self.futs.clear()


# ---------------------------------------------------------------------------
# The streamed trainer
# ---------------------------------------------------------------------------

class StreamTrainer(LayerwiseTrainer):
    """LayerwiseTrainer.step with the decoder layers (weights + optimizer state) streamed
    from a StreamStore. make_optimizer: as for LayerwiseTrainer; the layer optimizer is
    made once with name "model.layers.0" and shared by every layer (state swapped).
    prefetch: files read ahead (default 2 = one layer's weights + state); 0 = on demand.
    max_pending_writes: layers queued for write-back before the step waits.
    accum: gradient accumulation inside the layer loop. step(inputs [B, T], ...) splits
        the batch into `accum` micro-batches of B / accum sequences. Each layer is read
        once per step and run on every micro-batch (forward: all micro-batches' inputs
        are kept; backward: each micro-batch's recompute + vjp, gradients summed), then
        updated and written once: the step's I/O is the same for any accum, the tokens
        per step grow with it, and per-layer temporaries stay at one micro-batch's size.
        The loss is the mean over all tokens (each micro-batch's mean loss, averaged),
        so the update is the one of a single step on the whole batch, up to fp rounding.
        accum=1 is exactly the original step.
    accum_dtype: dtype of the gradient sums (default float32). The sum is multiplied by
        1/accum and cast to the gradient's own dtype before the clip / update. Held per
        step: one layer's gradients, the final norm's, the head's ([V, D], tied or
        untied) and, for the embedding, only the step's token rows.
    The other options are LayerwiseTrainer's (save_every is fixed at 1)."""

    def __init__(self, store, make_optimizer, loss_fn=ce_loss, clip_norm=None, compile=True,
                 compile_head=False, split_embed=True, layer_vjp="whole", mlp_chunk=None, prefetch=2,
                 max_pending_writes=2, accum=1, accum_dtype=mx.float32):
        from mlx_lm.models.qwen3 import Model, ModelArgs

        self.store = store
        cfg = store.meta["config"]
        self.L = int(cfg["num_hidden_layers"])
        if int(accum) < 1:
            raise ValueError("accum must be >= 1")
        self.accum, self.accum_dtype = int(accum), accum_dtype
        # skeleton: one template layer (placeholders) + the resident groups
        skel = Model(ModelArgs(**dict(cfg, num_hidden_layers=1)))
        skel.set_dtype(getattr(mx, store.meta["dtype"]))
        _placeholders(skel)
        super().__init__(skel, None, loss_fn=loss_fn, clip_norm=clip_norm, compile=compile,
                         compile_head=compile_head, split_embed=split_embed, layer_vjp=layer_vjp,
                         save_every=1, mlp_chunk=mlp_chunk)
        self.make_optimizer = make_optimizer
        self.prefetch, self.max_pending_writes = int(prefetch), int(max_pending_writes)
        self.layer_opt = _call_factory(make_optimizer, "model.layers.0")
        self._fresh_layer_state = dict(self.layer_opt.state)
        self._rgroups = _resident_groups(skel)
        self._rname = {"embed": "model.embed_tokens", "norm": "model.norm", "lm_head": "lm_head"}
        self._rpool = cf.ThreadPoolExecutor(1, thread_name_prefix="stream-read")
        self._wpool = cf.ThreadPoolExecutor(1, thread_name_prefix="stream-write")
        self.last_stats = None
        self._peak = None  # (TFLOP/s, source) of the measured matmul peak, for MFU
        self._load_resident()

    # --- resident groups (embedding, final norm, lm_head) ---
    def _load_state(self, opt, items, fresh):
        st = tree_unflatten(list(to_device(items).items()))
        if "learning_rate" in fresh:
            st["learning_rate"] = fresh["learning_rate"]  # the current run's lr, not the stored one
        opt.state = st

    def _load_resident(self):
        s, slot = self.store.step, self.store.step % 2
        self.opts = {}
        for g, mod in self._rgroups.items():
            w = to_device(self.store.read_shard(g, "w", slot, s))
            mod.update(tree_unflatten(list(w.items())))
            opt = _call_factory(self.make_optimizer, self._rname[g])
            if self.store.has_state[g]:
                self._load_state(opt, self.store.read_shard(g, "o", slot, s), dict(opt.state))
            self.opts[self._rname[g]] = opt
        mx.eval([m.parameters() for m in self._rgroups.values()], [o.state for o in self.opts.values()])
        self.store.stats.reset()

    def close(self):
        """Stop the I/O threads and release the store's lock (the store stays readable)."""
        self._rpool.shutdown(wait=True)
        self._wpool.shutdown(wait=True)
        self.store.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # --- one step ---
    def _schedule(self):
        hs = self.store.has_state
        sched = [(f"layer{i:03d}", "w") for i in range(self.L)]
        for i in reversed(range(self.L)):
            name = f"layer{i:03d}"
            if i != self.L - 1:
                sched.append((name, "w"))
            if hs[name]:
                sched.append((name, "o"))
        return sched

    def _layer_params(self, items):
        d = to_device(items)
        return [d[k] for k in self._keys]

    def step(self, inputs, targets):
        """One streamed training step; commits step store.step + 1. Returns dict(loss,
        grad_norm) like LayerwiseTrainer.step; per-step I/O stats in self.last_stats. On
        any error nothing is committed and the resident groups are reloaded from the
        store (the in-RAM copies may be half updated)."""
        try:
            return self._step(inputs, targets)
        except BaseException:
            for f in getattr(self, "_pending", []):
                try:
                    f.result()
                except BaseException:  # noqa: BLE001
                    pass
            if getattr(self, "_pf", None) is not None:
                self._pf.cancel()
            _placeholders(self._tmpl)
            self._load_resident()
            raise
        finally:
            self._pending, self._pf = [], None

    def _mfu_peak(self):
        if self._peak is None:
            try:
                from arena.mfu import measured_peak_tflops

                self._peak = measured_peak_tflops(self.store.meta["dtype"])
            except Exception:  # noqa: BLE001 (no measured ceilings: MFU is reported as None)
                self._peak = (None, None)
        return self._peak

    def _step(self, inputs, targets):
        store, L, K = self.store, self.L, self.accum
        s = store.step
        rslot, wslot = s % 2, (s + 1) % 2
        B, T = inputs.shape
        if B % K:
            raise ValueError(f"batch {B} is not divisible by accum={K}")
        b = B // K
        xs = [inputs[k * b:(k + 1) * b] for k in range(K)] if K > 1 else [inputs]
        ys = [targets[k * b:(k + 1) * b] for k in range(K)] if K > 1 else [targets]
        adt, inv_k = self.accum_dtype, 1.0 / K

        def acc(a, g):  # running sum in accum_dtype (K > 1 only)
            g = g.astype(adt)
            return g if a is None else a + g

        def mean_as(a, dtype):
            return (a * inv_k).astype(dtype)

        store.stats.reset()
        st = dict(read_stall_s=0.0, write_stall_s=0.0, host_copy_s=0.0)
        t_step = time.perf_counter()
        self._pending = []
        crcs = dict(store.crcs)
        pf = self._pf = _Prefetcher(store, self._rpool, self._schedule(), rslot, s, self.prefetch)
        pf.start()

        def get(key):
            items = pf.get(key, st)
            t0 = time.perf_counter()
            out = self._layer_params(items) if key[1] == "w" else items
            st["host_copy_s"] += time.perf_counter() - t0
            return out

        def submit_write(group, kind, arrs):
            t0 = time.perf_counter()
            host = to_host(arrs)
            st["host_copy_s"] += time.perf_counter() - t0
            self._pending.append(self._wpool.submit(store.write_shard, group, kind, wslot, s + 1, host))
            while sum(not f.done() for f in self._pending) > 2 * self.max_pending_writes:
                t0 = time.perf_counter()
                next(f for f in self._pending if not f.done()).result()
                st["write_stall_s"] += time.perf_counter() - t0

        # ---- forward (as LayerwiseTrainer._run, layers read from the store) ----
        inner, D = self.inner, self.inner.args.hidden_size
        hs = [inner.embed_tokens(x) for x in xs]
        mx.eval(hs)
        saved, keep = [], None  # saved[i]: layer i's input, one per micro-batch
        for i in range(L):
            params = get((f"layer{i:03d}", "w"))
            saved.append(list(hs))
            for k in range(K):
                hs[k] = self._fwd(params, hs[k])
                mx.eval(hs[k])
            if i == L - 1:
                keep = params
            del params

        head_W = inner.embed_tokens.weight if self.tied else self.model.lm_head.weight
        split_opt = self._split_embed_opt()
        ids_nps = [np.array(x.reshape(-1)).astype(np.int64) for x in xs]
        rows = np.unique(np.concatenate(ids_nps)) if (split_opt is not None or K > 1) else None
        dW_rows_k = []  # K > 1 with split_opt: each micro-batch's head gradient at `rows`
        if K == 1:
            loss, dh, dnorm, dW = self._head(hs[0], self._flat(inner.norm), head_W, ys[0])
            dhs = [dh]
            del dh
        else:
            loss = dnorm = dW = None
            dhs = []
            for k in range(K):
                l_k, dh_k, dn_k, dW_k = self._head(hs[k], self._flat(inner.norm), head_W, ys[k])
                hs[k] = None
                loss = acc(loss, l_k)
                dnorm = [acc(None if dnorm is None else a, g) for a, g in zip(dnorm or [None] * len(dn_k), dn_k)]
                dW = acc(dW, dW_k)
                if split_opt is not None:
                    dW_rows_k.append(dW_k[mx.array(rows)])
                mx.eval(loss, dh_k, dnorm, dW, dW_rows_k)
                dhs.append(dh_k)
                del l_k, dh_k, dn_k, dW_k
            gdt = head_W.dtype
            loss = loss * inv_k
            dnorm = [mean_as(a, w.dtype) for a, w in zip(dnorm, self._flat(inner.norm))]
            dW = mean_as(dW, gdt)
        del hs
        sq = mx.array(0.0, mx.float32)

        def finish(name, module, keys_or_tree, grads, apply):
            nonlocal sq
            tree = keys_or_tree if grads is None else tree_unflatten(list(zip(keys_or_tree, grads)))
            leaves = [g for _, g in tree_flatten(tree)]
            gsq = sum((self._sumsq(g) for g in leaves), mx.array(0.0))
            sq = sq + gsq
            if self.clip_norm is not None:
                scale = mx.minimum(1.0, self.clip_norm / (mx.sqrt(gsq) + 1e-6))
                tree = tree_unflatten([(k, (g * scale).astype(g.dtype)) for k, g in tree_flatten(tree)])
            return apply(module, tree)

        def _apply(opt, module, grads):
            if hasattr(opt, "update_inplace") and getattr(opt, "inplace", True):
                opt.update_inplace(module, grads)
            else:
                opt.update(module, grads)
            return [module.parameters(), opt.state]

        def resident_apply(name):
            return lambda module, grads: _apply(self.opts[name], module, grads)

        def layer_apply(module, grads):
            return _apply(self.layer_opt, module, grads)

        mx.eval(loss, dhs, dnorm, dW, finish("model.norm", inner.norm, self._norm_keys, dnorm,
                                             resident_apply("model.norm")), sq)
        del head_W, dnorm
        if not self.tied:
            mx.eval(finish("lm_head", self.model.lm_head, {"weight": dW}, None, resident_apply("lm_head")), sq)
            dW = None
        elif split_opt is not None:
            sq = sq + self._sumsq_rows_except(dW, rows)
            if K == 1:
                dW_rows = dW[mx.array(rows)]
                mx.eval(dW_rows, sq)
            else:
                mx.eval(sq)
            split_opt.begin_rows_update(inner.embed_tokens, dW, rows)
            del dW
            dW = None

        # ---- backward: read, recompute, update, write back ----
        has_state = dict(store.has_state)
        for i in reversed(range(L)):
            name = f"layer{i:03d}"
            params = keep if i == L - 1 else get((name, "w"))
            keep = None
            opt = self.layer_opt
            if has_state[name]:
                items = get((name, "o"))
                t0 = time.perf_counter()
                self._load_state(opt, items, self._fresh_layer_state)
                st["host_copy_s"] += time.perf_counter() - t0
                del items
            else:
                opt.state = dict(self._fresh_layer_state)
            xi = saved[i]
            saved[i] = None
            if K == 1:
                dx, grads = self._layer_backward(params, xi[0], dhs[0])
                dhs[0] = dx
                del dx
            else:
                gsum = None
                for k in range(K):
                    dx, g_k = self._layer_backward(params, xi[k], dhs[k])
                    xi[k] = None
                    gsum = [acc(None if gsum is None else a, g) for a, g in zip(gsum or [None] * len(g_k), g_k)]
                    mx.eval(dx, gsum)
                    dhs[k] = dx
                    gdts = [g.dtype for g in g_k]
                    del dx, g_k
                grads = [mean_as(a, dt) for a, dt in zip(gsum, gdts)]
                del gsum
            del xi
            self._tmpl.update(tree_unflatten(list(zip(self._keys, params))))
            del params  # only the template holds the old weights now (in-place update)
            out = finish(f"model.layers.{i}", self._tmpl, self._keys, grads, layer_apply)
            del grads
            mx.eval(dhs, out, sq)
            del out
            new_w = tree_flatten(self._tmpl.parameters())
            new_o = tree_flatten(opt.state)
            _placeholders(self._tmpl)
            opt.state = {}
            submit_write(name, "w", new_w)
            submit_write(name, "o", new_o)
            del new_w, new_o
            has_state[name] = True

        if split_opt is not None:
            if K == 1:
                inv = mx.array(np.searchsorted(rows, ids_nps[0]))
                g_rows = dW_rows.at[inv].add(dhs[0].reshape(-1, D).astype(dW_rows.dtype))
                del dW_rows
            else:
                gsum, gdt = None, dW_rows_k[0].dtype
                for k in range(K):
                    inv = mx.array(np.searchsorted(rows, ids_nps[k]))
                    gsum = acc(gsum, dW_rows_k[k].at[inv].add(dhs[k].reshape(-1, D).astype(gdt)))
                    dW_rows_k[k] = dhs[k] = None
                    mx.eval(gsum)
                g_rows = mean_as(gsum, gdt)
                del gsum
            del dhs
            sq = sq + self._sumsq(g_rows)
            mx.eval(g_rows, sq)
            split_opt.finish_rows_update(inner.embed_tokens, g_rows)
            mx.eval(inner.embed_tokens.parameters(), split_opt.state, sq)
        else:
            E = inner.embed_tokens.weight
            shape, dtype = E.shape, E.dtype
            del E
            if K == 1:
                ids = inputs.reshape(-1)
                base = dW if self.tied else mx.zeros(shape, dtype)
                gE = base.at[ids].add(dhs[0].reshape(-1, D).astype(base.dtype))
                del dW, base, dhs
            else:
                # the lookup gradient of the step's token rows only, summed over micro-batches
                gsum = None
                for k in range(K):
                    inv = mx.array(np.searchsorted(rows, ids_nps[k]))
                    part = mx.zeros((rows.size, D), dtype).at[inv].add(dhs[k].reshape(-1, D).astype(dtype))
                    gsum = acc(gsum, part)
                    dhs[k] = None
                    mx.eval(gsum)
                    del part
                base = dW if self.tied else mx.zeros(shape, dtype)
                gE = base.at[mx.array(rows)].add(mean_as(gsum, dtype))
                del dW, base, dhs, gsum
            mx.eval(finish("model.embed_tokens", inner.embed_tokens, {"weight": gE}, None,
                           resident_apply("model.embed_tokens")), sq)
            del gE

        # ---- resident groups to the store, flush, commit ----
        for g, mod in self._rgroups.items():
            submit_write(g, "w", tree_flatten(mod.parameters()))
            submit_write(g, "o", tree_flatten(self.opts[self._rname[g]].state))
            has_state[g] = True
        t0 = time.perf_counter()
        for f in self._pending:
            fn, c = f.result()
            crcs[fn] = c
        self._pending = []
        store.commit(s + 1, has_state, crcs)
        st["write_stall_s"] += time.perf_counter() - t0
        loss_v, gn = loss.item(), math.sqrt(sq.item())
        step_s = time.perf_counter() - t_step
        ss = store.stats
        from arena.mfu import step_flops

        flops = step_flops("full", T, B, store.meta["config"])
        peak, peak_src = self._mfu_peak()
        self.last_stats = dict(
            step=s + 1, step_s=step_s, compute_s=step_s - st["read_stall_s"] - st["write_stall_s"] - st["host_copy_s"],
            read_stall_s=st["read_stall_s"], write_stall_s=st["write_stall_s"], host_copy_s=st["host_copy_s"],
            read_busy_s=ss.read_busy_s, write_busy_s=ss.write_busy_s, fsync_s=ss.fsync_s,
            bytes_read=ss.bytes_read, bytes_written=ss.bytes_written, files_read=ss.files_read,
            files_written=ss.files_written, files_read_direct=ss.files_read_direct,
            tokens=B * T, accum=K, micro_batch=b, model_flops=flops,
            device=str(mx.default_device()),
            mfu=(flops / step_s / (peak * 1e12)) if peak else None, mfu_peak_tflops=peak, mfu_peak_source=peak_src,
            read_MBps=ss.bytes_read / step_s / 1e6, write_MBps=ss.bytes_written / step_s / 1e6,
            io_MBps=(ss.bytes_read + ss.bytes_written) / step_s / 1e6,
            projected_TB_written_per_day=ss.bytes_written / step_s * 86400 / 1e12)
        return dict(loss=loss_v, grad_norm=gn)

    # --- inspection (tests) ---
    def read_layer(self, i, kind="w"):
        """Layer i's committed weights (kind "w", flat dict) or optimizer state tree ("o")."""
        s = self.store.step
        d = to_device(self.store.read_shard(f"layer{i:03d}", kind, s % 2, s))
        return d if kind == "w" else tree_unflatten(list(d.items()))


# ---------------------------------------------------------------------------
# Arithmetic (NOT measured): bytes per step, resident RAM, step-time bounds, wear
# ---------------------------------------------------------------------------

OPT_NAMES = ["adam8", "adam_bf16", "adam_fp32", "muon8", "muon4"]


def opt_factory(name, lr=1e-5, compile=True, stochastic=False, fused=None):
    """(group name) or () -> optimizer for --opt `name` (the CLI's choices)."""
    return {
        "adam8": lambda: Adam8bit(lr, stochastic=stochastic, compile=compile, fused=fused),
        "adam_bf16": lambda: AdamTyped(lr, state_dtype=mx.bfloat16, compile=compile),
        "adam_fp32": lambda: AdamTyped(lr, state_dtype=mx.float32, compile=compile),
        "muon8": muon_factory(lr, "int8_linear", compile=compile),
        "muon4": muon_factory(lr, "int4_linear", compile=compile),
    }[name]


def _file_bytes(arrs):
    """Bytes write_shard puts on disk for [(key, array)] (header page(s) + aligned data);
    from shapes only (the arrays are never evaluated)."""
    tensors, off = [], 0
    for k, a in arrs:
        tensors.append(dict(key=k, dtype=_dtype_name(a.dtype), shape=list(a.shape), offset=off, nbytes=int(a.nbytes)))
        off = _round_up(off + a.nbytes, TALIGN)
    header = json.dumps(dict(name="layer000.w", step=10**9, data_bytes=off, crc32=4294967295, tensors=tensors))
    return _round_up(16 + len(header), ALIGN) + off


def shard_arithmetic(cfg, opt, dtype=mx.bfloat16):
    """Exact on-disk bytes of each shard of a store for `cfg` / `opt`, from a lazily built
    model and lazily initialized optimizer states (nothing is evaluated or allocated)."""
    from mlx_lm.models.qwen3 import Model, ModelArgs

    model = Model(ModelArgs(**dict(cfg, num_hidden_layers=1)))
    model.set_dtype(dtype)
    make = opt_factory(opt, compile=False)
    groups = dict(layer=("model.layers.0", model.model.layers[0]), **{
        g: (n, m) for g, (n, m) in {"embed": ("model.embed_tokens", model.model.embed_tokens),
                                    "norm": ("model.norm", model.model.norm),
                                    "lm_head": ("lm_head", getattr(model, "lm_head", None))}.items()
        if m is not None and not (g == "lm_head" and cfg["tie_word_embeddings"])})
    out = {}
    for g, (name, mod) in groups.items():
        o = _call_factory(make, name)
        o.init(mod.parameters())
        w = tree_flatten(mod.parameters())
        st = tree_flatten(o.state)
        out[g] = dict(w=_file_bytes(w), o=_file_bytes(st), params=sum(a.size for _, a in w))
    return out


def stream_arithmetic(cfg, opt, tokens=(2048, 4096, 8192, 16384), micro_tokens=2048, inflight=3,
                      bandwidths=(34e6, 1e9, 2e9), mfus=(1.0, 0.3), peak_tflops=None, accum_bytes=4):
    """Per-step bytes, resident RAM and step-time bounds BY ARITHMETIC (not measured).
    inflight: layers whose weights + state are in RAM at once (computing + read-ahead +
    queued write-backs; the defaults prefetch=2, max_pending_writes=2 allow up to 4).
    Activations: the saved layer inputs (L x tokens x D x 2 B) plus, per micro-batch of
    micro_tokens, one copy of the head's logits (n x V x 2 B) and ~9 [n, F] bf16 MLP vjp
    temporaries (big_ft's one-shot vjp; layer_vjp='split' + mlp_chunk lowers it). Gradient
    sums (accum > 1): one layer + the head in accum_bytes per element. Ignores the MLX
    allocator cache, compiled kernels, attention temporaries, Python and the OS."""
    from arena.mfu import measured_peak_tflops, step_flops

    sh = shard_arithmetic(cfg, opt)
    L, D, V, F = cfg["num_hidden_layers"], cfg["hidden_size"], cfg["vocab_size"], cfg["intermediate_size"]
    res = [g for g in sh if g != "layer"]
    lw, lo = sh["layer"]["w"], sh["layer"]["o"]
    read = (2 * L - 1) * lw + L * lo
    write = L * (lw + lo) + sum(sh[g]["w"] + sh[g]["o"] for g in res)
    resident = sum(sh[g]["w"] + sh[g]["o"] for g in res)
    if peak_tflops is None:
        peak_tflops = measured_peak_tflops("bfloat16")[0]
    rows = []
    for N in tokens:
        n = min(N, micro_tokens)
        K = max(1, N // n)
        act = L * N * D * 2 + n * V * 2 + 9 * n * F * 2
        acc = (sh["layer"]["params"] + V * D) * accum_bytes if K > 1 else 0
        ram = resident + inflight * (lw + lo) + act + acc
        fl = step_flops("full", N, 1, cfg)
        comp = {m: fl / (peak_tflops * 1e12 * m) for m in mfus}
        bw = {}
        for B in bandwidths:
            io = (read + write) / B
            lo_s = max(io, comp[min(mfus)])
            bw[B] = dict(io_s=io, step_s_overlap=lo_s, step_s_serial=io + comp[min(mfus)],
                         TB_per_day=write * 86400 / lo_s / 1e12)
        rows.append(dict(tokens=N, micro_tokens=n, accum=K, ram=ram, act=act, acc=acc, flops=fl, compute_s=comp,
                         bw=bw))
    return dict(shards=sh, read=read, write=write, resident=resident, inflight_bytes=inflight * (lw + lo),
                rows=rows, peak_tflops=peak_tflops, mfus=mfus, bandwidths=bandwidths)


def arithmetic_report(cfg_name, opts=("adam8", "muon8", "muon4"), **kw):
    """Markdown tables of stream_arithmetic (labelled arithmetic)."""
    from arena.big_ft import param_counts

    cfg = stream_configs()[cfg_name]
    G = 1e9
    pc = param_counts(cfg)
    lines = [f"**{cfg_name}: {pc['total']:,} parameters from the shapes** (arithmetic, not measured)", ""]
    lines += ["| optimizer | layer w + state per layer (GB) | resident: embed/head/norm w + state (GB) | "
              "read / step (GB) | written / step (GB) |", "|---|---|---|---|---|"]
    reps = {o: stream_arithmetic(cfg, o, **kw) for o in opts}
    for o, r in reps.items():
        s = r["shards"]["layer"]
        lines.append(f"| {o} | {s['w'] / G:.3f} + {s['o'] / G:.3f} | {r['resident'] / G:.2f} | "
                     f"{r['read'] / G:.1f} | {r['write'] / G:.1f} |")
    r0 = next(iter(reps.values()))
    lines += ["", f"RAM resident set while streaming (GB; {kw.get('inflight', 3)} layers in flight; micro-batch "
              f"{r0['rows'][0]['micro_tokens']} tokens; fp32 gradient sums when accum > 1):", "",
              "| optimizer | " + " | ".join(f"{x['tokens'] // 1024}k tokens" for x in r0["rows"]) + " |",
              "|---|" + "---|" * len(r0["rows"])]
    for o, r in reps.items():
        lines.append(f"| {o} | " + " | ".join(f"{x['ram'] / G:.1f}" for x in r["rows"]) + " |")
    lines += ["", "of which activations (saved inputs + one micro-batch's head logits and MLP vjp temporaries) | "
              + " | ".join(f"{x['act'] / G:.2f}" for x in r0["rows"]) + " ; gradient sums | "
              + " | ".join(f"{x['acc'] / G:.2f}" for x in r0["rows"]), ""]
    m_lo = min(r0["mfus"])
    lines += [f"Step-time bounds (s): I/O = (read + written) / bandwidth; compute = model FLOPs / "
              f"({r0['peak_tflops']:.2f} TFLOP/s measured bf16 peak x MFU); 'overlap' = max(I/O, compute at "
              f"{m_lo:.0%} MFU), 'serial' = their sum. TB/day = written per step x steps per day at the overlap "
              f"bound (the fastest step, i.e. the most wear).", ""]
    for o, r in reps.items():
        hdr = "| tokens | compute @100% / @{:.0%} MFU | ".format(m_lo) + " | ".join(
            f"{b / 1e9:g} GB/s: I/O, overlap-serial, TB/day" for b in r["bandwidths"]) + " |"
        lines += [f"*{o}*", "", hdr, "|---|---|" + "---|" * len(r["bandwidths"])]
        for x in r["rows"]:
            cells = [f"{x['bw'][b]['io_s']:.0f}, {x['bw'][b]['step_s_overlap']:.0f}-{x['bw'][b]['step_s_serial']:.0f}, "
                     f"{x['bw'][b]['TB_per_day']:.1f}" for b in r["bandwidths"]]
            lines.append(f"| {x['tokens'] // 1024}k | {x['compute_s'][1.0]:.0f} / {x['compute_s'][m_lo]:.0f} | "
                         + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def make_opt_factory(a):
    return opt_factory(a.opt, a.lr, compile=a.compile, stochastic=a.stochastic,
                       fused={"auto": None, "on": True, "off": False}[a.fused])


def _env():
    import platform
    import subprocess

    try:
        chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                              timeout=5).stdout.strip()
    except Exception:  # noqa: BLE001
        chip = None
    try:
        import mlx_lm

        mlx_lm_v = mlx_lm.__version__
    except Exception:  # noqa: BLE001
        mlx_lm_v = None
    return dict(chip=chip, macos=platform.mac_ver()[0], mlx=mx.__version__, mlx_lm=mlx_lm_v,
                python=platform.python_version())


def run(a):
    if a.cpu:
        mx.set_default_device(mx.cpu)
    else:
        from mlx_lm.utils import maybe_set_recommended_wired_limit

        maybe_set_recommended_wired_limit()
    if a.attn == "ours":
        from arena.train_step import use_our_attention

        use_our_attention(a.attn_config, a.attn_module)
    skw = dict(fsync=a.fsync, verify=a.verify, direct_read=a.direct_read)
    out = dict(config=a.config, store=a.store, opt=a.opt, seq=a.seq, batch=a.batch, accum=a.accum,
               tokens_per_step=a.seq * a.batch * a.accum, fsync=a.fsync, prefetch=a.prefetch,
               max_pending_writes=a.max_pending_writes, verify=a.verify, direct_read=a.direct_read,
               loss=a.loss, layer_vjp=a.layer_vjp, mlp_chunk=a.mlp_chunk, cpu=a.cpu, tag=a.tag,
               env=_env(), time=time.strftime("%Y-%m-%dT%H:%M:%S"))
    if a.init:
        t0 = time.perf_counter()
        store = init_store(a.store, stream_configs()[a.config], a.opt, dtype=a.dtype, seed=a.seed, **skw)
        out["init"] = dict(seconds=time.perf_counter() - t0, bytes_written=store.stats.bytes_written,
                           files_written=store.stats.files_written)
    else:
        store = StreamStore(a.store, **skw)
        if store.meta["opt"] != a.opt:
            raise SystemExit(f"store was trained with --opt {store.meta['opt']}, not {a.opt}")
    cfg = store.meta["config"]
    loss_fn = ce_loss if a.loss == "ce" else metal_cce_loss("arena." + a.loss)
    trainer = StreamTrainer(store, make_opt_factory(a), loss_fn=loss_fn, clip_norm=a.clip_norm,
                            compile=a.compile, split_embed=a.split_embed, layer_vjp=a.layer_vjp,
                            mlp_chunk=a.mlp_chunk, prefetch=a.prefetch, max_pending_writes=a.max_pending_writes,
                            accum=a.accum, accum_dtype=getattr(mx, a.accum_dtype))
    from arena.harness import phys_footprint, swapped_out_bytes

    sw0 = swapped_out_bytes()
    steps = []
    with trainer:
        for _ in range(a.steps):
            mx.random.seed(a.data_seed + store.step)  # same batch for a step whether resumed or not
            batch = mx.random.randint(0, cfg["vocab_size"], (a.batch * a.accum, a.seq + 1))
            r = trainer.step(batch[:, :-1], batch[:, 1:])
            x = dict(r, **trainer.last_stats)
            steps.append(x)
            import sys

            mfu = f"{x['mfu']:.1%}" if x["mfu"] is not None else "n/a"
            print(f"[stream] step {x['step']}: {x['step_s']:.2f} s ({x['tokens']} tokens, accum {x['accum']}) "
                  f"loss {x['loss']:.4f}  MFU {mfu} ({x['device']})  read {x['read_MBps']:.0f} MB/s "
                  f"write {x['write_MBps']:.0f} MB/s  stalls r/w {x['read_stall_s']:.2f}/{x['write_stall_s']:.2f} s"
                  f"  projected {x['projected_TB_written_per_day']:.2f} TB written/day", file=sys.stderr, flush=True)
    store.close()
    sw1 = swapped_out_bytes()
    out.update(steps=steps, store_step=store.step, peak_bytes=mx.get_peak_memory(),
               footprint_peak_bytes=(phys_footprint() or (None, None))[1],
               swapped_out_bytes=(sw1 - sw0) if sw0 is not None and sw1 is not None else None,
               bytes_written_total=sum(x["bytes_written"] for x in steps) + out.get("init", {}).get("bytes_written", 0),
               status="ok")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--config", default="0.6b", choices=["tiny", "0.6b", "1.7b", "3b", "7b"])
    p.add_argument("--store", help="store directory; must be on an EXTERNAL drive (required unless --arith)")
    p.add_argument("--arith", action="store_true",
                   help="print the bytes / RAM / step-time ARITHMETIC tables for --config and exit (no store, no GPU)")
    p.add_argument("--init", action="store_true", help="create a new store (random init) first")
    p.add_argument("--opt", default="adam8", choices=OPT_NAMES)
    p.add_argument("--loss", default="ce", choices=["ce", "cce", "cce_dev"])
    p.add_argument("--attn", default="mlx", choices=["mlx", "ours"])
    p.add_argument("--attn-module", default="attention")
    p.add_argument("--attn-config", default="")
    p.add_argument("--seq", type=int, default=256)
    p.add_argument("--batch", type=int, default=1, help="sequences per micro-batch")
    p.add_argument("--accum", type=int, default=1,
                   help="micro-batches per step (gradient accumulation inside the layer loop); "
                        "tokens per step = seq x batch x accum")
    p.add_argument("--accum-dtype", default="float32", choices=["float32", "bfloat16"])
    p.add_argument("--steps", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--dtype", default="bfloat16", help="weights dtype (--init only)")
    p.add_argument("--seed", type=int, default=0, help="init seed (--init only)")
    p.add_argument("--data-seed", type=int, default=1234)
    p.add_argument("--fsync", default="full", choices=list(FSYNC_MODES))
    p.add_argument("--prefetch", type=int, default=2, help="shard files read ahead (0 = on demand)")
    p.add_argument("--max-pending-writes", type=int, default=2, help="layers queued for write-back")
    p.add_argument("--no-direct-read", dest="direct_read", action="store_false",
                   help="read into numpy and copy into MLX (default: read straight into MLX buffers)")
    p.add_argument("--no-verify", dest="verify", action="store_false", help="skip data CRC checks on read")
    p.add_argument("--clip-norm", type=float, default=None)
    p.add_argument("--stochastic", action="store_true")
    p.add_argument("--fused", default="auto", choices=["auto", "on", "off"])
    p.add_argument("--no-compile", dest="compile", action="store_false")
    p.add_argument("--no-split-embed", dest="split_embed", action="store_false")
    p.add_argument("--layer-vjp", default="whole", choices=["whole", "split"])
    p.add_argument("--mlp-chunk", type=int, default=None)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--jsonl", default=None, help="also append the result line to this file")
    p.add_argument("--tag", default=None, help="free-form label stored in the result line")
    a = p.parse_args()
    if a.arith:
        mx.set_default_device(mx.cpu)  # nothing is evaluated; never touch the GPU
        print(arithmetic_report(a.config))
        return
    if not a.store:
        p.error("--store is required (unless --arith)")
    out = run(a)
    line = json.dumps(out)
    print(line)
    if a.jsonl:
        os.makedirs(os.path.dirname(os.path.abspath(a.jsonl)), exist_ok=True)
        with open(a.jsonl, "a") as fh:
            fh.write(line + "\n")


if __name__ == "__main__":
    main()
