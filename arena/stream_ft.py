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
                            or any optimizer whose state is a tree of arrays)
  ...
  embed.{w,o}.<slot>.shard  norm.{w,o}.<slot>.shard  [lm_head.{w,o}.<slot>.shard]
  manifest.<slot>.json      the commit record of one step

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
extra reads); gradient accumulation inside the layer loop is not implemented (a batch of
B sequences is supported directly).

Per-step instrumentation (StreamTrainer.last_stats / CLI JSON): step_s, read_stall_s
(main thread waiting for a read), write_stall_s (waiting for the write queue or the end
of step flush + commit), host_copy_s (numpy <-> MLX copies on the main thread),
compute_s (the rest), read_busy_s / write_busy_s (worker threads; fsync_s is the sync
part of write_busy_s), bytes and files read / written (headers, padding and the manifest
included: the bytes that hit the drive, before filesystem overhead).

  python -m arena.stream_ft --config 0.6b --store /Volumes/T9/metal-arena/stream/0.6b --init \
      --seq 256 --steps 2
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
    """[(key, dtype name, numpy array)] -> {key: mx.array} (copies into MLX memory)."""
    out = {}
    for k, name, n in items:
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


# ---------------------------------------------------------------------------
# The store
# ---------------------------------------------------------------------------

class StreamStore:
    """A directory of per-layer shards on an external drive (see the module docstring).

    StreamStore.create(path, meta) makes a new one; StreamStore(path) opens one. Both
    refuse a path that is not on an external drive. test_only_internal_tiny: unit tests
    only; allows a path inside the system temp directory, capped at TEST_ONLY_CAP_BYTES
    written."""

    def __init__(self, path, fsync="full", verify=True, test_only_internal_tiny=False, _create=None):
        if fsync not in FSYNC_MODES:
            raise ValueError(f"fsync must be one of {FSYNC_MODES}")
        self.fsync, self.verify = fsync, verify
        self.cap = TEST_ONLY_CAP_BYTES if test_only_internal_tiny else None
        self.written_total = 0
        self.stats = _Stats()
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
        for f in os.listdir(self.path):  # garbage from an interrupted write
            if ".tmp-" in f:
                os.unlink(os.path.join(self.path, f))
        if _create is not None:
            self.meta, self.step, self.has_state, self.crcs = dict(_create), None, {}, {}
        else:
            self._load_manifest()

    @classmethod
    def create(cls, path, meta, **kw):
        return cls(path, _create=meta, **kw)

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
        self._atomic_write(f, [memoryview(head)] + chunks)
        return f, crc

    def read_shard(self, group, kind, slot, step):
        """-> [(key, dtype name, numpy array view)]; checks name, step and CRC against the
        manifest (and the data CRC if verify)."""
        f = self.fname(group, kind, slot)
        t0 = time.perf_counter()
        fd = os.open(self._p(f), os.O_RDONLY)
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
            buf = np.empty(hdr["data_bytes"], np.uint8)
            _read_into(fd, memoryview(buf), _round_up(16 + hlen, ALIGN))
        finally:
            os.close(fd)
        if self.verify and zlib.crc32(memoryview(buf)) != hdr["crc32"]:
            raise IOError(f"{f}: data CRC mismatch (corrupted)")
        out = []
        for t in hdr["tensors"]:
            npdt = _DTYPES[t["dtype"]][1]
            cnt = t["nbytes"] // np.dtype(npdt).itemsize
            out.append((t["key"], t["dtype"],
                        np.frombuffer(buf, npdt, cnt, t["offset"]).reshape(t["shape"])))
        self.stats.bytes_read += _round_up(16 + hlen, ALIGN) + hdr["data_bytes"]
        self.stats.files_read += 1
        self.stats.read_busy_s += time.perf_counter() - t0
        return out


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

    def _fill(self, upto):
        while self.next < len(self.schedule) and self.next <= upto:
            g, k = self.schedule[self.next]
            self.futs[self.next] = self.pool.submit(self.store.read_shard, g, k, self.slot, self.step)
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
        items = self.futs.pop(idx).result()
        stats["read_stall_s"] += time.perf_counter() - t0
        self._fill(idx + self.depth)
        return items

    def cancel(self):
        for f in self.futs.values():
            f.cancel()
        for f in self.futs.values():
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
    The other options are LayerwiseTrainer's (save_every is fixed at 1)."""

    def __init__(self, store, make_optimizer, loss_fn=ce_loss, clip_norm=None, compile=True,
                 compile_head=False, split_embed=True, layer_vjp="whole", mlp_chunk=None, prefetch=2,
                 max_pending_writes=2):
        from mlx_lm.models.qwen3 import Model, ModelArgs

        self.store = store
        cfg = store.meta["config"]
        self.L = int(cfg["num_hidden_layers"])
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
        self._rpool.shutdown(wait=True)
        self._wpool.shutdown(wait=True)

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

    def _step(self, inputs, targets):
        store, L = self.store, self.L
        s = store.step
        rslot, wslot = s % 2, (s + 1) % 2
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
        h = inner.embed_tokens(inputs)
        mx.eval(h)
        saved, keep = [], None
        for i in range(L):
            params = get((f"layer{i:03d}", "w"))
            saved.append(h)
            h = self._fwd(params, h)
            mx.eval(h)
            if i == L - 1:
                keep = params
            del params

        head_W = inner.embed_tokens.weight if self.tied else self.model.lm_head.weight
        loss, dh, dnorm, dW = self._head(h, self._flat(inner.norm), head_W, targets)
        del h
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

        def resident_apply(name):
            def apply(module, grads):
                opt = self.opts[name]
                if hasattr(opt, "update_inplace"):
                    opt.update_inplace(module, grads)
                else:
                    opt.update(module, grads)
                return [module.parameters(), opt.state]
            return apply

        def layer_apply(module, grads):
            opt = self.layer_opt
            if hasattr(opt, "update_inplace"):
                opt.update_inplace(module, grads)
            else:
                opt.update(module, grads)
            return [module.parameters(), opt.state]

        split_opt = self._split_embed_opt()
        mx.eval(loss, dh, dnorm, dW, finish("model.norm", inner.norm, self._norm_keys, dnorm,
                                            resident_apply("model.norm")), sq)
        del head_W, dnorm
        if not self.tied:
            mx.eval(finish("lm_head", self.model.lm_head, {"weight": dW}, None, resident_apply("lm_head")), sq)
            dW = None
        elif split_opt is not None:
            ids_np = np.array(inputs.reshape(-1)).astype(np.int64)
            rows = np.unique(ids_np)
            sq = sq + self._sumsq_rows_except(dW, rows)
            dW_rows = dW[mx.array(rows)]
            mx.eval(dW_rows, sq)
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
            x = saved[i]
            saved[i] = None
            dx, grads = self._layer_backward(params, x, dh)
            del x
            self._tmpl.update(tree_unflatten(list(zip(self._keys, params))))
            del params  # only the template holds the old weights now (in-place update)
            out = finish(f"model.layers.{i}", self._tmpl, self._keys, grads, layer_apply)
            del grads
            mx.eval(dx, out, sq)
            del out
            dh = dx
            new_w = tree_flatten(self._tmpl.parameters())
            new_o = tree_flatten(opt.state)
            _placeholders(self._tmpl)
            opt.state = {}
            submit_write(name, "w", new_w)
            submit_write(name, "o", new_o)
            del new_w, new_o
            has_state[name] = True

        ids = inputs.reshape(-1)
        dh = dh.reshape(-1, D)
        if split_opt is not None:
            inv = mx.array(np.searchsorted(rows, ids_np))
            g_rows = dW_rows.at[inv].add(dh.astype(dW_rows.dtype))
            del dW_rows, dh
            sq = sq + self._sumsq(g_rows)
            mx.eval(g_rows, sq)
            split_opt.finish_rows_update(inner.embed_tokens, g_rows)
            mx.eval(inner.embed_tokens.parameters(), split_opt.state, sq)
        else:
            E = inner.embed_tokens.weight
            shape, dtype = E.shape, E.dtype
            del E
            base = dW if self.tied else mx.zeros(shape, dtype)
            gE = base.at[ids].add(dh.astype(base.dtype))
            del dW, base, dh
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
        self.last_stats = dict(
            step=s + 1, step_s=step_s, compute_s=step_s - st["read_stall_s"] - st["write_stall_s"] - st["host_copy_s"],
            read_stall_s=st["read_stall_s"], write_stall_s=st["write_stall_s"], host_copy_s=st["host_copy_s"],
            read_busy_s=ss.read_busy_s, write_busy_s=ss.write_busy_s, fsync_s=ss.fsync_s,
            bytes_read=ss.bytes_read, bytes_written=ss.bytes_written, files_read=ss.files_read,
            files_written=ss.files_written)
        return dict(loss=loss_v, grad_norm=gn)

    # --- inspection (tests) ---
    def read_layer(self, i, kind="w"):
        """Layer i's committed weights (kind "w", flat dict) or optimizer state tree ("o")."""
        s = self.store.step
        d = to_device(self.store.read_shard(f"layer{i:03d}", kind, s % 2, s))
        return d if kind == "w" else tree_unflatten(list(d.items()))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def make_opt_factory(a):
    return {
        "adam8": lambda: Adam8bit(a.lr, stochastic=a.stochastic, compile=a.compile,
                                  fused={"auto": None, "on": True, "off": False}[a.fused]),
        "adam_bf16": lambda: AdamTyped(a.lr, state_dtype=mx.bfloat16, compile=a.compile),
        "adam_fp32": lambda: AdamTyped(a.lr, state_dtype=mx.float32, compile=a.compile),
        "muon8": muon_factory(a.lr, "int8_linear", compile=a.compile),
    }[a.opt]


def run(a):
    if a.cpu:
        mx.set_default_device(mx.cpu)
    if a.attn == "ours":
        from arena.train_step import use_our_attention

        use_our_attention(a.attn_config, a.attn_module)
    skw = dict(fsync=a.fsync, verify=a.verify)
    out = dict(config=a.config, store=a.store, opt=a.opt, seq=a.seq, batch=a.batch, fsync=a.fsync,
               prefetch=a.prefetch, verify=a.verify,
               note="correctness phase: I/O numbers are recorded, not benchmarks")
    if a.init:
        t0 = time.perf_counter()
        store = init_store(a.store, configs()[a.config], a.opt, dtype=a.dtype, seed=a.seed, **skw)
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
                            mlp_chunk=a.mlp_chunk, prefetch=a.prefetch)
    from arena.harness import phys_footprint, swapped_out_bytes

    sw0 = swapped_out_bytes()
    steps = []
    with trainer:
        for _ in range(a.steps):
            mx.random.seed(a.data_seed + store.step)  # same batch for a step whether resumed or not
            batch = mx.random.randint(0, cfg["vocab_size"], (a.batch, a.seq + 1))
            r = trainer.step(batch[:, :-1], batch[:, 1:])
            steps.append(dict(r, **trainer.last_stats))
    sw1 = swapped_out_bytes()
    out.update(steps=steps, store_step=store.step, peak_bytes=mx.get_peak_memory(),
               footprint_peak_bytes=(phys_footprint() or (None, None))[1],
               swapped_out_bytes=(sw1 - sw0) if sw0 is not None and sw1 is not None else None,
               bytes_written_total=sum(x["bytes_written"] for x in steps) + out.get("init", {}).get("bytes_written", 0),
               status="ok")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--config", default="0.6b", choices=["tiny", "0.6b", "1.7b", "3b"])
    p.add_argument("--store", required=True, help="store directory; must be on an EXTERNAL drive")
    p.add_argument("--init", action="store_true", help="create a new store (random init) first")
    p.add_argument("--opt", default="adam8", choices=["adam8", "adam_bf16", "adam_fp32", "muon8"])
    p.add_argument("--loss", default="ce", choices=["ce", "cce", "cce_dev"])
    p.add_argument("--attn", default="mlx", choices=["mlx", "ours"])
    p.add_argument("--attn-module", default="attention")
    p.add_argument("--attn-config", default="")
    p.add_argument("--seq", type=int, default=256)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--steps", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--dtype", default="bfloat16", help="weights dtype (--init only)")
    p.add_argument("--seed", type=int, default=0, help="init seed (--init only)")
    p.add_argument("--data-seed", type=int, default=1234)
    p.add_argument("--fsync", default="full", choices=list(FSYNC_MODES))
    p.add_argument("--prefetch", type=int, default=2, help="shard files read ahead (0 = on demand)")
    p.add_argument("--no-verify", dest="verify", action="store_false", help="skip data CRC checks on read")
    p.add_argument("--clip-norm", type=float, default=None)
    p.add_argument("--stochastic", action="store_true")
    p.add_argument("--fused", default="auto", choices=["auto", "on", "off"])
    p.add_argument("--no-compile", dest="compile", action="store_false")
    p.add_argument("--no-split-embed", dest="split_embed", action="store_false")
    p.add_argument("--layer-vjp", default="whole", choices=["whole", "split"])
    p.add_argument("--mlp-chunk", type=int, default=None)
    p.add_argument("--cpu", action="store_true")
    print(json.dumps(run(p.parse_args())))


if __name__ == "__main__":
    main()
