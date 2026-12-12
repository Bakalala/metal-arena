"""arena/stream_ft.py on the CPU: the layer-streamed trainer gives bitwise the same
weights, optimizer state and losses as big_ft's in-RAM LayerwiseTrainer; it refuses the
internal disk; interrupted writes and torn manifests leave the committed step intact;
resume from the store continues exactly.

Stores here are TINY (well under 1 MiB per step) and live in pytest's tmp directory
through StreamStore's test_only_internal_tiny override (capped at 16 MiB written). The
one test that touches the external drive skips unless /Volumes/T9/metal-arena exists."""
import os
import shutil
import sys

import mlx.core as mx

_PREV_DEVICE = mx.default_device()
mx.set_default_device(mx.cpu)  # GPU timing queues may be running: never touch the GPU here

import pytest  # noqa: E402
from mlx.utils import tree_flatten, tree_unflatten  # noqa: E402

import arena.stream_ft as sf  # noqa: E402
from arena.big_ft import TINY, Adam8bit, AdamTyped, LayerwiseTrainer, build_model, muon_factory  # noqa: E402

mx.set_default_device(_PREV_DEVICE)

T9 = "/Volumes/T9/metal-arena"
LR = 1e-2


@pytest.fixture(autouse=True, scope="module")
def _cpu_only():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(prev)


def cfg(tied=True, layers=3):
    return dict(TINY, tie_word_embeddings=tied, num_hidden_layers=layers)


def batch(step, B=2, T=16):
    mx.random.seed(1000 + step)
    b = mx.random.randint(0, TINY["vocab_size"], (B, T + 1))
    return b[:, :-1], b[:, 1:]


FACTORIES = {
    "adam8": lambda: (lambda: Adam8bit(LR)),
    "adam8_stoch": lambda: (lambda: Adam8bit(LR, stochastic=True)),
    "adam_fp32": lambda: (lambda: AdamTyped(LR, state_dtype=mx.float32)),
    "muon8": lambda: muon_factory(LR),
    "muon4": lambda: muon_factory(LR, "int4_linear"),
}


def flat(tree):
    return dict(tree_flatten(tree))


def assert_same(a, b, what):
    a, b = flat(a), flat(b)
    assert set(a) == set(b), (what, sorted(set(a) ^ set(b)))
    for k in a:
        assert a[k].dtype == b[k].dtype and a[k].shape == b[k].shape, (what, k)
        assert mx.array_equal(a[k], b[k]).item(), (what, k)


def make_pair(tmp_path, c, opt, dtype, trainer_kw, stream_kw=None, name="s", store_kw=None):
    """(in-RAM LayerwiseTrainer, its model, StreamTrainer) from the same seed-0 init."""
    model = build_model(c, getattr(mx, dtype))
    ref = LayerwiseTrainer(model, FACTORIES[opt](), **trainer_kw)
    store = sf.init_store(str(tmp_path / name), c, opt, dtype=dtype, model=build_model(c, getattr(mx, dtype)),
                          test_only_internal_tiny=True, **(store_kw or {}))
    st = sf.StreamTrainer(store, FACTORIES[opt](), **trainer_kw, **(stream_kw or {}))
    return ref, model, st


def check_equal(ref, model, st, L):
    for i in range(L):
        assert_same(model.model.layers[i].parameters(), st.read_layer(i, "w"), f"layer {i} weights")
        assert_same(ref.opts[f"model.layers.{i}"].state, st.read_layer(i, "o"), f"layer {i} opt state")
    assert_same(model.model.embed_tokens.parameters(), st.inner.embed_tokens.parameters(), "embed")
    assert_same(model.model.norm.parameters(), st.inner.norm.parameters(), "norm")
    for name, opt in st.opts.items():
        assert_same(ref.opts[name].state, opt.state, f"{name} opt state")
    if not model.args.tie_word_embeddings:
        assert_same(model.lm_head.parameters(), st.model.lm_head.parameters(), "lm_head")
    # the resident groups as committed on the store
    s = st.store.step
    for g, mod in sf._resident_groups(model).items():
        stored = sf.to_device(st.store.read_shard(g, "w", s % 2, s))
        assert_same(mod.parameters(), tree_unflatten(list(stored.items())), f"stored {g}")


CASES = [
    # (id, tied, opt, dtype, trainer kwargs, stream kwargs)
    ("tied-adam8-bf16", True, "adam8", "bfloat16", {}, {}),
    ("tied-adam8-bf16-noprefetch", True, "adam8", "bfloat16", {}, dict(prefetch=0, max_pending_writes=1)),
    ("untied-adam8-split-clip", False, "adam8", "float32", dict(layer_vjp="split", mlp_chunk=8, clip_norm=0.5), {}),
    ("tied-adamfp32-nosplitembed", True, "adam_fp32", "float32", dict(split_embed=False), dict(prefetch=5)),
    ("tied-adam8-stochastic", True, "adam8_stoch", "bfloat16", {}, {}),
    ("tied-muon8-bf16", True, "muon8", "bfloat16", {}, {}),
    ("tied-muon4-bf16", True, "muon4", "bfloat16", {}, {}),
    ("untied-muon4-bf16", False, "muon4", "bfloat16", {}, {}),
    ("tied-adam8-bf16-copyread", True, "adam8", "bfloat16", {}, dict(_store=dict(direct_read=False))),
]


@pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
def test_matches_layerwise_trainer_bitwise(tmp_path, case):
    _, tied, opt, dtype, kw, skw = case
    c = cfg(tied)
    skw = dict(skw)
    ref, model, st = make_pair(tmp_path, c, opt, dtype, kw, skw, store_kw=skw.pop("_store", None))
    with st:
        for step in range(3):
            x, y = batch(step)
            r = ref.step(x, y)
            s = st.step(x, y)
            assert s["loss"] == r["loss"] and s["grad_norm"] == r["grad_norm"], (step, r, s)
            assert st.store.step == step + 1
        check_equal(ref, model, st, c["num_hidden_layers"])


def test_resume_from_store(tmp_path):
    c = cfg()
    ref, model, st = make_pair(tmp_path, c, "adam8", "bfloat16", {})
    for step in range(2):
        st.step(*batch(step))
    st.close()
    store = sf.StreamStore(str(tmp_path / "s"), test_only_internal_tiny=True)
    assert store.step == 2
    with sf.StreamTrainer(store, FACTORIES["adam8"]()) as st2:
        st2.step(*batch(2))
        for step in range(3):
            ref.step(*batch(step))
        check_equal(ref, model, st2, c["num_hidden_layers"])


def test_interrupted_write_keeps_committed_step(tmp_path, monkeypatch):
    c = cfg()
    ref, model, st = make_pair(tmp_path, c, "adam8", "bfloat16", {})
    with st:
        st.step(*batch(0))
        ref.step(*batch(0))
        before = {f: open(os.path.join(st.store.path, f), "rb").read()
                  for f in os.listdir(st.store.path) if f.endswith(".1.shard") or f.startswith("manifest")}
        real, calls = sf._write_all, {"n": 0}

        def torn(fd, mv):  # a write of step 2's first file dies halfway
            calls["n"] += 1
            if calls["n"] == 9:
                real(fd, mv[: mv.nbytes // 2])
                raise OSError("simulated interruption")
            real(fd, mv)

        monkeypatch.setattr(sf, "_write_all", torn)
        with pytest.raises(OSError, match="simulated"):
            st.step(*batch(1))
        monkeypatch.setattr(sf, "_write_all", real)
        assert st.store.step == 1
        assert not [f for f in os.listdir(st.store.path) if ".tmp-" in f]
        after = {f: open(os.path.join(st.store.path, f), "rb").read() for f in before}
        assert after == before  # committed slot and manifests untouched
        reopened = sf.StreamStore(str(tmp_path / "s"), test_only_internal_tiny=True, lock=False)
        assert reopened.step == 1
        check_equal(ref, model, st, c["num_hidden_layers"])  # resident groups reloaded too
        # the same trainer retries the step, and the result is the uninterrupted one
        st.step(*batch(1))
        ref.step(*batch(1))
        check_equal(ref, model, st, c["num_hidden_layers"])


def test_killed_writer_leftovers_are_ignored(tmp_path):
    """A process killed mid-write leaves a .tmp file, or (between unlink and rename) no
    file for an uncommitted slot; garbage in an uncommitted slot is overwritten."""
    c = cfg()
    ref, model, st = make_pair(tmp_path, c, "adam8", "bfloat16", {})
    st.step(*batch(0))
    ref.step(*batch(0))
    st.close()
    p = st.store.path
    open(os.path.join(p, "layer001.w.0.shard.tmp-99999"), "wb").write(b"partial")
    open(os.path.join(p, "layer002.w.0.shard"), "wb").write(b"garbage")  # slot 0 is uncommitted
    os.unlink(os.path.join(p, "layer000.w.0.shard"))
    store = sf.StreamStore(p, test_only_internal_tiny=True)
    assert not [f for f in os.listdir(p) if ".tmp-" in f]
    with sf.StreamTrainer(store, FACTORIES["adam8"]()) as st2:
        st2.step(*batch(1))
        ref.step(*batch(1))
        check_equal(ref, model, st2, c["num_hidden_layers"])


def test_torn_manifest_falls_back_to_previous_step(tmp_path):
    c = cfg()
    ref, model, st = make_pair(tmp_path, c, "adam8", "bfloat16", {})
    with st:
        st.step(*batch(0))
        st.step(*batch(1))
    p = st.store.path
    m = os.path.join(p, "manifest.0.json")  # step 2's commit record
    data = open(m, "rb").read()
    open(m, "wb").write(data[: len(data) // 2])
    store = sf.StreamStore(p, test_only_internal_tiny=True)
    assert store.step == 1
    with sf.StreamTrainer(store, FACTORIES["adam8"]()) as st2:
        ref.step(*batch(0))
        check_equal(ref, model, st2, c["num_hidden_layers"])


def test_corrupted_shard_is_detected(tmp_path):
    c = cfg()
    _, _, st = make_pair(tmp_path, c, "adam8", "bfloat16", {})
    with st:
        st.step(*batch(0))
        f = os.path.join(st.store.path, "layer001.o.1.shard")
        b = bytearray(open(f, "rb").read())
        b[-100] ^= 0xFF
        open(f, "wb").write(bytes(b))
        with pytest.raises(IOError, match="CRC"):
            st.step(*batch(1))
        assert st.store.step == 1


def test_lazy_init_matches_build_model(tmp_path):
    c = cfg()
    store = sf.init_store(str(tmp_path / "s"), c, "adam8", dtype="bfloat16", seed=3, test_only_internal_tiny=True)
    model = build_model(c, mx.bfloat16, seed=3)
    for i, layer in enumerate(model.model.layers):
        d = sf.to_device(store.read_shard(f"layer{i:03d}", "w", 0, 0))
        assert_same(layer.parameters(), tree_unflatten(list(d.items())), f"layer {i}")
    d = sf.to_device(store.read_shard("embed", "w", 0, 0))
    assert mx.array_equal(d["weight"], model.model.embed_tokens.weight).item()


def test_step_stats_count_the_files(tmp_path):
    c = cfg()
    _, _, st = make_pair(tmp_path, c, "adam8", "bfloat16", {})
    with st:
        st.step(*batch(0))
        st.step(*batch(1))
        s = st.last_stats
    L = c["num_hidden_layers"]
    p = st.store.path
    # step 2 wrote slot 0: 2 files per layer + 2 per resident group (embed, norm) + manifest
    wrote = [f for f in os.listdir(p) if f.endswith(".0.shard")] + ["manifest.0.json"]
    assert s["files_written"] == len(wrote) == 2 * L + 4 + 1
    assert s["bytes_written"] == sum(os.path.getsize(os.path.join(p, f)) for f in wrote)
    # read: every layer's weights twice except the last (kept from the forward), every state once
    read = [f"layer{i:03d}.w.1.shard" for i in range(L)] + [f"layer{i:03d}.w.1.shard" for i in range(L - 1)] \
        + [f"layer{i:03d}.o.1.shard" for i in range(L)]
    assert s["files_read"] == len(read)
    assert s["bytes_read"] == sum(os.path.getsize(os.path.join(p, f)) for f in read)
    for k in ("step_s", "compute_s", "read_stall_s", "write_stall_s", "host_copy_s"):
        assert s[k] >= 0
    # every read went straight into MLX buffers (the layouts are known from the writes)
    assert s["files_read_direct"] == s["files_read"]
    # per-step rates and wear projection
    assert s["tokens"] == 2 * 16 and s["accum"] == 1
    assert s["read_MBps"] == pytest.approx(s["bytes_read"] / s["step_s"] / 1e6)
    assert s["write_MBps"] == pytest.approx(s["bytes_written"] / s["step_s"] / 1e6)
    assert s["projected_TB_written_per_day"] == pytest.approx(s["bytes_written"] / s["step_s"] * 86400 / 1e12)
    from arena.mfu import step_flops

    assert s["model_flops"] == step_flops("full", 16, 2, c)
    if s["mfu"] is not None:
        assert s["mfu"] == pytest.approx(s["model_flops"] / s["step_s"] / (s["mfu_peak_tflops"] * 1e12))


# --- the internal-disk refusal ---

@pytest.mark.skipif(sys.platform != "darwin", reason="require_external_disk checks macOS volumes")
def test_refuses_internal_disk(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="refusing"):
        sf.StreamStore.create(str(tmp_path / "s"), dict(config=cfg()))
    with pytest.raises(SystemExit, match="refusing"):
        sf.init_store(str(tmp_path / "s2"), cfg(), "adam8")
    assert not os.path.exists(tmp_path / "s") and not os.path.exists(tmp_path / "s2")
    with pytest.raises(SystemExit, match="refusing"):
        sf.StreamStore(str(tmp_path))  # opening, too
    with pytest.raises(SystemExit, match="refusing"):
        monkeypatch.setattr(sys, "argv", ["stream_ft", "--config", "tiny", "--store", str(tmp_path / "s3"), "--init", "--cpu"])
        sf.main()
    assert not os.path.exists(tmp_path / "s3")


def test_test_only_override_is_confined(tmp_path):
    home_path = os.path.join(os.path.expanduser("~"), "metal-arena-stream-should-not-exist")
    with pytest.raises(SystemExit, match="inside"):
        sf.StreamStore.create(home_path, dict(config=cfg()), test_only_internal_tiny=True)
    assert not os.path.exists(home_path)
    import numpy as np

    store = sf.StreamStore.create(str(tmp_path / "s"), dict(config=cfg()), test_only_internal_tiny=True)
    big = np.zeros(sf.TEST_ONLY_CAP_BYTES + 1, np.uint8)
    with pytest.raises(RuntimeError, match="cap"):
        store.write_shard("x", "w", 0, 0, [("a", "uint8", big)])
    assert os.listdir(store.path) == [sf.LOCK_FILE]


@pytest.mark.skipif(not os.path.isdir(T9), reason=f"external drive not mounted at {T9}")
def test_tiny_store_on_external_drive():
    path = os.path.join(T9, f"pytest-stream-{os.getpid()}")
    try:
        c = cfg()
        model = build_model(c, mx.bfloat16)
        ref = LayerwiseTrainer(model, FACTORIES["adam8"]())
        store = sf.init_store(path, c, "adam8", model=build_model(c, mx.bfloat16))
        with sf.StreamTrainer(store, FACTORIES["adam8"]()) as st:
            st.step(*batch(0))
            ref.step(*batch(0))
            check_equal(ref, model, st, c["num_hidden_layers"])
    finally:
        shutil.rmtree(path, ignore_errors=True)


# --- gradient accumulation inside the layer loop ---

ACCUM_BITWISE = [
    # (id, tied, opt, dtype, trainer kwargs)
    ("tied-adam8-bf16-splitembed", True, "adam8", "bfloat16", {}),
    ("untied-adam8-bf16", False, "adam8", "bfloat16", {}),
    ("untied-adamfp32-split-clip", False, "adam_fp32", "float32", dict(layer_vjp="split", mlp_chunk=8, clip_norm=0.5)),
    ("tied-muon8-bf16", True, "muon8", "bfloat16", {}),
    ("untied-muon4-bf16", False, "muon4", "bfloat16", {}),
]


@pytest.mark.parametrize("case", ACCUM_BITWISE, ids=[c[0] for c in ACCUM_BITWISE])
def test_accum_of_identical_micro_batches_is_bitwise_one_step(tmp_path, case):
    """accum=2 over two copies of a batch == one LayerwiseTrainer step on that batch,
    bitwise: each micro-batch gives exactly the same gradient g, the fp32 sum g + g and
    the scale by 1/2 are exact, so any mistake in the accumulation (a missing or doubled
    micro-batch, a wrong scale, a wrong embedding row, a micro-batch paired with the wrong
    saved input or cotangent) shows up as a bit difference."""
    _, tied, opt, dtype, kw = case
    c = cfg(tied)
    ref, model, st = make_pair(tmp_path, c, opt, dtype, kw, dict(accum=2))
    with st:
        for step in range(3):
            x, y = batch(step)
            r = ref.step(x, y)
            s = st.step(mx.concatenate([x, x]), mx.concatenate([y, y]))
            assert s["loss"] == r["loss"] and s["grad_norm"] == r["grad_norm"], (step, r, s)
            assert st.last_stats["accum"] == 2 and st.last_stats["tokens"] == 2 * x.size
        check_equal(ref, model, st, c["num_hidden_layers"])


def _max_diff(a, b, rel):
    """Largest |a - b| over the tensors of two trees (divided by max |b| per tensor if rel)."""
    a, b = flat(a), flat(b)
    assert set(a) == set(b)
    worst = 0.0
    for k in a:
        x, y = a[k].astype(mx.float32), b[k].astype(mx.float32)
        d = mx.abs(x - y).max().item()
        worst = max(worst, d / (mx.abs(y).max().item() + 1e-12) if rel else d)
    return worst


ACCUM_TOL = [
    # (id, tied, opt, accum, B, trainer kwargs)
    ("tied-sgd-k2", True, "sgd", 2, 4, {}),
    ("untied-sgd-k4", False, "sgd", 4, 4, {}),
    ("tied-sgd-k2-nosplitembed", True, "sgd", 2, 4, dict(split_embed=False)),
    ("tied-adamfp32-k2", True, "adam_fp32_eps", 2, 4, {}),
    ("untied-adamfp32-k3-splitvjp", False, "adam_fp32_eps", 3, 6, dict(layer_vjp="split", mlp_chunk=8)),
]


@pytest.mark.parametrize("case", ACCUM_TOL, ids=[c[0] for c in ACCUM_TOL])
def test_accum_matches_one_big_batch_step(tmp_path, case):
    """accum=K over K different micro-batches == one in-RAM LayerwiseTrainer step on the
    whole batch (the same mean loss over all tokens), up to fp32 rounding: the sums run in
    a different order, so this is a tolerance test (fp32 weights and states, CPU). With
    plain SGD the update is linear in the gradient, so the weights compare the gradients
    directly; fp32 Adam checks the optimizer state path too (with eps = 1e-4: Adam's
    update lr * m / (sqrt(v) + eps) turns a rounding-size gradient difference at g ~ 0
    into up to lr * |dg| / eps, which at the default eps = 1e-8 is a sizeable fraction of
    a step for the few elements with g ~ 0; 1e-4 keeps that amplification at 100x)."""
    import mlx.optimizers as optim

    _, tied, opt, K, B, kw = case
    c = cfg(tied)
    factories = dict(FACTORIES, sgd=lambda: (lambda: optim.SGD(LR)),
                     adam_fp32_eps=lambda: (lambda: AdamTyped(LR, state_dtype=mx.float32, eps=1e-4)))
    model = build_model(c, mx.float32)
    ref = LayerwiseTrainer(model, factories[opt](), **kw)
    store = sf.init_store(str(tmp_path / "s"), c, opt, dtype="float32", model=build_model(c, mx.float32),
                          test_only_internal_tiny=True)
    with sf.StreamTrainer(store, factories[opt](), accum=K, **kw) as st:
        for step in range(3):
            x, y = batch(step, B=B)
            r, s = ref.step(x, y), st.step(x, y)
            assert s["loss"] == pytest.approx(r["loss"], rel=1e-5, abs=1e-6)
            assert s["grad_norm"] == pytest.approx(r["grad_norm"], rel=1e-4)
        # SGD: w - lr * g, so the weights compare the gradients (relative 1e-5); Adam: every
        # weight within 0.1% of one step's size (lr) of the big-batch result
        rel, tol = (True, 1e-5) if opt == "sgd" else (False, 1e-3 * LR)
        L = c["num_hidden_layers"]
        for i in range(L):
            assert _max_diff(st.read_layer(i, "w"), model.model.layers[i].parameters(), rel) < tol, i
        assert _max_diff(st.inner.embed_tokens.parameters(), model.model.embed_tokens.parameters(), rel) < tol
        assert _max_diff(st.inner.norm.parameters(), model.model.norm.parameters(), rel) < tol
        if not tied:
            assert _max_diff(st.model.lm_head.parameters(), model.lm_head.parameters(), rel) < tol


def test_accum_changes_tokens_not_io(tmp_path):
    """The step's file traffic is the same for accum=1 and accum=4 (4x the tokens)."""
    c = cfg()
    stats = {}
    for K in (1, 4):
        store = sf.init_store(str(tmp_path / f"s{K}"), c, "adam8", model=build_model(c, mx.bfloat16),
                              test_only_internal_tiny=True)
        with sf.StreamTrainer(store, FACTORIES["adam8"](), accum=K) as st:
            for step in range(2):
                x, y = batch(step, B=K)
                st.step(x, y)
            stats[K] = st.last_stats
    for k in ("files_read", "files_written", "bytes_read"):
        assert stats[1][k] == stats[4][k], k
    assert stats[4]["tokens"] == 4 * stats[1]["tokens"]
    with pytest.raises(ValueError, match="divisible"):
        store = sf.StreamStore(str(tmp_path / "s4"), test_only_internal_tiny=True)
        with sf.StreamTrainer(store, FACTORIES["adam8"](), accum=4) as st:
            st.step(*batch(5, B=3))


# --- the store lock ---

def test_store_lock_same_process(tmp_path):
    c = cfg()
    store = sf.init_store(str(tmp_path / "s"), c, "adam8", test_only_internal_tiny=True)
    with pytest.raises(sf.StoreLocked, match="locked"):
        sf.StreamStore(str(tmp_path / "s"), test_only_internal_tiny=True)
    ro = sf.StreamStore(str(tmp_path / "s"), test_only_internal_tiny=True, lock=False)  # inspection is fine
    assert ro.step == 0 and not ro.locked
    with pytest.raises(RuntimeError, match="not locked"):
        ro.commit(1, ro.has_state, ro.crcs)
    with sf.StreamTrainer(store, FACTORIES["adam8"]()) as st:
        st.step(*batch(0))
    store.close()  # released: another trainer may open it now
    again = sf.StreamStore(str(tmp_path / "s"), test_only_internal_tiny=True)
    assert again.locked and again.step == 1
    again.close()


def test_store_lock_other_process(tmp_path):
    import subprocess

    c = cfg()
    store = sf.init_store(str(tmp_path / "s"), c, "adam8", test_only_internal_tiny=True)
    code = ("import sys, mlx.core as mx; mx.set_default_device(mx.cpu)\n"
            "import arena.stream_ft as sf\n"
            "try:\n    sf.StreamStore(sys.argv[1], test_only_internal_tiny=True)\n"
            "except sf.StoreLocked as e:\n    print('LOCKED', e); sys.exit(3)\n"
            "print('OPENED')\n")
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    r = subprocess.run([sys.executable, "-c", code, store.path], capture_output=True, text=True, cwd=root,
                       timeout=120)
    assert r.returncode == 3 and "LOCKED" in r.stdout and f"pid {os.getpid()}" in r.stdout, (r.stdout, r.stderr)
    store.close()
    r = subprocess.run([sys.executable, "-c", code, store.path], capture_output=True, text=True, cwd=root,
                       timeout=120)
    assert r.returncode == 0 and "OPENED" in r.stdout, (r.stdout, r.stderr)


# --- direct reads, configs, arithmetic ---

def test_direct_read_roundtrip_all_dtypes(tmp_path):
    import numpy as np

    store = sf.StreamStore.create(str(tmp_path / "s"), dict(config=cfg()), test_only_internal_tiny=True)
    arrs = [("a.bf16", mx.arange(37).astype(mx.bfloat16).reshape(1, 37)), ("b.f32", mx.array(3.5)),
            ("c.i8", mx.array([-3, 4, 5], mx.int8)), ("d.u64", mx.array(7, mx.uint64)),
            ("e.empty", mx.zeros((0, 4), mx.float32)), ("f.bool", mx.array([True, False, True])),
            ("g.u8", mx.arange(200).astype(mx.uint8).reshape(10, 20))]
    mx.eval([a for _, a in arrs])
    store.crcs = {}
    f, crc = store.write_shard("grp", "w", 0, 0, sf.to_host(arrs))
    store.crcs[f] = crc
    a_m, views = store.alloc("grp", "w", 0)
    items, used = store.read_shard_into("grp", "w", 0, 0, views)
    assert used and all(np.shares_memory(n, v) for (_, _, n), v in zip(items, views) if v.nbytes)
    got = sf.to_device(sf.StreamStore.as_mlx(items, a_m))
    for k, a in arrs:
        assert got[k].dtype == a.dtype and got[k].shape == a.shape and mx.array_equal(got[k], a).item(), k
    # a corrupted byte is caught on the direct path too
    p = os.path.join(store.path, f)
    b = bytearray(open(p, "rb").read())
    b[sf.ALIGN + 3] ^= 0xFF
    open(p, "wb").write(bytes(b))
    with pytest.raises(IOError, match="CRC"):
        store.read_shard_into("grp", "w", 0, 0, store.alloc("grp", "w", 0)[1])


def test_7b_config_and_arithmetic():
    from arena.big_ft import param_counts

    c7 = sf.stream_configs()["7b"]
    pc = param_counts(c7)
    assert pc["total"] == 7_615_494_656 and pc["layer"] == 233_053_440
    assert c7["hidden_size"] // c7["num_attention_heads"] == c7["head_dim"]
    sh = sf.shard_arithmetic(c7, "muon4")  # lazy: nothing evaluated
    assert sh["layer"]["params"] == pc["layer"] and "lm_head" in sh
    a = sf.stream_arithmetic(c7, "adam8", tokens=(2048, 4096))
    L = c7["num_hidden_layers"]
    assert a["read"] == (2 * L - 1) * sh["layer"]["w"] + L * a["shards"]["layer"]["o"]
    assert a["rows"][1]["accum"] == 2 and a["rows"][1]["acc"] > 0 == a["rows"][0]["acc"]
    assert "7,615,494,656" in sf.arithmetic_report("7b", opts=("muon4",))


def test_tiny_arithmetic_matches_a_real_step(tmp_path):
    """The arithmetic's bytes per step equal what a TINY step really reads and writes
    (manifest excluded)."""
    c = cfg()
    store = sf.init_store(str(tmp_path / "s"), c, "adam8", model=build_model(c, mx.bfloat16),
                          test_only_internal_tiny=True)
    with sf.StreamTrainer(store, FACTORIES["adam8"]()) as st:
        st.step(*batch(0))
        st.step(*batch(1))
        s = st.last_stats
    a = sf.stream_arithmetic(c, "adam8", tokens=(32,), peak_tflops=1.0)
    manifest = os.path.getsize(os.path.join(store.path, "manifest.0.json"))
    assert s["bytes_read"] == a["read"]
    # header sizes depend on the digits of the CRC: allow a page per file
    assert abs((s["bytes_written"] - manifest) - a["write"]) <= sf.ALIGN * s["files_written"]


def test_bench_link_speed_parse(monkeypatch):
    """scripts/stream_bench.py reads the T9's USB 'Link Speed' (it refuses speed runs
    below 5 Gb/s); parsed from canned system_profiler output, nothing is run."""
    import importlib.util
    import subprocess
    import types

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    spec = importlib.util.spec_from_file_location("stream_bench", os.path.join(root, "scripts", "stream_bench.py"))
    sb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sb)
    text = """USB:

    USB 3.1 Bus:

      Location ID: 0x01000000

        PSSD T9:

          Location ID: 0x01100000
          Link Speed: {speed}
          USB Vendor ID: 0x04e8

        Other Thing:

          Link Speed: 20 Gb/s
"""
    for speed, want in (("480 Mb/s", 0.48), ("10 Gb/s", 10.0), ("20 Gb/s", 20.0)):
        monkeypatch.setattr(subprocess, "run", lambda *a, _s=speed, **k: types.SimpleNamespace(
            stdout=text.format(speed=_s)))
        assert sb.link_speed("T9")[0] == pytest.approx(want)
    assert sb.link_speed("NoSuchDrive")[0] is None
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: types.SimpleNamespace(
        stdout="        PSSD T9:\n\n          Location ID: 1\n\n        Other:\n          Link Speed: 20 Gb/s\n"))
    assert sb.link_speed("T9")[0] is None  # the T9's block has no speed: not the neighbour's
