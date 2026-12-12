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
}


def flat(tree):
    return dict(tree_flatten(tree))


def assert_same(a, b, what):
    a, b = flat(a), flat(b)
    assert set(a) == set(b), (what, sorted(set(a) ^ set(b)))
    for k in a:
        assert a[k].dtype == b[k].dtype and a[k].shape == b[k].shape, (what, k)
        assert mx.array_equal(a[k], b[k]).item(), (what, k)


def make_pair(tmp_path, c, opt, dtype, trainer_kw, stream_kw=None, name="s"):
    """(in-RAM LayerwiseTrainer, its model, StreamTrainer) from the same seed-0 init."""
    model = build_model(c, getattr(mx, dtype))
    ref = LayerwiseTrainer(model, FACTORIES[opt](), **trainer_kw)
    store = sf.init_store(str(tmp_path / name), c, opt, dtype=dtype, model=build_model(c, getattr(mx, dtype)),
                          test_only_internal_tiny=True)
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
]


@pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
def test_matches_layerwise_trainer_bitwise(tmp_path, case):
    _, tied, opt, dtype, kw, skw = case
    c = cfg(tied)
    ref, model, st = make_pair(tmp_path, c, opt, dtype, kw, skw)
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
        reopened = sf.StreamStore(str(tmp_path / "s"), test_only_internal_tiny=True)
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
    assert os.listdir(store.path) == []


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
