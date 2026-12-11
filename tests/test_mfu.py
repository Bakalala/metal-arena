"""FLOP counting for MFU (arena/mfu.py). CPU only."""

from arena.mfu import layer_weights, mfu, step_flops
from arena.train_step import QWEN3_0_6B as C


def test_weights_match_qwen3_0_6b():
    # 28 layers + tied 151,936 x 1,024 head = all matmul weights (norms excluded)
    assert C["num_hidden_layers"] * layer_weights(C) + C["vocab_size"] * C["hidden_size"] == 595_984_384


def test_full_is_6N_plus_attention():
    T = 1024
    N = C["num_hidden_layers"] * layer_weights(C) + C["vocab_size"] * C["hidden_size"]
    attn = 3 * 2 * T * T * C["num_attention_heads"] * C["head_dim"] * C["num_hidden_layers"]
    assert step_flops("full", T) == 6 * T * N + attn


def test_lora_below_full_and_batch_scales():
    assert step_flops("lora", 2048) < step_flops("full", 2048)
    assert step_flops("full", 512, B=3) == 3 * step_flops("full", 512)


def test_mfu_from_row():
    row = dict(mode="full", seq=1024, batch=1, step_s_median=step_flops("full", 1024) / 2e12)
    assert abs(mfu(row, peak_tflops=4.0) - 0.5) < 1e-12
