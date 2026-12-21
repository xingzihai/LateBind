"""LateBind-7M ｜ 可复现的 NumPy 前向实验，Python 3.10+ 与 NumPy 1.24+。

运行  python latebind_7m.py
可选  python latebind_7m.py --length 4096 --batch 2 --seed 7
加上 --history-blocks 8 可用随机 token 流真实构造 8 块历史，默认使用合成块向量。

只检验随机初始化网络的计算等价性。没有预训练权重、实际异步 I/O 或 GPU 内核。
模拟一段输入确定、检索结果固定的读取过程。同步路径立刻拿到 m，延迟路径只维护
A，到给定位置再读入同一个 m。两条路径之后都维护 z。每一行代表独立的会话。
实际服务只需运行其中一条路径。测试保存的多个快照不计入单路状态预算。
"""
import os
for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"

import argparse
from dataclasses import dataclass
import numpy as np

D, N, F, VOCAB = 256, 8, 512, 8192
W, K, HEADS = 64, 64, 4
V, R, CHUNK = 32, 16, 128
assert K * HEADS == D


def norm(x, scale):
    return scale * x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-6)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x.clip(-30, 30)))


def unit(x):
    return x / np.sqrt((x * x).sum(-1, keepdims=True) + 1e-8)


@dataclass
class State:
    s: np.ndarray
    k: np.ndarray
    v: np.ndarray
    cursor: int = 0
    filled: int = 0


class LateBind:
    def __init__(self, seed):
        rng = np.random.default_rng(seed)
        self.params = []

        def param(x):
            self.params.append(x)
            return x

        def mat(n, m):
            return param(rng.standard_normal((n, m), dtype=np.float32) * np.float32(n**-0.5))

        def ones(n):
            return param(np.ones(n, dtype=np.float32))

        self.emb = mat(D, VOCAB).T.copy()
        # 输入表和输出表共用权重。只保留转置后的连续存储。
        self.params[0] = self.emb
        self.blocks = []
        for _ in range(N):
            self.blocks.append((ones(D), mat(D, 2*D), ones(D), mat(D, D),
                                ones(D), mat(D, 2*F), mat(F, D)))
        self.local = (ones(D), mat(D, D + 2*K), mat(D, D))
        self.final = ones(D)
        self.read = mat(D, HEADS * (2*V + R))
        self.forget_bias = ones(HEADS * V)
        self.out = mat(HEADS * V, D)
        self.key, self.query, self.val = mat(D, K), mat(D, K), mat(D, R)

    def new_state(self, batch):
        return State(np.zeros((N, batch, D), np.float32),
                     np.zeros((batch, W, K), np.float16),
                     np.zeros((batch, W, K), np.float16))

    def attend(self, x, state):
        # 共享 K/V 的四个查询头，窗口含当前 token，按距离施加固定线性偏置。
        scale, wqkv, wo = self.local
        q, k, v = np.split(norm(x, scale) @ wqkv, (D, D + K), axis=-1)
        i = state.cursor
        state.k[:, i], state.v[:, i] = k, v
        state.filled = min(W, state.filled + 1)
        state.cursor = (i + 1) % W
        n = state.filled
        age = ((i - np.arange(n)) % W).astype(np.float32)
        slopes = np.array([.5, .125, .03125, .0078125], np.float32)
        scores = (q.reshape(-1, HEADS, K) @ state.k[:, :n].astype(np.float32).transpose(0, 2, 1))
        scores = scores * np.float32(K**-0.5) - slopes[:, None] * age
        a = np.exp(scores - scores.max(-1, keepdims=True))
        a /= a.sum(-1, keepdims=True)
        return (a @ state.v[:, :n].astype(np.float32)).reshape(-1, D) @ wo

    def step(self, ids, state):
        x = self.emb[ids]
        for i, (g1, w, b, wo, g2, w12, w3) in enumerate(self.blocks):
            f, c = np.split(norm(x, g1) @ w, 2, axis=-1)
            f = sigmoid(f + b)
            state.s[i] = f * state.s[i] + (1 - f) * np.tanh(c)
            x = x + state.s[i] @ wo
            if i == 3:
                x = x + self.attend(x, state)
            a, b2 = np.split(norm(x, g2) @ w12, 2, axis=-1)
            x = x + ((a * sigmoid(a)) * b2) @ w3
        return norm(x, self.final)

    def factors(self, h):
        f, u, v = np.split(h @ self.read, (HEADS*V, 2*HEADS*V), axis=-1)
        f = sigmoid(f + self.forget_bias).reshape(-1, HEADS, V)
        u = (1 - f) * np.tanh(u.reshape(-1, HEADS, V))
        v = unit(v.reshape(-1, HEADS, R))
        return f, u, v

    def logits(self, h, z):
        y = h + z.reshape(-1, HEADS * V) @ self.out
        return y @ self.emb.T

    def encode_record(self, mean_h):
        # 生产时可同时保存块的原始 token ID 和位置。这里只用块向量。
        return unit(mean_h @ self.key).astype(np.float16), (mean_h @ self.val).astype(np.float16)

    def retrieve(self, h, keys, values):
        # 演示版穷举每个会话自己的小索引，成本随块数线性增长。
        # keys [B, blocks, K]，values [B, blocks, R]。每个头分配一条命中。
        scores = np.einsum("bd,bnd->bn", unit(h @ self.query), keys.astype(np.float32))
        idx = np.argsort(-scores, axis=1, kind="stable")[:, :HEADS]
        m = np.take_along_axis(values, idx[:, :, None], axis=1).astype(np.float32)
        if m.shape[1] < HEADS:
            m = np.pad(m, ((0, 0), (0, HEADS - m.shape[1]), (0, 0)))
        return m


def build_archive(model, state, rng, blocks):
    """用一条持续到达的随机输入流生成块向量，保存的原文不参与记忆读出。"""
    batch = state.s.shape[1]
    keys = np.empty((batch, blocks, K), np.float16)
    values = np.empty((batch, blocks, R), np.float16)
    raw = np.empty((batch, blocks, CHUNK), np.uint16)
    for i in range(blocks):
        total = np.zeros((batch, D), np.float32)
        for t in range(CHUNK):
            ids = rng.integers(VOCAB, size=batch, dtype=np.uint16)
            raw[:, i, t] = ids
            total += model.step(ids, state)
        keys[:, i], values[:, i] = model.encode_record(total / CHUNK)
    return keys, values, raw


def advance_bound(z, f, u, v, m):
    # m 已知，只需要保留每个头长 V 的向量。
    return f * z + u * (v * m).sum(-1, keepdims=True)


def advance_pending(A, f, u, v):
    # m 未知，每个头维护一个 V × R 矩阵，初始为零。
    return f[..., None] * A + u[..., None] * v[..., None, :]


def bind(A, m):
    return np.einsum("bhvr,bhr->bhv", A, m)


def check(args):
    rng = np.random.default_rng(args.seed + 1)
    model = LateBind(args.seed)
    count = sum(p.size for p in model.params)
    assert count == 7_137_920
    B, T = args.batch, args.length
    state = model.new_state(B)
    static = (state.s.nbytes + state.k.nbytes + state.v.nbytes) // B
    assert static == 24 * 1024
    print(f"parameters={count:,}  batch={B}  fixed_input_tokens={T}  seed={args.seed}")
    print("Per session, main tensors only (no archive, scratch space or metadata)")
    print(f"backbone={static} B  pending_extra={HEADS*V*R*4} B  "
          f"bound_extra={HEADS*(V+R)*4} B")

    # 构造 24 个合成的历史块均值，避免把随机网络的检索行为误作准确率。
    # 当前查询来自一段独立的固定前缀，所有路径使用同一份检索快照。
    if args.history_blocks:
        keys, values, raw = build_archive(model, state, rng, args.history_blocks)
        size = (keys.nbytes + values.nbytes + raw.nbytes) // B
        assert size == args.history_blocks * 416
        print(f"streamed_history={args.history_blocks * CHUNK} tokens  archive={size} B/session")
    else:
        means = rng.standard_normal((B, 24, D), dtype=np.float32)
        keys, values = model.encode_record(means)
    h0 = model.step(rng.integers(VOCAB, size=B), state)
    m = model.retrieve(h0, keys, values)
    assert m.shape == (B, HEADS, R)
    for row in range(B):
        solo = model.retrieve(h0[row:row+1], keys[row:row+1], values[row:row+1])
        np.testing.assert_array_equal(solo[0], m[row])

    # 同步路径与延迟路径共用同一条不依赖 m 的主干。
    z = np.zeros((B, HEADS, V), np.float32)
    A = np.zeros((B, HEADS, V, R), np.float32)
    arrivals = sorted({1, T, *(n for n in (8, 32, 128, 512) if n < T)})
    active = {}
    max_state_diff, max_logits_diff = 0., 0.
    print("delay    max_abs_state_error    max_abs_logit_error_at_bind")
    for t in range(1, T+1):
        h = model.step(rng.integers(VOCAB, size=B), state)
        f, u, v = model.factors(h)
        z = advance_bound(z, f, u, v, m)
        A = advance_pending(A, f, u, v)
        for delay, old in active.items():
            active[delay] = advance_bound(old, f, u, v, m)
        if t in arrivals:
            active[t] = bind(A, m)
            diff = float(np.max(np.abs(z - active[t])))
            ref, got = model.logits(h, z), model.logits(h, active[t])
            logdiff = float(np.max(np.abs(ref - got)))
            print(f"{t:5d}    {diff:19.3e}    {logdiff:28.3e}")
            np.testing.assert_allclose(ref, got, atol=2e-5, rtol=2e-5)
            max_logits_diff = max(max_logits_diff, logdiff)
        # 检查绑定之后继续递推的所有状态，包含窗口回绕后的输入。
        max_state_diff = max(max_state_diff, float(np.max(np.abs(np.stack(list(active.values())) - z))))
    assert max_state_diff < 2e-5
    # 一个反例。只把延迟返回的记忆用于最后一步，一般无法补足之前的贡献。
    reset = advance_bound(np.zeros_like(z), f, u, v, m)
    lost = float(np.max(np.abs(reset - z)))
    if T > 1:
        assert lost > 1e-6
    print(f"max_state_error_all_steps={max_state_diff:.3e}  "
          f"max_logit_error_at_arrivals={max_logits_diff:.3e}")
    print(f"discarding_previous_contributions_final_state_error={lost:.3e}")
    print("PASS. Algebraic consistency only. No language, retrieval quality or speed claim.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--length", type=int, default=512)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--history-blocks", type=int, default=0)
    args = parser.parse_args()
    if min(args.length, args.batch) <= 0:
        parser.error("length and batch must be positive")
    if min(args.history_blocks, args.seed) < 0:
        parser.error("history-blocks and seed must be nonnegative")
    check(args)
