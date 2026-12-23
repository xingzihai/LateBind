"""One tentative Delta write, a fixed suffix, and a feedback counterexample."""
import numpy as np


def trial(seed, dtype, steps):
    rng = np.random.default_rng(seed)
    dim, width = 64, 128
    def vector(n):
        x = rng.standard_normal(n).astype(dtype)
        return x / np.linalg.norm(x)

    def event():
        k = vector(dim)
        w = vector(dim)
        d = k + dtype(.4) * (w - (w @ k) * k)
        return k, d, vector(width), dtype(rng.uniform(.97, 1)), dtype(rng.random())

    k, d, v, alpha, beta = event()
    skip = alpha * rng.normal(0, .1, size=(width, dim)).astype(dtype)
    e = beta * (v - skip @ k)
    raw = np.outer(e, d)
    take = skip + raw
    start = take.copy()
    z = d.copy()
    # Independently compose the affine suffix as a balanced binary tree.
    eye = np.eye(dim, dtype=dtype)
    pairs = []
    for _ in range(steps):
        k, d, v, alpha, beta = event()
        def update(m):
            u = alpha * m
            return u + np.outer(beta * (v - u @ k), d)
        skip = update(skip)
        take = update(take)
        z = alpha * (z - beta * d * (k @ z))
        pairs.append((alpha * (eye - beta * np.outer(k, d)), beta * np.outer(v, d)))
    while len(pairs) > 1:
        out = []
        for (a, b), (c, f) in zip(pairs[::2], pairs[1::2]):
            out.append((a @ c, b @ c + f))
        pairs = out + (pairs[-1:] if len(pairs) % 2 else [])
    propagated = take - np.outer(e, z)
    a, b = pairs[0]
    return [np.abs(propagated - skip).max(), np.abs(take - raw @ a - skip).max(),
            np.abs(start @ a + b - take).max(), np.abs(take - raw - skip).max()]


if __name__ == '__main__':
    print('NumPy', np.__version__)
    print('dtype steps seeds max_factored max_tree_undo max_tree_forward max_naive')
    for dtype, tol in [(np.float32, 1e-5), (np.float64, 1e-12)]:
        for steps in (1, 17, 128):
            row = np.max([trial(s, dtype, steps) for s in range(16)], axis=0)
            print(dtype.__name__, steps, 16, *(f'{x:.6g}' for x in row))
            assert max(row[:3]) < tol and row[3] > 1e-4
    # Scalar case. Next write has k=d=alpha=1, v=2, beta=1[m>0].
    def feedback(m):
        return m + float(m > 0) * (2 - m)
    actual = feedback(0.)
    frozen_undo = feedback(1.) - (1. - 0.) * (1. - 1.)
    print('feedback: true_skip', actual, 'frozen_undo', frozen_undo)
    assert actual == 0 and frozen_undo == 2
