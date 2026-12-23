import numpy as np

def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)

def phi(x, g):
    z = unit(x)
    return z if g == 0 else unit(np.sin(8*g*z))

def stream(K, Q, V, a, b, M):
    out = []
    for k, q, v, alpha, beta in zip(K, Q, V, a, b):
        U = alpha*M
        out.append(U@q)
        M = U + beta*np.outer(v-U@k, k)
    return np.stack(out), M

def block(K, Q, V, a, b, M):
    # Zeros in a are allowed. Prefix ratios are unnecessary.
    L = np.eye(len(a), dtype=K.dtype)
    for i in range(1, len(a)):
        L[i, :i] = a[i]*L[i-1, :i]
    p = np.cumprod(a)[:, None]
    A = np.eye(len(a), dtype=K.dtype) + np.tril((K@K.T)*L*b[:, None], -1)
    D = np.linalg.solve(A, b[:, None]*(V-p*(K@M.T)))
    Y = p*(Q@M.T) + ((Q@K.T)*np.tril(L, -1))@D
    return Y, p[-1]*M + (D*L[-1, :, None]).T@K

def count(V, f):
    return V*256 + 6*(5*256**2+3*256*f+4*256) + 389*256

if __name__ == "__main__":
    assert (count(8192,632), count(2444,964)) == (7081216,7139584)
    rng = np.random.default_rng(3800)
    for dtype in (np.float64,np.float32):
        err = 0.
        for g in (0., 1.5, 2.):
            T = 67
            K,Q = phi(rng.normal(size=(2,T,64)).astype(dtype),g)
            V = rng.normal(size=(T,128)).astype(dtype)
            a,b = rng.random((2,T)).astype(dtype)
            a[19], b[24] = 0., 0.
            M = rng.normal(size=(128,64)).astype(dtype)
            y,m = stream(K,Q,V,a,b,M)
            for C in (1,16,32,67):
                z, state = [], M.copy()
                for i in range(0,T,C):
                    part,state = block(*(x[i:i+C] for x in (K,Q,V,a,b)),state)
                    z.append(part)
                err = max(err, np.max(abs(y-np.vstack(z))), np.max(abs(m-state)))
        print(dtype, err)
        assert err < (1e-10 if dtype == np.float64 else 2e-5)
