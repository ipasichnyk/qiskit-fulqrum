"""Dealt string order for the 2D tile grid (FQ_GRID_ORDER=dealt[:K], default off).

The sorted half-determinant strings are very unevenly connected, so contiguous index ranges give
the first tiles several times the work of the last (findings section 16). Dealing assigns strings to
the parts of an axis by their modelled work, in snake order, so every part gets the same mix. Each part
is kept internally sorted and the parts are concatenated, so every tile is still a contiguous index
range of the returned array and the part sizes equal the even split sizes: ``TileGrid.build`` and
everything downstream that slices ``uniq[a0:a1]`` are unchanged.

Only the in-memory string order changes. Host-side consumers that map tile-local indices to global
sorted-string indices need the order (see findings section 16.7); the example driver does not.
"""

from __future__ import annotations

import numpy as np

# Time-model coefficients (seconds per unit), matvec-arm refit:
# t_tile = C_A_D * nB * sum_A D + C_B_D * nA * sum_B D + C_SS * (sum_A s)(sum_B s) + const
C_A_D = 8.26e-12
C_B_D = 4.22e-12
C_SS = 2.98e-12


def coefficients(spec=None):
    """(C_A_D, C_B_D, C_SS): the defaults above, or FQ_GRID_ORDER_COEFFS="c_a_d,c_b_d,c_ss" (seconds per unit).

    Refit them for a different one and pass the
    new values here. All three must be finite and non-negative.
    """

    import os  # noqa: PLC0415

    text = os.environ.get("FQ_GRID_ORDER_COEFFS", "") if spec is None else spec
    text = (text or "").strip()
    if not text:
        return C_A_D, C_B_D, C_SS
    try:
        values = tuple(float(part) for part in text.split(","))
    except ValueError as error:
        raise ValueError(f"FQ_GRID_ORDER_COEFFS={text!r}: expected three comma-separated numbers") from error
    if len(values) != 3 or not all(np.isfinite(v) and v >= 0 for v in values) or not any(values):
        raise ValueError(
            f"FQ_GRID_ORDER_COEFFS={text!r}: expected three finite non-negative numbers, not all zero"
        )
    return values


def hamming_counts(strings: np.ndarray, chunk: int = 512):
    """Per-string number of set members at Hamming distance 2 (s) and 4 (D). GPU if cupy is usable."""

    arr = np.ascontiguousarray(strings, dtype=np.uint64)
    n = arr.size
    s = np.empty(n, dtype=np.int64)
    D = np.empty(n, dtype=np.int64)
    try:
        import cupy as xp  # noqa: PLC0415

        x = xp.asarray(arr)
        s_dev = xp.empty(n, dtype=xp.int64)
        D_dev = xp.empty(n, dtype=xp.int64)
        for y0 in range(0, n, chunk):
            d = xp.bitwise_count(x[y0 : y0 + chunk, None] ^ x[None, :])
            s_dev[y0 : y0 + chunk] = (d == 2).sum(axis=1)
            D_dev[y0 : y0 + chunk] = (d == 4).sum(axis=1)
        return xp.asnumpy(s_dev), xp.asnumpy(D_dev)
    except Exception:  # noqa: BLE001  (no GPU or cupy: host path)
        for y0 in range(0, n, chunk):
            d = np.bitwise_count(arr[y0 : y0 + chunk, None] ^ arr[None, :])
            s[y0 : y0 + chunk] = (d == 2).sum(axis=1)
            D[y0 : y0 + chunk] = (d == 4).sum(axis=1)
        return s, D


def _even_sizes(n: int, parts: int) -> list[int]:
    base, rem = divmod(int(n), int(parts))
    return [base + (1 if i < rem else 0) for i in range(parts)]


def deal_parts(weights: np.ndarray, parts: int, block: int = 1) -> np.ndarray:
    """Part id per string; part k receives exactly the even-split count.

    Strings (or runs of ``block`` consecutive strings) are taken in descending weight and dealt in
    snake order; a part that is full is skipped, and runs that no longer fit are filled in
    string by string. Deterministic: depends only on ``weights``, ``parts`` and ``block``.
    """

    n = int(weights.shape[0])
    cap = _even_sizes(n, parts)
    pid = np.full(n, -1, dtype=np.int32)
    left = list(cap)
    block = max(1, int(block))
    nblk = -(-n // block)
    starts = np.arange(nblk) * block
    bw = np.add.reduceat(np.asarray(weights, dtype=np.float64), starts) if block > 1 else np.asarray(weights, dtype=np.float64)
    order = np.argsort(-bw, kind="stable")
    leftover = []

    def snake():
        while True:
            yield from range(parts)
            yield from range(parts - 1, -1, -1)

    seq = snake()
    for b in order:
        lo, hi = int(b) * block, min(n, (int(b) + 1) * block)
        size = hi - lo
        for _ in range(2 * parts):
            pos = next(seq)
            if left[pos] >= size:
                pid[lo:hi] = pos
                left[pos] -= size
                break
        else:
            leftover.append((lo, hi))
    pos = 0
    for lo, hi in leftover:
        for i in range(lo, hi):
            while left[pos] == 0:
                pos = (pos + 1) % parts
            pid[i] = pos
            left[pos] -= 1
    return pid


def parse_order(spec: str):
    """FQ_GRID_ORDER value -> run length K, or None when dealing is off."""

    spec = (spec or "").strip().lower()
    if not spec or spec in ("sorted", "even", "off", "0"):
        return None
    name, _, k = spec.partition(":")
    if name != "dealt":
        raise ValueError(f"FQ_GRID_ORDER must be 'dealt' or 'dealt:K'; got {spec!r}")
    return max(1, int(k)) if k else 1


def dealt_arrays(alpha: np.ndarray, beta: np.ndarray, p_alpha: int, p_beta: int, block: int, coeffs=None):
    """Dealt (alpha, beta) string arrays from the sorted ones, or the inputs when not applicable.

    ``coeffs`` = (c_a_d, c_b_d, c_ss); None uses :func:`coefficients` (module defaults or the environment).
    """

    c_a_d, c_b_d, c_ss = coefficients() if coeffs is None else coeffs

    if alpha.ndim != 1 or beta.ndim != 1:
        return alpha, beta  # wide keys: keep the sorted order
    n_a, n_b = alpha.size, beta.size
    s_a, d_a = hamming_counts(alpha)
    if beta.shape == alpha.shape and np.array_equal(alpha, beta):
        s_b, d_b = s_a, d_a
    else:
        s_b, d_b = hamming_counts(beta)
    out = []
    for strings, s, D, parts, other_parts, n_other, s_other, c_d in (
        (alpha, s_a, d_a, p_alpha, p_beta, n_b, s_b, c_a_d),
        (beta, s_b, d_b, p_beta, p_alpha, n_a, s_a, c_b_d),
    ):
        if parts == 1:
            out.append(strings)
            continue
        w = c_d * (n_other / other_parts) * D + c_ss * s * float(s_other.sum()) / other_parts
        pid = deal_parts(w, parts, block)
        out.append(np.concatenate([strings[pid == k] for k in range(parts)]))
    return out[0], out[1]
