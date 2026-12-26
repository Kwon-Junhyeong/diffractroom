"""Sample precomputed impulse responses without copying the neighbouring responses."""
import numba as nb


@nb.njit(cache=True)
def interpolate(h, i, j, k, u, v, w, out):
    for m in range(len(out)):
        out[m, :] = 0.
        for a in range(k.shape[1]):
            for b in range(j.shape[1]):
                for c in range(i.shape[1]):
                    weight = w[m, a] * v[m, b] * u[m, c]
                    if weight == 0.:
                        continue
                    row = h[k[m, a], j[m, b], i[m, c]]
                    for t in range(len(row)):
                        out[m, t] += weight * row[t]
