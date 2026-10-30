"""Fit the polynomial used for the SWOPP3 wave directional factor exp(-WAVE_DECAY * mwa^3).

With x = sin(mwa / 2) = sqrt((1 - cos mwa) / 2) the factor is smooth in x on [0, 1], so a single
degree-10 least-squares polynomial (evaluated with Horner's rule in float32) replaces acos + exp
in the solvers' inner loop. Prints the coefficients (highest degree first) and the max error."""
import numpy as np

WAVE_DECAY = 0.2893518518518519
DEG = 10


def fit():
    x = np.linspace(0, 1, 400001)
    G = np.exp(-WAVE_DECAY * (2 * np.arcsin(x)) ** 3)
    c = np.polynomial.polynomial.polyfit(x, G, DEG).astype(np.float32)[::-1]
    x32, g = x.astype(np.float32), np.full(x.shape, c[0], np.float32)
    for cc in c[1:]:
        g = (g * x32 + cc).astype(np.float32)
    return c, float(np.abs(np.maximum(g, 0) - G).max())


if __name__ == "__main__":
    c, err = fit()
    print("coefficients (x^10 .. x^0):", ", ".join(repr(float(v)) for v in c))
    print(f"max abs error (float32 Horner): {err:.2e}")
