"""Check forward modal powers, spectral coverage and separate worst cases."""

import numpy as np
import pandas as pd

BAND = np.arange(1530, 1566)
POLS = ("TE", "TM")


def require(ok, label):
    if not ok:
        raise ValueError(label)


def verify(data, wavelengths):
    """Independent of CAD and of the original metrics() calculation."""
    d = data.copy()
    np.testing.assert_allclose(d.lambda_nm, wavelengths, rtol=0, atol=1e-5)
    d.lambda_nm = np.asarray(wavelengths, int)
    require((d.status == 2).all(), "auto shutoff not reached")
    cols = [
        "incident",
        "target",
        "residual",
        "input_leak",
        "reflected",
        "net_flux",
        "er_db",
        "pce",
        "il_db",
    ]
    require(np.isfinite(d[cols]).all().all(), "non-finite power")
    for end in ("in", "out"):
        te = d[end + "planeTE_TE_fraction"]
        tm = d[end + "planeTM_TE_fraction"]
        require((te > 0.9).all() and (tm < 0.1).all(), "ambiguous basis")
    total = d.target + d.residual
    require(
        (d[["incident", "target", "residual", "net_flux"]] > 0).all().all(),
        "invalid input or output",
    )
    np.testing.assert_allclose(
        d.er_db, 10 * np.log10(d.target / d.residual), rtol=0, atol=1e-8
    )
    np.testing.assert_allclose(d.il_db, -10 * np.log10(total), rtol=0, atol=1e-9)
    np.testing.assert_allclose(d.pce, d.target / total, rtol=0, atol=1e-10)
    band = d.loc[d.lambda_nm.between(1530, 1565)].copy()
    require(band.input_leak.between(0, 0.01).all(), "excessive input leakage")
    require((band.reflected >= 0).all(), "negative reflection")
    for outgoing in (band.net_flux, band.target + band.residual):
        require((outgoing + band.reflected <= 1.001).all(), "energy excess > 0.1%")
    return band


def summarize(d, group, waves):
    rows = []
    expected = {(wl, pol) for wl in waves for pol in POLS}
    for k, x in d.groupby(group, sort=False):
        require(
            len(x) == len(expected) and set(zip(x.lambda_nm, x.pol)) == expected,
            f"incomplete {k}",
        )
        r = dict(zip(group, k if isinstance(k, tuple) else (k,), strict=True))
        for col, op in [
            ("er_db", "min"),
            ("pce", "min"),
            ("il_db", "max"),
            ("target", "min"),
        ]:
            row = x.loc[getattr(x[col], "idx" + op)()]
            r[f"{op}_{col}"] = row[col]
            if col != "pce":
                r[col + "_wl"] = row.lambda_nm
                r[col + "_pol"] = row.pol
        passed = (x.er_db > 20) & (x.il_db <= 0.4)
        r.update(
            points=len(x),
            basic=int(passed.sum()),
            strict=int((passed & (x.pce >= 0.999)).sum()),
        )
        rows.append(r)
    return pd.DataFrame(rows)
