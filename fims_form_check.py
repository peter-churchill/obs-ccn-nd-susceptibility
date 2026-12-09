#!/usr/bin/env python
"""Is the raw FIMS b1 number_concentration per bin or dN/dlogDp? Compare it, in clear isokinetic air, with the
merged aerosolsd product (whose total_number_concentration fixes its own form) at the same seconds and sizes.

    python fims_form_check.py data/aircraft/ace-ena 20170720
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
import xarray as xr

camp, day = sys.argv[1], sys.argv[2]
one = lambda pat: sorted(glob.glob(os.path.join(camp, pat, f"*{day}*.nc")))[0]   # noqa: E731
fims, agg = xr.open_dataset(one("*aaffimsF1.b1")), xr.open_dataset(one("*aafmergedaerosolsdF1.c1"))


def edges(ds, dim):
    b = ds[f"{dim}_bounds"].values.astype(float)
    return b / 1000.0 if np.nanmax(b) > 5000 else b       # um if the top edge is huge


bf, ba = edges(fims, "geometric_diameter"), edges(agg, "geometric_diameter")
dlf, dla = np.log10(bf[:, 1] / bf[:, 0]), np.log10(ba[:, 1] / ba[:, 0])
F = pd.DataFrame(fims["number_concentration"].values.astype(float), index=pd.DatetimeIndex(fims.time.values).floor("s"))
A = agg["number_concentration"].values.astype(float)
F, A = F[~F.index.duplicated()], pd.DataFrame(A, index=pd.DatetimeIndex(agg.time.values).floor("s"))
A = A[~A.index.duplicated()]
F[F < 0] = np.nan
A[A < 0] = np.nan
tot = pd.Series(agg["total_number_concentration"].values.astype(float), index=A.index) if "total_number_concentration" in agg else None
clear = (np.nan_to_num(agg["cloud_flag"].values) == 0) & (np.nan_to_num(agg["cvi_flag"].values) == 0)
t = A.index[clear].intersection(F.index[np.nan_to_num(fims["heated_flag"].values) == 0])
F, A = F.reindex(t), A.reindex(t)
print(f"{len(t)} clear isokinetic unheated seconds; FIMS {len(dlf)} bins (dlogDp {np.median(dlf):.3f}), merged {len(dla)} bins (dlogDp {np.median(dla):.3f})")
if tot is not None:
    tt = tot.reindex(t)
    r_bin, r_dlog = np.nanmedian(A.sum(1) / tt), np.nanmedian((A * dla).sum(1) / tt)
    agg_dlog = abs(np.log(r_dlog)) < abs(np.log(r_bin))
    print(f"merged product: sum/total {r_bin:.2f}, sum*dlog/total {r_dlog:.2f} -> stored as {'dN/dlogDp' if agg_dlog else 'per bin'}")
else:
    agg_dlog = "dlog" in str(agg["number_concentration"].attrs).lower()
    print("merged product has no total; form from attributes:", "dN/dlogDp" if agg_dlog else "per bin")
A_dlog = A.to_numpy() if agg_dlog else A.to_numpy() / dla
# merged dN/dlogDp interpolated onto the FIMS bin centres, 30-400 nm (where FIMS is the merged source)
cf, ca = np.sqrt(bf[:, 0] * bf[:, 1]) * 1000, np.sqrt(ba[:, 0] * ba[:, 1]) * 1000
m = (cf >= 30) & (cf <= 400)
Ai = np.array([np.interp(np.log10(cf[m]), np.log10(ca), row, left=np.nan, right=np.nan) for row in A_dlog])
Fm = F.to_numpy()[:, m]
for name, X in (("FIMS as dN/dlogDp", Fm), ("FIMS per bin -> dN/dlogDp", Fm / dlf[m])):
    q = np.nanmedian(np.nansum(X, 1) / np.nansum(Ai, 1))
    print(f"  {name:28s}: median ratio to merged over 30-400 nm = {q:.2f}")
print("The form whose ratio is near 1 is the right one for --aerosol-form.")
