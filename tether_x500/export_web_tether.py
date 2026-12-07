"""Export tethered-X500 results (damped and undamped) to web_tether/data.json."""
import os, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results_tether")
OUT = os.path.join(HERE, "web_tether"); os.makedirs(OUT, exist_ok=True)
STRIDE, CSTRIDE = 2, 3


def r(a, d):
    return np.round(np.asarray(a, float), d).tolist()


def sci(a):
    return [float(f"{x:.3e}") for x in np.asarray(a)]


def export(case, mode):
    fn = os.path.join(RES, f"{case}_{mode}.npz")
    if not os.path.exists(fn):
        return None
    D = np.load(fn, allow_pickle=True); sl = slice(None, None, STRIDE); t = D["t"][sl]
    W = D["W_reel"] + D["W_kv"] + D["W_cdrag"] + D["W_bdrag"]
    # peak force over each exported interval (the stored peak is per 10 ms save interval)
    pk = D["peakT"]; n = len(pk)
    pk2 = np.array([pk[max(0, i - STRIDE + 1):i + 1].max() for i in range(0, n, STRIDE)])
    return dict(t=r(t, 3), curve=r(D["curve"][sl][:, ::CSTRIDE], 3), ten=r(D["tension"][sl][:, ::CSTRIDE], 1),
                q=r(D["q"][sl][:, -1], 3), R=r(D["R"][sl].reshape(len(t), 9), 4),
                peakT=r(pk2, 1), slack=r((D["eps"][sl] <= 0).mean(1), 3),
                maxeps=sci(D["peak_eps"][sl]), E=r((D["E"] - D["E"][0])[sl], 4), W=r(W[sl], 4),
                Wkv=r(D["W_kv"][sl], 4), Wcd=r(D["W_cdrag"][sl], 4), Wbd=r(D["W_bdrag"][sl], 4),
                Wreel=r(D["W_reel"][sl], 4), bal=sci((D["E"] - D["E"][0] - W)[sl]),
                unstr=r(D["unstr_len"][sl], 3), its=r(D["its"][sl], 0), orth=sci(D["orth"][sl]),
                status=str(D["status"]), wall=float(D["wall"]), Ca=float(D["Ca"]),
                stats=dict(peakT=float(pk.max()), t_peakT=float(D["t"][np.argmax(pk)]),
                           max_eps=float(D["peak_eps"].max()), slack=float((D["eps"] <= 0).mean()),
                           bal=float(np.abs(D["E"] - D["E"][0] - W).max()), orth=float(D["orth"].max()),
                           Wkv=float(D["W_kv"][-1]), Wcd=float(D["W_cdrag"][-1]), Wbd=float(D["W_bdrag"][-1]),
                           Wreel=float(D["W_reel"][-1]), t_end=float(D["t"][-1]), its_max=float(D["its"].max())))


data = {c: {m: export(c, m) for m in ["undamped", "damped"]} for c in ["case1", "case2", "case3"]}
vj = os.path.join(RES, "validation.json")
data["validation"] = json.load(open(vj)) if os.path.exists(vj) else None
if data["validation"]:
    for m in ["undamped", "damped"]:
        p = os.path.join(RES, f"valid_snap_{m}.npz")
        if os.path.exists(p):
            D = np.load(p); data["validation"]["snap"][m]["t"] = r(D["t"], 3)
            data["validation"]["snap"][m]["peakT"] = r(D["peakT"], 1)
    data["validation"]["ref"] = {}
    for m in ["undamped", "damped"]:
        p = os.path.join(RES, f"valid_snap_ref_{m}.npz")
        if os.path.exists(p):
            D = np.load(p); data["validation"]["ref"][m] = dict(t=r(D["t"], 3), peakT=r(D["peakT"], 1))
    p = os.path.join(RES, "valid_damping.npz")
    if os.path.exists(p):
        D = np.load(p); z = D["q"][:, -1, 2]
        data["validation"]["damping"]["t"] = r(D["t"][::2], 4)
        data["validation"]["damping"]["z_mm"] = r(1e3 * (z - z[len(z) // 2:].mean())[::2], 3)
p = os.path.join(OUT, "data.json")
json.dump(data, open(p, "w"), separators=(",", ":"))
print(p, os.path.getsize(p) / 1e6, "MB")
