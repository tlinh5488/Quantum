"""
TAI HIEN DUNG PHUONG PHAP VA MO HINH CUA BAI BAO tren du lieu nhiet do theo gio.

  Schetakis et al., "Quantum neural networks with data re-uploading for urban traffic
  time series forecasting", Sci. Rep. 15:19400 (2025)  [arXiv:2501.12776]

Theo dung bai bao (Muc 3):
  * Du bao gia tri o buoc t+1 tu cua so w = 20 buoc truoc do.
  * Encoder tien huan luyen (autoencoder LSTM): LSTM 32 units + FC thu ve Nq chieu; decoder doi xung;
    huan luyen autoencoder bang MSE.
  * Scenario B (tuong duong so lan de quy):
        classic: LSTM(Nq units, de quy Nq lan tren embedding) -> 1 neuron tuyen tinh
        hybrid : lop luong tu Nq qubit, Nq block re-upload -> 1 neuron tuyen tinh
        moi block = AngleEmbedding(RX) -> Rot(3 tham so/qubit) -> CNOT vong; do Pauli-Z.
  * Scenario A (tuong duong luong thong tin ma hoa):
        classic: FC 2^Nq neurons -> 1 neuron tuyen tinh
        hybrid : lop luong tu Nq qubit (1 block, khong re-upload) -> 1 neuron tuyen tinh
  * Adam, lr = 0.0005 (khong doi), MSE, batch 32, 20 epoch; tap validation chi de THEO DOI.
  * 5-fold gap cross-validation: co vung dem (gap) hai ben tap test, tap validation luon dung
    truoc tap test (fold dau: validation quay vong ve cuoi chuoi), train co the nam truoc hoac sau
    test; cua so duoc tao SAU khi chia de khong ro ri.
  * Metric: MSE, MAE, R2, bao cao trung vi / tu phan vi tren 5 fold test.

Nhung diem bai bao KHONG neu ro, da chon (co the doi bang tham so):
  * he so goc nhap du lieu: RX(angle_scale * x), mac dinh pi (x trong (-1,1) nho tanh o encoder)
  * so epoch autoencoder (--ae-epochs 10), do rong gap (= w), kich thuoc val (= 1/2 test)
  * khoi tao trong so luong tu U(0, 2pi) (mac dinh cua PennyLane TorchLayer), LSTM/FC: Glorot
  * kich hoat cua FC (Scenario A classic): ReLU; encoder FC: tanh
  * LSTM classic lay trang thai an cuoi (Nq chieu) dua vao neuron cuoi

Mo phong luong tu viet bang JAX (statevector), doi chieu voi PennyLane bang --selftest.
Baseline persistence / AR(20) chi la THAM CHIEU, khong thuoc phuong phap cua bai bao.

  pip install jax optax pandas numpy
  python qnn_temp_paper.py --csv temp_local.csv --nq 2 4 6 8 --scenarios A B
"""
import argparse, json, os, time
import numpy as np
import pandas as pd
import jax, jax.numpy as jnp
import optax


# ------------------------------------------------------------------ du lieu va CV
def make_labels(n, k, n_splits, gap):
    """1=train, 2=val, 3=test, 0=bi loai (gap). Val luon dung truoc test; fold dau thi val
    quay vong ve cuoi chuoi. Khong can gap o mep chuoi."""
    size = n // n_splits
    a = k * size
    b = (k + 1) * size if k < n_splits - 1 else n
    v = (b - a) // 2
    if a - gap - v >= 0:
        v0, v1 = a - gap - v, a - gap
    else:                        # quay vong: val o cuoi chuoi
        v0, v1 = n - v, n
    lab = np.ones(n, dtype=int)
    lab[max(0, v0 - gap):min(n, v1 + gap)] = 0   # dem quanh val
    lab[v0:v1] = 2
    lab[max(0, a - gap):min(n, b + gap)] = 0     # gap hai ben test
    lab[a:b] = 3
    return lab


def make_windows(s, lab, target, W, idx=False):
    """Cua so W diem -> diem ke tiep (t+1). Chi lay cua so nam tron trong mot tap."""
    ok = (lab == target).astype(np.int64)
    c = np.concatenate([[0], np.cumsum(ok)])
    st = np.arange(len(s) - W)
    i = st[(c[st + W + 1] - c[st]) == W + 1]
    X = np.stack([s[i + j] for j in range(W)], 1)[..., None]
    if idx:                                   # chi so (trong chuoi goc) cua diem duoc du bao
        return X.astype(np.float32), s[i + W].astype(np.float32), i + W
    return X.astype(np.float32), s[i + W].astype(np.float32)


def metrics(y, p):
    e = y - p
    mse = float(np.mean(e ** 2))
    return dict(MSE=mse, MAE=float(np.mean(np.abs(e))),
                R2=float(1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2)))


# ------------------------------------------------------------------ LSTM / dense
def glorot(key, shape):
    lim = np.sqrt(6.0 / (shape[0] + shape[1]))
    return jax.random.uniform(key, shape, minval=-lim, maxval=lim)


def lstm_init(key, nin, nh):
    b = jnp.zeros(4 * nh).at[nh:2 * nh].set(1.0)
    return {"W": glorot(key, (nin + nh, 4 * nh)), "b": b}


def lstm_run(p, x):
    nh = p["b"].shape[0] // 4
    B = x.shape[0]

    def step(carry, xt):
        h, c = carry
        z = jnp.concatenate([xt, h], -1) @ p["W"] + p["b"]
        i, f, g, o = jnp.split(z, 4, -1)
        c = jax.nn.sigmoid(f) * c + jax.nn.sigmoid(i) * jnp.tanh(g)
        h = jax.nn.sigmoid(o) * jnp.tanh(c)
        return (h, c), h

    init = (jnp.zeros((B, nh)), jnp.zeros((B, nh)))
    _, hs = jax.lax.scan(step, init, jnp.swapaxes(x, 0, 1))
    return jnp.swapaxes(hs, 0, 1)


def dense_init(key, nin, nout):
    return {"W": glorot(key, (nin, nout)), "b": jnp.zeros(nout)}


def dense(p, x):
    return x @ p["W"] + p["b"]


# ------------------------------------------------------------------ autoencoder (Hinh 4 cua bai bao)
def ae_init(key, nq):
    k = jax.random.split(key, 5)
    return {"e_lstm": lstm_init(k[0], 1, 32), "e_fc": dense_init(k[1], 32, nq),
            "d_fc": dense_init(k[2], nq, 32), "d_lstm": lstm_init(k[3], 32, 32),
            "d_out": dense_init(k[4], 32, 1)}


def encode(p, x):
    return jnp.tanh(dense(p["e_fc"], lstm_run(p["e_lstm"], x)[:, -1]))


def ae_loss(p, x):
    e = encode(p, x)
    z = jnp.repeat(jax.nn.relu(dense(p["d_fc"], e))[:, None, :], x.shape[1], axis=1)
    return jnp.mean((dense(p["d_out"], lstm_run(p["d_lstm"], z)) - x) ** 2)


# ------------------------------------------------------------------ mo phong luong tu (JAX statevector)
def apply1(state, U, q, n):
    """Cong 1 qubit U (2x2 hoac (B,2,2)) len qubit q. state: (B, 2^n)."""
    B = state.shape[0]
    s = state.reshape(B, 2 ** q, 2, 2 ** (n - q - 1))
    s = jnp.einsum("ij,bajc->baic", U, s) if U.ndim == 2 else jnp.einsum("bij,bajc->baic", U, s)
    return s.reshape(B, -1)


def rot_mat(phi, theta, omega):  # quy uoc qml.Rot
    c, s = jnp.cos(theta / 2), jnp.sin(theta / 2)
    return jnp.array([
        [jnp.exp(-0.5j * (phi + omega)) * c, -jnp.exp(0.5j * (phi - omega)) * s],
        [jnp.exp(-0.5j * (phi - omega)) * s, jnp.exp(0.5j * (phi + omega)) * c]])


def cnot_ring_perm(n):
    """Hoan vi chi so tong hop cua CNOT(q, q+1 mod n) lan luot q = 0..n-1."""
    idx = np.arange(2 ** n)
    total = idx.copy()
    for q in range(n):
        t = (q + 1) % n
        cbit = (idx >> (n - 1 - q)) & 1
        p = np.where(cbit == 1, idx ^ (1 << (n - 1 - t)), idx)
        total = total[p]
    return total


def quantum_layer(weights, x, angle_scale=np.pi):
    """weights: (n_block, n_qubit, 3); x: (B, n_qubit).
    Moi block: RX(angle_scale*x) -> Rot(phi,theta,omega) -> CNOT vong. Tra <Z_q>, shape (B, n)."""
    nblk, n, _ = weights.shape
    B = x.shape[0]
    perm = cnot_ring_perm(n)
    state = jnp.zeros((B, 2 ** n), jnp.complex64).at[:, 0].set(1.0)
    ang = x * angle_scale
    c, s = jnp.cos(ang / 2), jnp.sin(ang / 2)
    for blk in range(nblk):
        for q in range(n):
            rx = jnp.stack([jnp.stack([c[:, q] + 0j, -1j * s[:, q]], -1),
                            jnp.stack([-1j * s[:, q], c[:, q] + 0j], -1)], -2)   # (B,2,2)
            U = jnp.einsum("ij,bjk->bik", rot_mat(*weights[blk, q]), rx)         # Rot * RX
            state = apply1(state, U, q, n)
        state = state[:, perm]
    probs = jnp.abs(state) ** 2
    idx = np.arange(2 ** n)
    signs = np.stack([1 - 2 * ((idx >> (n - 1 - q)) & 1) for q in range(n)], 1)
    return probs @ jnp.asarray(signs, jnp.float32)


# ------------------------------------------------------------------ regressor (Scenario A / B)
def reg_init(scn, kind, key, nq):
    k1, k2 = jax.random.split(key)
    if scn == "B" and kind == "classic":
        return {"lstm": lstm_init(k1, 1, nq), "fc": dense_init(k2, nq, 1)}
    if scn == "A" and kind == "classic":
        return {"fc1": dense_init(k1, nq, 2 ** nq), "fc": dense_init(k2, 2 ** nq, 1)}
    nblk = nq if scn == "B" else 1
    return {"w": jax.random.uniform(k1, (nblk, nq, 3), minval=0, maxval=2 * np.pi),
            "fc": dense_init(k2, nq, 1)}


def make_fwd(scn, kind, angle_scale):
    if kind == "hybrid":
        return lambda p, e: dense(p["fc"], quantum_layer(p["w"], e, angle_scale))[:, 0]
    if scn == "B":
        return lambda p, e: dense(p["fc"], lstm_run(p["lstm"], e[..., None])[:, -1])[:, 0]
    return lambda p, e: dense(p["fc"], jax.nn.relu(dense(p["fc1"], e)))[:, 0]


def count_params(p):
    return int(sum(np.prod(a.shape) for a in jax.tree_util.tree_leaves(p)))


# ------------------------------------------------------------------ huan luyen
def train(loss_fn, params, data, epochs, bs, lr, rng, val_fn=None, select_best=False):
    """Adam lr co dinh, batch co dinh, KHONG early stopping. Validation chi theo doi (mac dinh
    tra ve tham so o epoch cuoi, dung nhu bai bao); --select-best chon epoch val tot nhat."""
    data = [jnp.asarray(d) for d in data]
    opt = optax.adam(lr)
    st = opt.init(params)

    @jax.jit
    def step(params, st, *batch):
        l, g = jax.value_and_grad(loss_fn)(params, *batch)
        up, st = opt.update(g, st)
        return optax.apply_updates(params, up), st, l

    n = len(data[0]); bs = min(bs, n)
    best, best_p, curve, vcurve = np.inf, params, [], []
    for ep in range(epochs):
        perm = rng.permutation(n)
        tot, cnt = 0.0, 0
        for i in range(0, n - bs + 1, bs):
            idx = perm[i:i + bs]
            params, st, l = step(params, st, *[d[idx] for d in data])
            tot += float(l); cnt += 1
        curve.append(tot / max(cnt, 1))
        if val_fn is not None:
            v = float(val_fn(params)); vcurve.append(v)
            if v < best:
                best, best_p = v, params
    return (best_p if (val_fn is not None and select_best) else params), curve, vcurve


def predict(fn, p, X, chunk=2048):
    f = jax.jit(fn)
    return np.concatenate([np.array(f(p, jnp.asarray(X[i:i + chunk])))
                           for i in range(0, len(X), chunk)])


# ------------------------------------------------------------------ selftest
def selftest():
    import pennylane as qml
    for n, nblk in [(3, 3), (4, 1), (2, 2)]:
        dev = qml.device("default.qubit", wires=n)

        @qml.qnode(dev)
        def circ(inp, w):
            for b in range(nblk):
                qml.AngleEmbedding(inp * np.pi, wires=range(n), rotation="X")
                for q in range(n):
                    qml.Rot(*w[b, q], wires=q)
                for q in range(n):
                    qml.CNOT(wires=[q, (q + 1) % n])
            return [qml.expval(qml.PauliZ(q)) for q in range(n)]

        rng = np.random.default_rng(0)
        x = rng.uniform(-1, 1, (4, n)).astype(np.float32)
        w = rng.uniform(0, 2 * np.pi, (nblk, n, 3)).astype(np.float32)
        ref = np.array([[float(v) for v in circ(xi, w)] for xi in x])
        mine = np.array(quantum_layer(jnp.asarray(w), jnp.asarray(x), np.pi))
        err = np.abs(ref - mine).max()
        print(f"selftest n={n} blocks={nblk}: sai lech toi da JAX vs PennyLane = {err:.2e}")
        assert err < 1e-4
    # kiem tra CV: khong co diem train/val nao nam gan test hon gap
    n, W = 5000, 20
    for k in range(5):
        lab = make_labels(n, k, 5, W)
        te = np.where(lab == 3)[0]
        for t in (1, 2):
            idx = np.where(lab == t)[0]
            d = np.min(np.abs(idx[:, None] - te[None, ::50]))
            assert d >= W, (k, t, d)
        assert (lab == 2).sum() > 0 and (lab == 1).sum() > 0
    print("selftest: CV gap OK (khoang cach train/val - test >= gap)")


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv"); ap.add_argument("--col", default="temperature_2m")
    ap.add_argument("--last", type=int, default=0, help="0 = dung toan bo du lieu")
    ap.add_argument("--window", type=int, default=20)
    ap.add_argument("--nq", type=int, nargs="+", default=[2, 4, 6, 8, 10])
    ap.add_argument("--scenarios", nargs="+", default=["A", "B"], choices=["A", "B"])
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--ae-epochs", type=int, default=10)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--angle-scale", type=float, default=float(np.pi))
    ap.add_argument("--gap", type=int, default=0, help="0 = bang window")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--only-folds", type=int, nargs="+", default=None)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--select-best", action="store_true",
                    help="chon epoch val tot nhat (bai bao: val chi de theo doi)")
    ap.add_argument("--save-pred", action="store_true",
                    help="luu du doan tren tap test (de ve bieu do du bao) vao <out>_pred_f<k>.npz")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", default="paper_results")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
        if not a.csv:
            return

    W = a.window
    gap = a.gap or W
    series = pd.read_csv(a.csv)[a.col].astype(float).dropna().values
    if a.last:
        series = series[-a.last:]
    n = len(series)
    print(f"{n} diem | w={W} | gap={gap} | {a.folds} folds | Nq={a.nq} | scenarios={a.scenarios} "
          f"| epochs={a.epochs} | lr={a.lr} | bs={a.bs} | devices={jax.devices()}", flush=True)

    rows, curves = [], {}
    if a.resume and os.path.exists(a.out + ".csv"):
        rows = pd.read_csv(a.out + ".csv").to_dict("records")
        curves = json.load(open(a.out + "_curves.json"))
    done = {(r["scenario"], r["arch"], r["type"], int(r["fold"]), int(r.get("seed", 0)))
            for r in rows}
    t0 = time.time()

    def save():
        pd.DataFrame(rows).to_csv(a.out + ".csv", index=False)
        json.dump(curves, open(a.out + "_curves.json", "w"))

    for k in (a.only_folds if a.only_folds is not None else range(a.folds)):
        lab = make_labels(n, k, a.folds, gap)
        lo, hi = series[lab == 1].min(), series[lab == 1].max()
        sc = hi - lo
        s = ((series - lo) / sc).astype(np.float32)
        Xtr, ytr = make_windows(s, lab, 1, W)
        Xva, yva = make_windows(s, lab, 2, W)
        Xte, yte, tidx = make_windows(s, lab, 3, W, idx=True)
        preds = {}
        print(f"[fold{k}] train/val/test windows = {len(Xtr)}/{len(Xva)}/{len(Xte)}", flush=True)

        def emit(scn, arch, typ, pred, params, seed=0, **extra):
            mn = metrics(yte, pred)
            mc = metrics(yte * sc + lo, pred * sc + lo)
            r = dict(scenario=scn, arch=arch, type=typ, fold=k, seed=seed, params=params,
                     MSE=mn["MSE"], MAE=mn["MAE"], R2=mn["R2"],
                     MSE_C=mc["MSE"], RMSE_C=mc["MSE"] ** .5, MAE_C=mc["MAE"], **extra)
            rows.append(r); return r

        # --- tham chieu (khong thuoc bai bao) ---
        if ("ref", "-", "persistence", k, 0) not in done:
            emit("ref", "-", "persistence", Xte[:, -1, 0], 0)
            A = np.c_[Xtr[..., 0], np.ones(len(Xtr))]
            beta = np.linalg.lstsq(A, ytr, rcond=None)[0]
            emit("ref", "-", f"AR({W})", np.c_[Xte[..., 0], np.ones(len(Xte))] @ beta, W + 1)
            save()
        if a.save_pred:                     # AR(W) tinh lai (re) de luu du doan, khong anh huong ket qua
            A = np.c_[Xtr[..., 0], np.ones(len(Xtr))]
            beta = np.linalg.lstsq(A, ytr, rcond=None)[0]
            preds["AR"] = np.c_[Xte[..., 0], np.ones(len(Xte))] @ beta
            preds["persistence"] = Xte[:, -1, 0]

        for seed in range(a.seeds):
            for nq in a.nq:
                todo = [(scn, kind) for scn in a.scenarios for kind in ("classic", "hybrid")
                        if (scn, f"Q{nq}", kind, k, seed) not in done]
                if not todo:
                    continue
                base = a.seed + 1000 * seed + 100 * k + nq
                key = jax.random.PRNGKey(base); rng = np.random.default_rng(base)
                k_ae, *kk = jax.random.split(key, 5)
                ae, _, _ = train(ae_loss, ae_init(k_ae, nq), (Xtr,), a.ae_epochs, a.bs,
                                 a.lr, rng)
                enc = jax.jit(lambda x, ae=ae: encode(ae, x))
                f = lambda X: np.concatenate([np.array(enc(X[i:i + 1024]))
                                              for i in range(0, len(X), 1024)])
                Etr, Eva, Ete = f(Xtr), f(Xva), f(Xte)
                for j, (scn, kind) in enumerate(todo):
                    p0 = reg_init(scn, kind, kk[j % 4], nq)
                    fwd = make_fwd(scn, kind, a.angle_scale)
                    loss = lambda p, e, y, fwd=fwd: jnp.mean((fwd(p, e) - y) ** 2)
                    vfn = lambda p, fwd=fwd: float(np.mean((predict(fwd, p, Eva, chunk=1024) - yva) ** 2))  # chia chunk de Q12/Q14 khong het bo nho GPU
                    t1 = time.time()
                    p, cv, vc = train(loss, p0, (Etr, ytr), a.epochs, a.bs, a.lr, rng,
                                      vfn, a.select_best)
                    pr = predict(fwd, p, Ete)
                    if a.save_pred and seed == 0:
                        preds[f"{scn}_Q{nq}_{kind}"] = pr
                    r = emit(scn, f"Q{nq}", kind, pr, count_params(p0),
                             seed=seed, epoch_val_min=int(np.argmin(vc)) + 1,
                             train_s=round(time.time() - t1, 1))
                    curves[f"{scn}_Q{nq}_{kind}_f{k}_s{seed}"] = {"train": cv, "val": vc}
                    print(f"[{time.time() - t0:7.0f}s] f{k} s{seed} {scn} Q{nq:<2d} {kind:7s} "
                          f"MSE={r['MSE']:.5f} MAE={r['MAE']:.4f} R2={r['R2']:.4f} "
                          f"(MAE={r['MAE_C']:.3f}C)", flush=True)
                    save()

        if a.save_pred:
            np.savez(f"{a.out}_pred_f{k}.npz", y=yte, tidx=tidx, lo=lo, sc=sc, **preds)
            print(f"da luu {a.out}_pred_f{k}.npz: {sorted(preds)}", flush=True)

    d = pd.DataFrame(rows)
    print("\n=== Trung vi tren cac fold (MSE/MAE/R2 tren du lieu chuan hoa; MAE_C do C) ===")
    print(d.groupby(["scenario", "arch", "type"])[["MSE", "MAE", "R2", "MAE_C"]].median()
          .to_string(float_format=lambda v: f"{v:.5g}"))


if __name__ == "__main__":
    main()
