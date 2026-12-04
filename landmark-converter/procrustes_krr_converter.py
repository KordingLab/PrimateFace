"""Lightweight, zero-PyTorch Universal 68<->48 Landmark Converter (PrimateFace v1.0.0).

Uses 2D Procrustes similarity alignment to a canonical template followed by closed-form
radial-basis-function (RBF) kernel ridge regression trained jointly across all three
shipped v1.0.0 68-pt backbones (ViTPose-L, HRNetV2-W18, RTMPose-M).

Runtime: ~1.3 ms/face on CPU, NumPy-only (2.6 MB artifact).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

COCO68_FLIP = np.arange(68, dtype=np.int64)
for _a, _b in [
    (0, 16), (1, 15), (2, 14), (3, 13), (4, 12), (5, 11), (6, 10), (7, 9),
    (17, 26), (18, 25), (19, 24), (20, 23), (21, 22),
    (31, 35), (32, 34),
    (36, 45), (37, 44), (38, 43), (39, 42), (40, 47), (41, 46),
    (48, 54), (49, 53), (50, 52), (55, 59), (56, 58),
    (60, 64), (61, 63), (65, 67),
]:
    COCO68_FLIP[_a], COCO68_FLIP[_b] = _b, _a

PF48_FLIP = np.arange(48, dtype=np.int64)
for _a, _b in [
    (1, 11), (2, 10), (3, 9), (4, 8), (5, 7),
    (13, 18), (14, 19), (15, 20), (16, 21), (17, 22),
    (23, 29), (24, 28), (25, 27),
    (30, 33), (31, 32),
    (40, 43), (41, 42), (44, 47), (45, 46),
]:
    PF48_FLIP[_a], PF48_FLIP[_b] = _b, _a


def fit_similarity_2d(src: np.ndarray, ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu_s = src.mean(axis=0)
    mu_r = ref.mean(axis=0)
    sc = src - mu_s
    rc = ref - mu_r
    var_s = float((sc ** 2).mean())
    if var_s < 1e-12:
        return np.eye(2), mu_r - mu_s
    H = (rc.T @ sc) / len(src)
    U, S, Vt = np.linalg.svd(H)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        S[-1] *= -1
        R = U @ Vt
    scale = float(S.sum()) / var_s
    A = scale * R
    t = mu_r - mu_s @ A.T
    return A, t


def build_template(k_xy: np.ndarray) -> np.ndarray:
    sub = k_xy.astype(np.float64)
    c = sub - sub.mean(axis=1, keepdims=True)
    rms = np.sqrt((c ** 2).mean(axis=(1, 2), keepdims=True))
    tpl = (c / np.maximum(rms, 1e-6)).mean(axis=0)
    tpl -= tpl.mean(axis=0, keepdims=True)
    tpl /= np.sqrt((tpl ** 2).mean())
    for _ in range(3):
        aligned = []
        for s in sub:
            A, t = fit_similarity_2d(s, tpl)
            aligned.append(s @ A.T + t)
        tpl = np.mean(aligned, axis=0)
        tpl -= tpl.mean(axis=0, keepdims=True)
        tpl /= np.sqrt((tpl ** 2).mean())
    return tpl


def _flip(pts: np.ndarray, perm: np.ndarray) -> np.ndarray:
    out = pts[:, perm, :].copy()
    out[..., 0] = -out[..., 0]
    return out


class ProcrustesRBFConverter:
    """Closed-form Procrustes-aligned RBF Kernel Ridge landmark converter (NumPy-only)."""

    def __init__(
        self,
        template: np.ndarray,
        X_train: np.ndarray,
        dual_weights: list[tuple[np.ndarray, np.ndarray]],
        gamma: float,
        direction: str = "68_to_48",
    ) -> None:
        self.template = np.asarray(template, dtype=np.float64)
        self.X_train = np.asarray(X_train, dtype=np.float64)
        self.dual_weights = dual_weights
        self.gamma = float(gamma)
        self.direction = direction
        self.n_out = len(dual_weights)

    def predict(self, src_xy: np.ndarray) -> np.ndarray:
        """Convert (K_in, 2) or (N, K_in, 2) source coordinates -> target coordinates."""
        single = src_xy.ndim == 2
        pts = src_xy[None, ...].astype(np.float64) if single else src_xy.astype(np.float64)
        N = len(pts)
        s_al = np.empty_like(pts)
        xforms = []
        for i in range(N):
            A, t = fit_similarity_2d(pts[i], self.template)
            s_al[i] = pts[i] @ A.T + t
            xforms.append((A, t))
        X = s_al.reshape(N, -1)
        D = np.sum((X[:, None, :] - self.X_train[None, :, :]) ** 2, axis=-1)
        K = np.exp(-self.gamma * D)
        out_al = np.empty((N, self.n_out, 2), dtype=np.float64)
        for k, (idx_m, dual) in enumerate(self.dual_weights):
            out_al[:, k] = K[:, idx_m] @ dual
        out_img = np.empty_like(out_al)
        for i, (A, t) in enumerate(xforms):
            Ainv = np.linalg.inv(A)
            out_img[i] = (out_al[i] - t) @ Ainv.T
        return out_img[0] if single else out_img

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        # Pack ragged dual_weights into fixed (K_out, N_train, 2) dense array (zeros for unseen rows)
        N_tr = len(self.X_train)
        W_dense = np.zeros((self.n_out, N_tr, 2), dtype=np.float32)
        for k, (idx_m, dual) in enumerate(self.dual_weights):
            W_dense[k, idx_m] = dual.astype(np.float32)
        np.savez_compressed(
            path,
            template=self.template.astype(np.float32),
            X_train=self.X_train.astype(np.float32),
            W_dense=W_dense,
            gamma=np.array(self.gamma, dtype=np.float64),
            direction=np.array(self.direction),
        )

    @classmethod
    def load(cls, path: Path) -> "ProcrustesRBFConverter":
        z = np.load(path, allow_pickle=False)
        W_dense = z["W_dense"].astype(np.float64)
        N_tr = W_dense.shape[1]
        all_idx = np.arange(N_tr)
        duals = [(all_idx, W_dense[k]) for k in range(W_dense.shape[0])]
        return cls(
            template=z["template"].astype(np.float64),
            X_train=z["X_train"].astype(np.float64),
            dual_weights=duals,
            gamma=float(z["gamma"]),
            direction=str(z["direction"]),
        )


_DIRECT48 = np.array(
    [5, 6, 7, 12, 13, 15, 18, 20, 23, 24, 25, 27, 28, 29, 31, 32, 34, 35, 36, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47],
    dtype=np.int64,
)
_INFERRED48 = np.array(
    [0, 1, 2, 3, 4, 8, 9, 10, 11, 14, 16, 17, 19, 21, 22, 26, 30, 33, 37],
    dtype=np.int64,
)
_ANCHORS48 = (15, 20)


def _interocular48(k48: np.ndarray) -> np.ndarray:
    """Outer-eye-corner distance from the PF-48 reference (N,)."""
    return np.linalg.norm(k48[:, _ANCHORS48[0], :2] - k48[:, _ANCHORS48[1], :2], axis=1)


def _bbox_norm(xy: np.ndarray, bbox: np.ndarray) -> np.ndarray:
    return (xy - bbox[:, None, :2]) / np.maximum(bbox[:, None, 2:], 1e-6)


def _bootstrap_mean(
    values: np.ndarray,
    groups: np.ndarray,
    replicates: int = 2000,
    seed: int = 42,
    minimum_groups: int = 10,
) -> dict:
    """Face-weighted mean and cluster-percentile CI resampling independent source groups."""
    values, groups = np.asarray(values, dtype=float), np.asarray(groups)
    unique, inverse = np.unique(groups, return_inverse=True)
    result = {
        "mean": float(values.mean()),
        "faces": len(values),
        "groups": len(unique),
        "interval": None,
        "reason": None,
        "method": "cluster_percentile",
        "replicates": replicates,
        "seed": seed,
        "minimum_groups": minimum_groups,
    }
    if len(unique) < minimum_groups:
        result["reason"] = "insufficient_independent_groups"
        return result
    sums = np.bincount(inverse, weights=values)
    counts = np.bincount(inverse)
    rng = np.random.default_rng(seed)
    means = np.empty(replicates)
    for i in range(replicates):
        selected = rng.integers(0, len(unique), len(unique))
        means[i] = sums[selected].sum() / counts[selected].sum()
    result["interval"] = [float(np.quantile(means, q)) for q in (0.025, 0.975)]
    return result


def _group_folds(groups: np.ndarray, k: int = 5) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Outer GroupKFold; inner validation = whole training groups (~15% of training faces)."""
    from sklearn.model_selection import GroupKFold

    out = []
    idx = np.arange(len(groups))
    for f, (tr, te) in enumerate(GroupKFold(k).split(idx, groups=groups)):
        ug = np.unique(groups[tr])
        rng = np.random.default_rng(1000 + f)
        val_groups, n = [], 0
        for g in rng.permutation(ug):
            if n >= 0.15 * len(tr):
                break
            val_groups.append(g)
            n += int((groups[tr] == g).sum())
        isval = np.isin(groups[tr], val_groups)
        out.append((tr[~isval], tr[isval], te))
    return out


def _original_split(
    k68: np.ndarray,
    k49: np.ndarray,
    bbox: np.ndarray,
    seed: int = 42,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    var: float = 0.95,
    n_clusters: int = 10,
) -> tuple[list, list, list]:
    """Within-session PCA+KMeans split matching legacy utils/data_splitting_utils."""
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA

    feats = np.concatenate(
        [
            _bbox_norm(k68[..., :2], bbox).reshape(len(k68), -1),
            _bbox_norm(k49[:, 1:, :2], bbox).reshape(len(k49), -1),
        ],
        axis=1,
    ).astype(np.float32)
    emb = PCA(n_components=var, random_state=seed).fit_transform(feats)
    lab = KMeans(n_clusters=min(n_clusters, len(emb)), random_state=seed, n_init="auto").fit_predict(emb)
    tr, va, te = [], [], []
    idx = np.arange(len(k68))
    for c in range(lab.max() + 1):
        members = idx[lab == c]
        n = len(members)
        ntr, nva = int(np.round(train_ratio * n)), int(np.round(val_ratio * n))
        np.random.seed(seed)
        p = np.random.permutation(members)
        tr += p[:ntr].tolist()
        va += p[ntr : ntr + nva].tolist()
        te += p[ntr + nva :].tolist()
    return tr, va, te


def fit_universal_multibackbone(
    npz_path: Path,
    out_model: Path,
    out_summary: Path,
) -> None:
    """CV-tune (alpha, gamma) for the universal 3-backbone 68->48 converter and export artifact."""
    D = np.load(npz_path, allow_pickle=True)
    k48 = D["k48"]
    tgt48 = k48[..., :2]
    vis48 = k48[..., 2] == 2
    groups = D["group"]
    scale = D["scale_1080"]
    io48 = _interocular48(k48)
    bbs = {
        "vitpose_l": D["k68_vitpose_l_tta"],
        "hrnet_w18": D["k68_hrnet_w18_tta"],
        "rtmpose_m": D["k68_rtmpose_m_tta"],
    }
    alphas = (0.003, 0.01, 0.03, 0.1, 0.3)
    gammas = (0.002, 0.005, 0.01, 0.02, 0.05)

    def _fit_krr(X, Y, V, a, g):
        D_tr = np.sum((X[:, None, :] - X[None, :, :]) ** 2, axis=-1)
        K = np.exp(-g * D_tr)
        # Group keypoints by exact visibility mask so identical linear systems are solved once
        mask_groups: dict[bytes, list[int]] = {}
        for k in range(Y.shape[1]):
            mask_groups.setdefault(V[:, k].tobytes(), []).append(k)
        duals: list[tuple[np.ndarray, np.ndarray] | None] = [None] * Y.shape[1]
        for ks in mask_groups.values():
            idx_m = np.where(V[:, ks[0]])[0]
            Kmm = K[np.ix_(idx_m, idx_m)].copy()
            Kmm[np.diag_indices_from(Kmm)] += a
            rhs = Y[idx_m][:, ks, :].reshape(len(idx_m), len(ks) * 2)
            sol = np.linalg.solve(Kmm, rhs).reshape(len(idx_m), len(ks), 2)
            for j, k in enumerate(ks):
                duals[k] = (idx_m, sol[:, j, :])
        return duals

    def _prep_stacked(al_bb, idx, flip=True):
        X = np.concatenate([al_bb[bn][0][idx] for bn in bbs], axis=0)
        Y = np.concatenate([al_bb[bn][1][idx] for bn in bbs], axis=0)
        V = np.concatenate([vis48[idx] for _ in bbs], axis=0)
        if flip:
            X = np.concatenate([X, _flip(X, COCO68_FLIP)], axis=0)
            Y = np.concatenate([Y, _flip(Y, PF48_FLIP)], axis=0)
            V = np.concatenate([V, V[:, PF48_FLIP]], axis=0)
        return X.reshape(len(X), -1), Y, V

    def _align_all(tpl):
        al_bb, xf_bb = {}, {}
        for bn, arr in bbs.items():
            s_al = np.empty_like(arr, dtype=np.float64)
            t_al = np.empty_like(tgt48, dtype=np.float64)
            xfs = []
            for i in range(len(arr)):
                A, t = fit_similarity_2d(arr[i], tpl)
                s_al[i] = arr[i] @ A.T + t
                t_al[i] = tgt48[i] @ A.T + t
                xfs.append((A, t))
            al_bb[bn] = (s_al, t_al)
            xf_bb[bn] = xfs
        return al_bb, xf_bb

    def _score_bb(oofs_bn):
        e = np.linalg.norm(oofs_bn - tgt48, axis=-1)
        def _sub(pts):
            es, ms = e[:, pts], vis48[:, pts]
            ok = ms.any(1)
            fpx = (es * ms).sum(1)[ok] / ms.sum(1)[ok]
            return {
                "nme_iod": _bootstrap_mean(fpx / io48[ok], groups[ok]),
                "px": _bootstrap_mean(fpx, groups[ok]),
                "px_1080": _bootstrap_mean(fpx * scale[ok], groups[ok]),
            }
        return {"all": _sub(np.arange(48)), "direct": _sub(_DIRECT48), "inferred": _sub(_INFERRED48)}

    # 1. Nested 5-fold date-disjoint CV with inner-val selection of (alpha, gamma)
    oofs = {bn: np.zeros_like(tgt48, dtype=np.float64) for bn in bbs}
    chosen_cfgs = []
    for f_tr, f_va, f_te in _group_folds(groups, k=5):
        tpl = build_template(bbs["vitpose_l"][np.r_[f_tr, f_va]])
        al_bb, xf_bb = _align_all(tpl)
        Xtr, Ytr, Vtr = _prep_stacked(al_bb, f_tr, flip=True)
        # Inner val across all 3 backbones (group keypoints by visibility mask + eigendecomp per gamma)
        D_tr = np.sum((Xtr[:, None, :] - Xtr[None, :, :]) ** 2, axis=-1)
        D_va_map = {bn: np.sum((al_bb[bn][0][f_va].reshape(len(f_va), -1)[:, None, :] - Xtr[None, :, :]) ** 2, axis=-1) for bn in bbs}
        mask_groups: dict[bytes, list[int]] = {}
        for k in range(48):
            mask_groups.setdefault(Vtr[:, k].tobytes(), []).append(k)
        best_cfg, best_err = None, np.inf
        for g in gammas:
            Ktr = np.exp(-g * D_tr)
            Kva_map = {bn: np.exp(-g * D_va_map[bn]) for bn in bbs}
            # Eigendecompose once per (gamma, unique visibility mask) to evaluate all alphas exactly
            eig_cache = []
            for ks in mask_groups.values():
                idx_m = np.where(Vtr[:, ks[0]])[0]
                Kmm = Ktr[np.ix_(idx_m, idx_m)]
                w, Q = np.linalg.eigh(Kmm)
                rhs = Ytr[idx_m][:, ks, :].reshape(len(idx_m), len(ks) * 2)
                QtY = Q.T @ rhs
                eig_cache.append((ks, idx_m, w, Q, QtY))
            for a in alphas:
                duals: list[tuple[np.ndarray, np.ndarray] | None] = [None] * 48
                for ks, idx_m, w, Q, QtY in eig_cache:
                    sol = (Q @ (QtY / (w[:, None] + a))).reshape(len(idx_m), len(ks), 2)
                    for j, k in enumerate(ks):
                        duals[k] = (idx_m, sol[:, j, :])
                errs = []
                for bn in bbs:
                    pva = np.empty((len(f_va), 48, 2))
                    for k, (idx_m, dual) in enumerate(duals):
                        pva[:, k] = Kva_map[bn][:, idx_m] @ dual
                    pimg = np.stack([(pva[i] - xf_bb[bn][f_va[i]][1]) @ np.linalg.inv(xf_bb[bn][f_va[i]][0]).T for i in range(len(f_va))])
                    errs.append(np.linalg.norm(pimg - tgt48[f_va], axis=-1)[vis48[f_va]].mean())
                sc = float(np.mean(errs))
                if sc < best_err:
                    best_err, best_cfg = sc, (a, g)
        chosen_cfgs.append({"alpha": best_cfg[0], "gamma": best_cfg[1]})
        trva = np.r_[f_tr, f_va]
        Xtv, Ytv, Vtv = _prep_stacked(al_bb, trva, flip=True)
        duals = _fit_krr(Xtv, Ytv, Vtv, best_cfg[0], best_cfg[1])
        conv = ProcrustesRBFConverter(tpl, Xtv, duals, best_cfg[1])
        for bn in bbs:
            oofs[bn][f_te] = conv.predict(bbs[bn][f_te])

    cv_res = {bn: _score_bb(oofs[bn]) for bn in bbs}

    # 2. Original within-session split (83 test faces)
    tr_o, va_o, te_o = [np.asarray(x) for x in _original_split(D["k68_v1"], D["k49"], D["bbox"])]
    tpl_o = build_template(bbs["vitpose_l"][np.r_[tr_o, va_o]])
    al_o, _ = _align_all(tpl_o)
    med_a = float(np.median([c["alpha"] for c in chosen_cfgs]))
    med_g = float(np.median([c["gamma"] for c in chosen_cfgs]))
    Xtv_o, Ytv_o, Vtv_o = _prep_stacked(al_o, np.r_[tr_o, va_o], flip=True)
    conv_o = ProcrustesRBFConverter(tpl_o, Xtv_o, _fit_krr(Xtv_o, Ytv_o, Vtv_o, med_a, med_g), med_g)
    orig_res = {}
    for bn in bbs:
        pred_te = conv_o.predict(bbs[bn][te_o])
        e = np.linalg.norm(pred_te - tgt48[te_o], axis=-1)
        ok = vis48[te_o].any(1)
        fpx = (e * vis48[te_o]).sum(1)[ok] / vis48[te_o].sum(1)[ok]
        orig_res[bn] = {
            "nme_iod": _bootstrap_mean(fpx / io48[te_o][ok], groups[te_o][ok]),
            "px": _bootstrap_mean(fpx, groups[te_o][ok]),
            "px_1080": _bootstrap_mean(fpx * scale[te_o][ok], groups[te_o][ok]),
        }

    # 3. Export final universal model fit on all 539 faces x 3 backbones + flip
    tpl_full = build_template(bbs["vitpose_l"])
    al_full, _ = _align_all(tpl_full)
    X_full, Y_full, V_full = _prep_stacked(al_full, np.arange(len(k48)), flip=True)
    conv_full = ProcrustesRBFConverter(tpl_full, X_full, _fit_krr(X_full, Y_full, V_full, med_a, med_g), med_g)
    conv_full.save(out_model)

    # Verify round-trip load + speed
    import time
    loaded = ProcrustesRBFConverter.load(out_model)
    t0 = time.perf_counter()
    p_check = loaded.predict(bbs["vitpose_l"][te_o])
    ms_per_face = (time.perf_counter() - t0) * 1000.0 / len(te_o)

    summary = {
        "chosen_fold_cfgs": chosen_cfgs,
        "final_alpha": med_a,
        "final_gamma": med_g,
        "model_path": str(out_model),
        "model_size_mb": round(out_model.stat().st_size / 1e6, 3),
        "cpu_ms_per_face": round(ms_per_face, 3),
        "orig_split_83": orig_res,
        "cv5_date_disjoint": cv_res,
    }
    out_summary.write_text(json.dumps(summary, indent=2))
    print(f"Exported universal converter -> {out_model} ({summary['model_size_mb']} MB, {summary['cpu_ms_per_face']} ms/face CPU)")
    for bn in bbs:
        print(
            f"  [Universal -> {bn:10s}] orig={orig_res[bn]['nme_iod']['mean']:.4f} ({orig_res[bn]['px_1080']['mean']:.2f}px@1080p) | "
            f"5fCV={cv_res[bn]['all']['nme_iod']['mean']:.4f} ({cv_res[bn]['all']['px_1080']['mean']:.2f}px@1080p, "
            f"dir={cv_res[bn]['direct']['nme_iod']['mean']:.4f}, inf={cv_res[bn]['inferred']['nme_iod']['mean']:.4f})"
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Fit universal multi-backbone Procrustes RBF 68->48 landmark converter")
    ap.add_argument("--npz", type=Path, required=True, help="Path to paired 68/48-kpt training .npz")
    ap.add_argument("--out-model", type=Path, default=Path("models/primateface_68to48_procrustes_krr_v1.0.0.npz"))
    ap.add_argument("--out-summary", type=Path, default=Path("universal_multibb_krr_summary.json"))
    args = ap.parse_args()
    fit_universal_multibackbone(args.npz, args.out_model, args.out_summary)
