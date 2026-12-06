"""Verify held-out evaluation integrity: no train/test leakage.

Checks:
1. Test/eval actions differ from ALL training actions (nearest-neighbour distance)
2. Test .npz states are not copies of training .npz states
3. Checkpoint weights (not random init) drive the predictions
4. Timeline: checkpoint saved BEFORE test data was generated
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from worldmodel import WorldModel, FieldScaler, load_ckpt, get_device, WM_CONFIG
from worldmodel.data.loader import norm_action, ACTION_LO, ACTION_HI

FIELD_NAMES = ["PRES", "SG", "Calcite", "Kaolinite", "Anorthite"]


def r2(pred: np.ndarray, true: np.ndarray) -> float:
    ss_res = np.sum((pred - true) ** 2)
    ss_tot = np.sum((true - true.mean()) ** 2)
    return 1.0 - ss_res / ss_tot


def main():
    print("=" * 70)
    print("LEAKAGE VERIFICATION")
    print("=" * 70)

    # ---------- Check 1: action-space separation ----------
    train_manifest = json.loads(Path("runs/train_data_5000/manifest.json").read_text())
    test_manifest = json.loads(Path("runs/test_5000/manifest.json").read_text())
    eval_manifest = json.loads(Path("runs/eval_5000/manifest.json").read_text())

    def actions(manifest):
        return np.array([[m["stg"], m["bhp"], m["shutin_year"]] for m in manifest])

    A_train = norm_action(actions(train_manifest))   # (64, 3) in [-1, 1]
    A_test = norm_action(actions(test_manifest))     # (10, 3)
    A_eval = norm_action(actions(eval_manifest))     # (8, 3)

    # Nearest-neighbour distance from each held-out action to the closest TRAINING action
    d_test = np.array([np.min(np.linalg.norm(A_train - a, axis=1)) for a in A_test])
    d_eval = np.array([np.min(np.linalg.norm(A_train - a, axis=1)) for a in A_eval])
    # Intra-test separation: exclude self-distance (diagonal)
    dmat = np.linalg.norm(A_test[:, None, :] - A_test[None, :, :], axis=2)
    np.fill_diagonal(dmat, np.inf)
    d_tt = dmat.min(axis=1)

    print("\n[1] Action-space separation (normalised distance to nearest TRAIN action)")
    print(f"    test  set: min={d_test.min():.4f}  mean={d_test.mean():.4f}  max={d_test.max():.4f}")
    print(f"    eval  set: min={d_eval.min():.4f}  mean={d_eval.mean():.4f}  max={d_eval.max():.4f}")
    print(f"    closest pair WITHIN test set (excl. self): {d_tt.min():.4f}")
    print("    -> PASS" if d_test.min() > 1e-6 and d_eval.min() > 1e-6 else "    -> FAIL")

    # ---------- Check 2: states are not copies ----------
    print("\n[2] State arrays differ between train and test (same file name, different runs)")
    for name in ["g000", "g005"]:
        s_tr = np.load(f"runs/train_data_5000/{name}.npz")["states"]
        s_te = np.load(f"runs/test_5000/{name}.npz")["states"]
        n = min(len(s_tr), len(s_te))
        diff = float(np.abs(s_tr[:n] - s_te[:n]).mean())
        ident = bool(np.array_equal(s_tr[:n], s_te[:n]))
        print(f"    {name}: mean |train - test| = {diff:.2f}  identical={ident}")
        print("    -> PASS" if not ident else "    -> FAIL")

    # ---------- Check 3: checkpoint weights drive the predictions ----------
    print("\n[3] Sanity: trained checkpoint vs random-init on the SAME test transitions")
    device = get_device()
    scaler = FieldScaler().load(Path("runs/worldmodel/geochem_scaler.json"))

    data = np.load("runs/test_5000/g004.npz")
    states = data["states"][:24]
    times = data["times"][:24]
    action = norm_action(data["action"])
    S_t = scaler.transform(states[:-1].astype(np.float32)).astype(np.float32)
    S_next = scaler.transform(states[1:].astype(np.float32)).astype(np.float32)
    dts = ((times[1:] - times[:-1]) / 365.25 / 1000.0).astype(np.float32)
    A_t = np.repeat(action[None, :], len(S_t), axis=0).astype(np.float32)

    s_t = torch.from_numpy(S_t)
    a_t = torch.from_numpy(A_t)
    dt = torch.from_numpy(dts).unsqueeze(-1)
    s_true = torch.from_numpy(S_next)

    def one_step_r2(model):
        model.eval()
        with torch.no_grad():
            s_pred, _, _ = model(s_t, a_t, dt)
        pred = scaler.inverse_transform(s_pred.numpy())
        true = scaler.inverse_transform(s_true.numpy())
        return {f: r2(pred[:, c].ravel(), true[:, c].ravel()) for c, f in enumerate(FIELD_NAMES)}

    # trained checkpoint
    ckpt_model = WorldModel(in_channels=5, latent_dim=64, action_dim=3,
                            grid_shape=(4, 9, 9),
                            base_channels=WM_CONFIG.base_channels,
                            transition_hidden=WM_CONFIG.transition_hidden)
    meta = load_ckpt(ckpt_model, Path("runs/worldmodel/checkpoints/geochem.pt"), device="cpu")
    r2_trained = one_step_r2(ckpt_model)

    # fresh random weights, same architecture
    torch.manual_seed(0)
    rand_model = WorldModel(in_channels=5, latent_dim=64, action_dim=3,
                            grid_shape=(4, 9, 9),
                            base_channels=WM_CONFIG.base_channels,
                            transition_hidden=WM_CONFIG.transition_hidden)
    r2_random = one_step_r2(rand_model)

    print(f"    {'field':12s} {'R2 (checkpoint)':>16s} {'R2 (random init)':>17s}")
    for f in FIELD_NAMES:
        print(f"    {f:12s} {r2_trained[f]:>16.4f} {r2_random[f]:>17.4f}")
    ok = all(r2_trained[f] > r2_random[f] + 0.5 for f in FIELD_NAMES)
    print("    -> PASS (weights are doing the work, not an evaluation bug)" if ok else "    -> FAIL")

    # ---------- Check 4: timeline ----------
    print("\n[4] Timeline: checkpoint saved before held-out data generated")
    ckpt_time = Path("runs/worldmodel/checkpoints/geochem.pt").stat().st_mtime
    test_time = Path("runs/test_5000/g000.npz").stat().st_mtime
    eval_time = Path("runs/eval_5000/g000.npz").stat().st_mtime
    import datetime as dtm
    fmt = lambda t: dtm.datetime.fromtimestamp(t).strftime("%Y-%m-%d %H:%M")
    print(f"    checkpoint trained : {fmt(ckpt_time)}")
    print(f"    eval data (123)    : {fmt(eval_time)}")
    print(f"    test data (999)    : {fmt(test_time)}")
    ok4 = ckpt_time < eval_time and ckpt_time < test_time
    print("    -> PASS" if ok4 else "    -> FAIL")

    print("\n" + "=" * 70)
    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
