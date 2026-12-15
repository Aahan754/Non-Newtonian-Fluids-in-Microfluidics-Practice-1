"""Train a small PyTorch MLP on the grouped tube-flow bundle."""
from __future__ import annotations
import argparse, json, random
from pathlib import Path
import numpy as np
import torch
from torch import nn


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    error = y_pred - y_true
    ss_res = float(np.square(error).sum())
    ss_tot = float(np.square(y_true - y_true.mean()).sum())
    return {"mae_normalized": float(np.abs(error).mean()),
            "rmse_normalized": float(np.sqrt(np.square(error).mean())),
            "r2_normalized": float(1 - ss_res / ss_tot) if ss_tot else float("nan")}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", default="data/processed/haase_2017/training/tube_powerlaw_training.npz")
    parser.add_argument("--manifest", default="data/processed/haase_2017/training/tube_powerlaw_training_manifest.json")
    parser.add_argument("--output", default="data/processed/haase_2017/training/tube_mlp_baseline.json")
    parser.add_argument("--epochs", type=int, default=1200)
    parser.add_argument("--patience", type=int, default=100)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    data = np.load(args.bundle)
    manifest = json.loads(Path(args.manifest).read_text())
    def tensor(key): return torch.tensor(data[key], dtype=torch.float32)
    xtr,ytr=tensor("x_train"),tensor("y_train")
    xv,yv=tensor("x_validation"),tensor("y_validation")
    xt,yt=tensor("x_test"),tensor("y_test")
    model=nn.Sequential(nn.Linear(xtr.shape[1],32),nn.Tanh(),nn.Linear(32,32),nn.Tanh(),nn.Linear(32,ytr.shape[1]))
    optimizer=torch.optim.Adam(model.parameters(),lr=1e-3,weight_decay=1e-5)
    loss_fn=nn.MSELoss()
    best=float("inf"); best_state=None; best_epoch=0; stale=0
    for epoch in range(1,args.epochs+1):
        model.train(); optimizer.zero_grad(); loss=loss_fn(model(xtr),ytr); loss.backward(); optimizer.step()
        model.eval()
        with torch.no_grad(): val=float(loss_fn(model(xv),yv))
        if val < best - 1e-8:
            best=val; best_epoch=epoch; stale=0
            best_state={k:v.detach().clone() for k,v in model.state_dict().items()}
        else:
            stale+=1
        if stale>=args.patience: break
    if best_state is None: raise RuntimeError("Training did not produce a checkpoint")
    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        pred=model(xt).cpu().numpy(); actual=yt.cpu().numpy()
    y_scale=np.asarray(manifest["normalization"]["targets"]["scale"],dtype=np.float32)
    y_mean=np.asarray(manifest["normalization"]["targets"]["mean"],dtype=np.float32)
    pred_physical=pred*y_scale+y_mean
    actual_physical=actual*y_scale+y_mean
    physical_error=pred_physical-actual_physical
    physical_ss_res=float(np.square(physical_error).sum())
    physical_ss_tot=float(np.square(actual_physical-actual_physical.mean()).sum())
    physical_metrics={
        "mae_b_over_R":float(np.abs(physical_error).mean()),
        "rmse_b_over_R":float(np.sqrt(np.square(physical_error).mean())),
        "r2_b_over_R":float(1-physical_ss_res/physical_ss_tot) if physical_ss_tot else float("nan"),
    }
    result={
        "model":"2-32-32-1 MLP with tanh; Adam; MSE; early stopping",
        "best_epoch":best_epoch,"epochs_run":epoch,"validation_mse_normalized":best,
        "test_metrics_normalized":metrics(actual,pred),
        "test_metrics_physical_units":physical_metrics,
        "test_groups":manifest["groups_by_partition"]["test"],
        "warning":"Small published benchmark. Test set holds out power-law-index group(s) at epsilon=0.5; this is not independent validation of CFD or generalization to unseen geometry.",
    }
    Path(args.output).parent.mkdir(parents=True,exist_ok=True)
    Path(args.output).write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))

if __name__=="__main__": main()
