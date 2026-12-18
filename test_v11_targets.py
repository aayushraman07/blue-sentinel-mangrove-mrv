"""Nodata/dirty-label regression tests; no model training required."""
import numpy as np
import torch
import blue_sentinel_v11_kaggle as bs


def main():
    cfg = bs.Config(patch_size=32, temporal_steps=2)
    h = w = 32
    targets = bs._default_targets(h, w, cfg)
    targets["depth"] = np.zeros((h, w), np.float32)
    targets["label"][0, 0] = 6
    targets["species"][0, 1] = 3
    targets["change"][0, 2] = 2
    targets["carbon"][0, 3] = np.nan
    targets["eco"][0, 4, 1] = np.nan
    targets["risk"][0, 5] = np.nan
    targets["change_year"][0, 6] = np.nan
    targets["gedi"][0, 7] = np.nan
    targets["depth"][0, 8] = np.nan
    batch = {"x": torch.randn(1, 2, bs.N_CH, h, w),
             "dates": torch.tensor([[2020.0, 2021.0]])}
    for key, value in targets.items():
        batch[key] = torch.from_numpy(np.asarray(value))[None]
    tg = bs.build_targets(batch, cfg)
    assert not bool(tg["seg"][1][0, 0, 0])
    assert not bool(tg["species"][1][0, 0, 1])
    assert not bool(tg["change"][1][0, 0, 2])
    for key in ("carbon", "eco", "risk", "change_year", "hydro", "canopy"):
        assert torch.isfinite(tg[key][0]).all(), key

    fns = bs._loss_fns(cfg, np.ones(cfg.num_classes, np.float32))
    pred = {
        "seg": torch.randn(1, 6, h, w),
        "seg_deep": torch.randn(1, 6, h // 2, w // 2),
        "species": torch.randn(1, 3, h, w),
        "carbon": torch.randn(1, 2, h, w),
        "eco": torch.randn(1, 2, h, w),
        "risk": torch.randn(1, 1, h, w),
        "quality": torch.randn(1, 1, h, w),
        "boundary": torch.randn(1, 1, h, w),
        "hydro_mu": torch.rand(1, 1, h, w),
        "hydro_var": torch.rand(1, 1, h, w) + 0.01,
        "canopy": torch.randn(1, 1, h, w),
        "change": torch.randn(1, 1, h, w),
        "change_year": torch.randn(1, 1, h, w),
        "recovery": torch.randn(1, 1, h, w),
        "damage": torch.randn(1, 1, h, w),
    }
    for name in bs.ALL_TASKS:
        target, valid = tg[name]
        if name == "hydro":
            loss = fns[name](pred["hydro_mu"], pred["hydro_var"], target, valid)
        elif name == "carbon":
            loss = fns[name](pred[name], target, valid)
        elif name == "eco":
            loss = fns[name](pred[name], target, valid.unsqueeze(1))
        elif name in ("risk", "quality", "boundary", "change", "recovery",
                      "damage", "change_year"):
            loss = fns[name](pred[name][:, 0], target, valid)
        else:
            loss = fns[name](pred[name], target, valid)
        assert torch.isfinite(loss), (name, loss)

    pr = bs.ChangePRMetrics(thresholds=(0.25, 0.5, 0.75), bins=4)
    logits = torch.tensor([-10.0, 10.0, -10.0, 10.0])
    labels = torch.tensor([0.0, 1.0, 0.0, 1.0])
    valid = torch.ones(4, dtype=torch.bool)
    pr.update(logits, labels, valid)
    summary = pr.summary()
    assert summary["positive_pixels"] == 2 and summary["negative_pixels"] == 2
    assert summary["best"]["f1"] > 0.999
    restored = bs.ChangePRMetrics(thresholds=(0.25, 0.5, 0.75), bins=4)
    restored.load_summary(summary)
    assert restored.summary()["best"]["f1"] == summary["best"]["f1"]

    cm = bs.ConfusionMatrix(6)
    cm.cm = np.eye(6, dtype=np.int64); cm.cm[5, 5] = 0
    assert cm.miou() == 1.0
    assert abs(cm.miou(zero_absent=True) - 5 / 6) < 1e-6

    nodata_cfg = bs.Config(patch_size=32, temporal_steps=2, dim=8,
                           depths=(1, 1, 1, 1), d_state=4,
                           change_widths=(16, 12, 8), time_embed_dim=8)
    model = bs.BlueSentinelV11(nodata_cfg, np.zeros(bs.N_CH, np.float32),
                               np.ones(bs.N_CH, np.float32)).eval()
    xa = torch.randn(1, 2, bs.N_CH, 32, 32)
    xb = xa.clone()
    xa[:, :, bs.CH_SCL] = 0; xb[:, :, bs.CH_SCL] = 0
    xb[:, :, :bs.CH_SCL] = torch.randn_like(xb[:, :, :bs.CH_SCL])
    with torch.no_grad():
        ya = model(xa)["seg"]; yb = model(xb)["seg"]
    assert torch.equal(ya, yb), "SCL=0 nodata leaked into model features"
    print("PASS: dirty labels, PR metrics, absent-class policy and nodata masking")


if __name__ == "__main__":
    main()
