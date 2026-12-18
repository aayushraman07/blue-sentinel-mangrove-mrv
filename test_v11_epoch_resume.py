"""Epoch-complete resume must restore the next epoch's RNG and optimizer state."""
from pathlib import Path
import os
import shutil
import tempfile

import torch
import blue_sentinel_v11_kaggle as bs


class SessionCut(RuntimeError):
    pass


def config(data_root):
    return bs.Config(
        train_dir=str(data_root / "train"), val_dir=str(data_root / "val"),
        patch_size=32, train_stride=32, temporal_steps=2,
        max_train_patches=8, max_val_patches=2,
        dim=8, depths=(1, 1, 1, 1), d_state=4,
        change_widths=(16, 12, 8), time_embed_dim=8,
        batch_size=2, grad_accum=2, num_workers=0,
        epochs=2, phase1_end=1, phase2_end=2,
        early_stop_min_epoch=5, early_stop_patience=3,
        checkpoint_steps=1000, host_rss_limit_mb=0,
        amp=False, deterministic=True, infer_tta=False,
        mirror_gpus=False, ckpt_min_tokens=4096,
    )


def weights(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    return {k: v.detach().cpu().clone() for k, v in ckpt["model"].items()}


def main():
    parent = "/tmp/opencode" if os.path.isdir("/tmp/opencode") else None
    tmp = Path(tempfile.mkdtemp(prefix="bs11-epoch-resume-", dir=parent))
    try:
        data = tmp / "data"
        cfg = config(data)
        for split, count in (("train", 2), ("val", 1)):
            for scene in range(count):
                bs._write_dummy_scene(str(data), f"{split}/scene_{scene}", cfg,
                                      cfg.temporal_steps, seed=scene)
        control = tmp / "control"; resumed = tmp / "resumed"
        control.mkdir(); resumed.mkdir()
        original_save = bs._atomic_torch_save
        epoch1_reference = control / "epoch1_reference.pt"

        def preserve_epoch1(payload, path):
            original_save(payload, path)
            if payload.get("epoch_complete") and payload.get("epoch") == 1 \
                    and str(path).endswith("last_v11.pt"):
                original_save(payload, str(epoch1_reference))

        bs.WORK_DIR = str(control)
        bs._atomic_torch_save = preserve_epoch1
        try:
            bs.train(cfg)
        finally:
            bs._atomic_torch_save = original_save
        expected = weights(control / "last_v11.pt")

        fired = {"value": False}

        def cut_after_complete_epoch(payload, path):
            original_save(payload, path)
            if payload.get("epoch_complete") and payload.get("epoch") == 1 \
                    and not fired["value"]:
                fired["value"] = True
                raise SessionCut("cut after completed epoch 1")

        bs.WORK_DIR = str(resumed)
        bs._atomic_torch_save = cut_after_complete_epoch
        try:
            bs.train(cfg)
            raise AssertionError("epoch-complete interruption did not fire")
        except SessionCut:
            pass
        finally:
            bs._atomic_torch_save = original_save

        # The interrupted epoch itself must be identical to the control's
        # completed epoch-1 best checkpoint before diagnosing epoch 2.
        expected_ep1 = weights(epoch1_reference)
        actual_ep1 = weights(resumed / "last_v11.pt")
        ep1_diff = max(float((expected_ep1[k] - actual_ep1[k]).abs().max())
                       for k in expected_ep1)
        assert ep1_diff == 0, f"epoch-1 initialization diverged: {ep1_diff}"

        resume_cfg = config(data); resume_cfg.resume = True
        bs.train(resume_cfg)
        actual = weights(resumed / "last_v11.pt")
        max_diff = max(float((expected[k] - actual[k]).abs().max())
                       for k in expected)
        assert max_diff < 1e-6, f"epoch-complete resume diverged: {max_diff}"
        log = (resumed / "training_log.csv").read_text().strip().splitlines()
        assert len(log) == 3 and log[1].startswith("1,") and log[2].startswith("2,")
        with open(resumed / "epoch_metrics.jsonl") as f:
            import json
            history = [json.loads(line) for line in f if line.strip()]
        assert len(history) == 2
        assert history[1]["change_pr"]["active"]
        assert history[1]["change_pr"]["positive_pixels"] > 0
        assert (resumed / "diagnostic_curves.png").exists()
        assert (resumed / "change_diagnostics.png").exists()
        print(f"PASS: epoch-complete RNG/resume; max model diff={max_diff:.3g}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
