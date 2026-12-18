"""OOM retry must restore epoch-start state rather than repeat partial training."""
from pathlib import Path
import os
import shutil
import tempfile

import torch
import blue_sentinel_v11_kaggle as bs


def config(data_root, batch, accum):
    return bs.Config(
        train_dir=str(data_root / "train"), val_dir=str(data_root / "val"),
        patch_size=32, train_stride=32, temporal_steps=2,
        max_train_patches=8, max_val_patches=2,
        dim=8, depths=(1, 1, 1, 1), d_state=4,
        change_widths=(16, 12, 8), time_embed_dim=8,
        batch_size=batch, grad_accum=accum, num_workers=0,
        epochs=1, phase1_end=1, phase2_end=1,
        early_stop_min_epoch=1, early_stop_patience=3,
        checkpoint_steps=1000, host_rss_limit_mb=0,
        amp=False, deterministic=True, infer_tta=False,
        mirror_gpus=False, ckpt_min_tokens=4096,
    )


def model(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    return {k: v.detach().cpu().clone() for k, v in ckpt["model"].items()}


def main():
    tmp_parent = "/tmp/opencode" if os.path.isdir("/tmp/opencode") else None
    tmp = Path(tempfile.mkdtemp(prefix="bs11-oom-", dir=tmp_parent))
    try:
        data = tmp / "data"
        base = config(data, 1, 4)
        for split, count in (("train", 2), ("val", 1)):
            for scene in range(count):
                bs._write_dummy_scene(str(data), f"{split}/scene_{scene}", base,
                                      base.temporal_steps, seed=scene)
        control = tmp / "control"; recovery = tmp / "recovery"
        control.mkdir(); recovery.mkdir()
        bs.WORK_DIR = str(control)
        bs.train(config(data, 1, 4))
        expected = model(control / "last_v11.pt")

        original_forward = bs.BlueSentinelV11.forward
        calls = {"count": 0}

        def fail_inside_third_forward(self, x, dates=None):
            calls["count"] += 1
            if calls["count"] == 3:
                # Two successful B=2 micro-batches cause one real optimizer step;
                # this exception retains an active production-loop/model frame.
                raise torch.OutOfMemoryError("simulated forward OOM after update")
            return original_forward(self, x, dates)

        bs.WORK_DIR = str(recovery)
        bs.BlueSentinelV11.forward = fail_inside_third_forward
        try:
            bs.train(config(data, 2, 2))
        finally:
            bs.BlueSentinelV11.forward = original_forward
        assert calls["count"] > 3
        final = torch.load(recovery / "last_v11.pt", map_location="cpu",
                           weights_only=False)
        assert final["cfg"]["batch_size"] == 1
        assert final["cfg"]["grad_accum"] == 4
        actual = model(recovery / "last_v11.pt")
        max_diff = max(float((expected[k] - actual[k]).abs().max())
                       for k in expected)
        assert max_diff < 1e-6, f"OOM retry differed from clean control: {max_diff}"
        print(f"PASS: clean OOM epoch restart; max model diff={max_diff:.3g}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
