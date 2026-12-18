"""Deterministic full-train interruption/resume regression for Blue Sentinel v11.

Run with the same Python environment as the model:
    python test_v11_resume.py

The test uses tiny synthetic scenes. It compares a normal epoch with a run that
is interrupted immediately after its first atomic mid-epoch checkpoint. Model
weights and the epoch log must match; resuming at the next epoch is a failure.
"""
from pathlib import Path
import os
import shutil
import tempfile

import torch

import blue_sentinel_v11_kaggle as bs


class SimulatedSessionCut(RuntimeError):
    pass


def config(data_root):
    return bs.Config(
        train_dir=str(data_root / "train"), val_dir=str(data_root / "val"),
        patch_size=32, train_stride=32, temporal_steps=2,
        max_train_patches=8, max_val_patches=2,
        dim=8, depths=(1, 1, 1, 1), d_state=4,
        change_widths=(16, 12, 8), time_embed_dim=8,
        batch_size=2, grad_accum=2,
        num_workers=int(os.environ.get("BS11_TEST_WORKERS", "0")),
        epochs=1, phase1_end=1, phase2_end=1,
        early_stop_min_epoch=1, early_stop_patience=3,
        checkpoint_steps=1, host_rss_limit_mb=0,
        amp=False, deterministic=True, infer_tta=False,
        mirror_gpus=False, ckpt_min_tokens=4096,
    )


def cpu_model(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    return {k: v.detach().cpu().clone() for k, v in ckpt["model"].items()}


def main():
    tmp_parent = "/tmp/opencode" if os.path.isdir("/tmp/opencode") else None
    tmp = Path(tempfile.mkdtemp(prefix="bs11-resume-", dir=tmp_parent))
    try:
        data = tmp / "data"
        cfg = config(data)
        for split, count in (("train", 2), ("val", 1)):
            for scene in range(count):
                bs._write_dummy_scene(str(data), f"{split}/scene_{scene}", cfg,
                                      cfg.temporal_steps, seed=scene)
        control_dir = tmp / "control"
        resume_dir = tmp / "resume"
        control_dir.mkdir(); resume_dir.mkdir()

        bs.WORK_DIR = str(control_dir)
        bs.train(cfg)
        control_model = cpu_model(control_dir / "last_v11.pt")
        control_log = (control_dir / "training_log.csv").read_text()

        interrupted = {"fired": False}
        original_save = bs._atomic_torch_save

        def save_then_cut(payload, path):
            original_save(payload, path)
            if not interrupted["fired"] and not payload.get("epoch_complete", True):
                interrupted["fired"] = True
                partial = torch.load(path, map_location="cpu", weights_only=False)
                assert partial["epoch"] == 1
                assert partial["progress"]["micro_step"] == 2
                assert partial["progress"]["opt_step"] == 1
                raise SimulatedSessionCut("intentional test interruption")

        bs.WORK_DIR = str(resume_dir)
        bs._atomic_torch_save = save_then_cut
        try:
            bs.train(cfg)
            raise AssertionError("simulated interruption did not fire")
        except SimulatedSessionCut:
            pass
        finally:
            bs._atomic_torch_save = original_save

        resume_cfg = config(data)
        resume_cfg.resume = True
        bs.train(resume_cfg)
        resumed_model = cpu_model(resume_dir / "last_v11.pt")
        resumed_log = (resume_dir / "training_log.csv").read_text()
        final = torch.load(resume_dir / "last_v11.pt", map_location="cpu",
                           weights_only=False)
        assert final["epoch"] == 1 and final["epoch_complete"]
        assert final["progress"] is None
        assert len(resumed_log.strip().splitlines()) == 2, resumed_log
        assert control_log.strip().splitlines()[1].split(",")[:2] == \
            resumed_log.strip().splitlines()[1].split(",")[:2]
        for name in ("label_coverage.json", "label_coverage.png",
                     "epoch_metrics.jsonl", "diagnostic_curves.png",
                     "change_diagnostics.json", "change_diagnostics.png",
                     "confusion_val.csv", "confusion_val.png"):
            assert (resume_dir / name).exists(), f"missing diagnostic: {name}"
        with open(resume_dir / "epoch_metrics.jsonl") as f:
            history = [__import__("json").loads(line) for line in f if line.strip()]
        assert len(history) == 1 and len(history[0]["val_iou"]) == 6
        assert not history[0]["change_pr"]["active"]
        assert history[0]["change_pr"]["positive_pixels"] == 0
        with open(resume_dir / "label_coverage.json") as f:
            coverage = __import__("json").load(f)
        assert sum(row["change_positive_pixels"] for row in coverage["scenes"]) > 0

        max_diff = 0.0
        for key in control_model:
            max_diff = max(max_diff,
                           float((control_model[key] - resumed_model[key]).abs().max()))
        assert max_diff < 1e-6, f"resumed model differs from control: {max_diff}"
        print(f"PASS: exact epoch/micro-batch resume; max model diff={max_diff:.3g}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
