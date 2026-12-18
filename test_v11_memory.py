"""Repeated-epoch host-RAM regression for the production data/training path.

    python test_v11_memory.py --epochs 20

This is a diagnostic stress test, not a substitute for a full-size Kaggle T4
run. It checks the post-warmup RSS slope with two DataLoader workers.
"""
import argparse
import gc
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch

import blue_sentinel_v11_kaggle as bs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()
    tmp_parent = "/tmp/opencode" if os.path.isdir("/tmp/opencode") else None
    tmp = Path(tempfile.mkdtemp(prefix="bs11-memory-", dir=tmp_parent))
    try:
        cfg = bs.Config(
            patch_size=32, train_stride=32, temporal_steps=2,
            max_train_patches=18, max_val_patches=2,
            min_valid_frac=0.1, dim=8, depths=(1, 1, 1, 1), d_state=4,
            change_widths=(16, 12, 8), time_embed_dim=8,
            batch_size=2, grad_accum=2, num_workers=2,
            epochs=1, phase1_end=1, phase2_end=1,
            checkpoint_steps=1_000_000, host_rss_limit_mb=0,
            amp=False, deterministic=True, mirror_gpus=False,
            ckpt_min_tokens=4096,
        )
        for scene in range(2):
            bs._write_dummy_scene(str(tmp), f"scene_{scene}", cfg,
                                  cfg.temporal_steps, seed=scene)
        scenes = bs.discover_scenes(str(tmp))
        # One scene must be processed by one active worker, not duplicated by
        # every worker. Also verify terminal image edges are covered.
        single_loader, _ = bs.make_loader(scenes[:1], cfg, True,
                                          cfg.max_train_patches)
        assert len(list(single_loader)) == 4, "single-scene worker duplication"
        label = np.zeros((100, 100), np.int64)
        scl = np.full((100, 100), 4, np.int64)
        coords = bs._patch_coords(label, scl, cfg, False, 32, 32, False, (0,))
        assert len(coords) == 16 and max(c[0] for c in coords) == 68
        del single_loader
        loader, stream = bs.make_loader(scenes, cfg, True, cfg.max_train_patches)
        mean = np.zeros(bs.N_CH, np.float32)
        var = np.ones(bs.N_CH, np.float32); var[bs.CH_SCL] = 121.0
        model = bs.BlueSentinelV11(cfg, mean, var).to(bs.DEVICE)
        core = bs.unwrap(model)
        core.set_phase(3)
        tasks = bs.nn.ParameterDict({
            t: bs.nn.Parameter(torch.zeros(())) for t in bs.ALL_TASKS
        }).to(bs.DEVICE)
        optimizer = bs.make_optimizer(core, tasks, cfg)
        ema = bs.ModelEMA(model, 0.99)
        alpha = np.ones(cfg.num_classes, np.float32)
        history = []
        for epoch in range(1, args.epochs + 1):
            stream.set_epoch(epoch)
            result = bs.run_epoch_accum(
                model, loader, cfg, 3, tasks, optimizer, None, ema, alpha,
                grad_accum=cfg.grad_accum)
            gc.collect()
            rss, shared = bs._rss_split_mb()
            history.append(rss)
            print(f"epoch={epoch:02d} rss={rss:.1f}MB shared={shared:.1f}MB "
                  f"micro={result['micro_batches']} opt={result['optimizer_steps']} "
                  f"loss={result['loss']:.3f}", flush=True)
            assert np.isfinite(result["loss"])
            assert result["micro_batches"] == 8
        warmup = min(4, len(history) - 2)
        x = np.arange(len(history) - warmup, dtype=np.float64)
        y = np.asarray(history[warmup:], dtype=np.float64)
        slope = float(np.polyfit(x, y, 1)[0]) if len(y) > 1 else 0.0
        growth = float(y[-1] - y[0])
        print(f"POST_WARMUP_RSS_SLOPE={slope:.3f} MB/epoch; "
              f"growth={growth:.1f} MB over {len(y)} epochs")
        # Allow allocator/platform variation while rejecting the historical
        # ~65-95 MB per micro-batch leak by a wide margin.
        assert abs(slope) < 10.0 and growth < 300.0, "possible host-memory leak"
        print("PASS: no material post-warmup linear host-RAM growth")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
