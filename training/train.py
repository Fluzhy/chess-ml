"""Supervised training on processed Lichess positions.

    python -m training.train --data data/processed --out runs/main --blocks 6 --filters 64 --steps 60000

Re-running the same command resumes from <out>/last.pt automatically.
Loss = cross-entropy(policy logits, move played) + value_weight * cross-entropy(WDL logits, game result).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

from engine.model import build_model, count_params
from training.dataset import BatchIterator, load_split, planes_torch, wdl_target
from training.device import pick_device, describe_device


def lr_at(step: int, total: int, base: float, warmup: int, final_frac: float = 0.02) -> float:
    if step < warmup:
        return base * (step + 1) / warmup
    t = min(1.0, (step - warmup) / max(1, total - warmup))
    return base * (final_frac + (1 - final_frac) * 0.5 * (1 + math.cos(math.pi * t)))


def compute_losses(model, batch, device, value_weight, autocast):
    b = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
    x = planes_torch(b["mailbox"], b["flags"], b["ep"], b["halfmove"])
    with autocast:
        policy, value = model(x)
    policy, value = policy.float(), value.float()
    target_move = b["move"].long()
    target_wdl = wdl_target(b["result"])
    p_loss = F.cross_entropy(policy, target_move)
    v_loss = F.cross_entropy(value, target_wdl)
    with torch.no_grad():
        top5 = policy.topk(5, dim=1).indices
        acc1 = (top5[:, 0] == target_move).float().mean()
        acc5 = (top5 == target_move[:, None]).any(dim=1).float().mean()
        probs = value.softmax(dim=1)
        score_pred = probs[:, 0] + 0.5 * probs[:, 1]
        score_true = (b["result"].float() + 1) / 2
        v_mse = ((score_pred - score_true) ** 2).mean()
    return p_loss + value_weight * v_loss, dict(policy_loss=p_loss.item(), value_loss=v_loss.item(),
                                                acc1=acc1.item(), acc5=acc5.item(), value_mse=v_mse.item())


@torch.no_grad()
def evaluate(model, data, device, batch_size, autocast, value_weight):
    model.eval()
    n = len(data["move"])
    sums, count = {}, 0
    for i in range(0, n, batch_size):
        batch = {k: v[i:i + batch_size] for k, v in data.items()}
        _, m = compute_losses(model, batch, device, value_weight, autocast)
        bs = len(batch["move"])
        for k, v in m.items():
            sums[k] = sums.get(k, 0.0) + v * bs
        count += bs
    model.train()
    return {k: v / count for k, v in sums.items()}


def save(path, model, opt, step, args, it_state, extra=None):
    tmp = path + ".tmp"
    torch.save(dict(model=model.state_dict(), optimizer=opt.state_dict() if opt else None, step=step,
                    config=model.config, args=vars(args), data_state=it_state, **(extra or {})), tmp)
    os.replace(tmp, path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--out", default="runs/main")
    ap.add_argument("--blocks", type=int, default=6)
    ap.add_argument("--filters", type=int, default=64)
    ap.add_argument("--no-se", action="store_true", help="disable squeeze-excitation")
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=60_000)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--value-weight", type=float, default=1.0)
    ap.add_argument("--max-train", type=int, default=0, help="use at most this many training positions")
    ap.add_argument("--max-val", type=int, default=200_000)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--val-every", type=int, default=2000)
    ap.add_argument("--ckpt-every", type=int, default=5000, help="keep a numbered checkpoint every N steps")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0, help="CPU threads for PyTorch (0 = all)")
    args = ap.parse_args(argv)

    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    if args.threads:
        torch.set_num_threads(args.threads)
    print(describe_device(device))
    os.makedirs(args.out, exist_ok=True)

    t = time.time()
    train = load_split(args.data, "train", args.max_train or None)
    val = load_split(args.data, "val", args.max_val or None)
    if device.type == "cuda":
        try:
            train = {k: v.pin_memory() for k, v in train.items()}
        except RuntimeError:  # some ROCm/Windows setups can't pin memory; training still works
            pass
    print(f"loaded {len(train['move']):,} train / {len(val['move']):,} val positions in {time.time() - t:.0f}s")

    model = build_model(dict(blocks=args.blocks, filters=args.filters, se=not args.no_se)).to(device)
    print(f"model: {args.blocks} blocks x {args.filters} filters, SE={not args.no_se}, {count_params(model):,} parameters")
    decay = [p for n, p in model.named_parameters() if p.ndim > 1]
    no_decay = [p for n, p in model.named_parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], lr=args.lr)

    if device.type == "cuda":
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        autocast = torch.autocast("cuda", dtype=amp_dtype)
        scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)
    else:
        autocast = torch.autocast(device.type, enabled=False)
        scaler = torch.amp.GradScaler(enabled=False)

    step, it_state = 0, dict(epoch=0, offset=0)
    last = os.path.join(args.out, "last.pt")
    if os.path.exists(last):
        ck = torch.load(last, map_location=device, weights_only=False)
        if ck["config"] != model.config:
            sys.exit(f"{last} has config {ck['config']} but you asked for {model.config}; use another --out")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        step, it_state = ck["step"], ck["data_state"]
        print(f"resumed from {last} at step {step}")
    with open(os.path.join(args.out, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    it = BatchIterator(train, args.batch, seed=args.seed, **it_state)
    log = open(os.path.join(args.out, "log.jsonl"), "a")
    model.train()
    agg, n_agg, t0, t_last = {}, 0, time.time(), time.time()
    while step < args.steps:
        lr = lr_at(step, args.steps, args.lr, args.warmup)
        for g in opt.param_groups:
            g["lr"] = lr
        loss, m = compute_losses(model, next(it), device, args.value_weight, autocast)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(opt)
        scaler.update()
        step += 1
        for k, v in m.items():
            agg[k] = agg.get(k, 0.0) + v
        n_agg += 1

        if step % args.log_every == 0 or step == args.steps:
            rate = n_agg * args.batch / (time.time() - t_last)
            rec = dict(step=step, lr=lr, epoch=round(it.epoch + it.pos / it.n, 3), pos_per_s=round(rate),
                       **{f"train_{k}": round(v / n_agg, 4) for k, v in agg.items()})
            eta = (args.steps - step) * args.batch / max(rate, 1e-9)
            print(f"step {step:>7}/{args.steps}  ep {rec['epoch']:.2f}  lr {lr:.2e}  "
                  f"policy {rec['train_policy_loss']:.3f}  value {rec['train_value_loss']:.3f}  "
                  f"acc1 {rec['train_acc1']:.3f}  {rate:,.0f} pos/s  eta {eta / 60:.0f} min", flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            agg, n_agg, t_last = {}, 0, time.time()

        if step % args.val_every == 0 or step == args.steps:
            vm = evaluate(model, val, device, 4096, autocast, args.value_weight)
            rec = dict(step=step, **{f"val_{k}": round(v, 4) for k, v in vm.items()})
            print(f"  [val] policy {vm['policy_loss']:.3f}  value {vm['value_loss']:.3f}  "
                  f"move acc top1 {vm['acc1']:.3f} top5 {vm['acc5']:.3f}  score mse {vm['value_mse']:.4f}", flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            save(last, model, opt, step, args, it.state(), dict(val=vm))
            t_last = time.time()

        if step % args.ckpt_every == 0 or step == args.steps:
            save(os.path.join(args.out, f"ckpt_{step:07d}.pt"), model, None, step, args, it.state())
            save(last, model, opt, step, args, it.state())

    print(f"done: {step} steps in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
