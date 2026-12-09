"""Measure a model's strength: vs random, vs earlier checkpoints, vs weak Stockfish.

    python -m eval.gauntlet runs/main --sims 100 --games 20

Writes a Markdown + JSON report to <run>/eval/. Elo estimates are rough: Stockfish's
UCI_Elo / Skill Level calibration was done at longer time controls than we use here, and
20-40 games give error bars of +-100 Elo or more. Use the trend between checkpoints, not
the absolute number.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import time

from eval.match import find_stockfish, format_result, run_match

# Stockfish 16: Skill Level 0 corresponds to its lowest UCI_Elo (1320).
SF_LEVELS = [("sf:skill=0", 1320), ("sf:elo=1500", 1500), ("sf:elo=1800", 1800)]


def checkpoints(run_dir: str):
    cks = sorted(glob.glob(os.path.join(run_dir, "ckpt_*.pt")))
    return [(int(re.search(r"ckpt_(\d+)", c).group(1)), c) for c in cks]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="training run directory (with ckpt_*.pt) or a single .pt/.onnx model")
    ap.add_argument("--sims", type=int, default=100)
    ap.add_argument("--games", type=int, default=20)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--max-ckpts", type=int, default=4, help="earlier checkpoints to play against")
    ap.add_argument("--sf-movetime", type=float, default=0.05)
    ap.add_argument("--no-sf", action="store_true")
    ap.add_argument("--stop-sf-below", type=float, default=0.1,
                    help="skip stronger Stockfish levels once the score drops below this")
    args = ap.parse_args(argv)

    if os.path.isdir(args.run):
        cks = checkpoints(args.run)
        if not cks:
            raise SystemExit(f"no ckpt_*.pt in {args.run}")
        model, step = cks[-1][1], cks[-1][0]
        earlier = cks[:-1]
        if len(earlier) > args.max_ckpts:  # spread evenly
            k = args.max_ckpts
            earlier = [earlier[round(i * (len(earlier) - 1) / (k - 1))] for i in range(k)] if k > 1 else [earlier[-1]]
        out_dir = os.path.join(args.run, "eval")
    else:
        model, step, earlier = args.run, None, []
        out_dir = os.path.join(os.path.dirname(args.run) or ".", "eval")
    os.makedirs(out_dir, exist_ok=True)
    me = f"nn:{model}:{args.sims}"
    print(f"gauntlet for {model} (step {step}) with {args.sims} simulations/move, {args.games} games per match")

    results = []

    def run(opp, label, anchor=None):
        print(f"\n== vs {label}")
        r = run_match(me, opp, args.games, args.workers,
                      pgn_out=os.path.join(out_dir, f"games_vs_{re.sub(r'[^A-Za-z0-9=._-]', '_', label)}.pgn"))
        r["label"] = label
        if anchor is not None:
            r["anchor_elo"] = anchor
            if r["score"] <= 0.0:      # only an upper bound is known
                r["est_elo_text"] = f"< {anchor + r['elo_high']}"
            elif r["score"] >= 1.0:    # only a lower bound is known
                r["est_elo_text"] = f"> {anchor + r['elo_low']}"
            else:
                r["est_elo"] = anchor + r["elo_diff"]
                r["est_elo_text"] = f"~{r['est_elo']} ({anchor + r['elo_low']}..{anchor + r['elo_high']})"
        print(format_result(r) + (f"  => est. Elo {r['est_elo_text']}" if anchor is not None else ""))
        results.append(r)
        return r

    run("random", "random mover")
    for s, ck in earlier:
        run(f"nn:{ck}:{args.sims}", f"checkpoint step {s}")
    if not args.no_sf:
        if not find_stockfish():
            print("\n(Stockfish not found - skipping; install it to get an Elo anchor)")
        else:
            for spec, anchor in SF_LEVELS:
                r = run(f"{spec},movetime={args.sf_movetime}", spec.replace("sf:", "Stockfish "), anchor)
                if r["score"] < args.stop_sf_below:
                    break

    anchored = [r for r in results if "est_elo" in r]
    if anchored:  # weight by information: matches with scores near 50% are most informative
        w = [r["score"] * (1 - r["score"]) for r in anchored]
        est = str(round(sum(wi * r["est_elo"] for wi, r in zip(w, anchored)) / sum(w)))
    else:
        bounds = [r["est_elo_text"] for r in results if "est_elo_text" in r]
        est = " and ".join(bounds) if bounds else None

    lines = [f"# Strength report: `{os.path.basename(model)}`", "",
             f"- step: {step}, simulations/move: {args.sims}, games/match: {args.games}, "
             f"date: {time.strftime('%Y-%m-%d %H:%M')}", "",
             "| Opponent | W | D | L | Score | Elo diff (95% CI) | Est. Elo |", "|---|---|---|---|---|---|---|"]
    for r in results:
        lines.append(f"| {r['label']} | {r['wins']} | {r['draws']} | {r['losses']} | {100 * r['score']:.0f}% | "
                     f"{r['elo_diff']:+d} ({r['elo_low']:+d}..{r['elo_high']:+d}) | {r.get('est_elo_text', '')} |")
    lines += ["", f"**Rough Elo estimate (Stockfish-anchored): {est if est is not None else 'n/a (Stockfish not run)'}**",
              "", "Scores of 0% or 100% only bound the Elo difference (shown clipped at +-1200)."]
    report = "\n".join(lines)
    tag = f"step{step}" if step is not None else "model"
    with open(os.path.join(out_dir, f"report_{tag}_sims{args.sims}.md"), "w") as f:
        f.write(report + "\n")
    with open(os.path.join(out_dir, f"report_{tag}_sims{args.sims}.json"), "w") as f:
        json.dump(dict(model=model, step=step, sims=args.sims, results=results, est_elo=est), f, indent=2)
    print("\n" + report)


if __name__ == "__main__":
    main()
