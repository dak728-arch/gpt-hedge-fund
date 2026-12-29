import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

from .config import load_config
from .data import NEW_YORK
from .llm import CachedLLM, DemoLLM, GeminiLLM
from .pipeline import decided_recently, load_market, run, track, write_summary
from .site import build_site
from .tracking import describe


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="hedgefund", description="Weekly LLM-assisted paper portfolio")
    parser.add_argument("command", choices=["check", "screen", "run", "summary", "track", "site"],
                        help="check: test the key and model names. screen: rank stocks, no LLM. run: the full weekly run. "
                             "summary: rewrite the latest run's summary, leaving its trades alone. "
                             "track: update performance through the latest close; no key needed. "
                             "site: build the website into site/")
    parser.add_argument("--demo", action="store_true", help="use made-up scores, saved separately in demo/")
    parser.add_argument("--limit", type=int, help="score only this many stocks (demo only)")
    parser.add_argument("--force", action="store_true", help="run even if this week's trades are already decided")
    args = parser.parse_args(argv)
    if args.limit and not args.demo:
        parser.error("--limit only works with --demo, so a small test can't end up in the real track record")

    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    root = Path.cwd()
    if not (root / "config.toml").exists():
        print("Run this from the project folder (the one with config.toml).")
        return 1
    cfg = load_config(root / "config.toml")
    load_dotenv(root / ".env")

    if args.command == "screen":
        ranked, prices = load_market(root / "cache", [])
        print(f"\nTop 25 by screen, prices as of {prices['Close'].index[-1].date()}\n")
        cols = ["name", "sector", "screen_score", "value_score", "momentum_score", "quality_score"]
        print(ranked[cols].head(25).round(1).to_string())
        return 0

    if args.command == "site":
        base = root / "demo" if args.demo else root
        print(f"Built {build_site(cfg, base, base / 'site')}")
        return 0

    if args.command == "track":
        try:
            print(describe(track(cfg, root / "demo" if args.demo else root, cache=root / "cache")))
        except RuntimeError as e:
            print(f"Stopped: {e}")
            return 1
        return 0

    if args.command == "run" and not args.demo and not args.force:
        last = decided_recently(root, datetime.now(NEW_YORK))
        if last:
            print(f"This week's trades were already decided on {last}. Nothing to do.")
            return 0

    if args.demo:
        llm = DemoLLM()
    else:
        key = os.environ.get("GEMINI_API_KEY", "").strip()
        if not key:
            print("No GEMINI_API_KEY found. Copy .env.example to .env and paste your key into it.")
            return 1
        llm = GeminiLLM(key, cfg.llm.requests_per_minute, cfg.llm.max_requests_per_day)

    if args.command == "check":
        if args.demo:
            print("Nothing to check in demo mode.")
            return 0
        available = llm.list_models()
        missing = [m for m in (cfg.llm.writer_model, cfg.llm.analyst_model) if m not in available]
        print(f"Key works. Missing models: {', '.join(missing)}" if missing else "Key works and both models are available.")
        return 1 if missing else 0

    if args.command == "summary":
        base = root / "demo" if args.demo else root
        done = sorted((base / "runs").glob("*/decision.json"))
        if not done:
            print("There is no finished run to summarise.")
            return 1
        folder = done[-1].parent
        ok = write_summary(cfg, CachedLLM(llm, base / "cache" / f"llm-{folder.name}"), folder)
        print(f"\n{(folder / 'summary.md').read_text(encoding='utf-8')}")
        return 0 if ok else 1

    try:
        folder = run(cfg, llm, root / "demo" if args.demo else root, args.limit, cache=root / "cache")
    except RuntimeError as e:
        print(f"Stopped: {e}")
        return 1
    if args.demo:
        print("\nDEMO RUN: the LLM scores are made up. The market data is real.")
    print(f"\n{(folder / 'summary.md').read_text(encoding='utf-8')}\n\nSaved to {folder}")
    return 0
