"""Command line interface: demo, eval, gradcheck."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rich.console import Console
from rich.table import Table

from lora_scratch.data import task_a, task_b
from lora_scratch.evals import render_markdown, run_eval
from lora_scratch.gradcheck import grad_check
from lora_scratch.train import pretrain

console = Console()


def cmd_demo(args: argparse.Namespace) -> int:
    report = run_eval()
    d = report.as_dict()
    table = Table(title="LoRA vs full fine-tune vs frozen-body probe", show_lines=True)
    table.add_column("strategy")
    table.add_column("task B acc")
    table.add_column("trainable params")
    table.add_column("task A retained")
    table.add_row("frozen-body probe", str(d["probe_b_acc"]), "head only", "n/a")
    table.add_row("LoRA adapter", str(d["lora_b_acc"]), f"{d['param_fraction']:.0%} of full", str(d["lora_a_retention"]))
    table.add_row("full fine-tune", str(d["full_b_acc"]), "100%", str(d["full_a_retention"]))
    console.print(table)
    console.print(f"base task A accuracy before adaptation: {d['base_a_acc']}")
    console.print(f"gradient check (max rel err): {d['gradient_check']}")
    return 0


def cmd_gradcheck(args: argparse.Namespace) -> int:
    base = pretrain(task_a(200, seed=0), epochs=50)
    base.set_task_head(2, seed=7)
    base.enable_lora(2, 2.0, seed=9)
    b = task_b(64, seed=1)
    err = grad_check(base, b.x[:16], b.y[:16], "lora")
    console.print(f"LoRA path gradient check (max rel err): {err:.2e}")
    console.print("[bold green]PASS[/bold green]" if err <= 1e-4 else "[bold red]FAIL[/bold red]")
    return 0 if err <= 1e-4 else 1


def cmd_eval(args: argparse.Namespace) -> int:
    report = run_eval()
    d = report.as_dict()
    table = Table(title="LoRA gate")
    table.add_column("metric")
    table.add_column("value")
    table.add_column("gate")
    table.add_row("lora_b_acc", str(d["lora_b_acc"]), ">= 0.90")
    table.add_row("param_fraction", str(d["param_fraction"]), "<= 0.10")
    table.add_row("gradient_check", str(d["gradient_check"]), "<= 1e-4")
    table.add_row("lora_a_retention", str(d["lora_a_retention"]), "== base (adapter removed)")
    table.add_row("full_a_retention", str(d["full_a_retention"]), "reported")
    console.print(table)
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(render_markdown(report))
        console.print(f"wrote {args.report}")
    if report.passed:
        console.print("[bold green]gate: PASS[/bold green]")
        return 0
    console.print("[bold red]gate: FAIL[/bold red]")
    return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="lora", description="LoRA / PEFT from scratch in numpy.")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo", help="compare LoRA, full fine-tune, and a frozen-body probe")
    sub.add_parser("gradcheck", help="verify the LoRA backprop against finite differences")
    p_eval = sub.add_parser("eval", help="run the gate")
    p_eval.add_argument("--report", default="reports/lora_report_example.md")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    handlers = {"demo": cmd_demo, "gradcheck": cmd_gradcheck, "eval": cmd_eval}
    return handlers[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
