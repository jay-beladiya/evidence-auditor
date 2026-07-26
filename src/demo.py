"""CLI demo: ask a question, see the verdict + gated answer.

    python -m src.demo "How many days of PTO do employees get?"
    python -m src.demo --baseline "How many days of PTO do employees get?"
    python -m src.demo --retrieve-only "pto days"     # no API key needed
"""

from __future__ import annotations

import argparse

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel

from .retrieve import HybridRetriever
from .schemas import VerdictLabel

console = Console()

VERDICT_STYLE = {
    VerdictLabel.SUFFICIENT: "green",
    VerdictLabel.INSUFFICIENT: "yellow",
    VerdictLabel.CONTRADICTORY: "red",
}


def main() -> None:
    parser = argparse.ArgumentParser(prog="evidence-auditor")
    parser.add_argument("query", help="question to ask the corpus")
    parser.add_argument("--baseline", action="store_true", help="vanilla RAG, no auditor")
    parser.add_argument(
        "--retrieve-only", action="store_true", help="show retrieved chunks and exit (no LLM)"
    )
    parser.add_argument("--top-k", type=int, default=6)
    args = parser.parse_args()

    retriever = HybridRetriever()
    retrieved = retriever.search(args.query, top_k=args.top_k)

    console.print(Panel(args.query, title="Query", border_style="blue"))
    for r in retrieved:
        m = r.chunk.metadata
        console.print(
            f"  [dim]{r.fused_score:.4f}[/dim]  {r.chunk.chunk_id}  "
            f"[dim]({m.doc_date}, {m.version or 'no version'}, authority {m.authority}/3)[/dim]"
        )

    if args.retrieve_only:
        return

    if args.baseline:
        from .generate import generate_baseline

        answer = generate_baseline(args.query, retrieved)
        console.print(
            Panel(escape(answer), title="Vanilla RAG answer (no audit)", border_style="white")
        )
        return

    from .auditor import audit
    from .generate import generate_gated
    from .resolver import resolve

    verdict = audit(args.query, retrieved)
    style = VERDICT_STYLE[verdict.label]
    console.print(
        Panel(
            f"[bold]{verdict.label.value.upper()}[/bold] "
            f"(confidence {verdict.confidence:.0%})\n\n{escape(verdict.reasoning)}",
            title="Audit verdict",
            border_style=style,
        )
    )

    resolutions = []
    if verdict.label == VerdictLabel.CONTRADICTORY:
        resolutions = resolve(verdict.conflicts, retrieved)
        for res in resolutions:
            console.print(
                Panel(
                    f"[bold]A:[/bold] {escape(res.conflict.claim_a.text)} "
                    f"[dim]{escape('[' + res.conflict.claim_a.chunk_id + ']')}[/dim]\n"
                    f"[bold]B:[/bold] {escape(res.conflict.claim_b.text)} "
                    f"[dim]{escape('[' + res.conflict.claim_b.chunk_id + ']')}[/dim]\n\n"
                    f"{escape(res.rationale)} [dim](confidence {res.confidence:.0%})[/dim]",
                    title="Conflict",
                    border_style="red",
                )
            )

    answer = generate_gated(args.query, retrieved, verdict, resolutions)
    title = "Abstained" if answer.abstained else "Audited answer"
    console.print(Panel(escape(answer.answer), title=title, border_style=style))


if __name__ == "__main__":
    main()
