"""Informe de corrida (v3.1 A8.4): ``<run_id>_verdict.json`` (ScientificVerdict completo) y ``<run_id>_report.md``
(encabezado ejecutivo con semaforo, barras de cobertura, tabla de afirmaciones, tabla de bibliografia, anexo del DAG).
El mismo Markdown reemplaza al reporte de consola."""

from __future__ import annotations

import sys
from pathlib import Path

from culsans_research.domain.schemas import ScientificVerdict

SEMAPHORE = {
    "solid_and_consistent": "🟢", "promising_with_caveats": "🟡", "major_contradictions_or_gaps": "🔴", "inconclusive": "⚪",
}
LABEL_ES = {
    "solid_and_consistent": "Sólido y consistente", "promising_with_caveats": "Prometedor con reservas",
    "major_contradictions_or_gaps": "Contradicciones o vacíos mayores", "inconclusive": "Inconcluso",
}
_SEVERITY_ORDER = ["critical", "high", "medium", "low"]


def bar(frac: float, width: int = 20) -> str:
    n = round(max(0.0, min(1.0, frac)) * width)
    return "█" * n + "░" * (width - n) + f" {frac:.0%}"


def _cell(s: object, n: int = 90) -> str:
    t = str(s).replace("|", "/").replace("\n", " ").strip()
    return t if len(t) <= n else t[: n - 1] + "…"


def configure_utf8_stdout() -> None:
    """La consola de Windows (cp1252) no imprime █🟢: se fuerza UTF-8 sin romper si no es reconfigurable."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
        except (AttributeError, ValueError):
            pass


def render_report_md(verdict: ScientificVerdict, tracer=None, state=None, include_dag: bool = True) -> str:
    v = verdict
    crit = {c.claim_id: c.criticality for c in (state.claims.values() if state else [])}
    out: list[str] = []
    out += [
        f"# Informe de auditoría Culsans — `{v.run_id}`", "",
        f"## {SEMAPHORE.get(v.overall_verdict_label, '⚪')} {LABEL_ES.get(v.overall_verdict_label, v.overall_verdict_label)}"
        f" (`{v.overall_verdict_label}`)", "",
        f"**Confianza global:** {v.overall_confidence:.2f}  ",
        f"**Auditoría completa:** {'sí' if v.audit_complete else 'no'}  ",
        f"**Estado:** {'borrador automático' if v.publication_status == 'automated_draft' else 'verificado por una persona'}"
        f" · **Revisión humana requerida:** {'sí' if v.human_review_required else 'no'}  ",
        f"**Bibliografía verificada de forma suficiente:** {'sí' if v.bibliography_verification_sufficient else 'no'}", "",
        "| Métrica | Valor |", "|---|---|",
        f"| Cobertura de afirmaciones críticas (≥0.75) | `{bar(v.critical_claim_coverage)}` |",
        f"| Cobertura de afirmaciones verificadas | `{bar(v.claim_verification_coverage)}` |",
        f"| Contraste con fuentes externas | `{bar(v.external_contrast_ratio)}` |", "",
        "### Juicio ejecutivo", "", v.executive_judgment, "",
        "### Evaluación metodológica", "", v.methodological_assessment, "",
    ]

    lr = v.audit_trail_summary.get("load_report")
    if lr:
        out += ["## Informe de carga", "",
                f"- Páginas: {lr.get('pages') if lr.get('pages') is not None else '—'} · Palabras: {lr.get('words') or '—'} · "
                f"Páginas con texto: {lr.get('pct_pages_with_text', 0):.0%} · Cobertura de texto: {lr.get('text_coverage', 0):.0%}",
                f"- Segmentos: {lr.get('segments')} {lr.get('segments_by_type')}",
                f"- Referencias: {lr.get('references')} · bien formadas (autor+año+título): {lr.get('references_well_formed')} · "
                f"sospechosas: {lr.get('references_suspicious_fraction', 0):.0%}"]
        fig = lr.get("figures")
        if fig:
            bk = fig["by_kind"]
            out += ["", "| Tablas | Gráficos | Diagramas | Fotos | Logos/decoración | Relevantes | Descartados | Ambiguos |",
                    "|---|---|---|---|---|---|---|---|",
                    f"| {bk['table']} | {bk['chart']} | {bk['diagram']} | {bk['photo']} | {bk['logo_or_decor']} | "
                    f"{fig['relevant']} | {fig['discarded']} | {fig['ambiguous']} |"]
            if fig["discarded_items"]:
                out += ["", "Descartados (no generan segmentos):"]
                out += [f"- p.{d['page']} · {d['kind']} · {d['reason']}" for d in fig["discarded_items"]]
        out += [""] + [f"- ⚠ {w}" for w in lr.get("warnings", [])]
        out.append("")
    out += ["## Afirmaciones", "", "| # | Estado | Confianza | Criticidad | Afirmación |", "|---|---|---|---|---|"]
    for i, ce in enumerate(v.claim_evaluations, 1):
        cr = f"{crit[ce.claim_id]:.2f}" if ce.claim_id in crit else "—"
        out.append(f"| {i} | {'no_evaluada' if ce.status == 'unverified' else ce.status} | {ce.confidence:.2f} | {cr} | {_cell(ce.statement)} |")
    out.append("")

    out += ["## Contradicciones", ""]
    if v.contradictions:
        out += ["| Severidad | Ámbito | Descripción | Lados |", "|---|---|---|---|"]
        for c in sorted(v.contradictions, key=lambda c: _SEVERITY_ORDER.index(c.severity)):
            out.append(f"| {c.severity} | {c.scope} | {_cell(c.description)} | `{c.side_a_ref}` ↔ `{c.side_b_ref}` |")
    else:
        out.append("_Ninguna registrada._")
    out.append("")

    out += ["## Bibliografía", "", "| Referencia | Existencia | Integridad | Fidelidad | Acceso | Severidad |",
            "|---|---|---|---|---|---|"]
    refs = state.references if state else {}
    for a in v.bibliography_audit:
        raw = refs[a.ref_id].raw_citation_text if a.ref_id in refs else a.ref_id
        out.append(f"| {_cell(raw, 70)} | {a.resolution_status} | {a.integrity_status} | {a.attribution_fidelity} "
                   f"| {a.content_access_level} | {a.severity or '—'} |")
    if not v.bibliography_audit:
        out.append("| _sin referencias auditadas_ | | | | | |")
    out += ["", "Métricas: " + ", ".join(f"{k}={n}" for k, n in v.bibliography_metrics.items()), ""]

    out += ["## Preguntas abiertas", ""] + [f"- {q}" for q in v.open_questions_and_gaps] + [""]
    out += ["## Notas del crítico", ""] + [f"- {n}" for n in dict.fromkeys(v.critic_notes)] + [""]
    sd, a = v.stopping_decision, v.audit_trail_summary
    out += ["## Ejecución", "",
            f"- Parada: `{sd.get('reason')}` — {sd.get('detail', '')}",
            f"- Pasos: {a.get('steps')} · Tokens: {a.get('tokens_used')} · "
            f"Coste: ${a.get('cost_usd', 0):.4f} de ${a.get('max_cost_usd', 0)}", ""]
    usage = state.metadata.get("usage") if state is not None else None
    if usage:
        out += ["## Costo y tiempo por tarea", "", f"Modelo: `{usage['model']}` · {usage['total_calls']} llamadas · "
                f"{usage['total_input_tokens']} tokens de entrada · {usage['total_output_tokens']} de salida · "
                f"${usage['total_cost_usd']:.4f}", "", "| Tarea | Llamadas | Entrada | Salida | Segundos LLM | USD |", "|---|---|---|---|---|---|"]
        out += [f"| {k} | {t['calls']} | {t['input_tokens']} | {t['output_tokens']} | {t['llm_seconds']} | {t['cost_usd']:.4f} |"
                for k, t in usage["by_task"].items()]
        if usage.get("steps"):
            out += ["", "| Paso | Segundos | Tokens | Detalle |", "|---|---|---|---|"]
            out += [f"| {s['step']} | {s['seconds']} | {s['tokens']} | {_cell(s['detail'], 80)} |" for s in usage["steps"]]
        out.append("")
    if include_dag and tracer is not None:
        out += ["## Anexo: DAG de trazabilidad", "", "```"]
        out += [f"{e.step:>2} {e.agent:<20} {e.substage:<26} {e.action:<9} <- {e.caused_by_event_id or '(raíz)'} | {e.data_flow_summary}"
                for e in tracer.events]
        out += ["```", ""]
    return "\n".join(out)


def write_run_outputs(verdict: ScientificVerdict, tracer, state, out_dir: Path | str = "runs") -> tuple[Path, Path]:
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    jp, mp = d / f"{verdict.run_id}_verdict.json", d / f"{verdict.run_id}_report.md"
    jp.write_text(verdict.model_dump_json(indent=2), encoding="utf-8")
    usage = state.metadata.get("usage") if state is not None else None
    if usage:  # costo y tiempo por tarea/paso (JSON aparte para comparar corridas)
        import json

        (d / f"{verdict.run_id}_usage.json").write_text(json.dumps(usage, indent=2, ensure_ascii=False), encoding="utf-8")
    mp.write_text(render_report_md(verdict, tracer, state), encoding="utf-8")
    return jp, mp


def print_report(verdict: ScientificVerdict, tracer=None, show_trace: bool = False, state=None) -> None:
    configure_utf8_stdout()
    print(render_report_md(verdict, tracer if show_trace else None, state, include_dag=show_trace))
