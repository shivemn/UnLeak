"""Command line: redact and verify files locally, or run the service."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import typer

from unleak import pipeline
from unleak.core.contracts import EntityType, FileKind, ImageMode, JobOptions, Severity
from unleak.core.sniff import UnsupportedFile, sniff

app = typer.Typer(add_completion=False, no_args_is_help=True,
                  help="Find and remove personal data from documents. Files never leave this machine.")


def _fail(msg: str, code: int = 2):
    typer.secho(msg, fg=typer.colors.RED, err=True)
    raise typer.Exit(code)


def _read(path: Path) -> bytes:
    if not path.is_file():
        _fail(f"not a file: {path}")
    return path.read_bytes()


def _print_findings(report, show_low: bool = False) -> None:
    for f in report.findings:
        if f.severity in (Severity.INFO, Severity.LOW) and not show_low:
            continue
        preview = f" [{f.preview}]" if f.preview else ""
        typer.echo(f"  {f.severity.value:<8} {f.type.value:<20} {f.location.part:<28} {f.detail}{preview}")


_SUFFIX = {FileKind.PNG: ".png"}


@app.command()
def redact(
    file: Path,
    output: Path = typer.Option(None, "-o", "--output", help="Where to write the result."),
    review: bool = typer.Option(False, help="Confirm each detection before redacting."),
    partial_aadhaar: bool = typer.Option(False, help="Keep the last 4 Aadhaar digits (masked Aadhaar)."),
    only: list[EntityType] = typer.Option(None, help="Only these entity types."),
    image_mode: ImageMode = typer.Option(ImageMode.AUTO, "--mode", help="Images: photo, screenshot or id_copy."),
    stamp: str = typer.Option(None, help="ID copy mode: recipient and purpose, e.g. 'HDFC Bank KYC'."),
    blur_faces: bool = typer.Option(False, help="Blur faces instead of filling them (photos only)."),
    as_json: bool = typer.Option(False, "--json", help="Print a JSON summary."),
):
    """Redact personal data from FILE and verify the result."""
    data = _read(file)
    options = JobOptions(entities=tuple(only) if only else None, partial_aadhaar=partial_aadhaar,
                         image_mode=image_mode, stamp=stamp, blur_faces=blur_faces)
    try:
        outcome = pipeline.detect(data, options)
    except (UnsupportedFile, LookupError) as exc:
        _fail(str(exc))
    detections = outcome.detections
    declined = []
    if review and detections:
        for d in detections:
            where = d.location.part if d.location.box is None else f"{d.location.part} near " \
                f"({d.location.box.x0:.0f}, {d.location.box.y0:.0f})"
            if not typer.confirm(f"Redact {d.entity.value} {d.preview} ({where})?", default=True):
                declined.append(d)
    drop = {(d.location.part, d.location.start, d.location.end, d.location.box) for d in declined}
    plan = outcome.plan.model_copy(update={"edits": tuple(
        e for e in outcome.plan.edits
        if (e.location.part, e.location.start, e.location.end, e.location.box) not in drop)})
    declined_ids = {id(d) for d in declined}
    secrets = [s for d, s in zip(outcome.detections, outcome.secrets, strict=True) if id(d) not in declined_ids]
    kept = pipeline.kept_tokens(declined) | outcome.kept
    try:
        out, final_plan, report = pipeline.apply_and_verify(data, outcome.kind, plan, secrets, kept)
    except pipeline.LeakRemains as exc:
        typer.secho("Verification still found leaks; nothing was written.", fg=typer.colors.RED, err=True)
        _print_findings(exc.report)
        raise typer.Exit(1) from None
    out_kind = sniff(out)
    suffix = _SUFFIX.get(out_kind, file.suffix) if out_kind is not outcome.kind else file.suffix
    target = output or file.with_name(f"{file.stem}.redacted{suffix}")
    target.write_bytes(out)
    if as_json:
        typer.echo(json.dumps({"output": str(target), "kind": outcome.kind.value,
                               "edits": len(final_plan.edits), "leaks": report.leak_count,
                               "entities": sorted({e.entity.value for e in final_plan.edits if e.entity})}))
        return
    typer.secho(f"{len(final_plan.edits)} redaction(s), verified clean -> {target}", fg=typer.colors.GREEN)
    for d in detections:
        if d not in declined:
            typer.echo(f"  {d.entity.value:<10} {d.preview:<24} {d.location.part}")
    for note in outcome.notes:
        typer.echo(f"  ({note})")


@app.command()
def models():
    """Download and verify the image models (faces, number plates)."""
    from unleak.formats.image.models import MODELS, fetch_all

    for key, path in fetch_all().items():
        typer.echo(f"  {key:<8} {MODELS[key].licence:<40} {path}")


@app.command()
def verify(
    file: Path,
    fix: bool = typer.Option(False, help="PDF only: repair what was found (overlays, hidden text, history)."),
    output: Path = typer.Option(None, "-o", "--output"),
    show_low: bool = typer.Option(False, help="Also show low-severity and informational findings."),
    as_json: bool = typer.Option(False, "--json"),
):
    """Check a file someone already redacted. Exit code 1 means leaks were found."""
    data = _read(file)
    try:
        report = pipeline.audit(data)
    except UnsupportedFile as exc:
        _fail(str(exc))
    if as_json:
        typer.echo(report.model_dump_json(indent=2))
    elif report.clean:
        typer.secho("No leaks found.", fg=typer.colors.GREEN)
        _print_findings(report, show_low)
    else:
        typer.secho(f"{report.leak_count} leak(s) found:", fg=typer.colors.RED)
        _print_findings(report, show_low)
    if fix and not report.clean:
        if report.kind is not FileKind.PDF:
            _fail("--fix currently supports PDF only; run `unleak redact` for other formats")
        from unleak.formats.pdf.adapter import fix_pdf

        fixed = fix_pdf(data)
        after = pipeline.audit(fixed)
        target = output or file.with_name(f"{file.stem}.fixed{file.suffix}")
        target.write_bytes(fixed)
        colour = typer.colors.GREEN if after.clean else typer.colors.YELLOW
        typer.secho(f"Fixed -> {target} ({after.leak_count} leak(s) remain)", fg=colour)
        raise typer.Exit(0 if after.clean else 1)
    raise typer.Exit(0 if report.clean else 1)


@app.command()
def serve(host: str = "127.0.0.1", port: int = 8000):
    """Run the HTTP API."""
    import uvicorn

    from unleak.service.api import create_app
    from unleak.service.security import configure_logging

    configure_logging()
    uvicorn.run(create_app(), host=host, port=port, access_log=False, server_header=False)


@app.command()
def worker(no_isolation: bool = typer.Option(False, help="Run stages in-process (debugging).")):
    """Consume stage tasks from Redis Streams."""
    from unleak.service.security import configure_logging
    from unleak.service.worker import serve as serve_worker

    configure_logging()
    serve_worker(isolate=not no_isolation)


if __name__ == "__main__":
    sys.exit(app())
