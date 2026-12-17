"""Command line: redact and verify files locally, or run the service."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import typer

from unleak import pipeline
from unleak.core.contracts import IMAGE_KINDS, EntityType, FileKind, ImageMode, JobOptions, Severity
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
    names: bool = typer.Option(False, help="Also find names and addresses (needs unleak[ner] and its model)."),
    image_mode: ImageMode = typer.Option(ImageMode.AUTO, "--mode", help="Images: photo, screenshot or id_copy."),
    stamp: str = typer.Option(None, help="ID copy mode: recipient and purpose, e.g. 'HDFC Bank KYC'."),
    blur_faces: bool = typer.Option(False, help="Blur faces instead of filling them (photos only)."),
    trace_to: str = typer.Option(None, help="Images: add an invisible mark for this recipient (writes a receipt)."),
    trace_purpose: str = typer.Option("", help="Purpose recorded in the Trace receipt."),
    shield: bool = typer.Option(False, help="Images: also protect the result against AI editing (slow)."),
    drop_audio: bool = typer.Option(False, help="Videos: remove the audio track (otherwise copied unchanged)."),
    hide_length: bool = typer.Option(False, help="PDFs: cover the whole line of each redaction, so its "
                                                 "width does not reveal the hidden value's length."),
    shield_strength: str = typer.Option("standard", help="Shield strength: light, standard or strong."),
    as_json: bool = typer.Option(False, "--json", help="Print a JSON summary."),
):
    """Redact personal data from FILE and verify the result."""
    data = _read(file)
    options = JobOptions(entities=tuple(only) if only else None, partial_aadhaar=partial_aadhaar, use_ner=names,
                         image_mode=image_mode, stamp=stamp, blur_faces=blur_faces, drop_audio=drop_audio,
                         hide_length=hide_length)
    try:
        outcome = pipeline.detect(data, options)
    except (ValueError, LookupError) as exc:  # unsupported, unreadable or too long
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
    except ValueError as exc:  # could not be rewritten: damaged or too large
        _fail(str(exc))
    out_kind = sniff(out)
    suffix = _SUFFIX.get(out_kind, file.suffix) if out_kind is not outcome.kind else file.suffix
    target = output or file.with_name(f"{file.stem}.redacted{suffix}")
    receipt_path = None
    shield_note = None
    if shield:
        if out_kind.value not in IMAGE_KINDS:
            _fail("--shield protects images only")
        from unleak.formats.image.models import ModelUnavailable

        try:
            out, _, shield_note = pipeline.shield_output(out, options.model_copy(
                update={"shield": True, "shield_strength": shield_strength}))
        except (ModelUnavailable, ValueError) as exc:
            _fail(str(exc))
    if trace_to:
        from unleak.trace.core import traceable

        if not traceable(out_kind):
            _fail("--trace-to marks images, PDFs and Word, Excel and PowerPoint files")
        out, rec, note = pipeline.trace_output(out, options.model_copy(
            update={"trace_to": trace_to, "trace_purpose": trace_purpose}))
        receipt_path = target.with_name(f"{target.stem}.receipt.json")
        receipt_path.write_text(json.dumps(rec, indent=2))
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
    if shield_note:
        typer.secho(f"  {shield_note}", fg=typer.colors.CYAN)
    if receipt_path:
        typer.secho(f"Trace receipt -> {receipt_path} (keep it: it is the only link to {trace_to})",
                    fg=typer.colors.CYAN)


@app.command()
def models(shield: bool = typer.Option(False, "--shield", help="Also fetch Shield's encoders (about 670 MB)."),
           speech: bool = typer.Option(False, "--speech", help="Also fetch the speech model (UNLEAK_SPEECH_MODEL)."),
           signatures: bool = typer.Option(False, "--signatures", help="Also fetch the signature detector."),
           names: bool = typer.Option(False, "--names", help="Also fetch the names-and-addresses model."),
           plates: bool = typer.Option(False, "--plates", help="Also fetch Unleak's own (Indian) plate detector.")):
    """Download and verify the models (faces and plates; Shield's encoders; speech; signatures; names;
    Unleak's own plate detector)."""
    from unleak.formats.image.models import MODELS, ModelUnavailable, fetch_all

    for key, path in fetch_all().items():
        typer.echo(f"  {key:<8} {MODELS[key].licence:<40} {path}")
    if shield:
        from unleak.shield.surrogate import SURROGATES, fetch

        try:
            fetched = fetch()
        except ModelUnavailable as exc:
            _fail(str(exc))
        for key, path in fetched.items():
            typer.echo(f"  shield-{key:<8} {SURROGATES[key].licence:<40} {path}")
    if speech:
        from unleak.formats.audio.speech import MODELS as SPEECH
        from unleak.formats.audio.speech import model_name, model_path

        name = model_name()
        try:
            path = model_path(name)
        except ModelUnavailable as exc:
            _fail(str(exc))
        typer.echo(f"  speech-{name:<8} {SPEECH[name].archive.licence:<40} {path}")
    if names:
        from unleak.core.pii import names as ner

        try:
            path = ner.fetch()
        except ModelUnavailable as exc:
            _fail(str(exc))
        typer.echo(f"  {'names':<8} {ner.MODELS[ner.DEFAULT].licence:<40} {path}")
    if signatures:
        from unleak.formats.image import signature

        try:
            path = signature.fetch()
        except ModelUnavailable as exc:
            _fail(str(exc))
        typer.echo(f"  {'signature':<8} {signature.SPEC.licence:<40} {path}")
    if plates:
        from unleak.formats.image import plate_model

        try:
            path = plate_model.fetch()
        except ModelUnavailable as exc:
            _fail(str(exc))
        typer.echo(f"  {'plates-own':<8} {plate_model.SPEC.licence:<40} {path}")


@app.command("shield")
def shield_cmd(
    file: Path,
    output: Path = typer.Option(None, "-o", "--output"),
    strength: str = typer.Option("standard", help="light, standard or strong (more visible, more robust)."),
    faces_only: bool = typer.Option(False, help="Protect faces fully and leave the rest almost untouched."),
    steps: int = typer.Option(30, help="Optimisation steps; more is stronger and slower."),
    work_size: int = typer.Option(512, help="Long side, in pixels, the encoders see."),
    encoder: list[str] = typer.Option(None, help="Encoders to attack: sd (default), sdxl; repeat for both."),
    check: bool = typer.Option(False, help="Also report what the VAE reconstructs from each image."),
    as_json: bool = typer.Option(False, "--json", help="Print the full report as JSON."),
):
    """Protect a photo against AI editing (face swaps, undressing, inpainting)."""
    from unleak.formats.image.models import ModelUnavailable
    from unleak.shield import core

    data = _read(file)
    try:
        with typer.progressbar(length=steps, label="Shielding", file=sys.stderr) as bar:
            done = core.shield(data, strength=strength, faces_only=faces_only, steps=steps, work_size=work_size,
                               surrogates=tuple(encoder) if encoder else None, check=check,
                               progress=lambda i, n: bar.update(1))
    except (UnsupportedFile, ModelUnavailable, core.ShieldError, ValueError) as exc:
        _fail(str(exc))
    out_kind = sniff(done.data)
    suffix = _SUFFIX.get(out_kind, file.suffix) if out_kind.value != sniff(data).value else file.suffix
    target = output or file.with_name(f"{file.stem}.shielded{suffix}")
    target.write_bytes(done.data)
    if as_json:
        typer.echo(json.dumps({"output": str(target), **done.report}, indent=2))
        return
    p = done.report["protection"]
    colour = typer.colors.GREEN if done.level != "weak" else typer.colors.YELLOW
    typer.secho(f"Shielded -> {target} ({done.level} protection, {done.psnr_db} dB PSNR)", fg=colour)
    typer.echo(f"  protection  as saved {p['as_saved']:.2f}   after JPEG 75 {p['jpeg_75']:.2f}   "
               f"at half size {p['half_size']:.2f}   (0 none, 1 full)")
    rec = done.report.get("reconstruction")
    if rec:
        typer.echo(f"  {rec['encoder']} VAE reconstruction  original {rec['original_db']} dB   "
                   f"shielded {rec['shielded_db']} dB")
    if done.level == "weak":
        typer.echo("  try --strength strong, more --steps, or a less compressed original")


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
    except ValueError as exc:  # unsupported, damaged, or refused for another reason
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


trace_app = typer.Typer(no_args_is_help=True, help="Invisible per-recipient marks and leak evidence.")
app.add_typer(trace_app, name="trace")


@trace_app.command("mark")
def trace_mark(
    file: Path,
    to: str = typer.Option(..., "--to", help="Who receives this copy."),
    purpose: str = typer.Option("", help="Why they receive it."),
    output: Path = typer.Option(None, "-o", "--output"),
):
    """Mark an image, PDF or Office file for one recipient and write a signed receipt beside it."""
    from unleak.trace import core
    from unleak.trace.keys import load_keyring

    data = _read(file)
    try:
        marked = core.mark(data, load_keyring(), recipient=to, purpose=purpose)
    except (ValueError, core.TraceError) as exc:
        _fail(str(exc))
    out_kind = sniff(marked.data)
    suffix = _SUFFIX.get(out_kind, file.suffix) if out_kind.value != sniff(data).value else file.suffix
    target = output or file.with_name(f"{file.stem}.marked{suffix}")
    target.write_bytes(marked.data)
    receipt_path = target.with_name(f"{target.stem}.receipt.json")
    receipt_path.write_text(json.dumps(marked.receipt, indent=2))
    change = f"{marked.psnr_db} dB" if marked.psnr_db is not None else "nothing visible changed"
    typer.secho(f"Marked {marked.mark_id:016x} for {to} -> {target} ({', '.join(marked.layers)}; {change})",
                fg=typer.colors.GREEN)
    typer.echo(f"  receipt: {receipt_path}  (keep it private: it links the mark to {to})")


def _load_receipts(paths: list[Path] | None) -> list[dict]:
    recs = []
    for p in paths or []:
        for item in sorted(p.glob("*.receipt.json")) if p.is_dir() else [p]:
            try:
                recs.append(json.loads(item.read_text()))
            except (OSError, ValueError):
                typer.secho(f"  skipped unreadable receipt {item}", fg=typer.colors.YELLOW, err=True)
    return recs


@trace_app.command("read")
def trace_read(
    file: Path,
    receipt: list[Path] = typer.Option(None, "--receipt", help="Receipt files or folders of receipts."),
    as_json: bool = typer.Option(False, "--json"),
):
    """Read the mark in a suspect copy and say which receipt (recipient) it belongs to."""
    from unleak.trace import core
    from unleak.trace.keys import load_keyring

    try:
        result = core.read(_read(file), load_keyring())
    except ValueError as exc:  # unsupported, damaged, or refused for another reason
        _fail(str(exc))
    hit = core.match(result, _load_receipts(receipt))
    if as_json:
        out = result.as_dict()
        if hit:
            out["receipt"] = {"label": hit[0].get("label"), "signature_valid": hit[1].signature_valid,
                              "label_valid": hit[1].label_valid, "issued_at": hit[1].issued_at}
        typer.echo(json.dumps(out, indent=2))
    elif not result.found:
        typer.secho("No Unleak mark found.", fg=typer.colors.YELLOW)
    else:
        how = "authenticated" if result.authenticated else "public layer only, not authenticated"
        typer.secho(f"Mark {result.mark_id} ({how}, confidence {result.confidence:.2f})", fg=typer.colors.GREEN)
        if hit:
            label, chk = hit[0].get("label") or {}, hit[1]
            state = "valid" if chk.ok else f"PROBLEM: {chk.problem}"
            typer.echo(f"  issued {chk.issued_at} to {label.get('recipient', '?')}"
                       f"{' for ' + label['purpose'] if label.get('purpose') else ''}  (receipt {state})")
        elif receipt:
            typer.echo("  none of the receipts given matches this mark")
    raise typer.Exit(0 if result.found else 1)


@trace_app.command("evidence")
def trace_evidence(
    file: Path,
    receipt: list[Path] = typer.Option(None, "--receipt"),
    output: Path = typer.Option(None, "-o", "--output"),
    platform: str = typer.Option("[platform name]", help="Where the copy was found."),
    url: str = typer.Option("[link]", help="Link to the post or account."),
    name: str = typer.Option("[your name]", help="Complainant name for the grievance."),
    contact: str = typer.Option("[contact]", help="Email or phone for replies."),
    intimate: bool = typer.Option(False, help="Nudity, sexual content or a morphed image (2-hour rule)."),
    include_preview: bool = typer.Option(False, help="Put a thumbnail of the suspect image in the report."),
):
    """Write an evidence report (PDF) for a suspect copy, with takedown templates."""
    import io

    from unleak.trace import core, evidence, takedown
    from unleak.trace.keys import load_keyring

    data = _read(file)
    keyring = load_keyring()
    try:
        result = core.read(data, keyring)
    except ValueError as exc:  # unsupported, damaged, or refused for another reason
        _fail(str(exc))
    hit = core.match(result, _load_receipts(receipt))
    preview = None
    if include_preview and not intimate:
        from PIL import Image

        with Image.open(io.BytesIO(data)) as im:
            im.thumbnail((360, 360))
            buf = io.BytesIO()
            im.convert("RGB").save(buf, "JPEG", quality=80)
            preview = buf.getvalue()
    pdf = evidence.build(suspect_sha256=core.sha256(data), suspect_size=len(data), suspect_type=sniff(data).value,
                         result=result, receipt=hit[0] if hit else None, check=hit[1] if hit else None,
                         keys=keyring.current, preview_jpeg=preview,
                         case=takedown.Case(platform=platform, content_url=url, complainant=name, contact=contact,
                                            intimate=intimate))
    target = output or file.with_name(f"{file.stem}.evidence.pdf")
    target.write_bytes(pdf)
    typer.secho(f"Evidence report -> {target}", fg=typer.colors.GREEN)


@trace_app.command("key")
def trace_key():
    """Show this installation's Trace key fingerprint and public key."""
    import base64

    from unleak.trace.keys import load_keyring

    ring = load_keyring()
    typer.echo(f"key id      {ring.current.key_id}")
    typer.echo(f"public key  {base64.b64encode(ring.current.public_key_raw).decode()}")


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


@app.command()
def scan(
    paths: list[Path] = typer.Argument(None, help="Files or folders. Default: the current folder."),
    hidden_only: bool = typer.Option(False, help="Only hidden leaks (text under boxes, old revisions, "
                                                 "metadata...), not personal data in plain sight."),
    types: str = typer.Option("", help="Only these kinds of visible personal data, comma-separated, "
                                       "e.g. aadhaar,pan,email."),
    media: bool = typer.Option(False, help="Also read video and audio (slow)."),
    ignore: list[str] = typer.Option(None, help="Skip paths matching this glob (repeatable); "
                                                ".unleakignore is read too."),
    include: str = typer.Option("", help="Only file names matching these globs, comma-separated; "
                                         "'documents' means PDFs, Office files, text, CSV, email and pictures."),
    fmt: str = typer.Option("text", "--format", help="text, json or sarif."),
    output: Path = typer.Option(None, "-o", "--output", help="Write the json or sarif report here."),
):
    """Find personal data in many files: for commit hooks and CI. Exit code 1 means some was found;
    2 means a file Unleak should read could not be read."""
    from unleak import scan as scanning

    if fmt not in ("text", "json", "sarif"):
        _fail("--format is text, json or sarif")
    kinds = frozenset(t.strip().lower() for t in types.split(",") if t.strip())
    globs = tuple(g.strip() for g in include.split(",") if g.strip())
    if "documents" in globs:
        globs = tuple(g for g in globs if g != "documents") + scanning.DOCUMENTS
    options = scanning.Options(hidden_only=hidden_only, types=kinds, media=media, ignore=tuple(ignore or ()),
                               include=globs)
    results = scanning.scan(paths or [Path.cwd()], options)
    report = {"text": scanning.text, "json": scanning.as_json, "sarif": scanning.sarif}[fmt](results)
    if output and fmt != "text":
        output.write_text(report + "\n", encoding="utf-8")
        typer.echo(scanning.text(results))
    else:
        typer.echo(report)
    raise typer.Exit(scanning.exit_code(results))


desktop_app = typer.Typer(no_args_is_help=True, help="Right-click Redact with Unleak and Check with Unleak "
                                                     "in the file manager.")
app.add_typer(desktop_app, name="desktop")


@desktop_app.command("install")
def desktop_install(server: str = typer.Option(None, help="Send the work to this Unleak server instead of "
                                                         "doing it on this computer.")):
    """Add Redact with Unleak and Check with Unleak to this user's file manager."""
    from unleak import desktop

    for line in desktop.install(server):
        typer.echo(f"added: {line}")


@desktop_app.command("uninstall")
def desktop_uninstall():
    """Take the menu entries out again."""
    from unleak import desktop

    gone = desktop.uninstall()
    typer.echo("\n".join(f"removed: {g}" for g in gone) or "nothing to remove")


@app.command("mcp")
def mcp_command(
    allow: list[Path] = typer.Option(None, "--allow", help="A folder the assistant may read and write in. "
                                                           "Repeat for more; the default is the current folder."),
    server: str = typer.Option(None, help="Send the work to this Unleak server instead of doing it here."),
):
    """Run Unleak as an MCP server (over stdio) for AI assistants: Claude Desktop, Claude Code, Cursor."""
    try:
        from unleak import mcp_server
    except ImportError:
        _fail("the MCP server needs the MCP SDK: pip install 'unleak[mcp]'")
    folders = [p.expanduser() for p in (allow or [Path.cwd()])]
    for folder in folders:
        if not folder.is_dir():
            _fail(f"not a folder: {folder}")
    mcp_server.main(folders, server)


if __name__ == "__main__":
    sys.exit(app())
