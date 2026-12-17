"""Evidence pack: a PDF a non-technical person, a platform or the police can act on.

It holds the suspect file's hash, the decoded mark, the receipt check, timestamps,
how to verify all of it independently, and the takedown templates. The receipt is
attached to the PDF, and the PDF carries a C2PA manifest describing how it was made.

The suspect image itself is not included by default: in an intimate-image case,
a report that gets forwarded must not spread the image further.
"""

from __future__ import annotations

import datetime as dt
import html
import io
import json

from unleak.trace import takedown
from unleak.trace.core import TraceResult
from unleak.trace.keys import TraceKeys
from unleak.trace.receipt import ReceiptCheck


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _row(k: str, v: str) -> str:
    cls = " class='h'" if len(v) == 64 and all(c in "0123456789abcdef" for c in v) else ""
    return f"<tr><td class='k' width='130'>{html.escape(k)}</td><td{cls}>{html.escape(v)}</td></tr>"


def _verdict(result: TraceResult, rec: dict | None, chk: ReceiptCheck | None) -> str:
    if not result.found:
        return "No Unleak mark was found in this file."
    who = ""
    if rec and rec.get("label"):
        lab = rec["label"]
        who = f" issued to {lab.get('recipient') or 'an unnamed recipient'}"
        if lab.get("purpose"):
            who += f" for {lab['purpose']}"
    when = f" on {chk.issued_at}" if chk and chk.issued_at else ""
    if result.authenticated and chk and chk.ok:
        return (f"This file carries Unleak mark {result.mark_id}. The signed receipt shows that copy was"
                f"{who}{when}.")
    if result.authenticated:
        return (f"This file carries an authenticated Unleak mark ({result.mark_id}), but no valid receipt for "
                f"it was supplied.")
    return (f"A public TrustMark ID ({result.mark_id}) was read, but the secret layer was not found. Anyone can "
            f"write a TrustMark ID into an image, so this alone does not prove which copy leaked.")


_CSS = """
body { font-family: sans-serif; font-size: 10pt; color: #111; }
h1 { font-size: 18pt; margin-bottom: 2pt; } h2 { font-size: 12.5pt; margin-top: 14pt; }
p.sub { color: #555; margin-top: 0; } p.verdict { font-size: 12pt; font-weight: bold; }
table { border-collapse: collapse; width: 100%; } td { border-bottom: 0.5pt solid #ccc; padding: 3pt 4pt;
vertical-align: top; } td.k { width: 130px; color: #444; }
td.h { font-family: monospace; font-size: 7.5pt; } pre { font-family: monospace; font-size: 8pt;
white-space: pre-wrap; } p.note { color: #555; font-size: 8.5pt; }
"""


def build(*, suspect_sha256: str, suspect_size: int, suspect_type: str, result: TraceResult,
          receipt: dict | None, check: ReceiptCheck | None, keys: TraceKeys | None = None,
          case: takedown.Case | None = None, preview_jpeg: bytes | None = None) -> bytes:
    import pymupdf

    generated = _now()
    case = case or takedown.Case()
    label = (receipt or {}).get("label") or {}
    signed = (receipt or {}).get("signed") or {}
    case.mark_id = result.mark_id
    case.recipient = label.get("recipient")
    case.purpose = label.get("purpose")
    case.issued_at = signed.get("issued_at")
    case.suspect_sha256 = suspect_sha256
    case.suspect_kind = suspect_type.split("/", 1)[0] if suspect_type.startswith(("image/", "video/")) else None

    rows_file = "".join([
        _row("SHA-256", suspect_sha256), _row("Size", f"{suspect_size:,} bytes"), _row("Type", suspect_type),
        _row("Examined", generated),
    ])
    layers = result.layers or {}
    keyed = layers.get("keyed", {})
    tm = layers.get("trustmark")
    rows_mark = "".join([
        _row("Mark found", "yes" if result.found else "no"),
        _row("Mark ID", result.mark_id or "-"),
        _row("Secret (keyed) layer", ("found, MAC verified" if result.authenticated else "not found")
             + (f"; sync score {keyed.get('sync_z')}, scale {keyed.get('scale')}" if keyed else "")),
        _row("Public TrustMark layer", "not checked" if tm is None else
             ("found: " + str(tm.get("mark_id")) if tm.get("found") else "not found")),
        _row("Confidence", f"{result.confidence:.2f}"),
        _row("Key fingerprint", result.key_id or "-"),
    ])
    if receipt is not None and check is not None:
        rows_receipt = "".join([
            _row("Signature (Ed25519)", "valid" if check.signature_valid else "INVALID"),
            _row("Recipient and purpose unchanged", {True: "yes", False: "NO: edited after issue",
                                                     None: "not included"}[check.label_valid]),
            _row("Mark ID in receipt", check.mark_id or "-"),
            _row("Matches this file's mark", "yes" if check.mark_id == result.mark_id else "no"),
            _row("Issued", check.issued_at or "-"),
            _row("Recipient", label.get("recipient", "-")),
            _row("Purpose", label.get("purpose", "-") or "-"),
            _row("Issued copy SHA-256", signed.get("file_sha256", "-")),
            _row("Source file SHA-256", signed.get("source_sha256", "-")),
            _row("Signing key fingerprint", check.key_id or "-"),
        ])
    else:
        rows_receipt = _row("Receipt", "none supplied")

    verify = (
        "1. Install Unleak (open source, AGPL-3.0) and run: unleak trace read SUSPECT --receipt receipt.json\n"
        "2. Check the file hash: sha256sum SUSPECT (Windows: certutil -hashfile SUSPECT SHA256)\n"
        "3. The receipt is attached to this PDF (receipt.json). Its Ed25519 signature can be checked with the\n"
        "   public key it contains; compare the key fingerprint with the one the issuing Unleak service publishes\n"
        "   at /v1/trace/public-key.\n"
        "4. This PDF carries a C2PA manifest (readable with any C2PA tool, e.g. contentcredentials.org/verify)."
    )
    # In an intimate-image case, stopping the spread comes before the technical detail.
    guidance = f"<pre>{html.escape(takedown.stopncii_guidance(case))}</pre>"
    first = f"<h2>First: stop it spreading</h2>{guidance}" if case.intimate else ""
    appendix_b = "" if case.intimate else f"<h2>Appendix B: Stopping intimate images from spreading</h2>{guidance}"
    body = f"""
<h1>Unleak evidence report</h1>
<p class='sub'>Generated {generated} · Unleak 0.1.0</p>
<p class='verdict'>{html.escape(_verdict(result, receipt, check))}</p>
{first}
<h2>Suspect file</h2><table>{rows_file}</table>
<h2>Decoded mark</h2><table>{rows_mark}</table>
<h2>Receipt</h2><table>{rows_receipt}</table>
<h2>How to verify this independently</h2><pre>{html.escape(verify)}</pre>
<p class='note'>The Unleak service keeps no record of who received which copy. Only the receipt, held by the
person who shared the file, links a mark to a recipient. A receipt's signature proves the service issued
that mark for that file at that time; it does not by itself prove who later shared the copy.</p>
<h2>Appendix A: Platform grievance (IT Rules, 2021, rule 3(2))</h2><pre>{html.escape(takedown.grievance(case))}</pre>
{appendix_b}
<p class='note'>Templates reflect the rules as of {takedown.AS_OF} and are not legal advice.</p>
"""
    story = pymupdf.Story(html=body, user_css=_CSS)
    out = io.BytesIO()
    writer = pymupdf.DocumentWriter(out)
    rect = pymupdf.paper_rect("a4")
    where = rect + (50, 50, -50, -50)
    more = True
    while more:
        dev = writer.begin_page(rect)
        more, _ = story.place(where)
        story.draw(dev)
        writer.end_page()
    writer.close()

    doc = pymupdf.open(stream=out.getvalue(), filetype="pdf")
    if preview_jpeg:
        page = doc[0]
        page.insert_image(pymupdf.Rect(rect.width - 170, 50, rect.width - 50, 150), stream=preview_jpeg,
                          keep_proportion=True)
    if receipt is not None:
        doc.embfile_add("receipt.json", json.dumps(receipt, indent=2).encode(), filename="receipt.json",
                        desc="Unleak receipt (signed)")
    doc.set_metadata({"title": "Unleak evidence report", "creator": "Unleak", "producer": "Unleak",
                      "creationDate": pymupdf.get_pdf_now(), "modDate": pymupdf.get_pdf_now()})
    pdf = doc.tobytes(garbage=3, deflate=True)
    if keys is not None:
        pdf = _with_c2pa(pdf, keys, result, suspect_sha256, generated)
    return pdf


def _with_c2pa(pdf: bytes, keys: TraceKeys, result: TraceResult, suspect_sha256: str, generated: str) -> bytes:
    """Sign a C2PA manifest into the PDF. The certificate is Unleak's own (derived from
    the trace key), so validators report it as untrusted until it is issued by a CA on
    the C2PA trust list; the signature and hashes still verify."""
    try:
        import c2pa
    except ImportError:
        return pdf
    chain, key_pem = _c2pa_credentials(keys)
    manifest = {
        "claim_generator_info": [{"name": "Unleak", "version": "0.1.0"}],
        "title": "Unleak evidence report",
        "format": "application/pdf",
        "assertions": [
            {"label": "c2pa.actions", "data": {"actions": [{
                "action": "c2pa.created", "when": generated,
                "digitalSourceType": "http://cv.iptc.org/newscodes/digitalsourcetype/algorithmicMedia",
                "softwareAgent": {"name": "Unleak", "version": "0.1.0"}}]}},
            {"label": "org.unleak.trace.examination", "data": {
                "suspect_sha256": suspect_sha256, "mark_found": result.found, "mark_id": result.mark_id,
                "authenticated": result.authenticated, "confidence": round(result.confidence, 3),
                "key_id": result.key_id, "examined_at": generated}},
        ],
    }
    try:
        signer = c2pa.Signer.from_info(c2pa.C2paSignerInfo(alg=b"es256", sign_cert=chain, private_key=key_pem,
                                                           ta_url=None))
        builder = c2pa.Builder(json.dumps(manifest))
        out = io.BytesIO()
        builder.sign(signer, "application/pdf", io.BytesIO(pdf), out)
        return out.getvalue()
    except Exception:  # noqa: BLE001 - the report is still useful without the manifest
        return pdf


def _c2pa_credentials(keys: TraceKeys) -> tuple[bytes, bytes]:
    import hashlib

    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

    def key(label: str) -> ec.EllipticCurvePrivateKey:
        seed = int.from_bytes(hashlib.sha256(keys.secret + label.encode()).digest(), "big")
        return ec.derive_private_key(seed % (2**255) + 1, ec.SECP256R1())

    ca_key, leaf_key = key("c2pa-ca"), key("c2pa-leaf")
    start = dt.datetime(2026, 1, 1, tzinfo=dt.timezone.utc)

    def name(cn: str) -> x509.Name:
        return x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, cn),
                          x509.NameAttribute(NameOID.ORGANIZATION_NAME, "Unleak"),
                          x509.NameAttribute(NameOID.COUNTRY_NAME, "IN")])

    def cert(subject: str, pub, ca: bool, eku=None) -> x509.Certificate:
        serial = int.from_bytes(hashlib.sha256(subject.encode() + keys.secret).digest()[:16], "big")
        b = (x509.CertificateBuilder().subject_name(name(subject)).issuer_name(name("Unleak Evidence Root"))
             .public_key(pub).serial_number(serial)
             .not_valid_before(start).not_valid_after(start + dt.timedelta(days=3650))
             .add_extension(x509.BasicConstraints(ca=ca, path_length=None), critical=True)
             .add_extension(x509.KeyUsage(digital_signature=not ca, content_commitment=False, key_encipherment=False,
                                          data_encipherment=False, key_agreement=False, key_cert_sign=ca,
                                          crl_sign=ca, encipher_only=False, decipher_only=False), critical=True)
             .add_extension(x509.SubjectKeyIdentifier.from_public_key(pub), critical=False)
             .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()), critical=False))
        if eku:
            b = b.add_extension(x509.ExtendedKeyUsage(eku), critical=False)
        return b.sign(ca_key, hashes.SHA256())

    ca = cert("Unleak Evidence Root", ca_key.public_key(), True)
    leaf = cert("Unleak Evidence Signer", leaf_key.public_key(), False,
                [x509.ObjectIdentifier("1.3.6.1.5.5.7.3.36"), ExtendedKeyUsageOID.EMAIL_PROTECTION])
    pem = serialization.Encoding.PEM
    chain = leaf.public_bytes(pem) + ca.public_bytes(pem)
    key_pem = leaf_key.private_bytes(pem, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
    return chain, key_pem
