# Unleak

Unleak finds personal data in documents and removes it properly. The data is taken
out of the file itself, not hidden behind a black box. Every output is then checked
by a second, independent parser before you get it back.

It also checks files that someone else has already redacted, and repairs the usual
mistakes: text left under a drawn box, white or invisible text, old versions kept
inside the PDF, comments, form fields, attachments and scripts.

Unleak is free, open source (AGPL-3.0) and keeps nothing. Files exist only while
they are being processed, in memory-backed scratch space, and are destroyed when
you download the result or when the job expires.

## What works today

| Format | Find and remove | Check someone else's redaction |
| --- | --- | --- |
| PDF (text) | Page text, comments, form values; metadata, XMP, attachments, JavaScript and old revisions removed | Text or images under boxes, unapplied redactions, hidden text, old revisions, layers switched off, extras; `--fix` repairs them |
| Word (.docx) | Body, headers, footers, footnotes, comments, values split across runs; tracked deletions and author names removed | Values still present anywhere in the package, tracked deletions, author names, properties, thumbnail |
| Excel (.xlsx) | Shared and inline strings, numbers stored as numbers, hidden sheets, comments | Same as Word |
| PowerPoint (.pptx) | Slides, speaker notes, comments | Same as Word |
| Text and CSV | Encoding, byte-order mark and line endings kept | Values still present |
| Email (.eml) | Headers, every body part, attachments (recursively); routing headers dropped; attachments it cannot check are removed | Every part and attachment |
| Images (JPEG, PNG, WebP, TIFF, HEIC) | Faces, number plates, QR codes and any text the recognisers below find (read with OCR); screenshot and ID copy modes; GPS, camera details, XMP and thumbnails removed | Text, faces, plates and QR codes still visible; GPS, serial numbers, EXIF thumbnails, XMP, hidden colour under transparent pixels |

Indian identifiers are first class: Aadhaar (Verhoeff check), Aadhaar VID, PAN
(holder type), GSTIN (mod-36 check), IFSC, UPI IDs, vehicle numbers, passport and
voter ID, plus cards (Luhn), phone numbers, email addresses and one-time passwords.
Masked Aadhaar (`XXXX XXXX 1234`) is supported.

Not yet: scanned PDFs, video and audio, and the image protection that makes AI
editors refuse a photo. These are the next phases.

### Images

- **Nothing else changes.** JPEGs are edited block by block: only the 8x8 DCT blocks
  of the MCUs a redaction touches are recomputed, with the file's own quantisation
  tables, and every other block is copied bit for bit. PNG, TIFF and WebP are
  written losslessly, 16-bit stays 16-bit, and resolution never changes. HEIC is
  returned as PNG, because re-encoding HEIC would alter pixels nobody redacted.
- **Solid fill by default.** Blur and pixelation can be reversed by neural networks
  (McPherson, Shokri and Shmatikov, 2016), so text and numbers are always filled.
  `--blur-faces` blurs faces instead; nothing else can be blurred.
- **Orientation-aware.** Detection runs on the image as you see it, redactions are
  mapped back to how it is stored, and the EXIF orientation and colour profile are
  the only metadata kept.
- **Screenshot mode** (picked automatically) removes the status bar, the contact
  name and avatar in chat headers, OTPs, UPI IDs, phone numbers and emails.
- **ID copy mode** (`--mode id_copy --stamp "HDFC Bank KYC"`) masks Aadhaar to its
  last four digits, covers the Aadhaar QR code (it holds the holder's details and
  photo), keeps the photo, and stamps the photo and number with the recipient,
  purpose and date so the copy cannot be reused elsewhere. Auto mode never does
  this: an ID found by chance is redacted completely, face included.
- **Detect small, edit big.** Detectors see a copy at most 1280 px on its long side
  and run in parallel; the edit happens at full resolution.

### Trace: know who leaked a copy

When you have to share an ID or a photo, Trace adds an invisible mark for that
one recipient and gives you a signed receipt. If the copy turns up somewhere it
should not, Unleak reads the mark and your receipt says whose copy it was.

- **Nothing is stored.** The service issues a random 64-bit mark ID, embeds it,
  signs a receipt binding it to the file's hash, and forgets. Only the receipt,
  kept by you, links the mark to a name. You can even send only a hash of the
  recipient and purpose, so the names never leave your device.
- **Two layers.** A secret, keyed spread-spectrum mark (after Cox et al., 1997)
  in mid-frequency DCT coefficients, with a MAC so marks cannot be forged or
  guessed; and, when installed, Adobe's open TrustMark, which C2PA tools can read.
  A mark found only in the public layer is reported as unauthenticated.
- **Robust.** Survives JPEG 50, resizing to 1080 px, crops, screenshots,
  rotation, and someone re-marking the copy with their own key
  (`scripts/trace_robustness.py`). About 42 dB PSNR. A 12 MP photo is marked in
  about 0.4 s and read in under 0.1 s.
- **Evidence you can act on.** `unleak trace evidence` writes a PDF with the
  file hash, decoded mark, receipt check and timestamps, signed with a C2PA
  manifest, plus a ready grievance under India's IT Rules (platforms must act on
  intimate-image complaints within 2 hours) and StopNCII guidance. The suspect
  image is left out unless you ask for a preview.

## Quick start

```bash
pip install -e ".[server,dev]"   # [image] comes with [server]

unleak redact statement.pdf              # writes statement.redacted.pdf, verified
unleak redact notes.docx --review        # confirm each item first
unleak redact kyc.pdf --partial-aadhaar  # keep the last four Aadhaar digits
unleak verify someone-elses.pdf          # exit code 1 if anything leaks
unleak verify someone-elses.pdf --fix    # repair a PDF's hidden leaks
unleak redact holiday.jpg                # faces, plates, signs, GPS
unleak redact aadhaar.jpg --mode id_copy --stamp "HDFC Bank KYC"
unleak models                            # fetch the face and plate models once

unleak trace mark aadhaar.jpg --to "HDFC Bank" --purpose "KYC"   # + .receipt.json
unleak redact aadhaar.jpg --mode id_copy --stamp "HDFC Bank KYC" --trace-to "HDFC Bank"
unleak trace read found-online.jpg --receipt ./receipts/          # whose copy is it?
unleak trace evidence found-online.jpg --receipt ./receipts/ --platform Instagram
unleak serve                             # HTTP API on 127.0.0.1:8000
```

## How it works

Every file goes through the same plan-based pipeline:

```
sniff -> parse -> detect -> plan -> (review) -> apply -> verify -> deliver
```

- **Sniff** decides the format from the bytes, never the file name, and rejects
  polyglots (a file that is valid as two formats at once).
- **Detect** finds candidate values with validated recognisers and context words,
  and records each value's exact location. An optional NER model (GLiNER) adds
  names and addresses.
- **Plan** turns detections into a list of edits. The plan is the contract between
  stages: it can be reviewed, edited and replayed, and it has a stable digest.
- **Apply** edits the file in its own format. PDFs use true redaction (the text,
  image pixels and vector art under each box are removed) followed by a full
  rewrite that drops old revisions. Office files are edited at the XML level, so
  formatting is untouched.
- **Verify** reopens the output with a different parser (pdfium and qpdf for PDFs,
  raw XML for Office) and searches for every original value, plus anything that
  looks like personal data. If something survived, Apply runs once more with the
  extra edits; if it still fails, the job fails and nothing is delivered.

The original values found by Detect never touch a disk. Workers that need them
again re-derive them in memory.

## Service design

A modular monolith on one host, sized for a 2 OCPU / 12 GB Oracle A1 machine.

```
client -> Caddy (TLS, size limits, no access logs)
            -> API (FastAPI): intake, job state, signed download links
                 -> Postgres: job metadata only (no file names, no IPs)
                 -> Valkey streams: stage tasks (job references, never bytes)
                      -> workers: each stage in a child process with memory
                         and CPU limits (nsjail in production)
            scratch: tmpfs shared by API and workers, swap off
```

- **Job state machine.** `received -> detecting -> planned -> [awaiting_review] ->
  applying -> ready -> delivered -> destroyed`, with `failed` and `expired` exits.
  Every change is one guarded update on a version number, so two processes can
  never move the same job at once.
- **Delivery.** Streams with a consumer group. A worker that dies leaves its task
  pending and another worker reclaims it (`XAUTOCLAIM`). Stage outputs are written
  atomically, so a retried stage is harmless. A task that fails three times goes to
  a dead-letter stream and its job fails.
- **Zero retention.** One download per job, then the scratch directory is removed.
  Unclaimed jobs expire after 15 minutes (30 while waiting for review). A reaper
  removes directories left by a crash. Rate limits use a salted hash of the client
  address that rotates daily. A scrubbing log filter masks personal data and drops
  file names. A canary test checks that a planted value appears nowhere after
  delivery.
- **Inline mode.** With `UNLEAK_EXECUTION=inline` (the default) the API runs stages
  in-process, which is what tests and local use rely on.

### API

| Method | Path | Purpose |
| --- | --- | --- |
| POST | `/v1/quick` | Redact a small file in one request; held in memory only |
| POST | `/v1/jobs` | Start a job (`mode=auto` or `review`) |
| GET | `/v1/jobs/{id}` | State, and a signed download link once ready |
| GET | `/v1/jobs/{id}/detections` | Masked previews for review |
| POST | `/v1/jobs/{id}/approve` | Apply, optionally keeping some items (`{"keep": [2]}`) |
| GET | `/v1/jobs/{id}/report` | Verification report |
| GET | `/v1/jobs/{id}/download` | The result, once |
| DELETE | `/v1/jobs/{id}` | Destroy now |
| POST | `/v1/verify` | Check a file redacted elsewhere |
| POST | `/v1/trace/mark` | Mark an image for a recipient; receipt in `X-Unleak-Receipt` |
| POST | `/v1/trace/decode` | Read a suspect copy's mark; match it against receipts |
| POST | `/v1/trace/evidence` | Evidence report (PDF) with takedown templates |
| GET | `/v1/trace/public-key` | Receipt-signing key fingerprint and public key |

## Models

| Model | Used for | Licence |
| --- | --- | --- |
| YuNet (OpenCV Zoo) | Faces | MIT |
| open-image-models YOLOv9-t 640 | Number plates (stopgap) | MIT; YOLOv9 lineage GPL-3.0 |
| PP-OCRv3 via RapidOCR | Text in images | Apache-2.0 |

Downloaded once by `unleak models`, pinned by SHA-256, and baked into the
container image at build time, so nothing is fetched while a job runs.

## Deploying

```bash
cp .env.example .env    # fill in the secrets
sudo swapoff -a         # keep scratch bytes in RAM
docker compose up -d --build
```

`UNLEAK_TRACE_SECRET` is the one key Trace depends on: back it up separately.
Lose it and existing marks can no longer be read; leak it and others can read
and forge marks. To rotate, set a new one and move the old one to
`UNLEAK_TRACE_PREVIOUS_SECRETS`.

On Oracle Always Free, convert the account to pay-as-you-go (still free within the
limits) so idle instances are not reclaimed.

## Development

```bash
pytest -q                     # unit, property, format, service and API tests
ruff check src tests
python scripts/bench.py       # timings on the synthetic corpus
```

All test documents are generated by `tests/corpus.py` and marked SPECIMEN. They
contain valid-looking but invented identifiers. Never add real documents to the
repository.

## Known limits

- Trace: the TrustMark layer is integrated but untested here (it needs PyTorch
  and Adobe's model host); so is the keyed layer's resistance to TrustMark's
  remover. Install `unleak[trustmark]` and run `scripts/trace_robustness.py`.
- Trace marks images only, not PDFs or Office files. Arbitrary-angle rotation
  and heavy perspective changes (a photo of a screen) break the keyed layer.
- The evidence report's C2PA manifest is signed with Unleak's own certificate, so
  C2PA validators show it as untrusted until it is issued by a CA on the C2PA
  trust list. The signature and hashes still verify.

- Images: number plates use a stopgap open model (open-image-models, YOLOv9 tiny).
  The fine-tuned RF-DETR detector for plates, ID cards, screens, avatars and
  signatures is not trained yet, so screenshot avatars are found with circle
  detection and signatures are not detected.
- Images: text much smaller than about 1/100 of the image's long side can be
  missed by OCR at 1280 px. Review mode shows what was found before anything is
  applied.
- Images: CMYK JPEGs are re-encoded at quality 95 (noted in the quality report);
  multi-page TIFFs are refused.

- PDFs: the width of a redaction box can hint at the length of what was removed.
  Unleak reports this as a low-severity finding; it does not re-typeset lines.
- Images inside Office files are reported but not yet scanned.
- `fscrypt` per-job encryption and the nsjail sandbox are wired as hooks and need
  a Linux host to exercise.

## License

AGPL-3.0-only. If you run a modified Unleak as a service, you must publish your
changes.
