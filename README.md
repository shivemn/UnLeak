# Unleak

Unleak finds personal data in documents and removes it properly. The data is taken
out of the file itself, not hidden behind a black box. Every output is then checked
by a second, independent parser before you get it back.

It also checks files that someone else has already redacted, and repairs the usual
mistakes: text left under a drawn box, white or invisible text, old versions kept
inside the PDF, comments, form fields, attachments and scripts.

For photos you have to share, Unleak can also make AI editors (face swaps,
"undressing" apps, inpainting) fail on the image (Shield), and mark each copy
so a leaked one can be traced to its recipient (Trace).

Unleak is free, open source (AGPL-3.0) and keeps nothing. Files exist only while
they are being processed, in memory-backed scratch space, and are destroyed when
you download the result or when the job expires.

## What works today

| Format | Find and remove | Check someone else's redaction |
| --- | --- | --- |
| PDF (text) | Page text, comments, form values, and pictures on the page (a pasted ID card is read like a photo); metadata, XMP, attachments, JavaScript, old revisions and comments' authors and dates removed; hidden text, and text or picture pixels under a cover box, deleted without changing how the page looks | Text or images under boxes, unapplied redactions, hidden text, old revisions, layers switched off, extras; `--fix` repairs them |
| PDF (scanned) | Identifiers, faces, QR codes and signatures read off the page image with OCR; the pixels themselves are blanked, and any OCR text layer with them | Personal data visible on the scan; an OCR text layer holding words the picture no longer shows; `--fix` removes that text and keeps the picture |
| Word (.docx) | Body, headers, footers, footnotes, comments, values split across runs, and every picture (redacted like a photo, EXIF removed); tracked deletions and author names removed | Values still present anywhere in the package, in a picture, or in a picture's EXIF (GPS); tracked deletions, author names, properties, thumbnail |
| Excel (.xlsx) | Shared and inline strings, numbers stored as numbers, hidden sheets, comments, pictures | Same as Word |
| PowerPoint (.pptx) | Slides, speaker notes, comments, pictures | Same as Word |
| Text and CSV | Encoding, byte-order mark and line endings kept | Values still present |
| Email (.eml) | Headers, every body part, attachments (recursively); routing headers dropped; attachments it cannot check are removed | Every part and attachment |
| Images (JPEG, PNG, WebP, TIFF, HEIC) | Faces, number plates, QR codes, signatures and any text the recognisers below find (read with OCR); screenshot and ID copy modes; GPS, camera details, XMP and thumbnails removed | Text, faces, plates and QR codes still visible; GPS, serial numbers, EXIF thumbnails, XMP, hidden colour under transparent pixels |
| Video (MP4, MOV, WebM, MKV) | Faces, number plates, QR codes and identifiers on screen, frame by frame; GPS location, camera tags, subtitles and data streams removed; identifiers spoken in the sound bleeped (or the sound dropped) | Faces, plates and identifiers still visible; GPS and other metadata; subtitle, telemetry and attachment streams |
| Audio (WAV, MP3, FLAC, Ogg, M4A) | Identifiers spoken aloud (read out digit by digit, in groups, with "double", or spelled letter by letter) replaced with a tone; tags and cover art removed | Identifiers still heard; names, comments and location in tags; cover art |

Indian identifiers are first class: Aadhaar (Verhoeff check), Aadhaar VID, PAN
(holder type), GSTIN (mod-36 check), IFSC, UPI IDs, vehicle numbers, passport and
voter ID, plus cards (Luhn), phone numbers, email addresses and one-time passwords.
Masked Aadhaar (`XXXX XXXX 1234`) is supported.

Every planned format is now covered. What remains is listed under Known limits.

### Scanned PDFs

A page counts as scanned when pictures cover at least half of it. Each such page
is rendered (at 2000 px on its long side) and read with the same OCR, face, QR
and signature detectors used for photos, so a PAN on a photocopy is validated like a PAN in
a typed document. Boxes are mapped back through the page's rotation, and the
redaction deletes the image pixels under them, whatever the image's encoding
(JPEG, JPEG 2000, CCITT fax, JBIG2 or 1-bit), together with any text layer there.

- **Searchable scans.** Most scanners add an invisible OCR text layer. Verify
  compares it with what OCR sees on the picture: a layer that repeats the page is
  expected, but one holding words the picture no longer shows (someone blacked
  out the image and left the layer) is a leak, and `--fix` deletes that text
  without touching the picture.
- **Verified by reading again.** After redaction every scanned page is read once
  more; any identifier still legible, or any removed value OCR can still read, fails
  the job.
- **Fails closed.** Without OCR installed (`unleak[image]`), a scanned page cannot
  be checked, so redaction refuses to call the file clean.
- About 6.5 s of CPU per scanned page for a whole job, measured on x86: 2.3 s to
  detect, then 4.2 s in the apply stage, which detects again (the values found are
  never stored, so they are found again in memory) and reads the redacted page
  once more. Detectors run in parallel, so on four cores a 60-page scan took
  under two minutes. Typed pages are never OCR'd.
- **Long scans.** A job's detect and apply stages get the ordinary CPU limit
  (`UNLEAK_SANDBOX_CPU_S`, 120 s) for up to five pages or pictures to read with
  OCR, and 12 s more for each one after that (`UNLEAK_SANDBOX_CPU_PER_PAGE_S`).
  The detect stage counts them first, which takes milliseconds and reads nothing,
  and asks to be run again with that budget. One file may have up to 500
  (`UNLEAK_OCR_MAX_PAGES`). `/v1/quick`, which runs inside the request, takes up
  to five; longer scans go through `POST /v1/jobs`.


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
- **Multi-page TIFFs** from faxes and scanners are handled page by page; 1-bit
  pages stay 1-bit, and fax (CCITT) compression is read.
- **Detect small, edit big.** Detectors see a copy at most 1280 px on its long side
  and run in parallel; the edit happens at full resolution.
- **Signatures** on cheques, forms, letters and ID cards are found by Unleak's own
  small detector, trained only on synthetic pages ([docs/signatures.md](docs/signatures.md)):
  on 800 unseen synthetic pages it found 99.6% of signatures, and flagged 1% of
  unsigned pages. A box is kept only where it looks like ink on light paper, so
  photos (faces, pets, food) are not mistaken for signatures.

### Video

- **Every video track.** A video with more than one video track (some phones and
  screen recorders write two) has each read, redacted and verified, and all are kept.
  A cover picture stored as a video stream is dropped and reported, like subtitles
  and data streams.
- **10-bit and HDR stay so.** A 10-bit video (HDR10, HLG)
  is painted at 16 bits per channel and written back as 10-bit HEVC (tagged hvc1, as
  Apple players need; WebM as 10-bit AV1), with its colour primaries, transfer curve,
  matrix and range, so HDR is not shown washed out. Untouched frames come back with
  the same values. Static HDR metadata (mastering display, light levels) is not carried
  over, nor is Dolby Vision's own metadata (an iPhone's Dolby Vision video plays as
  its HLG base layer); players fall back to their defaults.
- **Every frame, not a sample.** Faces are looked for in every frame, number
  plates in every second frame, and on-screen text and QR codes about once a
  second (OCR is slow), and also wherever part of the picture jumps from one frame
  to the next (a cut, a caption or a card popping up), so text shown for a moment
  between two readings is read too. Those extra readings are limited to about one a
  second on average, so a fast pan cannot multiply the cost. Sightings are linked into tracks, gaps are filled by
  moving the box between sightings, and an object seen again in the same place
  within 3 s (a parked car hidden by someone walking past) is covered throughout.
  Text is covered from up to a second before it is first read until up to a
  second after, because it may have appeared between two readings.
- **Reviewable plan.** Each track is cut into quarter-second edits, each one box
  over a range of frames, so a plan can be reviewed and replayed like any other.
- **Same video back.** Every frame keeps its timestamp (variable frame rates and
  audio stay in sync), the resolution is unchanged, and rotation is applied to
  the pixels instead of a flag. The video is re-encoded (H.264, or VP9 for WebM)
  at visually lossless quality. The sound is checked for spoken identifiers (see
  Audio): if none are heard it is copied bit for bit, otherwise it is re-encoded
  with those moments bleeped; `--drop-audio` removes it. Metadata (including GPS location), subtitles, camera telemetry
  and cover art are never carried over.
- **Verified by watching again.** The output is decoded and read every half
  second, at moments between the ones Detect read text on; anything still
  visible is added and the video redacted again, or the job fails.
- About 3 s per second of 1080p30 video on 4 vCPUs (detect, redact and verify).
  Videos are processed as jobs, up to 10 minutes long by default
  (`UNLEAK_VIDEO_MAX_SECONDS`), never through `/v1/quick`.

### Audio

- **Recognised offline.** Speech is transcribed on the server with sherpa-onnx and
  NVIDIA's Parakeet TDT 0.6B v2 (int8, CC BY 4.0), which writes numbers as digits
  and times every one of them: about 12 times faster than real time on 2 cores.
  `UNLEAK_SPEECH_MODEL=zipformer` picks a smaller, faster model that is weaker
  on numbers. Nothing is sent anywhere.
- **Numbers as people say them.** "Nine eight seven, double six", "A B C P E one
  two three four F" and "oh" for zero become digits and letters before the same
  recognisers that read documents look at them, and any other run of six or more
  digits read out is treated as an identifier too (account, card and reference
  numbers), as is any mix of eight or more letters and digits, so a PAN with one
  letter misheard is still covered. A lone "one" ("one time password") stays a word.
- **Addresses and names.** "rahul dot sharma at the rate example dot com" and
  "rahul at okaxis" are put back together into an email address or UPI ID (only
  with a known domain ending or UPI handle, and a near miss like "occaxis"), so
  "meet at five dot thirty" stays as it is. With `--names` (API: `names=true`)
  names and addresses are found too, by the same model that reads documents.
- **Noise and phone lines.** Measured on the synthetic voice: every identifier is
  still found with background noise as loud as the voice (0 dB), on an 8 kHz phone
  line, and in Opus voice notes at 8 kbps.
- **Bleeped, not cut.** Each match, padded by a fraction of a second, becomes a
  1 kHz tone with short fades, so the recording keeps its length and nothing
  else moves. WAV and FLAC stay lossless and every other sample is
  bit-identical; MP3, AAC and Opus are re-encoded once at a similar bit rate.
  Ogg Vorbis comes back as Ogg Opus (FFmpeg's Vorbis encoder is stereo-only).
- **Verified by listening again.** The output is transcribed again; any
  identifier still recognised, or any removed value still heard, fails the job.
  Without the speech model a recording cannot be checked, so it fails rather
  than pass unread.

### Trace: know who leaked a copy

When you have to share an ID, a photo or a document, Trace adds an invisible mark
for that one recipient and gives you a signed receipt. If the copy turns up somewhere it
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
- **PDFs.** The same keyed tile, laid over every page as a faint see-through
  pattern (about 1% darker, 43 dB on a typed page), so a screenshot, a photo of
  part of a page or a copy printed to PDF still names the recipient; the text
  itself is untouched. On scanned pages the image mark also goes into the scan's own
  pixels, so deleting the overlay does not remove it. The mark ID and a 64-bit keyed
  check value also go into the PDF's permanent document ID, which survives
  forwarding and re-saving.
- **Word, Excel and PowerPoint.** Every picture inside gets the image mark, and the
  file carries the same keyed token as a `DocumentId` property.

### Shield: make a photo resist AI editing

Most open AI image editors, and many apps built on them, start by passing the
photo through a Stable Diffusion VAE encoder, edit the result, and decode it.
Shield adds a small change, chosen by gradient descent, that moves the photo's
encoding towards a meaningless pattern (an encoder attack, after Salman et al.,
PhotoGuard, 2023). An editor then works on that pattern rather than the
person, and its edits come out smeared, grey or patterned instead of a
convincing fake.

- **Survives uploads.** Each step optimises through a random JPEG
  recompression (a differentiable JPEG), a rescale, or noise (expectation over
  transformation), so the protection survives what platforms do to a photo.
- **Hidden in texture.** The change is bounded per pixel (light 6, standard 10,
  strong 16 levels on average) and follows local contrast: up to 1.6x in hair
  and foliage, down to 0.4x in skin and sky. `--faces-only` protects faces
  fully and leaves the rest almost untouched.
- **Measured, not assumed.** Every run reports how far the saved file's
  encoding moved towards the target (0 none, 1 full) as saved, after JPEG 75,
  and at half size, plus PSNR. `--check` adds the VAE's own reconstruction.
- **Same file back.** Format, size, bit depth, orientation, colour profile,
  alpha and JPEG quantisation tables are kept. With Trace, the photo is
  shielded first and marked after, so the receipt matches the delivered file.
  Shield-only jobs remove nothing; `--shield` on `redact` does both.
- **Ensembles.** `--encoder sd --encoder sdxl` attacks the SD 1.x/2.x and SDXL
  VAEs together, which transfers better to editors Shield never saw.

**What it stops, measured.** On a Kaggle T4 (`notebooks/shield_eval_kaggle.ipynb`):
7 portraits (6 synthetic, one public-domain), 2 edits each per editor, with Stable
Diffusion 1.5. "Same person" means OpenCV's SFace still matches the edited face to
the original.

| Shield | PSNR | img2img edit: same person | after JPEG 75 | inpainting edit: same person |
| --- | --- | --- | --- | --- |
| none | | 86% | | 100% |
| light | 36 dB | 36% | 50% | 100% |
| standard | 32 dB | 14% | 29% | 100% |
| strong | 28 dB | 14% | 14% | 86% |

- **It works against editors that redraw the whole photo** (img2img, restyling):
  at the standard strength the edit stops looking like the person in most cases,
  and still does after a JPEG round trip, as a platform upload would do.
- **It does not stop inpainting**: the editor keeps the face's own pixels and paints
  a new scene around them, so the face stays recognisable whatever Shield does. A
  fake made that way can still be convincing. Use Trace and share less.
- With 14 edits per cell, one edit is 7 points: small differences between rows are
  noise. The ensemble with SDXL's encoder did not help against SD 1.5 (21%).

It is slow on a CPU. With a 12 MP photo on a 4-vCPU x86 VM, one step costs about
5 s at 384 px on 2 threads (the service default: 20 steps, about 2 minutes) or
at 512 px on 4 threads (the CLI default: 30 steps, about 2.5 minutes), plus
about 12 s to measure the result. The service runs Shield as its own job stage
with its own memory and CPU limits, never inside the API process.

## The web page

The server also serves a small web page at `/` (no account, no cookies, no
third-party scripts), which works on phones:

- **Redact a file:** drop a file in, see what was found (values partly hidden),
  untick anything to keep, and download the clean copy once, with the
  verification summary. Options: names, partial Aadhaar, hiding redaction
  lengths, blurring faces, removing a video's sound, a Trace mark for one
  recipient (with its receipt), and Shield for photos.
- **Check a file** someone else redacted: hidden text, old versions, metadata.
- **Protect a photo** with Shield, with a plain note of what it does not stop.
- **Who leaked it?** Read the mark in a copy, match it to your receipts, and
  download an evidence report with a complaint template.

It uses only the `/v1` API below, inserts nothing from the server as HTML, and
is tested in a real browser in CI. Its fonts, Inter and Instrument Serif (SIL Open
Font License, `src/unleak/web/fonts/`), are served with it, so the page loads
nothing from anywhere else.

## Quick start

```bash
pip install -e ".[server,dev]"   # [image] comes with [server]
pip install -e ".[shield]"       # optional: PyTorch and diffusers for Shield

unleak redact statement.pdf              # writes statement.redacted.pdf, verified
unleak redact notes.docx --review        # confirm each item first
unleak redact kyc.pdf --partial-aadhaar  # keep the last four Aadhaar digits
unleak verify someone-elses.pdf          # exit code 1 if anything leaks
unleak verify someone-elses.pdf --fix    # repair a PDF's hidden leaks
unleak redact holiday.jpg                # faces, plates, signs, GPS
unleak redact aadhaar.jpg --mode id_copy --stamp "HDFC Bank KYC"
unleak models                            # fetch the face and plate models once
unleak models --plates --signatures      # Unleak's own plate and signature detectors
unleak redact dashcam.mp4                # faces, plates, numbers on screen; GPS removed
unleak redact call.mp4 --drop-audio      # and remove the sound
unleak models --speech                   # the speech model, once (about 480 MB)
unleak redact voicenote.m4a              # bleep numbers read out

pip install "unleak[ner]"                # names, addresses and organisations
unleak models --names                    # the pinned names model, once (about 200 MB)
unleak redact letter.pdf --names         # identifiers, and the people and places named

unleak models --shield                   # Shield's encoders (needs unleak[shield])
unleak shield me.jpg                     # protect against AI editing -> me.shielded.jpg
unleak shield me.jpg --faces-only --strength strong --check
unleak redact holiday.jpg --shield       # redact, then shield what is left

unleak trace mark aadhaar.jpg --to "HDFC Bank" --purpose "KYC"   # + .receipt.json
unleak redact lease.pdf --trace-to "Landlord" --trace-purpose "rental"   # PDFs and Office files too
unleak redact aadhaar.jpg --mode id_copy --stamp "HDFC Bank KYC" --trace-to "HDFC Bank"
unleak trace read found-online.jpg --receipt ./receipts/          # whose copy is it?
unleak trace evidence found-online.jpg --receipt ./receipts/ --platform Instagram
unleak serve                             # the web page and HTTP API on http://127.0.0.1:8000
```

## How it works

Every file goes through the same plan-based pipeline:

```
sniff -> parse -> detect -> plan -> (review) -> apply -> verify -> deliver
```

- **Sniff** decides the format from the bytes, never the file name, and rejects
  polyglots (a file that is valid as two formats at once).
- **Detect** finds candidate values with validated recognisers and context words,
  and records each value's exact location. With `--names`, an optional NER model
  (GLiNER, `unleak[ner]`) adds names, addresses and organisations. It reads long
  text in overlapping windows, because the model itself stops after a few hundred
  words and would silently skip the rest of a page.
- **Plan** turns detections into a list of edits. The plan is the contract between
  stages: it can be reviewed, edited and replayed, and it has a stable digest.
- **Apply** edits the file in its own format. PDFs use true redaction (the text,
  image pixels and vector art under each box are removed) followed by a full
  rewrite that drops old revisions. Office files are edited at the XML level, so
  formatting is untouched.
- **Verify** reopens the output with a different parser (pdfium and qpdf for PDFs,
  raw XML for Office) and searches for every original value, plus anything that
  looks like personal data. If something survived, Apply runs once more with the
  extra edits; if it still fails, the job fails and nothing is delivered. In a PDF
  that already hid things before Unleak saw it (invisible, white or off-page text,
  text or a picture under an opaque box), that second run deletes them, changing
  nothing visible: the box stays, the page looks the same. A box painted *under* a
  picture is a panel it sits on, and white text on a picture is a caption: Verify
  tells them apart by the order things were painted. Comments and form values that
  hold no personal data are kept, like the page's text.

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
- **A value found once is removed everywhere.** In text, CSV and email, every other
  place a detected value appears is removed too, matched the way Verify looks for
  leftovers, so a copy glued to its neighbours ("rahul.s@okaxis4F") does not
  escape because the detectors need a word boundary.
- **Broken and hostile files.** Every parser runs under one contract
  (`unleak/core/guard.py`): whatever a library raises on a damaged file, and
  running out of memory or recursion, becomes one refusal that names the format
  and the kind of failure, never anything from the file. The job fails at once
  instead of being retried, the API answers 422 (415 for a format Unleak does not
  take), and the CLI prints the message. A stage that runs out of its CPU or wall
  time also fails at once. Sizes are checked before anything is decoded:

  | | limit |
  |---|---|
  | picture | 120 megapixels, 360 MB decoded (a 16-bit picture counts double) |
  | multi-page TIFF | 200 pages, 1,000 megapixels together |
  | PDF | 2,000 pages (`UNLEAK_PDF_MAX_PAGES`); 50 earlier revisions read, more are reported |
  | OCR | 500 pages or pictures per file (`UNLEAK_OCR_MAX_PAGES`); the CPU limit grows with them |
  | Word, Excel, PowerPoint | 5,000 parts, 512 MB inflated (counted as it inflates, so a zip cannot understate it) |
  | XML | no entities, no network, depth 256 (libxml2's default) |
  | email | 30 levels of nesting, 1,000 parts |
  | video | 4K frames, 600 s (`UNLEAK_VIDEO_MAX_SECONDS`), counted on decoded frames |
  | audio | 3,600 s (`UNLEAK_AUDIO_MAX_SECONDS`), counted on decoded samples |

  Stages start with `MALLOC_ARENA_MAX=2`: the memory limit is on address space,
  and glibc's per-thread arenas otherwise reserve 2.4 GB of a stage's 4 GB before
  any file is read.

### API

| Method | Path | Purpose |
| --- | --- | --- |
| POST | `/v1/quick` | Redact a small file in one request (up to five pages or pictures to read with OCR); held in memory only |
| POST | `/v1/jobs` | Start a job (`mode=auto` or `review`; `shield=true` to also protect an image) |
| GET | `/v1/jobs/{id}` | State, and a signed download link once ready |
| GET | `/v1/jobs/{id}/detections` | Masked previews for review |
| POST | `/v1/jobs/{id}/approve` | Apply, optionally keeping some items (`{"keep": [2]}`) |
| GET | `/v1/jobs/{id}/report` | Verification report |
| GET | `/v1/jobs/{id}/download` | The result, once |
| DELETE | `/v1/jobs/{id}` | Destroy now |
| POST | `/v1/verify` | Check a file redacted elsewhere |
| POST | `/v1/shield` | Protect a photo against AI editing (`strength`, `faces_only`); returns a job |
| POST | `/v1/trace/mark` | Mark an image, PDF or Office file for a recipient; receipt in `X-Unleak-Receipt` |
| POST | `/v1/trace/decode` | Read a suspect copy's mark; match it against receipts |
| POST | `/v1/trace/evidence` | Evidence report (PDF) with takedown templates |
| GET | `/v1/trace/public-key` | Receipt-signing key fingerprint and public key |

## Models

| Model | Used for | Licence |
| --- | --- | --- |
| YuNet (OpenCV Zoo) | Faces | MIT |
| open-image-models YOLOv9-t 640 | Number plates | MIT; YOLOv9 lineage GPL-3.0 |
| Unleak plate detector v1 (YOLO11n, synthetic Indian plates; not yet published) | Indian number plates, beside the open model ([docs/plates.md](docs/plates.md)) | AGPL-3.0 |
| PP-OCRv3 via RapidOCR | Text in images | Apache-2.0 |
| sd-vae-ft-mse (Stability AI) | Shield: the SD 1.x/2.x encoder | MIT |
| sdxl-vae-fp16-fix | Shield: the SDXL encoder (optional) | MIT |
| Parakeet TDT 0.6B v2, int8 (sherpa-onnx export) | Speech recognition | CC BY 4.0 |
| Zipformer, GigaSpeech (optional) | Speech recognition, faster | Apache-2.0 |
| Unleak signature detector v1 (YOLO11n, synthetic data) | Signatures | AGPL-3.0 |
| Unleak plate detector v1 (YOLO11n, synthetic Indian plates) | Number plates, beside the open model | AGPL-3.0 |
| GLiNER PII base v1.0 (Knowledgator), 8-bit ONNX | Names, addresses, organisations (`--names`) | Apache-2.0 |

Downloaded once by `unleak models` (`--shield` for the encoders, `--speech`,
`--names`, `--signatures`, `--plates`), checked by SHA-256 (every file of the names model, at a fixed revision), and baked into the container image at build time, so nothing is
fetched while a job runs.

## Deploying

Step by step for an Oracle Cloud A1 server, with checks, day-to-day operation and
secret rotation: [docs/deploy.md](docs/deploy.md). In short:

```bash
cp .env.example .env    # fill in the secrets
sudo swapoff -a         # keep scratch bytes in RAM
docker compose up -d --build
```

`UNLEAK_TRACE_SECRET` is the one key Trace depends on: back it up separately.
Lose it and existing marks can no longer be read; leak it and others can read
and forge marks. To rotate, set a new one and move the old one to
`UNLEAK_TRACE_PREVIOUS_SECRETS`.

The image includes Shield (PyTorch CPU and both encoders, about 1.5 GB more) and
the speech model (about 630 MB); `--build-arg SPEECH=0` leaves the model out.
The names model is included too; `--build-arg NAMES=0` leaves it out.
Build with `docker build --build-arg SHIELD=0 .` to leave it out; `/v1/shield`
jobs then fail with "Shield is not installed on this server".

On Oracle Always Free, convert the account to pay-as-you-go (still free within the
limits) so idle instances are not reclaimed.

Each stage that reads an upload runs in [nsjail](https://github.com/google/nsjail)
(built into the image at a pinned release): no network, a read-only system, only
its own job's folder, memory, CPU and file limits, and a system-call filter. The
worker container needs a few capabilities to create those namespaces (see
`compose.yaml`); `UNLEAK_SANDBOX=process` falls back to resource limits only.
Scratch files are encrypted per job (AES-256-GCM) with a key kept in the job
record and forgotten when the job ends, so anything a crash leaves behind is
unreadable; the API and workers share `UNLEAK_SCRATCH_SECRET` to read the keys.

## Integrations

Unleak where files are already shared, each using your own Unleak server
([docs/integrations.md](docs/integrations.md)):

- **Browser extension** (`integrations/browser/`): files picked, dropped or pasted into
  an AI chat, or any website you allow, are redacted before the page receives them.
- **WhatsApp**: forward a document or photo to your Unleak number, get it back redacted.
- **Share from a phone**: install the page as an app and Unleak appears in Android's share
  sheet; the shared file waits on the phone in the Redact box.
- **Outlook add-in** (served by your server at `/addins/outlook/manifest.xml`): swap
  attachments for redacted copies while writing, and a warning at Send if one still has
  personal data.
- **Gmail add-on** (`integrations/gmail/`): one-time links to redacted copies of an
  email's attachments.
- **DigiLocker** (`/digilocker.html`): sign in, pick an issued document, download a masked
  copy (Aadhaar keeps its last four digits).
- **StopNCII guidance** (Trace's evidence report, `GET /v1/trace/stopncii`, the WhatsApp
  bot): what to do when an intimate image or video is out, and which copy to report.
- **AI assistants (MCP)**: `unleak mcp` lets Claude, Cursor and other assistants redact and
  check files in folders you allow; they see only masked values.
- **n8n, Zapier and Make** (`integrations/n8n`, `zapier`, `make`): redact a file, check a
  file, or redact text as a step in a workflow.
- **pre-commit hook and GitHub Action** (`unleak scan`): stop documents, spreadsheets and
  pictures with personal data from being committed; findings as pull-request annotations.
- **Python SDK** (`sdk/python`, `unleak-client`): the API from Python, sync and async, needing
  only `httpx`.
- **S3 trigger** (`integrations/s3`): files put in a bucket's `inbox/` come out redacted in
  `redacted/` (AWS Lambda, SAM template).
- **Paperless-ngx** (`integrations/paperless`): documents redacted before Paperless stores
  them, and those with personal data tagged.
- **Nextcloud** (`integrations/nextcloud`): "Redact with Unleak" and "Check with Unleak" in
  the Files menu.
- **Slack and Teams bots**: send the bot a file and get a redacted copy back; in Slack, also
  *Redact with Unleak* on any message, and private warnings in channels.
- **Right-click on the desktop** (`unleak desktop install`): *Redact with Unleak* and *Check
  with Unleak* in Explorer, Finder, GNOME Files, Dolphin and Nemo.

## Development

```bash
pytest -q                     # unit, property, format, service and API tests
                              # (Shield's tests skip without unleak[shield])
ruff check src tests
python scripts/bench.py       # timings on the synthetic corpus
python scripts/fuzz.py        # broken and hostile files, every format (see below)
```

`scripts/fuzz.py` mutates a seed file of each format (flipped bits, extreme
integers, cut and copied chunks; inside a zip one part at a time; in a PDF its
numbers and references; PNG checksums fixed up so the decoder gets past them) and
runs each mutant through detect, apply and verify in a worker with the service's
memory limit and a time limit. It saves and groups anything that crashes a native
library, hangs, runs out of memory, or makes Unleak's own code raise something
other than a refusal. `--cases`, `--only pdf,docx`, `--seed` and `--workers` set
the round; the same seed gives the same files. `tests/test_hardening.py` runs the
crafted bombs (zip bombs, decompression bombs, billion laughs, 100,000-page PDFs,
deeply nested mail) and a short fixed round of the fuzzer.

All test documents are generated by `tests/corpus.py` and marked SPECIMEN. They
contain valid-looking but invented identifiers. Never add real documents to the
repository.

## Known limits

- Shield raises the cost of a convincing fake; it does not make one impossible.
  Published work shows such protections can be weakened by purification
  (strong JPEG, upscaling, diffusion-based denoising; Hönig et al., 2024) and
  transfer only partly to editors built on other encoders (Flux, closed
  services). Treat it as one layer, with Trace and with sharing less.
- Shield does not protect against inpainting (a new scene painted around the
  untouched face): measured, the face stayed recognisable in 86 to 100% of edits.
  Against whole-photo edits it was measured on 7 portraits and one editor
  (Stable Diffusion 1.5); other editors (SDXL, Flux, closed services) are
  unmeasured. Shield's unit tests use randomly initialised VAEs of the same
  architecture; `notebooks/shield_eval_kaggle.ipynb` measures the real ones.
- Shield works at 384 to 512 px and scales its change up to full size, so on
  large photos the change is smooth and a careful look can find it in flat areas
  (about 33 dB PSNR at the standard strength). Light is less visible and weaker.

- Trace: the TrustMark layer is integrated but untested here (it needs PyTorch
  and Adobe's model host); so is the keyed layer's resistance to TrustMark's
  remover. Install `unleak[trustmark]` and run `scripts/trace_robustness.py`.
- Trace: arbitrary-angle rotation and heavy perspective changes (a photo of a
  screen or of a printed page held at an angle) break the keyed layer. Paper
  printouts are untested.
- Trace in documents: text copied out of a PDF or an Office file carries no mark.
  On typed pages the PDF page pattern is one drawn object, which someone who knows
  it is there can delete in a PDF editor (scanned pages also carry it in their pixels), and the file tokens (PDF document ID, Office property)
  can be stripped; a Word, Excel or PowerPoint file without pictures has only its
  property. Trace stops a casual leaker, not a determined one.
- The evidence report's C2PA manifest is signed with Unleak's own certificate, so
  C2PA validators show it as untrusted until it is issued by a CA on the C2PA
  trust list. The signature and hashes still verify.

- Audio: measured with a synthetic voice (Piper), degraded with noise and a phone
  line, but not with real callers; accents, crosstalk and code-mixed speech will
  lower recognition. [docs/speech-eval.md](docs/speech-eval.md) explains how to
  measure it on consented recordings with `scripts/speech_eval.py`. English only.
- Names (`--names`): measured only on a small set of invented Indian-context
  sentences (every name found; a river that shares a person's name was also
  flagged). Unusual names, initials and names written in lower case are harder;
  review mode shows what was found. It needs `unleak[ner]`, which brings in
  PyTorch, and about 8 GB of address space per stage (about 1.5 to 2.5 GB in use);
  without the model the result says that names were not checked.
- Video: text that fades in, or that appears during a fast pan when the extra
  readings are used up, is read only at the regular moments, about once a second.
- Images: on synthetic Indian plates the open plate model and OCR together found
  56% ([docs/plates.md](docs/plates.md)): three in four one-line plates, but only a
  third of two-line plates and a sixth of plates under 6% of the picture's width. Unleak's own plate model,
  trained on Indian styles, runs beside it once published. Review mode shows what
  was found. Screenshot avatars are found with circle detection.
- Signatures: the detector learned only from synthetic pages; its scores on real
  signatures are not measured yet. Signatures on dark or coloured paper, or in
  dimly lit photos, can be missed (a box is kept only where it looks like ink on
  light paper). Review mode shows what was found.
- Images: text much smaller than about 1/100 of the image's long side can be
  missed by OCR at 1280 px. Review mode shows what was found before anything is
  applied.
- Images: jpeglib (block-level JPEG editing) publishes no ARM64 wheel and its
  PyPI source does not build (its C headers are missing). As published (1.0.2) it
  also writes only the first three components' coefficients, so an edit to a CMYK
  file's black would be lost. The Docker image and CI build it from its GitHub
  source with a one-line fix (`deploy/jpeglib-write-all-components.patch`), on
  both architectures, so CMYK print files (plain or YCCK) are edited block by block
  like any other JPEG. A plain `pip install` gets the published jpeglib: Unleak
  checks it once, and then re-encodes CMYK files (still CMYK, with their own
  quantisation tables, subsampling and colour profile; untouched areas close to,
  not bit-identical with, the original); on ARM64 it leaves jpeglib out and
  re-encodes JPEGs at quality 95. The quality report says which happened.
  Multi-page TIFFs (fax and scanner output) are read page by page, up to 200 pages.

- Scanned PDFs: OCR reads print down to about 7 pt at 200 dpi; handwriting,
  faint photocopies and stamps can be missed (signatures: see above).
  Review mode shows what was found first. A scan of up to 500 pages fits a job
  (see Long scans above); for more, raise `UNLEAK_OCR_MAX_PAGES`.
- PDFs: the width of a redaction box can hint at the length of what was removed.
  Unleak reports this as a low-severity finding. `--hide-length` (API:
  `hide_length=true`) covers the whole line of each redaction instead, at the cost
  of the rest of that line; Unleak does not re-typeset lines. On scanned pages the
  boxes still fit the value.
- Pictures in Office files: JPEG, PNG, WebP and TIFF are read like photos, GIFs too
  (an animated GIF frame by frame, repeated frames once, keeping its timing; one with
  more than 300 distinct frames is reported as not checked). EMF, WMF and SVG drawings have their
  text read and redacted in place, and an SVG's embedded pictures are read. A
  picture inside an EMF drawing (an uncompressed bitmap of 8, 24 or 32 bits per pixel,
  which is what Windows programs write) is read like a photo and redacted pixel for
  pixel in place; compressed ones and EMF+ pictures are reported as not checked. On typed PDF
  pages, pictures smaller than 1.5% of the page (logos, icons) are not read.
- The sandbox is tested on x86-64 and ARM64 Linux in CI, but whether a given
  host lets the worker create namespaces depends on its kernel and AppArmor
  settings: check it once after deploying (docs/deploy.md, section 5).

## License

AGPL-3.0-only. If you run a modified Unleak as a service, you must publish your
changes.
