# Signatures

Unleak finds handwritten signatures on photos, scanned PDF pages, pictures pasted
into PDFs, and pictures inside Word, Excel and PowerPoint files, and covers them
with a solid fill like any other finding. Verify looks for them again afterwards.

## The model

A one-class YOLO11n detector (Ultralytics, AGPL-3.0), run on the CPU with ONNX
Runtime at 640×640: about 30 ms a page on one core. It is trained only on
synthetic pages drawn by `unleak.training.signatures`:

- letters, forms with places to sign, cheques, ID cards, plain paper, and
  signatures on their own (as when a signature is pasted into a document);
- signatures written as names in ten open-licensed handwriting fonts and as pen
  strokes of varying pressure, in blue, black and violet ink, tilted, with
  flourishes, often under a stamp;
- things that are not signatures, never labelled: printed text, headings in
  script fonts, stamps, logos, ruled lines and empty places to sign;
- then scanned or photographed: perspective, rotation, uneven light, blur, noise,
  greyscale and JPEG; or left clean, as a rendered PDF page is.

No real person's signature is used to train or test it.

## Training it

`notebooks/signature_train_kaggle.ipynb` does everything on a free Kaggle GPU
(about 1.5 to 2 hours on a T4): it draws about 9,000 pages, trains, exports to
ONNX, and tests the exported file through Unleak's own detector code on 800 pages
drawn with another seed. It reports:

| Score | Meaning |
| --- | --- |
| `recall_iou50` | signatures found (a box overlapping by IoU ≥ 0.5) |
| `covered_90pct` | signatures at least 90% covered by boxes: what redaction needs |
| `precision` | boxes that are on a signature |
| `false_alarm_pages` | unsigned pages where something was still flagged |

Synthetic scores are an upper bound: real signatures are more varied than any
generator. Test on consented real samples before relying on it.

## The published model (v1)

YOLO11n, 80 epochs on 8,000 synthetic pages, exported to ONNX (10.7 MB), released
as `signature-v1` on GitHub and pinned by SHA-256. On 800 synthetic pages drawn with
another seed, through Unleak's own detector:

| Score | v1 |
| --- | --- |
| `recall_iou50` | 99.6% |
| `covered_90pct` | 100% |
| `precision` | 99.7% |
| `false_alarm_pages` | 1.0% (of 96 unsigned pages) |
| CPU time per page | about 60 ms |

The model never saw a photograph, and on photos (a face, a cat, a cup of coffee) it
can take most of the picture for a signature. So a box is kept only where it looks
like ink on paper: a light median (140 or more of 255), at least 45% of the box
close to that median, and at most 45% of it dark ink. Every synthetic signature
passes; none of the photos tried do. The cost is that signatures on dark paper or in
very dim photos can be missed. A v2 trained with photographs as negatives would
not need this as much.

## Installing it

`unleak models --signatures` downloads and verifies it; the container image
includes it. Jobs never download it: without it, every result that could contain
a signature says *signatures not checked*.

- **Your own model:** set `UNLEAK_SIGNATURE_MODEL` to an ONNX file (a one-class
  Ultralytics detector exported at 640, with or without NMS built in). It is
  passed into the sandbox like the other model settings.

To publish a newer model, attach it to a GitHub release, then pin its URL and the
SHA-256 the notebook printed in `src/unleak/formats/image/signature.py`.
