# Number plates

Unleak covers number plates in photos and videos with a solid fill, and Verify looks
for them again afterwards. Three things find them:

1. **The open plate model** (open-image-models, YOLOv9 tiny), trained on real plates
   from elsewhere.
2. **Unleak's own plate model**, trained only on synthetic Indian plates, which runs
   beside it once published: a plate either model finds is redacted, and boxes they
   share become one.
3. **OCR**, which reads text in the picture and finds registrations by their format
   (`MH 12 AB 1234`, Delhi's `DL 3C AB 1234`, the BH series `22 BH 1234 AA`). A
   two-line plate, "MH 12" over "AB 1234", is read as one registration: OCR returns
   two rows, and a short row is read together with the one just below it.

## How well

`scripts/plate_eval.py` draws street scenes with one plate each, in every style and
layout, and counts a plate as found when the boxes cover at least 70% of it, which
is what redaction needs. On 400 such scenes (40 per style and layout, seed 0):

| | open model alone | open model and OCR |
| --- | --- | --- |
| all plates | 34% | 56% |
| one-line plates | 36% | 75% |
| two-line plates | 33% | 37% |
| green electric-vehicle plates | 18% | 48% |
| plates under 6% of the picture's width | 16% | 16% |
| plates over 15% of the picture's width | 40% | 77% |
| false alarms on 40 scenes without a plate | 0 | 0 |

The open model misses most green plates and many two-line and distant ones: Indian
styles it was not trained on. OCR closes much of the gap for one-line plates it can
read, but not for two-line or distant ones. Synthetic scenes are simpler than real
streets and the numbers are only a guide, but those gaps are the reason for a model of
Unleak's own.

```bash
python scripts/plate_eval.py --detector current    # the open model alone
python scripts/plate_eval.py --detector pipeline   # everything a photo goes through
python scripts/plate_eval.py --detector own        # Unleak's model, once installed
```

## Unleak's own model

A one-class YOLO11n detector (Ultralytics, AGPL-3.0) at 960 pixels, so that distant
plates stay large enough to see, run on the CPU with ONNX Runtime. It is trained only
on scenes drawn by `unleak.training.plates`:

- registrations in Indian formats: a state code, a district (Delhi's with a letter),
  a series of one to three letters and four digits, or the BH series;
- styles: private (white), commercial (yellow), electric (green, with white or yellow
  text), rental (black, yellow text), and the high-security plate's blue IND strip
  and chakra on any of them; one line (cars) or two (two-wheelers, some rear plates);
- each on a car's bumper or a two-wheeler's tail in a street, turned to an angle, from
  3% to 45% of the picture's width, with dirt and wear;
- things that are not plates, never labelled: shop boards, signs with phone numbers;
- then photographed: uneven light, dusk, blur, noise and JPEG.

No real vehicle's plate is used to train or test it.

### Training and publishing it

`notebooks/plate_train_kaggle.ipynb` does everything on a free Kaggle GPU (about 2
hours on a T4): it draws about 11,000 scenes, trains, exports to ONNX, and tests the
exported file through Unleak's own detector code on freshly drawn scenes, style by
style, for Unleak's model, the open one, and both together, with false alarms on
scenes without a plate. It saves `plate_model.zip`.

Attach `unleak-plates-v1.onnx` to a GitHub release tagged `plates-v1`, and pin its
SHA-256 in `unleak/formats/image/plate_model.py`. Until then only the open model and
OCR run. `unleak models --plates` fetches the published model, and an operator can
point `UNLEAK_PLATE_MODEL` at a model file of their own.
