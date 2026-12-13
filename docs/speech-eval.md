# Testing speech redaction with real voices

Unleak's speech tests use a synthetic voice. Real people sound different (accents,
speed, background noise, cheap microphones, phone calls), and the only way to
know how well Unleak copes is to try it on real recordings. This page explains how
to collect a small set safely and measure it.

## Ground rules

* **Consent.** Only record people who agree to it, for this purpose.
* **Invented numbers only.** Everyone reads the script below. Nobody reads out
  their own Aadhaar, phone number or any real identifier.
* **Keep the files private** and delete them when you are done.

## The reading script

Each person records the four lines, one file per line or one file for all. Read
naturally: the way you would on a phone call, not slowly and carefully.

1. "My Aadhaar number is two three four five, six seven eight nine, zero one two four."
2. "You can call me on nine eight seven six five, four three two one zero. The OTP is four eight two nine one three."
3. "My PAN is A B C P E one two three four F, and my email is rahul dot sharma at the rate example dot com."
4. "Send the money to my UPI, rahul dot s at okaxis. My vehicle number is M H one two A B one two three four."

The values, for `truth.json`: `2345 6789 0124`, `98765 43210`, `482913`,
`ABCPE1234F`, `rahul.sharma@example.com`, `rahul.s@okaxis`, `MH12AB1234`.

## What to vary

A useful set is 5 to 10 people, each recording in two or three of these ways:

* a WhatsApp or Telegram voice note,
* the phone's recorder app in a quiet room,
* the same with a fan, traffic or a television in the background,
* a phone call recorded on the other end (phone-line quality),
* in the language mix people actually use (for example, numbers read in English
  inside a Hindi or Marathi sentence).

## Measuring

Put the files in one folder with a `truth.json` that lists, for each file, the
values read out in it:

```json
{
  "asha_note.m4a": ["2345 6789 0124", "98765 43210", "482913"],
  "ravi_kitchen.wav": ["ABCPE1234F", "rahul.sharma@example.com", "rahul.s@okaxis", "MH12AB1234"]
}
```

Then:

```bash
unleak models --speech                       # once
python scripts/speech_eval.py recordings/ --out results.json
```

For every value it prints whether Unleak found it and whether it can still be heard
after redaction (the redacted file is transcribed again), then the totals. "Gone"
is what matters; "found" can miss a value that was misheard yet still covered.
`--names` also checks names, if the name model (`unleak[ner]`) is installed.

Share `results.json` (it holds only the invented values and file names), not the
recordings.
