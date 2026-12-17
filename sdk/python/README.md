# unleak-client

A small Python client for an [Unleak](https://github.com/shivemn/UnLeak) server. It needs
only `httpx`, so it suits apps, scripts and serverless functions that send files to an
Unleak server rather than run Unleak themselves.

```python
from unleak_client import Unleak

unleak = Unleak("https://unleak.example.org")

copy = unleak.redact("lease.pdf")                 # a path, bytes or an open file
copy.save("lease.redacted.pdf")
print(copy.removed, "items removed")

report = unleak.check("from-the-bank.pdf")        # what it gives away; values masked
if not report.clean:
    for f in report.findings:
        print(f.where, f.detail, f.preview)

print(unleak.redact_text("Call me on +91 98765 43210"))   # "Call me on [redacted]"

marked = unleak.trace_mark("photo.jpg", recipient="HDFC Bank", purpose="Home loan KYC")
marked.save("photo.hdfc.jpg")
marked.save_receipt("photo.hdfc.receipt.json")    # keep it: it is the only link to the recipient
```

Documents and photos come back at once. Video, audio, long scans and name search go through
a job, which the client polls until it is ready; pass `on_progress` to follow it. `AsyncUnleak`
has the same methods, as coroutines.

Errors are `UnleakError`, with `status` and `detail`. Its subclasses are `Unsupported` (a kind
of file Unleak does not take), `TooLarge`, `RateLimited` (with `retry_after`), `JobFailed`,
`TimedOut` and `Unreachable`.
