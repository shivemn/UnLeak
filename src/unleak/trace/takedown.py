"""Takedown templates for India: a platform grievance under the IT Rules, and
StopNCII guidance. Facts as of December 2026; not legal advice.

Sources checked:
- IT (Intermediary Guidelines and Digital Media Ethics Code) Rules, 2021, rule 3(2),
  as amended by the IT Amendment Rules 2026 (notified 10 February 2026, in force
  20 February 2026): content exposing a person's private area, nudity, sexual acts,
  or impersonation including artificially morphed images must be removed within
  2 hours of a complaint (previously 24); grievances are acknowledged within 24
  hours and resolved within 7 days (previously 15).
- StopNCII.org: for adults (18+ at the time the image was taken); hashes are made
  on the person's own device and only the hash is shared with partner platforms.
  Photos are matched by a perceptual hash (PDQ), so lightly changed copies still
  match; videos are matched by an exact file hash (MD5), so only that very file does.
  It has no API for others to submit to: the person makes the case themselves.
  Images of anyone under 18 go to Take It Down (NCMEC) instead.
- National Cyber Crime Reporting Portal (cybercrime.gov.in), helpline 1930, with
  an anonymous option for crimes against women and children.
"""

from __future__ import annotations

from dataclasses import dataclass

AS_OF = "December 2026"


@dataclass
class Case:
    platform: str = "[platform name]"
    content_url: str = "[link to the post or account]"
    complainant: str = "[your name, or the person you act for]"
    contact: str = "[email or phone for replies]"
    intimate: bool = False  # nudity, sexual content, or a morphed/impersonating image
    mark_id: str | None = None
    recipient: str | None = None
    purpose: str | None = None
    issued_at: str | None = None
    suspect_sha256: str | None = None
    suspect_kind: str | None = None  # "image", "video" or another kind, for StopNCII's advice


# What Unleak's own changes do to a photo's StopNCII fingerprint (PDQ, 256 bits; platforms
# treat a difference of up to 31 bits as the same photo). Each Trace mark is random, so the
# change varies: over 640 marked copies of four test photos (also after JPEG recompression at
# quality 75) it was 0 to 2 bits, and up to 4 on one CI runner with another numpy. The
# guidance says "under 8", with room to spare; tests/test_stopncii.py holds Trace to it.
PDQ_BITS_TYPICAL = 2
PDQ_BITS_LIMIT = 8
PDQ_MATCH_THRESHOLD = 31

LINKS = {
    "stopncii": "https://stopncii.org",
    "take_it_down": "https://takeitdown.ncmec.org",
    "cybercrime": "https://cybercrime.gov.in",
}


def grievance(case: Case) -> str:
    """Complaint to a platform's Grievance Officer under rule 3(2) of the IT Rules, 2021."""
    if case.intimate:
        ground = (
            "This content exposes my private area / shows me in nudity or a sexual act, or is an "
            "impersonation in electronic form, including an artificially morphed image. Under rule "
            "3(2)(b) of the IT Rules, 2021 (as amended in 2026), please remove or disable access to it "
            "within 2 hours of receiving this complaint, including any copies on your platform."
        )
    else:
        ground = (
            "This content shares my personal documents / personal information without my consent. "
            "Please treat this as a grievance under rule 3(2)(a) of the IT Rules, 2021: acknowledge it "
            "within 24 hours, and remove or disable access to the content."
        )
    trace = ""
    if case.mark_id:
        trace = (
            f"\nEvidence of origin: the file carries an invisible Unleak mark (ID {case.mark_id}). "
            f"My signed receipt shows this copy was issued on {case.issued_at or '[date]'}"
            f"{' to ' + case.recipient if case.recipient else ''}"
            f"{' for ' + case.purpose if case.purpose else ''}, and was not authorised for further "
            f"sharing. The attached evidence report contains the file hash "
            f"({case.suspect_sha256 or '[SHA-256]'}), the decoded mark and the signed receipt; it can be "
            f"verified independently.\n"
        )
    return f"""To: The Grievance Officer, {case.platform}
Subject: Complaint under rule 3(2) of the IT Rules, 2021: removal of content about me

Content: {case.content_url}
Complainant: {case.complainant}
Contact: {case.contact}

{ground}
{trace}
I confirm that the information in this complaint is true. Please preserve the content and related
account information as evidence, and confirm the action taken.

If this complaint is not resolved, I may appeal to the Grievance Appellate Committee and report the
matter at cybercrime.gov.in.

{case.complainant}
"""


def which_copy(kind: str | None) -> str:
    """Which copy to make the StopNCII case from: it depends on how StopNCII matches."""
    if kind == "video":
        return ("StopNCII matches videos only file-for-file. Make the case from the exact copy that is "
                "circulating (save it from the post if you can), and from each copy you sent, if you "
                "still have them. A trimmed or re-encoded copy needs a case of its own.")
    if kind == "image":
        return ("StopNCII matches photos by how they look, so a case made from your original also "
                "catches the copies you sent and recompressed reposts. Copies marked by Unleak's Trace "
                f"or protected by its Shield still match: they change the fingerprint by a few bits (usually "
                f"0 to {PDQ_BITS_TYPICAL}, and under {PDQ_BITS_LIMIT} of 256 in Unleak's tests), and platforms "
                f"count up to {PDQ_MATCH_THRESHOLD} as the same photo. A cropped or edited copy may need a case "
                "of its own.")
    return ("StopNCII takes photos and videos. For a photo, your original is enough; for a video, use the "
            "exact copy that is circulating.")


def steps(case: Case, in_report: bool = True) -> list[str]:
    """The guidance as separate steps: in the evidence report, or on its own (the API, bots)."""
    report = [
        "Send the platform grievance (the template in this report) for each place the image appears. "
        "Under the IT Rules, platforms must act on such complaints within 2 hours.",
        "Keep this evidence report and the receipt. Do not forward the image itself to anyone except the "
        "police or a platform's official reporting channel.",
    ] if in_report else [
        "Report each post to the platform, or write to its Grievance Officer: under the IT Rules, "
        "platforms must remove such content within 2 hours of a complaint. If you shared the file through "
        "Unleak's Trace, its evidence report includes a ready-made complaint.",
        "Do not forward the image itself to anyone except the police or a platform's official reporting "
        "channel.",
    ]
    return [
        "If you are in danger now, call 112. For cybercrime help in India, call 1930 or report at "
        "cybercrime.gov.in (\"Report Women/Child Related Crime\" has an anonymous option).",
        "StopNCII.org, if you are 18 or over in the image and are the person in it: open StopNCII.org on "
        "the device that holds the image and create a case. Your device computes a fingerprint (a hash); "
        "the image never leaves your device, and only the hash goes to partner platforms, which then "
        "block matching uploads. Keep your case number to check its status or withdraw it later.",
        which_copy(case.suspect_kind),
        "If the person in the image was under 18 when it was taken, use Take It Down "
        "(takeitdown.ncmec.org) instead, even if they are an adult now.",
        *report,
    ]


def stopncii_guidance(case: Case, in_report: bool = True) -> str:
    import textwrap

    lines = [f"Stopping intimate images from spreading (as of {AS_OF})", ""]
    for n, step in enumerate(steps(case, in_report), 1):
        lines += textwrap.wrap(step, 96, initial_indent=f"{n}. ", subsequent_indent="   ")
    return "\n".join(lines) + "\n"
