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


def stopncii_guidance(case: Case) -> str:
    return f"""Stopping intimate images from spreading (as of {AS_OF})

1. If you are in danger now, call 112. For cybercrime help in India, call 1930 or report at
   cybercrime.gov.in ("Report Women/Child Related Crime" has an anonymous option).
2. StopNCII.org (adults: you must be 18 or over in the image, and the person in it):
   - Open StopNCII.org on the device that holds the image and create a case.
   - Your device computes a hash (a digital fingerprint). The image itself never leaves your device;
     only the hash is shared with partner platforms, which can then block matching uploads.
   - Keep your case number to check its status or withdraw it later.
3. If the person in the image was under 18 when it was taken, use Take It Down
   (takeitdown.ncmec.org) instead, even if they are an adult now.
4. Send the platform grievance (the template in this report) for each place the image appears.
   Under the IT Rules, platforms must act on such complaints within 2 hours.
5. Keep this evidence report and the receipt. Do not forward the image itself to anyone except the
   police or a platform's official reporting channel.
"""
