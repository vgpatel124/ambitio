"""Generate the two synthetic legal sample PDFs with reportlab.

These stand in for the "messy legal PDFs" the pipeline ingests. They are written
with a real text layer (so PyMuPDF handles them directly) and deliberately packed
with the structured signals the extractor looks for: named parties with roles,
several dates, monetary amounts, a case/reference number, and explicit claims.

Run directly to (re)create the PDFs:

    python samples/generate_samples.py

This script is intentionally self-contained — it depends only on reportlab, so it
can be run without configuring the rest of the application.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Tuple

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger("generate_samples")

OUTPUT_DIR = Path(__file__).resolve().parent

# A document is a list of (style_name, text) blocks. Keeping content as data lets
# a single renderer build any document and keeps these functions short.
Block = Tuple[str, str]

CONTRACT_DISPUTE: List[Block] = [
    ("title", "IN THE HIGH COURT OF JUDICATURE AT BOMBAY"),
    ("title", "ORDINARY ORIGINAL CIVIL JURISDICTION"),
    ("heading", "COMMERCIAL SUIT NO. CS(COMM) 482 OF 2024"),
    ("body", "<b>Apex Infra Constructions Pvt. Ltd.</b>, a company incorporated under "
             "the Companies Act, having its registered office at 14 Marine Lines, "
             "Mumbai 400020 ... <b>Plaintiff</b>"),
    ("body", "<i>versus</i>"),
    ("body", "<b>Skyline Developers LLP</b>, a limited liability partnership having "
             "its principal place of business at Plot 9, Hiranandani Estate, Thane "
             "400607 ... <b>Defendant</b>"),
    ("heading", "STATEMENT OF CLAIM"),
    ("body", "1. The Plaintiff and the Defendant entered into a Construction "
             "Agreement dated 12 March 2022 for the construction of a residential "
             "tower at Powai, Mumbai, for a total contract value of Rs. 2,45,00,000/- "
             "(Rupees Two Crore Forty-Five Lakh only)."),
    ("body", "2. Under the said Agreement, the Defendant was obligated to release "
             "payment in four milestones. The Plaintiff completed Milestones I to III "
             "on or before 30 June 2023, raising tax invoice no. AIC/2023/0457."),
    ("body", "3. The Defendant failed and neglected to pay the third milestone amount "
             "of Rs. 78,50,000/- (Rupees Seventy-Eight Lakh Fifty Thousand only) "
             "despite the Plaintiff's reminder dated 15 August 2023."),
    ("body", "4. The Plaintiff issued a statutory demand notice dated 02 September "
             "2023 calling upon the Defendant to clear the outstanding dues together "
             "with interest at 18% per annum. The Defendant did not respond."),
    ("body", "5. By reason of the Defendant's breach, the Plaintiff has suffered loss "
             "and is further entitled to liquidated damages of Rs. 5,00,000/- as "
             "stipulated under Clause 11.3 of the Agreement."),
    ("heading", "RELIEFS SOUGHT"),
    ("body", "(a) A decree directing the Defendant to pay Rs. 78,50,000/- with "
             "interest; (b) liquidated damages of Rs. 5,00,000/-; (c) costs of the "
             "suit; and (d) such further relief as this Hon'ble Court deems fit."),
    ("body", "Place: Mumbai &nbsp;&nbsp;&nbsp; Dated: 21 October 2024"),
    ("body", "Advocate for the Plaintiff"),
]

PROPERTY_NOTICE: List[Block] = [
    ("title", "LEGAL NOTICE"),
    ("body", "(Under Section 106 of the Transfer of Property Act, 1882)"),
    ("heading", "Reference No. LN/RK/2024/118 &nbsp;&nbsp; Dated: 10 January 2024"),
    ("body", "<b>From:</b> Mr. Rajesh Kumar Menon, residing at Flat 7B, Sea Pearl "
             "Apartments, Carter Road, Bandra (West), Mumbai 400050 (the 'Landlord')."),
    ("body", "<b>To:</b> M/s Greenfield Retail Ventures, through its proprietor, "
             "occupying Shop No. 14, Linking Road, Bandra (West), Mumbai 400050 "
             "(the 'Tenant')."),
    ("heading", "RE: TERMINATION OF TENANCY AND DEMAND FOR ARREARS"),
    ("body", "1. My client let out the commercial premises bearing Shop No. 14, "
             "Linking Road, Bandra (West), to you under a registered Leave and Licence "
             "Agreement dated 01 April 2021 at a monthly rent of Rs. 1,20,000/- "
             "(Rupees One Lakh Twenty Thousand only), payable by the 5th of each "
             "month."),
    ("body", "2. You have defaulted in payment of rent for the period August 2023 to "
             "January 2024, resulting in arrears of Rs. 7,20,000/- (Rupees Seven Lakh "
             "Twenty Thousand only), despite repeated oral reminders."),
    ("body", "3. You have further sub-let a portion of the premises without written "
             "consent, in breach of Clause 8 of the said Agreement."),
    ("body", "4. By this notice, my client hereby terminates your tenancy with effect "
             "from 28 February 2024 and calls upon you to (i) clear the entire arrears "
             "of Rs. 7,20,000/- with interest at 12% per annum, and (ii) hand over "
             "vacant and peaceful possession of the premises on or before 28 February "
             "2024."),
    ("body", "5. Take notice that on your failure to comply, my client shall be "
             "constrained to initiate eviction proceedings for recovery of possession "
             "and arrears, entirely at your risk as to costs and consequences."),
    ("body", "Yours faithfully,"),
    ("body", "Adv. S. Iyer, Counsel for Mr. Rajesh Kumar Menon"),
]


def _build_styles() -> dict:
    """Return paragraph styles for titles, headings and body text."""
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("doc_title", parent=base["Title"], fontSize=13,
                                 spaceAfter=4, alignment=1),
        "heading": ParagraphStyle("doc_heading", parent=base["Heading2"], fontSize=11,
                                   spaceBefore=10, spaceAfter=6),
        "body": ParagraphStyle("doc_body", parent=base["BodyText"], fontSize=10.5,
                                leading=15, spaceAfter=8, alignment=4),
    }


def _render_pdf(path: Path, blocks: List[Block]) -> None:
    """Render a list of (style, text) blocks into a PDF at ``path``."""
    styles = _build_styles()
    doc = SimpleDocTemplate(
        str(path), pagesize=A4,
        topMargin=20 * mm, bottomMargin=20 * mm,
        leftMargin=22 * mm, rightMargin=22 * mm,
        title=path.stem,
    )
    flowables = []
    for style_name, text in blocks:
        flowables.append(Paragraph(text, styles[style_name]))
        flowables.append(Spacer(1, 2 * mm))
    doc.build(flowables)
    logger.info("Wrote %s (%d blocks)", path.name, len(blocks))


def main() -> None:
    """Generate both sample PDFs into the samples directory."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    _render_pdf(OUTPUT_DIR / "contract_dispute.pdf", CONTRACT_DISPUTE)
    _render_pdf(OUTPUT_DIR / "property_notice.pdf", PROPERTY_NOTICE)


if __name__ == "__main__":
    main()
