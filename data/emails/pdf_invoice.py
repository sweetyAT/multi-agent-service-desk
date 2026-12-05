"""Tiny stdlib-only PDF writer for fictional VoltMarkt invoices.

Produces a one-page A4 PDF with the standard Helvetica font (WinAnsiEncoding,
so German umlauts work). Text is real text, so pypdf / Docling can extract it.
No timestamps or random IDs are written, so the bytes are reproducible.
"""

from __future__ import annotations


def _esc(s: str) -> bytes:
    b = s.encode("cp1252")
    return b.replace(b"\\", b"\\\\").replace(b"(", b"\\(").replace(b")", b"\\)")


def make_pdf(lines: list[tuple[float, float, int, str, bool]]) -> bytes:
    """lines: (x, y, font_size, text, bold) in points, origin bottom-left."""
    content = []
    for x, y, size, text, bold in lines:
        font = b"/F2" if bold else b"/F1"
        content.append(b"BT " + font + b" %d Tf %.1f %.1f Td (" % (size, x, y) + _esc(text) + b") Tj ET")
    stream = b"\n".join(content)

    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] "
        b"/Resources << /Font << /F1 4 0 R /F2 5 0 R >> >> /Contents 6 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>",
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
        b"<< /Producer (VoltMarkt mock invoice generator) >>",
    ]
    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for i, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    for off in offsets:
        out += b"%010d 00000 n \n" % off
    out += b"trailer\n<< /Size %d /Root 1 0 R /Info 7 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)
    return bytes(out)


def eur(cents: int) -> str:
    s = f"{cents / 100:,.2f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".") + " €"


def de_date(iso_date: str) -> str:
    y, m, d = iso_date[:10].split("-")
    return f"{d}.{m}.{y}"


def render_invoice(inv: dict) -> bytes:
    """inv keys: invoice_number, issue_date, due_date, order_id, customer_id, name, street,
    postal_code, city, payment_label, lines [(name, qty, unit_cents)], shipping_cents, total_cents."""
    L = []
    y = 790
    L.append((50, y, 18, "VoltMarkt GmbH", True))
    L.append((50, y - 16, 9, "Beispielallee 1 · 04109 Leipzig · service@voltmarkt.example (fiktives Unternehmen)", False))
    y -= 70
    for t in (inv["name"], inv["street"], f"{inv['postal_code']} {inv['city']}"):
        L.append((50, y, 11, t, False))
        y -= 14
    y -= 30
    L.append((50, y, 16, "Rechnung", True))
    y -= 24
    meta = [
        ("Rechnungsnummer:", inv["invoice_number"]),
        ("Rechnungsdatum:", de_date(inv["issue_date"])),
        ("Bestellnummer:", str(inv["order_id"])),
        ("Kundennummer:", inv["customer_id"]),
        ("Zahlungsart:", inv["payment_label"]),
    ]
    if inv.get("due_date"):
        meta.append(("Zahlbar bis:", de_date(inv["due_date"])))
    for k, v in meta:
        L.append((50, y, 10, k, False))
        L.append((170, y, 10, v, False))
        y -= 14
    y -= 20
    for x, h in ((50, "Pos."), (85, "Artikel"), (360, "Menge"), (410, "Einzelpreis"), (495, "Gesamt")):
        L.append((x, y, 10, h, True))
    y -= 16
    subtotal = 0
    for i, (name, qty, unit) in enumerate(inv["lines"], start=1):
        line_total = qty * unit
        subtotal += line_total
        L.append((50, y, 10, str(i), False))
        L.append((85, y, 10, name[:48], False))
        L.append((370, y, 10, str(qty), False))
        L.append((410, y, 10, eur(unit), False))
        L.append((495, y, 10, eur(line_total), False))
        y -= 14
    y -= 14
    total = inv["total_cents"]
    net = int(round(total / 1.19))
    rows = [
        ("Zwischensumme", eur(subtotal), False),
        ("Versand", eur(inv["shipping_cents"]), False),
        ("Gesamtbetrag (brutto)", eur(total), True),
        ("Nettobetrag", eur(net), False),
        ("enthaltene MwSt. 19 %", eur(total - net), False),
    ]
    for k, v, bold in rows:
        L.append((330, y, 10, k, bold))
        L.append((495, y, 10, v, bold))
        y -= 14
    y -= 30
    L.append((50, y, 9, "Alle Preise inkl. 19 % MwSt. Vielen Dank für Ihren Einkauf bei VoltMarkt.", False))
    return make_pdf(L)
