"""
pdf_reader.py - Trinh doc va trich xuat van ban theo tung trang tu tep PDF du lieu y khoa.

Uu tien dung thu vien ben thu ba (`pypdf` / `pymupdf`) neu da cai dat;
tu dong chuyen sang bo giai ma PDF Thuan Python (FlateDecode + ToUnicode CMap + Identity-H)
de dam bao chay doc lap khong can cai them goi ngoai.
"""

from __future__ import annotations

import os
import re
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class PDFPageText:
    page_num: int
    text: str
    extractor_backend: str


def _unescape_pdf_literal(raw_inner: bytes) -> bytes:
    """Giai ma chuoi ky tu PDF trong ngoac don (...) theo dac ta PDF 1.4+."""
    out = bytearray()
    i = 0
    n = len(raw_inner)
    esc_map = {
        ord("n"): 10,
        ord("r"): 13,
        ord("t"): 9,
        ord("b"): 8,
        ord("f"): 12,
        ord("("): 40,
        ord(")"): 41,
        ord("\\"): 92,
    }
    while i < n:
        ch = raw_inner[i]
        if ch == 92 and i + 1 < n:  # backslash '\'
            nx = raw_inner[i + 1]
            if 48 <= nx <= 55:  # octal \ddd
                j = i + 1
                oct_digits = []
                while j < n and len(oct_digits) < 3 and 48 <= raw_inner[j] <= 55:
                    oct_digits.append(chr(raw_inner[j]))
                    j += 1
                out.append(int("".join(oct_digits), 8) & 0xFF)
                i = j
            elif nx == 13 and i + 2 < n and raw_inner[i + 2] == 10:
                i += 3
            elif nx in (10, 13):
                i += 2
            elif nx in esc_map:
                out.append(esc_map[nx])
                i += 2
            else:
                out.append(nx)
                i += 2
        else:
            out.append(ch)
            i += 1
    return bytes(out)


def _decode_pdf_stream(obj_body: bytes) -> bytes:
    """Trich xuat va giai nen luong stream (FlateDecode neu co)."""
    m = re.search(rb"stream\r?\n(.*?)\r?\nendstream", obj_body, re.S)
    if not m:
        m = re.search(rb"stream\r?\n(.*?)endstream", obj_body, re.S)
    if not m:
        return b""
    payload = m.group(1)
    if b"/FlateDecode" in obj_body:
        try:
            return zlib.decompress(payload)
        except Exception:
            try:
                return zlib.decompress(payload.rstrip(b"\r\n"))
            except Exception:
                return payload
    return payload


def _parse_tounicode_cmap(cmap_bytes: bytes) -> Dict[int, str]:
    """Phan tich bang ToUnicode CMap (beginbfchar / beginbfrange)."""
    txt = cmap_bytes.decode("latin-1", errors="replace")
    mapping: Dict[int, str] = {}

    for block in re.findall(r"beginbfchar(.*?)endbfchar", txt, re.S):
        for src_hex, dst_hex in re.findall(r"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>", block):
            try:
                mapping[int(src_hex, 16)] = bytes.fromhex(dst_hex).decode("utf-16-be", errors="replace")
            except Exception:
                pass

    for block in re.findall(r"beginbfrange(.*?)endbfrange", txt, re.S):
        for line in block.strip().splitlines():
            line = line.strip()
            if not line:
                continue
            m_arr = re.match(r"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>\s*\[(.*?)\]", line)
            if m_arr:
                start_code = int(m_arr.group(1), 16)
                dst_hexes = re.findall(r"<([0-9A-Fa-f]+)>", m_arr.group(3))
                for idx, h in enumerate(dst_hexes):
                    try:
                        mapping[start_code + idx] = bytes.fromhex(h).decode("utf-16-be", errors="replace")
                    except Exception:
                        pass
                continue
            m_rng = re.match(r"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>", line)
            if m_rng:
                start_code = int(m_rng.group(1), 16)
                end_code = int(m_rng.group(2), 16)
                dst_base = int(m_rng.group(3), 16)
                for code in range(start_code, end_code + 1):
                    mapping[code] = chr(dst_base + (code - start_code))
    return mapping


def _extract_tokens_from_literal(raw_bytes: bytes, cmap: Dict[int, str], is_identity_h: bool) -> str:
    """Chuyen byte string thanh Unicode su dung ToUnicode CMap hoac Identity-H."""
    chars: List[str] = []
    if is_identity_h or (len(raw_bytes) >= 2 and len(raw_bytes) % 2 == 0 and any(raw_bytes[i] == 0 for i in range(0, len(raw_bytes), 2))):
        for j in range(0, len(raw_bytes) - 1, 2):
            cid = (raw_bytes[j] << 8) | raw_bytes[j + 1]
            if cid in cmap:
                chars.append(cmap[cid])
            elif 32 <= cid < 0xD800:
                chars.append(chr(cid))
    else:
        for b in raw_bytes:
            if b in cmap:
                chars.append(cmap[b])
            elif 32 <= b <= 126 or b >= 160:
                chars.append(chr(b))
    return "".join(chars)


def _extract_pdf_pure_python(pdf_path: Path) -> List[PDFPageText]:
    """Trinh trich xuat PDF thuan Python theo tung trang."""
    raw = pdf_path.read_bytes()
    objs: Dict[int, bytes] = {}
    for m in re.finditer(rb"(\d+)\s+\d+\s+obj\b(.*?)\bendobj", raw, re.S):
        objs[int(m.group(1))] = m.group(2)

    # Thu tu trang: tim /Pages /Kids neu co, neu khong xep theo Page obj id
    ordered_page_ids: List[int] = []
    for oid, ob in objs.items():
        if re.search(rb"/Type\s*/Pages\b", ob) and b"/Kids" in ob:
            km = re.search(rb"/Kids\s*\[(.*?)\]", ob, re.S)
            if km:
                for kid in re.findall(rb"(\d+)\s+\d+\s+R", km.group(1)):
                    kod = int(kid)
                    if kod in objs and re.search(rb"/Type\s*/Page\b", objs[kod]) and not re.search(rb"/Type\s*/Pages\b", objs[kod]):
                        ordered_page_ids.append(kod)

    if not ordered_page_ids:
        ordered_page_ids = sorted(
            oid
            for oid, ob in objs.items()
            if re.search(rb"/Type\s*/Page\b", ob) and not re.search(rb"/Type\s*/Pages\b", ob)
        )

    pages_out: List[PDFPageText] = []
    for page_idx, poid in enumerate(ordered_page_ids, start=1):
        pobj = objs[poid]

        # Lay font dictionary cua trang
        fonts_meta: Dict[str, tuple[Dict[int, str], bool]] = {}
        font_src_bytes = pobj
        f_ref = re.search(rb"/Font\s+(\d+)\s+\d+\s+R", pobj)
        if f_ref and int(f_ref.group(1)) in objs:
            font_src_bytes = objs[int(f_ref.group(1))]
        else:
            res_ref = re.search(rb"/Resources\s+(\d+)\s+\d+\s+R", pobj)
            if res_ref and int(res_ref.group(1)) in objs:
                res_obj = objs[int(res_ref.group(1))]
                f_ref2 = re.search(rb"/Font\s+(\d+)\s+\d+\s+R", res_obj)
                font_src_bytes = objs[int(f_ref2.group(1))] if (f_ref2 and int(f_ref2.group(1)) in objs) else res_obj

        for fname, foid_b in re.findall(rb"/(F\d+)\s+(\d+)\s+\d+\s+R", font_src_bytes):
            foid = int(foid_b)
            fobj = objs.get(foid, b"")
            is_idh = b"/Identity-H" in fobj or b"/Type0" in fobj
            cmap: Dict[int, str] = {}
            tu_ref = re.search(rb"/ToUnicode\s+(\d+)\s+\d+\s+R", fobj)
            if tu_ref and int(tu_ref.group(1)) in objs:
                cmap = _parse_tounicode_cmap(_decode_pdf_stream(objs[int(tu_ref.group(1))]))
            fonts_meta[fname.decode("ascii")] = (cmap, is_idh)

        # Gop cac content stream cua trang
        content_chunks: List[bytes] = []
        cm_single = re.search(rb"/Contents\s+(\d+)\s+\d+\s+R", pobj)
        cm_arr = re.search(rb"/Contents\s*\[(.*?)\]", pobj, re.S)
        if cm_arr:
            for cid_b in re.findall(rb"(\d+)\s+\d+\s+R", cm_arr.group(1)):
                if int(cid_b) in objs:
                    content_chunks.append(_decode_pdf_stream(objs[int(cid_b)]))
        elif cm_single and int(cm_single.group(1)) in objs:
            content_chunks.append(_decode_pdf_stream(objs[int(cm_single.group(1))]))

        cstream = b"\n".join(content_chunks)

        # Parse BT..ET & operator /F1 Tf, Tj, TJ
        cur_font: Optional[str] = None
        lines_buf: List[str] = []
        token_pattern = re.compile(
            rb"/(F\d+)\s+[0-9.]+\s+Tf"
            rb"|\(((?:\\.|[^\\)])*)\)\s*Tj"
            rb"|\[(.*?)\]\s*TJ"
            rb"|\b(ET|T\*)\b",
            re.S,
        )
        for m in token_pattern.finditer(cstream):
            if m.group(1):
                cur_font = m.group(1).decode("ascii")
            elif m.group(4) in (b"ET", b"T*"):
                if lines_buf and lines_buf[-1] != "\n":
                    lines_buf.append("\n")
            elif m.group(2) is not None:
                cmap, is_idh = fonts_meta.get(cur_font or "", ({}, False))
                raw_lit = _unescape_pdf_literal(m.group(2))
                lines_buf.append(_extract_tokens_from_literal(raw_lit, cmap, is_idh))
            elif m.group(3) is not None:
                cmap, is_idh = fonts_meta.get(cur_font or "", ({}, False))
                for part in re.finditer(rb"\(((?:\\.|[^\\)])*)\)", m.group(3), re.S):
                    raw_lit = _unescape_pdf_literal(part.group(1))
                    lines_buf.append(_extract_tokens_from_literal(raw_lit, cmap, is_idh))

        cleaned_lines = []
        for ln in "".join(lines_buf).splitlines():
            ln_s = re.sub(r"\s+", " ", ln).strip()
            if ln_s:
                cleaned_lines.append(ln_s)
        pages_out.append(
            PDFPageText(
                page_num=page_idx,
                text="\n".join(cleaned_lines),
                extractor_backend="pure_python_cmap_parser",
            )
        )
    return pages_out


def extract_pdf_pages(pdf_path: str | Path) -> List[PDFPageText]:
    """Doc va trich xuat van ban theo tung trang tu tep PDF."""
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"Khong tim thay tep PDF du lieu: {path}")

    # Thu backend chuan neu moi truong co cai pypdf hoac PyMuPDF
    try:
        from pypdf import PdfReader  # type: ignore

        reader = PdfReader(str(path))
        pages = [
            PDFPageText(page_num=i, text=(p.extract_text() or "").strip(), extractor_backend="pypdf")
            for i, p in enumerate(reader.pages, start=1)
        ]
        if any(p.text for p in pages):
            return pages
    except Exception:
        pass

    try:
        import fitz  # type: ignore

        doc = fitz.open(str(path))
        pages = [
            PDFPageText(page_num=i, text=page.get_text("text").strip(), extractor_backend="pymupdf")
            for i, page in enumerate(doc, start=1)
        ]
        if any(p.text for p in pages):
            return pages
    except Exception:
        pass

    return _extract_pdf_pure_python(path)


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        pages = extract_pdf_pages(sys.argv[1])
        print(f"Extracted {len(pages)} pages (backend={pages[0].extractor_backend if pages else 'none'})")
        for p in pages:
            print(f"\n=== PAGE {p.page_num} ({len(p.text)} chars) ===")
            print(p.text[:500])
