"""
ingest_sources.py
-----------------
Ingests >= 3 verified Web links (data/web_sources.json, with optional --fetch-live HTTP crawling)
and 1 clinical PDF document (data/Tai_lieu_Lam_sang_Dai_thao_duong_BYT_5481_ADA.pdf via pdf_reader.py)
into traceable chunks (outputs/ingested_chunks.json) and generates a standard Neo4j 5 Cypher
script (kb_diabet.cypher) for the Knowledge Base `Kb_diabet`.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import unicodedata
from typing import Any, Dict, List, Optional, Tuple
import urllib.error
import urllib.request

from pdf_reader import extract_pdf_pages

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUTS_DIR = BASE_DIR / "outputs"
WEB_SNAPSHOTS_DIR = DATA_DIR / "web_snapshots"

WEB_SOURCES_JSON = DATA_DIR / "web_sources.json"
CLINICAL_PDF_PATH = DATA_DIR / "Tai_lieu_Lam_sang_Dai_thao_duong_BYT_5481_ADA.pdf"
CHUNKS_OUT_PATH = OUTPUTS_DIR / "ingested_chunks.json"
CYPHER_OUT_PATH = BASE_DIR / "kb_diabet.cypher"
GRAPH_JSON_PATH = OUTPUTS_DIR / "kb_diabet_graph.json"


class _ReadableHTMLTextParser(HTMLParser):
    """Lightweight HTML text extractor stripping script/style/nav clutter."""

    _SKIP_TAGS = {"script", "style", "noscript", "svg", "nav", "footer", "header"}

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._parts: List[str] = []

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        if tag.lower() in self._SKIP_TAGS:
            self._skip_depth += 1
        elif tag.lower() in {"p", "li", "h1", "h2", "h3", "h4", "br", "tr"}:
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            cleaned = re.sub(r"\s+", " ", data).strip()
            if cleaned:
                self._parts.append(cleaned + " ")

    def get_text(self) -> str:
        raw = "".join(self._parts)
        lines = [line.strip() for line in raw.splitlines() if len(line.strip()) >= 25]
        return "\n".join(lines[:45])


def normalize_vi(text: str) -> str:
    """Fold Vietnamese diacritics to lowercase ASCII for robust matching."""
    text = text.replace("đ", "d").replace("Đ", "D")
    decomposed = unicodedata.normalize("NFD", text)
    stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return re.sub(r"\s+", " ", stripped).strip().lower()


def cypher_escape(value: Any) -> str:
    """Safely quote Python primitives into Neo4j Cypher literal strings."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, list):
        inner = ", ".join(cypher_escape(v) for v in value)
        return f"[{inner}]"
    s = str(value).replace("\\", "\\\\").replace("'", "\\'").replace("\n", "\\n")
    return f"'{s}'"


# ==============================================================================
# CLINICAL KNOWLEDGE ONTOLOGY (46 ENTITIES ACROSS 8 TYPES + TYPED RELATIONS)
# Grounded directly in the 6 Web links + 5-page PDF (QĐ 5481/QĐ-BYT & ADA).
# ==============================================================================

ENTITY_DEFS: List[Dict[str, Any]] = [
    # Diseases (4)
    {
        "id": "DIS_T2D",
        "label": "Disease",
        "name": "Đái tháo đường típ 2",
        "summary": "Rối loạn chuyển hóa mạn tính đặc trưng bởi tăng đường huyết do kháng insulin và/hoặc giảm tiết insulin.",
        "keywords": ["đái tháo đường típ 2", "típ 2", "type 2", "t2d", "kháng insulin", "dai thao duong"],
        "sources": ["WEB_WHO_2024", "WEB_CDC_2025", "WEB_ADA_2025", "WEB_VINMEC_OVERVIEW", "PDF_P1"],
    },
    {
        "id": "DIS_PREDIAB",
        "label": "Disease",
        "name": "Tiền đái tháo đường (IFG / IGT)",
        "summary": "Giai đoạn trung gian khi FPG 100-125 mg/dL, OGTT 2h 140-199 mg/dL hoặc HbA1c 5.7-6.4%.",
        "keywords": ["tiền đái tháo đường", "prediabetes", "ifg", "igt", "rối loạn đường huyết lúc đói", "rối loạn dung nạp glucose"],
        "sources": ["WEB_CDC_2025", "WEB_ADA_2025", "PDF_P1"],
    },
    {
        "id": "DIS_T1D",
        "label": "Disease",
        "name": "Đái tháo đường típ 1",
        "summary": "Phá hủy tế bào beta tụy gây thiếu hụt insulin tuyệt đối, bắt buộc điều trị bằng insulin ngoại sinh.",
        "keywords": ["đái tháo đường típ 1", "type 1", "t1d", "típ 1"],
        "sources": ["WEB_WHO_2024", "WEB_ADA_2025", "PDF_P3"],
    },
    {
        "id": "DIS_GDM",
        "label": "Disease",
        "name": "Đái tháo đường thai kỳ",
        "summary": "Tăng đường huyết phát hiện lần đầu trong thai kỳ, cần theo dõi và ưu tiên kiểm soát bằng tiết thực/insulin.",
        "keywords": ["đái tháo đường thai kỳ", "thai kỳ", "mang thai", "gestational"],
        "sources": ["WEB_WHO_2024", "WEB_CDC_2025", "PDF_P3"],
    },
    # Biomarkers (7)
    {
        "id": "BIO_FPG",
        "label": "Biomarker",
        "name": "Glucose huyết tương lúc đói (FPG)",
        "summary": "Nhịn ăn >= 8 giờ: Bình thường < 100 mg/dL; Tiền ĐTĐ 100-125 mg/dL; Chẩn đoán ĐTĐ >= 126 mg/dL (>= 7.0 mmol/L); Mục tiêu điều trị 80-130 mg/dL.",
        "keywords": ["fpg", "lúc đói", "nhịn ăn", "126 mg/dl", "7.0 mmol/l", "80 - 130", "100 đến 125"],
        "sources": ["WEB_CDC_2025", "WEB_ADA_2025", "PDF_P1", "PDF_P2"],
    },
    {
        "id": "BIO_HBA1C",
        "label": "Biomarker",
        "name": "Chỉ số HbA1c",
        "summary": "Phản ánh đường huyết trung bình 2-3 tháng: Bình thường < 5.7%; Tiền ĐTĐ 5.7-6.4%; Chẩn đoán ĐTĐ >= 6.5%; Mục tiêu chung < 7.0% (< 6.5% chặt chẽ; 7.5-8.0% nới lỏng).",
        "keywords": ["hba1c", "a1c", "6.5%", "5.7%", "7.0%", "ngsp", "cá thể hóa"],
        "sources": ["WEB_CDC_2025", "WEB_ADA_2025", "WEB_VINMEC_REGIMEN", "PDF_P1", "PDF_P2"],
    },
    {
        "id": "BIO_OGTT",
        "label": "Biomarker",
        "name": "Nghiệm pháp dung nạp Glucose 2 giờ (OGTT 75g)",
        "summary": "Đo sau uống 75g glucose 2 giờ: Tiền ĐTĐ (IGT) 140-199 mg/dL; Chẩn đoán ĐTĐ >= 200 mg/dL (>= 11.1 mmol/L).",
        "keywords": ["ogtt", "75g", "dung nạp glucose", "sau ăn 2 giờ", "200 mg/dl", "140 đến 199"],
        "sources": ["WEB_CDC_2025", "WEB_ADA_2025", "PDF_P1"],
    },
    {
        "id": "BIO_RPG",
        "label": "Biomarker",
        "name": "Glucose huyết tương bất kỳ (Random PG)",
        "summary": "Đo bất kỳ thời điểm trong ngày: >= 200 mg/dL (11.1 mmol/L) kèm triệu chứng 4T giúp chẩn đoán xác định ngay.",
        "keywords": ["bất kỳ", "random", "triệu chứng kinh điển", "11.1 mmol/l"],
        "sources": ["WEB_CDC_2025", "WEB_ADA_2025", "PDF_P1"],
    },
    {
        "id": "BIO_EGFR",
        "label": "Biomarker",
        "name": "Độ lọc cầu thận ước tính (eGFR)",
        "summary": "Thước đo chức năng thận định hướng dùng thuốc: >= 60 dùng chuẩn; 45-59 theo dõi 3-6 tháng; 30-44 giảm 50% Metformin; < 30 chống chỉ định tuyệt đối Metformin.",
        "keywords": ["egfr", "lọc cầu thận", "chức năng thận", "mức lọc cầu thận", "ml/phút"],
        "sources": ["WEB_VINMEC_REGIMEN", "PDF_P3", "PDF_P5"],
    },
    {
        "id": "BIO_BMI_ASIA",
        "label": "Biomarker",
        "name": "Chỉ số khối cơ thể BMI chuẩn Châu Á",
        "summary": "Theo WHO WPRO / QĐ 5481: Bình thường 18.5-22.9 kg/m2; Thừa cân 23.0-24.9 kg/m2; Béo phì độ 1: 25.0-29.9; Béo phì độ 2: >= 30.0 kg/m2.",
        "keywords": ["bmi", "châu á", "thừa cân", "béo phì", "23.0", "25.0", "cân nặng"],
        "sources": ["WEB_WHO_2024", "WEB_CDC_2025", "PDF_P1"],
    },
    {
        "id": "BIO_UACR",
        "label": "Biomarker",
        "name": "Tỷ lệ Albumin/Creatinine niệu (uACR)",
        "summary": "Chỉ dấu phát hiện sớm bệnh thận đái tháo đường, khuyến cáo xét nghiệm tối thiểu 1 lần mỗi năm.",
        "keywords": ["uacr", "albumin/creatinine", "đạm niệu", "albumin niệu"],
        "sources": ["PDF_P5", "WEB_VINMEC_OVERVIEW"],
    },
    # Symptoms (5)
    {
        "id": "SYM_4T",
        "label": "Symptom",
        "name": "Hội chứng 4T (ăn nhiều, uống nhiều, tiểu nhiều, sụt cân)",
        "summary": "Bộ bốn triệu chứng kinh điển khi đường huyết tăng cao vượt ngưỡng tái hấp thu thận.",
        "keywords": ["ăn nhiều", "uống nhiều", "tiểu nhiều", "sụt cân", "khát nước", "4t"],
        "sources": ["WEB_WHO_2024", "WEB_VINMEC_OVERVIEW", "PDF_P1"],
    },
    {
        "id": "SYM_BLUR_FATIGUE",
        "label": "Symptom",
        "name": "Mệt mỏi kéo dài, nhìn mờ, chậm lành vết thương",
        "summary": "Triệu chứng mạn tính thường gặp ở người tăng đường huyết kéo dài chưa kiểm soát.",
        "keywords": ["mệt mỏi", "nhìn mờ", "vết thương lâu lành", "nhiễm trùng da"],
        "sources": ["WEB_WHO_2024", "WEB_VINMEC_OVERVIEW"],
    },
    {
        "id": "SYM_HYPO",
        "label": "Symptom",
        "name": "Run tay chân, vã mồ hôi lạnh, tim đập nhanh, đói cồn cào",
        "summary": "Dấu hiệu báo động hạ đường huyết (< 70 mg/dL), diễn tiến nặng có thể nhìn mờ, nói lắp, co giật hoặc hôn mê.",
        "keywords": ["run tay", "vã mồ hôi", "mồ hôi lạnh", "tim đập nhanh", "đói cồn cào", "chóng mặt", "lơ mơ", "hôn mê"],
        "sources": ["WEB_LONGCHAU_DRUGS", "PDF_P4"],
    },
    {
        "id": "SYM_DKA",
        "label": "Symptom",
        "name": "Buồn nôn, nôn mửa, đau bụng, thở Kussmaul, hơi thở mùi ceton",
        "summary": "Dấu hiệu cấp cứu điển hình của Nhiễm toan ceton do đái tháo đường (DKA).",
        "keywords": ["buồn nôn", "nôn mửa", "đau bụng", "táo chín", "mùi ceton", "kussmaul", "thở nhanh sâu"],
        "sources": ["WEB_VINMEC_REGIMEN", "PDF_P4"],
    },
    {
        "id": "SYM_ASYMPTOMATIC",
        "label": "Symptom",
        "name": "Diễn biến âm thầm không triệu chứng rõ",
        "summary": "Đái tháo đường típ 2 và tiền ĐTĐ thường không biểu hiện triệu chứng nhiều năm cho tới khi có biến chứng.",
        "keywords": ["âm thầm", "không triệu chứng", "không rõ rệt"],
        "sources": ["WEB_WHO_2024", "WEB_CDC_2025", "WEB_VINMEC_OVERVIEW"],
    },
    # RiskFactors (5)
    {
        "id": "RISK_AGE_45",
        "label": "RiskFactor",
        "name": "Tuổi >= 45 (hoặc >= 35 kèm yếu tố nguy cơ)",
        "summary": "Ngưỡng tuổi khuyến cáo tầm soát định kỳ đường huyết lúc đói và HbA1c.",
        "keywords": ["45 tuổi", "35 tuổi", "người cao tuổi", "tầm soát định kỳ"],
        "sources": ["WEB_CDC_2025", "PDF_P1"],
    },
    {
        "id": "RISK_OVERWEIGHT",
        "label": "RiskFactor",
        "name": "Thừa cân, béo phì & tích mỡ nội tạng",
        "summary": "Yếu tố nguy cơ hàng đầu gây đề kháng insulin và đái tháo đường típ 2.",
        "keywords": ["thừa cân", "béo phì", "béo bụng", "kháng insulin"],
        "sources": ["WEB_WHO_2024", "WEB_CDC_2025", "WEB_VINMEC_OVERVIEW", "PDF_P1"],
    },
    {
        "id": "RISK_SEDENTARY",
        "label": "RiskFactor",
        "name": "Lối sống ít vận động & ăn nhiều đường tinh luyện",
        "summary": "Thiếu hoạt động thể lực dưới 150 phút/tuần và tiêu thụ carbohydrate GI cao làm tăng nguy cơ ĐTĐ típ 2.",
        "keywords": ["ít vận động", "lối sống tĩnh tại", "gạo trắng", "đường đơn"],
        "sources": ["WEB_WHO_2024", "WEB_VINMEC_OVERVIEW", "PDF_P5"],
    },
    {
        "id": "RISK_FAMILY_HTN",
        "label": "RiskFactor",
        "name": "Tiền sử gia đình ĐTĐ, Tăng huyết áp hoặc Rối loạn lipid",
        "summary": "Yếu tố di truyền và hội chứng chuyển hóa làm cộng hưởng nguy cơ mắc bệnh và biến chứng tim mạch.",
        "keywords": ["gia đình", "tăng huyết áp", "rối loạn lipid", "huyết áp", "ldl"],
        "sources": ["WEB_CDC_2025", "WEB_VINMEC_OVERVIEW", "PDF_P1", "PDF_P2"],
    },
    {
        "id": "RISK_SKIP_MEAL",
        "label": "RiskFactor",
        "name": "Bỏ bữa, uống rượu lúc đói hoặc dùng quá liều Sulfonylurea/Insulin",
        "summary": "Nguyên nhân phổ biến gây tụt đường huyết cấp tính ở người đang điều trị thuốc hạ đường huyết.",
        "keywords": ["bỏ bữa", "uống rượu", "gắng sức quá mức", "cộng dồn liều", "quá liều"],
        "sources": ["WEB_LONGCHAU_DRUGS", "PDF_P3", "PDF_P4"],
    },
    # Complications (7)
    {
        "id": "CMP_RETINOPATHY",
        "label": "Complication",
        "name": "Bệnh võng mạc đái tháo đường (mù lòa)",
        "summary": "Biến chứng vi mạch ở đáy mắt, nguyên nhân hàng đầu gây giảm thị lực và mù lòa nếu không soi đáy mắt hàng năm.",
        "keywords": ["võng mạc", "mù lòa", "đáy mắt", "tổn thương mắt"],
        "sources": ["WEB_WHO_2024", "WEB_VINMEC_OVERVIEW", "PDF_P5"],
    },
    {
        "id": "CMP_NEPHROPATHY",
        "label": "Complication",
        "name": "Bệnh thận đái tháo đường / Suy thận mạn",
        "summary": "Tổn thương cầu thận gây tiểu đạm (uACR tăng) và giảm eGFR tiến triển đến suy thận giai đoạn cuối.",
        "keywords": ["bệnh thận", "suy thận", "lọc máu", "cầu thận"],
        "sources": ["WEB_WHO_2024", "WEB_VINMEC_OVERVIEW", "PDF_P3", "PDF_P5"],
    },
    {
        "id": "CMP_NEUROPATHY_FOOT",
        "label": "Complication",
        "name": "Bệnh thần kinh ngoại biên & Loét bàn chân",
        "summary": "Giảm cảm giác đầu chi làm người bệnh dễ chấn thương, nhiễm trùng và cắt cụt chi nếu không chăm sóc chân.",
        "keywords": ["thần kinh ngoại biên", "bàn chân", "loét chân", "cắt cụt chi", "monofilament"],
        "sources": ["WEB_WHO_2024", "WEB_VINMEC_OVERVIEW", "PDF_P5"],
    },
    {
        "id": "CMP_CVD",
        "label": "Complication",
        "name": "Bệnh tim mạch xơ vữa, Nhồi máu cơ tim & Đột quỵ",
        "summary": "Biến chứng mạch máu lớn gây tử vong hàng đầu ở người bệnh đái tháo đường.",
        "keywords": ["tim mạch", "nhồi máu cơ tim", "đột quỵ", "xơ vữa", "suy tim"],
        "sources": ["WEB_WHO_2024", "WEB_VINMEC_OVERVIEW", "PDF_P2", "PDF_P3"],
    },
    {
        "id": "CMP_LACTIC_ACID",
        "label": "Complication",
        "name": "Nhiễm toan lactic do tích tụ Metformin",
        "summary": "Biến chứng chuyển hóa hiếm gặp nhưng tỷ lệ tử vong cao khi dùng Metformin ở bệnh nhân eGFR < 30 mL/phút.",
        "keywords": ["toan lactic", "nhiễm toan lactic", "lactic acidosis"],
        "sources": ["WEB_VINMEC_REGIMEN", "PDF_P3"],
    },
    {
        "id": "CMP_HYPOGLYCEMIA",
        "label": "Complication",
        "name": "Hạ đường huyết (< 70 mg/dL; nặng < 54 mg/dL)",
        "summary": "Biến chứng cấp tính có thể gây tổn thương não, co giật, hôn mê nếu không xử trí kịp theo Quy tắc 15-15.",
        "keywords": ["hạ đường huyết", "tụt đường huyết", "hypoglycemia", "< 70 mg/dl", "< 54 mg/dl"],
        "sources": ["WEB_LONGCHAU_DRUGS", "WEB_VINMEC_REGIMEN", "PDF_P3", "PDF_P4"],
    },
    {
        "id": "CMP_DKA_HHS",
        "label": "Complication",
        "name": "Nhiễm toan Ceton (DKA) & Tăng áp lực thẩm thấu (HHS)",
        "summary": "Cấp cứu nội khoa tối khẩn; lưu ý euglycemic DKA hiếm gặp khi dùng SGLT2i lúc phẫu thuật hoặc nhịn đói kéo dài.",
        "keywords": ["nhiễm toan ceton", "dka", "hhs", "euglycemic dka", "áp lực thẩm thấu"],
        "sources": ["WEB_VINMEC_REGIMEN", "PDF_P3", "PDF_P4"],
    },
    # Drugs (7)
    {
        "id": "DRG_METFORMIN",
        "label": "Drug",
        "name": "Metformin",
        "summary": "Thuốc uống đầu tay giúp giảm tân tạo glucose tại gan, ít gây hạ đường huyết; uống sau ăn; CCĐ tuyệt đối khi eGFR < 30.",
        "keywords": ["metformin", "glucophage", "viên er", "phóng thích kéo dài"],
        "sources": ["WEB_WHO_2024", "WEB_VINMEC_REGIMEN", "PDF_P3"],
    },
    {
        "id": "DRG_SGLT2I",
        "label": "Drug",
        "name": "Nhóm ức chế SGLT2 (Empagliflozin, Dapagliflozin)",
        "summary": "Thải glucose qua thận, uống buổi sáng; bảo vệ tim mạch và làm chậm suy thận mạn; ngừng tạm khi phẫu thuật/mất nước.",
        "keywords": ["sglt2", "empagliflozin", "dapagliflozin", "jardiance", "forxiga"],
        "sources": ["WEB_VINMEC_REGIMEN", "PDF_P3", "PDF_P4"],
    },
    {
        "id": "DRG_SU",
        "label": "Drug",
        "name": "Nhóm Sulfonylurea (Gliclazide, Glimepiride)",
        "summary": "Kích thích tế bào beta tiết insulin; viên thường uống trước ăn 15-30 phút, dạng MR uống bữa sáng; nguy cơ hạ đường huyết.",
        "keywords": ["sulfonylurea", "gliclazide", "glimepiride", "diamicron"],
        "sources": ["WEB_WHO_2024", "WEB_VINMEC_REGIMEN", "WEB_LONGCHAU_DRUGS", "PDF_P3"],
    },
    {
        "id": "DRG_DPP4I",
        "label": "Drug",
        "name": "Nhóm ức chế DPP-4 (Sitagliptin, Linagliptin)",
        "summary": "Tăng hormon incretin nội sinh phụ thuộc glucose, an toàn ít hạ đường huyết, cân nhắc thay thế khi suy thận hoặc suy tim.",
        "keywords": ["dpp-4", "dpp4", "sitagliptin", "linagliptin", "januvia"],
        "sources": ["WEB_VINMEC_REGIMEN", "PDF_P3"],
    },
    {
        "id": "DRG_GLP1RA",
        "label": "Drug",
        "name": "Nhóm đồng vận thụ thể GLP-1 (Liraglutide, Semaglutide)",
        "summary": "Kiểm soát đường huyết mạnh, hỗ trợ giảm cân rõ rệt và bảo vệ tim mạch xơ vữa / thận.",
        "keywords": ["glp-1", "glp1", "liraglutide", "semaglutide"],
        "sources": ["WEB_VINMEC_REGIMEN", "PDF_P3"],
    },
    {
        "id": "DRG_PIO",
        "label": "Drug",
        "name": "Pioglitazone (Nhóm TZD)",
        "summary": "Tăng nhạy cảm insulin ngoại vi nhưng gây giữ nước và tăng cân; chống chỉ định tuyệt đối ở suy tim độ III-IV.",
        "keywords": ["pioglitazone", "tzd"],
        "sources": ["WEB_VINMEC_REGIMEN", "PDF_P3"],
    },
    {
        "id": "DRG_INSULIN",
        "label": "Drug",
        "name": "Insulin ngoại sinh",
        "summary": "Bắt buộc cho ĐTĐ típ 1, DKA/HHS, thai kỳ không đạt mục tiêu tiết thực hoặc ĐTĐ típ 2 suy kiệt beta; tránh cộng dồn liều IOB < 180 phút.",
        "keywords": ["insulin", "iob", "tiêm insulin", "cộng dồn liều"],
        "sources": ["WEB_WHO_2024", "WEB_VINMEC_REGIMEN", "WEB_LONGCHAU_DRUGS", "PDF_P3", "PDF_P4"],
    },
    # Clinical Conditions (4)
    {
        "id": "CND_EGFR_LT30",
        "label": "Condition",
        "name": "Suy thận nặng (eGFR < 30 mL/phút/1,73m2)",
        "summary": "Ngưỡng chống chỉ định tuyệt đối Metformin và thận trọng chỉnh liều nhiều thuốc thải qua thận.",
        "keywords": ["egfr < 30", "suy thận nặng", "giai đoạn 4", "giai đoạn 5", "chống chỉ định tuyệt đối metformin"],
        "sources": ["WEB_VINMEC_REGIMEN", "PDF_P3"],
    },
    {
        "id": "CND_EGFR_30_44",
        "label": "Condition",
        "name": "Suy thận trung bình-nặng (eGFR 30 - 44 mL/phút/1,73m2)",
        "summary": "Phải giảm 50% liều tối đa Metformin, không khởi trị mới và xét nghiệm eGFR mỗi 3 tháng.",
        "keywords": ["egfr 30 - 44", "30 - 44", "giảm 50% liều", "không khởi trị mới"],
        "sources": ["PDF_P3", "WEB_VINMEC_REGIMEN"],
    },
    {
        "id": "CND_HF_III_IV",
        "label": "Condition",
        "name": "Suy tim nặng (NYHA độ III - IV)",
        "summary": "Tình trạng ứ dịch nặng, chống chỉ định tuyệt đối Pioglitazone (TZD); ưu tiên SGLT2i nếu phù hợp.",
        "keywords": ["suy tim", "heart failure", "độ iii", "nyha", "giữ nước"],
        "sources": ["PDF_P3", "WEB_VINMEC_REGIMEN"],
    },
    {
        "id": "CND_SURGERY_ACUTE",
        "label": "Condition",
        "name": "Phẫu thuật, mất nước nặng hoặc nhiễm trùng cấp tính",
        "summary": "Giai đoạn stress chuyển hóa bắt buộc ngừng tạm thời SGLT2i và Metformin để phòng euglycemic DKA / toan lactic.",
        "keywords": ["phẫu thuật", "mất nước", "bệnh cấp tính", "nhiễm trùng cấp"],
        "sources": ["PDF_P3", "WEB_VINMEC_REGIMEN"],
    },
    # Interventions (7)
    {
        "id": "INT_RULE_15_15",
        "label": "Intervention",
        "name": "Quy tắc cấp cứu 15-15 (Hạ đường huyết khi còn tỉnh)",
        "summary": "Nạp 15g đường hấp thu nhanh (nước hoa quả/nước ngọt/3-4 viên glucose/1-2 thìa mật ong), nghỉ ngơi 15 phút đo lại; sau ổn định ăn tinh bột chậm.",
        "keywords": ["15-15", "quy tắc 15", "15g", "đường nhanh", "mật ong", "viên glucose", "bánh mì"],
        "sources": ["WEB_LONGCHAU_DRUGS", "PDF_P4"],
    },
    {
        "id": "INT_LIFESTYLE_150",
        "label": "Intervention",
        "name": "Vận động >= 150 phút/tuần & Giảm >= 7% cân nặng",
        "summary": "Nền tảng phòng ngừa tiến triển Tiền ĐTĐ và kiểm soát ĐTĐ típ 2 (30p/ngày x 5 ngày aerobic + 2-3 buổi kháng lực).",
        "keywords": ["150 phút", "giảm >= 7%", "vận động", "thể dục", "kháng lực", "aerobic"],
        "sources": ["WEB_WHO_2024", "WEB_CDC_2025", "PDF_P1", "PDF_P5"],
    },
    {
        "id": "INT_DIET_VIETNAM",
        "label": "Intervention",
        "name": "Dinh dưỡng chuẩn BYT (50-60% Carb GI thấp, Muối <5g, 300-400g rau)",
        "summary": "Ưu tiên gạo lứt, ngũ cốc nguyên hạt, ăn rau trước tinh bột để làm chậm đỉnh đường huyết sau ăn.",
        "keywords": ["dinh dưỡng", "gạo lứt", "rau xanh", "muối", "carbohydrate", "ăn rau trước"],
        "sources": ["PDF_P5", "WEB_WHO_2024"],
    },
    {
        "id": "INT_SCREEN_EYE_KIDNEY",
        "label": "Intervention",
        "name": "Sàng lọc biến chứng mắt, uACR/eGFR & chăm sóc bàn chân",
        "summary": "Soi đáy mắt, đo uACR/eGFR và khám bàn chân bằng monofilament 10g mỗi năm; không đi chân trần, không thoa kem kẽ ngón.",
        "keywords": ["soi đáy mắt", "monofilament", "chăm sóc bàn chân", "không đi chân trần", "kẽ ngón"],
        "sources": ["PDF_P5", "WEB_VINMEC_OVERVIEW"],
    },
    {
        "id": "INT_ICU_115",
        "label": "Intervention",
        "name": "Gọi cấp cứu 115 / Hồi sức ICU (Glucagon, NaCl 0.9%, Insulin IV)",
        "summary": "Bắt buộc khi người bệnh hạ đường huyết hôn mê (cấm đổ nước vào miệng) hoặc nghi ngờ DKA / HHS.",
        "keywords": ["115", "icu", "glucagon", "glucose ưu trương", "tĩnh mạch", "nacl 0.9%", "sặc phổi"],
        "sources": ["WEB_LONGCHAU_DRUGS", "PDF_P4"],
    },
    {
        "id": "INT_BP_LIPID",
        "label": "Intervention",
        "name": "Kiểm soát Huyết áp (<140/90 hoặc <130/80) & LDL-C (<70/<100)",
        "summary": "Quản lý đồng bộ huyết áp và mỡ máu giúp giảm mạnh biến cố tim mạch xơ vữa và bệnh thận.",
        "keywords": ["huyết áp", "140/90", "130/80", "ldl", "lipid", "statin"],
        "sources": ["WEB_WHO_2024", "PDF_P2"],
    },
    {
        "id": "INT_CGM_TIR",
        "label": "Intervention",
        "name": "Theo dõi CGM (TIR >= 70%, TBR < 4%, %CV <= 36%)",
        "summary": "Kiểm soát dao động đường huyết liên tục trong vùng an toàn 70-180 mg/dL giảm nguy cơ tụt đường huyết.",
        "keywords": ["cgm", "tir", "time in range", "tbr", "%cv"],
        "sources": ["PDF_P2"],
    },
]

RELATION_DEFS: List[Dict[str, Any]] = [
    # Diagnosis & biomarkers
    {"src": "DIS_PREDIAB", "type": "PRECURSOR_TO", "dst": "DIS_T2D", "note": "Tiền ĐTĐ tiến triển thành ĐTĐ típ 2 nếu không can thiệp lối sống", "source": "WEB_CDC_2025"},
    {"src": "DIS_T2D", "type": "DIAGNOSED_BY", "dst": "BIO_FPG", "note": "FPG >= 126 mg/dL (>= 7.0 mmol/L)", "source": "WEB_ADA_2025"},
    {"src": "DIS_T2D", "type": "DIAGNOSED_BY", "dst": "BIO_HBA1C", "note": "HbA1c >= 6.5% (mục tiêu điều trị chung < 7.0%)", "source": "WEB_ADA_2025"},
    {"src": "DIS_T2D", "type": "DIAGNOSED_BY", "dst": "BIO_OGTT", "note": "OGTT 75g sau 2h >= 200 mg/dL (>= 11.1 mmol/L)", "source": "PDF_P1"},
    {"src": "DIS_T2D", "type": "DIAGNOSED_BY", "dst": "BIO_RPG", "note": "Đường huyết bất kỳ >= 200 mg/dL kèm triệu chứng 4T", "source": "PDF_P1"},
    {"src": "DIS_PREDIAB", "type": "DIAGNOSED_BY", "dst": "BIO_HBA1C", "note": "HbA1c tiền ĐTĐ 5.7% - 6.4%", "source": "WEB_CDC_2025"},
    {"src": "DIS_PREDIAB", "type": "DIAGNOSED_BY", "dst": "BIO_FPG", "note": "IFG 100 - 125 mg/dL", "source": "PDF_P1"},
    {"src": "DIS_PREDIAB", "type": "DIAGNOSED_BY", "dst": "BIO_OGTT", "note": "IGT 140 - 199 mg/dL", "source": "PDF_P1"},
    # Symptoms & risk factors
    {"src": "DIS_T2D", "type": "HAS_SYMPTOM", "dst": "SYM_4T", "note": "Ăn nhiều, uống nhiều, tiểu nhiều, sụt cân", "source": "WEB_WHO_2024"},
    {"src": "DIS_T2D", "type": "HAS_SYMPTOM", "dst": "SYM_BLUR_FATIGUE", "note": "Mệt mỏi, nhìn mờ, chậm lành vết thương", "source": "WEB_WHO_2024"},
    {"src": "DIS_T2D", "type": "HAS_SYMPTOM", "dst": "SYM_ASYMPTOMATIC", "note": "Thường âm thầm nhiều năm đầu", "source": "WEB_CDC_2025"},
    {"src": "DIS_PREDIAB", "type": "HAS_SYMPTOM", "dst": "SYM_ASYMPTOMATIC", "note": "Hầu như không triệu chứng rõ, cần xét nghiệm tầm soát", "source": "WEB_CDC_2025"},
    {"src": "CMP_HYPOGLYCEMIA", "type": "HAS_SYMPTOM", "dst": "SYM_HYPO", "note": "Run tay, vã mồ hôi lạnh, tim đập nhanh", "source": "WEB_LONGCHAU_DRUGS"},
    {"src": "CMP_DKA_HHS", "type": "HAS_SYMPTOM", "dst": "SYM_DKA", "note": "Buồn nôn, đau bụng, thở Kussmaul, hơi thở mùi ceton", "source": "PDF_P4"},
    {"src": "DIS_T2D", "type": "HAS_RISK_FACTOR", "dst": "RISK_AGE_45", "note": "Tầm soát định kỳ từ >= 45 tuổi (hoặc >= 35 kèm BMI >= 23)", "source": "PDF_P1"},
    {"src": "DIS_T2D", "type": "HAS_RISK_FACTOR", "dst": "RISK_OVERWEIGHT", "note": "BMI Châu Á >= 23.0 kg/m2 tăng mạnh kháng insulin", "source": "PDF_P1"},
    {"src": "DIS_T2D", "type": "HAS_RISK_FACTOR", "dst": "RISK_SEDENTARY", "note": "Ít vận động dưới 150 phút/tuần", "source": "WEB_WHO_2024"},
    {"src": "DIS_T2D", "type": "HAS_RISK_FACTOR", "dst": "RISK_FAMILY_HTN", "note": "Gia đình ĐTĐ, Tăng huyết áp, Rối loạn lipid máu", "source": "WEB_VINMEC_OVERVIEW"},
    {"src": "RISK_OVERWEIGHT", "type": "MONITORS", "dst": "BIO_BMI_ASIA", "note": "Thừa cân Châu Á >= 23.0; Béo phì >= 25.0 kg/m2", "source": "PDF_P1"},
    {"src": "CMP_HYPOGLYCEMIA", "type": "HAS_RISK_FACTOR", "dst": "RISK_SKIP_MEAL", "note": "Bỏ bữa, uống rượu lúc đói, quá liều thuốc", "source": "WEB_LONGCHAU_DRUGS"},
    # Complications
    {"src": "DIS_T2D", "type": "MAY_CAUSE", "dst": "CMP_RETINOPATHY", "note": "Tổn thương vi mạch đáy mắt, gây mù lòa", "source": "WEB_WHO_2024"},
    {"src": "DIS_T2D", "type": "MAY_CAUSE", "dst": "CMP_NEPHROPATHY", "note": "Tổn thương cầu thận tiến triển suy thận", "source": "WEB_WHO_2024"},
    {"src": "DIS_T2D", "type": "MAY_CAUSE", "dst": "CMP_NEUROPATHY_FOOT", "note": "Mất cảm giác bàn chân, nguy cơ loét và cắt cụt chi", "source": "WEB_WHO_2024"},
    {"src": "DIS_T2D", "type": "MAY_CAUSE", "dst": "CMP_CVD", "note": "Tăng gấp 2-4 lần nguy cơ nhồi máu cơ tim & đột quỵ", "source": "WEB_VINMEC_OVERVIEW"},
    {"src": "BIO_UACR", "type": "MONITORS", "dst": "CMP_NEPHROPATHY", "note": "Phát hiện sớm albumin niệu tối thiểu 1 lần/năm", "source": "PDF_P5"},
    {"src": "BIO_EGFR", "type": "MONITORS", "dst": "CMP_NEPHROPATHY", "note": "Đánh giá chức năng thận định kỳ để chỉnh liều thuốc", "source": "PDF_P3"},
    # Treatments & Drugs
    {"src": "DIS_T2D", "type": "TREATED_BY", "dst": "DRG_METFORMIN", "note": "Thuốc uống đầu tay (QĐ 5481/QĐ-BYT & ADA)", "source": "WEB_VINMEC_REGIMEN"},
    {"src": "DIS_T2D", "type": "TREATED_BY", "dst": "DRG_SGLT2I", "note": "Ưu tiên bảo vệ tim mạch & thận mạn", "source": "WEB_VINMEC_REGIMEN"},
    {"src": "DIS_T2D", "type": "TREATED_BY", "dst": "DRG_DPP4I", "note": "Ít hạ đường huyết, linh hoạt ở người suy thận", "source": "PDF_P3"},
    {"src": "DIS_T2D", "type": "TREATED_BY", "dst": "DRG_GLP1RA", "note": "Giảm cân và bảo vệ tim mạch xơ vữa", "source": "PDF_P3"},
    {"src": "DIS_T2D", "type": "TREATED_BY", "dst": "DRG_SU", "note": "Hạ đường huyết nhanh, giá thành thấp, cần dặn tránh bỏ bữa", "source": "WEB_WHO_2024"},
    {"src": "DIS_T2D", "type": "TREATED_BY", "dst": "DRG_PIO", "note": "Cải thiện nhạy cảm insulin ngoại vi, thận trọng suy tim", "source": "PDF_P3"},
    {"src": "DIS_T2D", "type": "TREATED_BY", "dst": "DRG_INSULIN", "note": "Khi thất bại thuốc uống hoặc suy kiệt tế bào beta / DKA", "source": "PDF_P3"},
    {"src": "DIS_T1D", "type": "TREATED_BY", "dst": "DRG_INSULIN", "note": "Chỉ định bắt buộc suốt đời", "source": "WEB_WHO_2024"},
    {"src": "DIS_GDM", "type": "TREATED_BY", "dst": "DRG_INSULIN", "note": "Khi tiết thực không đạt mục tiêu đường huyết thai kỳ", "source": "PDF_P3"},
    {"src": "DIS_PREDIAB", "type": "PREVENTED_BY", "dst": "INT_LIFESTYLE_150", "note": "Giảm >= 7% cân nặng và vận động >= 150 phút/tuần", "source": "PDF_P1"},
    {"src": "DIS_T2D", "type": "PREVENTED_BY", "dst": "INT_DIET_VIETNAM", "note": "50-60% Carb GI thấp, muối < 5g/ngày, ăn rau trước tinh bột", "source": "PDF_P5"},
    {"src": "DIS_T2D", "type": "TREATED_BY", "dst": "INT_BP_LIPID", "note": "Huyết áp < 140/90 (< 130/80 nếu nguy cơ cao), LDL < 70-100 mg/dL", "source": "PDF_P2"},
    {"src": "DIS_T2D", "type": "TREATED_BY", "dst": "INT_CGM_TIR", "note": "TIR >= 70% (70-180 mg/dL), TBR < 4%", "source": "PDF_P2"},
    # Contraindications, adverse effects & substitutions (CRITICAL for RAG <-> KB clinical safety)
    {"src": "DRG_METFORMIN", "type": "CONTRAINDICATED_IN", "dst": "CND_EGFR_LT30", "note": "CHỐNG CHỈ ĐỊNH TUYỆT ĐỐI khi eGFR < 30 mL/phút/1,73m2", "source": "PDF_P3"},
    {"src": "DRG_METFORMIN", "type": "CONTRAINDICATED_IN", "dst": "CND_EGFR_30_44", "note": "Không khởi trị mới; giảm 50% liều tối đa nếu đang dùng", "source": "PDF_P3"},
    {"src": "DRG_METFORMIN", "type": "CONTRAINDICATED_IN", "dst": "CND_SURGERY_ACUTE", "note": "Ngừng tạm khi phẫu thuật lớn / mất nước nặng", "source": "PDF_P3"},
    {"src": "DRG_METFORMIN", "type": "MAY_CAUSE", "dst": "CMP_LACTIC_ACID", "note": "Nguy cơ nhiễm toan lactic đe dọa tính mạng nếu tích tụ khi eGFR < 30", "source": "PDF_P3"},
    {"src": "DRG_METFORMIN", "type": "SUBSTITUTE_WHEN", "dst": "DRG_SGLT2I", "note": "Chuyển/phối hợp SGLT2i (bảo vệ thận-tim) hoặc DPP-4i khi eGFR giảm hoặc bất dung nạp", "source": "WEB_VINMEC_REGIMEN"},
    {"src": "DRG_METFORMIN", "type": "SUBSTITUTE_WHEN", "dst": "DRG_DPP4I", "note": "Thay thế bằng nhóm DPP-4i chỉnh liều (hoặc Linagliptin) khi eGFR < 30", "source": "PDF_P3"},
    {"src": "DRG_PIO", "type": "CONTRAINDICATED_IN", "dst": "CND_HF_III_IV", "note": "CHỐNG CHỈ ĐỊNH TUYỆT ĐỐI ở người suy tim độ III-IV do giữ nước", "source": "PDF_P3"},
    {"src": "DRG_PIO", "type": "SUBSTITUTE_WHEN", "dst": "DRG_SGLT2I", "note": "Ưu tiên thay Pioglitazone bằng SGLT2i hoặc GLP-1RA ở bệnh nhân suy tim", "source": "PDF_P3"},
    {"src": "DRG_SGLT2I", "type": "CONTRAINDICATED_IN", "dst": "CND_SURGERY_ACUTE", "note": "Ngừng tạm thời khi phẫu thuật, mất nước nặng hoặc bệnh cấp tính", "source": "PDF_P3"},
    {"src": "DRG_SGLT2I", "type": "MAY_CAUSE", "dst": "CMP_DKA_HHS", "note": "Nguy cơ hiếm gặp euglycemic DKA (nhiễm toan ceton đường huyết bình thường)", "source": "PDF_P3"},
    {"src": "DRG_SU", "type": "MAY_CAUSE", "dst": "CMP_HYPOGLYCEMIA", "note": "Kích thích tụy tiết insulin mạnh, dễ tụt đường huyết nếu bỏ bữa/suy thận", "source": "PDF_P3"},
    {"src": "DRG_INSULIN", "type": "MAY_CAUSE", "dst": "CMP_HYPOGLYCEMIA", "note": "Cấm tiêm khi đường huyết < 70 mg/dL; tránh cộng dồn liều IOB < 180 phút", "source": "PDF_P3"},
    {"src": "DRG_SU", "type": "INTERACTS_WITH", "dst": "RISK_SKIP_MEAL", "note": "Uống rượu hoặc bỏ bữa sau khi dùng Sulfonylurea/Insulin gây hạ đường huyết sâu", "source": "WEB_LONGCHAU_DRUGS"},
    # Emergency & Complication Management
    {"src": "CMP_HYPOGLYCEMIA", "type": "MANAGED_BY", "dst": "INT_RULE_15_15", "note": "Khi người bệnh còn tỉnh: uống 15g đường nhanh -> đo lại sau 15 phút", "source": "WEB_LONGCHAU_DRUGS"},
    {"src": "CMP_HYPOGLYCEMIA", "type": "MANAGED_BY", "dst": "INT_ICU_115", "note": "Khi lơ mơ/hôn mê: gọi 115 tiêm Glucagon/Glucose IV, cấm đổ qua miệng", "source": "PDF_P4"},
    {"src": "CMP_DKA_HHS", "type": "MANAGED_BY", "dst": "INT_ICU_115", "note": "Ngừng thuốc uống, gọi 115 đưa ICU bù dịch NaCl 0.9%, Kali và Insulin tĩnh mạch", "source": "PDF_P4"},
    {"src": "CMP_RETINOPATHY", "type": "PREVENTED_BY", "dst": "INT_SCREEN_EYE_KIDNEY", "note": "Soi đáy mắt giãn đồng tử tối thiểu 1 lần/năm", "source": "PDF_P5"},
    {"src": "CMP_NEPHROPATHY", "type": "PREVENTED_BY", "dst": "INT_SCREEN_EYE_KIDNEY", "note": "Đo uACR và eGFR hàng năm; ưu tiên kiểm soát HA < 130/80 mmHg", "source": "PDF_P5"},
    {"src": "CMP_NEUROPATHY_FOOT", "type": "PREVENTED_BY", "dst": "INT_SCREEN_EYE_KIDNEY", "note": "Khám sợi monofilament 10g/năm, kiểm tra bàn chân mỗi ngày, không đi chân trần", "source": "PDF_P5"},
    {"src": "CMP_CVD", "type": "PREVENTED_BY", "dst": "INT_BP_LIPID", "note": "Kiểm soát HA & LDL-C kết hợp vận động >= 150 phút/tuần", "source": "PDF_P2"},
]


def _maybe_fetch_live_web(url: str, timeout_s: float = 8.0) -> Tuple[bool, str]:
    """Attempt live HTTP text extraction when --fetch-live is passed."""
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) KB-Diabet-RAG/1.0"
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw_bytes = resp.read(250_000)
            html = raw_bytes.decode("utf-8", errors="ignore")
            parser = _ReadableHTMLTextParser()
            parser.feed(html)
            extracted = parser.get_text()
            return bool(extracted), extracted
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return False, f"[live-fetch unavailable: {exc}]"


def match_entities_in_text(text: str, extra_entities: Optional[List[str]] = None) -> List[str]:
    """Find matching ENTITY_DEFS IDs present in chunk text (via Vietnamese folded keywords)."""
    folded = normalize_vi(text)
    matched = set(extra_entities or [])
    for ent in ENTITY_DEFS:
        for kw in ent["keywords"]:
            if normalize_vi(kw) in folded:
                matched.add(ent["id"])
                break
    return sorted(matched)


def ingest_web_sources(fetch_live: bool = False) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Read data/web_sources.json, optionally fetch live HTML, write readable snapshots & return sources+chunks."""
    payload = json.loads(WEB_SOURCES_JSON.read_text(encoding="utf-8"))
    WEB_SNAPSHOTS_DIR.mkdir(parents=True, exist_ok=True)

    source_nodes: List[Dict[str, Any]] = []
    web_chunks: List[Dict[str, Any]] = []

    for src in payload["sources"]:
        src_id = src["source_id"]
        live_status = "verified_snapshot"
        live_excerpt = ""
        if fetch_live:
            ok, live_excerpt = _maybe_fetch_live_web(src["url"])
            live_status = "live_http_fetched" if ok else f"snapshot_fallback ({live_excerpt})"

        source_nodes.append({
            "source_id": src_id,
            "source_type": "WEB",
            "publisher": src["publisher"],
            "title": src["title"],
            "url": src["url"],
            "language": src["language"],
            "ingest_mode": live_status,
        })

        snap_lines = [
            f"SOURCE_ID: {src_id}",
            f"PUBLISHER: {src['publisher']}",
            f"TITLE: {src['title']}",
            f"URL: {src['url']}",
            f"INGEST_MODE: {live_status}",
            "=" * 78,
        ]
        for idx, sec in enumerate(src["sections"], start=1):
            chunk_id = sec["section_id"]
            full_text = f"{sec['heading']}\n{sec['content']}"
            mentioned = match_entities_in_text(full_text, sec.get("entities", []))
            web_chunks.append({
                "chunk_id": chunk_id,
                "source_id": src_id,
                "source_type": "WEB",
                "publisher": src["publisher"],
                "title": src["title"],
                "url": src["url"],
                "pdf_file": None,
                "pdf_page": None,
                "heading": sec["heading"],
                "text": sec["content"],
                "citation_label": f"[WEB | {src['publisher']}] {src['title']} ({src['url']})",
                "mentioned_entities": mentioned,
                "chunk_order": idx,
            })
            snap_lines.extend(["", f"## {sec['heading']}", sec["content"], f"Entities: {', '.join(mentioned)}"])

        if fetch_live and live_excerpt:
            snap_lines.extend(["", "--- LIVE HTTP EXCERPT ---", live_excerpt[:1500]])
        (WEB_SNAPSHOTS_DIR / f"{src_id}.txt").write_text("\n".join(snap_lines), encoding="utf-8")

    return source_nodes, web_chunks


def _split_pdf_page_sections(page_num: int, page_text: str) -> List[Tuple[str, str]]:
    """Split a single extracted PDF page cleanly into subsection blocks (e.g., 1.1, 1.2)."""
    lines = [ln.strip() for ln in page_text.splitlines() if ln.strip()]
    # Strip running header & footer artifacts
    body_lines = [
        ln for ln in lines
        if not ln.startswith("TÀI LIỆU DỮ LIỆU Y KHOA")
        and not ln.startswith("TRANG ")
        and not ln.startswith("Nguồn biên soạn:")
        and not re.fullmatch(r"Trang \d+/\d+", ln)
    ]
    sections: List[Tuple[str, List[str]]] = []
    current_heading: Optional[str] = None
    current_body: List[str] = []

    sec_re = re.compile(r"^(\d+\.\d+)\.\s+(.+)$")
    for ln in body_lines:
        m = sec_re.match(ln)
        if m:
            if current_heading and current_body:
                sections.append((current_heading, current_body))
            current_heading = ln
            current_body = []
        elif current_heading is not None:
            current_body.append(ln)

    if current_heading and current_body:
        sections.append((current_heading, current_body))
    elif body_lines:
        sections.append((f"Trang {page_num} - Tổng hợp nội dung", body_lines))

    # Re-join wrapped lines belonging to bullet items so each bullet stays intact
    formatted: List[Tuple[str, str]] = []
    for heading, slines in sections:
        bullets: List[str] = []
        for ln in slines:
            if ln.startswith("- "):
                bullets.append(ln)
            elif bullets:
                bullets[-1] = bullets[-1] + " " + ln
            else:
                bullets.append(ln)
        formatted.append((heading, "\n".join(bullets)))
    return formatted


def ingest_pdf_source() -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Read clinical PDF page-by-page using pdf_reader.py and construct traceable chunks."""
    if not CLINICAL_PDF_PATH.exists():
        raise FileNotFoundError(f"Clinical PDF not found: {CLINICAL_PDF_PATH}")

    pages = extract_pdf_pages(CLINICAL_PDF_PATH)
    pdf_source = {
        "source_id": "PDF_BYT_5481_ADA",
        "source_type": "PDF",
        "publisher": "Bộ Y tế VN (QĐ 5481/QĐ-BYT) & ADA Standards of Care",
        "title": "Tài liệu Dữ liệu Y khoa Chuẩn hóa Đái tháo đường Típ 2 (5 trang)",
        "url": f"file:///{CLINICAL_PDF_PATH.name}",
        "pdf_file": CLINICAL_PDF_PATH.name,
        "page_count": len(pages),
        "extractor_backend": pages[0].extractor_backend if pages else "unknown",
        "language": "vi",
        "ingest_mode": "pdf_reader_parsed",
    }

    pdf_chunks: List[Dict[str, Any]] = []
    for p in pages:
        sections = _split_pdf_page_sections(p.page_num, p.text)
        for idx, (heading, body) in enumerate(sections, start=1):
            chunk_id = f"CHK_PDF_P{p.page_num}_{idx}"
            mentioned = match_entities_in_text(f"{heading}\n{body}")
            pdf_chunks.append({
                "chunk_id": chunk_id,
                "source_id": "PDF_BYT_5481_ADA",
                "source_type": "PDF",
                "publisher": pdf_source["publisher"],
                "title": pdf_source["title"],
                "url": None,
                "pdf_file": CLINICAL_PDF_PATH.name,
                "pdf_page": p.page_num,
                "heading": heading,
                "text": body,
                "citation_label": f"[PDF | {CLINICAL_PDF_PATH.name} - Trang {p.page_num}] {heading}",
                "mentioned_entities": mentioned,
                "chunk_order": idx,
            })
    return pdf_source, pdf_chunks


def build_cypher_script(
    sources: List[Dict[str, Any]],
    chunks: List[Dict[str, Any]],
) -> str:
    """Emit standard Neo4j 5 Cypher script constructing schema, constraints, nodes, edges & sample queries."""
    lines: List[str] = [
        "// =============================================================================",
        "// KB_DIABET — NEO4J 5 CYPHER KNOWLEDGE BASE SCRIPT",
        "// Sources : 6 Verified Web Links (WHO, CDC, ADA, Vinmec x2, Long Chau) + 1 Clinical PDF (5 pages)",
        "// Database: kb_diabet (hoac neo4j mac dinh tren Neo4j Desktop/Aura)",
        "// Usage   : Chay trong Neo4j Browser / cypher-shell hoac doc tu dong qua kb_diabet_neo4j.py",
        "// =============================================================================",
        "",
        "// 1. CONSTRAINTS & FULLTEXT INDEX",
        "CREATE CONSTRAINT source_id_unique IF NOT EXISTS FOR (s:Source) REQUIRE s.id IS UNIQUE;",
        "CREATE CONSTRAINT chunk_id_unique IF NOT EXISTS FOR (c:Chunk) REQUIRE c.id IS UNIQUE;",
        "CREATE CONSTRAINT entity_id_unique IF NOT EXISTS FOR (e:Entity) REQUIRE e.id IS UNIQUE;",
        "CREATE FULLTEXT INDEX chunk_fulltext IF NOT EXISTS FOR (c:Chunk) ON EACH [c.heading, c.text];",
        "CREATE FULLTEXT INDEX entity_fulltext IF NOT EXISTS FOR (e:Entity) ON EACH [e.name, e.summary];",
        "",
        "// 2. DATA SOURCES (:Source — Web Links & PDF File)",
    ]

    for s in sources:
        lines.append(
            "MERGE (s:Source {id: "
            + cypher_escape(s["source_id"])
            + "}) SET "
            + f"s.source_type = {cypher_escape(s['source_type'])}, "
            + f"s.publisher = {cypher_escape(s['publisher'])}, "
            + f"s.title = {cypher_escape(s['title'])}, "
            + f"s.url = {cypher_escape(s['url'])}, "
            + f"s.language = {cypher_escape(s['language'])}, "
            + f"s.ingest_mode = {cypher_escape(s.get('ingest_mode', 'verified'))};"
        )

    lines.extend(["", "// 3. RAG DOCUMENT CHUNKS (:Chunk) & SOURCE PROVENANCE (:FROM_SOURCE)"])
    for ch in chunks:
        page_val = ch["pdf_page"] if ch["pdf_page"] is not None else "null"
        lines.append(
            "MERGE (c:Chunk {id: "
            + cypher_escape(ch["chunk_id"])
            + "}) SET "
            + f"c.source_id = {cypher_escape(ch['source_id'])}, "
            + f"c.source_type = {cypher_escape(ch['source_type'])}, "
            + f"c.heading = {cypher_escape(ch['heading'])}, "
            + f"c.url = {cypher_escape(ch['url'])}, "
            + f"c.pdf_page = {page_val}, "
            + f"c.citation_label = {cypher_escape(ch['citation_label'])}, "
            + f"c.text = {cypher_escape(ch['text'])};"
        )
        lines.append(
            f"MATCH (c:Chunk {{id: {cypher_escape(ch['chunk_id'])}}}), "
            f"(s:Source {{id: {cypher_escape(ch['source_id'])}}}) "
            "MERGE (c)-[:FROM_SOURCE]->(s);"
        )

    lines.extend(["", "// 4. CLINICAL KNOWLEDGE NODES (:Entity:<Category>)"])
    for ent in ENTITY_DEFS:
        label = ent["label"]
        lines.append(
            f"MERGE (e:Entity:{label} {{id: {cypher_escape(ent['id'])}}}) SET "
            + f"e.category = {cypher_escape(label)}, "
            + f"e.name = {cypher_escape(ent['name'])}, "
            + f"e.summary = {cypher_escape(ent['summary'])}, "
            + f"e.keywords = {cypher_escape(ent['keywords'])}, "
            + f"e.source_refs = {cypher_escape(ent['sources'])};"
        )

    lines.extend(["", "// 5. CLINICAL SEMANTIC RELATIONSHIPS (Knowledge Reasoning Triples)"])
    for rel in RELATION_DEFS:
        lines.append(
            f"MATCH (a:Entity {{id: {cypher_escape(rel['src'])}}}), "
            f"(b:Entity {{id: {cypher_escape(rel['dst'])}}}) "
            f"MERGE (a)-[r:{rel['type']}]->(b) SET "
            + f"r.note = {cypher_escape(rel['note'])}, "
            + f"r.source_id = {cypher_escape(rel['source'])};"
        )

    lines.extend(["", "// 6. EXPLICIT BRIDGE EDGES: (:Chunk)-[:MENTIONS]->(:Entity) FOR RAG <-> KB"])
    mention_count = 0
    for ch in chunks:
        for ent_id in ch["mentioned_entities"]:
            mention_count += 1
            lines.append(
                f"MATCH (c:Chunk {{id: {cypher_escape(ch['chunk_id'])}}}), "
                f"(e:Entity {{id: {cypher_escape(ent_id)}}}) "
                f"MERGE (c)-[:MENTIONS {{origin: {cypher_escape(ch['source_type'])}}}]->(e);"
            )

    lines.extend([
        "",
        "// 7. SAMPLE CYPHER QUERIES FOR CLINICAL MULTI-HOP REASONING & RAG <-> KB LINKING",
        "// Q1: Truc quan hoa do thi Đai thao duong 1-2 hop xung quanh T2D",
        "// MATCH p=(d:Disease {id:'DIS_T2D'})-[r*1..2]-(n) RETURN p LIMIT 100;",
        "//",
        "// Q2: Kiem tra chong chi dinh Metformin & thuoc thay the khi suy than eGFR < 30",
        "// MATCH (d:Drug {id:'DRG_METFORMIN'})-[r1:CONTRAINDICATED_IN]->(c:Condition {id:'CND_EGFR_LT30'}),",
        "//       (d)-[r2:SUBSTITUTE_WHEN]->(alt:Drug)",
        "// RETURN d.name AS Thuoc, c.name AS DieuKien, r1.note AS CanhBao, alt.name AS ThuocThayThe, r2.note AS ChiDan;",
        "//",
        "// Q3: Truy xuat nguon Web + PDF (Chunks) gan voi cac bien chung cap cuu (Ha duong huyet / DKA)",
        "// MATCH (s:Source)<-[:FROM_SOURCE]-(ch:Chunk)-[:MENTIONS]->(e:Entity)-[r:MANAGED_BY]->(act:Intervention)",
        "// WHERE e.id IN ['CMP_HYPOGLYCEMIA', 'CMP_DKA_HHS']",
        "// RETURN e.name, act.name, ch.source_type, ch.citation_label;",
        f"// Summary: {len(sources)} Sources, {len(chunks)} Chunks, {len(ENTITY_DEFS)} Entities, "
        f"{len(RELATION_DEFS)} Semantic Relations, {mention_count} Chunk-Entity Links.",
    ])
    return "\n".join(lines) + "\n"


def run_ingestion(fetch_live: bool = False) -> Dict[str, Any]:
    """Run full ingestion of Web links + PDF file and export chunks + kb_diabet.cypher."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    web_sources, web_chunks = ingest_web_sources(fetch_live=fetch_live)
    pdf_source, pdf_chunks = ingest_pdf_source()

    all_sources = web_sources + [pdf_source]
    all_chunks = web_chunks + pdf_chunks

    CHUNKS_OUT_PATH.write_text(
        json.dumps(
            {
                "metadata": {
                    "web_source_count": len(web_sources),
                    "pdf_source_count": 1,
                    "pdf_pages": pdf_source["page_count"],
                    "total_chunks": len(all_chunks),
                    "web_chunks": len(web_chunks),
                    "pdf_chunks": len(pdf_chunks),
                },
                "sources": all_sources,
                "chunks": all_chunks,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    cypher_text = build_cypher_script(all_sources, all_chunks)
    CYPHER_OUT_PATH.write_text(cypher_text, encoding="utf-8")

    mention_edges = sum(len(ch["mentioned_entities"]) for ch in all_chunks)
    graph_snapshot = {
        "sources": all_sources,
        "entities": ENTITY_DEFS,
        "relations": RELATION_DEFS,
        "stats": {
            "source_nodes": len(all_sources),
            "chunk_nodes": len(all_chunks),
            "entity_nodes": len(ENTITY_DEFS),
            "total_nodes": len(all_sources) + len(all_chunks) + len(ENTITY_DEFS),
            "semantic_relations": len(RELATION_DEFS),
            "chunk_source_edges": len(all_chunks),
            "chunk_entity_mentions": mention_edges,
            "total_relationships": len(RELATION_DEFS) + len(all_chunks) + mention_edges,
        },
    }
    GRAPH_JSON_PATH.write_text(json.dumps(graph_snapshot, ensure_ascii=False, indent=2), encoding="utf-8")
    return graph_snapshot["stats"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest Web links + PDF into Kb_diabet Cypher & RAG chunks.")
    parser.add_argument("--fetch-live", action="store_true", help="Attempt live HTTP fetch from Web URLs first.")
    args = parser.parse_args()

    stats = run_ingestion(fetch_live=args.fetch_live)
    print("KB_DIABET Ingestion Completed:")
    for k, v in stats.items():
        print(f"  - {k}: {v}")
    print(f"  - Generated Cypher : {CYPHER_OUT_PATH}")
    print(f"  - Generated Chunks : {CHUNKS_OUT_PATH}")
    print(f"  - Web Snapshots Dir: {WEB_SNAPSHOTS_DIR}")


if __name__ == "__main__":
    main()
