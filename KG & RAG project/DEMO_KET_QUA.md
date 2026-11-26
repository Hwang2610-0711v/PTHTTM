# BÁO CÁO KẾT QUẢ THỰC NGHIỆM: KB + NEO4J (`Kb_diabet`) + RAG BIDIRECTIONAL

## 1. Thống kê Knowledge Base `Kb_diabet` (6 Link Web + 1 File PDF Dữ liệu)
- Backend chạy thực nghiệm: `cypher_file_engine` | Database: `kb_diabet`
- File Cypher chuẩn Neo4j 5: [`kb_diabet.cypher`](file:///C:/Users/The Hoang/Desktop/Phát triển hệ thống thông minh/KB+RAG/kb_diabet.cypher)
- Tổng số Node: **73** (`:Source` = 7 gồm 6 Web + 1 PDF, `:Chunk` = 20, `:Entity` = 46)
- Tổng số Relationship: **305** (Quan hệ ngữ nghĩa = 59, `:FROM_SOURCE` = 20, `:MENTIONS` = 225, `:RAG_LINKED_TO` = 1)

### Nguồn dữ liệu đã nạp & kiểm chứng:
- **WEB_WHO_2024** (WEB) — World Health Organization (WHO): `https://www.who.int/news-room/fact-sheets/detail/diabetes`
- **WEB_CDC_2025** (WEB) — Centers for Disease Control and Prevention (CDC): `https://www.cdc.gov/diabetes/diabetes-testing/index.html`
- **WEB_ADA_2025** (WEB) — American Diabetes Association (ADA): `https://diabetes.org/about-diabetes/diagnosis`
- **WEB_VINMEC_OVERVIEW** (WEB) — Hệ thống Y tế ĐKQT Vinmec: `https://www.vinmec.com/vie/benh/tieu-duong-tuyp-2-3042`
- **WEB_VINMEC_REGIMEN** (WEB) — Hệ thống Y tế ĐKQT Vinmec: `https://www.vinmec.com/vie/bai-viet/phac-do-dieu-tri-tieu-duong-type-2-vi`
- **WEB_LONGCHAU_DRUGS** (WEB) — Hệ thống Nhà thuốc Long Châu: `https://nhathuoclongchau.com.vn/bai-viet/10-bieu-hien-va-cach-xu-ly-ha-duong-huyet-kip-thoi-42197.html`
- **PDF_BYT_5481_ADA** (PDF) — Bộ Y tế VN (QĐ 5481/QĐ-BYT) & ADA Standards of Care: `file:///Tai_lieu_Lam_sang_Dai_thao_duong_BYT_5481_ADA.pdf`

## 2. Kết quả Benchmark (12 câu hỏi lâm sàng Web + PDF)
| Phương pháp | Recall@1 | Recall@3 | Recall@5 | MRR | Citation Grounding |
|---|---:|---:|---:|---:|---:|
| `BM25` | 83.33% | 91.67% | 100.00% | 88.19% | 0.00% |
| `SVD_DENSE` | 91.67% | 100.00% | 100.00% | 95.83% | 0.00% |
| `BIDIRECTIONAL_RAG_KB` | 91.67% | 100.00% | 100.00% | 95.83% | 100.00% |

## 3. Chi tiết 5 Kịch bản Demo `RAG <----> Kb_diabet`
### Kịch bản 1: Sàng lọc Tiền Đái tháo đường & BMI chuẩn Châu Á (Web CDC + PDF Trang 1)
- **Câu hỏi**: Nam 42 tuổi có FPG = 112 mg/dL, HbA1c = 6.1%, BMI = 24.3 kg/m2 có bị tiền đái tháo đường không và cần can thiệp thế nào?
- **Hồ sơ kèm theo**: `{"fpg": 112, "hba1c": 6.1, "bmi": 24.3}`
- **RAG -> Kb_diabet (Seed Entities)**: `['DIS_PREDIAB', 'DIS_T2D', 'BIO_HBA1C', 'BIO_FPG', 'BIO_BMI_ASIA', 'INT_LIFESTYLE_150', 'INT_DIET_VIETNAM', 'RISK_OVERWEIGHT']` (53 triples 1-2 hop)
- **Cypher đã thực thi**: `MATCH p=(e:Entity)-[r*1..2]-(n) WHERE e.id IN ['DIS_PREDIAB', 'DIS_T2D', 'BIO_HBA1C', 'BIO_FPG', 'BIO_BMI_ASIA', 'INT_LIFESTYLE_150', 'INT_DIET_VIETNAM', 'RISK_OVERWEIGHT'] AND NOT n:Chunk AND NOT n:Source RETURN p LIMIT 60;`
- **Kb_diabet -> RAG (Top 3 Citations)**:
  - `CHK_PDF_P1_2` (PDF): 1.2. Tiêu chuẩn Tiền đái tháo đường (Prediabetes) và Phân loại BMI Châu Á — `Tai_lieu_Lam_sang_Dai_thao_duong_BYT_5481_ADA.pdf - Trang 1`
  - `CDC_S2` (WEB): Đường huyết đói (FPG), OGTT và khuyến cáo tầm soát CDC — `https://www.cdc.gov/diabetes/diabetes-testing/index.html`
  - `WHO_S2` (WEB): Ngưỡng chẩn đoán FPG, HbA1c và OGTT theo WHO — `https://www.who.int/news-room/fact-sheets/detail/diabetes`

### Kịch bản 2: Cảnh báo Chống chỉ định Tuyệt đối Metformin khi eGFR < 30 & Thuốc thay thế (PDF Trang 3 + Web Vinmec)
- **Câu hỏi**: Bệnh nhân eGFR = 28 mL/phút, HbA1c = 7.4%, BMI = 25.6 đang uống Metformin cần xử trí ra sao và đổi sang thuốc nào an toàn?
- **Hồ sơ kèm theo**: `{"hba1c": 7.4, "egfr": 28, "bmi": 25.6, "medications": ["Metformin"]}`
- **RAG -> Kb_diabet (Seed Entities)**: `['BIO_EGFR', 'BIO_HBA1C', 'DRG_METFORMIN', 'BIO_BMI_ASIA', 'CND_EGFR_LT30', 'DIS_T2D', 'RISK_OVERWEIGHT', 'CMP_NEPHROPATHY', 'CMP_LACTIC_ACID', 'DRG_DPP4I', 'DRG_SGLT2I']` (55 triples 1-2 hop)
- **Cypher đã thực thi**: `MATCH (d:Drug {id:'DRG_METFORMIN'})-[r1:CONTRAINDICATED_IN]->(c:Condition {id:'CND_EGFR_LT30'}), (d)-[r2:SUBSTITUTE_WHEN]->(alt:Drug) RETURN d.name, r1.note, alt.name, r2.note;`
- **Kb_diabet -> RAG (Top 3 Citations)**:
  - `CHK_PDF_P3_1` (PDF): 3.1. Metformin và phân tầng theo độ lọc cầu thận ước tính (eGFR) — `Tai_lieu_Lam_sang_Dai_thao_duong_BYT_5481_ADA.pdf - Trang 3`
  - `CHK_PDF_P1_2` (PDF): 1.2. Tiêu chuẩn Tiền đái tháo đường (Prediabetes) và Phân loại BMI Châu Á — `Tai_lieu_Lam_sang_Dai_thao_duong_BYT_5481_ADA.pdf - Trang 1`
  - `CHK_PDF_P3_2` (PDF): 3.2. Nhóm SGLT2, Sulfonylurea, Pioglitazone và Liệu pháp Insulin — `Tai_lieu_Lam_sang_Dai_thao_duong_BYT_5481_ADA.pdf - Trang 3`

### Kịch bản 3: Cấp cứu Hạ đường huyết theo Quy tắc 15-15 (Web Long Châu + PDF Trang 4)
- **Câu hỏi**: Bệnh nhân dùng Gliclazide bỏ bữa sáng, xuất hiện run tay vã mồ hôi lạnh, đường huyết còn 56 mg/dL nhưng còn tỉnh thì cấp cứu thế nào?
- **Hồ sơ kèm theo**: `{"medications": ["Gliclazide"]}`
- **RAG -> Kb_diabet (Seed Entities)**: `['SYM_HYPO', 'RISK_SKIP_MEAL', 'INT_RULE_15_15', 'DRG_SU', 'INT_ICU_115']` (36 triples 1-2 hop)
- **Cypher đã thực thi**: `MATCH p=(e:Entity)-[r*1..2]-(n) WHERE e.id IN ['SYM_HYPO', 'RISK_SKIP_MEAL', 'INT_RULE_15_15', 'DRG_SU', 'INT_ICU_115'] AND NOT n:Chunk AND NOT n:Source RETURN p LIMIT 60;`
- **Kb_diabet -> RAG (Top 3 Citations)**:
  - `CHK_PDF_P4_1` (PDF): 4.1. Phác đồ cấp cứu Hạ đường huyết (Hypoglycemia) theo Quy tắc 15-15 — `Tai_lieu_Lam_sang_Dai_thao_duong_BYT_5481_ADA.pdf - Trang 4`
  - `LONGCHAU_S1` (WEB): Xử trí hạ đường huyết cấp tính theo Quy tắc 15-15 — `https://nhathuoclongchau.com.vn/bai-viet/10-bieu-hien-va-cach-xu-ly-ha-duong-huyet-kip-thoi-42197.html`
  - `CHK_PDF_P4_2` (PDF): 4.2. Cấp cứu Nhiễm toan Ceton (DKA) và Hội chứng Tăng áp lực thẩm thấu (HHS) — `Tai_lieu_Lam_sang_Dai_thao_duong_BYT_5481_ADA.pdf - Trang 4`

### Kịch bản 4: Nguy cơ Euglycemic DKA với SGLT2i khi Phẫu thuật & Suy tim với Pioglitazone
- **Câu hỏi**: Bệnh nhân dùng Empagliflozin chuẩn bị phẫu thuật lớn và có suy tim độ III cần lưu ý ngừng thuốc hay tránh Pioglitazone như thế nào?
- **Hồ sơ kèm theo**: `{"heart_failure": true, "acute_illness_or_surgery": true, "medications": ["Empagliflozin", "Pioglitazone"]}`
- **RAG -> Kb_diabet (Seed Entities)**: `['CND_HF_III_IV', 'CND_SURGERY_ACUTE', 'DRG_SGLT2I', 'DRG_PIO', 'CMP_CVD', 'DRG_METFORMIN', 'CMP_DKA_HHS']` (40 triples 1-2 hop)
- **Cypher đã thực thi**: `MATCH (d:Drug {id:'DRG_PIO'})-[r:CONTRAINDICATED_IN]->(c:Condition {id:'CND_HF_III_IV'}) OPTIONAL MATCH (d)-[s:SUBSTITUTE_WHEN]->(alt:Drug) RETURN d.name, r.note, alt.name;`
- **Kb_diabet -> RAG (Top 3 Citations)**:
  - `CHK_PDF_P3_2` (PDF): 3.2. Nhóm SGLT2, Sulfonylurea, Pioglitazone và Liệu pháp Insulin — `Tai_lieu_Lam_sang_Dai_thao_duong_BYT_5481_ADA.pdf - Trang 3`
  - `CHK_PDF_P3_1` (PDF): 3.1. Metformin và phân tầng theo độ lọc cầu thận ước tính (eGFR) — `Tai_lieu_Lam_sang_Dai_thao_duong_BYT_5481_ADA.pdf - Trang 3`
  - `CHK_PDF_P2_2` (PDF): 2.2. Cá thể hóa mục tiêu HbA1c và kiểm soát yếu tố nguy cơ tim mạch đồng mắc — `Tai_lieu_Lam_sang_Dai_thao_duong_BYT_5481_ADA.pdf - Trang 2`

### Kịch bản 5: Phác đồ Sàng lọc Biến chứng Mắt-Thận-Bàn chân & Dinh dưỡng BYT (WHO + Vinmec + PDF Trang 5)
- **Câu hỏi**: Người mắc đái tháo đường típ 2 cần lịch khám soi đáy mắt, xét nghiệm uACR, chăm sóc bàn chân monofilament và chế độ ăn chuẩn BYT như thế nào?
- **Hồ sơ kèm theo**: `{}`
- **RAG -> Kb_diabet (Seed Entities)**: `['INT_SCREEN_EYE_KIDNEY', 'DIS_T2D', 'CMP_NEUROPATHY_FOOT', 'CMP_RETINOPATHY', 'DIS_T1D']` (53 triples 1-2 hop)
- **Cypher đã thực thi**: `MATCH p=(e:Entity)-[r*1..2]-(n) WHERE e.id IN ['INT_SCREEN_EYE_KIDNEY', 'DIS_T2D', 'CMP_NEUROPATHY_FOOT', 'CMP_RETINOPATHY', 'DIS_T1D'] AND NOT n:Chunk AND NOT n:Source RETURN p LIMIT 60;`
- **Kb_diabet -> RAG (Top 3 Citations)**:
  - `CHK_PDF_P5_1` (PDF): 5.1. Lịch sàng lọc biến chứng mạch máu nhỏ - mạch máu lớn và chăm sóc bàn chân — `Tai_lieu_Lam_sang_Dai_thao_duong_BYT_5481_ADA.pdf - Trang 5`
  - `VINMEC_O2` (WEB): Biến chứng cấp tính và mạn tính theo hướng dẫn Vinmec — `https://www.vinmec.com/vie/benh/tieu-duong-tuyp-2-3042`
  - `WHO_S1` (WEB): Dịch tễ học toàn cầu và tác động tăng đường huyết (WHO Fact Sheet) — `https://www.who.int/news-room/fact-sheets/detail/diabetes`

## 4. Kiểm chứng ghi ngược `RAG -> Kb_diabet` (`:RAG_LINKED_TO`)
- Kết quả test feedback: `{"status": "linked", "record": {"chunk_id": "WHO_S1", "entity_id": "INT_BP_LIPID", "confidence": 0.91, "reason": "Verified co-occurrence between cardiovascular mortality (~10% in WHO_S1) and BP/Lipid target control"}}`
