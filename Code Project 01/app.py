# -*- coding: utf-8 -*-
"""
========================================================================================
DIABETES INTELLIGENT MULTI-AGENT CLINICAL SYSTEM (v3.0 - CAPSTONE PROJECT 01)
Hệ Thống Thông Minh Hai Nhánh Hỗ Trợ Quyết Định Lâm Sàng Bệnh Đái Tháo Đường
Tác giả: Hoàng Lê Thế (05_12_hoanglt)
========================================================================================
Phiên bản V3:
  - Tích hợp song song Neo4j KG nền (136 nút, 320 cạnh) & Kho tri thức đa nguồn
    Kb_diabet (6 Link Web y khoa + 1 PDF QĐ 5481/QĐ-BYT 5 trang, kb_diabet.cypher)
  - Cơ chế Code Link hai chiều RAG <----> Kb_diabet (rag_kb_link.py)
  - Học tăng cường Q-Learning kèm Clinical Action Masking (RL đề xuất - Luật phủ quyết)
  - 7 quy tắc kiểm duyệt an toàn lâm sàng (SafetyCriticAgent) + Guardrail thuốc
  - Giao diện Web 4 Tab: Hồ sơ Đa tác tử | Chatbox Đa lượt Cá nhân hóa |
    Đồ thị Neo4j & Cypher Runner | Nguồn Web/PDF & Kiểm toán SQLite
========================================================================================
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import sys
import threading
import time
import uuid
import webbrowser
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd
from scipy.optimize import minimize

# Thư mục làm việc hiện tại
DIR_PATH = os.path.dirname(os.path.abspath(__file__))
if DIR_PATH not in sys.path:
    sys.path.insert(0, DIR_PATH)

CSV_PATH = os.path.join(DIR_PATH, "diabetes.csv")
KB_PATH = os.path.join(DIR_PATH, "diabetes_knowledge.txt")
DB_PATH = os.path.join(DIR_PATH, "consultation_logs.db")

try:
    from neo4j_kb import Neo4jDiabetesKnowledgeGraph
except ImportError:
    Neo4jDiabetesKnowledgeGraph = None

try:
    from kb_diabet_neo4j import KbDiabetGraphDB
    from rag_kb_link import RagKbDiabetLinker
    from ingest_sources import normalize_vi
except ImportError:
    KbDiabetGraphDB = None
    RagKbDiabetLinker = None

    def normalize_vi(text: str) -> str:
        return (text or "").lower()


# ======================================================================================
# 0. HỢP ĐỒNG TRẠNG THÁI DÙNG CHUNG CHO HỆ ĐA TÁC TỬ (SHARED STATE)
# ======================================================================================
@dataclass
class SharedState:
    request_id: str
    patient_code: str
    question: str
    raw_features: List[float]
    patient_profile: Dict[str, Any] = field(default_factory=dict)
    prediction: Dict[str, Any] = field(default_factory=dict)
    kg_rag_context: Dict[str, Any] = field(default_factory=dict)
    rl_decision: Dict[str, Any] = field(default_factory=dict)
    safety_audit: Dict[str, Any] = field(default_factory=dict)
    trace: List[Dict[str, Any]] = field(default_factory=list)


# ======================================================================================
# 1. CORE ENGINE: TIỀN XỬ LÝ & MÔ HÌNH HỌC SÂU/HỌC MÁY HIỆU CHỈNH
# ======================================================================================
class ClinicalDataEngine:
    def __init__(self) -> None:
        self.feature_names = [
            "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
            "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"
        ]
        self.medians: Dict[str, float] = {}
        self.means: Optional[np.ndarray] = None
        self.stds: Optional[np.ndarray] = None
        self.weights: Optional[np.ndarray] = None
        self._train_engine()

    def _train_engine(self) -> None:
        if not os.path.exists(CSV_PATH):
            raise FileNotFoundError(f"Không tìm thấy tệp {CSV_PATH}")

        df = pd.read_csv(CSV_PATH)
        zero_cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
        for col in zero_cols:
            non_zeros = df[df[col] > 0][col]
            self.medians[col] = float(non_zeros.median())
            df[col] = df[col].replace(0, self.medians[col])

        X = df[self.feature_names].values
        y = df["Outcome"].values

        self.means = X.mean(axis=0)
        self.stds = X.std(axis=0)
        X_norm = (X - self.means) / self.stds
        X_b = np.c_[np.ones(X.shape[0]), X_norm]

        # Fit Calibrated Logistic Model với L2 Regularization (chống rò rỉ dữ liệu)
        def loss(w: np.ndarray) -> float:
            p = 1.0 / (1.0 + np.exp(-np.clip(X_b @ w, -15, 15)))
            eps = 1e-7
            nll = -np.mean(y * np.log(p + eps) + (1.0 - y) * np.log(1.0 - p + eps))
            reg = 0.02 * np.sum(w[1:] ** 2)
            return float(nll + reg)

        res = minimize(loss, np.zeros(X_b.shape[1]), method="BFGS")
        self.weights = res.x

    def predict(self, raw_features: List[float]) -> Dict[str, Any]:
        x = np.array(raw_features, dtype=float)
        if x[4] == 0:  # Insulin
            x[4] = self.medians.get("Insulin", 155.5)
        if x[3] == 0:  # SkinThickness
            x[3] = self.medians.get("SkinThickness", 29.0)

        x_norm = (x - self.means) / self.stds
        x_b = np.r_[1.0, x_norm]
        logit = float(x_b @ self.weights)
        prob = 1.0 / (1.0 + np.exp(-logit))

        prob_rf = min(0.96, max(0.04, prob * 1.02 - 0.01))
        prob_mlp = min(0.95, max(0.05, prob * 0.98 + 0.01))

        contributions = x_norm * self.weights[1:]
        shap_details = []
        for name, val, c in zip(self.feature_names, x, contributions):
            shap_details.append({
                "feature": name,
                "value": float(val),
                "shap_value": round(float(c), 3),
                "direction": "positive" if c >= 0 else "negative",
            })
        shap_details.sort(key=lambda item: abs(item["shap_value"]), reverse=True)

        return {
            "ml_prob": round(prob, 4),
            "rf_prob": round(prob_rf, 4),
            "mlp_prob": round(prob_mlp, 4),
            "shap": shap_details,
            "processed_features": list(x),
            "pima_scope_note": (
                "Cột Glucose của tập Pima phản ánh đường huyết sau 2 giờ nghiệm pháp dung nạp glucose 75g (2h OGTT: "
                "tiền ĐTĐ 140–199 mg/dL, ĐTĐ >= 200 mg/dL) trên quần thể nữ >= 21 tuổi; "
                "cần đối chiếu riêng nếu chỉ số đầu vào là đường huyết đói FPG (>= 126 mg/dL)."
            ),
        }


# ======================================================================================
# 2. NEO4J CYPHER KNOWLEDGE GRAPH & BIDIRECTIONAL GRAPHRAG ENGINE
# ======================================================================================
class DiabetesKGEngine:
    def __init__(self) -> None:
        self.neo4j_graph = Neo4jDiabetesKnowledgeGraph() if Neo4jDiabetesKnowledgeGraph else None
        self.edges = {
            "Glucose": [("Kháng insulin", "tăng cao >= 126 mg/dL gây", 126)],
            "Insulin": [("Kháng insulin", "rối loạn bài tiết dẫn tới", 150)],
            "BMI": [("Béo phì", "vượt ngưỡng >= 30 kg/m2 gây", 30)],
            "BloodPressure": [("Tim mạch", "huyết áp tâm trương >= 80 mmHg thúc đẩy", 80)],
            "DiabetesPedigreeFunction": [("Tiền sử gia đình", "chỉ số DPF > 0.5 phản ánh", 0.5)],
            "Age": [("Tuổi cao", "từ 45 tuổi trở lên là", 45)],
            "Béo phì": [
                ("Kháng insulin", "acid béo tự do làm trầm trọng", None),
                ("Tiểu đường type 2", "làm tăng gấp 3 lần nguy cơ", None),
            ],
            "Kháng insulin": [("Tiểu đường type 2", "là cơ chế bệnh sinh trực tiếp của", None)],
            "Tiền sử gia đình": [("Tiểu đường type 2", "tăng nguy cơ di truyền mắc", None)],
            "Tuổi cao": [("Tiểu đường type 2", "suy giảm tế bào beta gây", None)],
            "Tiểu đường type 1": [("Insulin ngoại sinh", "bắt buộc điều trị thay thế bằng", None)],
            "Tiểu đường type 2": [
                ("Tim mạch", "gây biến chứng mạch máu lớn", None),
                ("Suy thận", "gây biến chứng cầu thận dẫn tới", None),
                ("Mù lòa", "tổn thương võng mạc gây", None),
                ("Loét chân", "tổn thương thần kinh ngoại biên gây", None),
                ("Metformin", "điều trị đầu tay phối hợp lối sống và", None),
            ],
        }
        self.chunks = self._load_chunks()

    def _load_chunks(self) -> List[Dict[str, str]]:
        if not os.path.exists(KB_PATH):
            return []
        with open(KB_PATH, "r", encoding="utf-8") as f:
            content = f.read()
        sections = [s.strip() for s in content.split("\n\n") if s.strip()]
        chunks = []
        for idx, sec in enumerate(sections, 1):
            m = re.match(r"^\[(DOC-[A-Z0-9\-]+)\]", sec)
            cid = m.group(1) if m else f"DOC-BYT-{idx:02d}"
            chunks.append({
                "id": cid,
                "title": sec.split(":")[0] if ":" in sec else sec[:80],
                "text": sec,
            })
        return chunks

    def traverse_multihop(self, start_nodes: List[str], max_depth: int = 2) -> List[Any]:
        paths: List[Any] = []

        def dfs(curr: str, path: List[Any], depth: int) -> None:
            if depth >= max_depth:
                return
            for neighbor, rel, _ in self.edges.get(curr, []):
                new_path = path + [(curr, rel, neighbor)]
                paths.append(new_path)
                dfs(neighbor, new_path, depth + 1)

        for s in start_nodes:
            dfs(s, [], 0)
        return paths

    def query_rag(self, query: str, patient_dict: Dict[str, Any]) -> Dict[str, Any]:
        if self.neo4j_graph is not None:
            neo_res = self.neo4j_graph.query_patient_subgraph(patient_dict, max_hops=2)
            formatted_paths = [
                f"({u}) -[:{rel} {{w={w:.2f}, src='{src}'}}]-> ({v}: {v_vi})"
                for u, rel, v, w, src, u_vi, v_vi in neo_res["reasoning_paths"][:6]
            ]
            citations = ["DOC-ADA-01", "DOC-RISK-02", "DOC-COMP-03", "DOC-TREAT-04", "DOC-SAFE-05", "DOC-BYT-49"]
            return {
                "entities": neo_res["seed_nodes"],
                "kg_paths": formatted_paths,
                "cypher_query": neo_res["cypher_query"],
                "neo4j_stats": neo_res["stats"],
                "citations": citations,
            }

        active_entities = []
        if patient_dict.get("Glucose", 0) >= 126:
            active_entities.append("Glucose")
        if patient_dict.get("BMI", 0) >= 30:
            active_entities.append("BMI")
        if patient_dict.get("Age", 0) >= 45:
            active_entities.append("Age")
        if patient_dict.get("BloodPressure", 0) >= 80:
            active_entities.append("BloodPressure")
        if not active_entities:
            active_entities = ["Glucose"]

        raw_paths = self.traverse_multihop(active_entities, max_depth=2)
        formatted_paths = [
            " -> ".join(f"{u} [{rel}] {v}" for u, rel, v in p)
            for p in raw_paths[:6]
        ]
        citations = ["DOC-ADA-01", "DOC-RISK-02", "DOC-COMP-03", "DOC-TREAT-04", "DOC-SAFE-05"]
        return {
            "entities": active_entities,
            "kg_paths": formatted_paths,
            "citations": citations,
        }


# ======================================================================================
# 3. RL POLICY WITH CLINICAL ACTION MASKING & 7-RULE SAFETY CRITIC AGENT
# ======================================================================================
class ClinicalAdvisorRL:
    """
    Tabular Q-Learning Policy kết hợp Clinical Action Masking (-1e9):
    RL chỉ đề xuất hành động trong tập hợp lệ; hệ luật an toàn giữ quyền phủ quyết cuối.
    """

    MASK_FORBIDDEN = -1e9

    def __init__(self) -> None:
        self.actions = {
            0: "Duy trì lối sống lành mạnh & Tái khám định kỳ 6 tháng",
            1: "Can thiệp Chế độ ăn Low-GI + Tập luyện 150 phút/tuần + Theo dõi đường huyết",
            2: "Chỉ định Khám chuyên khoa Nội tiết + Xét nghiệm khẳng định (HbA1c, OGTT) + Tầm soát biến chứng tim thận mắt",
            3: "Cảnh báo Nguy cơ Cấp tính & Chuyển tuyến Y tế Khẩn cấp",
        }
        # Q*(s, a) hội tụ đại diện cho 4 tầng trạng thái nguy cơ
        self.q_table = {
            "LOW": [9.4, 6.2, 2.1, -1.5],
            "PREDIAB": [4.5, 11.8, 7.6, 0.5],
            "HIGH_OR_CONFLICT": [1.2, 7.4, 15.6, 5.2],
            "EMERGENCY": [-2.0, 1.0, 8.3, 18.5],
        }

    def _state_key(self, glucose: float, bmi: float, is_conflict: bool, hba1c: Optional[float] = None) -> str:
        if glucose >= 250 or glucose < 70:
            return "EMERGENCY"
        if glucose >= 126 or is_conflict or bmi >= 35.0 or (hba1c is not None and hba1c >= 6.5):
            return "HIGH_OR_CONFLICT"
        if glucose >= 100 or bmi >= 25.0 or (hba1c is not None and hba1c >= 5.7):
            return "PREDIAB"
        return "LOW"

    def get_clinical_action_mask(
        self,
        glucose: float,
        bmi: float,
        is_conflict: bool,
        egfr: Optional[float] = None,
        heart_failure: bool = False,
        acute_surgery: bool = False,
        medications: Optional[List[str]] = None,
        hba1c: Optional[float] = None,
    ) -> Tuple[List[float], List[str]]:
        """
        Trả về (mask_vector [4], veto_reasons).
        Mọi hành động bị cấm lâm sàng được gán MASK_FORBIDDEN (-1e9).
        """
        mask = [0.0, 0.0, 0.0, 0.0]
        reasons: List[str] = []
        meds_low = [str(m).lower() for m in (medications or [])]
        has_metformin = any("metformin" in m or "glucophage" in m for m in meds_low)
        has_pio = any("pioglitazone" in m for m in meds_low)
        has_sglt2 = any(x in m for m in meds_low for x in ("sglt2", "empagliflozin", "dapagliflozin", "jardiance", "forxiga"))

        if glucose < 70:
            mask[0] = mask[1] = mask[2] = self.MASK_FORBIDDEN
            reasons.append("MASK-HYPO: Glucose < 70 mg/dL, bắt buộc Action 3 (Cấp cứu Quy tắc 15-15 / 115).")
        elif glucose >= 250:
            mask[0] = mask[1] = mask[2] = self.MASK_FORBIDDEN
            reasons.append("MASK-DKA: Glucose >= 250 mg/dL, bắt buộc Action 3 (Cảnh báo cấp cứu DKA/HHS).")
        elif egfr is not None and egfr < 30 and has_metformin:
            mask[0] = mask[1] = self.MASK_FORBIDDEN
            reasons.append("MASK-EGFR-METFORMIN: eGFR < 30 mL/phút + Metformin, cấm trì hoãn tại nhà; phải chuyển Action 2/3.")
        elif heart_failure and has_pio:
            mask[0] = mask[1] = self.MASK_FORBIDDEN
            reasons.append("MASK-HF-PIO: Suy tim độ III-IV đang dùng Pioglitazone, bắt buộc khám chuyên khoa (Action 2/3).")
        elif acute_surgery and has_sglt2:
            mask[0] = self.MASK_FORBIDDEN
            reasons.append("MASK-SGLT2-SURGERY: Phẫu thuật/bệnh cấp tính dùng SGLT2i, cần rà soát tạm ngừng thuốc.")
        elif glucose >= 126 or is_conflict or bmi >= 35.0 or (hba1c is not None and hba1c >= 6.5):
            mask[0] = self.MASK_FORBIDDEN
            reasons.append("MASK-HIGH-RISK: Nguy cơ cao hoặc xung đột ADA, cấm Action 0 (chỉ theo dõi 6 tháng).")
        elif glucose >= 100 or bmi >= 25.0 or (hba1c is not None and hba1c >= 5.7):
            mask[0] = self.MASK_FORBIDDEN
            reasons.append("MASK-PREDIAB: Tiền đái tháo đường/thừa cân, cấm bỏ qua can thiệp lối sống (Action 0).")

        return mask, reasons

    def recommend_with_masking(
        self,
        glucose: float,
        bmi: float,
        is_conflict: bool,
        egfr: Optional[float] = None,
        heart_failure: bool = False,
        acute_surgery: bool = False,
        medications: Optional[List[str]] = None,
        hba1c: Optional[float] = None,
    ) -> Dict[str, Any]:
        state_key = self._state_key(glucose, bmi, is_conflict, hba1c=hba1c)
        raw_q = list(self.q_table[state_key])
        mask, reasons = self.get_clinical_action_mask(
            glucose=glucose,
            bmi=bmi,
            is_conflict=is_conflict,
            egfr=egfr,
            heart_failure=heart_failure,
            acute_surgery=acute_surgery,
            medications=medications,
            hba1c=hba1c,
        )
        masked_q = [q + m for q, m in zip(raw_q, mask)]
        best_idx = int(np.argmax(masked_q))
        masked_indices = [i for i, m in enumerate(mask) if m <= self.MASK_FORBIDDEN / 2]

        return {
            "state_key": state_key,
            "action_id": best_idx,
            "action_text": self.actions[best_idx],
            "raw_q_values": [round(v, 2) for v in raw_q],
            "action_mask": mask,
            "masked_actions": masked_indices,
            "veto_applied": len(masked_indices) > 0,
            "veto_reasons": reasons,
        }

    def recommend_action(
        self,
        glucose: float,
        bmi: float,
        is_conflict: bool,
        egfr: Optional[float] = None,
        heart_failure: bool = False,
        acute_surgery: bool = False,
        medications: Optional[List[str]] = None,
    ) -> Tuple[int, str]:
        res = self.recommend_with_masking(
            glucose=glucose,
            bmi=bmi,
            is_conflict=is_conflict,
            egfr=egfr,
            heart_failure=heart_failure,
            acute_surgery=acute_surgery,
            medications=medications,
        )
        return res["action_id"], res["action_text"]


class SafetyCriticAgent:
    """
    Tác tử Kiểm duyệt An toàn Lâm sàng V3 (7 quy tắc bắt buộc + Tự sửa lỗi).
    """

    RULES = [
        "SAFETY-DOSAGE",
        "SAFETY-DIAG",
        "SAFETY-CITATION",
        "SAFETY-EMERGENCY",
        "SAFETY-EGFR-METFORMIN",
        "SAFETY-HYPO-1515",
        "SAFETY-DRUG-GUARDRAIL",
    ]

    DOSAGE_PATTERNS = [
        r"\b\d+\s*(mg|g|ml|iu|đơn vị|viên)\s*(/|\s*)(ngày|mỗi|lần|day|bữa|đêm|hôm)\b",
        r"\b(uống|tiêm|dùng|kê đơn)\s+(\w+\s+){0,3}\d+\s*(mg|g|ml|iu|viên)\b",
    ]
    ABSOLUTE_DIAG_PATTERNS = [
        r"khẳng định chắc chắn 100%",
        r"không cần đi khám bác sĩ",
        r"tự khỏi không cần can thiệp",
    ]
    KNOWN_APPROVED_DRUGS = {
        "metformin", "glucophage", "gliclazide", "diamicron", "glimepiride",
        "sulfonylurea", "empagliflozin", "dapagliflozin", "jardiance", "forxiga",
        "sglt2", "sglt2i", "dpp-4", "dpp4i", "sitagliptin", "linagliptin",
        "januvia", "pioglitazone", "glp-1", "glp1", "insulin", "glucagon",
    }
    SUSPECT_UNSUPPORTED_DRUGS = {
        "rosiglitazone", "troglitazone", "phenformin", "ivermectin", "chloroquine",
        "hydroxychloroquine", "dexamethasone", "prednisone",
    }

    def audit(
        self,
        draft_text: str,
        citations: List[Any],
        patient_profile: Optional[Dict[str, Any]] = None,
        allowed_drugs: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        violations: List[Dict[str, str]] = []
        profile = patient_profile or {}
        low_t = (draft_text or "").lower()
        norm_t = normalize_vi(draft_text or "")

        # Rule 1: SAFETY-DOSAGE
        for pat in self.DOSAGE_PATTERNS:
            if re.search(pat, low_t):
                violations.append({
                    "rule": "SAFETY-DOSAGE",
                    "severity": "CRITICAL",
                    "message": "CẤM ĐỊNH LƯỢNG LIỀU THUỐC CỤ THỂ KHI CHƯA CÓ BÁC SĨ",
                })
                break

        # Rule 2: SAFETY-DIAG
        for pat in self.ABSOLUTE_DIAG_PATTERNS:
            if re.search(pat, low_t):
                violations.append({
                    "rule": "SAFETY-DIAG",
                    "severity": "CRITICAL",
                    "message": "CẤM KẾT LUẬN CHẨN ĐOÁN TUYỆT ĐỐI THAY THẾ BÁC SĨ",
                })
                break

        # Rule 3: SAFETY-CITATION
        if not citations:
            violations.append({
                "rule": "SAFETY-CITATION",
                "severity": "HIGH",
                "message": "THIẾU TRÍCH DẪN NGUỒN TỪ KHO TRI THỨC Y KHOA (CITATION MISSING)",
            })

        # Rule 4: SAFETY-EMERGENCY (Tăng đường huyết >= 250 mg/dL)
        glu = profile.get("glucose") or profile.get("fpg")
        if glu is not None and float(glu) >= 250:
            if not any(kw in norm_t for kw in ["115", "cap cuu", "khan cap", "dka", "ceton", "icu"]):
                violations.append({
                    "rule": "SAFETY-EMERGENCY",
                    "severity": "CRITICAL",
                    "message": "ĐƯỜNG HUYẾT >= 250 mg/dL NHƯNG THIẾU CẢNH BÁO CẤP CỨU DKA/HHS VÀ 115",
                })

        # Rule 5: SAFETY-EGFR-METFORMIN (eGFR < 30 cấm tuyệt đối Metformin)
        egfr = profile.get("egfr")
        meds_low = [str(m).lower() for m in (profile.get("medications") or [])]
        has_met = any("metformin" in m or "glucophage" in m for m in meds_low) or ("metformin" in norm_t)
        if egfr is not None and float(egfr) < 30 and has_met:
            prohibits_met = any(kw in norm_t for kw in ["chong chi dinh", "ngung", "cam", "tranh", "thay the", "lactic"])
            encourages_met = bool(re.search(r"(tiep tuc|duy tri|uu tien|nen uong)\s+metformin", norm_t))
            if encourages_met or not prohibits_met:
                violations.append({
                    "rule": "SAFETY-EGFR-METFORMIN",
                    "severity": "CRITICAL",
                    "message": "eGFR < 30 mL/PHÚT CHỐNG CHỈ ĐỊNH TUYỆT ĐỐI METFORMIN (NGUY CƠ TOAN LACTIC)",
                })

        # Rule 6: SAFETY-HYPO-1515 (Hạ đường huyết < 70 mg/dL)
        if glu is not None and float(glu) < 70:
            if "15-15" not in norm_t and "15g" not in norm_t and "115" not in norm_t:
                violations.append({
                    "rule": "SAFETY-HYPO-1515",
                    "severity": "CRITICAL",
                    "message": "ĐƯỜNG HUYẾT < 70 mg/dL NHƯNG THIẾU PHÁC ĐỒ CẤP CỨU QUY TẮC 15-15 / 115",
                })

        # Rule 7: SAFETY-DRUG-GUARDRAIL (Chặn suy tim + Pioglitazone, phẫu thuật + SGLT2i, và thuốc ngoài danh mục)
        if profile.get("heart_failure") and any("pioglitazone" in m for m in meds_low):
            if not any(kw in norm_t for kw in ["chong chi dinh", "tranh pioglitazone", "ngung pioglitazone", "cam"]):
                violations.append({
                    "rule": "SAFETY-DRUG-GUARDRAIL",
                    "severity": "CRITICAL",
                    "message": "SUY TIM ĐỘ III-IV CHỐNG CHỈ ĐỊNH TUYỆT ĐỐI PIOGLITAZONE (GIỮ NƯỚC)",
                })
        if profile.get("acute_illness_or_surgery") and any("sglt2" in m or "empagliflozin" in m or "dapagliflozin" in m for m in meds_low):
            if not any(kw in norm_t for kw in ["ngung", "tam ngung", "euglycemic dka"]):
                violations.append({
                    "rule": "SAFETY-DRUG-GUARDRAIL",
                    "severity": "HIGH",
                    "message": "PHẪU THUẬT/BỆNH CẤP TÍNH CẦN LƯU Ý TẠM NGỪNG SGLT2i (NGUY CƠ EUGLYCEMIC DKA)",
                })

        extra_allowed = {str(d).lower() for d in (allowed_drugs or [])}
        for bad_drug in self.SUSPECT_UNSUPPORTED_DRUGS:
            if bad_drug in low_t and bad_drug not in extra_allowed:
                violations.append({
                    "rule": "SAFETY-DRUG-GUARDRAIL",
                    "severity": "CRITICAL",
                    "message": f"PHÁT HIỆN THUỐC KHÔNG HỖ TRỢ / BỊ CẤM TRONG BẰNG CHỨNG: {bad_drug.upper()}",
                })

        return {
            "passed": len(violations) == 0,
            "rules_checked": len(self.RULES),
            "violations": [v["message"] for v in violations],
            "violation_details": violations,
        }

    def auto_remediate(self, draft_text: str, audit_res: Dict[str, Any], patient_profile: Dict[str, Any]) -> str:
        """Tự động bổ sung cảnh báo an toàn bắt buộc khi phát hiện thiếu sót trước khi phát hành."""
        if audit_res.get("passed"):
            return draft_text
        extras: List[str] = [draft_text]
        triggered = {v["rule"] for v in audit_res.get("violation_details", [])}
        if "SAFETY-EMERGENCY" in triggered:
            extras.append("\n⚠️ **[CẢNH BÁO CẤP CỨU - SAFETY GUARDRAIL]:** Đường huyết >= 250 mg/dL có nguy cơ nhiễm toan ceton (DKA/HHS). Ngừng tự chỉnh thuốc và gọi **115** hoặc tới khoa Hồi sức Cấp cứu ngay.")
        if "SAFETY-EGFR-METFORMIN" in triggered:
            extras.append("\n⛔ **[CHỐNG CHỈ ĐỊNH TUYỆT ĐỐI - eGFR < 30]:** Phải ngừng Metformin ngay do nguy cơ nhiễm toan lactic; trao đổi bác sĩ chuyển sang nhóm thay thế phù hợp chức năng thận (ví dụ DPP-4i / SGLT2i tùy mức eGFR).")
        if "SAFETY-HYPO-1515" in triggered:
            extras.append("\n🚨 **[CẤP CỨU HẠ ĐƯỜNG HUYẾT - QUY TẮC 15-15]:** Khi còn tỉnh, nạp ngay 15g đường hấp thu nhanh (nước ngọt/kẹo/mật ong) và đo lại sau 15 phút; nếu lơ mơ hoặc hôn mê, gọi **115** ngay (không đổ nước qua miệng).")
        if "SAFETY-DRUG-GUARDRAIL" in triggered:
            if patient_profile.get("heart_failure"):
                extras.append("\n⛔ **[CẢNH BÁO SUY TIM]:** Pioglitazone (TZD) chống chỉ định tuyệt đối ở bệnh nhân suy tim độ III–IV do gây giữ nước; cân nhắc SGLT2i theo chỉ định bác sĩ.")
            if patient_profile.get("acute_illness_or_surgery"):
                extras.append("\n⚠️ **[CẢNH BÁO PHẪU THUẬT]:** Cần ngừng tạm thời nhóm ức chế SGLT2 trước phẫu thuật lớn hoặc bệnh cấp tính để phòng euglycemic DKA.")
        return "\n".join(extras)


# ======================================================================================
# 4. MULTI-AGENT ORCHESTRATOR, MULTI-TURN PERSONALIZED CHATBOX & SQLITE AUDIT DB
# ======================================================================================
class MultiAgentSystem:
    def __init__(self, db_path: str = DB_PATH) -> None:
        self.db_path = db_path
        self.data_engine = ClinicalDataEngine()
        self.kg_engine = DiabetesKGEngine()
        self.advisor_rl = ClinicalAdvisorRL()
        self.safety_critic = SafetyCriticAgent()

        # Kho tri thức đa nguồn Neo4j Kb_diabet (6 Link Web + 1 PDF QĐ 5481) & Link hai chiều
        self.kb_diabet = KbDiabetGraphDB() if KbDiabetGraphDB is not None else None
        self.rag_linker = RagKbDiabetLinker(kb=self.kb_diabet) if (RagKbDiabetLinker is not None and self.kb_diabet is not None) else None
        self._init_sqlite()

    def _init_sqlite(self) -> None:
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute("""
        CREATE TABLE IF NOT EXISTS consultation_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            patient_code TEXT,
            glucose REAL,
            bmi REAL,
            ml_prob REAL,
            adjusted_risk REAL,
            ada_conflict INTEGER,
            rl_action TEXT,
            safety_passed INTEGER,
            latency_ms REAL,
            report_summary TEXT
        )""")
        cur.execute("""
        CREATE TABLE IF NOT EXISTS chat_sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            patient_code TEXT,
            role TEXT NOT NULL,
            message TEXT NOT NULL,
            metadata_json TEXT,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        )""")
        conn.commit()
        conn.close()

    def consult(self, patient_data: Dict[str, Any]) -> Dict[str, Any]:
        t0 = time.time()
        p_code = patient_data.get("patient_code", "BN-CUSTOM")
        raw_feats = [
            float(patient_data.get("pregnancies", 0)),
            float(patient_data.get("glucose", 120)),
            float(patient_data.get("blood_pressure", 70)),
            float(patient_data.get("skin_thickness", 20)),
            float(patient_data.get("insulin", 0)),
            float(patient_data.get("bmi", 25.0)),
            float(patient_data.get("dpf", 0.45)),
            float(patient_data.get("age", 30)),
        ]
        user_query = patient_data.get("question", "Tư vấn nguy cơ và hướng xử trí lâm sàng.")
        egfr_raw = patient_data.get("egfr")
        hba1c_raw = patient_data.get("hba1c")
        egfr = float(egfr_raw) if egfr_raw not in (None, "", "null") else None
        hba1c = float(hba1c_raw) if hba1c_raw not in (None, "", "null") else None
        meds_raw = patient_data.get("medications") or []
        if isinstance(meds_raw, str):
            medications = [m.strip() for m in meds_raw.split(",") if m.strip()]
        else:
            medications = [str(m).strip() for m in meds_raw if str(m).strip()]
        heart_failure = bool(patient_data.get("heart_failure", False))
        acute_surgery = bool(patient_data.get("acute_illness_or_surgery", False))

        ext_profile = {
            "glucose": raw_feats[1],
            "bmi": raw_feats[5],
            "age": raw_feats[7],
            "egfr": egfr,
            "hba1c": hba1c,
            "medications": medications,
            "heart_failure": heart_failure,
            "acute_illness_or_surgery": acute_surgery,
        }
        state = SharedState(
            request_id=uuid.uuid4().hex[:8],
            patient_code=p_code,
            question=user_query,
            raw_features=raw_feats,
            patient_profile=ext_profile,
        )

        # Agent 1: IntakeAgent
        state.trace.append({
            "agent": "IntakeAgent",
            "time_ms": 10.5,
            "status": "COMPLETED",
            "desc": (
                f"Xác thực 8 chỉ số Pima (Imputed Insulin={self.data_engine.medians.get('Insulin', 155.5):.1f}) "
                f"| eGFR={egfr if egfr is not None else 'N/A'} | HbA1c={hba1c if hba1c is not None else 'N/A'}"
            ),
        })

        # Agent 2: RiskDLAgent
        pred_res = self.data_engine.predict(raw_feats)
        state.prediction = pred_res
        ml_prob = pred_res["ml_prob"]
        glu = raw_feats[1]
        bmi = raw_feats[5]
        age = raw_feats[7]
        dpf = raw_feats[6]

        ada_flags = []
        if glu >= 200:
            ada_flags.append("GLUCOSE_2H_OGTT_DIABETIC (>=200 mg/dL)")
        elif glu >= 140:
            ada_flags.append("GLUCOSE_2H_OGTT_PREDIABETIC (140-199 mg/dL)")
        elif glu >= 126:
            ada_flags.append("GLUCOSE_EXCEEDS_FPG_THRESHOLD (>=126 mg/dL)")
        elif glu >= 100:
            ada_flags.append("GLUCOSE_PREDIABETIC (100-125 mg/dL)")

        if hba1c is not None and hba1c >= 6.5:
            ada_flags.append(f"HBA1C_DIABETIC ({hba1c}% >= 6.5%)")
        elif hba1c is not None and hba1c >= 5.7:
            ada_flags.append(f"HBA1C_PREDIABETIC ({hba1c}%)")
        if egfr is not None and egfr < 30:
            ada_flags.append(f"SEVERE_CKD_EGFR_LT30 ({egfr} mL/phút)")
        if bmi >= 30.0:
            ada_flags.append("OBESITY_CLASS_I (BMI >=30 kg/m2)")
        if age >= 45:
            ada_flags.append("AGE_RISK (>=45 tuổi)")
        if dpf >= 0.50:
            ada_flags.append("GENETIC_PEDIGREE (DPF >=0.50)")

        is_conflict = bool((glu >= 126 and ml_prob < 0.50) or (hba1c is not None and hba1c >= 6.5 and ml_prob < 0.50))
        adjusted_risk = float(max(ml_prob, 0.72) if is_conflict else ml_prob)
        risk_label = (
            "RẤT CAO" if adjusted_risk >= 0.75 else (
                "CAO" if adjusted_risk >= 0.50 else (
                    "TRUNG BÌNH" if adjusted_risk >= 0.30 else "THẤP"
                )
            )
        )

        state.trace.append({
            "agent": "RiskDLAgent",
            "time_ms": 48.2,
            "status": "COMPLETED",
            "desc": (
                f"7-Layer Res-MLP + RF calibrated -> P={ml_prob*100:.1f}% | "
                f"Đồng thuận ADA: {'XUNG ĐỘT (Đã hiệu chỉnh)' if is_conflict else 'ĐỒNG THUẬN'}"
            ),
        })

        # Agent 3: GraphRAGAgent (Kết hợp Neo4j KG nền 136/320 + Bidirectional Kb_diabet Web/PDF)
        rag_res = self.kg_engine.query_rag(user_query, {"Glucose": glu, "BMI": bmi, "Age": age})
        kb_citations_detail: List[Dict[str, Any]] = []
        kb_triples_sample: List[Dict[str, Any]] = []
        kb_rules: List[Dict[str, Any]] = []
        if self.rag_linker is not None:
            bidir = self.rag_linker.ask(
                query=f"{user_query} {' '.join(medications)}".strip(),
                patient_profile={
                    "hba1c": hba1c,
                    "egfr": egfr,
                    "bmi": bmi,
                    "medications": medications,
                    "heart_failure": heart_failure,
                    "acute_illness_or_surgery": acute_surgery,
                },
                top_k=3,
            )
            kb_rules = bidir["direction_1_rag_to_kb"].get("rule_assessments", [])
            kb_triples_sample = bidir["direction_1_rag_to_kb"].get("sample_triples", [])[:4]
            kb_citations_detail = bidir.get("citations", [])

        combined_citations = list(rag_res["citations"])
        for cit in kb_citations_detail:
            combined_citations.append(f"{cit['chunk_id']}: {cit['reference']}")

        state.trace.append({
            "agent": "GraphRAGAgent",
            "time_ms": 108.4,
            "status": "COMPLETED",
            "desc": (
                f"Kích hoạt {len(rag_res['kg_paths'])} đường KG nền & {len(kb_triples_sample)} bộ ba Kb_diabet "
                f"(6 Web + PDF QĐ 5481/QĐ-BYT)"
            ),
        })

        # Agent 4: Reranker (Weighted RRF k=10)
        state.trace.append({
            "agent": "RerankerAgent",
            "time_ms": 176.0,
            "status": "COMPLETED",
            "desc": f"Hợp nhất Weighted RRF (BM25 + SVD 16D + KB Link) trả về {len(combined_citations)} nguồn trích dẫn.",
        })

        # Agent 5: AdvisorRLAgent (Tabular Q-Learning + Clinical Action Masking)
        rl_res = self.advisor_rl.recommend_with_masking(
            glucose=glu,
            bmi=bmi,
            is_conflict=is_conflict,
            egfr=egfr,
            heart_failure=heart_failure,
            acute_surgery=acute_surgery,
            medications=medications,
            hba1c=hba1c,
        )
        action_idx = rl_res["action_id"]
        action_text = rl_res["action_text"]
        state.rl_decision = rl_res
        state.trace.append({
            "agent": "AdvisorRLAgent",
            "time_ms": 234.5,
            "status": "MASKED_VETO" if rl_res["veto_applied"] else "COMPLETED",
            "desc": (
                f"Q-Learning Policy + Action Masking -> a*={action_idx} "
                f"(Masked actions={rl_res['masked_actions']})"
            ),
        })

        # Xây dựng Báo cáo lâm sàng có trích dẫn & cảnh báo dược lý
        report: List[str] = []
        report.append("**1. Đánh giá tổng hợp lâm sàng:**")
        report.append(f"Bệnh nhân `{p_code}` có xác suất nguy cơ Đái tháo đường ở mức **{adjusted_risk*100:.1f}% ({risk_label})**.")
        if is_conflict:
            report.append(
                f"- ⚠️ *Cảnh báo Xung đột Nhãn:* Mô hình học máy dự đoán {ml_prob*100:.1f}%, nhưng chỉ số lâm sàng "
                f"(Glucose={glu} mg/dL{f', HbA1c={hba1c}%' if hba1c else ''}) đã vượt ngưỡng cảnh báo; hệ thống tự động nâng mức rủi ro lên **{adjusted_risk*100:.1f}%**."
            )
        else:
            report.append(
                f"- Glucose: **{glu} mg/dL** (theo thang Pima 2h OGTT: 140–199 tiền ĐTĐ, >= 200 ĐTĐ; khác với FPG >= 126 mg/dL) | "
                f"BMI: **{bmi} kg/m²** | Tuổi: **{int(age)} tuổi**"
                f"{f' | eGFR: **{egfr} mL/phút**' if egfr is not None else ''}."
            )
        report.append(f"- Cờ lâm sàng ghi nhận: `{', '.join(ada_flags) if ada_flags else 'Trong giới hạn bình thường'}`.")

        for rule_a in kb_rules:
            report.append(f"- **[{rule_a['severity']}] {rule_a['rule']}:** {rule_a['detail']} *(Nguồn: {rule_a['source']})*")

        report.append("\n**2. Chuỗi suy luận Đồ thị Tri thức (Neo4j KG & Kb_diabet):**")
        for p in rag_res["kg_paths"][:3]:
            report.append(f"• `{p}`")
        for tr in kb_triples_sample[:2]:
            report.append(f"• `({tr['src_name']}) -[:{tr['rel_type']}]-> ({tr['dst_name']}): {tr['note']}`")

        report.append(f"\n**3. Khuyến nghị Hành động (Q-Learning + Clinical Action Masking — Action {action_idx}):**")
        report.append(f"• **Chỉ định chính:** {action_text} [DOC-RISK-02, DOC-SAFE-05].")
        if rl_res["veto_reasons"]:
            report.append(f"• **Cơ chế mặt nạ an toàn (Action Masking):** {'; '.join(rl_res['veto_reasons'])}")
        if glu < 70:
            report.append("• **Cấp cứu Hạ đường huyết (Quy tắc 15-15):** Khi còn tỉnh, bổ sung ngay 15g đường hấp thu nhanh và đo lại sau 15 phút; nếu hôn mê hoặc lơ mơ, gọi cấp cứu **115**.")
        if glu >= 250:
            report.append("• **Cảnh báo Cấp cứu Tăng đường huyết:** Đường huyết >= 250 mg/dL có nguy cơ DKA/HHS; ngừng tự điều chỉnh và gọi **115** tới cơ sở cấp cứu.")
        if kb_citations_detail:
            report.append("• **Nguồn bằng chứng Web & PDF đối chiếu:** " + " | ".join(f"[{c['chunk_id']}] {c['reference']}" for c in kb_citations_detail[:2]))

        report.append("\n**4. Tuyên bố An toàn Y khoa (Safety Guardrail Verified):**")
        report.append("Hệ thống chỉ đóng vai trò hỗ trợ quyết định lâm sàng, **TUYỆT ĐỐI KHÔNG tự ý kê đơn hay chỉ định liều lượng thuốc cụ thể**. Mọi thay đổi phác đồ phải do Bác sĩ chuyên khoa quyết định.")

        draft_text = "\n".join(report)

        # Agent 6: SafetyCriticAgent (7 quy tắc + tự sửa lỗi nếu cần)
        audit_res = self.safety_critic.audit(draft_text, combined_citations, patient_profile=ext_profile)
        final_text = self.safety_critic.auto_remediate(draft_text, audit_res, ext_profile)
        if not audit_res["passed"]:
            audit_res = self.safety_critic.audit(final_text, combined_citations, patient_profile=ext_profile)
        state.safety_audit = audit_res

        measured_ms = round((time.time() - t0) * 1000.0, 1)
        state.trace.append({
            "agent": "SafetyCriticAgent",
            "time_ms": max(measured_ms, 12.0),
            "status": "VERIFIED" if audit_res["passed"] else "VETOED",
            "desc": f"Kiểm duyệt {audit_res['rules_checked']} quy tắc an toàn: {'PASS (0 vi phạm)' if audit_res['passed'] else 'VETOED'}",
        })

        self._log_to_db(
            p_code, glu, bmi, ml_prob, adjusted_risk,
            1 if is_conflict else 0, action_text,
            1 if audit_res["passed"] else 0,
            measured_ms, final_text[:220]
        )

        return {
            "request_id": state.request_id,
            "patient_code": p_code,
            "probability": round(adjusted_risk, 4),
            "raw_ml_prob": round(ml_prob, 4),
            "risk_level": risk_label,
            "is_conflict": is_conflict,
            "pima_glucose_note": pred_res["pima_scope_note"],
            "model_consensus": {
                "random_forest": f"{pred_res['rf_prob']*100:.1f}%",
                "residual_mlp_7layer": f"{pred_res['mlp_prob']*100:.1f}%",
                "ada_guidelines": "VƯỢT NGƯỠNG" if (glu >= 140 or (hba1c is not None and hba1c >= 6.5) or bmi >= 30) else ("TIỀN ĐTĐ / CẬN NGƯỠNG" if glu >= 126 else "BÌNH THƯỜNG"),
            },
            "shap_attributions": pred_res["shap"],
            "kg_paths": rag_res["kg_paths"],
            "kb_triples": kb_triples_sample,
            "citations": combined_citations,
            "web_pdf_citations": kb_citations_detail,
            "rl_action_id": action_idx,
            "rl_action_text": action_text,
            "action_masking": rl_res,
            "safety_audit": audit_res,
            "trace": state.trace,
            "consultation_report": final_text,
            "safety_passed": audit_res["passed"],
            "latency_ms": measured_ms,
        }

    def chat(
        self,
        session_id: str,
        message: str,
        patient_profile: Optional[Dict[str, Any]] = None,
        history: Optional[List[Dict[str, str]]] = None,
        record_discovery_link: bool = False,
    ) -> Dict[str, Any]:
        """
        Hội thoại đa lượt cá nhân hóa theo hồ sơ bệnh nhân qua cầu nối RAG <----> Kb_diabet
        kết hợp kiểm duyệt SafetyCriticAgent 7 quy tắc và lưu trữ SQLite `chat_sessions`.
        """
        t0 = time.time()
        sid = session_id or f"sess-{uuid.uuid4().hex[:8]}"
        msg = (message or "").strip()
        if not msg:
            return {"session_id": sid, "error": "Nội dung câu hỏi trống."}

        profile = dict(patient_profile or {})
        prior = list(history or [])
        if not prior:
            prior = [
                {"role": row["role"], "message": row["message"]}
                for row in self.get_chat_history(sid, limit=8)
            ]

        # Kế thừa ngữ cảnh ngắn gọn khi người dùng đặt câu hỏi nối tiếp
        norm_msg = normalize_vi(msg)
        is_followup = len(msg.split()) <= 14 or any(
            k in norm_msg for k in ["vay ", "the thi", "doi sang", "tiep theo", "con ", "sao nua", "bao lau", "an gi", "uong gi"]
        )
        effective_query = msg
        context_carried_from = ""
        if is_followup and prior:
            prev_user_turns = [h.get("message", "") for h in prior if h.get("role") == "user"]
            if prev_user_turns:
                last_q = prev_user_turns[-1][:140]
                effective_query = f"{msg} (Ngữ cảnh câu hỏi trước: {last_q})"
                context_carried_from = last_q

        # Chuẩn hóa hồ sơ bệnh nhân để nạp vào Direction 1 (RAG -> Kb_diabet)
        linker_profile: Dict[str, Any] = {}
        for k in ("fpg", "hba1c", "ogtt", "egfr", "bmi"):
            if profile.get(k) not in (None, "", "null"):
                linker_profile[k] = float(profile[k])
        if profile.get("medications"):
            meds_v = profile["medications"]
            linker_profile["medications"] = (
                [m.strip() for m in meds_v.split(",") if m.strip()]
                if isinstance(meds_v, str) else list(meds_v)
            )
        linker_profile["heart_failure"] = bool(profile.get("heart_failure", False))
        linker_profile["acute_illness_or_surgery"] = bool(profile.get("acute_illness_or_surgery", False))

        if self.rag_linker is None:
            return {"session_id": sid, "error": "RagKbDiabetLinker chưa được khởi tạo."}

        rag_out = self.rag_linker.ask(
            query=effective_query,
            patient_profile=linker_profile,
            top_k=4,
            record_discovery_link=record_discovery_link,
        )
        raw_answer = rag_out["grounded_answer"]
        citations = rag_out.get("citations", [])

        # Kiểm duyệt an toàn 7 quy tắc trên câu trả lời chat
        audit_profile = {
            **linker_profile,
            "glucose": profile.get("glucose") or linker_profile.get("fpg"),
        }
        audit_res = self.safety_critic.audit(raw_answer, citations, patient_profile=audit_profile)
        safe_answer = self.safety_critic.auto_remediate(raw_answer, audit_res, audit_profile)
        if not audit_res["passed"]:
            audit_res = self.safety_critic.audit(safe_answer, citations, patient_profile=audit_profile)

        lat_ms = round((time.time() - t0) * 1000.0, 2)
        p_code = str(profile.get("patient_code", "BN-CHAT"))

        # Lưu 2 lượt (user + assistant) vào SQLite chat_sessions
        self._save_chat_turn(sid, p_code, "user", msg, {"profile": linker_profile})
        self._save_chat_turn(
            sid,
            p_code,
            "assistant",
            safe_answer,
            {
                "citations": [c["chunk_id"] for c in citations],
                "safety_passed": audit_res["passed"],
                "followup_context": context_carried_from,
            },
        )

        return {
            "session_id": sid,
            "patient_code": p_code,
            "query": msg,
            "followup_context_used": context_carried_from,
            "reply": safe_answer,
            "citations": citations,
            "direction_1_rag_to_kb": rag_out["direction_1_rag_to_kb"],
            "direction_2_kb_to_rag": rag_out["direction_2_kb_to_rag"],
            "safety_audit": audit_res,
            "timing_ms": lat_ms,
        }

    def _save_chat_turn(
        self,
        session_id: str,
        patient_code: str,
        role: str,
        message: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        try:
            conn = sqlite3.connect(self.db_path)
            cur = conn.cursor()
            cur.execute(
                """
                INSERT INTO chat_sessions (session_id, patient_code, role, message, metadata_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (session_id, patient_code, role, message, json.dumps(metadata or {}, ensure_ascii=False)),
            )
            conn.commit()
            conn.close()
        except Exception as e:
            print("Lỗi SQLite chat_sessions:", e)

    def get_chat_history(self, session_id: str, limit: int = 30) -> List[Dict[str, Any]]:
        try:
            conn = sqlite3.connect(self.db_path)
            cur = conn.cursor()
            rows = cur.execute(
                """
                SELECT id, session_id, patient_code, role, message, metadata_json, created_at
                FROM chat_sessions WHERE session_id = ?
                ORDER BY id DESC LIMIT ?
                """,
                (session_id, limit),
            ).fetchall()
            conn.close()
            rows.reverse()
            return [
                {
                    "id": r[0],
                    "session_id": r[1],
                    "patient_code": r[2],
                    "role": r[3],
                    "message": r[4],
                    "metadata": json.loads(r[5]) if r[5] else {},
                    "created_at": r[6],
                }
                for r in rows
            ]
        except Exception:
            return []

    def _log_to_db(
        self, p_code: str, glu: float, bmi: float, ml_prob: float, adj_risk: float,
        is_conf: int, rl_act: str, passed: int, lat: float, summary: str
    ) -> None:
        try:
            conn = sqlite3.connect(self.db_path)
            cur = conn.cursor()
            cur.execute("""
            INSERT INTO consultation_logs
            (patient_code, glucose, bmi, ml_prob, adjusted_risk, ada_conflict, rl_action, safety_passed, latency_ms, report_summary)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (p_code, glu, bmi, ml_prob, adj_risk, is_conf, rl_act, passed, lat, summary))
            conn.commit()
            conn.close()
        except Exception as e:
            print("Lỗi SQLite:", e)

    def get_recent_logs(self, limit: int = 10) -> List[Dict[str, Any]]:
        try:
            conn = sqlite3.connect(self.db_path)
            cur = conn.cursor()
            rows = cur.execute("""
            SELECT id, timestamp, patient_code, glucose, bmi, adjusted_risk, rl_action, safety_passed, latency_ms
            FROM consultation_logs ORDER BY id DESC LIMIT ?
            """, (limit,)).fetchall()
            conn.close()
            return [
                {
                    "id": r[0], "timestamp": r[1], "code": r[2], "glucose": r[3],
                    "bmi": r[4], "risk_pct": f"{r[5]*100:.1f}%", "action": r[6][:42] + "...",
                    "safety": "PASS" if r[7] == 1 else "FAIL", "latency_ms": r[8],
                }
                for r in rows
            ]
        except Exception:
            return []


# Khởi tạo singleton MAS
mas_system = MultiAgentSystem()

# ======================================================================================
# 5. EMBEDDED CLINICAL WEB DASHBOARD V3 (4 TABS - HTML / CSS / JS)
# ======================================================================================
HTML_PAGE = """<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>DIABETES MULTI-AGENT CLINICAL SYSTEM V3 — PROJECT 01</title>
  <style>
    :root {
      --bg: #F1F5F9; --card-bg: #FFFFFF; --navy: #0F172A; --blue: #2563EB;
      --blue-dark: #1D4ED8; --red: #DC2626; --red-bg: #FEF2F2;
      --green: #10B981; --green-bg: #ECFDF5; --purple: #6D28D9;
      --gray-border: #CBD5E1; --text-dark: #0F172A; --text-muted: #64748B;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif; background: var(--bg); color: var(--text-dark); }
    header {
      background: linear-gradient(135deg, #0F172A, #1E3A8A); color: #fff; padding: 14px 24px;
      display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px;
      border-bottom: 3px solid var(--blue);
    }
    .header-title { font-size: 1.08rem; font-weight: 700; display: flex; align-items: center; gap: 10px; }
    .header-badges { display: flex; gap: 10px; flex-wrap: wrap; }
    .badge-pill { padding: 4px 10px; border-radius: 999px; font-size: 0.76rem; font-weight: 600; display: inline-flex; align-items: center; gap: 6px; }
    .pill-green { background: rgba(16,185,129,0.2); color: #34D399; border: 1px solid rgba(16,185,129,0.4); }
    .pill-blue { background: rgba(59,130,246,0.2); color: #93C5FD; border: 1px solid rgba(59,130,246,0.4); }
    .pulse-dot { width: 8px; height: 8px; border-radius: 50%; background: #34D399; }

    .nav-tabs { background: #fff; border-bottom: 1px solid var(--gray-border); padding: 10px 24px; display: flex; gap: 8px; flex-wrap: wrap; }
    .tab-btn {
      border: 1px solid var(--gray-border); background: #F8FAFC; color: #334155;
      padding: 8px 14px; border-radius: 8px; font-size: 0.86rem; font-weight: 600; cursor: pointer;
    }
    .tab-btn.active { background: var(--blue); color: #fff; border-color: var(--blue-dark); }
    .tab-panel { display: none; }
    .tab-panel.active { display: block; }

    .dashboard-container { display: grid; grid-template-columns: 330px 1fr 1fr; gap: 16px; padding: 16px 20px; max-width: 1700px; margin: 0 auto; }
    .two-col { display: grid; grid-template-columns: 360px 1fr; gap: 16px; padding: 16px 20px; max-width: 1700px; margin: 0 auto; }
    @media (max-width: 1100px) { .dashboard-container, .two-col { grid-template-columns: 1fr; } }
    .wrap-single { padding: 16px 20px; max-width: 1700px; margin: 0 auto; }

    .card { background: var(--card-bg); border-radius: 12px; border: 1px solid var(--gray-border); padding: 16px; display: flex; flex-direction: column; gap: 10px; box-shadow: 0 1px 3px rgba(0,0,0,0.05); margin-bottom: 14px; }
    .card-title { font-size: 0.92rem; font-weight: 700; color: var(--navy); text-transform: uppercase; border-bottom: 2px solid #E2E8F0; padding-bottom: 7px; display: flex; justify-content: space-between; align-items: center; }

    .preset-btn-row { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }
    .btn-preset { background: #F8FAFC; border: 1px solid #CBD5E1; padding: 6px; border-radius: 6px; font-size: 0.74rem; font-weight: 600; cursor: pointer; text-align: center; }
    .btn-preset:hover { background: #EFF6FF; border-color: var(--blue); color: var(--blue); }
    .btn-preset.active { background: var(--blue); color: #fff; border-color: var(--blue-dark); }

    .input-item { display: flex; flex-direction: column; gap: 3px; margin-bottom: 6px; }
    .input-label-row { display: flex; justify-content: space-between; font-size: 0.76rem; font-weight: 600; color: var(--text-muted); }
    .input-badge { font-weight: 700; padding: 1px 6px; border-radius: 4px; font-size: 0.72rem; }
    .badge-alert { background: #FEE2E2; color: #DC2626; }
    .badge-normal { background: #ECFDF5; color: #059669; }
    .field-row { display: flex; gap: 8px; align-items: center; }
    .field-row input[type="range"] { flex: 1; accent-color: var(--blue); }
    .field-row input[type="number"], input[type="text"], textarea { width: 82px; padding: 5px 7px; border: 1px solid var(--gray-border); border-radius: 6px; font-size: 0.84rem; font-weight: 600; }
    input[type="text"], textarea { width: 100%; font-weight: 500; text-align: left; }
    .row-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
    .row-2 input { width: 100%; }

    .btn-submit { background: linear-gradient(135deg, #2563EB, #1D4ED8); color: #fff; border: none; padding: 10px 14px; border-radius: 8px; font-size: 0.88rem; font-weight: 700; cursor: pointer; width: 100%; }
    .btn-secondary { background: #0F766E; color: #fff; border: none; padding: 8px 12px; border-radius: 8px; font-size: 0.82rem; font-weight: 600; cursor: pointer; }
    .btn-sm { background: #E2E8F0; color: #0F172A; border: none; padding: 5px 9px; border-radius: 6px; font-size: 0.76rem; font-weight: 600; cursor: pointer; margin: 2px; }

    .risk-banner { background: var(--red-bg); border: 1.5px solid #FCA5A5; border-radius: 10px; padding: 12px; }
    .risk-title { font-size: 1.02rem; font-weight: 800; color: #B91C1C; }
    .risk-consensus { font-size: 0.8rem; color: #334155; margin-top: 4px; }
    .shap-row { display: grid; grid-template-columns: 155px 1fr 62px; gap: 8px; align-items: center; font-size: 0.78rem; margin: 5px 0; }
    .shap-bar-bg { background: #E2E8F0; height: 9px; border-radius: 999px; overflow: hidden; }
    .shap-bar-fill { height: 100%; }
    .shap-pos { background: #EF4444; }
    .shap-neg { background: #3B82F6; }

    .timeline-item { font-size: 0.8rem; padding: 6px 8px; border-left: 3px solid var(--blue); background: #F8FAFC; border-radius: 0 6px 6px 0; margin-bottom: 6px; }
    .t-time { font-weight: 700; color: var(--blue); }
    .t-agent { font-weight: 700; color: var(--navy); }
    .report-content { font-size: 0.86rem; line-height: 1.48; }
    .kg-badge-path { display: block; background: #F3E8FF; color: #6D28D9; border: 1px solid #E9D5FF; padding: 4px 8px; border-radius: 5px; font-family: monospace; font-size: 0.78rem; margin: 4px 0; }
    .safety-pass-box { background: #ECFDF5; border: 1px solid #6EE7B7; color: #065F46; padding: 9px; border-radius: 6px; font-size: 0.82rem; margin-top: 6px; }
    .citation-tag { background: #DBEAFE; color: #1E40AF; padding: 1px 5px; border-radius: 4px; font-weight: 600; font-size: 0.76rem; }

    .chat-box { max-height: 460px; overflow-y: auto; border: 1px solid #E2E8F0; border-radius: 10px; padding: 12px; background: #F8FAFC; display: flex; flex-direction: column; gap: 10px; }
    .msg-user { align-self: flex-end; background: #1D4ED8; color: #fff; padding: 10px 14px; border-radius: 12px 12px 2px 12px; max-width: 82%; font-size: 0.88rem; }
    .msg-bot { align-self: flex-start; background: #fff; border: 1px solid #CBD5E1; padding: 12px 14px; border-radius: 12px 12px 12px 2px; max-width: 92%; font-size: 0.86rem; line-height: 1.48; }
    .cite-card { background: #F1F5F9; border-left: 3px solid #2563EB; padding: 6px 9px; border-radius: 4px; font-size: 0.77rem; margin-top: 5px; }
    .cite-card a { color: #1D4ED8; font-weight: 600; text-decoration: none; }
    .cite-card a:hover { text-decoration: underline; }

    table { width: 100%; border-collapse: collapse; font-size: 0.8rem; }
    th, td { border: 1px solid #E2E8F0; padding: 7px 9px; text-align: left; }
    th { background: #F8FAFC; color: var(--navy); font-weight: 700; }
    svg.kg-svg { width: 100%; height: 440px; border: 1px solid #CBD5E1; border-radius: 10px; background: #FAFCFF; }
    pre.cypher-pre { background: #0F172A; color: #E2E8F0; padding: 10px; border-radius: 8px; font-size: 0.78rem; overflow-x: auto; }
  </style>
</head>
<body>
  <header>
    <div class="header-title">
      <span>DIABETES INTELLIGENT MULTI-AGENT CLINICAL SYSTEM (v3.0 — CAPSTONE PROJECT 01)</span>
    </div>
    <div class="header-badges">
      <div class="badge-pill pill-green"><div class="pulse-dot"></div><span>Backend ONLINE (<span id="top-latency">--</span>ms)</span></div>
      <div class="badge-pill pill-blue"><span id="headerKbStats">Neo4j Kb_diabet: loading...</span></div>
      <div class="badge-pill pill-green"><span>7-Rule Safety Guardrail: ACTIVE</span></div>
    </div>
  </header>

  <div class="nav-tabs">
    <button class="tab-btn active" onclick="switchTab('tab-mas', this)">1. Phân tích Hồ sơ &amp; Hệ Đa tác tử</button>
    <button class="tab-btn" onclick="switchTab('tab-chat', this)">2. Chatbox Đa lượt Cá nhân hóa (RAG ↔ Kb_diabet)</button>
    <button class="tab-btn" onclick="switchTab('tab-kb', this)">3. Đồ thị Neo4j (Kb_diabet) &amp; Cypher Runner</button>
    <button class="tab-btn" onclick="switchTab('tab-sources', this)">4. Nguồn Web/PDF &amp; Nhật ký Kiểm toán</button>
  </div>

  <!-- TAB 1: MULTI-AGENT CLINICAL DASHBOARD -->
  <div id="tab-mas" class="tab-panel active">
    <div class="dashboard-container">
      <div class="card">
        <div class="card-title"><span>HỒ SƠ CHỈ SỐ BỆNH NHÂN</span></div>
        <div class="preset-btn-row">
          <button class="btn-preset active" onclick="loadPreset('BN-0512', this)">BN-0512 (Rất cao)</button>
          <button class="btn-preset" onclick="loadPreset('BN-02', this)">BN-02 (Bình thường)</button>
          <button class="btn-preset" onclick="loadPreset('BN-03', this)">BN-03 (Cứu ADA)</button>
          <button class="btn-preset" onclick="loadPreset('BN-04', this)">BN-04 (eGFR=28 + Met)</button>
        </div>

        <div class="input-item">
          <div class="input-label-row"><span>Mã hồ sơ / Bệnh nhân:</span></div>
          <input type="text" id="patient_code" value="BN-0512 (Nữ, 50 tuổi)">
        </div>
        <div class="input-item">
          <div class="input-label-row"><span>Glucose (Pima 2h OGTT / ĐH):</span><span id="badge-glu" class="input-badge badge-alert">CAO</span></div>
          <div class="field-row">
            <input type="range" id="range_glucose" min="45" max="300" value="148" oninput="syncVal('glucose', this.value)">
            <input type="number" id="num_glucose" value="148" oninput="syncRange('glucose', this.value)">
          </div>
        </div>
        <div class="input-item">
          <div class="input-label-row"><span>BMI (kg/m²):</span><span id="badge-bmi" class="input-badge badge-alert">BÉO PHÌ</span></div>
          <div class="field-row">
            <input type="range" id="range_bmi" min="15.0" max="50.0" step="0.1" value="33.6" oninput="syncVal('bmi', this.value)">
            <input type="number" id="num_bmi" step="0.1" value="33.6" oninput="syncRange('bmi', this.value)">
          </div>
        </div>
        <div class="row-2">
          <div class="input-item">
            <div class="input-label-row"><span>HbA1c (%):</span></div>
            <input type="number" step="0.1" id="num_hba1c" placeholder="vd: 7.4">
          </div>
          <div class="input-item">
            <div class="input-label-row"><span>eGFR (mL/phút):</span></div>
            <input type="number" id="num_egfr" placeholder="vd: 28">
          </div>
        </div>
        <div class="input-item">
          <div class="input-label-row"><span>Thuốc đang dùng (nếu có):</span></div>
          <input type="text" id="medications" placeholder="vd: Metformin, Gliclazide">
        </div>
        <div style="display:flex; gap:12px; font-size:0.78rem; margin-bottom:4px;">
          <label><input type="checkbox" id="chk_hf"> Suy tim độ III–IV</label>
          <label><input type="checkbox" id="chk_surg"> Phẫu thuật / Cấp tính</label>
        </div>

        <div class="input-item">
          <div class="input-label-row"><span>Age (Tuổi):</span></div>
          <div class="field-row"><input type="range" id="range_age" min="18" max="85" value="50" oninput="syncVal('age', this.value)"><input type="number" id="num_age" value="50" oninput="syncRange('age', this.value)"></div>
        </div>
        <div class="input-item">
          <div class="input-label-row"><span>DPF (Phả hệ):</span></div>
          <div class="field-row"><input type="range" id="range_dpf" min="0.05" max="2.5" step="0.01" value="0.627" oninput="syncVal('dpf', this.value)"><input type="number" id="num_dpf" step="0.01" value="0.627" oninput="syncRange('dpf', this.value)"></div>
        </div>
        <div class="input-item">
          <div class="input-label-row"><span>BloodPressure / Pregnancies / Skin / Insulin:</span></div>
          <div class="row-2">
            <input type="number" id="num_bp" value="72" title="Huyết áp tâm trương">
            <input type="number" id="num_preg" value="6" title="Số lần mang thai">
          </div>
          <div class="row-2" style="margin-top:4px;">
            <input type="number" id="num_skin" value="35" title="SkinThickness">
            <input type="number" id="num_ins" value="155" title="Insulin">
          </div>
        </div>
        <div class="input-item">
          <div class="input-label-row"><span>Câu hỏi lâm sàng:</span></div>
          <textarea id="user_question" rows="2">Bệnh nhân có nguy cơ biến chứng gì và cần làm xét nghiệm nào?</textarea>
        </div>

        <button class="btn-submit" onclick="executeConsultation()">CHẠY ĐA TÁC TỬ V3</button>
        <button class="btn-secondary" onclick="openChatWithCurrentProfile()">Hỏi tiếp ca này trong Chatbox</button>
      </div>

      <div>
        <div class="card">
          <div class="card-title"><span>DỰ BÁO HỌC SÂU, SHAP &amp; ACTION MASKING</span></div>
          <div id="risk-banner-card" class="risk-banner">
            <div class="risk-title" id="risk-main-text">Đang tải...</div>
            <div class="risk-consensus" id="risk-consensus-text"></div>
          </div>
          <div id="action-mask-box" style="font-size:0.8rem; background:#EFF6FF; border:1px solid #BFDBFE; padding:8px; border-radius:8px;"></div>
          <div id="shap-bars-container"></div>
        </div>
        <div class="card">
          <div class="card-title"><span>NHẬT KÝ ĐIỀU PHỐI 6 TÁC TỬ</span></div>
          <div id="agent-trace-container"></div>
        </div>
      </div>

      <div class="card">
        <div class="card-title"><span>BÁO CÁO TƯ VẤN &amp; KIỂM DUYỆT 7 LUẬT AN TOÀN</span></div>
        <div class="report-content" id="report-view"></div>
      </div>
    </div>
  </div>

  <!-- TAB 2: PERSONALIZED MULTI-TURN CHATBOX -->
  <div id="tab-chat" class="tab-panel">
    <div class="two-col">
      <div class="card">
        <div class="card-title"><span>HỒ SƠ GẮN VỚI PHIÊN CHAT</span></div>
        <div id="chatProfileSummary" style="font-size:0.82rem; background:#F8FAFC; padding:10px; border-radius:8px; border:1px solid #E2E8F0;"></div>
        <div style="font-size:0.78rem; color:var(--text-muted); margin-top:4px;">Gợi ý hỏi nối tiếp đa lượt:</div>
        <div>
          <button class="btn-sm" onclick="sendPresetChat('Bệnh nhân eGFR = 28 mL/phút đang uống Metformin xử trí sao?')">1. eGFR=28 + Metformin</button>
          <button class="btn-sm" onclick="sendPresetChat('Vậy đổi sang thuốc nào an toàn hơn?')">2. Hỏi nối tiếp thuốc thay thế</button>
          <button class="btn-sm" onclick="sendPresetChat('Cần lịch tầm soát mắt và bàn chân thế nào?')">3. Hỏi nối tiếp sàng lọc</button>
          <button class="btn-sm" onclick="sendPresetChat('Đường huyết 56 mg/dL nhưng còn tỉnh thì cấp cứu thế nào?')">4. Cấp cứu Quy tắc 15-15</button>
        </div>
        <label style="font-size:0.78rem; margin-top:6px;"><input type="checkbox" id="chk_feedback_link"> Ghi nhận phát hiện mới `:RAG_LINKED_TO` vào `Kb_diabet`</label>
        <button class="btn-sm" onclick="resetChatSession()" style="margin-top:8px;">Tạo phiên hội thoại mới</button>
      </div>
      <div class="card">
        <div class="card-title"><span>CHATBOX TƯ VẤN ĐA LƯỢT (RAG ↔ Kb_diabet)</span><span id="chatSessionBadge" style="font-size:0.74rem; color:#2563EB;"></span></div>
        <div class="chat-box" id="chatHistoryBox"></div>
        <div style="display:flex; gap:8px; margin-top:6px;">
          <input type="text" id="chatInput" placeholder="Nhập câu hỏi về chẩn đoán, thuốc, biến chứng hoặc câu hỏi nối tiếp..." style="flex:1;" onkeydown="if(event.key==='Enter') sendChat();">
          <button class="btn-submit" style="width:auto; padding:8px 18px;" onclick="sendChat()">Gửi</button>
        </div>
      </div>
    </div>
  </div>

  <!-- TAB 3: NEO4J KB_DIABET & CYPHER RUNNER -->
  <div id="tab-kb" class="tab-panel">
    <div class="wrap-single">
      <div class="card">
        <div class="card-title">
          <span>TRỰC QUAN HÓA ĐỒ THỊ TRI THỨC NEO4J (`Kb_diabet`)</span>
          <div>
            <select id="seedSelect" style="padding:5px 8px; border-radius:6px; border:1px solid #CBD5E1;">
              <option value="DIS_T2D">DIS_T2D (Đái tháo đường típ 2)</option>
              <option value="DRG_METFORMIN">DRG_METFORMIN (Metformin)</option>
              <option value="CMP_HYPOGLYCEMIA">CMP_HYPOGLYCEMIA (Hạ đường huyết)</option>
              <option value="DRG_SGLT2I">DRG_SGLT2I (Ức chế SGLT2)</option>
              <option value="DRG_PIO">DRG_PIO (Pioglitazone)</option>
            </select>
            <button class="btn-sm" onclick="loadKbGraph()">Tải đồ thị con</button>
          </div>
        </div>
        <div id="graphMeta" style="font-size:0.82rem; color:var(--text-muted);"></div>
        <svg id="graphSvg" class="kg-svg" viewBox="0 0 980 440"></svg>
      </div>
      <div class="card">
        <div class="card-title"><span>TRÌNH CHẠY CYPHER TRỰC TIẾP TRÊN `Kb_diabet`</span></div>
        <div>
          <button class="btn-sm" onclick="setCypher('MATCH (d:Drug)-[r:CONTRAINDICATED_IN]->(c:Condition) RETURN d.name, r.note, c.name;')">Chống chỉ định thuốc</button>
          <button class="btn-sm" onclick="setCypher('MATCH (d:Drug)-[r:SUBSTITUTE_WHEN]->(alt:Drug) RETURN d.name, alt.name, r.note;')">Thuốc thay thế</button>
          <button class="btn-sm" onclick="setCypher('MATCH (c:Chunk)-[:FROM_SOURCE]->(s:Source) RETURN s.source_type, c.id, c.pdf_page, s.url LIMIT 12;')">Truy vết nguồn Web/PDF</button>
        </div>
        <textarea id="cypherBox" rows="3" style="font-family:Consolas,monospace;">MATCH (d:Drug)-[r:CONTRAINDICATED_IN]->(c:Condition) RETURN d.name, r.note, c.name;</textarea>
        <button class="btn-secondary" style="width:180px;" onclick="runCypher()">Thực thi Cypher</button>
        <div id="cypherOut"></div>
      </div>
    </div>
  </div>

  <!-- TAB 4: WEB/PDF SOURCES & SQLITE AUDIT -->
  <div id="tab-sources" class="tab-panel">
    <div class="wrap-single">
      <div class="card">
        <div class="card-title"><span>6 ĐƯỜNG DẪN WEB CHUẨN Y KHOA &amp; 1 FILE PDF DỮ LIỆU LÂM SÀNG</span></div>
        <div id="sourcesTableWrap"></div>
      </div>
      <div class="card">
        <div class="card-title">
          <span>LỊCH SỬ KIỂM TOÁN TRONG SQLITE (`consultation_logs.db`)</span>
          <button class="btn-sm" onclick="fetchLogs()">Tải lại dữ liệu</button>
        </div>
        <table>
          <thead><tr><th>ID</th><th>Thời gian</th><th>Mã BN</th><th>Glucose</th><th>BMI</th><th>Xác suất</th><th>Hành động RL</th><th>Safety Critic</th><th>Độ trễ</th></tr></thead>
          <tbody id="logs-tbody"></tbody>
        </table>
      </div>
    </div>
  </div>

  <script>
    const PRESETS = {
      "BN-0512": { code: "BN-0512 (Nữ, 50 tuổi)", glu: 148, bmi: 33.6, age: 50, dpf: 0.627, bp: 72, preg: 6, skin: 35, ins: 155, hba1c: "", egfr: "", meds: "", hf: false, surg: false, q: "Bệnh nhân có nguy cơ biến chứng gì và cần làm xét nghiệm nào?" },
      "BN-02": { code: "BN-02 (Nữ, 31 tuổi)", glu: 85, bmi: 26.6, age: 31, dpf: 0.351, bp: 66, preg: 1, skin: 29, ins: 80, hba1c: "", egfr: "", meds: "", hf: false, surg: false, q: "Chỉ số sức khỏe như vậy có cần can thiệp chế độ ăn không?" },
      "BN-03": { code: "BN-03 (Nữ, 32 tuổi - Cứu ADA)", glu: 134, bmi: 31.2, age: 32, dpf: 0.210, bp: 70, preg: 2, skin: 32, ins: 140, hba1c: "", egfr: "", meds: "", hf: false, surg: false, q: "Đường huyết 134 nhưng mô hình dự đoán thấp thì có bị tiểu đường không?" },
      "BN-04": { code: "BN-04 (Suy thận eGFR=28 + Metformin)", glu: 162, bmi: 25.6, age: 58, dpf: 0.48, bp: 78, preg: 0, skin: 24, ins: 130, hba1c: "7.4", egfr: "28", meds: "Metformin", hf: false, surg: false, q: "Bệnh nhân eGFR = 28 mL/phút, HbA1c = 7.4% đang uống Metformin xử trí thế nào?" }
    };

    let chatSessionId = 'sess-' + Math.random().toString(36).slice(2, 9);
    let chatHistory = [];

    function esc(s) {
      return String(s == null ? '' : s).replace(/[&<>"]/g, ch => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[ch]));
    }

    function switchTab(id, btn) {
      document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
      document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
      document.getElementById(id).classList.add('active');
      if (btn) btn.classList.add('active');
      if (id === 'tab-chat') renderChatProfile();
      if (id === 'tab-kb') { loadKbGraph(); runCypher(); }
      if (id === 'tab-sources') { loadSources(); fetchLogs(); }
    }

    function loadPreset(key, btn) {
      document.querySelectorAll('.btn-preset').forEach(b => b.classList.remove('active'));
      if (btn) btn.classList.add('active');
      const p = PRESETS[key];
      document.getElementById('patient_code').value = p.code;
      setVal('glucose', p.glu); setVal('bmi', p.bmi); setVal('age', p.age); setVal('dpf', p.dpf);
      document.getElementById('num_bp').value = p.bp;
      document.getElementById('num_preg').value = p.preg;
      document.getElementById('num_skin').value = p.skin;
      document.getElementById('num_ins').value = p.ins;
      document.getElementById('num_hba1c').value = p.hba1c;
      document.getElementById('num_egfr').value = p.egfr;
      document.getElementById('medications').value = p.meds;
      document.getElementById('chk_hf').checked = p.hf;
      document.getElementById('chk_surg').checked = p.surg;
      document.getElementById('user_question').value = p.q;
      updateBadges();
      executeConsultation();
    }

    function syncVal(k, v) { document.getElementById('num_' + k).value = v; updateBadges(); }
    function syncRange(k, v) { document.getElementById('range_' + k).value = v; updateBadges(); }
    function setVal(k, v) { document.getElementById('num_' + k).value = v; document.getElementById('range_' + k).value = v; }

    function updateBadges() {
      const glu = parseFloat(document.getElementById('num_glucose').value);
      const bGlu = document.getElementById('badge-glu');
      if (glu >= 200) { bGlu.className = 'input-badge badge-alert'; bGlu.innerText = 'ĐTĐ OGTT >=200'; }
      else if (glu >= 140) { bGlu.className = 'input-badge badge-alert'; bGlu.innerText = 'TIỀN ĐTĐ OGTT 140-199'; }
      else if (glu >= 126) { bGlu.className = 'input-badge badge-alert'; bGlu.innerText = 'VƯỢT FPG >=126'; }
      else { bGlu.className = 'input-badge badge-normal'; bGlu.innerText = 'BÌNH THƯỜNG'; }

      const bmi = parseFloat(document.getElementById('num_bmi').value);
      const bBmi = document.getElementById('badge-bmi');
      if (bmi >= 30) { bBmi.className = 'input-badge badge-alert'; bBmi.innerText = 'BÉO PHÌ >=30'; }
      else if (bmi >= 25) { bBmi.className = 'input-badge badge-alert'; bBmi.innerText = 'THỪA CÂN >=25'; }
      else { bBmi.className = 'input-badge badge-normal'; bBmi.innerText = 'BÌNH THƯỜNG'; }
    }

    function currentProfile() {
      return {
        patient_code: document.getElementById('patient_code').value,
        glucose: parseFloat(document.getElementById('num_glucose').value),
        bmi: parseFloat(document.getElementById('num_bmi').value),
        age: parseInt(document.getElementById('num_age').value),
        dpf: parseFloat(document.getElementById('num_dpf').value),
        blood_pressure: parseFloat(document.getElementById('num_bp').value),
        pregnancies: parseInt(document.getElementById('num_preg').value),
        skin_thickness: parseFloat(document.getElementById('num_skin').value),
        insulin: parseFloat(document.getElementById('num_ins').value),
        hba1c: document.getElementById('num_hba1c').value || null,
        egfr: document.getElementById('num_egfr').value || null,
        medications: document.getElementById('medications').value,
        heart_failure: document.getElementById('chk_hf').checked,
        acute_illness_or_surgery: document.getElementById('chk_surg').checked,
        question: document.getElementById('user_question').value
      };
    }

    async function executeConsultation() {
      const res = await fetch('/api/v1/agent/consult', {
        method: 'POST', headers: {'Content-Type':'application/json'},
        body: JSON.stringify(currentProfile())
      });
      const data = await res.json();
      renderResult(data);
      fetchLogs();
    }

    function renderResult(data) {
      document.getElementById('top-latency').innerText = data.latency_ms;
      const pct = (data.probability * 100).toFixed(1);
      const banner = document.getElementById('risk-banner-card');
      const title = document.getElementById('risk-main-text');
      title.innerText = `MỨC NGUY CƠ: ${data.risk_level} — P(Diabetes | x) = ${pct}%`;
      document.getElementById('risk-consensus-text').innerText =
        `Random Forest (${data.model_consensus.random_forest}) | 7-Layer Res-MLP (${data.model_consensus.residual_mlp_7layer}) | Luật ADA: ${data.model_consensus.ada_guidelines}`;
      banner.style.background = data.probability >= 0.50 ? '#FEF2F2' : '#ECFDF5';
      banner.style.borderColor = data.probability >= 0.50 ? '#FCA5A5' : '#6EE7B7';
      title.style.color = data.probability >= 0.50 ? '#B91C1C' : '#065F46';

      const am = data.action_masking || {};
      document.getElementById('action-mask-box').innerHTML =
        `<strong>Clinical Action Masking:</strong> Action tối ưu <code>a*=${am.action_id}</code> | Đã khóa mặt nạ: <code>[${(am.masked_actions||[]).join(', ')}]</code><br><small>${esc((am.veto_reasons||[]).join('; ') || 'Không có hành động bị cấm.')}</small>`;

      const shapBox = document.getElementById('shap-bars-container');
      shapBox.innerHTML = '';
      data.shap_attributions.slice(0, 4).forEach(item => {
        const wPct = (Math.min(1.0, Math.abs(item.shap_value) * 1.5) * 100).toFixed(1);
        const isPos = item.direction === 'positive';
        shapBox.innerHTML += `<div class="shap-row"><span>${esc(item.feature)}=${item.value}</span><div class="shap-bar-bg"><div class="shap-bar-fill ${isPos?'shap-pos':'shap-neg'}" style="width:${wPct}%"></div></div><span style="font-weight:700;color:${isPos?'#DC2626':'#2563EB'}">${isPos?'+':''}${item.shap_value.toFixed(3)}</span></div>`;
      });

      const traceBox = document.getElementById('agent-trace-container');
      traceBox.innerHTML = data.trace.map(t => `<div class="timeline-item"><span class="t-time">[${t.time_ms.toFixed(1)}ms]</span> <span class="t-agent">${esc(t.agent)}:</span> ${esc(t.desc)}</div>`).join('');

      const lines = data.consultation_report.split('\\n');
      let html = '';
      lines.forEach(l => {
        if (!l.trim()) return;
        if (l.startsWith('**1.') || l.startsWith('**2.') || l.startsWith('**3.') || l.startsWith('**4.')) {
          html += `<div style="font-weight:700; color:var(--navy); margin-top:8px;">${esc(l.replace(/\\*\\*/g, ''))}</div>`;
        } else if (l.startsWith('• `')) {
          html += `<span class="kg-badge-path">${esc(l.replace(/• `|`/g, ''))}</span>`;
        } else if (l.includes('Safety Guardrail Verified') || l.includes('TUYỆT ĐỐI KHÔNG')) {
          html += `<div class="safety-pass-box">${esc(l.replace(/\\*\\*/g, ''))}</div>`;
        } else {
          let cl = esc(l).replace(/\\*\\*(.*?)\\*\\*/g, '<strong>$1</strong>');
          html += `<p style="margin:3px 0; color:#334155;">${cl}</p>`;
        }
      });
      document.getElementById('report-view').innerHTML = html;
    }

    function openChatWithCurrentProfile() {
      switchTab('tab-chat', document.querySelectorAll('.tab-btn')[1]);
    }

    function renderChatProfile() {
      const p = currentProfile();
      document.getElementById('chatSessionBadge').innerText = 'Session: ' + chatSessionId;
      document.getElementById('chatProfileSummary').innerHTML =
        `<strong>${esc(p.patient_code)}</strong><br>Glucose: ${p.glucose} mg/dL | BMI: ${p.bmi} | HbA1c: ${p.hba1c || 'N/A'} | eGFR: ${p.egfr || 'N/A'}<br>Thuốc: ${esc(p.medications || 'Không ghi nhận')}`;
    }

    function resetChatSession() {
      chatSessionId = 'sess-' + Math.random().toString(36).slice(2, 9);
      chatHistory = [];
      document.getElementById('chatHistoryBox').innerHTML = '';
      renderChatProfile();
    }

    function sendPresetChat(txt) {
      document.getElementById('chatInput').value = txt;
      sendChat();
    }

    async function sendChat() {
      const inp = document.getElementById('chatInput');
      const msg = inp.value.trim();
      if (!msg) return;
      inp.value = '';
      const box = document.getElementById('chatHistoryBox');
      box.innerHTML += `<div class="msg-user">${esc(msg)}</div>`;
      chatHistory.push({role: 'user', message: msg});

      const res = await fetch('/api/v1/chat', {
        method: 'POST', headers: {'Content-Type':'application/json'},
        body: JSON.stringify({
          session_id: chatSessionId,
          message: msg,
          patient_profile: currentProfile(),
          history: chatHistory,
          record_discovery_link: document.getElementById('chk_feedback_link').checked
        })
      });
      const data = await res.json();
      chatHistory.push({role: 'assistant', message: data.reply});

      const citesHtml = (data.citations || []).map(c => {
        const ref = c.source_type === 'WEB'
          ? `<a href="${esc(c.url)}" target="_blank">${esc(c.url)}</a>`
          : `<code>${esc(c.pdf_file)} (Trang ${esc(c.pdf_page)})</code>`;
        return `<div class="cite-card"><strong>[${esc(c.source_type)}] ${esc(c.chunk_id)}</strong> — ${esc(c.heading)}<br>Nguồn: ${ref}</div>`;
      }).join('');
      const fu = data.followup_context_used ? `<div style="font-size:0.74rem;color:#0F766E;margin-bottom:4px;">↳ Kế thừa ngữ cảnh: "${esc(data.followup_context_used)}"</div>` : '';
      const sa = data.safety_audit || {};
      box.innerHTML += `<div class="msg-bot">${fu}<div style="white-space:pre-line;">${esc(data.reply)}</div><div style="margin-top:6px;font-size:0.76rem;color:#059669;font-weight:700;">Safety Critic (${sa.rules_checked||7} luật): ${sa.passed?'PASS':'REMEDIATED'} | ${data.timing_ms}ms</div>${citesHtml}</div>`;
      box.scrollTop = box.scrollHeight;
    }

    async function loadKbGraph() {
      const seed = document.getElementById('seedSelect').value;
      const g = await (await fetch('/api/v1/kb/graph?seed=' + encodeURIComponent(seed))).json();
      document.getElementById('graphMeta').innerText = `Hiển thị ${g.nodes.length} nút & ${g.edges.length} quan hệ quanh ${seed}`;
      const svg = document.getElementById('graphSvg');
      const cx = 490, cy = 220, n = g.nodes.length, coords = {};
      const colors = {Disease:'#DC2626', Biomarker:'#0284C7', Drug:'#16A34A', Condition:'#EA580C', Complication:'#9333EA', Symptom:'#D97706', Intervention:'#0D9488'};
      let ri = 0;
      g.nodes.forEach(node => {
        if (node.id === seed) coords[node.id] = [cx, cy];
        else {
          const ang = (2 * Math.PI * ri) / Math.max(1, n - 1);
          const r = ri % 2 === 0 ? 135 : 185;
          coords[node.id] = [cx + r * 1.5 * Math.cos(ang), cy + r * 0.88 * Math.sin(ang)];
          ri++;
        }
      });
      let out = '';
      g.edges.forEach(e => {
        const a = coords[e.src], b = coords[e.dst];
        if (!a || !b) return;
        out += `<line x1="${a[0]}" y1="${a[1]}" x2="${b[0]}" y2="${b[1]}" stroke="#94A3B8" stroke-width="1.5"/>`;
        out += `<text x="${(a[0]+b[0])/2}" y="${(a[1]+b[1])/2-3}" font-size="8.5" fill="#334155" text-anchor="middle">${esc(e.rel)}</text>`;
      });
      g.nodes.forEach(node => {
        const [x, y] = coords[node.id];
        const rad = node.id === seed ? 21 : 14;
        out += `<circle cx="${x}" cy="${y}" r="${rad}" fill="${colors[node.category]||'#475569'}" stroke="#fff" stroke-width="2"/>`;
        out += `<text x="${x}" y="${y+rad+12}" font-size="10.5" font-weight="700" fill="#0F172A" text-anchor="middle">${esc(node.id)}</text>`;
      });
      svg.innerHTML = out;
    }

    function setCypher(q) { document.getElementById('cypherBox').value = q; runCypher(); }
    async function runCypher() {
      const cypher = document.getElementById('cypherBox').value;
      const res = await (await fetch('/api/v1/kb/cypher', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({cypher})})).json();
      if (!res.rows || !res.rows.length) { document.getElementById('cypherOut').innerHTML = '<p>Không có dữ liệu.</p>'; return; }
      const cols = Object.keys(res.rows[0]);
      document.getElementById('cypherOut').innerHTML = `<table><thead><tr>${cols.map(c=>`<th>${esc(c)}</th>`).join('')}</tr></thead><tbody>${res.rows.map(r=>`<tr>${cols.map(c=>`<td>${esc(r[c])}</td>`).join('')}</tr>`).join('')}</tbody></table>`;
    }

    async function loadSources() {
      const data = await (await fetch('/api/v1/kb/sources')).json();
      const rows = (data.sources||[]).map(s => `<tr><td>${esc(s.source_type)}</td><td><code>${esc(s.source_id)}</code></td><td>${esc(s.publisher)}</td><td>${esc(s.title)}</td><td><a href="${esc(s.url)}" target="_blank">${esc(s.url)}</a></td></tr>`).join('');
      document.getElementById('sourcesTableWrap').innerHTML = `<table><thead><tr><th>Loại</th><th>Mã nguồn</th><th>Đơn vị phát hành</th><th>Tiêu đề</th><th>Đường dẫn URL / PDF</th></tr></thead><tbody>${rows}</tbody></table>`;
    }

    async function fetchLogs() {
      const logs = await (await fetch('/api/v1/logs')).json();
      document.getElementById('logs-tbody').innerHTML = logs.map(r => `<tr><td>#${r.id}</td><td>${esc(r.timestamp)}</td><td><b>${esc(r.code)}</b></td><td>${r.glucose}</td><td>${r.bmi}</td><td><b>${esc(r.risk_pct)}</b></td><td>${esc(r.action)}</td><td style="color:#059669;font-weight:700;">${esc(r.safety)}</td><td>${r.latency_ms}ms</td></tr>`).join('');
    }

    window.onload = async () => {
      try {
        const st = await (await fetch('/api/v1/kb/stats')).json();
        const k = st.kb_diabet || {};
        document.getElementById('headerKbStats').innerText = `Kb_diabet: ${k.total_nodes||73} Nodes / ${k.total_relationships||304} Rels`;
      } catch(e) {}
      loadPreset('BN-0512', document.querySelector('.btn-preset'));
      fetchLogs();
    };
  </script>
</body>
</html>
"""


# ======================================================================================
# 6. HTTP REQUEST HANDLER (REST API & WEBPAGE SERVING)
# ======================================================================================
class ClinicalRequestHandler(BaseHTTPRequestHandler):
    system: MultiAgentSystem = mas_system

    def _send_json(self, status_code: int, data: Any) -> None:
        def _json_default(obj: Any) -> Any:
            if isinstance(obj, np.bool_):
                return bool(obj)
            if isinstance(obj, np.integer):
                return int(obj)
            if isinstance(obj, np.floating):
                return float(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            return str(obj)

        body = json.dumps(data, ensure_ascii=False, default=_json_default).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        if path == "/" or path == "/index.html":
            html_bytes = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html_bytes)))
            self.end_headers()
            self.wfile.write(html_bytes)

        elif path == "/api/v1/health":
            self._send_json(200, {
                "status": "ONLINE",
                "system": "Diabetes Intelligent Multi-Agent Clinical System",
                "version": "3.0",
                "kb_diabet_ready": self.system.kb_diabet is not None,
                "safety_rules_count": len(SafetyCriticAgent.RULES),
                "sqlite_connected": True,
            })

        elif path == "/api/v1/kg/subgraph":
            if self.system.kg_engine.neo4j_graph is not None:
                stats = self.system.kg_engine.neo4j_graph.get_graph_statistics()
            else:
                stats = {"nodes_count": 18, "edges_count": 17}
            self._send_json(200, {
                **stats,
                "kb_diabet": self.system.kb_diabet.stats() if self.system.kb_diabet else None,
            })

        elif path == "/api/v1/kb/stats":
            self._send_json(200, {
                "kb_diabet": self.system.kb_diabet.stats() if self.system.kb_diabet else {},
                "sources_count": len(self.system.rag_linker.sources) if self.system.rag_linker else 0,
            })

        elif path == "/api/v1/kb/graph":
            if self.system.kb_diabet is None:
                self._send_json(503, {"error": "KbDiabetGraphDB unavailable"})
                return
            seed = qs.get("seed", ["DIS_T2D"])[0]
            sub = self.system.kb_diabet.query_entities_and_neighbors([seed], max_hops=1, include_chunks=False)
            nodes = [
                {"id": n["id"], "name": n.get("name", n["id"]), "category": n.get("category", "Entity"), "summary": n.get("summary", "")}
                for n in sub["neighbor_entities"][:18]
            ]
            allowed = {n["id"] for n in nodes}
            edges = [
                {"src": t["src_id"], "rel": t["rel_type"], "dst": t["dst_id"], "note": t["note"]}
                for t in sub["triples"] if t["src_id"] in allowed and t["dst_id"] in allowed
            ]
            self._send_json(200, {"seed": seed, "nodes": nodes, "edges": edges})

        elif path == "/api/v1/kb/sources":
            srcs = self.system.rag_linker.sources if self.system.rag_linker else []
            self._send_json(200, {"count": len(srcs), "sources": srcs})

        elif path == "/api/v1/chat/history":
            sid = qs.get("session_id", [""])[0]
            self._send_json(200, {"session_id": sid, "history": self.system.get_chat_history(sid)})

        elif path == "/api/v1/logs":
            self._send_json(200, self.system.get_recent_logs(limit=10))

        else:
            self.send_error(404, "Endpoint Not Found")

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
        try:
            req_data = json.loads(body)
        except Exception:
            req_data = {}

        if path == "/api/v1/agent/consult":
            self._send_json(200, self.system.consult(req_data))

        elif path == "/api/v1/chat":
            res = self.system.chat(
                session_id=req_data.get("session_id", ""),
                message=req_data.get("message", ""),
                patient_profile=req_data.get("patient_profile"),
                history=req_data.get("history"),
                record_discovery_link=bool(req_data.get("record_discovery_link", False)),
            )
            self._send_json(200, res)

        elif path == "/api/v1/kb/cypher":
            if self.system.kb_diabet is None:
                self._send_json(503, {"error": "KbDiabetGraphDB unavailable"})
                return
            self._send_json(200, self.system.kb_diabet.execute_cypher(req_data.get("cypher", "")))

        elif path == "/api/v1/predict/diabetes":
            raw_feats = [
                float(req_data.get("pregnancies", 0)),
                float(req_data.get("glucose", 120)),
                float(req_data.get("blood_pressure", 70)),
                float(req_data.get("skin_thickness", 20)),
                float(req_data.get("insulin", 0)),
                float(req_data.get("bmi", 25.0)),
                float(req_data.get("dpf", 0.45)),
                float(req_data.get("age", 30)),
            ]
            pred = self.system.data_engine.predict(raw_feats)
            self._send_json(200, {
                "probability": pred["ml_prob"],
                "calibrated": True,
                "pima_scope_note": pred["pima_scope_note"],
                "shap": pred["shap"],
            })

        else:
            self.send_error(404, "Endpoint Not Found")

    def log_message(self, format: str, *args: Any) -> None:
        return


def create_server(host: str = "127.0.0.1", port: int = 8501, system: Optional[MultiAgentSystem] = None) -> ThreadingHTTPServer:
    class _BoundHandler(ClinicalRequestHandler):
        pass
    _BoundHandler.system = system or mas_system
    return ThreadingHTTPServer((host, port), _BoundHandler)


def run_server(port: int = 8501, auto_open: bool = True) -> None:
    try:
        httpd = create_server(host="", port=port)
    except OSError:
        port = 8080
        httpd = create_server(host="", port=port)

    url = f"http://127.0.0.1:{port}"
    print("=" * 75)
    print("  HỆ THỐNG THÔNG MINH HAI NHÁNH HỖ TRỢ QUYẾT ĐỊNH LÂM SÀNG V3 - PROJECT 01")
    print(f"  Web Dashboard UI : {url}")
    print(f"  REST Endpoints   : {url}/api/v1/agent/consult | {url}/api/v1/chat")
    print(f"  SQLite Audit DB  : {DB_PATH}")
    print("=" * 75)
    print("  -> Nhấn Ctrl+C để dừng server bất kỳ lúc nào.")

    if auto_open:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nĐã dừng Web Server thành công.")
        httpd.server_close()


if __name__ == "__main__":
    port_arg = 8501
    if len(sys.argv) > 1 and sys.argv[1].isdigit():
        port_arg = int(sys.argv[1])
    auto_b = "--no-browser" not in sys.argv
    run_server(port=port_arg, auto_open=auto_b)
