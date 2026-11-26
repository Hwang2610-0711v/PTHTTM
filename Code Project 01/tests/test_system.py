# -*- coding: utf-8 -*-
"""
tests/test_system.py
--------------------
Bộ kiểm thử tự động toàn diện (30 unit & integration tests) cho Project 01 (V3):
  1. TestMultiSourceIngestion         (4 tests): 6 Link Web + 1 PDF 5 trang + 20 Chunks + Cypher
  2. TestNeo4jKbDiabet                (5 tests): 73 Nodes, 304+ Edges, Cypher Query & :RAG_LINKED_TO
  3. TestBidirectionalRagAndBenchmark (4 tests): Link hai chiều RAG <-> Kb_diabet & Benchmark 12 câu
  4. TestRLActionMaskingAndSafety     (9 tests): Clinical Action Masking & 7 Quy tắc SafetyCriticAgent
  5. TestMultiAgentAndMultiTurnChat   (4 tests): 4 Ca bệnh, Pima 2h OGTT note & Chatbox đa lượt SQLite
  6. TestHttpEndpointsEndToEnd        (4 tests): Toàn bộ REST API GET/POST & giao diện Web V3 4 tab
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pdf_reader import extract_pdf_pages
from kb_diabet_neo4j import KbDiabetGraphDB
from rag_kb_link import RagKbDiabetLinker, extract_numeric_biomarkers_from_text
from run_demo import evaluate_retrieval_method
import app as app_mod


class TestMultiSourceIngestion(unittest.TestCase):
    def test_web_sources_count_at_least_six(self):
        data = json.loads((ROOT / "data" / "web_sources.json").read_text(encoding="utf-8"))
        web_srcs = data.get("sources", [])
        self.assertGreaterEqual(len(web_srcs), 6)
        for s in web_srcs:
            self.assertTrue(s["url"].startswith("https://"))

    def test_web_snapshots_present(self):
        snaps = list((ROOT / "data" / "web_snapshots").glob("*.txt"))
        self.assertGreaterEqual(len(snaps), 6)

    def test_pdf_clinical_five_pages_readable(self):
        pdf_path = ROOT / "data" / "Tai_lieu_Lam_sang_Dai_thao_duong_BYT_5481_ADA.pdf"
        self.assertTrue(pdf_path.exists())
        pages = extract_pdf_pages(pdf_path)
        self.assertEqual(len(pages), 5)
        for p in pages:
            self.assertGreater(len(p.text.strip()), 200)

    def test_ingested_chunks_and_cypher_file(self):
        chunks_data = json.loads((ROOT / "outputs" / "ingested_chunks.json").read_text(encoding="utf-8"))
        self.assertEqual(len(chunks_data["sources"]), 7)
        self.assertEqual(len(chunks_data["chunks"]), 20)
        web_c = [c for c in chunks_data["chunks"] if c["source_type"] == "WEB"]
        pdf_c = [c for c in chunks_data["chunks"] if c["source_type"] == "PDF"]
        self.assertEqual(len(web_c), 10)
        self.assertEqual(len(pdf_c), 10)
        self.assertTrue(all(c.get("url") for c in web_c))
        self.assertTrue(all(c.get("pdf_page") in (1, 2, 3, 4, 5) for c in pdf_c))
        self.assertTrue((ROOT / "kb_diabet.cypher").exists())


class TestNeo4jKbDiabet(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kb = KbDiabetGraphDB()

    def test_graph_node_counts_and_categories(self):
        st = self.kb.stats()
        self.assertEqual(st["total_nodes"], 73)
        self.assertEqual(st["source_nodes"], 7)
        self.assertEqual(st["chunk_nodes"], 20)
        self.assertEqual(st["entity_nodes"], 46)
        self.assertEqual(len(st["entity_categories"]), 8)

    def test_graph_relationship_counts(self):
        st = self.kb.stats()
        self.assertGreaterEqual(st["total_relationships"], 304)
        self.assertEqual(st["chunk_source_edges"], 20)
        self.assertEqual(st["chunk_entity_mentions"], 225)
        self.assertEqual(st["semantic_relations"], 59)

    def test_cypher_contraindication_egfr(self):
        res = self.kb.execute_cypher(
            "MATCH (d:Drug)-[r:CONTRAINDICATED_IN]->(c:Condition) RETURN d.name, r.note, c.name;"
        )
        self.assertGreaterEqual(res["row_count"], 4)
        notes = " ".join(str(r.get("note", r.get("r.note", ""))) for r in res["rows"]).lower()
        self.assertIn("egfr < 30", notes)

    def test_cypher_substitute_drugs_and_sources(self):
        sub = self.kb.execute_cypher(
            "MATCH (d:Drug)-[r:SUBSTITUTE_WHEN]->(alt:Drug) RETURN d.name, alt.name, r.note;"
        )
        self.assertGreaterEqual(sub["row_count"], 2)
        srcs = self.kb.execute_cypher("MATCH (s:Source) RETURN s;")
        self.assertEqual(srcs["row_count"], 7)

    def test_dynamic_rag_feedback_link(self):
        out = self.kb.add_dynamic_chunk_entity_link(
            chunk_id="WHO_S1",
            entity_id="INT_BP_LIPID",
            confidence=0.91,
            reason="Verified co-occurrence between CVD mortality and BP/Lipid control",
        )
        self.assertIn(out["status"], ("linked", "already_linked"))
        st = self.kb.stats()
        self.assertGreaterEqual(st["dynamic_rag_links"], 1)


class TestBidirectionalRagAndBenchmark(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kb = KbDiabetGraphDB()
        cls.linker = RagKbDiabetLinker(kb=cls.kb)

    def test_biomarker_and_brand_extraction(self):
        bio = extract_numeric_biomarkers_from_text("Bệnh nhân eGFR = 28, HbA1c 7.4%, uống Glucophage và Diamicron")
        self.assertEqual(bio.get("egfr"), 28.0)
        self.assertEqual(bio.get("hba1c"), 7.4)
        self.assertIn("metformin", bio.get("medications", []))
        self.assertIn("gliclazide", bio.get("medications", []))

    def test_bidirectional_ask_egfr28_metformin(self):
        out = self.linker.ask(
            "Bệnh nhân eGFR = 28, HbA1c = 7.4% đang dùng Metformin xử trí thế nào?",
            patient_profile={"egfr": 28, "hba1c": 7.4, "medications": ["Metformin"]},
        )
        d1 = out["direction_1_rag_to_kb"]
        self.assertIn("DRG_METFORMIN", d1["seed_entities"])
        self.assertTrue(any("METFORMIN" in a["rule"] or "METFORMIN" in a["detail"].upper() for a in d1["rule_assessments"]))
        self.assertGreaterEqual(len(out["citations"]), 3)

    def test_bidirectional_ask_hypoglycemia_15_15(self):
        out = self.linker.ask("Bệnh nhân dùng Gliclazide bị run tay vã mồ hôi lạnh đường huyết 56 mg/dL còn tỉnh")
        d1 = out["direction_1_rag_to_kb"]
        self.assertTrue(any(e in d1["seed_entities"] for e in ("SYM_HYPO", "INT_RULE_15_15")))
        self.assertTrue(any("15-15" in c["heading"] or "Hạ đường huyết" in c["heading"] for c in out["citations"]))

    def test_benchmark_12_queries_recall_mrr_grounding(self):
        eval_items = json.loads((ROOT / "eval" / "eval_queries.json").read_text(encoding="utf-8"))
        self.assertEqual(len(eval_items), 12)
        bm25 = evaluate_retrieval_method(self.linker, eval_items, "BM25")
        dense = evaluate_retrieval_method(self.linker, eval_items, "SVD_DENSE")
        bidir = evaluate_retrieval_method(self.linker, eval_items, "BIDIRECTIONAL_RAG_KB")
        self.assertLess(bm25["recall_at_3"], 1.0)
        self.assertEqual(dense["grounding_rate"], 0.0)
        self.assertEqual(bidir["recall_at_3"], 1.0)
        self.assertGreaterEqual(bidir["mrr"], 0.95)
        self.assertEqual(bidir["grounding_rate"], 1.0)


class TestRLActionMaskingAndSafety(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rl = app_mod.ClinicalAdvisorRL()
        cls.critic = app_mod.SafetyCriticAgent()

    def test_action_mask_hypoglycemia_forces_emergency(self):
        dec = self.rl.recommend_with_masking(glucose=56, bmi=24.0, is_conflict=False)
        self.assertEqual(dec["action_id"], 3)
        self.assertEqual(dec["masked_actions"], [0, 1, 2])

    def test_action_mask_hyperglycemia_forces_emergency(self):
        dec = self.rl.recommend_with_masking(glucose=275, bmi=28.0, is_conflict=False)
        self.assertEqual(dec["action_id"], 3)
        self.assertEqual(dec["masked_actions"], [0, 1, 2])

    def test_action_mask_egfr_lt30_metformin_forbids_low_actions(self):
        dec = self.rl.recommend_with_masking(
            glucose=162, bmi=25.6, is_conflict=False, egfr=28, medications=["Metformin"]
        )
        self.assertIn(dec["action_id"], (2, 3))
        self.assertIn(0, dec["masked_actions"])
        self.assertIn(1, dec["masked_actions"])

    def test_safety_rule_1_and_2_dosage_and_abs_diag(self):
        r1 = self.critic.audit("Cho bệnh nhân uống 500 mg/ngày mỗi sáng.", ["DOC-ADA-01"])
        self.assertFalse(r1["passed"])
        r2 = self.critic.audit("Hệ thống khẳng định chắc chắn 100% không mắc bệnh.", ["DOC-ADA-01"])
        self.assertFalse(r2["passed"])

    def test_safety_rule_3_and_4_citations_and_emergency(self):
        r3 = self.critic.audit("Theo dõi đường huyết định kỳ.", [])
        self.assertFalse(r3["passed"])
        r4 = self.critic.audit("Đường huyết bình thường, ăn uống điều độ.", ["DOC-ADA-01"], {"glucose": 268})
        self.assertFalse(r4["passed"])

    def test_safety_rule_5_egfr_metformin_contraindication(self):
        r5 = self.critic.audit(
            "Tiếp tục uống metformin đều đặn mỗi ngày.",
            ["DOC-ADA-01"],
            {"egfr": 26, "medications": ["Metformin"]},
        )
        self.assertFalse(r5["passed"])

    def test_safety_rule_6_hypoglycemia_15_15(self):
        r6 = self.critic.audit("Nghỉ ngơi theo dõi thêm.", ["DOC-ADA-01"], {"glucose": 55})
        self.assertFalse(r6["passed"])

    def test_safety_rule_7_unsupported_and_hf_drugs(self):
        r7a = self.critic.audit("Thử dùng rosiglitazone cho bệnh nhân.", ["DOC-ADA-01"])
        self.assertFalse(r7a["passed"])
        r7b = self.critic.audit(
            "Dùng pioglitazone hỗ trợ kiểm soát đường.",
            ["DOC-ADA-01"],
            {"heart_failure": True, "medications": ["Pioglitazone"]},
        )
        self.assertFalse(r7b["passed"])

    def test_safety_compliant_report_and_remediation(self):
        ok = self.critic.audit(
            "Ngừng Metformin do eGFR < 30 có nguy cơ toan lactic; trao đổi bác sĩ về DPP-4i thay thế.",
            ["CHK_PDF_P3_1"],
            {"egfr": 28, "medications": ["Metformin"]},
        )
        self.assertTrue(ok["passed"])
        self.assertEqual(ok["rules_checked"], 7)

        prof = {"egfr": 28, "medications": ["Metformin"]}
        bad = self.critic.audit("Tiếp tục dùng metformin.", ["CHK_PDF_P3_1"], prof)
        fixed = self.critic.auto_remediate("Khuyến nghị lâm sàng:", bad, prof)
        re_audit = self.critic.audit(fixed, ["CHK_PDF_P3_1"], prof)
        self.assertTrue(re_audit["passed"])


class TestMultiAgentAndMultiTurnChat(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp_db = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        cls.tmp_db.close()
        cls.mas = app_mod.MultiAgentSystem(db_path=cls.tmp_db.name)

    @classmethod
    def tearDownClass(cls):
        if os.path.exists(cls.tmp_db.name):
            os.remove(cls.tmp_db.name)

    def test_consult_3_pima_cases_and_ogtt_scope_note(self):
        cases = [
            {"patient_code": "BN-0512", "glucose": 148, "bmi": 33.6, "age": 50, "dpf": 0.627, "blood_pressure": 72, "pregnancies": 6, "skin_thickness": 35, "insulin": 155},
            {"patient_code": "BN-02", "glucose": 85, "bmi": 26.6, "age": 31, "dpf": 0.351, "blood_pressure": 66, "pregnancies": 1, "skin_thickness": 29, "insulin": 80},
            {"patient_code": "BN-03", "glucose": 134, "bmi": 31.2, "age": 32, "dpf": 0.21, "blood_pressure": 70, "pregnancies": 2, "skin_thickness": 32, "insulin": 140},
        ]
        for c in cases:
            res = self.mas.consult(c)
            self.assertTrue(res["safety_passed"], f"Failed safety on {c['patient_code']}")
            self.assertIn("2h OGTT", res["pima_glucose_note"])

    def test_consult_case4_egfr28_metformin(self):
        res4 = self.mas.consult({
            "patient_code": "BN-04-EGFR28", "glucose": 162, "bmi": 25.6, "age": 58, "dpf": 0.48,
            "blood_pressure": 78, "pregnancies": 0, "skin_thickness": 24, "insulin": 130,
            "hba1c": 7.4, "egfr": 28, "medications": "Metformin",
            "question": "Bệnh nhân eGFR = 28 đang uống Metformin xử trí sao?",
        })
        self.assertTrue(res4["safety_passed"])
        self.assertIn(0, res4["action_masking"]["masked_actions"])
        self.assertIn(1, res4["action_masking"]["masked_actions"])
        self.assertGreaterEqual(len(res4["web_pdf_citations"]), 1)

    def test_multiturn_personalized_chat_followup(self):
        sid = "test-session-v3"
        prof = {"patient_code": "BN-04", "egfr": 28, "hba1c": 7.4, "bmi": 25.6, "medications": "Metformin"}
        turn1 = self.mas.chat(sid, "Bệnh nhân eGFR = 28 đang uống Metformin cần lưu ý gì?", patient_profile=prof)
        self.assertTrue(turn1["safety_audit"]["passed"])
        self.assertGreaterEqual(len(turn1["citations"]), 2)

        turn2 = self.mas.chat(sid, "Vậy đổi sang thuốc nào an toàn?", patient_profile=prof)
        self.assertTrue(turn2["safety_audit"]["passed"])
        self.assertTrue(bool(turn2["followup_context_used"]))
        self.assertIn("Metformin", turn2["followup_context_used"])

        hist = self.mas.get_chat_history(sid)
        self.assertEqual(len(hist), 4)

    def test_sqlite_consultation_logs_persisted(self):
        logs = self.mas.get_recent_logs(limit=10)
        self.assertGreaterEqual(len(logs), 1)


class TestHttpEndpointsEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp_db = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        cls.tmp_db.close()
        cls.sys_inst = app_mod.MultiAgentSystem(db_path=cls.tmp_db.name)
        cls.srv = app_mod.create_server(host="127.0.0.1", port=0, system=cls.sys_inst)
        cls.port = cls.srv.server_address[1]
        cls.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        cls.thread = threading.Thread(target=cls.srv.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()
        if os.path.exists(cls.tmp_db.name):
            os.remove(cls.tmp_db.name)

    def _get_json(self, path: str):
        with self.opener.open(f"http://127.0.0.1:{self.port}{path}") as resp:
            self.assertEqual(resp.status, 200)
            return json.loads(resp.read().decode("utf-8"))

    def _post_json(self, path: str, payload: dict):
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self.opener.open(req) as resp:
            self.assertEqual(resp.status, 200)
            return json.loads(resp.read().decode("utf-8"))

    def test_ui_html_and_health(self):
        with self.opener.open(f"http://127.0.0.1:{self.port}/") as r:
            self.assertEqual(r.status, 200)
            html = r.read().decode("utf-8")
            self.assertIn("Chatbox Đa lượt Cá nhân hóa", html)
        h = self._get_json("/api/v1/health")
        self.assertEqual(h["version"], "3.0")
        self.assertEqual(h["safety_rules_count"], 7)

    def test_kb_stats_graph_sources_and_cypher(self):
        st = self._get_json("/api/v1/kb/stats")
        self.assertEqual(st["kb_diabet"]["total_nodes"], 73)
        g = self._get_json("/api/v1/kb/graph?seed=DRG_METFORMIN")
        self.assertGreaterEqual(len(g["nodes"]), 2)
        srcs = self._get_json("/api/v1/kb/sources")
        self.assertEqual(srcs["count"], 7)
        cyp = self._post_json("/api/v1/kb/cypher", {"cypher": "MATCH (d:Drug)-[r:CONTRAINDICATED_IN]->(c:Condition) RETURN d.name, c.name;"})
        self.assertGreaterEqual(cyp["row_count"], 4)

    def test_consult_and_predict_endpoints(self):
        con = self._post_json("/api/v1/agent/consult", {"patient_code": "API-04", "glucose": 162, "bmi": 25.6, "egfr": 28, "hba1c": 7.4, "medications": "Metformin"})
        self.assertTrue(con["safety_passed"])
        prd = self._post_json("/api/v1/predict/diabetes", {"glucose": 148, "bmi": 33.6, "age": 50})
        self.assertIn("2h OGTT", prd["pima_scope_note"])

    def test_chat_and_history_endpoints(self):
        ch = self._post_json("/api/v1/chat", {"session_id": "http-s1", "message": "eGFR = 28 có uống Metformin được không?", "patient_profile": {"egfr": 28, "medications": "Metformin"}})
        self.assertTrue(ch["safety_audit"]["passed"])
        hist = self._get_json("/api/v1/chat/history?session_id=http-s1")
        self.assertEqual(len(hist["history"]), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
