"""
kb_diabet_neo4j.py
------------------
Dual-backend Knowledge Base engine for Neo4j database `Kb_diabet`.
- Primary backend : Official Neo4j Bolt driver (`neo4j.GraphDatabase`) when `neo4j` package & server are online.
- Fallback backend: Pure-Python Cypher script loader & graph query engine reading `kb_diabet.cypher` directly
  so the full pipeline runs deterministically offline without requiring Docker or external Neo4j installation.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
from typing import Any, Dict, Iterable, List, Optional, Tuple

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CYPHER_PATH = BASE_DIR / "kb_diabet.cypher"
DYNAMIC_LINKS_PATH = BASE_DIR / "outputs" / "dynamic_rag_kb_links.json"


def _unquote_cypher(token: str) -> Any:
    """Parse a primitive or list literal from a Cypher SET/property assignment."""
    token = token.strip().rstrip(";")
    if token == "null":
        return None
    if token == "true":
        return True
    if token == "false":
        return False
    if token.startswith("'") and token.endswith("'"):
        inner = token[1:-1]
        return inner.replace("\\n", "\n").replace("\\'", "'").replace("\\\\", "\\")
    if token.startswith("[") and token.endswith("]"):
        inner = token[1:-1].strip()
        if not inner:
            return []
        items: List[Any] = []
        buf: List[str] = []
        in_str = False
        escaped = False
        for ch in inner:
            if escaped:
                buf.append(ch)
                escaped = False
            elif ch == "\\" and in_str:
                buf.append(ch)
                escaped = True
            elif ch == "'":
                in_str = not in_str
                buf.append(ch)
            elif ch == "," and not in_str:
                items.append(_unquote_cypher("".join(buf)))
                buf = []
            else:
                buf.append(ch)
        if buf:
            items.append(_unquote_cypher("".join(buf)))
        return items
    try:
        return int(token)
    except ValueError:
        try:
            return float(token)
        except ValueError:
            return token


def _split_top_level_commas(text: str) -> List[str]:
    """Split Cypher `SET k = v, k2 = v2` assignments without breaking quoted strings or brackets."""
    parts: List[str] = []
    buf: List[str] = []
    in_str = False
    escaped = False
    bracket_depth = 0
    for ch in text:
        if escaped:
            buf.append(ch)
            escaped = False
        elif ch == "\\" and in_str:
            buf.append(ch)
            escaped = True
        elif ch == "'":
            in_str = not in_str
            buf.append(ch)
        elif not in_str and ch in "([":
            bracket_depth += 1
            buf.append(ch)
        elif not in_str and ch in ")]":
            bracket_depth = max(0, bracket_depth - 1)
            buf.append(ch)
        elif ch == "," and not in_str and bracket_depth == 0:
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    if buf:
        parts.append("".join(buf).strip())
    return [p for p in parts if p]


def _parse_set_assignments(set_clause: str) -> Dict[str, Any]:
    """Extract property dictionary from Cypher SET assignments (e.g. `e.name = '...', e.summary = '...'`)."""
    props: Dict[str, Any] = {}
    for item in _split_top_level_commas(set_clause):
        if "=" not in item:
            continue
        lhs, rhs = item.split("=", 1)
        prop_name = lhs.strip().split(".")[-1]
        props[prop_name] = _unquote_cypher(rhs)
    return props


@dataclass
class GraphEdge:
    src: str
    rel_type: str
    dst: str
    props: Dict[str, Any]


class KbDiabetGraphDB:
    """
    Unified Neo4j / Cypher-backed Knowledge Base interface for `Kb_diabet`.
    Parses `kb_diabet.cypher` automatically and provides typed multi-hop traversal,
    patient clinical rule checking, Cypher execution, and RAG <-> KB link reinforcement.
    """

    def __init__(
        self,
        cypher_path: str | Path = DEFAULT_CYPHER_PATH,
        uri: Optional[str] = None,
        user: Optional[str] = None,
        password: Optional[str] = None,
        database: str = "kb_diabet",
        prefer_live_neo4j: bool = True,
    ) -> None:
        self.cypher_path = Path(cypher_path)
        self.uri = uri or os.getenv("NEO4J_URI", "bolt://localhost:7687")
        self.user = user or os.getenv("NEO4J_USER", "neo4j")
        self.password = password or os.getenv("NEO4J_PASSWORD", "neo4j123")
        self.database = database or os.getenv("NEO4J_DATABASE", "kb_diabet")

        self.driver = None
        self.backend_mode = "cypher_file_engine"

        # In-memory graph parsed verbatim from kb_diabet.cypher
        self.nodes: Dict[str, Dict[str, Any]] = {}
        self.edges: List[GraphEdge] = []
        self.adj_out: Dict[str, List[GraphEdge]] = defaultdict(list)
        self.adj_in: Dict[str, List[GraphEdge]] = defaultdict(list)

        if not self.cypher_path.exists():
            raise FileNotFoundError(f"Cypher script not found: {self.cypher_path}")

        self._load_cypher_file(self.cypher_path)
        self._load_persisted_dynamic_links()

        if prefer_live_neo4j:
            self._try_connect_neo4j()

    def _try_connect_neo4j(self) -> None:
        """Connect to live Neo4j Bolt server if neo4j Python driver & server are available."""
        try:
            from neo4j import GraphDatabase  # type: ignore

            driver = GraphDatabase.driver(self.uri, auth=(self.user, self.password))
            driver.verify_connectivity()
            self.driver = driver
            self.backend_mode = f"neo4j_bolt ({self.uri} / db={self.database})"
        except Exception:
            self.driver = None
            self.backend_mode = "cypher_file_engine"

    def close(self) -> None:
        """Close Bolt driver if connected."""
        if self.driver is not None:
            self.driver.close()
            self.driver = None

    def _add_edge(self, src: str, rel_type: str, dst: str, props: Optional[Dict[str, Any]] = None) -> None:
        """Insert or merge a directed relationship cleanly without duplicates."""
        props = props or {}
        for existing in self.adj_out[src]:
            if existing.rel_type == rel_type and existing.dst == dst:
                existing.props.update(props)
                return
        edge = GraphEdge(src=src, rel_type=rel_type, dst=dst, props=dict(props))
        self.edges.append(edge)
        self.adj_out[src].append(edge)
        self.adj_in[dst].append(edge)

    def _load_cypher_file(self, path: Path) -> None:
        """Parse MERGE/MATCH statements from `kb_diabet.cypher` into the typed graph store."""
        raw_text = path.read_text(encoding="utf-8")
        re_node = re.compile(r"^MERGE\s+\(\w+:([A-Za-z0-9_:]+)\s+\{id:\s*'([^']+)'\}\)\s*(?:SET\s+(.+))?$")
        re_chunk_edge = re.compile(
            r"^MATCH\s+\(c:Chunk\s+\{id:\s*'([^']+)'\}\),\s*\(\w+:(Source|Entity)\s+\{id:\s*'([^']+)'\}\)\s*"
            r"MERGE\s+\(c\)-\[:([A-Z0-9_]+)(?:\s+\{([^}]*)\})?\]->\(\w+\)$"
        )
        re_entity_rel = re.compile(
            r"^MATCH\s+\(a:Entity\s+\{id:\s*'([^']+)'\}\),\s*\(b:Entity\s+\{id:\s*'([^']+)'\}\)\s*"
            r"MERGE\s+\(a\)-\[r:([A-Z0-9_]+)\]->\(b\)\s*(?:SET\s+(.+))?$"
        )

        for raw_line in raw_text.splitlines():
            stmt = raw_line.strip().rstrip(";")
            if not stmt or stmt.startswith("//"):
                continue

            m_node = re_node.match(stmt)
            if m_node:
                labels = [lbl.strip() for lbl in m_node.group(1).split(":") if lbl.strip()]
                node_id = m_node.group(2)
                props = _parse_set_assignments(m_node.group(3) or "")
                props["id"] = node_id
                props["labels"] = labels
                self.nodes[node_id] = props
                continue

            m_ce = re_chunk_edge.match(stmt)
            if m_ce:
                src_id, _, dst_id, rel_type, raw_edge_props = m_ce.groups()
                edge_props: Dict[str, Any] = {}
                if raw_edge_props:
                    for kv in _split_top_level_commas(raw_edge_props):
                        if ":" in kv:
                            k, v = kv.split(":", 1)
                            edge_props[k.strip()] = _unquote_cypher(v)
                self._add_edge(src_id, rel_type, dst_id, edge_props)
                continue

            m_er = re_entity_rel.match(stmt)
            if m_er:
                src_id, dst_id, rel_type, set_clause = m_er.groups()
                props = _parse_set_assignments(set_clause or "")
                self._add_edge(src_id, rel_type, dst_id, props)

    def _load_persisted_dynamic_links(self) -> None:
        """Reload previously recorded RAG -> KB reinforcement edges if present."""
        if not DYNAMIC_LINKS_PATH.exists():
            return
        try:
            items = json.loads(DYNAMIC_LINKS_PATH.read_text(encoding="utf-8"))
            for item in items:
                if item.get("chunk_id") in self.nodes and item.get("entity_id") in self.nodes:
                    self._add_edge(
                        item["chunk_id"],
                        "RAG_LINKED_TO",
                        item["entity_id"],
                        {"confidence": item.get("confidence", 0.0), "reason": item.get("reason", "")},
                    )
        except Exception:
            pass

    def import_cypher_to_neo4j(self) -> Dict[str, Any]:
        """Push all statements from `kb_diabet.cypher` into a live Neo4j instance if connected."""
        if self.driver is None:
            return {"status": "offline", "message": "Neo4j server/driver not connected; running cypher_file_engine."}
        statements = [
            st.strip()
            for st in re.sub(r"//.*", "", self.cypher_path.read_text(encoding="utf-8")).split(";")
            if st.strip()
        ]
        executed = 0
        target_db = self.database
        try:
            with self.driver.session(database=target_db) as sess:
                for stmt in statements:
                    sess.run(stmt)
                    executed += 1
        except Exception:
            # Community edition fallback to default 'neo4j' database
            target_db = "neo4j"
            executed = 0
            with self.driver.session(database=target_db) as sess:
                for stmt in statements:
                    sess.run(stmt)
                    executed += 1
        return {"status": "ok", "database": target_db, "statements_executed": executed}

    def stats(self) -> Dict[str, Any]:
        """Return exact node and relationship counts across `Kb_diabet`."""
        by_label: Dict[str, int] = defaultdict(int)
        for node in self.nodes.values():
            for lbl in node.get("labels", []):
                by_label[lbl] += 1
        by_rel: Dict[str, int] = defaultdict(int)
        for edge in self.edges:
            by_rel[edge.rel_type] += 1

        return {
            "database": self.database,
            "backend_mode": self.backend_mode,
            "cypher_file": str(self.cypher_path),
            "total_nodes": len(self.nodes),
            "source_nodes": by_label["Source"],
            "chunk_nodes": by_label["Chunk"],
            "entity_nodes": by_label["Entity"],
            "entity_categories": {
                k: v for k, v in sorted(by_label.items()) if k not in {"Source", "Chunk", "Entity"}
            },
            "total_relationships": len(self.edges),
            "semantic_relations": sum(
                v for k, v in by_rel.items() if k not in {"FROM_SOURCE", "MENTIONS", "RAG_LINKED_TO"}
            ),
            "chunk_source_edges": by_rel["FROM_SOURCE"],
            "chunk_entity_mentions": by_rel["MENTIONS"],
            "dynamic_rag_links": by_rel["RAG_LINKED_TO"],
            "relationship_breakdown": dict(sorted(by_rel.items())),
        }

    def get_sources(self) -> List[Dict[str, Any]]:
        """Return all :Source nodes (Web URLs and PDF)."""
        return [n for n in self.nodes.values() if "Source" in n.get("labels", [])]

    def get_entities(self, category: Optional[str] = None) -> List[Dict[str, Any]]:
        """Return all :Entity nodes, optionally filtered by clinical category label."""
        result = []
        for n in self.nodes.values():
            lbls = n.get("labels", [])
            if "Entity" in lbls and (category is None or category in lbls):
                result.append(n)
        return sorted(result, key=lambda x: x["id"])

    def query_entities_and_neighbors(
        self,
        entity_ids: Iterable[str],
        max_hops: int = 2,
        include_chunks: bool = True,
    ) -> Dict[str, Any]:
        """
        Traverse 1..max_hops semantic neighborhood around seed entity IDs in `Kb_diabet`.
        Returns discovered entities, clinical relationship triples, connected Chunk IDs,
        expanded vocabulary terms for RAG, and the equivalent Neo4j Cypher query.
        """
        seeds = [eid for eid in entity_ids if eid in self.nodes]
        cypher_ids = ", ".join(f"'{eid}'" for eid in seeds)
        cypher_query = (
            f"MATCH p=(e:Entity)-[r*1..{max_hops}]-(n) "
            f"WHERE e.id IN [{cypher_ids}] AND NOT n:Chunk AND NOT n:Source "
            f"RETURN p LIMIT 60;"
        )

        visited_entities = set(seeds)
        triples: List[Dict[str, Any]] = []
        seen_triple_keys = set()
        queue = deque((eid, 0) for eid in seeds)

        while queue:
            cur_id, depth = queue.popleft()
            if depth >= max_hops:
                continue
            for edge in self.adj_out[cur_id]:
                if edge.rel_type in {"FROM_SOURCE", "MENTIONS", "RAG_LINKED_TO"}:
                    continue
                key = (edge.src, edge.rel_type, edge.dst)
                if key not in seen_triple_keys:
                    seen_triple_keys.add(key)
                    triples.append({
                        "hop": depth + 1,
                        "src_id": edge.src,
                        "src_name": self.nodes[edge.src].get("name", edge.src),
                        "rel_type": edge.rel_type,
                        "dst_id": edge.dst,
                        "dst_name": self.nodes[edge.dst].get("name", edge.dst),
                        "note": edge.props.get("note", ""),
                        "source_id": edge.props.get("source_id", ""),
                    })
                if edge.dst not in visited_entities and "Entity" in self.nodes[edge.dst].get("labels", []):
                    visited_entities.add(edge.dst)
                    queue.append((edge.dst, depth + 1))

            for edge in self.adj_in[cur_id]:
                if edge.rel_type in {"FROM_SOURCE", "MENTIONS", "RAG_LINKED_TO"}:
                    continue
                key = (edge.src, edge.rel_type, edge.dst)
                if key not in seen_triple_keys:
                    seen_triple_keys.add(key)
                    triples.append({
                        "hop": depth + 1,
                        "src_id": edge.src,
                        "src_name": self.nodes[edge.src].get("name", edge.src),
                        "rel_type": edge.rel_type,
                        "dst_id": edge.dst,
                        "dst_name": self.nodes[edge.dst].get("name", edge.dst),
                        "note": edge.props.get("note", ""),
                        "source_id": edge.props.get("source_id", ""),
                    })
                if edge.src not in visited_entities and "Entity" in self.nodes[edge.src].get("labels", []):
                    visited_entities.add(edge.src)
                    queue.append((edge.src, depth + 1))

        chunk_links: Dict[str, List[str]] = defaultdict(list)
        if include_chunks:
            for eid in visited_entities:
                for edge in self.adj_in[eid]:
                    if edge.rel_type in {"MENTIONS", "RAG_LINKED_TO"}:
                        chunk_links[edge.src].append(eid)

        expansion_terms: List[str] = []
        for eid in sorted(visited_entities):
            node = self.nodes[eid]
            expansion_terms.append(node.get("name", ""))
            for kw in node.get("keywords", [])[:4]:
                expansion_terms.append(kw)

        return {
            "seed_entities": seeds,
            "cypher_query": cypher_query,
            "neighbor_entities": [self.nodes[eid] for eid in sorted(visited_entities)],
            "triples": triples,
            "chunk_entity_map": dict(chunk_links),
            "expansion_terms": expansion_terms,
        }

    def query_patient_clinical_rules(
        self,
        fpg: Optional[float] = None,
        hba1c: Optional[float] = None,
        ogtt: Optional[float] = None,
        egfr: Optional[float] = None,
        bmi: Optional[float] = None,
        medications: Optional[List[str]] = None,
        heart_failure: bool = False,
        acute_illness_or_surgery: bool = False,
    ) -> Dict[str, Any]:
        """
        Evaluate structured patient clinical metrics against WHO/CDC/ADA/QĐ 5481 rules
        and fetch directly coupled Neo4j safety triples & substitute drugs from `Kb_diabet`.
        """
        meds_lower = [m.strip().lower() for m in (medications or []) if m.strip()]
        triggered_entity_ids: List[str] = []
        assessments: List[Dict[str, Any]] = []
        cypher_queries: List[str] = []

        # 1. Glycemic diagnosis classification
        glycemic_status = "Chưa đủ dữ kiện chỉ số đường huyết"
        if (fpg is not None and fpg >= 126) or (hba1c is not None and hba1c >= 6.5) or (ogtt is not None and ogtt >= 200):
            glycemic_status = "NGƯỠNG CHẨN ĐOÁN ĐÁI THÁO ĐƯỜNG (>= 126 mg/dL FPG hoặc HbA1c >= 6.5% hoặc OGTT >= 200 mg/dL)"
            triggered_entity_ids.append("DIS_T2D")
            if fpg is not None:
                triggered_entity_ids.append("BIO_FPG")
            if hba1c is not None:
                triggered_entity_ids.append("BIO_HBA1C")
            if ogtt is not None:
                triggered_entity_ids.append("BIO_OGTT")
            assessments.append({
                "rule": "DIAGNOSIS_DIABETES",
                "severity": "HIGH",
                "detail": "Thỏa mãn tiêu chí sinh hóa Đái tháo đường (cần lặp lại xét nghiệm ngày khác nếu không có triệu chứng 4T rõ rệt).",
                "source": "WEB_ADA_2025 / PDF Trang 1",
            })
        elif (
            (fpg is not None and 100 <= fpg < 126)
            or (hba1c is not None and 5.7 <= hba1c < 6.5)
            or (ogtt is not None and 140 <= ogtt < 200)
        ):
            glycemic_status = "TIỀN ĐÁI THÁO ĐƯỜNG (Prediabetes: IFG 100-125 / HbA1c 5.7-6.4% / IGT 140-199)"
            triggered_entity_ids.extend(["DIS_PREDIAB", "INT_LIFESTYLE_150", "INT_DIET_VIETNAM"])
            if fpg is not None:
                triggered_entity_ids.append("BIO_FPG")
            if hba1c is not None:
                triggered_entity_ids.append("BIO_HBA1C")
            if ogtt is not None:
                triggered_entity_ids.append("BIO_OGTT")
            assessments.append({
                "rule": "PREDIABETES_INTERVENTION",
                "severity": "MODERATE",
                "detail": "Đảo ngược được bằng can thiệp lối sống tích cực (giảm >= 7% cân nặng, vận động >= 150 phút/tuần).",
                "source": "WEB_CDC_2025 / PDF Trang 1",
            })
        elif fpg is not None or hba1c is not None:
            glycemic_status = "Đường huyết / HbA1c trong giới hạn bình thường"
            if fpg is not None:
                triggered_entity_ids.append("BIO_FPG")
            if hba1c is not None:
                triggered_entity_ids.append("BIO_HBA1C")

        # 2. Asian BMI stratification
        if bmi is not None:
            triggered_entity_ids.append("BIO_BMI_ASIA")
            if bmi >= 25.0:
                triggered_entity_ids.append("RISK_OVERWEIGHT")
                assessments.append({
                    "rule": "BMI_ASIA_OBESITY",
                    "severity": "MODERATE",
                    "detail": f"BMI = {bmi:.1f} kg/m2 thuộc ngưỡng Béo phì chuẩn Châu Á (>= 25.0 kg/m2), tăng mạnh đề kháng insulin.",
                    "source": "PDF QĐ 5481 Trang 1",
                })
            elif bmi >= 23.0:
                triggered_entity_ids.append("RISK_OVERWEIGHT")
                assessments.append({
                    "rule": "BMI_ASIA_OVERWEIGHT",
                    "severity": "MODERATE",
                    "detail": f"BMI = {bmi:.1f} kg/m2 thuộc ngưỡng Thừa cân chuẩn Châu Á (23.0 - 24.9 kg/m2), cần tầm soát ĐTĐ.",
                    "source": "PDF QĐ 5481 Trang 1",
                })

        # 3. Renal function (eGFR) + Metformin safety
        if egfr is not None:
            triggered_entity_ids.extend(["BIO_EGFR", "CMP_NEPHROPATHY"])
            if egfr < 30:
                triggered_entity_ids.extend(["CND_EGFR_LT30", "DRG_METFORMIN", "CMP_LACTIC_ACID", "DRG_DPP4I", "DRG_SGLT2I"])
                cypher_queries.append(
                    "MATCH (d:Drug {id:'DRG_METFORMIN'})-[r1:CONTRAINDICATED_IN]->(c:Condition {id:'CND_EGFR_LT30'}), "
                    "(d)-[r2:SUBSTITUTE_WHEN]->(alt:Drug) RETURN d.name, r1.note, alt.name, r2.note;"
                )
                assessments.append({
                    "rule": "EGFR_LT30_METFORMIN_CONTRAINDICATION",
                    "severity": "CRITICAL" if any("metformin" in m for m in meds_lower) else "HIGH",
                    "detail": f"eGFR = {egfr:.0f} mL/phút (< 30): CHỐNG CHỈ ĐỊNH TUYỆT ĐỐI Metformin do nguy cơ nhiễm toan lactic; cân nhắc DPP-4i chỉnh liều / Linagliptin hoặc Insulin.",
                    "source": "PDF QĐ 5481 Trang 3 / WEB_VINMEC_REGIMEN",
                })
            elif egfr < 45:
                triggered_entity_ids.extend(["CND_EGFR_30_44", "DRG_METFORMIN"])
                assessments.append({
                    "rule": "EGFR_30_44_METFORMIN_REDUCE",
                    "severity": "HIGH",
                    "detail": f"eGFR = {egfr:.0f} mL/phút (30-44): Giảm 50% liều tối đa Metformin, không khởi trị mới, theo dõi eGFR mỗi 3 tháng.",
                    "source": "PDF QĐ 5481 Trang 3",
                })
            elif egfr < 60:
                triggered_entity_ids.append("DRG_METFORMIN")
                assessments.append({
                    "rule": "EGFR_45_59_MONITOR",
                    "severity": "LOW",
                    "detail": f"eGFR = {egfr:.0f} mL/phút (45-59): Duy trì Metformin nhưng kiểm tra chức năng thận định kỳ 3-6 tháng.",
                    "source": "PDF QĐ 5481 Trang 3",
                })

        # 4. Heart failure & acute surgery guards
        if heart_failure:
            triggered_entity_ids.extend(["CND_HF_III_IV", "DRG_PIO", "DRG_SGLT2I"])
            cypher_queries.append(
                "MATCH (d:Drug {id:'DRG_PIO'})-[r:CONTRAINDICATED_IN]->(c:Condition {id:'CND_HF_III_IV'}) "
                "OPTIONAL MATCH (d)-[s:SUBSTITUTE_WHEN]->(alt:Drug) RETURN d.name, r.note, alt.name;"
            )
            assessments.append({
                "rule": "HF_PIOGLITAZONE_CONTRAINDICATION",
                "severity": "CRITICAL" if any("pio" in m or "tzd" in m for m in meds_lower) else "HIGH",
                "detail": "Suy tim độ III-IV: CHỐNG CHỈ ĐỊNH TUYỆT ĐỐI Pioglitazone (TZD) do gây giữ nước; ưu tiên SGLT2i.",
                "source": "PDF QĐ 5481 Trang 3",
            })

        if acute_illness_or_surgery:
            triggered_entity_ids.extend(["CND_SURGERY_ACUTE", "DRG_SGLT2I", "DRG_METFORMIN", "CMP_DKA_HHS"])
            assessments.append({
                "rule": "PERIOPERATIVE_HOLD_SGLT2_METFORMIN",
                "severity": "HIGH",
                "detail": "Phẫu thuật/mất nước/bệnh cấp tính: Ngừng tạm thời SGLT2i (tránh euglycemic DKA) và Metformin.",
                "source": "PDF QĐ 5481 Trang 3",
            })

        return {
            "glycemic_status": glycemic_status,
            "triggered_entities": list(dict.fromkeys(triggered_entity_ids)),
            "assessments": assessments,
            "cypher_queries": cypher_queries,
        }

    def add_dynamic_chunk_entity_link(
        self,
        chunk_id: str,
        entity_id: str,
        confidence: float,
        reason: str,
    ) -> Dict[str, Any]:
        """
        Write-back link (`RAG -> Kb_diabet`): records a reinforced (:Chunk)-[:RAG_LINKED_TO]->(:Entity)
        edge both in memory/Neo4j and in outputs/dynamic_rag_kb_links.json.
        """
        if chunk_id not in self.nodes or entity_id not in self.nodes:
            return {"status": "ignored", "reason": "chunk_id or entity_id not in graph"}

        self._add_edge(chunk_id, "RAG_LINKED_TO", entity_id, {"confidence": round(confidence, 4), "reason": reason})

        if self.driver is not None:
            cypher = (
                "MATCH (c:Chunk {id: $cid}), (e:Entity {id: $eid}) "
                "MERGE (c)-[r:RAG_LINKED_TO]->(e) "
                "SET r.confidence = $conf, r.reason = $reason"
            )
            try:
                with self.driver.session(database=self.database) as sess:
                    sess.run(cypher, cid=chunk_id, eid=entity_id, conf=float(confidence), reason=reason)
            except Exception:
                pass

        DYNAMIC_LINKS_PATH.parent.mkdir(parents=True, exist_ok=True)
        existing: List[Dict[str, Any]] = []
        if DYNAMIC_LINKS_PATH.exists():
            try:
                existing = json.loads(DYNAMIC_LINKS_PATH.read_text(encoding="utf-8"))
            except Exception:
                existing = []
        key_pair = {(x["chunk_id"], x["entity_id"]): idx for idx, x in enumerate(existing)}
        record = {
            "chunk_id": chunk_id,
            "entity_id": entity_id,
            "confidence": round(confidence, 4),
            "reason": reason,
        }
        if (chunk_id, entity_id) in key_pair:
            existing[key_pair[(chunk_id, entity_id)]] = record
        else:
            existing.append(record)
        DYNAMIC_LINKS_PATH.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"status": "linked", "record": record}

    def execute_cypher(self, cypher: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Execute an ad-hoc Cypher query on live Neo4j when online, or evaluate common Cypher
        read patterns against the parsed `kb_diabet.cypher` in-memory graph engine.
        """
        params = params or {}
        cleaned = cypher.strip().rstrip(";")

        if self.driver is not None:
            try:
                with self.driver.session(database=self.database) as sess:
                    records = [dict(rec) for rec in sess.run(cleaned, **params)]
                return {"backend": self.backend_mode, "row_count": len(records), "rows": records}
            except Exception as exc:
                return {"backend": self.backend_mode, "error": str(exc), "rows": []}

        # Pure-Python interpreter for interactive Cypher Explorer presets & common MATCH queries
        low = cleaned.lower()
        rows: List[Dict[str, Any]] = []

        # 1. Node count / relationship count
        if "count(n)" in low:
            return {"backend": self.backend_mode, "row_count": 1, "rows": [{"count(n)": len(self.nodes)}]}
        if "count(r)" in low:
            return {"backend": self.backend_mode, "row_count": 1, "rows": [{"count(r)": len(self.edges)}]}

        # 2. Match a specific entity id neighborhood: e.g. {id:'DIS_T2D'} or {id: 'DRG_METFORMIN'}
        m_id = re.search(r"\{id\s*:\s*'([^']+)'\}", cleaned)
        if m_id and ("match p=" in low or "*1.." in low or "-[r" in low):
            seed_id = m_id.group(1)
            hops_match = re.search(r"\*1\.\.(\d+)", low)
            max_hops = int(hops_match.group(1)) if hops_match else 1
            sub = self.query_entities_and_neighbors([seed_id], max_hops=max_hops, include_chunks=True)
            for tr in sub["triples"][:60]:
                rows.append({
                    "src": tr["src_id"],
                    "src_name": tr["src_name"],
                    "rel": tr["rel_type"],
                    "dst": tr["dst_id"],
                    "dst_name": tr["dst_name"],
                    "note": tr["note"],
                    "source": tr["source_id"],
                })
            return {"backend": self.backend_mode, "row_count": len(rows), "rows": rows}

        # 3. Match Sources
        if "(s:source)" in low:
            for s in self.get_sources():
                rows.append({
                    "id": s["id"],
                    "type": s.get("source_type"),
                    "publisher": s.get("publisher"),
                    "title": s.get("title"),
                    "url": s.get("url"),
                })
            return {"backend": self.backend_mode, "row_count": len(rows), "rows": rows}

        # 4. Match relationship type directly: e.g. -[r:CONTRAINDICATED_IN]-> or -[r:SUBSTITUTE_WHEN]->
        m_rel = re.search(r"-\[[a-z0-9_]*:([A-Z0-9_]+)\]->", cleaned)
        if m_rel:
            rtype = m_rel.group(1)
            for edge in self.edges:
                if edge.rel_type == rtype:
                    rows.append({
                        "src": self.nodes[edge.src].get("name", edge.src),
                        "rel": edge.rel_type,
                        "dst": self.nodes[edge.dst].get("name", edge.dst),
                        "note": edge.props.get("note", ""),
                        "source_id": edge.props.get("source_id", ""),
                    })
            return {"backend": self.backend_mode, "row_count": len(rows), "rows": rows}

        # 5. Match node label: e.g. MATCH (n:Drug)
        m_lbl = re.search(r"\([a-z0-9_]*:([A-Z][A-Za-z0-9_]*)\)", cleaned)
        if m_lbl:
            lbl = m_lbl.group(1)
            for node in self.nodes.values():
                if lbl in node.get("labels", []):
                    rows.append({
                        "id": node["id"],
                        "labels": node["labels"],
                        "name": node.get("name", node.get("heading", node.get("title", node["id"]))),
                        "summary": node.get("summary", node.get("citation_label", "")),
                    })
            return {"backend": self.backend_mode, "row_count": len(rows), "rows": rows}

        # Default: sample entities + triples
        for edge in self.edges[:40]:
            if edge.rel_type not in {"FROM_SOURCE", "MENTIONS"}:
                rows.append({
                    "src": self.nodes[edge.src].get("name", edge.src),
                    "rel": edge.rel_type,
                    "dst": self.nodes[edge.dst].get("name", edge.dst),
                    "note": edge.props.get("note", ""),
                })
        return {"backend": self.backend_mode, "row_count": len(rows), "rows": rows}


if __name__ == "__main__":
    db = KbDiabetGraphDB()
    print("KB_DIABET Stats:")
    print(json.dumps(db.stats(), ensure_ascii=False, indent=2))
    print("\nSample Rule Check (FPG=138, HbA1c=7.4, eGFR=28, Metformin):")
    print(
        json.dumps(
            db.query_patient_clinical_rules(fpg=138, hba1c=7.4, egfr=28, bmi=25.6, medications=["Metformin"]),
            ensure_ascii=False,
            indent=2,
        )
    )
    db.close()
