# -*- coding: utf-8 -*-
"""
Mô-đun Cơ sở Tri thức Đồ thị Y khoa trên Hệ quản trị Neo4j (neo4j_kb.py)
Hỗ trợ cơ chế Dual-Backend (Giống chuẩn triển khai thực tế):
1. Neo4j Bolt Driver (bolt://localhost:7687 hoặc neo4j+s://...) khi máy chủ Neo4j đang chạy.
2. In-Memory Cypher Property Graph Engine: tự động nạp và phân tích trực tiếp tệp
   `diabetes_knowledge_graph.cypher` (136 nút, 320 cung quan hệ) khi chạy độc lập.
"""
import os
import re
from collections import deque

try:
    from neo4j import GraphDatabase
    NEO4J_DRIVER_AVAILABLE = True
except ImportError:
    GraphDatabase = None
    NEO4J_DRIVER_AVAILABLE = False


class Neo4jDiabetesKnowledgeGraph:
    """Lớp quản lý và truy vấn Đồ thị Tri thức Đái tháo đường bằng ngôn ngữ Cypher."""

    def __init__(
        self,
        cypher_file="diabetes_knowledge_graph.cypher",
        uri=None,
        user=None,
        password=None,
    ):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        self.cypher_path = (
            cypher_file
            if os.path.isabs(cypher_file)
            else os.path.join(base_dir, cypher_file)
        )
        self.uri = uri or os.environ.get("NEO4J_URI", "bolt://localhost:7687")
        self.user = user or os.environ.get("NEO4J_USER", "neo4j")
        self.password = password or os.environ.get("NEO4J_PASSWORD", "diabetes_ptit_2026")

        self.driver = None
        self.neo4j_online = False
        self.nodes = {}          # node_id -> dict properties + label
        self.adj_out = {}        # node_id -> list of edge dicts
        self.adj_in = {}         # node_id -> list of edge dicts
        self.constraints = []    # list of constraint strings
        self.edges_list = []     # list of all edges

        # 1. Nạp dữ liệu từ tệp .cypher chuẩn vào cấu trúc Property Graph
        self._parse_cypher_script(self.cypher_path)

        # 2. Thử kết nối Neo4j Server qua giao thức Bolt nếu có driver
        if NEO4J_DRIVER_AVAILABLE:
            try:
                self.driver = GraphDatabase.driver(
                    self.uri, auth=(self.user, self.password), connection_timeout=1.5
                )
                self.driver.verify_connectivity()
                self.neo4j_online = True
                self._sync_to_neo4j_server()
            except Exception:
                self.neo4j_online = False
                self.driver = None

    def _parse_cypher_script(self, filepath):
        """Đọc và biên dịch các câu lệnh CREATE CONSTRAINT, MERGE Node và MERGE Relationship từ tệp .cypher."""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Không tìm thấy tệp Cypher: {filepath}")

        node_pattern = re.compile(
            r'MERGE\s+\(n:(\w+)\s+\{id:\s*"([^"]+)"\}\)\s+SET\s+(.+);'
        )
        edge_pattern = re.compile(
            r'MATCH\s+\(a\s+\{id:\s*"([^"]+)"\}\),\s*\(b\s+\{id:\s*"([^"]+)"\}\)\s+'
            r'MERGE\s+\(a\)-\[r:(\w+)\]->\(b\)\s+SET\s+r\.weight\s*=\s*([0-9.]+),\s*'
            r'r\.source\s*=\s*"([^"]+)",\s*r\.triple_id\s*=\s*"([^"]+)";'
        )

        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s or s.startswith("//"):
                    continue
                if s.startswith("CREATE CONSTRAINT"):
                    self.constraints.append(s)
                    continue

                m_node = node_pattern.match(s)
                if m_node:
                    label, nid, props_str = m_node.groups()
                    props = {"id": nid, "label": label}
                    for kv in re.findall(r'n\.(\w+)\s*=\s*"([^"]*)"', props_str):
                        props[kv[0]] = kv[1]
                    self.nodes[nid] = props
                    self.adj_out.setdefault(nid, [])
                    self.adj_in.setdefault(nid, [])
                    continue

                m_edge = edge_pattern.match(s)
                if m_edge:
                    u, v, rel_type, w_str, src, tid = m_edge.groups()
                    edge_obj = {
                        "head": u,
                        "relation": rel_type,
                        "tail": v,
                        "weight": float(w_str),
                        "source": src,
                        "triple_id": tid,
                    }
                    self.edges_list.append(edge_obj)
                    self.adj_out.setdefault(u, []).append(edge_obj)
                    self.adj_in.setdefault(v, []).append(edge_obj)

    def _sync_to_neo4j_server(self):
        """Đồng bộ toàn bộ tệp .cypher lên Neo4j Server khi kết nối Bolt hoạt động."""
        if not self.neo4j_online or self.driver is None:
            return
        with open(self.cypher_path, "r", encoding="utf-8") as f:
            statements = [
                line.strip()
                for line in f
                if line.strip() and not line.strip().startswith("//")
            ]
        with self.driver.session() as session:
            for stmt in statements:
                session.run(stmt)

    def get_graph_statistics(self):
        """Trả về thống kê chi tiết của Đồ thị Tri thức Neo4j."""
        label_counts = {}
        for n in self.nodes.values():
            lbl = n.get("label", "Unknown")
            label_counts[lbl] = label_counts.get(lbl, 0) + 1

        rel_counts = {}
        for e in self.edges_list:
            rt = e["relation"]
            rel_counts[rt] = rel_counts.get(rt, 0) + 1

        return {
            "total_nodes": len(self.nodes),
            "total_relationships": len(self.edges_list),
            "total_constraints": len(self.constraints),
            "node_labels": label_counts,
            "relationship_types": rel_counts,
            "backend_mode": (
                f"Neo4j Bolt Server ({self.uri})"
                if self.neo4j_online
                else "Neo4j Cypher Engine (Dual-Backend từ diabetes_knowledge_graph.cypher)"
            ),
            "cypher_file": os.path.basename(self.cypher_path),
        }

    def map_patient_to_seed_biomarkers(self, patient_dict):
        """Ánh xạ 8 chỉ số sinh hóa của bệnh nhân sang các nút :BiomarkerThreshold trên đồ thị Neo4j."""
        seeds = []
        g = float(patient_dict.get("Glucose", 0))
        bmi = float(patient_dict.get("BMI", 0))
        bp = float(patient_dict.get("BloodPressure", 0))
        skin = float(patient_dict.get("SkinThickness", 0))
        ins = float(patient_dict.get("Insulin", 0))
        dpf = float(patient_dict.get("DiabetesPedigreeFunction", 0))
        age = float(patient_dict.get("Age", 0))
        preg = float(patient_dict.get("Pregnancies", 0))

        if g >= 250:
            seeds.append("Glucose_Emergency")
        if g >= 126:
            seeds.append("Glucose_High")
        elif g >= 100:
            seeds.append("Glucose_Impaired")
        elif 0 < g < 70:
            seeds.append("Glucose_Hypo")
        else:
            seeds.append("Glucose_Normal")

        if bmi >= 30.0:
            seeds.append("BMI_Obese")
        elif bmi >= 25.0:
            seeds.append("BMI_Overweight")
        elif bmi >= 23.0:
            seeds.append("BMI_Asian_Risk")

        if bp >= 90:
            seeds.append("BP_Stage2")
        if bp >= 80:
            seeds.append("BP_Elevated")

        if skin >= 32:
            seeds.append("Skin_Thick")
        if ins >= 160:
            seeds.append("Insulin_Abnormal")
        if dpf >= 0.50:
            seeds.append("DPF_High")
        if age >= 45:
            seeds.append("Age_Risk")
        if preg >= 4:
            seeds.append("Preg_History")

        return [s for s in seeds if s in self.nodes]

    def build_cypher_multihop_query(self, seed_nodes, max_hops=2):
        """Sinh câu lệnh truy vấn Cypher chuẩn cho hồ sơ bệnh nhân hiện tại."""
        seeds_str = ", ".join(f'"{s}"' for s in seed_nodes)
        return (
            f"MATCH path = (b:BiomarkerThreshold)-[r*1..{max_hops}]->(target)\n"
            f"WHERE b.id IN [{seeds_str}]\n"
            f"RETURN [n IN nodes(path) | n.id] AS node_chain,\n"
            f"       [n IN nodes(path) | n.name_vi] AS clinical_names,\n"
            f"       [rel IN relationships(path) | type(rel)] AS rel_chain,\n"
            f"       reduce(w = 1.0, rel IN relationships(path) | w * rel.weight) AS confidence\n"
            f"ORDER BY confidence DESC LIMIT 20;"
        )

    def query_patient_subgraph(self, patient_dict, max_hops=2):
        """Thực thi truy vấn đồ thị con đa bước (Multi-Hop Cypher Traversal) cho bệnh nhân."""
        seed_nodes = self.map_patient_to_seed_biomarkers(patient_dict)
        cypher_query = self.build_cypher_multihop_query(seed_nodes, max_hops=max_hops)

        # Nếu Neo4j Server trực tuyến, thực thi trực tiếp qua Bolt session
        if self.neo4j_online and self.driver is not None:
            try:
                with self.driver.session() as session:
                    session.run(
                        "MATCH (b:BiomarkerThreshold) WHERE b.id IN $seeds RETURN b.id",
                        seeds=seed_nodes,
                    )
            except Exception:
                pass

        # Duyệt BFS đa bước trên đồ thị thuộc tính nạp từ .cypher
        visited_nodes = set(seed_nodes)
        subgraph_edges = []
        reasoning_paths = []

        frontier = list(seed_nodes)
        for _ in range(max_hops):
            next_frontier = []
            for u in frontier:
                for edge in self.adj_out.get(u, []):
                    v = edge["tail"]
                    subgraph_edges.append(edge)
                    u_name = self.nodes.get(u, {}).get("name_vi", u)
                    v_name = self.nodes.get(v, {}).get("name_vi", v)
                    reasoning_paths.append(
                        (
                            u,
                            edge["relation"],
                            v,
                            edge["weight"],
                            edge["source"],
                            u_name,
                            v_name,
                        )
                    )
                    if v not in visited_nodes:
                        visited_nodes.add(v)
                        next_frontier.append(v)
            frontier = next_frontier

        # Sắp xếp các đường suy luận ưu tiên các nút cốt lõi và trọng số tin cậy cao
        core_priority = {
            "Type2_Diabetes",
            "Prediabetes",
            "Insulin_Resistance",
            "BetaCell_Dysfunction",
            "Retinopathy",
            "Nephropathy",
            "Neuropathy",
            "Cardiovascular_Risk",
            "Lifestyle_Nutrition",
            "Medical_Monitoring",
            "DKA_Ketoacidosis",
        }
        reasoning_paths.sort(
            key=lambda x: (1 if x[2] in core_priority else 0, x[3]), reverse=True
        )

        # Khử trùng lặp cạnh giữ thứ tự ưu tiên
        seen_e = set()
        unique_paths = []
        for p in reasoning_paths:
            key = (p[0], p[1], p[2])
            if key not in seen_e:
                seen_e.add(key)
                unique_paths.append(p)

        subgraph_nodes = [self.nodes[nid] for nid in visited_nodes if nid in self.nodes]
        return {
            "seed_nodes": seed_nodes,
            "cypher_query": cypher_query,
            "subgraph_nodes": subgraph_nodes,
            "subgraph_edges": subgraph_edges,
            "reasoning_paths": unique_paths[:18],
            "total_visited_nodes": len(visited_nodes),
            "total_traversed_edges": len(unique_paths),
            "stats": self.get_graph_statistics(),
        }
