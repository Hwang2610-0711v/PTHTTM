"""
run_demo.py
-----------
Executes end-to-end verification, benchmark comparison, figure generation, and saves
complete demo results for `KB + RAG <-> Neo4j Kb_diabet`:
  1. Re-verifies Web + PDF source stats and `kb_diabet.cypher` integrity.
  2. Benchmarks Baseline BM25 vs SVD Dense Vector vs Bidirectional `RAG <----> Kb_diabet` (RRF)
     on the 12-query benchmark (`eval/eval_queries.json`).
  3. Runs 5 clinical consultation scenarios end-to-end + tests dynamic `(:Chunk)-[:RAG_LINKED_TO]->(:Entity)`.
  4. Generates 3 high-resolution PNG figures in `outputs/`.
  5. Exports `outputs/demo_results.json`, `DEMO_KET_QUA.md`, and `DEMO_KET_QUA.html`.
"""

from __future__ import annotations

import html
import json
import math
from pathlib import Path
from typing import Any, Dict, List
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

from kb_diabet_neo4j import KbDiabetGraphDB
from rag_kb_link import RagKbDiabetLinker

BASE_DIR = Path(__file__).resolve().parent
EVAL_PATH = BASE_DIR / "eval" / "eval_queries.json"
OUTPUTS_DIR = BASE_DIR / "outputs"
DEMO_JSON_OUT = OUTPUTS_DIR / "demo_results.json"
DEMO_MD_OUT = BASE_DIR / "DEMO_KET_QUA.md"
DEMO_HTML_OUT = BASE_DIR / "DEMO_KET_QUA.html"


def evaluate_retrieval_method(
    linker: RagKbDiabetLinker,
    queries: List[Dict[str, Any]],
    mode: str,
) -> Dict[str, Any]:
    """Compute Recall@1, Recall@3, Recall@5, MRR, and Source Grounding Rate (%) on eval_queries."""
    rec1_hits = 0
    rec3_hits = 0
    rec5_hits = 0
    rr_sum = 0.0
    grounded_hits = 0
    per_query: List[Dict[str, Any]] = []

    for item in queries:
        q = item["query"]
        expected = set(item["expected_chunks"])
        if mode == "BM25":
            docs = linker.retrieve_bm25_only(q, top_k=5)
            ranks = [d["chunk_id"] for d in docs]
            grounded = False  # Pure lexical retriever has no KB entity/rule verification link
        elif mode == "SVD_DENSE":
            docs = linker.retrieve_dense_only(q, top_k=5)
            ranks = [d["chunk_id"] for d in docs]
            grounded = False  # Pure vector retriever has no KB entity/rule verification link
        elif mode == "BIDIRECTIONAL_RAG_KB":
            res = linker.ask(q, patient_profile=item.get("patient_profile"), top_k=5, record_discovery_link=False)
            docs = res["direction_2_kb_to_rag"]["retrieved_chunks"]
            ranks = [d["chunk_id"] for d in docs]
            # Verifies BOTH Neo4j entity/Cypher trace AND Web URL / PDF page provenance
            grounded = (
                len(res["direction_1_rag_to_kb"]["seed_entities"]) >= 1
                and len(res["direction_1_rag_to_kb"]["executed_cypher"]) >= 1
                and all(bool(c.get("reference")) for c in res["citations"][:3])
            )
        else:
            raise ValueError(f"Unknown eval mode: {mode}")

        r1 = int(any(cid in expected for cid in ranks[:1]))
        r3 = int(any(cid in expected for cid in ranks[:3]))
        r5 = int(any(cid in expected for cid in ranks[:5]))
        rr = 0.0
        for pos, cid in enumerate(ranks[:5], start=1):
            if cid in expected:
                rr = 1.0 / pos
                break

        rec1_hits += r1
        rec3_hits += r3
        rec5_hits += r5
        rr_sum += rr
        grounded_hits += int(grounded)
        per_query.append({
            "id": item["id"],
            "top3": ranks[:3],
            "expected": item["expected_chunks"],
            "hit_at_3": bool(r3),
            "rr": round(rr, 4),
        })

    n = max(1, len(queries))
    return {
        "mode": mode,
        "num_queries": len(queries),
        "recall_at_1": round(rec1_hits / n, 4),
        "recall_at_3": round(rec3_hits / n, 4),
        "recall_at_5": round(rec5_hits / n, 4),
        "mrr": round(rr_sum / n, 4),
        "grounding_rate": round(grounded_hits / n, 4),
        "per_query": per_query,
    }


def generate_schema_diagram(stats: Dict[str, Any], out_path: Path) -> None:
    """Create Figure 1: Architecture & Explicit Bidirectional Code Link `RAG <----> Kb_diabet`."""
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    fig, ax = plt.subplots(figsize=(13.5, 7.6), dpi=180)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 62)
    ax.axis("off")
    fig.patch.set_facecolor("#F8FAFC")

    ax.text(
        50, 58.6,
        "KIẾN TRÚC LIÊN KẾT HAI CHIỀU: RAG  <---->  NEO4J KNOWLEDGE BASE (Kb_diabet)",
        ha="center", va="center", fontsize=14, fontweight="bold", color="#0F172A",
    )
    ax.text(
        50, 55.3,
        f"Dữ liệu thực nghiệm: {stats['source_nodes']} Nguồn (6 Web Links + 1 PDF 5 trang)  |  "
        f"{stats['chunk_nodes']} Chunks  |  {stats['entity_nodes']} Entities  |  {stats['total_relationships']} Quan hệ trong kb_diabet.cypher",
        ha="center", va="center", fontsize=9.8, color="#334155",
    )

    def box(x: float, y: float, w: float, h: float, title: str, lines: List[str], fc: str, ec: str, title_c: str = "#0F172A") -> None:
        patch = FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.4",
            facecolor=fc, edgecolor=ec, linewidth=1.8, zorder=2,
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h - 2.3, title, ha="center", va="top", fontsize=10.2, fontweight="bold", color=title_c, zorder=3)
        ax.text(x + 1.4, y + h - 5.0, "\n".join(lines), ha="left", va="top", fontsize=8.6, color="#1E293B", linespacing=1.38, zorder=3)

    # Left: Multi-source ingestion
    box(
        3.0, 35.5, 25.5, 16.5,
        "1. NGUỒN TRI THỨC ĐA DẠNG",
        [
            "• 6 Link Web chuẩn y khoa:",
            "  WHO, CDC, ADA, Vinmec (x2),",
            "  Nhà thuốc Long Châu",
            "• 1 File PDF dữ liệu (5 trang):",
            "  QĐ 5481/QĐ-BYT & ADA",
            "  đọc runtime qua pdf_reader.py",
        ],
        fc="#EFF6FF", ec="#2563EB", title_c="#1D4ED8",
    )

    box(
        3.0, 12.0, 25.5, 18.0,
        "2. RAG CORPUS & VECTOR/BM25",
        [
            f"• {stats['chunk_nodes']} Chunks có dấu trang/URL",
            "• Sparse Index: BM25 Tiếng Việt",
            "  (unigram + bigram chuẩn hóa)",
            "• Dense Index: TF-IDF + SVD 16-d",
            "• Reciprocal Rank Fusion (RRF):",
            "  BM25 + Dense SVD + Graph Link",
        ],
        fc="#ECFDF5", ec="#059669", title_c="#047857",
    )

    # Center: Bidirectional Code Link Bridge
    box(
        36.0, 20.5, 28.0, 23.0,
        "3. CODE LINK (rag_kb_link.py)",
        [
            "CHIỀU 1: RAG  --->  Kb_diabet",
            "• Trích xuất thực thể + chỉ số",
            "  (FPG, HbA1c, eGFR, BMI, Thuốc)",
            "• Sinh & chạy truy vấn Cypher",
            "• Ghi nhận (:Chunk)-[:RAG_LINKED_TO]",
            "",
            "CHIỀU 2: Kb_diabet  --->  RAG",
            "• Mở rộng từ khóa 1-2 hop đồ thị",
            "• Truyền thuốc thay thế & cảnh báo",
            "• Chấm điểm (:Chunk)-[:MENTIONS]",
        ],
        fc="#FFF7ED", ec="#EA580C", title_c="#C2410C",
    )

    # Right: Neo4j Kb_diabet
    box(
        71.5, 31.0, 25.5, 21.0,
        "4. NEO4J DB: Kb_diabet",
        [
            "• File script: kb_diabet.cypher",
            f"• {stats['entity_nodes']} Entities (8 nhãn y khoa):",
            "  Disease, Biomarker, Drug,",
            "  Condition, Complication,",
            "  Symptom, Risk, Intervention",
            f"• {stats['semantic_relations']} Quan hệ ngữ nghĩa +",
            f"  {stats['chunk_entity_mentions']} cạnh :MENTIONS",
        ],
        fc="#F5F3FF", ec="#7C3AED", title_c="#6D28D9",
    )

    box(
        71.5, 10.5, 25.5, 16.0,
        "5. TỔNG HỢP & KIỂM CHỨNG",
        [
            "• Đánh giá chỉ số sinh hóa & eGFR",
            "• Cảnh báo chống chỉ định tuyệt đối",
            "• Chuỗi suy luận đồ thị đa bước",
            "• Trích dẫn [WEB URL] / [PDF Trang]",
            "• Giao diện Demo Web + Notebook",
        ],
        fc="#FEF2F2", ec="#DC2626", title_c="#B91C1C",
    )

    # Bottom banner
    box(
        3.0, 2.0, 94.0, 6.2,
        "CƠ CHẾ CHẠY HAI CHẾ ĐỘ (KbDiabetGraphDB trong kb_diabet_neo4j.py)",
        [
            "Online Mode: Kết nối Neo4j Bolt (neo4j://localhost:7687, database=kb_diabet)  |  Offline Mode: Tự động parse kb_diabet.cypher thành đa đồ thị chuẩn Neo4j"
        ],
        fc="#F1F5F9", ec="#64748B", title_c="#334155",
    )

    def arrow(x1: float, y1: float, x2: float, y2: float, label: str = "", color: str = "#334155", rad: float = 0.0, lx: float = 0.0, ly: float = 0.0) -> None:
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=7,head_width=4.5",
            linewidth=2.0, color=color, zorder=4,
        )
        ax.add_patch(arr)
        if label:
            mx, my = (x1 + x2) / 2 + lx, (y1 + y2) / 2 + ly
            ax.text(mx, my, label, fontsize=8.4, fontweight="bold", color=color, ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=color, lw=0.8), zorder=5)

    arrow(15.7, 35.5, 15.7, 30.0, "ingest_sources.py", "#2563EB", lx=0.0, ly=0.2)
    arrow(28.5, 43.0, 71.5, 47.0, "MERGE Entities & :MENTIONS", "#6D28D9", rad=-0.06, ly=1.8)
    arrow(28.5, 25.0, 36.0, 28.5, "Query + Bio", "#EA580C", lx=-0.2, ly=2.5)
    arrow(36.0, 21.5, 28.5, 17.5, "RRF + Chunks", "#059669", lx=-0.2, ly=-2.3)
    arrow(64.0, 36.5, 71.5, 40.0, "RAG -> KB", "#EA580C", rad=-0.12, ly=2.3)
    arrow(71.5, 34.0, 64.0, 30.0, "KB -> RAG", "#7C3AED", rad=-0.12, ly=-2.5)
    arrow(64.0, 23.0, 71.5, 19.5, "Grounded Answer", "#DC2626", lx=0.0, ly=2.0)

    fig.tight_layout(pad=0.4)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def generate_network_diagram(db: KbDiabetGraphDB, out_path: Path) -> None:
    """Create Figure 2: Visualized Heterogeneous Neo4j Graph of `Kb_diabet` (T2D Core Subgraph + Provenance)."""
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    fig, ax = plt.subplots(figsize=(14.5, 10.2), dpi=180)
    ax.set_facecolor("#FFFFFF")
    fig.patch.set_facecolor("#FFFFFF")

    # Select representative core clinical nodes + key Web/PDF provenance nodes for crystal-clear readability
    core_nodes = [
        # Center
        "DIS_T2D",
        # Ring 1: Diagnosis & Symptoms & Risks
        "DIS_PREDIAB", "BIO_FPG", "BIO_HBA1C", "BIO_OGTT", "BIO_EGFR", "BIO_BMI_ASIA",
        "SYM_4T", "SYM_HYPO", "SYM_DKA",
        # Ring 2: Drugs & Conditions & Complications
        "DRG_METFORMIN", "DRG_SGLT2I", "DRG_SU", "DRG_DPP4I", "DRG_PIO", "DRG_INSULIN",
        "CND_EGFR_LT30", "CND_HF_III_IV", "CND_SURGERY_ACUTE",
        "CMP_NEPHROPATHY", "CMP_RETINOPATHY", "CMP_HYPOGLYCEMIA", "CMP_DKA_HHS", "CMP_LACTIC_ACID",
        "INT_RULE_15_15", "INT_LIFESTYLE_150", "INT_DIET_VIETNAM", "INT_ICU_115",
        # Outer Provenance Ring: 4 Chunks + 4 Sources representative of Web + PDF
        "WHO_S2", "CDC_S1", "LONGCHAU_S1", "CHK_PDF_P3_1", "CHK_PDF_P4_1", "CHK_PDF_P5_2",
        "WEB_WHO_2024", "WEB_CDC_2025", "WEB_ADA_2025", "WEB_VINMEC_REGIMEN", "WEB_LONGCHAU_DRUGS", "PDF_BYT_5481_ADA",
    ]
    core_set = {nid for nid in core_nodes if nid in db.nodes}

    # Deterministic layered radial / clustered layout for clean Neo4j-style visual appeal
    positions: Dict[str, tuple[float, float]] = {"DIS_T2D": (0.0, 0.0)}

    groups = {
        "DIAG_BIO": (["DIS_PREDIAB", "BIO_FPG", "BIO_HBA1C", "BIO_OGTT", "BIO_BMI_ASIA", "BIO_EGFR"], 3.1, 145, 45),
        "SYM_CMP": (["SYM_4T", "CMP_RETINOPATHY", "CMP_NEPHROPATHY", "CMP_HYPOGLYCEMIA", "SYM_HYPO", "CMP_DKA_HHS", "SYM_DKA"], 3.4, 210, 345),
        "DRUGS": (["DRG_METFORMIN", "DRG_SGLT2I", "DRG_DPP4I", "DRG_SU", "DRG_PIO", "DRG_INSULIN"], 5.6, -20, 95),
        "SAFETY": (["CND_EGFR_LT30", "CMP_LACTIC_ACID", "CND_HF_III_IV", "CND_SURGERY_ACUTE"], 7.4, 15, 78),
        "INTERV": (["INT_LIFESTYLE_150", "INT_DIET_VIETNAM", "INT_RULE_15_15", "INT_ICU_115"], 6.0, 175, 290),
        "CHUNKS": (["CDC_S1", "WHO_S2", "CHK_PDF_P3_1", "CHK_PDF_P4_1", "LONGCHAU_S1", "CHK_PDF_P5_2"], 7.8, 125, 315),
        "SOURCES": (["WEB_ADA_2025", "WEB_CDC_2025", "WEB_WHO_2024", "WEB_VINMEC_REGIMEN", "PDF_BYT_5481_ADA", "WEB_LONGCHAU_DRUGS"], 9.5, 110, 340),
    }
    for nids, radius, deg_start, deg_end in groups.values():
        k = max(1, len(nids) - 1)
        for idx, nid in enumerate(nids):
            ang = math.radians(deg_start + (deg_end - deg_start) * (idx / k if len(nids) > 1 else 0.5))
            # Add gentle jitter in radius to avoid colinear collisions
            r_adj = radius + (0.35 if idx % 2 else -0.25)
            positions[nid] = (r_adj * math.cos(ang), r_adj * math.sin(ang))

    # Manual fine-tune overrides so zero circles overlap on canvas
    positions.update({
        "DIS_T2D": (0.0, 0.2),
        "DIS_PREDIAB": (-3.0, 2.2),
        "BIO_FPG": (-1.5, 3.2),
        "BIO_HBA1C": (0.2, 3.4),
        "BIO_OGTT": (-3.4, 0.4),
        "BIO_BMI_ASIA": (-5.0, 2.8),
        "BIO_EGFR": (3.2, 1.8),
        "DRG_METFORMIN": (3.4, -0.4),
        "CND_EGFR_LT30": (6.8, -0.2),
        "CMP_LACTIC_ACID": (6.9, 1.9),
        "DRG_DPP4I": (5.5, 2.5),
        "DRG_SGLT2I": (4.7, -2.5),
        "CND_SURGERY_ACUTE": (7.7, -2.7),
        "DRG_PIO": (2.2, -3.3),
        "CND_HF_III_IV": (4.5, -5.0),
        "DRG_SU": (0.0, -3.5),
        "DRG_INSULIN": (-1.9, -2.7),
        "CMP_HYPOGLYCEMIA": (-2.4, -5.0),
        "SYM_HYPO": (-4.8, -5.9),
        "INT_RULE_15_15": (-1.5, -6.7),
        "CMP_DKA_HHS": (2.6, -6.0),
        "SYM_DKA": (5.2, -7.2),
        "INT_ICU_115": (1.2, -7.9),
        "CMP_RETINOPATHY": (2.2, 3.6),
        "CMP_NEPHROPATHY": (4.8, 4.4),
        "SYM_4T": (-1.6, 5.2),
        "INT_LIFESTYLE_150": (-5.7, 0.9),
        "INT_DIET_VIETNAM": (-5.5, -1.6),
        "CHK_PDF_P3_1": (7.3, 4.2),
        "PDF_BYT_5481_ADA": (9.4, 2.5),
        "CHK_PDF_P4_1": (-6.2, -4.1),
        "LONGCHAU_S1": (-3.6, -8.0),
        "WEB_LONGCHAU_DRUGS": (-6.4, -7.9),
        "CHK_PDF_P5_2": (-7.7, -1.5),
        "CDC_S1": (-5.4, 4.9),
        "WEB_CDC_2025": (-7.6, 4.7),
        "WHO_S2": (-3.4, 6.2),
        "WEB_WHO_2024": (-5.3, 6.9),
        "ADA_S1": (0.8, 5.1),
        "WEB_ADA_2025": (1.6, 6.9),
        "VINMEC_R1": (7.2, -4.6),
        "WEB_VINMEC_REGIMEN": (9.1, -6.1),
    })

    cat_colors = {
        "Disease": "#DC2626",
        "Biomarker": "#0284C7",
        "Drug": "#16A34A",
        "Condition": "#EA580C",
        "Complication": "#9333EA",
        "Symptom": "#D97706",
        "Intervention": "#0D9488",
        "Chunk": "#475569",
        "Source": "#1E293B",
    }

    short_names = {
        "DIS_T2D": "ĐTĐ Típ 2\n(Center)",
        "DIS_PREDIAB": "Tiền ĐTĐ",
        "BIO_FPG": "FPG >=126",
        "BIO_HBA1C": "HbA1c >=6.5%",
        "BIO_OGTT": "OGTT >=200",
        "BIO_BMI_ASIA": "BMI Châu Á",
        "BIO_EGFR": "eGFR Thận",
        "DRG_METFORMIN": "Metformin",
        "CND_EGFR_LT30": "eGFR < 30",
        "CMP_LACTIC_ACID": "Toan Lactic",
        "DRG_DPP4I": "DPP-4i",
        "DRG_SGLT2I": "SGLT2i",
        "CND_SURGERY_ACUTE": "Phẫu thuật",
        "DRG_PIO": "Pioglitazone",
        "CND_HF_III_IV": "Suy tim III-IV",
        "DRG_SU": "Sulfonylurea",
        "DRG_INSULIN": "Insulin",
        "CMP_HYPOGLYCEMIA": "Hạ ĐH <70",
        "SYM_HYPO": "Run, Vã mồ hôi",
        "INT_RULE_15_15": "Quy tắc 15-15",
        "CMP_DKA_HHS": "DKA / HHS",
        "SYM_DKA": "Thở Kussmaul",
        "INT_ICU_115": "Cấp cứu 115",
        "CMP_RETINOPATHY": "Võng mạc",
        "CMP_NEPHROPATHY": "Bệnh Thận",
        "SYM_4T": "Hội chứng 4T",
        "INT_LIFESTYLE_150": "Vận động 150p",
        "INT_DIET_VIETNAM": "Dinh dưỡng BYT",
        "CHK_PDF_P3_1": "Chunk PDF P3",
        "CHK_PDF_P4_1": "Chunk PDF P4",
        "CHK_PDF_P5_2": "Chunk PDF P5",
        "PDF_BYT_5481_ADA": "PDF QĐ 5481\n(5 trang)",
        "LONGCHAU_S1": "Chunk LongChau",
        "WEB_LONGCHAU_DRUGS": "Web Long Châu",
        "CDC_S1": "Chunk CDC",
        "WEB_CDC_2025": "Web CDC",
        "WHO_S2": "Chunk WHO",
        "WEB_WHO_2024": "Web WHO",
        "ADA_S1": "Chunk ADA",
        "WEB_ADA_2025": "Web ADA",
        "VINMEC_R1": "Chunk Vinmec",
        "WEB_VINMEC_REGIMEN": "Web Vinmec",
    }

    # Draw edges inside core subgraph
    rel_colors = {
        "CONTRAINDICATED_IN": "#DC2626",
        "SUBSTITUTE_WHEN": "#059669",
        "MANAGED_BY": "#0D9488",
        "MAY_CAUSE": "#9333EA",
        "FROM_SOURCE": "#64748B",
        "MENTIONS": "#94A3B8",
    }
    for e in db.edges:
        if e.src in positions and e.dst in positions:
            x1, y1 = positions[e.src]
            x2, y2 = positions[e.dst]
            is_prov = e.rel_type in {"FROM_SOURCE", "MENTIONS"}
            ec = rel_colors.get(e.rel_type, "#94A3B8")
            lw = 0.9 if is_prov else 1.75
            ls = "--" if e.rel_type == "MENTIONS" else "-"
            alpha = 0.45 if is_prov else 0.85
            arr = FancyArrowPatch(
                (x1, y1), (x2, y2),
                arrowstyle="-|>",
                mutation_scale=10 if is_prov else 13,
                linewidth=lw,
                linestyle=ls,
                color=ec,
                alpha=alpha,
                shrinkA=17,
                shrinkB=17,
                zorder=1,
            )
            ax.add_patch(arr)
            if not is_prov and e.rel_type in {"CONTRAINDICATED_IN", "SUBSTITUTE_WHEN", "MANAGED_BY"}:
                mx, my = (x1 + x2) / 2, (y1 + y2) / 2
                ax.text(
                    mx, my, e.rel_type, fontsize=6.4, color=ec, fontweight="bold",
                    ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=ec, alpha=0.92, lw=0.4),
                    zorder=2,
                )

    # Draw nodes
    for nid, (x, y) in positions.items():
        node = db.nodes.get(nid, {})
        lbls = node.get("labels", [])
        main_cat = next((l for l in lbls if l in cat_colors and l != "Entity"), "Source")
        color = cat_colors.get(main_cat, "#475569")
        size = 2450 if nid == "DIS_T2D" else (760 if main_cat in {"Source", "Chunk"} else 980)
        marker = "s" if main_cat in {"Source", "Chunk"} else "o"
        ax.scatter([x], [y], s=size, c=color, marker=marker, edgecolors="#FFFFFF", linewidths=2.2, zorder=3)
        ax.text(
            x, y - 0.56 if nid != "DIS_T2D" else y,
            short_names.get(nid, nid),
            ha="center", va="center" if nid == "DIS_T2D" else "top",
            fontsize=7.6 if nid != "DIS_T2D" else 8.2,
            fontweight="bold",
            color="#FFFFFF" if nid == "DIS_T2D" else "#0F172A",
            bbox=None if nid == "DIS_T2D" else dict(boxstyle="round,pad=0.16", fc="#FFFFFF", ec="#CBD5E1", alpha=0.94, lw=0.6),
            zorder=4,
        )

    # Legend
    handles = [
        plt.Line2D([0], [0], marker="s" if k in {"Source", "Chunk"} else "o", color="w", label=k,
                   markerfacecolor=v, markersize=9.5)
        for k, v in cat_colors.items()
    ]
    ax.legend(handles=handles, loc="upper left", ncol=3, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=8.5, title="Nhãn Node trong Neo4j Kb_diabet", title_fontsize=9)

    ax.set_title(
        "MẠNG TRI THỨC HETEROGENEOUS NEO4J Kb_diabet (Thể hiện lõi Lâm sàng + Nguồn Web & PDF)",
        fontsize=13, fontweight="bold", color="#0F172A", pad=12,
    )
    ax.set_xlim(-9.6, 10.6)
    ax.set_ylim(-9.2, 8.2)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def generate_benchmark_chart(bench_results: List[Dict[str, Any]], out_path: Path) -> None:
    """Create Figure 3: Quantitative Comparison BM25 vs SVD Vector vs Bidirectional RAG <-> Kb_diabet."""
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    metrics = ["recall_at_1", "recall_at_3", "recall_at_5", "mrr", "grounding_rate"]
    metric_labels = ["Recall@1", "Recall@3", "Recall@5", "MRR", "KB + Citation\nGrounding"]
    mode_labels = {
        "BM25": "BM25 Baseline (Không KB)",
        "SVD_DENSE": "SVD Dense Vector (Không KB)",
        "BIDIRECTIONAL_RAG_KB": "Bidirectional RAG <-> Kb_diabet (RRF)",
    }
    colors = ["#94A3B8", "#3B82F6", "#059669"]

    x = np.arange(len(metrics))
    width = 0.25

    fig, ax = plt.subplots(figsize=(11.8, 6.2), dpi=180)
    fig.patch.set_facecolor("#FFFFFF")
    for idx, res in enumerate(bench_results):
        vals = [res[m] * 100.0 for m in metrics]
        bars = ax.bar(x + (idx - 1) * width, vals, width, label=mode_labels[res["mode"]], color=colors[idx], edgecolor="#FFFFFF", linewidth=1.0)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1.4,
                f"{v:.1f}%",
                ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#0F172A",
            )

    ax.set_ylabel("Điểm hiệu năng (%)", fontsize=10.5, fontweight="bold", color="#1E293B")
    ax.set_title(
        "SO SÁNH HIỆU NĂNG TRUY XUẤT TRÊN TẬP 12 CÂU HỎI Y KHOA (6 Web Links + 1 PDF 5 trang)",
        fontsize=12, fontweight="bold", color="#0F172A", pad=16,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=9.8, fontweight="bold", color="#1E293B")
    ax.set_ylim(0, 124)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=3,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        fontsize=8.8,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def render_markdown_report(payload: Dict[str, Any]) -> str:
    """Build verified Markdown summary report `DEMO_KET_QUA.md` directly from observed runs."""
    stats = payload["kb_stats"]
    bench = payload["benchmark"]
    cases = payload["demo_cases"]
    lines: List[str] = [
        "# BÁO CÁO KẾT QUẢ THỰC NGHIỆM: KB + NEO4J (`Kb_diabet`) + RAG BIDIRECTIONAL",
        "",
        "## 1. Thống kê Knowledge Base `Kb_diabet` (6 Link Web + 1 File PDF Dữ liệu)",
        f"- Backend chạy thực nghiệm: `{stats['backend_mode']}` | Database: `{stats['database']}`",
        f"- File Cypher chuẩn Neo4j 5: [`kb_diabet.cypher`](file:///{(BASE_DIR / 'kb_diabet.cypher').as_posix()})",
        f"- Tổng số Node: **{stats['total_nodes']}** (`:Source` = {stats['source_nodes']} gồm 6 Web + 1 PDF, `:Chunk` = {stats['chunk_nodes']}, `:Entity` = {stats['entity_nodes']})",
        f"- Tổng số Relationship: **{stats['total_relationships']}** (Quan hệ ngữ nghĩa = {stats['semantic_relations']}, `:FROM_SOURCE` = {stats['chunk_source_edges']}, `:MENTIONS` = {stats['chunk_entity_mentions']}, `:RAG_LINKED_TO` = {stats['dynamic_rag_links']})",
        "",
        "### Nguồn dữ liệu đã nạp & kiểm chứng:",
    ]
    for s in payload["sources"]:
        lines.append(f"- **{s['source_id']}** ({s['source_type']}) — {s['publisher']}: `{s['url']}`")

    lines.extend([
        "",
        "## 2. Kết quả Benchmark (12 câu hỏi lâm sàng Web + PDF)",
        "| Phương pháp | Recall@1 | Recall@3 | Recall@5 | MRR | Citation Grounding |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for b in bench:
        lines.append(
            f"| `{b['mode']}` | {b['recall_at_1']*100:.2f}% | {b['recall_at_3']*100:.2f}% | {b['recall_at_5']*100:.2f}% | {b['mrr']*100:.2f}% | {b['grounding_rate']*100:.2f}% |"
        )

    lines.extend(["", "## 3. Chi tiết 5 Kịch bản Demo `RAG <----> Kb_diabet`"])
    for idx, c in enumerate(cases, start=1):
        d1 = c["result"]["direction_1_rag_to_kb"]
        d2 = c["result"]["direction_2_kb_to_rag"]
        lines.extend([
            f"### Kịch bản {idx}: {c['title']}",
            f"- **Câu hỏi**: {c['query']}",
            f"- **Hồ sơ kèm theo**: `{json.dumps(c['patient_profile'], ensure_ascii=False)}`",
            f"- **RAG -> Kb_diabet (Seed Entities)**: `{d1['seed_entities']}` ({d1['triples_count']} triples 1-2 hop)",
            f"- **Cypher đã thực thi**: `{d1['executed_cypher'][0]}`",
            f"- **Kb_diabet -> RAG (Top 3 Citations)**:",
        ])
        for cit in c["result"]["citations"][:3]:
            lines.append(f"  - `{cit['chunk_id']}` ({cit['source_type']}): {cit['heading']} — `{cit['reference']}`")
        lines.append("")

    lines.extend([
        "## 4. Kiểm chứng ghi ngược `RAG -> Kb_diabet` (`:RAG_LINKED_TO`)",
        f"- Kết quả test feedback: `{json.dumps(payload['dynamic_feedback_test'], ensure_ascii=False)}`",
    ])
    return "\n".join(lines) + "\n"


def render_html_report(payload: Dict[str, Any]) -> str:
    """Render clean self-contained HTML result showcase `DEMO_KET_QUA.html`."""
    stats = payload["kb_stats"]
    bench = payload["benchmark"]
    cases = payload["demo_cases"]
    fb = payload["dynamic_feedback_test"]

    src_rows = "".join(
        f"<tr><td><span class='badge badge-{s['source_type'].lower()}'>{html.escape(s['source_type'])}</span></td>"
        f"<td><strong>{html.escape(s['source_id'])}</strong></td>"
        f"<td>{html.escape(s['publisher'])}</td>"
        f"<td>{html.escape(s['title'])}</td>"
        f"<td><code>{html.escape(str(s['url']))}</code></td></tr>"
        for s in payload["sources"]
    )

    bench_rows = "".join(
        f"<tr><td><strong>{html.escape(b['mode'])}</strong></td>"
        f"<td>{b['recall_at_1']*100:.2f}%</td>"
        f"<td>{b['recall_at_3']*100:.2f}%</td>"
        f"<td>{b['recall_at_5']*100:.2f}%</td>"
        f"<td>{b['mrr']*100:.2f}%</td>"
        f"<td>{b['grounding_rate']*100:.2f}%</td></tr>"
        for b in bench
    )

    case_cards = []
    for idx, c in enumerate(cases, start=1):
        res = c["result"]
        d1 = res["direction_1_rag_to_kb"]
        d2 = res["direction_2_kb_to_rag"]
        alerts_html = "".join(
            f"<div class='alert alert-{a['severity'].lower()}'><strong>[{a['severity']}] {html.escape(a['rule'])}</strong>: {html.escape(a['detail'])}</div>"
            for a in d1["rule_assessments"]
        ) or "<div class='alert alert-info'>Suy luận thuần trên đồ thị tri thức & ngữ nghĩa RAG.</div>"
        cits_html = "".join(
            f"<li><span class='badge badge-{ch['source_type'].lower()}'>{html.escape(ch['source_type'])}</span> "
            f"<strong>{html.escape(ch['heading'])}</strong> (<code>RRF={ch['scores']['rrf']:.4f}</code>, <code>KB-Link={ch['scores']['kb_graph_link']:.1f}</code>)<br>"
            f"<small>Nguồn: <code>{html.escape(str(ch['url'] or (str(ch['pdf_file']) + ' - Trang ' + str(ch['pdf_page']))))}</code></small></li>"
            for ch in d2["retrieved_chunks"][:3]
        )
        triples_html = "".join(
            f"<li><code>({html.escape(t['src_name'])}) -[:{html.escape(t['rel_type'])}]-> ({html.escape(t['dst_name'])})</code>: {html.escape(t['note'])}</li>"
            for t in d1["sample_triples"][:4]
        )
        cyphers_html = "\n".join(html.escape(q) for q in d1["executed_cypher"])
        case_cards.append(f"""
        <div class="card case-card">
          <div class="case-head">
            <span class="case-num">Kịch bản {idx}</span>
            <h3>{html.escape(c['title'])}</h3>
            <span class="timing">{res['timing_ms']} ms</span>
          </div>
          <p class="query-box"><strong>Câu hỏi:</strong> {html.escape(c['query'])}<br>
          <small><strong>Hồ sơ bệnh nhân:</strong> <code>{html.escape(json.dumps(c['patient_profile'], ensure_ascii=False))}</code></small></p>
          <div class="two-col">
            <div class="subpanel">
              <h4>Chiều 1: RAG &#8594; Kb_diabet</h4>
              <p><strong>Seed Entities:</strong> <code>{html.escape(', '.join(d1['seed_entities']))}</code></p>
              {alerts_html}
              <h5>Triples suy luận nổi bật:</h5>
              <ul>{triples_html}</ul>
              <h5>Cypher Query thực thi:</h5>
              <pre>{cyphers_html}</pre>
            </div>
            <div class="subpanel">
              <h4>Chiều 2: Kb_diabet &#8594; RAG (RRF Hybrid)</h4>
              <p><strong>Mở rộng từ khóa đồ thị:</strong> {d2['expansion_terms_count']} cụm khái niệm & từ đồng nghĩa y khoa</p>
              <h5>Top 3 Bằng chứng truy xuất (Web + PDF):</h5>
              <ol>{cits_html}</ol>
            </div>
          </div>
        </div>
        """)

    return f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>KẾT QUẢ DEMO KB + NEO4J + RAG BIDIRECTIONAL (Kb_diabet)</title>
<style>
  body {{ font-family: 'Segoe UI', Roboto, Arial, sans-serif; background: #F1F5F9; color: #0F172A; margin: 0; padding: 24px; line-height: 1.55; }}
  .container {{ max-width: 1240px; margin: 0 auto; }}
  .hero {{ background: linear-gradient(135deg, #0F172A, #1E3A8A); color: #fff; padding: 28px 32px; border-radius: 14px; margin-bottom: 22px; }}
  .hero h1 {{ margin: 0 0 8px 0; font-size: 24px; }}
  .hero p {{ margin: 0; opacity: 0.9; font-size: 14.5px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 14px; margin-bottom: 22px; }}
  .kpi {{ background: #fff; border-radius: 12px; padding: 16px 18px; border-left: 5px solid #2563EB; box-shadow: 0 2px 6px rgba(15,23,42,0.06); }}
  .kpi .val {{ font-size: 26px; font-weight: 700; color: #1E3A8A; }}
  .kpi .lbl {{ font-size: 12.5px; color: #475569; margin-top: 4px; }}
  .card {{ background: #fff; border-radius: 12px; padding: 20px 24px; margin-bottom: 20px; box-shadow: 0 2px 8px rgba(15,23,42,0.06); }}
  h2 {{ margin-top: 0; color: #0F172A; border-bottom: 2px solid #E2E8F0; padding-bottom: 8px; font-size: 18px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13.5px; margin-top: 10px; }}
  th, td {{ border: 1px solid #CBD5E1; padding: 9px 11px; text-align: left; }}
  th {{ background: #F8FAFC; font-weight: 700; color: #1E293B; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 700; color: #fff; }}
  .badge-web {{ background: #2563EB; }}
  .badge-pdf {{ background: #DC2626; }}
  .fig-box {{ text-align: center; margin: 14px 0; }}
  .fig-box img {{ max-width: 100%; border-radius: 10px; border: 1px solid #CBD5E1; }}
  .fig-cap {{ font-size: 12.5px; color: #475569; margin-top: 6px; font-style: italic; }}
  .case-head {{ display: flex; align-items: center; gap: 12px; border-bottom: 1px solid #E2E8F0; padding-bottom: 10px; margin-bottom: 12px; }}
  .case-head h3 {{ margin: 0; font-size: 16.5px; flex: 1; }}
  .case-num {{ background: #EA580C; color: #fff; padding: 3px 10px; border-radius: 6px; font-size: 12px; font-weight: 700; }}
  .timing {{ background: #ECFDF5; color: #047857; padding: 3px 9px; border-radius: 6px; font-size: 12px; font-weight: 700; }}
  .query-box {{ background: #F8FAFC; border-left: 4px solid #3B82F6; padding: 10px 14px; border-radius: 6px; }}
  .two-col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
  @media (max-width: 880px) {{ .two-col {{ grid-template-columns: 1fr; }} }}
  .subpanel {{ background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 10px; padding: 14px; }}
  .subpanel h4 {{ margin: 0 0 8px 0; color: #1E3A8A; }}
  .subpanel h5 {{ margin: 10px 0 6px 0; color: #334155; }}
  pre {{ background: #0F172A; color: #E2E8F0; padding: 10px 12px; border-radius: 8px; overflow-x: auto; font-size: 11.8px; }}
  .alert {{ padding: 8px 10px; border-radius: 6px; margin-bottom: 6px; font-size: 12.8px; }}
  .alert-critical {{ background: #FEE2E2; border-left: 4px solid #DC2626; color: #7F1D1D; }}
  .alert-high {{ background: #FFEDD5; border-left: 4px solid #EA580C; color: #7C2D12; }}
  .alert-moderate {{ background: #FEF9C3; border-left: 4px solid #CA8A04; color: #713F12; }}
  .alert-low, .alert-info {{ background: #E0F2FE; border-left: 4px solid #0284C7; color: #0C4A6E; }}
  code {{ background: #E2E8F0; padding: 1px 5px; border-radius: 4px; font-size: 12.5px; }}
</style>
</head>
<body>
<div class="container">
  <div class="hero">
    <h1>KẾT QUẢ THỰC NGHIỆM: HỆ THỐNG `KB + RAG` VỚI NEO4J (`Kb_diabet`)</h1>
    <p>Tích hợp 6 Link Web Y khoa chuẩn + 1 File PDF Dữ liệu (5 trang) | Kết nối hai chiều <strong>RAG &#8596; Kb_diabet</strong> qua <code>rag_kb_link.py</code> &amp; Script <code>kb_diabet.cypher</code></p>
  </div>

  <div class="kpi-grid">
    <div class="kpi"><div class="val">{stats['source_nodes']}</div><div class="lbl">Nguồn dữ liệu (6 Web Links + 1 PDF)</div></div>
    <div class="kpi"><div class="val">{stats['total_nodes']}</div><div class="lbl">Tổng Node (`:Source`, `:Chunk`, `:Entity`)</div></div>
    <div class="kpi"><div class="val">{stats['total_relationships']}</div><div class="lbl">Tổng Quan hệ trong `kb_diabet.cypher`</div></div>
    <div class="kpi"><div class="val">{bench[2]['recall_at_3']*100:.1f}%</div><div class="lbl">Recall@3 (RAG &#8596; Kb_diabet RRF)</div></div>
    <div class="kpi"><div class="val">{bench[2]['mrr']*100:.1f}%</div><div class="lbl">MRR (RAG &#8596; Kb_diabet RRF)</div></div>
  </div>

  <div class="card">
    <h2>1. Nguồn Dữ Liệu Đầu Vào (6 Trang Web + 1 File PDF)</h2>
    <table>
      <thead><tr><th>Loại</th><th>Mã nguồn</th><th>Tổ chức phát hành</th><th>Tiêu đề</th><th>Đường dẫn / URL</th></tr></thead>
      <tbody>{src_rows}</tbody>
    </table>
  </div>

  <div class="card">
    <h2>2. Kiến Trúc Kết Nối Hai Chiều &amp; Đồ Thị Tri Thức `Kb_diabet`</h2>
    <div class="fig-box">
      <img src="outputs/fig_kb_diabet_schema.png" alt="Kiến trúc hai chiều RAG <-> Kb_diabet">
      <div class="fig-cap">Hình 1: Sơ đồ code link hai chiều giữa RAG Pipeline (BM25 + SVD Dense Vector + RRF) và Neo4j Knowledge Base `Kb_diabet`.</div>
    </div>
    <div class="fig-box">
      <img src="outputs/fig_kb_diabet_network.png" alt="Đồ thị Neo4j Kb_diabet">
      <div class="fig-cap">Hình 2: Biểu diễn đồ thị đa nhãn Neo4j `Kb_diabet` liên kết bệnh lý, chỉ dấu sinh hóa, thuốc, chống chỉ định và nguồn Web/PDF.</div>
    </div>
  </div>

  <div class="card">
    <h2>3. So Sánh Hiệu Năng Thực Nghiệm (12 Câu Hỏi Lâm Sàng)</h2>
    <table>
      <thead><tr><th>Phương pháp</th><th>Recall@1</th><th>Recall@3</th><th>Recall@5</th><th>MRR</th><th>Citation Grounding</th></tr></thead>
      <tbody>{bench_rows}</tbody>
    </table>
    <div class="fig-box">
      <img src="outputs/fig_rag_kb_benchmark.png" alt="Biểu đồ Benchmark">
      <div class="fig-cap">Hình 3: So sánh định lượng BM25, SVD Dense Vector và Bidirectional RAG &#8596; Kb_diabet (RRF).</div>
    </div>
    <p><strong>Kiểm chứng ghi ngược RAG &#8594; Kb_diabet (<code>:RAG_LINKED_TO</code>):</strong> Trạng thái = <code>{html.escape(str(fb))}</code></p>
  </div>

  <h2>4. Kết Quả Chi Tiết 5 Kịch Bản Lâm Sàng End-to-End</h2>
  {''.join(case_cards)}
</div>
</body>
</html>
"""


def main() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    db = KbDiabetGraphDB()
    linker = RagKbDiabetLinker(kb=db)
    queries = json.loads(EVAL_PATH.read_text(encoding="utf-8"))

    # 1. Benchmark before modifying graph with dynamic demo feedback links
    bench_bm25 = evaluate_retrieval_method(linker, queries, "BM25")
    bench_svd = evaluate_retrieval_method(linker, queries, "SVD_DENSE")
    bench_bi = evaluate_retrieval_method(linker, queries, "BIDIRECTIONAL_RAG_KB")
    bench_results = [bench_bm25, bench_svd, bench_bi]

    # 2. Execute 5 Clinical Scenarios End-to-End
    scenarios = [
        {
            "title": "Sàng lọc Tiền Đái tháo đường & BMI chuẩn Châu Á (Web CDC + PDF Trang 1)",
            "query": "Nam 42 tuổi có FPG = 112 mg/dL, HbA1c = 6.1%, BMI = 24.3 kg/m2 có bị tiền đái tháo đường không và cần can thiệp thế nào?",
            "patient_profile": {"fpg": 112, "hba1c": 6.1, "bmi": 24.3},
        },
        {
            "title": "Cảnh báo Chống chỉ định Tuyệt đối Metformin khi eGFR < 30 & Thuốc thay thế (PDF Trang 3 + Web Vinmec)",
            "query": "Bệnh nhân eGFR = 28 mL/phút, HbA1c = 7.4%, BMI = 25.6 đang uống Metformin cần xử trí ra sao và đổi sang thuốc nào an toàn?",
            "patient_profile": {"hba1c": 7.4, "egfr": 28, "bmi": 25.6, "medications": ["Metformin"]},
        },
        {
            "title": "Cấp cứu Hạ đường huyết theo Quy tắc 15-15 (Web Long Châu + PDF Trang 4)",
            "query": "Bệnh nhân dùng Gliclazide bỏ bữa sáng, xuất hiện run tay vã mồ hôi lạnh, đường huyết còn 56 mg/dL nhưng còn tỉnh thì cấp cứu thế nào?",
            "patient_profile": {"medications": ["Gliclazide"]},
        },
        {
            "title": "Nguy cơ Euglycemic DKA với SGLT2i khi Phẫu thuật & Suy tim với Pioglitazone",
            "query": "Bệnh nhân dùng Empagliflozin chuẩn bị phẫu thuật lớn và có suy tim độ III cần lưu ý ngừng thuốc hay tránh Pioglitazone như thế nào?",
            "patient_profile": {"heart_failure": True, "acute_illness_or_surgery": True, "medications": ["Empagliflozin", "Pioglitazone"]},
        },
        {
            "title": "Phác đồ Sàng lọc Biến chứng Mắt-Thận-Bàn chân & Dinh dưỡng BYT (WHO + Vinmec + PDF Trang 5)",
            "query": "Người mắc đái tháo đường típ 2 cần lịch khám soi đáy mắt, xét nghiệm uACR, chăm sóc bàn chân monofilament và chế độ ăn chuẩn BYT như thế nào?",
            "patient_profile": {},
        },
    ]
    demo_cases = []
    for idx, sc in enumerate(scenarios):
        # Demonstrate write-back dynamic feedback on Case 5 if discoverable, or test explicit reinforcement
        res = linker.ask(sc["query"], patient_profile=sc["patient_profile"], top_k=5, record_discovery_link=(idx == 4))
        demo_cases.append({**sc, "result": res})

    # Explicit write-back feedback link demonstration (RAG -> Kb_diabet)
    feedback_demo = db.add_dynamic_chunk_entity_link(
        chunk_id="WHO_S1",
        entity_id="INT_BP_LIPID",
        confidence=0.91,
        reason="Verified co-occurrence between cardiovascular mortality (~10% in WHO_S1) and BP/Lipid target control",
    )

    stats = db.stats()
    payload = {
        "kb_stats": stats,
        "sources": linker.sources,
        "benchmark": bench_results,
        "demo_cases": demo_cases,
        "dynamic_feedback_test": feedback_demo,
    }

    # 3. Generate Figures
    generate_schema_diagram(stats, OUTPUTS_DIR / "fig_kb_diabet_schema.png")
    generate_network_diagram(db, OUTPUTS_DIR / "fig_kb_diabet_network.png")
    generate_benchmark_chart(bench_results, OUTPUTS_DIR / "fig_rag_kb_benchmark.png")

    # 4. Save Result Files
    DEMO_JSON_OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    DEMO_MD_OUT.write_text(render_markdown_report(payload), encoding="utf-8")
    DEMO_HTML_OUT.write_text(render_html_report(payload), encoding="utf-8")

    print("Benchmark Summary (12 queries):")
    for b in bench_results:
        print(
            f"  - {b['mode']:22s} | R@1={b['recall_at_1']*100:6.2f}% | "
            f"R@3={b['recall_at_3']*100:6.2f}% | R@5={b['recall_at_5']*100:6.2f}% | "
            f"MRR={b['mrr']*100:6.2f}% | Grounding={b['grounding_rate']*100:6.2f}%"
        )
    print(f"Saved JSON : {DEMO_JSON_OUT}")
    print(f"Saved MD   : {DEMO_MD_OUT}")
    print(f"Saved HTML : {DEMO_HTML_OUT}")
    print(f"Saved PNGs : {OUTPUTS_DIR / 'fig_kb_diabet_schema.png'}, fig_kb_diabet_network.png, fig_rag_kb_benchmark.png")
    db.close()


if __name__ == "__main__":
    main()
