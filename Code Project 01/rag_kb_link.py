"""
rag_kb_link.py
--------------
Explicit bidirectional code link `RAG <----> Kb_diabet`:
  - Direction 1 (RAG -> Kb_diabet): Extracts clinical entities, drugs, and numeric biomarkers
    from the user query / patient profile, runs Cypher multi-hop safety & clinical-rule queries
    on `Kb_diabet`, and supports dynamic `(:Chunk)-[:RAG_LINKED_TO]->(:Entity)` reinforcement.
  - Direction 2 (Kb_diabet -> RAG): Expands the RAG query using 1-2 hop graph neighbors,
    aliases, and substitute drugs from `Kb_diabet`, then fuses BM25 + SVD Dense Vector + Graph
    Link Scores via Reciprocal Rank Fusion (RRF) with strict Web URL & PDF page citations.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from ingest_sources import ENTITY_DEFS, normalize_vi
from kb_diabet_neo4j import KbDiabetGraphDB

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CHUNKS_PATH = BASE_DIR / "outputs" / "ingested_chunks.json"


_VI_MEDICAL_SYNONYMS: Dict[str, List[str]] = {
    "duong huyet": ["glucose", "duong mau", "fpg", "glycemic"],
    "tieu duong": ["dai thao duong", "diabetes", "dtd"],
    "thieu mau": ["hba1c", "hemoglobin"],
    "suy than": ["egfr", "loc cau than", "benh than", "uacr"],
    "chong chi dinh": ["cam dung", "ngung", "tranh dung", "toan lactic"],
    "tuong tac": ["phoi hop", "nguy co", "bo bua", "ruou"],
    "ha duong huyet": ["tut duong huyet", "hypoglycemia", "quy tac 15-15", "run tay", "va mo hoi"],
    "nhiem toan ceton": ["dka", "euglycemic dka", "mui tao chin", "kussmaul"],
    "beo phi": ["thua can", "bmi", "chau a"],
    "an uong": ["dinh duong", "carbohydrate", "gao lut", "rau xanh", "muoi"],
    "tap the duc": ["van dong", "the luc", "150 phut", "aerobic"],
    "ban chan": ["monofilament", "loet chan", "chan tran", "ke ngon"],
    "mat": ["vong mac", "soi day mat", "mu loa"],
}


def _tokenize_unigrams(text: str) -> List[str]:
    """Tokenize Vietnamese/English medical text into normalized alnum/medical tokens."""
    folded = normalize_vi(text)
    raw = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)?", folded)
    tokens: List[str] = []
    for tok in raw:
        tokens.append(tok)
        if "-" in tok:
            tokens.extend(p for p in tok.split("-") if p)
    return tokens


def _tokenize_with_bigrams(text: str) -> List[str]:
    """Produce unigrams + adjacent bigrams for sharper phrase retrieval in BM25."""
    uni = _tokenize_unigrams(text)
    bigrams = [f"{uni[i]}_{uni[i + 1]}" for i in range(len(uni) - 1)]
    return uni + bigrams


def extract_numeric_biomarkers_from_text(text: str) -> Dict[str, Any]:
    """Extract numeric clinical measurements & medication names directly from natural text."""
    folded = normalize_vi(text)
    extracted: Dict[str, Any] = {}

    patterns = {
        "fpg": r"(?:fpg|duong huyet doi|duong huyet luc doi)[^\d]{0,16}(\d+(?:\.\d+)?)",
        "hba1c": r"(?:hba1c|a1c)[^\d]{0,14}(\d+(?:\.\d+)?)\s*%?",
        "ogtt": r"(?:ogtt|dung nap glucose)[^\d]{0,20}(\d+(?:\.\d+)?)",
        "egfr": r"(?:egfr|loc cau than)[^\d]{0,16}(\d+(?:\.\d+)?)",
        "bmi": r"(?:bmi)[^\d]{0,12}(\d+(?:\.\d+)?)",
    }
    for key, pat in patterns.items():
        m = re.search(pat, folded)
        if m:
            try:
                val = float(m.group(1))
                # Convert mmol/L FPG/OGTT heuristically if value looks like mmol/L (< 30)
                if key in {"fpg", "ogtt"} and val < 35.0 and "mmol" in folded:
                    val = round(val * 18.018, 1)
                extracted[key] = val
            except ValueError:
                pass

    brand_aliases = {
        "glucophage": "metformin",
        "diamicron": "gliclazide",
        "jardiance": "empagliflozin",
        "forxiga": "dapagliflozin",
        "januvia": "sitagliptin",
    }
    meds: List[str] = []
    for med_kw in ["metformin", "sglt2", "empagliflozin", "dapagliflozin", "gliclazide", "glimepiride", "sulfonylurea", "pioglitazone", "insulin", "dpp-4", "sitagliptin", "linagliptin"]:
        if med_kw in folded:
            meds.append(med_kw)
    for brand, generic in brand_aliases.items():
        if brand in folded and generic not in meds:
            meds.append(generic)
    if meds:
        extracted["medications"] = meds

    if any(k in folded for k in ["suy tim", "heart failure", "nyha"]):
        extracted["heart_failure"] = True
    if any(k in folded for k in ["phau thuat", "mat nuoc", "benh cap tinh", "nhiem trung cap"]):
        extracted["acute_illness_or_surgery"] = True
    return extracted


class RagKbDiabetLinker:
    """
    Bidirectional code bridge `RAG <----> Kb_diabet`.
    Builds BM25 (unigram+bigram) and SVD Latent Semantic dense indices over Web + PDF chunks,
    and orchestrates tight two-way interaction with Neo4j/Cypher `KbDiabetGraphDB`.
    """

    def __init__(
        self,
        kb: Optional[KbDiabetGraphDB] = None,
        chunks_path: str | Path = DEFAULT_CHUNKS_PATH,
        svd_dim: int = 16,
    ) -> None:
        self.kb = kb or KbDiabetGraphDB()
        self.chunks_path = Path(chunks_path)
        if not self.chunks_path.exists():
            raise FileNotFoundError(f"Chunks file not found: {self.chunks_path}. Run ingest_sources.py first.")

        payload = json.loads(self.chunks_path.read_text(encoding="utf-8"))
        self.sources: List[Dict[str, Any]] = payload["sources"]
        self.chunks: List[Dict[str, Any]] = payload["chunks"]
        self.chunk_by_id: Dict[str, Dict[str, Any]] = {ch["chunk_id"]: ch for ch in self.chunks}

        # Build sparse BM25 + dense SVD indices
        self.doc_tokens: List[List[str]] = []
        self.doc_tf: List[Counter] = []
        self.df: Dict[str, int] = defaultdict(int)

        for ch in self.chunks:
            # Give heading and citation terms 2x weight for better clinical section matching
            combined = f"{ch['heading']}. {ch['heading']}. {ch['text']}"
            toks = _tokenize_with_bigrams(combined)
            self.doc_tokens.append(toks)
            tf = Counter(toks)
            self.doc_tf.append(tf)
            for term in tf:
                self.df[term] += 1

        self.num_docs = len(self.chunks)
        self.avg_dl = sum(len(t) for t in self.doc_tokens) / max(1, self.num_docs)

        # Build Dense SVD Matrix (TF-IDF -> TruncatedSVD via numpy)
        self.vocab: Dict[str, int] = {term: idx for idx, term in enumerate(sorted(self.df.keys()))}
        self.idf: Dict[str, float] = {
            term: math.log(1.0 + (self.num_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in self.df.items()
        }
        tfidf_mat = np.zeros((self.num_docs, len(self.vocab)), dtype=np.float64)
        for doc_idx, tf in enumerate(self.doc_tf):
            dl = max(1, len(self.doc_tokens[doc_idx]))
            for term, cnt in tf.items():
                col = self.vocab[term]
                tfidf_mat[doc_idx, col] = (cnt / dl) * self.idf[term]

        u, s, vt = np.linalg.svd(tfidf_mat, full_matrices=False)
        k = min(svd_dim, len(s))
        self.svd_k = k
        self.vt_k = vt[:k, :]  # shape (k, V)
        # Document embeddings in dense k-dim space (U_k * S_k), L2-normalized
        raw_doc_vecs = u[:, :k] * s[:k]
        norms = np.linalg.norm(raw_doc_vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.doc_dense_vecs = raw_doc_vecs / norms

    def _expand_query_with_synonyms(self, query: str) -> str:
        """Append lightweight medical synonyms to capture Vietnamese/English variants."""
        folded = normalize_vi(query)
        extras: List[str] = []
        for trigger, syns in _VI_MEDICAL_SYNONYMS.items():
            if trigger in folded or any(s in folded for s in syns):
                extras.extend([trigger] + syns)
        return f"{query} {' '.join(extras)}".strip()

    def _bm25_scores(self, query_text: str, k1: float = 1.5, b: float = 0.75) -> np.ndarray:
        """Compute Okapi BM25 scores over all chunks."""
        q_tokens = _tokenize_with_bigrams(query_text)
        scores = np.zeros(self.num_docs, dtype=np.float64)
        for q in q_tokens:
            if q not in self.df:
                continue
            idf = self.idf[q]
            for idx, tf in enumerate(self.doc_tf):
                f = tf.get(q, 0)
                if f == 0:
                    continue
                dl = len(self.doc_tokens[idx])
                denom = f + k1 * (1.0 - b + b * dl / self.avg_dl)
                scores[idx] += idf * (f * (k1 + 1.0)) / denom
        return scores

    def _dense_svd_scores(self, query_text: str) -> np.ndarray:
        """Project query into SVD semantic vector space and return cosine similarities."""
        toks = _tokenize_with_bigrams(query_text)
        if not toks:
            return np.zeros(self.num_docs, dtype=np.float64)
        q_vec = np.zeros(len(self.vocab), dtype=np.float64)
        tf = Counter(toks)
        dl = len(toks)
        for term, cnt in tf.items():
            if term in self.vocab:
                q_vec[self.vocab[term]] = (cnt / dl) * self.idf[term]
        proj = q_vec @ self.vt_k.T  # shape (k,)
        norm = np.linalg.norm(proj)
        if norm == 0:
            return np.zeros(self.num_docs, dtype=np.float64)
        proj = proj / norm
        return self.doc_dense_vecs @ proj

    def _rank_list(self, scores: np.ndarray) -> List[int]:
        """Return 0-based document indices sorted descending by score."""
        return [int(i) for i in np.argsort(-scores)]

    # ------------------------------------------------------------------
    # Baseline Retrievers (used in Benchmark Evaluation in run_demo.py)
    # ------------------------------------------------------------------
    def retrieve_bm25_only(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Baseline 1: Pure sparse BM25 without Knowledge Graph link."""
        scores = self._bm25_scores(query)
        order = self._rank_list(scores)[:top_k]
        return [{**self.chunks[i], "score": float(scores[i])} for i in order]

    def retrieve_dense_only(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Baseline 2: Pure SVD Dense Vector cosine without Knowledge Graph link."""
        scores = self._dense_svd_scores(query)
        order = self._rank_list(scores)[:top_k]
        return [{**self.chunks[i], "score": float(scores[i])} for i in order]

    # ------------------------------------------------------------------
    # DIRECTION 1: RAG -> Kb_diabet
    # ------------------------------------------------------------------
    _VI_STOPWORDS = {
        "la", "va", "cua", "cho", "voi", "khi", "khong", "nhu", "the", "nao", "gi",
        "nguoi", "benh", "nhan", "dang", "uong", "can", "xu", "tri", "doi", "sang",
        "thuoc", "do", "bi", "tai", "trong", "hoac", "cac", "muc", "theo", "tinh",
        "nam", "nu", "duoc", "nhung", "neu", "bao", "nhieu", "sao", "vay", "hay",
        "lam", "xem", "chi", "tiet", "them", "hien", "nay", "rat", "nhat", "nhanh",
    }

    def extract_query_entities(self, query: str) -> List[str]:
        """Link user query tokens to seed Neo4j :Entity IDs using keyword & filtered overlap."""
        folded = normalize_vi(query)
        q_tokens = {t for t in _tokenize_unigrams(query) if t not in self._VI_STOPWORDS}
        scored: List[Tuple[float, str]] = []
        for ent in ENTITY_DEFS:
            hit_score = 0.0
            for kw in ent["keywords"]:
                kw_norm = normalize_vi(kw)
                if kw_norm in folded:
                    hit_score += 2.2 + 0.1 * len(kw_norm)
                else:
                    kw_toks = {t for t in _tokenize_unigrams(kw_norm) if t not in self._VI_STOPWORDS}
                    if len(kw_toks) >= 2 and kw_toks.issubset(q_tokens):
                        hit_score += 1.2
            name_toks = {
                t for t in _tokenize_unigrams(ent["name"])
                if len(t) >= 3 and t not in self._VI_STOPWORDS
            }
            overlap = len(name_toks & q_tokens)
            if overlap >= 2:
                hit_score += 0.7 * overlap
            if hit_score > 0:
                scored.append((hit_score, ent["id"]))
        scored.sort(reverse=True)
        return [eid for _, eid in scored[:5]]

    def rag_to_kb_lookup(
        self,
        query: str,
        patient_profile: Optional[Dict[str, Any]] = None,
        max_hops: int = 2,
    ) -> Dict[str, Any]:
        """
        Direction 1 (`RAG -> Kb_diabet`):
          1. Extracts entities & clinical biomarkers from query + optional patient_profile.
          2. Evaluates structured rules & fetches coupled Neo4j safety triples.
          3. Runs 1..2 hop Neo4j/Cypher traversal around seed concepts.
        """
        text_bio = extract_numeric_biomarkers_from_text(query)
        merged_profile = {**text_bio, **(patient_profile or {})}
        meds = list(dict.fromkeys((text_bio.get("medications") or []) + ((patient_profile or {}).get("medications") or [])))
        if meds:
            merged_profile["medications"] = meds

        rule_report = self.kb.query_patient_clinical_rules(
            fpg=merged_profile.get("fpg"),
            hba1c=merged_profile.get("hba1c"),
            ogtt=merged_profile.get("ogtt"),
            egfr=merged_profile.get("egfr"),
            bmi=merged_profile.get("bmi"),
            medications=merged_profile.get("medications"),
            heart_failure=bool(merged_profile.get("heart_failure", False)),
            acute_illness_or_surgery=bool(merged_profile.get("acute_illness_or_surgery", False)),
        )

        text_entities = self.extract_query_entities(query)
        seed_entities = list(dict.fromkeys(text_entities + rule_report["triggered_entities"]))
        if not seed_entities:
            seed_entities = ["DIS_T2D"]

        graph_sub = self.kb.query_entities_and_neighbors(seed_entities, max_hops=max_hops, include_chunks=True)

        return {
            "extracted_profile": merged_profile,
            "seed_entities": seed_entities,
            "text_matched_entities": text_entities,
            "rule_report": rule_report,
            "graph_neighborhood": graph_sub,
            "executed_cypher": rule_report["cypher_queries"] + [graph_sub["cypher_query"]],
        }

    # ------------------------------------------------------------------
    # DIRECTION 2: Kb_diabet -> RAG
    # ------------------------------------------------------------------
    def _graph_chunk_scores(self, kb_context: Dict[str, Any]) -> np.ndarray:
        """
        Score each chunk using explicit `(:Chunk)-[:MENTIONS|RAG_LINKED_TO]->(:Entity)` links
        coming back from `Kb_diabet`, normalized by sqrt(degree) to prevent long-chunk hub bias.
        """
        text_seeds = set(kb_context["text_matched_entities"])
        rule_seeds = set(kb_context["rule_report"]["triggered_entities"]) - text_seeds
        all_seeds = text_seeds | rule_seeds
        # Only 1-hop semantic neighbors count toward chunk graph similarity to keep signal sharp
        hop1_neighbors = {
            e_id
            for t in kb_context["graph_neighborhood"]["triples"]
            if t.get("hop", 1) == 1
            for e_id in (t["src_id"], t["dst_id"])
        } - all_seeds
        chunk_entity_map: Dict[str, List[str]] = kb_context["graph_neighborhood"]["chunk_entity_map"]

        scores = np.zeros(self.num_docs, dtype=np.float64)
        for idx, ch in enumerate(self.chunks):
            cid = ch["chunk_id"]
            linked = set(chunk_entity_map.get(cid, [])) | set(ch.get("mentioned_entities", []))
            text_hits = len(linked & text_seeds)
            rule_hits = len(linked & rule_seeds)
            nbr_hits = len(linked & hop1_neighbors)
            hub_norm = math.sqrt(max(3, len(linked)))
            provenance_bonus = 0.0
            for a in kb_context["rule_report"]["assessments"]:
                if ch["source_type"] == "PDF" and f"Trang {ch['pdf_page']}" in a.get("source", ""):
                    provenance_bonus += 0.35
                elif ch["source_id"] in a.get("source", ""):
                    provenance_bonus += 0.35
            scores[idx] = (3.2 * text_hits + 1.4 * rule_hits + 0.35 * nbr_hits) / hub_norm + min(0.7, provenance_bonus)
        return scores

    def kb_to_rag_retrieve(
        self,
        query: str,
        kb_context: Dict[str, Any],
        top_k: int = 5,
        rrf_k: int = 10,
    ) -> Dict[str, Any]:
        """
        Direction 2 (`Kb_diabet -> RAG`):
          1. Computes exact BM25 (query + synonyms) to anchor lexical precision.
          2. Computes KG-expanded Dense SVD cosine using Neo4j 1-2 hop neighbor terms & rules.
          3. Computes Graph Link Score over explicit `(:Chunk)-[:MENTIONS|RAG_LINKED_TO]->(:Entity)`.
          4. Fuses all three rankings via Weighted Reciprocal Rank Fusion (RRF).
        """
        hop1_names = list(dict.fromkeys(
            t["dst_name"] if t["src_id"] in kb_context["seed_entities"] else t["src_name"]
            for t in kb_context["graph_neighborhood"]["triples"]
            if t.get("hop", 1) == 1 and t["rel_type"] in {"CONTRAINDICATED_IN", "SUBSTITUTE_WHEN", "MANAGED_BY", "INTERACTS_WITH"}
        ))
        expansion_terms = kb_context["graph_neighborhood"]["expansion_terms"][:12]
        rule_hints = " ".join(a["detail"] for a in kb_context["rule_report"]["assessments"])

        clean_query = self._expand_query_with_synonyms(query)
        dense_query = self._expand_query_with_synonyms(f"{query} {' '.join(hop1_names[:4])} {' '.join(expansion_terms)} {rule_hints}")

        bm25_scores = self._bm25_scores(clean_query)
        dense_scores = self._dense_svd_scores(dense_query)
        graph_scores = self._graph_chunk_scores(kb_context)

        bm25_rank = {doc_idx: r + 1 for r, doc_idx in enumerate(self._rank_list(bm25_scores))}
        dense_rank = {doc_idx: r + 1 for r, doc_idx in enumerate(self._rank_list(dense_scores))}
        graph_rank = {doc_idx: r + 1 for r, doc_idx in enumerate(self._rank_list(graph_scores))}

        fused: List[Tuple[float, int]] = []
        for idx in range(self.num_docs):
            rrf = (
                1.45 / (rrf_k + bm25_rank[idx])
                + 0.55 / (rrf_k + dense_rank[idx])
                + 1.15 / (rrf_k + graph_rank[idx])
            )
            fused.append((rrf, idx))
        fused.sort(reverse=True)
        expanded_query = dense_query

        ranked_chunks: List[Dict[str, Any]] = []
        for rrf_score, idx in fused[:top_k]:
            ch = self.chunks[idx]
            ranked_chunks.append({
                "chunk_id": ch["chunk_id"],
                "source_id": ch["source_id"],
                "source_type": ch["source_type"],
                "publisher": ch["publisher"],
                "title": ch["title"],
                "url": ch["url"],
                "pdf_file": ch["pdf_file"],
                "pdf_page": ch["pdf_page"],
                "heading": ch["heading"],
                "text": ch["text"],
                "citation_label": ch["citation_label"],
                "mentioned_entities": ch["mentioned_entities"],
                "scores": {
                    "rrf": round(rrf_score, 5),
                    "bm25": round(float(bm25_scores[idx]), 4),
                    "dense_svd": round(float(dense_scores[idx]), 4),
                    "kb_graph_link": round(float(graph_scores[idx]), 4),
                },
            })

        return {
            "expanded_query_preview": expanded_query[:260] + ("..." if len(expanded_query) > 260 else ""),
            "expansion_terms_count": len(expansion_terms),
            "retrieved_chunks": ranked_chunks,
        }

    # ------------------------------------------------------------------
    # END-TO-END BIDIRECTIONAL PIPELINE (`ask`)
    # ------------------------------------------------------------------
    def _synthesize_grounded_answer(
        self,
        query: str,
        kb_context: Dict[str, Any],
        rag_result: Dict[str, Any],
    ) -> str:
        """Assemble a clinical, citation-grounded Vietnamese response from KB rules + triples + RAG chunks."""
        lines: List[str] = []
        rule_report = kb_context["rule_report"]
        triples = kb_context["graph_neighborhood"]["triples"]
        chunks = rag_result["retrieved_chunks"]

        lines.append("### 1. Đánh giá chỉ số lâm sàng & Cảnh báo an toàn từ `Kb_diabet` (Neo4j)")
        lines.append(f"- **Tình trạng đường huyết**: {rule_report['glycemic_status']}")
        if rule_report["assessments"]:
            for item in rule_report["assessments"]:
                lines.append(f"- **[{item['severity']}] {item['rule']}**: {item['detail']} *(Nguồn: {item['source']})*")
        else:
            lines.append("- Không phát hiện vi phạm ngưỡng sinh hóa/chống chỉ định đặc hiệu trong hồ sơ kèm theo; trả lời dựa trên tri thức đồ thị và bằng chứng RAG.")

        # Highlight top 1-hop safety / management / diagnostic triples from Neo4j ordered by clinical priority
        rel_priority = {
            "CONTRAINDICATED_IN": 1,
            "SUBSTITUTE_WHEN": 2,
            "MANAGED_BY": 3,
            "INTERACTS_WITH": 4,
            "MAY_CAUSE": 5,
            "PREVENTED_BY": 6,
            "DIAGNOSED_BY": 7,
            "TREATED_BY": 8,
        }
        hop1_triples = sorted(
            [t for t in triples if t["hop"] == 1],
            key=lambda x: rel_priority.get(x["rel_type"], 99),
        )
        lines.append("")
        lines.append("### 2. Suy luận đa bước trên Đồ thị Tri thức `Kb_diabet`")
        for t in hop1_triples[:6]:
            lines.append(
                f"- `({t['src_name']}) -[:{t['rel_type']}]-> ({t['dst_name']})`: {t['note']} *[{t['source_id']}]*"
            )

        lines.append("")
        lines.append("### 3. Bằng chứng truy xuất đa nguồn qua Code Link `Kb_diabet -> RAG` (Web URLs + PDF)")
        for idx, ch in enumerate(chunks[:4], start=1):
            src_tag = (
                f"WEB: {ch['url']}" if ch["source_type"] == "WEB" else f"PDF: {ch['pdf_file']} (Trang {ch['pdf_page']})"
            )
            lines.append(f"**[{idx}] {ch['heading']}** *(RRF={ch['scores']['rrf']:.4f}; KB-Link={ch['scores']['kb_graph_link']:.1f})*")
            lines.append(f"- Nội dung: {ch['text']}")
            lines.append(f"- Trích dẫn xác thực: `{src_tag}`")

        lines.append("")
        lines.append(
            "> **Lưu ý an toàn y khoa**: Kết quả được tổng hợp có kiểm chứng từ Knowledge Base `Kb_diabet` và 6 trang Web y khoa + PDF Bộ Y tế QĐ 5481/QĐ-BYT, chỉ phục vụ hỗ trợ tham khảo quyết định lâm sàng, không thay thế khám và kê đơn trực tiếp của bác sĩ."
        )
        return "\n".join(lines)

    def ask(
        self,
        query: str,
        patient_profile: Optional[Dict[str, Any]] = None,
        top_k: int = 5,
        record_discovery_link: bool = False,
    ) -> Dict[str, Any]:
        """
        Execute complete bidirectional `RAG <----> Kb_diabet` query flow and return full trace.
        """
        t0 = time.perf_counter()

        # Direction 1: RAG -> Kb_diabet
        kb_context = self.rag_to_kb_lookup(query, patient_profile=patient_profile, max_hops=2)

        # Direction 2: Kb_diabet -> RAG
        rag_result = self.kb_to_rag_retrieve(query, kb_context=kb_context, top_k=top_k)

        # Optional write-back feedback loop (RAG -> Kb_diabet dynamic link)
        recorded_links: List[Dict[str, Any]] = []
        if record_discovery_link and rag_result["retrieved_chunks"] and kb_context["seed_entities"]:
            top_chunk = rag_result["retrieved_chunks"][0]
            top_entity = kb_context["seed_entities"][0]
            if top_entity not in top_chunk["mentioned_entities"]:
                res = self.kb.add_dynamic_chunk_entity_link(
                    chunk_id=top_chunk["chunk_id"],
                    entity_id=top_entity,
                    confidence=min(0.99, top_chunk["scores"]["rrf"] * 20.0),
                    reason=f"Dynamic co-occurrence discovered from query: {query[:60]}",
                )
                if res.get("status") == "linked":
                    recorded_links.append(res["record"])

        answer = self._synthesize_grounded_answer(query, kb_context, rag_result)
        citations = [
            {
                "chunk_id": ch["chunk_id"],
                "source_type": ch["source_type"],
                "publisher": ch["publisher"],
                "reference": ch["url"] if ch["source_type"] == "WEB" else f"{ch['pdf_file']} - Trang {ch['pdf_page']}",
                "heading": ch["heading"],
            }
            for ch in rag_result["retrieved_chunks"]
        ]
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return {
            "query": query,
            "timing_ms": elapsed_ms,
            "backend_mode": self.kb.backend_mode,
            "direction_1_rag_to_kb": {
                "extracted_profile": kb_context["extracted_profile"],
                "seed_entities": kb_context["seed_entities"],
                "rule_assessments": kb_context["rule_report"]["assessments"],
                "glycemic_status": kb_context["rule_report"]["glycemic_status"],
                "triples_count": len(kb_context["graph_neighborhood"]["triples"]),
                "sample_triples": kb_context["graph_neighborhood"]["triples"][:8],
                "executed_cypher": kb_context["executed_cypher"],
                "recorded_discovery_links": recorded_links,
            },
            "direction_2_kb_to_rag": {
                "expanded_query_preview": rag_result["expanded_query_preview"],
                "expansion_terms_count": rag_result["expansion_terms_count"],
                "retrieved_chunks": rag_result["retrieved_chunks"],
            },
            "citations": citations,
            "grounded_answer": answer,
        }


if __name__ == "__main__":
    linker = RagKbDiabetLinker()
    demo_q = "Bệnh nhân eGFR = 28 mL/phút, HbA1c = 7.4% đang uống Metformin cần xử trí thế nào và đổi sang thuốc gì?"
    res = linker.ask(demo_q, patient_profile={"egfr": 28, "hba1c": 7.4, "bmi": 25.6, "medications": ["Metformin"]})
    print(f"Executed in {res['timing_ms']} ms | Seeds: {res['direction_1_rag_to_kb']['seed_entities']}")
    print("Top Citations:", json.dumps(res["citations"][:3], ensure_ascii=False, indent=2))
    print("\n" + res["grounded_answer"])
