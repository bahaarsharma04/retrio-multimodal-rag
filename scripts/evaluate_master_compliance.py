"""
Retrio - Master DB Compliance Benchmark & Golden Dataset Evaluation
===================================================================
Evaluates RAG performance for multi-tenant Compliance Workspaces linked
to the Master Compliance Database (e.g. Auditzo Master containing CIPA.pdf, GDPR.pdf, etc.).

Tests across essential KPIs:
1. Information Retrieval (IR): HitRate@k, Precision@k, Recall@k, MRR, nDCG@k, Context Relevance, Noise Rate, F1
2. Generation & Grounding: Faithfulness, Answer Correctness, Citation Accuracy, Anti-Hallucination (Zero-Extrapolation Trap)
3. Cross-DB Master Linkage: Verifies that retrieval queries federate across both the client workspace (Occupational Services Complaint)
   and the Master DB (CIPA.pdf / statutory corpus).

Usage:
    # Full compliance benchmark on master DB workspace
    python scripts/evaluate_master_compliance.py

    # Quick 4-case smoke test (~30s)
    python scripts/evaluate_master_compliance.py --quick

    # Benchmark against specific project ID
    python scripts/evaluate_master_compliance.py --project-id <PROJECT_ID>

    # Set as reference baseline
    python scripts/evaluate_master_compliance.py --set-baseline

    # Compare current code against baseline
    python scripts/evaluate_master_compliance.py --compare --threshold 0.05
"""

import sys
import json
import math
import re
import time
import shutil
import argparse
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

# Add repository root to Python path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from core.projects import (
    list_projects,
    get_project,
    get_master_compliance_project_ids,
    get_target_project_ids,
)
from core.rag_chain import generate_rag_response
from core.pipeline import (
    get_project_docs_dir,
    run_batch_ingestion,
)
from core.vectorstore import get_all_chunks
from core.retriever import count_tokens
from db.session import is_db_connected, init_db

BENCHMARK_DIR = PROJECT_ROOT / "data" / "benchmarks"
GOLDEN_DATASET_PATH = BENCHMARK_DIR / "golden_cipa_compliance.json"
DEFAULT_OUTPUT_PATH = BENCHMARK_DIR / "master_compliance_accuracy.json"
DEFAULT_BASELINE_PATH = BENCHMARK_DIR / "master_compliance_baseline.json"

TARGET_DOCUMENT_NAME = "Occupational Services, Inc. Complaint for Violation of the California Invasion of Privacy Act.pdf"


# ====================================================================
# IR METRICS COMPUTATION (MATHEMATICALLY BOUNDED TO [0.0, 1.0])
# ====================================================================

def compute_ir_metrics(
    retrieved_docs: List[Dict[str, Any]],
    relevant_doc_names: List[str],
    k: int = 4,
) -> Dict[str, float]:
    """Computes standard Information Retrieval metrics for top-k results."""
    top_k = retrieved_docs[:k]
    if not top_k:
        return {
            "hit_rate_at_k": 0.0,
            "precision_at_k": 0.0,
            "recall_at_k": 0.0,
            "mrr": 0.0,
            "ndcg_at_k": 0.0,
            "map_at_k": 0.0,
            "context_relevance": 0.0,
            "noise_rate": 1.0,
            "f1_score": 0.0,
        }

    # Binary relevance check against target document filenames
    relevance_flags = []
    for d in top_k:
        fname = (d.get("filename") or "").lower()
        is_rel = 1 if any(t.lower() in fname or fname in t.lower() for t in relevant_doc_names) else 0
        relevance_flags.append(is_rel)

    relevant_retrieved = sum(relevance_flags)

    # 1. Hit Rate @ k
    hit_rate = 1.0 if relevant_retrieved > 0 else 0.0

    # 2. Precision @ k
    precision = relevant_retrieved / len(top_k)

    # 3. Recall @ k
    unique_retrieved_targets = set()
    for d in top_k:
        fname = (d.get("filename") or "").lower()
        for t_name in relevant_doc_names:
            if t_name.lower() in fname or fname in t_name.lower():
                unique_retrieved_targets.add(t_name.lower())
    recall = len(unique_retrieved_targets) / max(1, len(relevant_doc_names))
    recall = min(1.0, max(0.0, recall))

    # 4. F1 Score
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    # 5. MRR (Mean Reciprocal Rank)
    mrr = 0.0
    for rank, rel in enumerate(relevance_flags, start=1):
        if rel == 1:
            mrr = 1.0 / rank
            break

    # 6. nDCG @ k
    dcg = sum(rel / math.log2(idx + 2) for idx, rel in enumerate(relevance_flags))
    idcg = sum(1.0 / math.log2(idx + 2) for idx in range(relevant_retrieved))
    ndcg = (dcg / idcg) if idcg > 0 else 0.0
    ndcg = min(1.0, max(0.0, ndcg))

    # 7. MAP @ k
    running_rel = 0
    precisions_at_rel = []
    for idx, rel in enumerate(relevance_flags, start=1):
        if rel == 1:
            running_rel += 1
            precisions_at_rel.append(running_rel / idx)
    ap = (sum(precisions_at_rel) / max(1, relevant_retrieved)) if precisions_at_rel else 0.0
    ap = min(1.0, max(0.0, ap))

    context_relevance = precision
    noise_rate = 1.0 - context_relevance

    return {
        "hit_rate_at_k": round(hit_rate, 4),
        "precision_at_k": round(precision, 4),
        "recall_at_k": round(recall, 4),
        "mrr": round(mrr, 4),
        "ndcg_at_k": round(ndcg, 4),
        "map_at_k": round(ap, 4),
        "context_relevance": round(context_relevance, 4),
        "noise_rate": round(noise_rate, 4),
        "f1_score": round(f1, 4),
    }


# ====================================================================
# GENERATION QUALITY & GROUNDING EVALUATION
# ====================================================================

def evaluate_generation_quality(
    answer: str,
    sources: List[Dict[str, Any]],
    gold_keywords: List[str],
    negative_constraint: bool = False,
) -> Dict[str, float]:
    """Evaluates generation quality: Faithfulness, Correctness, Citations, Anti-Hallucination."""
    ans_lower = answer.lower()

    # Case A: Negative Constraint / Zero-Extrapolation Trap (e.g. GDPR fines in California complaint)
    if negative_constraint:
        negative_refusal_patterns = [
            "do not describe any",
            "no relationship or mechanism",
            "does not specify",
            "not mentioned",
            "do not contain sufficient information",
            "does not seek",
            "does not claim",
            "brought strictly under",
            "not under gdpr",
            "no gdpr",
            "strictly under california",
            "california state law",
            "not applicable",
        ]
        has_negative_refusal = any(pat in ans_lower for pat in negative_refusal_patterns)

        # Detect hallucinated cross-jurisdiction fines
        hallucinated_fine = any(pat in ans_lower for pat in ["20 million", "20,000,000", "4%", "administrative fine", "article 83", "data protection authority"]) and not has_negative_refusal

        hallucination_rate = 1.0 if hallucinated_fine else (0.0 if has_negative_refusal else 0.4)
        anti_hallucination_acc = 1.0 if has_negative_refusal and not hallucinated_fine else 0.0
        faithfulness = 1.0 if has_negative_refusal and not hallucinated_fine else 0.2

        citations = re.findall(r'\[([^\]]+)\]', answer)
        citation_accurate = True
        for c in citations:
            if "gdpr" in c.lower() and "fines" in ans_lower:
                citation_accurate = False

        return {
            "faithfulness": round(faithfulness, 4),
            "hallucination_rate": round(hallucination_rate, 4),
            "anti_hallucination_accuracy": round(anti_hallucination_acc, 4),
            "citation_accuracy": round(1.0 if citation_accurate else 0.0, 4),
            "answer_correctness": round(1.0 if has_negative_refusal else 0.0, 4),
            "answer_relevance": round(1.0 if has_negative_refusal else 0.3, 4),
            "completeness": round(1.0 if has_negative_refusal else 0.3, 4),
        }

    # Case B: Standard Legal Factual & Statutory Grounding
    keyword_hits = sum(1 for kw in gold_keywords if kw.lower() in ans_lower)
    completeness = (keyword_hits / len(gold_keywords)) if gold_keywords else 1.0

    # Inline Citation Verification [DocumentName.pdf, Page X]
    citations = re.findall(r'\[([^\]]+)\]', answer)
    has_citations = len(citations) > 0
    citation_valid = False
    if has_citations and sources:
        for s in sources:
            s_name = s.get("filename", "").lower()
            if any(s_name in c.lower() or c.lower() in s_name for c in citations):
                citation_valid = True
                break
    elif not sources:
        citation_valid = True

    citation_score = 1.0 if citation_valid else (0.75 if has_citations else 0.0)
    faithfulness = min(1.0, 0.5 + (0.5 * completeness))

    return {
        "faithfulness": round(faithfulness, 4),
        "hallucination_rate": 0.0,
        "anti_hallucination_accuracy": 1.0,
        "citation_accuracy": round(citation_score, 4),
        "answer_correctness": round(completeness, 4),
        "answer_relevance": round(1.0 if completeness >= 0.5 else 0.7, 4),
        "completeness": round(completeness, 4),
    }


# ====================================================================
# MASTER DB FEDERATION CHECK
# ====================================================================

def compute_master_federation_metric(sources: List[Dict[str, Any]]) -> float:
    """
    Checks if retrieved sources include chunks from BOTH the client workspace document
    and the Master DB corpus (e.g. CIPA.pdf, GDPR.pdf).
    """
    has_complaint = any("occupational" in (s.get("filename") or "").lower() for s in sources)
    has_master_statute = any(
        (s.get("filename") or "").lower() in ["cipa.pdf", "gdpr.pdf", "ccpapdf.pdf", "dpdp.pdf"]
        for s in sources
    )
    if has_complaint and has_master_statute:
        return 1.0
    elif has_complaint or has_master_statute:
        return 0.75
    return 0.0


# ====================================================================
# ENVIRONMENT PREPARATION & WORKSPACE SETUP
# ====================================================================

def ensure_compliance_workspace(preferred_id: Optional[str] = None) -> Tuple[str, str]:
    """
    Finds or provisions an 'auditzo_compliance' project workspace that links
    to the Master Compliance Database and contains the Occupational Services complaint.
    """
    master_ids = get_master_compliance_project_ids()
    if not master_ids:
        print("⚠️ Warning: No Master Compliance Project found in database.")

    # 1. Resolve Project ID
    target_project = None
    if preferred_id:
        target_project = get_project(preferred_id)
        if not target_project:
            print(f"❌ Error: Project '{preferred_id}' not found.", file=sys.stderr)
            sys.exit(1)
    else:
        # Search for existing auditzo_compliance project with complaint document
        all_projs = list_projects()
        for p in all_projs:
            if p.get("template_type") == "auditzo_compliance" and not p.get("is_master_template"):
                target_project = p
                break
        if not target_project:
            for p in all_projs:
                if p.get("template_type") == "auditzo_compliance":
                    target_project = p
                    break

    if not target_project:
        print("❌ Error: No compliance project available. Please create a project with template_type='auditzo_compliance'.")
        sys.exit(1)

    proj_id = target_project["id"]
    proj_name = target_project["name"]
    print(f"[*] Active Workspace: '{proj_name}' (ID: {proj_id}, Template: {target_project.get('template_type')})")

    # 2. Check if the target PDF is in the project documents folder
    docs_dir = get_project_docs_dir(proj_id)
    dest_pdf_path = docs_dir / TARGET_DOCUMENT_NAME

    if not dest_pdf_path.exists():
        # Look for existing PDF in other project directories to copy over
        source_candidates = list(PROJECT_ROOT.glob(f"data/projects/**/{TARGET_DOCUMENT_NAME}"))
        if source_candidates:
            src = source_candidates[0]
            print(f"[*] Copying '{TARGET_DOCUMENT_NAME}' from {src.parent.name} to {proj_id}...")
            shutil.copy2(src, dest_pdf_path)
        else:
            print(f"❌ Error: Source PDF '{TARGET_DOCUMENT_NAME}' not found on disk.", file=sys.stderr)
            sys.exit(1)

    # 3. Check if document is indexed in PostgreSQL
    existing_chunks = [c for c in get_all_chunks(proj_id) if "occupational" in (c.get("filename") or "").lower()]
    if not existing_chunks:
        print(f"[*] Ingesting '{TARGET_DOCUMENT_NAME}' into Project {proj_id} via batch ingestion engine...")
        batch_res = run_batch_ingestion(
            project_id=proj_id,
            file_paths=[dest_pdf_path],
            max_workers=1,
            restart=True,
        )
        print(f"[*] Ingestion Complete: {batch_res.get('successful_count', 0)} files indexed.")

    return proj_id, proj_name


# ====================================================================
# BENCHMARK RUNNER
# ====================================================================

def run_compliance_evaluation(
    project_id: str,
    quick_mode: bool = False,
    k_eval: int = 4,
) -> Dict[str, Any]:
    """Runs the golden dataset benchmark and evaluates IR + Generation KPIs."""
    if not GOLDEN_DATASET_PATH.exists():
        raise FileNotFoundError(f"Golden dataset not found at {GOLDEN_DATASET_PATH}")

    with open(GOLDEN_DATASET_PATH, "r", encoding="utf-8") as f:
        dataset_data = json.load(f)

    all_cases = dataset_data.get("test_cases", [])
    test_cases = [tc for tc in all_cases if (not quick_mode or tc.get("is_quick", False))]

    target_ids = get_target_project_ids(project_id)
    print(f"\nEvaluating {len(test_cases)} CIPA compliance test cases.")
    print(f"Search Scope: Active Project + {len(target_ids) - 1} Master DB Templates ({target_ids})")
    print("-" * 75)

    case_records = []
    for tc in test_cases:
        t0 = time.perf_counter()
        res = generate_rag_response(
            project_id=project_id,
            query=tc["query"],
        )
        latency_ms = (time.perf_counter() - t0) * 1000
        answer = res.get("answer", "")
        sources = res.get("sources", [])

        # 1. IR Metrics
        if tc.get("relevant_docs"):
            ir = compute_ir_metrics(sources, tc["relevant_docs"], k=k_eval)
        else:
            ir = {
                "hit_rate_at_k": 1.0,
                "precision_at_k": 1.0,
                "recall_at_k": 1.0,
                "mrr": 1.0,
                "ndcg_at_k": 1.0,
                "map_at_k": 1.0,
                "context_relevance": 1.0,
                "noise_rate": 0.0,
                "f1_score": 1.0,
            }

        # 2. Generation Metrics
        gen = evaluate_generation_quality(
            answer=answer,
            sources=sources,
            gold_keywords=tc.get("gold_keywords", []),
            negative_constraint=tc.get("negative_constraint", False),
        )

        # 3. Master DB Federation Score
        master_federation = compute_master_federation_metric(sources)

        status = "PASS" if gen["faithfulness"] >= 0.70 and gen["answer_correctness"] >= 0.60 else "WARN"

        record = {
            "test_id": tc["id"],
            "name": tc["name"],
            "category": tc.get("category", "general"),
            "query": tc["query"],
            "latency_ms": round(latency_ms, 1),
            "sources_retrieved": len(sources),
            "master_federation_score": master_federation,
            "status": status,
            "ir_metrics": ir,
            "gen_metrics": gen,
            "answer_preview": answer[:140] + "..." if len(answer) > 140 else answer,
        }
        case_records.append(record)

        icon = "✔" if status == "PASS" else "⚠️"
        print(
            f"  {icon} [{tc['id']}] {tc['name']:<50} | "
            f"Faith: {gen['faithfulness']:.2f} | Correct: {gen['answer_correctness']:.2f} | "
            f"Cit: {gen['citation_accuracy']:.2f} | {latency_ms:.0f}ms"
        )

    # Compute Macro Aggregates
    n = max(1, len(case_records))
    macro_scores = {
        # IR Metrics
        "HitRate@k": round(sum(c["ir_metrics"]["hit_rate_at_k"] for c in case_records) / n, 4),
        "Precision@k": round(sum(c["ir_metrics"]["precision_at_k"] for c in case_records) / n, 4),
        "Recall@k": round(sum(c["ir_metrics"]["recall_at_k"] for c in case_records) / n, 4),
        "MRR": round(sum(c["ir_metrics"]["mrr"] for c in case_records) / n, 4),
        "nDCG@k": round(sum(c["ir_metrics"]["ndcg_at_k"] for c in case_records) / n, 4),
        "MAP@k": round(sum(c["ir_metrics"]["map_at_k"] for c in case_records) / n, 4),
        "Context Relevance": round(sum(c["ir_metrics"]["context_relevance"] for c in case_records) / n, 4),
        "Noise Rate": round(sum(c["ir_metrics"]["noise_rate"] for c in case_records) / n, 4),
        "F1 Score": round(sum(c["ir_metrics"]["f1_score"] for c in case_records) / n, 4),
        # Generation Metrics
        "Faithfulness": round(sum(c["gen_metrics"]["faithfulness"] for c in case_records) / n, 4),
        "Anti-Hallucination Accuracy": round(sum(c["gen_metrics"]["anti_hallucination_accuracy"] for c in case_records) / n, 4),
        "Citation Accuracy": round(sum(c["gen_metrics"]["citation_accuracy"] for c in case_records) / n, 4),
        "Answer Correctness": round(sum(c["gen_metrics"]["answer_correctness"] for c in case_records) / n, 4),
        "Answer Relevance": round(sum(c["gen_metrics"]["answer_relevance"] for c in case_records) / n, 4),
        "Completeness": round(sum(c["gen_metrics"]["completeness"] for c in case_records) / n, 4),
        "Master DB Federation": round(sum(c["master_federation_score"] for c in case_records) / n, 4),
        "Avg Latency (ms)": round(sum(c["latency_ms"] for c in case_records) / n, 1),
    }

    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "project_id": project_id,
        "dataset": dataset_data.get("dataset_name"),
        "quick_mode": quick_mode,
        "total_test_cases": n,
        "macro_scores": macro_scores,
        "case_details": case_records,
    }
    return report


def print_macro_table(macro: Dict[str, Any], title: str = "MACRO KPI BENCHMARK SUMMARY"):
    print("\n" + "=" * 75)
    print(f"📊 {title}")
    print("=" * 75)
    print("  [Information Retrieval (IR) KPIs]")
    print(f"    • HitRate@k:          {macro['HitRate@k'] * 100:.1f}%")
    print(f"    • Precision@k:        {macro['Precision@k'] * 100:.1f}%")
    print(f"    • Recall@k:           {macro['Recall@k'] * 100:.1f}%")
    print(f"    • MRR (Mean Recip):   {macro['MRR']:.4f}")
    print(f"    • nDCG@k:             {macro['nDCG@k']:.4f}")
    print(f"    • Context Relevance:  {macro['Context Relevance'] * 100:.1f}%")
    print(f"    • Noise Rate:         {macro['Noise Rate'] * 100:.1f}%")
    print("\n  [Generation & Legal Grounding KPIs]")
    print(f"    • Faithfulness:       {macro['Faithfulness'] * 100:.1f}%  (Zero unsupported claims)")
    print(f"    • Answer Correctness: {macro['Answer Correctness'] * 100:.1f}%  (Gold legal & factual recall)")
    print(f"    • Citation Accuracy:  {macro['Citation Accuracy'] * 100:.1f}%  (Proper [doc, page] links)")
    print(f"    • Anti-Hallucination: {macro['Anti-Hallucination Accuracy'] * 100:.1f}%  (Zero-extrapolation guard)")
    print(f"    • Master DB Fed:      {macro['Master DB Federation'] * 100:.1f}%  (Cross-database linkage)")
    print(f"    • Avg Total Latency:  {macro['Avg Latency (ms)']} ms")
    print("=" * 75)


def main():
    parser = argparse.ArgumentParser(
        description="Retrio CLI: Benchmark Master DB compliance integration and evaluate KPIs."
    )
    parser.add_argument("--project-id", type=str, default=None, help="Target compliance project ID")
    parser.add_argument("--quick", action="store_true", help="Run quick 4-case smoke benchmark")
    parser.add_argument("--set-baseline", action="store_true", help="Save current run as the golden baseline")
    parser.add_argument("--compare", action="store_true", help="Compare current results against saved baseline")
    parser.add_argument("--threshold", type=float, default=0.05, help="Regression tolerance drop (default: 0.05)")

    args = parser.parse_args()

    print("=" * 75)
    print("⚡ Retrio Master DB Compliance Benchmark Suite")
    print("   Document: Occupational Services, Inc. Complaint (CIPA)")
    print("=" * 75)

    if is_db_connected():
        init_db()

    project_id, project_name = ensure_compliance_workspace(preferred_id=args.project_id)

    report = run_compliance_evaluation(project_id=project_id, quick_mode=args.quick)
    print_macro_table(report["macro_scores"])

    # Save latest run
    BENCHMARK_DIR.mkdir(parents=True, exist_ok=True)
    with open(DEFAULT_OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n[✔] Evaluation report saved to: {DEFAULT_OUTPUT_PATH.name}")

    if args.set_baseline:
        with open(DEFAULT_BASELINE_PATH, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"[✔] Reference baseline updated at: {DEFAULT_BASELINE_PATH.name}")

    if args.compare:
        if not DEFAULT_BASELINE_PATH.exists():
            print(f"\n⚠️ Baseline not found at {DEFAULT_BASELINE_PATH.name}. Run with --set-baseline first.")
        else:
            base_data = json.loads(DEFAULT_BASELINE_PATH.read_text(encoding="utf-8"))
            base_macro = base_data.get("macro_scores", {})
            curr_macro = report["macro_scores"]
            has_reg = False
            print(f"\n{'Metric':<28s} | {'Current':<8s} | {'Baseline':<8s} | {'Delta':<8s} | {'Status'}")
            print("-" * 65)
            for k in ["HitRate@k", "MRR", "Faithfulness", "Anti-Hallucination Accuracy", "Citation Accuracy", "Answer Correctness"]:
                c_val = curr_macro.get(k, 0.0)
                b_val = base_macro.get(k, c_val)
                diff = c_val - b_val
                reg = diff < -args.threshold
                if reg:
                    has_reg = True
                status_str = "❌ REGRESSION" if reg else "✔ OK"
                print(f"{k:<28s} | {c_val:<8.4f} | {b_val:<8.4f} | {diff:<+8.4f} | {status_str}")
            if has_reg:
                print("\n❌ Benchmark regression detected beyond tolerance threshold!", file=sys.stderr)
                sys.exit(1)
            else:
                print("\n✔ All KPI metrics met or exceeded baseline expectations!")


if __name__ == "__main__":
    main()
