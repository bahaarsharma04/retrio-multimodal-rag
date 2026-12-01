"""
Retrio CLI: Batch Document Ingestion Tool.

Scans a directory or takes a list of files and executes parallel/concurrent
ingestion into PostgreSQL (pgvector) with chunking, AI summarization, and vector indexing.

Usage:
    # Ingest all supported documents from a directory into a project:
    python scripts/ingest_batch.py --project-id <PROJECT_ID> --dir ./data/sample_docs/

    # Ingest recursively with 3 workers:
    python scripts/ingest_batch.py --project-id <PROJECT_ID> --dir ./data/ --recursive --workers 3

    # Ingest explicit files:
    python scripts/ingest_batch.py --project-id <PROJECT_ID> --files doc1.pdf doc2.docx doc3.csv
"""

import sys
import argparse
import time
from pathlib import Path
from typing import List

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from db.session import is_db_connected, init_db
from core.projects import list_projects, get_project
from core.pipeline import run_batch_ingestion

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".csv", ".txt", ".md"}


def discover_files(directory: Path, recursive: bool = False) -> List[Path]:
    """Scans a directory for supported document formats."""
    pattern = "**/*" if recursive else "*"
    found = []
    for p in directory.glob(pattern):
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS:
            # Exclude internal pipeline and checkpoint files
            if not p.name.endswith(".pipeline.json") and not p.name.endswith(".checkpoint.json"):
                found.append(p)
    return sorted(found)


def main():
    parser = argparse.ArgumentParser(
        description="Retrio CLI: Ingest a folder or batch of documents into a project."
    )
    parser.add_argument(
        "--project-id",
        type=str,
        default=None,
        help="Target PostgreSQL project ID (optional: prompts or auto-selects if omitted)"
    )
    parser.add_argument(
        "--dir",
        type=str,
        default=None,
        help="Directory path containing document files to ingest"
    )
    parser.add_argument(
        "--files",
        nargs="+",
        default=None,
        help="Explicit list of file paths to ingest"
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=3,
        help="Maximum concurrent ingestion worker threads (default: 3)"
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Recursively scan subdirectories when using --dir"
    )
    parser.add_argument(
        "--no-restart",
        action="store_true",
        help="Resume from last checkpoint rather than restarting from stage 1"
    )

    args = parser.parse_args()

    print("=" * 70)
    print("⚡ Retrio Batch Document Ingestion Engine")
    print("=" * 70)

    # 1. Check Database
    db_ok = is_db_connected()
    db_status = "Connected (PostgreSQL)" if db_ok else "Disconnected (Fallback local mode)"
    print(f"[*] Database Status: {db_status}")
    if db_ok:
        init_db()

    # 2. Resolve Target Project
    project_id = args.project_id
    if not project_id:
        projects = list_projects()
        if not projects:
            print("❌ Error: No projects exist. Please create a project first.", file=sys.stderr)
            sys.exit(1)
        if len(projects) == 1:
            project_id = projects[0]["id"]
            print(f"[*] Auto-selected sole existing project: '{projects[0]['name']}' ({project_id})")
        else:
            print("\nAvailable Projects:")
            for idx, p in enumerate(projects, 1):
                print(f"  [{idx}] {p['name']} (ID: {p['id']})")
            if sys.stdin.isatty():
                choice = input("\nSelect a project number: ").strip()
                try:
                    selected_idx = int(choice) - 1
                    project_id = projects[selected_idx]["id"]
                except (ValueError, IndexError):
                    print("❌ Invalid selection.", file=sys.stderr)
                    sys.exit(1)
            else:
                project_id = projects[0]["id"]
                print(f"[*] Defaulted to first project: '{projects[0]['name']}' ({project_id})")

    project = get_project(project_id)
    if not project:
        print(f"❌ Error: Project with ID '{project_id}' not found.", file=sys.stderr)
        sys.exit(1)

    print(f"[*] Target Project: '{project['name']}' (ID: {project_id})")

    # 3. Gather Files
    targets: List[Path] = []
    if args.files:
        for f in args.files:
            fp = Path(f)
            if fp.is_file() and fp.suffix.lower() in SUPPORTED_EXTENSIONS:
                targets.append(fp)
            else:
                print(f"⚠️ Warning: Skipping invalid or unsupported file: {f}")
    elif args.dir:
        dir_path = Path(args.dir)
        if not dir_path.is_dir():
            print(f"❌ Error: Directory does not exist: {args.dir}", file=sys.stderr)
            sys.exit(1)
        targets = discover_files(dir_path, recursive=args.recursive)
    else:
        print("❌ Error: Either --dir or --files must be provided.", file=sys.stderr)
        parser.print_help()
        sys.exit(1)

    if not targets:
        print("❌ No valid files matching supported extensions (.pdf, .docx, .csv, .txt, .md) found.")
        sys.exit(0)

    print(f"[*] Discovered {len(targets)} document(s) to ingest.")
    print(f"[*] Worker Threads: {args.workers}")
    print("-" * 70)

    # 4. Progress Callback
    def on_progress(info):
        ev = info.get("event", "")
        comp = info.get("completed", 0)
        tot = info.get("total", len(targets))
        cur = info.get("current_file", "")
        status = info.get("status", "")
        pct = int((comp / tot) * 100) if tot > 0 else 0
        if ev == "stage_update":
            step = info.get("step", 1)
            t_steps = info.get("total_steps", 4)
            stage = info.get("stage", "Processing")
            print(f"  ⚡ [{step}/{t_steps}] {cur:<35} | {stage}...")
        elif status in ("completed", "failed", "skipped_unchanged"):
            icon = "✔" if status in ("completed", "skipped_unchanged") else "❌"
            res = info.get("result", {})
            dur = res.get("duration_seconds", 0)
            chunks = res.get("total_chunks", 0)
            print(f"  {icon} [{comp}/{tot}] ({pct}%) {cur:<35} | Chunks: {chunks:<4} | {dur}s | {status.upper()}")
        elif status == "processing":
            print(f"  ⏳ [{comp+1}/{tot}] Starting: {cur}...")

    # 5. Run Batch Ingestion
    t0 = time.perf_counter()
    num_workers = max(1, args.workers)
    summary = run_batch_ingestion(
        project_id=project_id,
        file_paths=targets,
        max_workers=num_workers,
        progress_callback=on_progress,
        restart=not args.no_restart,
    )
    total_time = round(time.perf_counter() - t0, 2)

    # 6. Report Summary
    succ = summary.get("successful_count", 0)
    failed = summary.get("failed_count", 0)
    total_chunks = sum(r.get("total_chunks", 0) for r in summary.get("results", []))

    print("=" * 70)
    print("📊 BATCH INGESTION SUMMARY")
    print("=" * 70)
    print(f"  Total Processed:  {len(targets)}")
    print(f"  Successful:       {succ}")
    print(f"  Failed:           {failed}")
    print(f"  Total Chunks:     {total_chunks}")
    print(f"  Total Duration:   {total_time}s")
    print("=" * 70)

    if failed > 0:
        print("\nFailed Documents:")
        for r in summary.get("results", []):
            if r.get("status") == "failed":
                print(f"  - {r.get('filename')}: {r.get('error')}")


if __name__ == "__main__":
    main()
