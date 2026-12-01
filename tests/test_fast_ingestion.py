import unittest
import tempfile
import shutil
import time
from pathlib import Path
from unittest.mock import patch, MagicMock

from core.summarizer import summarize_chunks
from core.pipeline import run_batch_ingestion
from core.projects import create_project, delete_project
from core.vectorstore import index_chunks


class TestFastIngestionOptimizations(unittest.TestCase):
    def test_summarizer_skips_llm_for_text_only_chunks(self):
        """Text-only chunks must bypass LLM initialization completely."""
        chunks = [
            {"chunk_id": "c1", "type": "text", "content": "Plain text one."},
            {"chunk_id": "c2", "type": "text", "content": "Plain text two."},
        ]
        with patch("core.summarizer.get_llm_client") as mock_llm:
            enriched, stats = summarize_chunks(chunks)
            mock_llm.assert_not_called()
            self.assertEqual(len(enriched), 2)
            self.assertEqual(stats["tables_summarized"], 0)
            self.assertEqual(stats["images_summarized"], 0)

    def test_summarizer_parallel_preserves_order(self):
        """Multiple table/image chunks are summarized concurrently while preserving original order."""
        chunks = [
            {"chunk_id": f"t{i}", "type": "table", "content": f"| Col |\n| --- |\n| Val {i} |"}
            for i in range(4)
        ]
        mock_llm_instance = MagicMock()

        def fake_summarize_content(content, chunk_type, llm=None, image_path=None, caption=None):
            time.sleep(0.05)
            return f"Summary for {content.splitlines()[-1]}"

        progress_calls = []
        with patch("core.summarizer.get_llm_client", return_value=mock_llm_instance), \
             patch("core.summarizer.summarize_chunk_content", side_effect=fake_summarize_content):
            enriched, stats = summarize_chunks(
                chunks,
                progress_callback=lambda cur, tot: progress_calls.append((cur, tot)),
                max_workers=4,
            )

        self.assertEqual(stats["tables_summarized"], 4)
        self.assertEqual([c["chunk_id"] for c in enriched], ["t0", "t1", "t2", "t3"])
        self.assertTrue(all("Val " in c["summary"] for c in enriched))
        self.assertEqual(progress_calls[-1], (4, 4))

    def test_single_pass_pdf_extraction_consistency(self):
        """Verifies single-pass extract_pdf_layout_and_tables works on a sample PDF if present."""
        from core.parser import extract_pdf_layout_and_tables
        sample_pdfs = list(Path("data/projects").glob("**/Occupational Services*.pdf"))
        if not sample_pdfs:
            self.skipTest("Sample PDF not available on disk.")
        page_texts, tables, sparse = extract_pdf_layout_and_tables(sample_pdfs[0])
        self.assertGreater(len(page_texts), 0)
        self.assertIsInstance(tables, list)
        self.assertIsInstance(sparse, list)

    def test_incremental_embedding_reuse_and_batch_stage_events(self):
        """
        Verifies:
        1. run_batch_ingestion emits all 4 live stage events per document.
        2. Re-indexing unchanged chunks reuses existing PostgreSQL embeddings without calling embed_documents.
        """
        from db.session import is_db_connected, get_db_session
        from db.models import User

        mock_uid = "mock_fast_ingest_user_777"
        if is_db_connected():
            with get_db_session() as s:
                if not s.query(User).filter(User.id == mock_uid).first():
                    s.add(User(
                        id=mock_uid,
                        email="fast_ingest@retrio.io",
                        hashed_password="mock",
                        full_name="Fast Ingest Tester",
                        role="user",
                        is_active=True,
                    ))
                    s.commit()

        proj = create_project("Fast Ingestion Test Proj", owner_id=mock_uid)
        proj_id = proj["id"]
        tmp_dir = Path(tempfile.mkdtemp())

        try:
            f1 = tmp_dir / "stage_test_1.txt"
            f1.write_text("Fast ingestion document one with valid paragraph text.", encoding="utf-8")
            f2 = tmp_dir / "stage_test_2.txt"
            f2.write_text("Fast ingestion document two with valid paragraph text.", encoding="utf-8")

            events = []
            summary = run_batch_ingestion(
                project_id=proj_id,
                file_paths=[f1, f2],
                max_workers=2,
                progress_callback=events.append,
                restart=True,
                user_id=mock_uid,
            )
            self.assertEqual(summary["successful_count"], 2)

            # Verify all 4 stage updates were emitted for both files
            for fname in ("stage_test_1.txt", "stage_test_2.txt"):
                file_stages = [
                    e.get("stage")
                    for e in events
                    if e.get("event") == "stage_update" and e.get("current_file") == fname
                ]
                self.assertIn("Partitioning", file_stages)
                self.assertIn("Chunking", file_stages)
                self.assertIn("AI Summarisation", file_stages)
                self.assertIn("Vectorization & Storage", file_stages)

            # Verify incremental embedding reuse in index_chunks
            if is_db_connected():
                sample_chunk = [{
                    "chunk_id": "chunk_reuse_test_001",
                    "type": "text",
                    "filename": "reuse.txt",
                    "content": "Identical chunk content for hash reuse verification.",
                    "indexed_text": "Identical chunk content for hash reuse verification.",
                    "content_hash": "abc123reusehash",
                    "page_number": 1,
                }]
                fake_emb = MagicMock()
                fake_emb.embed_documents.return_value = [[0.01] * 1536]

                with patch("core.vectorstore.get_embedding_function", return_value=(fake_emb, "test-model")):
                    res1 = index_chunks(proj_id, sample_chunk, filename="reuse.txt", document_hash="h1")
                    self.assertEqual(res1["new_vectors_added"], 1)
                    self.assertEqual(res1["reused_vectors"], 0)
                    self.assertEqual(fake_emb.embed_documents.call_count, 1)

                    # Second call with unchanged chunk must reuse stored embedding and skip embed_documents
                    res2 = index_chunks(proj_id, sample_chunk, filename="reuse.txt", document_hash="h1")
                    self.assertEqual(res2["new_vectors_added"], 0)
                    self.assertEqual(res2["reused_vectors"], 1)
                    self.assertEqual(fake_emb.embed_documents.call_count, 1)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            delete_project(proj_id, owner_id=mock_uid)
            if is_db_connected():
                with get_db_session() as s:
                    s.query(User).filter(User.id == mock_uid).delete()
                    s.commit()


if __name__ == "__main__":
    unittest.main()
