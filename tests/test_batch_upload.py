import unittest
import tempfile
import shutil
from pathlib import Path
from fastapi.testclient import TestClient

from api.main import app
from api.deps import get_current_active_user, get_current_user
from core.projects import create_project, delete_project
from core.pipeline import run_batch_ingestion


class TestBatchUploadAndIngestion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        cls.mock_user = {
            "id": "mock_batch_tester_456",
            "email": "batch_tester@retrio.io",
            "role": "user",
            "is_active": True,
        }
        app.dependency_overrides[get_current_user] = lambda: cls.mock_user
        app.dependency_overrides[get_current_active_user] = lambda: cls.mock_user

        # Ensure mock user exists in DB to satisfy foreign key constraints if DB is active
        from db.session import is_db_connected, get_db_session
        from db.models import User
        if is_db_connected():
            try:
                with get_db_session() as s:
                    user = s.query(User).filter(User.id == cls.mock_user["id"]).first()
                    if not user:
                        user = User(
                            id=cls.mock_user["id"],
                            email=cls.mock_user["email"],
                            hashed_password="mock_hashed_password",
                            full_name="Batch Tester",
                            role="user",
                            is_active=True,
                        )
                        s.add(user)
                        s.commit()
            except Exception:
                pass

        # Create test project
        proj = create_project("Batch Upload Test Proj", owner_id=cls.mock_user["id"])
        cls.project_id = proj["id"]

    @classmethod
    def tearDownClass(cls):
        app.dependency_overrides.clear()
        delete_project(cls.project_id, owner_id=cls.mock_user["id"])

        from db.session import is_db_connected, get_db_session
        from db.models import User
        if is_db_connected():
            try:
                with get_db_session() as s:
                    s.query(User).filter(User.id == cls.mock_user["id"]).delete()
                    s.commit()
            except Exception:
                pass

    def test_batch_upload_accepted(self):
        """Verifies that multiple valid files are accepted in batch."""
        files = [
            ("files", ("batch_doc1.txt", b"First test batch document content.", "text/plain")),
            ("files", ("batch_doc2.md", b"# Second Document\nBatch markdown text content.", "text/markdown")),
        ]

        res = self.client.post(
            f"/api/v1/projects/{self.project_id}/documents/batch",
            files=files,
        )
        self.assertEqual(res.status_code, 202)
        data = res.json()
        self.assertEqual(data["total_files"], 2)
        self.assertEqual(data["accepted_files"], 2)
        self.assertEqual(data["rejected_files"], 0)
        self.assertEqual(len(data["files"]), 2)
        self.assertTrue(all(f["status"] == "accepted" for f in data["files"]))

    def test_batch_upload_partial_rejection(self):
        """Verifies that an invalid file in a batch is rejected while valid files are accepted."""
        files = [
            ("files", ("valid_batch_doc.txt", b"Valid plain text content.", "text/plain")),
            ("files", ("rejected_script.exe", b"MZDummyExecutableBytes", "application/octet-stream")),
            ("files", ("fake.pdf", b"Not a real PDF file without header", "application/pdf")),
        ]

        res = self.client.post(
            f"/api/v1/projects/{self.project_id}/documents/batch",
            files=files,
        )
        self.assertEqual(res.status_code, 202)
        data = res.json()
        self.assertEqual(data["total_files"], 3)
        self.assertEqual(data["accepted_files"], 1)
        self.assertEqual(data["rejected_files"], 2)

    def test_run_batch_ingestion_controller(self):
        """Tests run_batch_ingestion controller execution directly."""
        temp_dir = Path(tempfile.mkdtemp())
        try:
            f1 = temp_dir / "test_ctrl_1.txt"
            f1.write_text("Hello from batch document number one with sufficient characters.", encoding="utf-8")
            f2 = temp_dir / "test_ctrl_2.txt"
            f2.write_text("Hello from batch document number two with sufficient characters.", encoding="utf-8")

            summary = run_batch_ingestion(
                project_id=self.project_id,
                file_paths=[f1, f2],
                max_workers=2,
                restart=True,
                user_id=self.mock_user["id"],
            )

            self.assertEqual(summary["total_files"], 2)
            self.assertEqual(summary["successful_count"], 2)
            self.assertEqual(summary["failed_count"], 0)
            self.assertTrue(summary["duration_seconds"] >= 0)
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
