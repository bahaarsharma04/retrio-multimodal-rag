import unittest
import tempfile
import shutil
from pathlib import Path
from unittest.mock import patch
from fastapi.testclient import TestClient

from api.main import app
from api.deps import get_current_active_user, get_current_user
from core import users as users_mod
from core.projects import (
    create_project,
    delete_project,
    get_project,
    get_target_project_ids,
    list_available_templates,
    list_projects,
    normalize_template_slug,
    transfer_master_templates_to_admin,
)
from core.pipeline import get_project_docs_dir


class TestSoleAdminEnforcement(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = Path(tempfile.mkdtemp())
        self.tmp_users_file = self.tmp_dir / "users.json"

    def tearDown(self):
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_sole_admin_demotes_previous_admins(self):
        """Creating or promoting a new admin must automatically demote prior admins to 'user'."""
        import core.projects as proj_mod
        with patch.object(users_mod, "USERS_FILE", self.tmp_users_file), \
             patch.object(users_mod, "is_db_connected", return_value=False), \
             patch.object(proj_mod, "PROJECTS_DIR", self.tmp_dir / "projects"), \
             patch.object(proj_mod, "is_db_connected", return_value=False):
            a1 = users_mod.create_user("admin1@test.io", "Pass123!", "Admin One", role="admin")
            self.assertEqual(a1["role"], "admin")
            self.assertEqual(len(users_mod.get_current_admins()), 1)

            # Creating a second admin must demote admin1 -> user
            a2 = users_mod.create_user("admin2@test.io", "Pass123!", "Admin Two", role="admin")
            self.assertEqual(a2["role"], "admin")
            admins = users_mod.get_current_admins()
            self.assertEqual(len(admins), 1)
            self.assertEqual(admins[0]["email"], "admin2@test.io")
            self.assertEqual(users_mod.get_user_by_email("admin1@test.io")["role"], "user")

            # Creating a regular user keeps admin2 as sole admin
            u3 = users_mod.create_user("user3@test.io", "Pass123!", "User Three", role="user")
            self.assertEqual(u3["role"], "user")
            self.assertEqual(users_mod.get_current_admins()[0]["email"], "admin2@test.io")

            # Promoting user3 -> admin must demote admin2 -> user
            promoted = users_mod.set_user_role("user3@test.io", "admin")
            self.assertEqual(promoted["role"], "admin")
            admins = users_mod.get_current_admins()
            self.assertEqual(len(admins), 1)
            self.assertEqual(admins[0]["email"], "user3@test.io")
            self.assertEqual(users_mod.get_user_by_email("admin2@test.io")["role"], "user")


class TestDynamicTemplatesAndRBAC(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        cls.admin_user = {
            "id": "mock_sole_admin_900",
            "email": "sole_admin@retrio.io",
            "role": "admin",
            "is_active": True,
        }
        cls.regular_user_a = {
            "id": "mock_regular_user_a_901",
            "email": "user_a@retrio.io",
            "role": "user",
            "is_active": True,
        }
        cls.regular_user_b = {
            "id": "mock_regular_user_b_902",
            "email": "user_b@retrio.io",
            "role": "user",
            "is_active": True,
        }
        cls.current_actor = cls.regular_user_a
        app.dependency_overrides[get_current_user] = lambda: cls.current_actor
        app.dependency_overrides[get_current_active_user] = lambda: cls.current_actor

        from db.session import is_db_connected, get_db_session
        from db.models import User
        if is_db_connected():
            try:
                with get_db_session() as s:
                    for u in (cls.admin_user, cls.regular_user_a, cls.regular_user_b):
                        if not s.query(User).filter(User.id == u["id"]).first():
                            s.add(User(
                                id=u["id"],
                                email=u["email"],
                                hashed_password="mock_hashed_password",
                                full_name=u["email"].split("@")[0],
                                role=u["role"],
                                is_active=True,
                            ))
                    s.commit()
            except Exception:
                pass

    @classmethod
    def tearDownClass(cls):
        app.dependency_overrides.clear()
        from db.session import is_db_connected, get_db_session
        from db.models import User
        if is_db_connected():
            try:
                with get_db_session() as s:
                    s.query(User).filter(
                        User.id.in_([
                            cls.admin_user["id"],
                            cls.regular_user_a["id"],
                            cls.regular_user_b["id"],
                        ])
                    ).delete(synchronize_session=False)
                    s.commit()
            except Exception:
                pass

    def test_non_admin_cannot_create_master_template(self):
        self.__class__.current_actor = self.regular_user_a
        res = self.client.post(
            "/api/v1/projects",
            json={
                "name": "Unauthorized Master",
                "template_type": "hr_secret",
                "is_master_template": True,
            },
        )
        self.assertEqual(res.status_code, 403)

    def test_admin_dynamic_template_creation_and_tenant_isolation(self):
        created_ids = []
        try:
            # 1. Admin creates a brand new custom template
            self.__class__.current_actor = self.admin_user
            res_master = self.client.post(
                "/api/v1/projects",
                json={
                    "name": "HR Policies Master",
                    "description": "Shared HR handbook",
                    "template_type": "hr_test_template",
                    "is_master_template": True,
                },
            )
            self.assertEqual(res_master.status_code, 201)
            master_proj = res_master.json()
            created_ids.append((master_proj["id"], self.admin_user["id"]))

            # 2. Templates endpoint lists the new template dynamically
            res_tpl = self.client.get("/api/v1/projects/templates")
            self.assertEqual(res_tpl.status_code, 200)
            tpl_types = [t["template_type"] for t in res_tpl.json()]
            self.assertIn("hr_test_template", tpl_types)

            # 3. User A & User B both create projects using 'hr_test_template'
            self.__class__.current_actor = self.regular_user_a
            res_a = self.client.post(
                "/api/v1/projects",
                json={"name": "User A HR", "template_type": "hr_test_template", "is_master_template": False},
            )
            self.assertEqual(res_a.status_code, 201)
            proj_a_id = res_a.json()["id"]
            created_ids.append((proj_a_id, self.regular_user_a["id"]))

            self.__class__.current_actor = self.regular_user_b
            res_b = self.client.post(
                "/api/v1/projects",
                json={"name": "User B HR", "template_type": "hr_test_template", "is_master_template": False},
            )
            self.assertEqual(res_b.status_code, 201)
            proj_b_id = res_b.json()["id"]
            created_ids.append((proj_b_id, self.regular_user_b["id"]))

            # 4. Target retrieval IDs for User A must include ONLY proj_a_id + master_proj, NEVER proj_b_id
            targets_a = get_target_project_ids(proj_a_id)
            self.assertIn(proj_a_id, targets_a)
            self.assertIn(master_proj["id"], targets_a)
            self.assertNotIn(proj_b_id, targets_a)
        finally:
            for pid, oid in created_ids:
                delete_project(pid, owner_id=oid, is_admin=(oid == self.admin_user["id"]))

    def test_new_admin_can_view_and_delete_master_template_docs(self):
        """
        Verifies that when a Master Template exists (owned by a previous admin or regular user ID):
        - The current admin can list, open, and delete documents inside it.
        - Demoted regular users cannot see or delete documents inside it.
        - transfer_master_templates_to_admin moves ownership to the new sole admin.
        """
        created_ids = []
        try:
            # 1. Create a Master Template originally owned by regular_user_a (simulating a demoted prior admin)
            master = create_project(
                name="Inherited Compliance Master",
                description="Shared docs from prior admin",
                owner_id=self.regular_user_a["id"],
                template_type="inherited_comp_tpl",
                is_master_template=True,
            )
            master_id = master["id"]
            created_ids.append(master_id)

            # Put a sample document file inside the master template docs dir
            docs_dir = get_project_docs_dir(master_id)
            sample_doc = docs_dir / "old_policy.txt"
            sample_doc.write_text("Old policy text to be deleted by new admin.", encoding="utf-8")

            # 2. Demoted user (regular_user_a, role='user') must NOT see or delete docs in the master template
            self.__class__.current_actor = self.regular_user_a
            res_list_user = self.client.get("/api/v1/projects")
            self.assertEqual(res_list_user.status_code, 200)
            self.assertNotIn(master_id, [p["id"] for p in res_list_user.json()])

            res_del_user = self.client.delete(f"/api/v1/projects/{master_id}/documents/old_policy.txt")
            self.assertEqual(res_del_user.status_code, 404)
            self.assertTrue(sample_doc.exists())

            # 3. Current admin (admin_user, role='admin') CAN see the master template, list its docs, and delete any doc
            self.__class__.current_actor = self.admin_user
            res_list_admin = self.client.get("/api/v1/projects")
            self.assertEqual(res_list_admin.status_code, 200)
            self.assertIn(master_id, [p["id"] for p in res_list_admin.json()])

            res_docs = self.client.get(f"/api/v1/projects/{master_id}/documents")
            self.assertEqual(res_docs.status_code, 200)
            self.assertIn("old_policy.txt", [d["filename"] for d in res_docs.json()])

            res_del_admin = self.client.delete(f"/api/v1/projects/{master_id}/documents/old_policy.txt")
            self.assertEqual(res_del_admin.status_code, 200)
            self.assertFalse(sample_doc.exists())
        finally:
            for pid in created_ids:
                delete_project(pid, owner_id=self.admin_user["id"], is_admin=True)

    def test_transfer_master_templates_on_isolated_disk(self):
        """Verifies transfer_master_templates_to_admin updates owner_id on isolated project.json files."""
        import core.projects as proj_mod
        tmp_projects_dir = Path(tempfile.mkdtemp())
        try:
            with patch.object(proj_mod, "PROJECTS_DIR", tmp_projects_dir), \
                 patch.object(proj_mod, "is_db_connected", return_value=False):
                m_proj = proj_mod.create_project(
                    name="Isolated Master",
                    owner_id="old_admin_id",
                    template_type="isolated_tpl",
                    is_master_template=True,
                )
                u_proj = proj_mod.create_project(
                    name="Old Admin Personal",
                    owner_id="old_admin_id",
                    template_type="default",
                    is_master_template=False,
                )

                count = proj_mod.transfer_master_templates_to_admin("new_admin_id")
                self.assertEqual(count, 1)
                self.assertEqual(proj_mod.get_project(m_proj["id"])["owner_id"], "new_admin_id")
                # Regular personal project stays with old_admin_id
                self.assertEqual(proj_mod.get_project(u_proj["id"])["owner_id"], "old_admin_id")
        finally:
            shutil.rmtree(tmp_projects_dir, ignore_errors=True)

    def test_no_hardcoded_admin_email(self):
        root = Path(__file__).resolve().parent.parent
        for rel in ("app.py", "core/projects.py", "core/users.py", "api/routers/projects.py"):
            content = (root / rel).read_text(encoding="utf-8")
            self.assertNotIn("adminzestminds@gmail.com", content)


if __name__ == "__main__":
    unittest.main()
