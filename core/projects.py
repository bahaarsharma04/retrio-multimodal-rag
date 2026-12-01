import json
import re
import uuid
import time
import shutil
from pathlib import Path
from typing import List, Dict, Any, Optional

from core.config import PROJECTS_DIR
from core.logger import app_logger
from db.session import is_db_connected, get_db_session
from db.models import Project


def get_project_file_path(project_id: str) -> Path:
    return PROJECTS_DIR / project_id / "project.json"


def _attach_owner_info(projects: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Enriches project dictionaries with owner_email for administrative transparency."""
    from core.users import get_user_by_id
    user_cache: Dict[str, Optional[str]] = {}
    for p in projects:
        oid = p.get("owner_id")
        if oid and "owner_email" not in p:
            if oid not in user_cache:
                u = get_user_by_id(oid)
                user_cache[oid] = u.get("email") if u else None
            p["owner_email"] = user_cache[oid]
        elif "owner_email" not in p:
            p["owner_email"] = None
    return projects


def list_projects(owner_id: Optional[str] = None, is_admin: bool = False) -> List[Dict[str, Any]]:
    """
    Returns a list of existing projects.
    - Regular users (`is_admin=False`) see only their own non-master projects.
    - The sole admin (`is_admin=True`) sees both their own projects and all Master Template projects.
    """
    if is_db_connected():
        try:
            with get_db_session() as session:
                query = session.query(Project)
                if owner_id:
                    if is_admin:
                        query = query.filter(
                            (Project.owner_id == owner_id) | (Project.is_master_template == True)
                        )
                    else:
                        query = query.filter(
                            Project.owner_id == owner_id,
                            Project.is_master_template == False,
                        )
                db_projects = query.order_by(Project.created_at.desc()).all()
                result = [p.to_dict() for p in db_projects]
                return _attach_owner_info(result)
        except Exception as e:
            app_logger.warning(f"Error querying projects from PostgreSQL: {e}")

    # Fallback to local disk storage
    projects = []
    if not PROJECTS_DIR.exists():
        return projects

    for pdir in PROJECTS_DIR.iterdir():
        if pdir.is_dir():
            pfile = pdir / "project.json"
            if pfile.exists():
                try:
                    with open(pfile, "r", encoding="utf-8") as f:
                        data = json.load(f)
                        is_master = bool(data.get("is_master_template"))
                        if owner_id:
                            if is_admin:
                                if data.get("owner_id") != owner_id and not is_master:
                                    continue
                            else:
                                if data.get("owner_id") != owner_id or is_master:
                                    continue
                        projects.append(data)
                except Exception:
                    pass

    projects.sort(key=lambda p: p.get("created_timestamp", 0.0), reverse=True)
    return _attach_owner_info(projects)


def normalize_template_slug(raw: str) -> str:
    """Normalizes a template name into a safe lowercase slug matching Project.template_type (max 50 chars)."""
    cleaned = re.sub(r"[^a-z0-9]+", "_", (raw or "").strip().lower()).strip("_")
    return (cleaned[:50].strip("_")) or "default"


def format_template_label(slug: str) -> str:
    """Converts a template_type slug into a clean human-readable label."""
    if not slug or slug == "default":
        return "Default (Blank)"
    if slug == "auditzo_compliance":
        return "Auditzo Compliance"
    return slug.replace("_", " ").replace("-", " ").title()


def create_project(
    name: str,
    description: str = "",
    owner_id: Optional[str] = None,
    template_type: str = "default",
    is_master_template: bool = False,
) -> Dict[str, Any]:
    """Creates a new project workspace directory and metadata record."""
    project_id = str(uuid.uuid4())
    pdir = PROJECTS_DIR / project_id
    pdir.mkdir(parents=True, exist_ok=True)
    (pdir / "documents").mkdir(exist_ok=True)

    normalized_template = normalize_template_slug(template_type)
    if is_master_template and normalized_template == "default":
        normalized_template = normalize_template_slug(name)
        if normalized_template == "default":
            normalized_template = f"template_{project_id[:8]}"

    project_data = {
        "id": project_id,
        "owner_id": owner_id,
        "name": name.strip(),
        "description": description.strip(),
        "template_type": normalized_template,
        "is_master_template": bool(is_master_template),
        "created_at": time.strftime("%d/%m/%Y"),
        "created_timestamp": time.time(),
    }

    # Save to local disk
    with open(pdir / "project.json", "w", encoding="utf-8") as f:
        json.dump(project_data, f, indent=2)

    # Save to PostgreSQL if connected
    if is_db_connected():
        try:
            with get_db_session() as session:
                new_project = Project(
                    id=project_id,
                    name=name.strip(),
                    description=description.strip(),
                    owner_id=owner_id,
                    template_type=normalized_template,
                    is_master_template=bool(is_master_template),
                )
                session.add(new_project)
                session.commit()
        except Exception as e:
            app_logger.warning(f"Failed to save project to PostgreSQL: {e}")

    app_logger.info(
        f"Project '{project_id}' (Name: '{name.strip()}', Owner: {owner_id}, "
        f"Template: {normalized_template}, Master: {bool(is_master_template)}) created successfully."
    )
    return project_data


def get_project(
    project_id: str,
    owner_id: Optional[str] = None,
    is_admin: bool = False,
) -> Optional[Dict[str, Any]]:
    """
    Fetches metadata for a single project by ID.
    Verifies ownership against owner_id (and grants access to master template projects only when is_admin=True).
    """
    if is_db_connected():
        try:
            with get_db_session() as session:
                query = session.query(Project).filter(Project.id == project_id)
                if owner_id:
                    if is_admin:
                        query = query.filter(
                            (Project.owner_id == owner_id) | (Project.is_master_template == True)
                        )
                    else:
                        query = query.filter(
                            Project.owner_id == owner_id,
                            Project.is_master_template == False,
                        )
                proj = query.first()
                if proj:
                    res = proj.to_dict()
                    return _attach_owner_info([res])[0]
                return None
        except Exception as e:
            app_logger.warning(f"Error querying project by ID from PostgreSQL: {e}")

    # Fallback to local disk
    pfile = get_project_file_path(project_id)
    if pfile.exists():
        try:
            with open(pfile, "r", encoding="utf-8") as f:
                data = json.load(f)
                is_master = bool(data.get("is_master_template"))
                if owner_id:
                    if is_admin:
                        if data.get("owner_id") != owner_id and not is_master:
                            return None
                    else:
                        if data.get("owner_id") != owner_id or is_master:
                            return None
                return _attach_owner_info([data])[0]
        except Exception:
            return None
    return None


def delete_project(
    project_id: str,
    owner_id: Optional[str] = None,
    is_admin: bool = False,
) -> bool:
    """
    Completely deletes a project workspace and all associated resources.
    Verifies ownership (or admin status for master templates) before deletion.
    """
    pdir = PROJECTS_DIR / project_id
    project_meta = get_project(project_id, owner_id=owner_id, is_admin=is_admin)
    if not project_meta:
        return False

    project_name = project_meta.get("name", "Unknown")

    # 1. Delete PostgreSQL records if DB is connected (cascades to documents, chunks, conversations)
    if is_db_connected():
        try:
            with get_db_session() as session:
                session.query(Project).filter(Project.id == project_id).delete(synchronize_session=False)
                session.commit()
        except Exception as e:
            app_logger.warning(f"Failed to delete PostgreSQL records for project {project_id}: {e}")

    # 2. Clean up files on disk
    if pdir.exists():
        pfile = pdir / "project.json"
        if pfile.exists():
            try:
                pfile.unlink()
            except Exception as e:
                app_logger.warning(f"Failed to remove project.json for {project_id}: {e}")

        docs_dir = pdir / "documents"
        if docs_dir.exists():
            shutil.rmtree(docs_dir, ignore_errors=True)

        chats_dir = pdir / "chats"
        if chats_dir.exists():
            shutil.rmtree(chats_dir, ignore_errors=True)

        shutil.rmtree(pdir, ignore_errors=True)

    app_logger.info(f"Project '{project_id}' (Name: '{project_name}') and all associated vectors, documents, and chat records deleted.")
    return True


def transfer_master_templates_to_admin(new_admin_id: str) -> int:
    """
    Transfers ownership of all Master Template projects (is_master_template == True)
    to the newly appointed sole admin so they can manage and delete template documents
    and demoted previous admins lose master template control.
    """
    if not new_admin_id:
        return 0

    transferred_ids = set()

    if is_db_connected():
        try:
            with get_db_session() as session:
                masters = session.query(Project).filter(Project.is_master_template == True).all()
                for m in masters:
                    if m.owner_id != new_admin_id:
                        m.owner_id = new_admin_id
                        transferred_ids.add(m.id)
                if transferred_ids:
                    session.commit()
                    app_logger.info(
                        f"Transferred {len(transferred_ids)} master template project(s) to sole admin {new_admin_id}."
                    )
        except Exception as e:
            app_logger.warning(f"Error transferring master templates in PostgreSQL: {e}")

    if PROJECTS_DIR.exists():
        for pdir in PROJECTS_DIR.iterdir():
            if pdir.is_dir():
                pfile = pdir / "project.json"
                if pfile.exists():
                    try:
                        with open(pfile, "r", encoding="utf-8") as f:
                            data = json.load(f)
                        if data.get("is_master_template") is True and data.get("owner_id") != new_admin_id:
                            data["owner_id"] = new_admin_id
                            with open(pfile, "w", encoding="utf-8") as f:
                                json.dump(data, f, indent=2)
                            transferred_ids.add(data.get("id") or pdir.name)
                    except Exception:
                        pass

    return len(transferred_ids)


def get_master_template_project_ids(template_type: Optional[str] = None) -> List[str]:
    """
    Returns IDs of admin-created master template projects (strictly where is_master_template == True).
    Optionally scoped to a specific template_type slug.
    """
    norm_type = normalize_template_slug(template_type) if template_type else None
    master_ids = set()

    if is_db_connected():
        try:
            with get_db_session() as session:
                query = session.query(Project).filter(Project.is_master_template == True)
                if norm_type:
                    query = query.filter(Project.template_type == norm_type)
                for p in query.all():
                    master_ids.add(p.id)
                return list(master_ids)
        except Exception as e:
            app_logger.warning(f"Error resolving master template project IDs from PostgreSQL: {e}")

    # Fallback to local disk storage (strictly requires is_master_template is True)
    if PROJECTS_DIR.exists():
        for pdir in PROJECTS_DIR.iterdir():
            if pdir.is_dir():
                pfile = pdir / "project.json"
                if pfile.exists():
                    try:
                        with open(pfile, "r", encoding="utf-8") as f:
                            d = json.load(f)
                            if d.get("is_master_template") is True:
                                if not norm_type or normalize_template_slug(d.get("template_type", "default")) == norm_type:
                                    if d.get("id"):
                                        master_ids.add(d["id"])
                    except Exception:
                        pass
    return list(master_ids)


def get_master_compliance_project_ids() -> List[str]:
    """Returns IDs of master template projects for the 'auditzo_compliance' template."""
    return get_master_template_project_ids(template_type="auditzo_compliance")


def get_master_compliance_project_id() -> Optional[str]:
    """Returns the primary master compliance project ID (preferably one with chunks)."""
    pids = get_master_compliance_project_ids()
    if not pids:
        return None
    if is_db_connected():
        try:
            with get_db_session() as session:
                from db.models import DocumentChunk
                for pid in pids:
                    count = session.query(DocumentChunk).filter(DocumentChunk.project_id == pid).count()
                    if count > 0:
                        return pid
        except Exception:
            pass
    return pids[0]


def list_available_templates() -> List[Dict[str, Any]]:
    """
    Lists all distinct reusable templates created by the administrator (is_master_template == True).
    Each entry aggregates master projects sharing a template_type along with document counts.
    """
    grouped: Dict[str, Dict[str, Any]] = {}

    if is_db_connected():
        try:
            with get_db_session() as session:
                from db.models import Document
                masters = (
                    session.query(Project)
                    .filter(Project.is_master_template == True)
                    .order_by(Project.created_at.asc())
                    .all()
                )
                for p in masters:
                    t_slug = normalize_template_slug(p.template_type or p.name)
                    if t_slug == "default":
                        continue
                    doc_cnt = session.query(Document).filter(Document.project_id == p.id).count()
                    entry = grouped.setdefault(t_slug, {
                        "template_type": t_slug,
                        "label": format_template_label(t_slug),
                        "master_project_ids": [],
                        "master_project_names": [],
                        "doc_count": 0,
                    })
                    entry["master_project_ids"].append(p.id)
                    entry["master_project_names"].append(p.name)
                    entry["doc_count"] += doc_cnt
                return sorted(grouped.values(), key=lambda x: x["label"].lower())
        except Exception as e:
            app_logger.warning(f"Error listing available templates from PostgreSQL: {e}")

    # Local disk fallback
    if PROJECTS_DIR.exists():
        for pdir in PROJECTS_DIR.iterdir():
            if pdir.is_dir():
                pfile = pdir / "project.json"
                if pfile.exists():
                    try:
                        with open(pfile, "r", encoding="utf-8") as f:
                            d = json.load(f)
                        if d.get("is_master_template") is not True:
                            continue
                        t_slug = normalize_template_slug(d.get("template_type") or d.get("name", ""))
                        if t_slug == "default":
                            continue
                        docs_dir = pdir / "documents"
                        doc_cnt = 0
                        if docs_dir.exists():
                            doc_cnt = sum(
                                1 for df in docs_dir.iterdir()
                                if df.is_file() and not df.name.endswith(".json")
                            )
                        entry = grouped.setdefault(t_slug, {
                            "template_type": t_slug,
                            "label": format_template_label(t_slug),
                            "master_project_ids": [],
                            "master_project_names": [],
                            "doc_count": 0,
                        })
                        entry["master_project_ids"].append(d.get("id"))
                        entry["master_project_names"].append(d.get("name", t_slug))
                        entry["doc_count"] += doc_cnt
                    except Exception:
                        pass

    return sorted(grouped.values(), key=lambda x: x["label"].lower())


def get_linked_master_documents(project_id: str) -> List[Dict[str, Any]]:
    """
    Returns read-only document metadata from master template project(s) linked to project_id's template_type.
    Returns [] for 'default' projects or master template projects themselves.
    """
    proj = get_project(project_id)
    if not proj or proj.get("is_master_template"):
        return []

    t_slug = normalize_template_slug(proj.get("template_type", "default"))
    if t_slug == "default":
        return []

    master_ids = [mid for mid in get_master_template_project_ids(t_slug) if mid != project_id]
    if not master_ids:
        return []

    linked_docs: List[Dict[str, Any]] = []
    if is_db_connected():
        try:
            with get_db_session() as session:
                from db.models import Document
                rows = (
                    session.query(Document, Project.name)
                    .join(Project, Document.project_id == Project.id)
                    .filter(Document.project_id.in_(master_ids))
                    .order_by(Document.filename.asc())
                    .all()
                )
                for doc, pname in rows:
                    linked_docs.append({
                        "filename": doc.filename,
                        "project_id": doc.project_id,
                        "project_name": pname,
                    })
                return linked_docs
        except Exception as e:
            app_logger.warning(f"Error querying linked master documents from PostgreSQL: {e}")

    # Disk fallback
    for mid in master_ids:
        m_docs_dir = PROJECTS_DIR / mid / "documents"
        if m_docs_dir.exists():
            for mf in sorted(m_docs_dir.iterdir(), key=lambda x: x.name.lower()):
                if mf.is_file() and not mf.name.endswith(".json"):
                    linked_docs.append({
                        "filename": mf.name,
                        "project_id": mid,
                        "project_name": mid,
                    })
    return linked_docs


def get_target_project_ids(active_project_id: str) -> List[str]:
    """
    Returns the list of project IDs to search for retrieval.
    Includes active_project_id plus any master template projects matching its template_type
    (when template_type != 'default').
    """
    target_ids = [active_project_id]
    proj = get_project(active_project_id)
    if proj:
        t_slug = normalize_template_slug(proj.get("template_type", "default"))
        if t_slug != "default":
            masters = get_master_template_project_ids(template_type=t_slug)
            for mid in masters:
                if mid and mid not in target_ids:
                    target_ids.append(mid)
    return target_ids
