import shutil
import uuid
from pathlib import Path
from fastapi import APIRouter, HTTPException, UploadFile, File, Path as FPath, Request, Depends, status, BackgroundTasks
from typing import Dict, Any, List

from core.projects import get_project
from core.pipeline import (
    get_project_docs_dir,
    run_ingestion_pipeline,
    run_batch_ingestion,
    load_document_pipeline_data,
    load_document_checkpoint,
    delete_source_document,
    update_document_status_in_db,
    sha256_file,
)
from api.schemas import (
    DocumentUploadAsyncResponse,
    DocumentStatusResponse,
    BatchDocumentUploadResponse,
    BatchDocumentItemResponse,
)
from core.limiter import limiter
from api.deps import get_current_active_user
from core.config import MAX_UPLOAD_SIZE_BYTES, MAX_UPLOAD_SIZE_MB

router = APIRouter(prefix="/api/v1/projects/{project_id}/documents", tags=["Knowledge Base & Ingestion"])

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".csv", ".txt", ".md"}


def validate_file_content_signature(sample: bytes, ext: str) -> None:
    """
    Validates file content by inspecting its magic byte signature.
    Prevents file type spoofing (e.g. executable or script masked with a .pdf or .csv extension).
    """
    if not sample:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty (0 bytes).",
        )

    if ext == ".pdf":
        if not sample.startswith(b"%PDF-"):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="File content signature mismatch: claimed .pdf file does not start with valid %PDF- header.",
            )
    elif ext == ".docx":
        if not sample.startswith(b"PK\x03\x04"):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="File content signature mismatch: claimed .docx file does not start with valid OpenXML/ZIP header.",
            )
    elif ext in {".txt", ".md", ".csv"}:
        # Reject executable binaries disguised as text
        if sample.startswith((b"MZ", b"\x7fELF", b"\xca\xfe\xba\xbe", b"\xfe\xed\xfa\xce", b"\xfe\xed\xfa\xcf")):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Security violation: binary executable signature detected in claimed text file ({ext}).",
            )
        try:
            sample.decode("utf-8")
        except UnicodeDecodeError:
            try:
                sample.decode("latin-1")
            except Exception:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"File content signature mismatch: {ext} file contains non-text or corrupted byte sequences.",
                )


@router.get("", summary="List all source documents in a project (ownership verified)")
@limiter.limit("60/minute")
def list_project_documents(
    request: Request,
    project_id: str = FPath(..., description="Project workspace ID"),
    current_user: Dict[str, Any] = Depends(get_current_active_user),
):
    project = get_project(project_id, owner_id=current_user["id"], is_admin=(current_user.get("role") == "admin"))
    if not project:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Project with ID '{project_id}' not found.",
        )

    docs_dir = get_project_docs_dir(project_id)
    files = []
    if docs_dir.exists():
        for f in docs_dir.iterdir():
            if f.is_file() and not f.name.endswith(".pipeline.json") and not f.name.endswith(".checkpoint.json"):
                size_mb = round(f.stat().st_size / (1024 * 1024), 2)
                files.append({
                    "filename": f.name,
                    "size_mb": size_mb,
                    "extension": f.suffix.lower(),
                    "has_pipeline_data": (docs_dir / f"{f.name}.pipeline.json").exists(),
                })
    return files


@router.post(
    "",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=DocumentUploadAsyncResponse,
    summary="Upload and ingest a document asynchronously in background (ownership verified)",
)
@limiter.limit("15/minute")
async def upload_document(
    request: Request,
    background_tasks: BackgroundTasks,
    project_id: str = FPath(..., description="Project workspace ID"),
    file: UploadFile = File(..., description="Document file (.pdf, .docx, .csv, .txt, .md)"),
    current_user: Dict[str, Any] = Depends(get_current_active_user),
):
    project = get_project(project_id, owner_id=current_user["id"], is_admin=(current_user.get("role") == "admin"))
    if not project:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Project with ID '{project_id}' not found.",
        )

    safe_filename = Path(file.filename).name
    stem = Path(safe_filename).stem
    ext = Path(safe_filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file format '{ext}'. Allowed: {list(ALLOWED_EXTENSIONS)}",
        )

    # 1. Early Content-Length header check to reject oversized uploads immediately
    content_length = request.headers.get("content-length")
    if content_length:
        try:
            if int(content_length) > MAX_UPLOAD_SIZE_BYTES:
                raise HTTPException(
                    status_code=413,
                    detail=f"File exceeds maximum allowed upload size of {MAX_UPLOAD_SIZE_MB}MB.",
                )
        except ValueError:
            pass

    docs_dir = get_project_docs_dir(project_id)
    docs_dir.mkdir(parents=True, exist_ok=True)

    # 2. Prevent same-name overwrites on disk by storing under a generated unique ID
    storage_id = uuid.uuid4().hex[:12]
    stored_filename = f"{storage_id}_{safe_filename}"
    dest_path = docs_dir / stored_filename

    # 3. Stream uploaded file in chunks, validate magic bytes on first chunk, and enforce max size
    chunk_size = 1024 * 1024  # 1MB chunk stream
    total_bytes = 0
    try:
        with open(dest_path, "wb") as buffer:
            while True:
                chunk = await file.read(chunk_size)
                if not chunk:
                    break
                # Validate real file content signature on first chunk
                if total_bytes == 0:
                    validate_file_content_signature(chunk[:4096], ext)

                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_SIZE_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File exceeds maximum allowed upload size of {MAX_UPLOAD_SIZE_MB}MB.",
                    )
                buffer.write(chunk)
    except HTTPException:
        if dest_path.exists():
            dest_path.unlink()
        raise
    except Exception as e:
        if dest_path.exists():
            dest_path.unlink()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to save uploaded file safely: {str(e)}",
        )

    file_hash = sha256_file(dest_path)

    # Register initial "processing" record in PostgreSQL
    doc_id = update_document_status_in_db(
        project_id=project_id,
        filename=safe_filename,
        file_path=dest_path,
        document_hash=file_hash,
        status="processing",
        user_id=current_user["id"],
    )

    # Enqueue background ingestion worker
    background_tasks.add_task(
        run_ingestion_pipeline,
        project_id=project_id,
        file_path=dest_path,
        restart=True,
        user_id=current_user["id"],
    )

    return DocumentUploadAsyncResponse(
        message=f"Document '{safe_filename}' uploaded successfully. Ingestion running in background.",
        filename=safe_filename,
        project_id=project_id,
        status="processing",
        document_id=doc_id,
    )


@router.post(
    "/batch",
    response_model=BatchDocumentUploadResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Upload and ingest multiple documents in batch (ownership verified)",
)
@limiter.limit("10/minute")
async def upload_documents_batch(
    request: Request,
    background_tasks: BackgroundTasks,
    project_id: str = FPath(..., description="Project workspace ID"),
    files: List[UploadFile] = File(..., description="List of document files (.pdf, .docx, .csv, .txt, .md)"),
    current_user: Dict[str, Any] = Depends(get_current_active_user),
):
    project = get_project(project_id, owner_id=current_user["id"], is_admin=(current_user.get("role") == "admin"))
    if not project:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Project with ID '{project_id}' not found.",
        )

    if not files:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No files provided in batch upload request.",
        )

    if len(files) > 50:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Batch limit exceeded. Maximum 50 files allowed per batch upload.",
        )

    docs_dir = get_project_docs_dir(project_id)
    docs_dir.mkdir(parents=True, exist_ok=True)

    items: List[BatchDocumentItemResponse] = []
    valid_paths: List[Path] = []

    for file_obj in files:
        safe_filename = Path(file_obj.filename).name
        ext = Path(safe_filename).suffix.lower()

        if ext not in ALLOWED_EXTENSIONS:
            items.append(BatchDocumentItemResponse(
                filename=safe_filename,
                status="rejected",
                error=f"Unsupported file format '{ext}'. Allowed: {list(ALLOWED_EXTENSIONS)}",
            ))
            continue

        storage_id = uuid.uuid4().hex[:12]
        stored_filename = f"{storage_id}_{safe_filename}"
        dest_path = docs_dir / stored_filename

        chunk_size = 1024 * 1024  # 1MB
        total_bytes = 0
        file_valid = True
        err_msg = None

        try:
            with open(dest_path, "wb") as buffer:
                while True:
                    chunk = await file_obj.read(chunk_size)
                    if not chunk:
                        break
                    if total_bytes == 0:
                        validate_file_content_signature(chunk[:4096], ext)
                    total_bytes += len(chunk)
                    if total_bytes > MAX_UPLOAD_SIZE_BYTES:
                        file_valid = False
                        err_msg = f"File exceeds maximum allowed upload size of {MAX_UPLOAD_SIZE_MB}MB."
                        break
                    buffer.write(chunk)
        except HTTPException as he:
            file_valid = False
            err_msg = he.detail
        except Exception as e:
            file_valid = False
            err_msg = str(e)

        if not file_valid:
            if dest_path.exists():
                dest_path.unlink()
            items.append(BatchDocumentItemResponse(
                filename=safe_filename,
                status="rejected",
                error=err_msg,
            ))
            continue

        file_hash = sha256_file(dest_path)
        doc_id = update_document_status_in_db(
            project_id=project_id,
            filename=safe_filename,
            file_path=dest_path,
            document_hash=file_hash,
            status="processing",
            user_id=current_user["id"],
        )

        valid_paths.append(dest_path)
        items.append(BatchDocumentItemResponse(
            filename=safe_filename,
            status="accepted",
            document_id=doc_id,
        ))

    # If at least one file was accepted, enqueue background batch ingestion worker
    if valid_paths:
        background_tasks.add_task(
            run_batch_ingestion,
            project_id=project_id,
            file_paths=valid_paths,
            max_workers=2,
            restart=True,
            user_id=current_user["id"],
        )

    accepted_count = sum(1 for item in items if item.status == "accepted")
    rejected_count = sum(1 for item in items if item.status == "rejected")

    return BatchDocumentUploadResponse(
        message=f"Batch processed: {accepted_count} accepted, {rejected_count} rejected.",
        project_id=project_id,
        total_files=len(files),
        accepted_files=accepted_count,
        rejected_files=rejected_count,
        files=items,
    )


@router.get(
    "/{filename}/status",
    response_model=DocumentStatusResponse,
    summary="Retrieve background ingestion status for a document (ownership verified)",
)
@limiter.limit("60/minute")
def get_document_status(
    request: Request,
    project_id: str = FPath(..., description="Project workspace ID"),
    filename: str = FPath(..., description="Filename including extension"),
    current_user: Dict[str, Any] = Depends(get_current_active_user),
):
    project = get_project(project_id, owner_id=current_user["id"], is_admin=(current_user.get("role") == "admin"))
    if not project:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Project with ID '{project_id}' not found.",
        )

    safe_filename = Path(filename).name

    # 1. Check PostgreSQL Document and PipelineRun
    try:
        from db.session import is_db_connected, get_db_session
        from db.models import Document, PipelineRun
        if is_db_connected():
            with get_db_session() as s:
                doc = s.query(Document).filter(
                    Document.project_id == project_id,
                    Document.filename == safe_filename
                ).first()
                if doc:
                    run = s.query(PipelineRun).filter(
                        PipelineRun.document_id == doc.id
                    ).order_by(PipelineRun.started_at.desc()).first()
                    return DocumentStatusResponse(
                        filename=safe_filename,
                        project_id=project_id,
                        status=doc.ingestion_status or (run.status if run else "unknown"),
                        total_chunks=run.total_chunks if run else (len(doc.chunks) if doc.chunks else 0),
                        duration_seconds=run.duration_seconds if run else 0.0,
                        error_message=run.error_message if run else None,
                        started_at=run.started_at.strftime("%Y-%m-%d %H:%M:%S") if (run and run.started_at) else None,
                        finished_at=run.finished_at.strftime("%Y-%m-%d %H:%M:%S") if (run and run.finished_at) else None,
                        stages=[stg.to_dict() for stg in run.stages] if (run and run.stages) else [],
                    )
    except Exception:
        pass

    # 2. Check disk checkpoint fallback
    chk = load_document_checkpoint(project_id, safe_filename)
    if chk:
        return DocumentStatusResponse(
            filename=safe_filename,
            project_id=project_id,
            status="processing",
            total_chunks=0,
            error_message=None,
        )

    # 3. Check disk pipeline data fallback
    pipeline_data = load_document_pipeline_data(project_id, safe_filename)
    if pipeline_data:
        return DocumentStatusResponse(
            filename=safe_filename,
            project_id=project_id,
            status="completed",
            total_chunks=pipeline_data.get("stages", {}).get("chunking", {}).get("stats", {}).get("total_chunks", 0),
        )

    raise HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail=f"No document or ingestion record found for '{safe_filename}'.",
    )


@router.get("/{filename}/pipeline", summary="Retrieve 5-stage pipeline telemetry for a document (ownership verified)")
@limiter.limit("60/minute")
def get_pipeline_telemetry(
    request: Request,
    project_id: str = FPath(..., description="Project workspace ID"),
    filename: str = FPath(..., description="Filename including extension"),
    current_user: Dict[str, Any] = Depends(get_current_active_user),
):
    project = get_project(project_id, owner_id=current_user["id"], is_admin=(current_user.get("role") == "admin"))
    if not project:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Project with ID '{project_id}' not found.",
        )

    safe_filename = Path(filename).name
    data = load_document_pipeline_data(project_id, safe_filename)
    if not data:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No pipeline data found for '{safe_filename}'.",
        )
    return data


@router.delete("/{filename}", summary="Delete document and remove its embeddings from PostgreSQL (ownership verified)")
@limiter.limit("15/minute")
def delete_document(
    request: Request,
    project_id: str = FPath(..., description="Project workspace ID"),
    filename: str = FPath(..., description="Filename including extension"),
    current_user: Dict[str, Any] = Depends(get_current_active_user),
):
    project = get_project(project_id, owner_id=current_user["id"], is_admin=(current_user.get("role") == "admin"))
    if not project:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Project with ID '{project_id}' not found.",
        )

    safe_filename = Path(filename).name
    success = delete_source_document(project_id, safe_filename)
    return {"message": f"Document '{safe_filename}' and associated vectors deleted successfully."}
