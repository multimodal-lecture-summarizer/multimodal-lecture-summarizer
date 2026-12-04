import uuid
from typing import List
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from app.core.database import get_db
from app.core.exceptions import NotFoundException, ForbiddenException, ValidationException
from app.middleware.case_converter import CamelCaseAPIRoute
from app.schemas import BaseDTO, JobDTO, create_pagination_metadata
from app.api.deps import get_current_active_user, check_admin
from app.models.user import User
from app.models.job import Job
from app.models.video import Video

router = APIRouter(route_class=CamelCaseAPIRoute)


def _apply_job_runtime_meta(job: Job, meta: dict, *, default_stage: str, default_progress: int) -> None:
    job.stage = meta.get("stage", default_stage)
    job.progress = meta.get("progress", default_progress)
    if "logs" in meta and isinstance(meta["logs"], list):
        job.logs = meta["logs"]


def _finished_meta(payload, *, default_stage: str) -> dict:
    """Stage, progress and logs of a finished job, kept in the DB in place of its Celery result."""
    meta = payload if isinstance(payload, dict) else {}
    logs = meta.get("logs")
    return {
        "stage": meta.get("stage", default_stage),
        "progress": meta.get("progress", 100),
        "logs": logs if isinstance(logs, list) else [],
    }


def _forget_result(async_res) -> None:
    """Delete a stored Celery result from Redis once the backend has saved it (results can be ~100s of KB)."""
    try:
        async_res.forget()
    except Exception as exc:
        import logging
        logging.getLogger(__name__).warning(f"Could not delete Celery result {async_res.id}: {exc}")


def sync_job_status(job: Job, db: Session):
    from app.core.constants import JobStatus, VideoStatus
    from app.models.video import Video
    import datetime as dt
    
    # Initialize default attributes
    job.logs = getattr(job, "logs", None) or []
    if job.status == JobStatus.COMPLETED:
        job.progress = 100
        job.stage = "completed"
    elif job.status == JobStatus.FAILED:
        job.progress = 100
        job.stage = "failed"
    else:
        job.progress = 0
        job.stage = "queued"

    try:
        from app.core.celery_app import celery_app
        from celery.result import AsyncResult
        
        async_res = AsyncResult(str(job.job_id), app=celery_app)

        if job.status not in [JobStatus.PENDING, JobStatus.RUNNING]:
            meta = getattr(job, "runtime_meta_json", None)
            if meta is None:
                # Finished before its stage and logs were kept in the DB: read Redis once, then
                # store them and drop the Celery result.
                runtime_payload = async_res.result if async_res.state == "SUCCESS" else async_res.info
                meta = _finished_meta(runtime_payload, default_stage=job.stage)
                if db is not None:
                    job.runtime_meta_json = meta
                    db.commit()
                    _forget_result(async_res)
            _apply_job_runtime_meta(job, meta, default_stage=job.stage, default_progress=job.progress)
            return

        if async_res.state == "PROGRESS":
            meta = async_res.info or {}
            _apply_job_runtime_meta(
                job,
                meta,
                default_stage="processing",
                default_progress=0,
            )
        elif async_res.state == "SUCCESS":
            job.stage = "completed"
            job.progress = 100
            result = async_res.result
            if not result:
                return
            if isinstance(result, dict):
                _apply_job_runtime_meta(
                    job,
                    result,
                    default_stage="completed",
                    default_progress=100,
                )
                
            # Update video
            video = db.query(Video).filter(Video.video_id == job.video_id).first()
            if video:
                video.status = VideoStatus.DONE
                if "duration" in result:
                    video.duration = result["duration"]
                if "video_title" in result:
                    video.title = result["video_title"]
                if "video_file_path" in result and result["video_file_path"]:
                    video.file_path = result["video_file_path"]
            
            # Save Summary
            from app.models.summary import Summary
            from datetime import datetime
            existing_summary = db.query(Summary).filter(Summary.video_id == job.video_id).first()
            import json
            transcript_content = result.get("transcript_text", "")
            if "transcript_segments" in result and result["transcript_segments"]:
                transcript_content = json.dumps(result["transcript_segments"])

            summary_len = result.get("summary_length", "medium") or "medium"
            variants = result.get("summary_variants") or {}
            active_summary_text = result.get("summary", "")
            if not variants and active_summary_text:
                w_cnt = result.get("word_count") or len(active_summary_text.split())
                r_sec = result.get("reading_time_sec") or max(1, w_cnt // 3)
                variants = {
                    summary_len: {
                        "summary_text": active_summary_text,
                        "key_takeaways_json": result.get("key_takeaways", []),
                        "word_count": w_cnt,
                        "reading_time_sec": r_sec,
                        "model_used": result.get("model_used", "Groq Llama 3.1 8B"),
                        "generated_at": datetime.utcnow().isoformat(),
                    }
                }

            if not existing_summary:
                summary = Summary(
                    video_id=job.video_id,
                    summary_text=active_summary_text,
                    summary_length=summary_len,
                    summary_variants_json=variants,
                    chapters_json=result.get("chapters", []),
                    keyframes_json=result.get("keyframes", []),
                    key_takeaways_json=result.get("key_takeaways", []),
                    objects_summary_json=result.get("video_objects_summary"),
                    transcript_text=transcript_content,
                    model_used=result.get("model_used", "Groq Llama 3.1 8B"),
                    processing_time=result.get("processing_time", 0.0)
                )
                db.add(summary)
            else:
                if active_summary_text:
                    existing_summary.summary_text = active_summary_text
                existing_summary.summary_length = summary_len
                current_cache = dict(existing_summary.summary_variants_json or {})
                current_cache.update(variants)
                existing_summary.summary_variants_json = current_cache
                if result.get("chapters"):
                    existing_summary.chapters_json = result["chapters"]
                if result.get("keyframes"):
                    existing_summary.keyframes_json = result["keyframes"]
                if result.get("key_takeaways") is not None:
                    existing_summary.key_takeaways_json = result["key_takeaways"]
                if "video_objects_summary" in result:
                    existing_summary.objects_summary_json = result.get("video_objects_summary")
                if transcript_content:
                    existing_summary.transcript_text = transcript_content
                if result.get("model_used"):
                    existing_summary.model_used = result["model_used"]
                if result.get("processing_time"):
                    existing_summary.processing_time = result["processing_time"]
                
            # Save VideoScenes
            from app.models.video import VideoScene
            db.query(VideoScene).filter(VideoScene.video_id == job.video_id).delete()
            
            for scene in result.get("scenes", []):
                db_scene = VideoScene(
                    video_id=job.video_id,
                    scene_index=scene["scene_index"],
                    start_seconds=scene["start_seconds"],
                    end_seconds=scene["end_seconds"],
                    start_timecode=scene["start_timecode"],
                    end_timecode=scene["end_timecode"],
                    start_frame=scene["start_frame"],
                    end_frame=scene["end_frame"],
                    keyframe_path=scene["keyframe_path"],
                    keyframe_url=scene["keyframe_url"],
                    caption=scene.get("caption", f"Phân cảnh {scene['scene_index']}"),
                    script=scene.get("script", ""),
                    detected_objects_json=scene.get("detected_objects"),
                    object_counts_json=scene.get("object_counts"),
                    ocr_text=scene.get("ocr_text"),
                    ocr_blocks_json=scene.get("ocr_blocks"),
                )
                db.add(db_scene)

            # Save or Update VideoMetadata if provided in Celery task result
            if "video_metadata" in result and result["video_metadata"] and result["video_metadata"].get("video"):
                from app.models.video import VideoMetadata
                v_meta = result["video_metadata"]
                v_stream = v_meta.get("video") or {}
                a_stream = v_meta.get("audio") or {}
                existing_meta = db.query(VideoMetadata).filter(VideoMetadata.video_id == job.video_id).first()
                if not existing_meta:
                    db_meta = VideoMetadata(
                        video_id=job.video_id,
                        video_codec=v_stream.get("codec_name"),
                        audio_codec=a_stream.get("codec_name") if a_stream else None,
                        fps=float(v_stream.get("fps") or 0.0),
                        frame_count=int(v_stream.get("frame_count") or 0),
                        width=int(v_stream.get("width") or 0),
                        height=int(v_stream.get("height") or 0),
                        bitrate=v_stream.get("bitrate"),
                        video_source="youtube" if (video and video.original_url) else "upload",
                        video_path=video.file_path if video and video.file_path else "",
                    )
                    db.add(db_meta)
                else:
                    if v_stream.get("codec_name"):
                        existing_meta.video_codec = v_stream.get("codec_name")
                    if a_stream and a_stream.get("codec_name"):
                        existing_meta.audio_codec = a_stream.get("codec_name")
                    if v_stream.get("fps"):
                        existing_meta.fps = float(v_stream.get("fps"))
                    if v_stream.get("width"):
                        existing_meta.width = int(v_stream.get("width"))
                    if v_stream.get("height"):
                        existing_meta.height = int(v_stream.get("height"))
                    if v_stream.get("bitrate"):
                        existing_meta.bitrate = v_stream.get("bitrate")
                    if v_stream.get("frame_count"):
                        existing_meta.frame_count = int(v_stream.get("frame_count"))
                
            # Trigger Background RAG Indexing
            from app.core.constants import RagStatus
            if video.rag_status == RagStatus.PENDING:
                # Atomic compare-and-set to ensure only one worker claims the transition
                updated_rows = db.query(Video).filter(
                    Video.video_id == job.video_id,
                    Video.rag_status == RagStatus.PENDING
                ).update({"rag_status": RagStatus.PROCESSING}, synchronize_session=False)
                
                db.commit()
                if updated_rows > 0:
                    try:
                        from app.core.celery_app import celery_app
                        from app.core.config import settings
                        from app.services.worker_routing import dispatch_rag_index
                        dispatch_rag_index(celery_app, str(job.video_id), settings.CPU_WORKER_ENABLED)
                    except Exception as e:
                        import logging
                        logging.getLogger(__name__).error(f"Failed to enqueue RAG task: {e}")
                        # Safe recovery strategy: set to FAILED so it can be retried later, instead of blindly resetting to PENDING
                        db.query(Video).filter(Video.video_id == job.video_id).update(
                            {"rag_status": RagStatus.FAILED}, synchronize_session=False
                        )
                        db.commit()
                    
            # Complete Job
            job.status = JobStatus.COMPLETED
            job.completed_at = dt.datetime.utcnow()
            job.runtime_meta_json = _finished_meta(result, default_stage="completed")
            db.commit()
            _forget_result(async_res)
            db.refresh(job)
            if isinstance(result, dict):
                _apply_job_runtime_meta(
                    job,
                    result,
                    default_stage="completed",
                    default_progress=100,
                )
            
        elif async_res.state == "FAILURE":
            failure_payload = async_res.info
            if isinstance(failure_payload, dict):
                _apply_job_runtime_meta(
                    job,
                    failure_payload,
                    default_stage="failed",
                    default_progress=100,
                )
            video = db.query(Video).filter(Video.video_id == job.video_id).first()
            if video:
                video.status = VideoStatus.FAILED
            job.status = JobStatus.FAILED
            job.completed_at = dt.datetime.utcnow()
            job.error_log = str(async_res.result)
            job.runtime_meta_json = _finished_meta(failure_payload, default_stage="failed")
            db.commit()
            _forget_result(async_res)
            db.refresh(job)
            
    except Exception as e:
        import logging
        logging.getLogger(__name__).warning(f"Error checking Celery task for job {job.job_id}: {e}")


@router.get(
    "/video/{video_id}",
    response_model=BaseDTO[List[JobDTO]],
    summary="Get jobs associated with a video",
    description="Lists all background processing tasks triggered for a specific video.",
)
def list_video_jobs(
    video_id: uuid.UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user),
):
    """Retrieve all jobs run on a video."""
    # Ensure video exists and belongs to the user
    video = (
        db.query(Video)
        .filter(Video.video_id == video_id, Video.user_id == current_user.user_id)
        .first()
    )
    if not video:
        raise NotFoundException(message=f"Video with ID {video_id} not found")

    jobs = db.query(Job).filter(Job.video_id == video_id).all()
    for job in jobs:
        sync_job_status(job, db)
        
    return BaseDTO(
        success=True,
        data=[JobDTO.model_validate(j) for j in jobs],
        message="Jobs list retrieved successfully",
    )


@router.get(
    "/{job_id}",
    response_model=BaseDTO[JobDTO],
    summary="Get job execution status",
    description="Retrieves the live processing state of a background task.",
)
def get_job(
    job_id: uuid.UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user),
):
    """Fetch status for a specific job."""
    job = db.query(Job).filter(Job.job_id == job_id).first()
    if not job:
        raise NotFoundException(message=f"Job with ID {job_id} not found")

    # Verify ownership of the video linked to job
    video = (
        db.query(Video)
        .filter(
            Video.video_id == job.video_id, Video.user_id == current_user.user_id
        )
        .first()
    )
    if not video:
        raise NotFoundException(message=f"Job with ID {job_id} not found")

    sync_job_status(job, db)
    return BaseDTO(
        success=True,
        data=JobDTO.model_validate(job),
        message="Job details retrieved successfully",
    )



@router.get(
    "/admin/all",
    response_model=BaseDTO[List[JobDTO]],
    summary="List all background jobs (Admin only)",
    description="Retrieves all background tasks in the system. Requires Admin permissions.",
)
def list_all_jobs(
    limit: int = 50,
    offset: int = 0,
    db: Session = Depends(get_db),
    current_user: User = Depends(check_admin),
):
    """Lists all processing jobs. Requires Admin role."""
    total = db.query(Job).count()
    from app.core.constants import JobStatus
    completed = db.query(Job).filter(Job.status == JobStatus.COMPLETED).count()
    failed = db.query(Job).filter(Job.status == JobStatus.FAILED).count()
    processing = db.query(Job).filter(Job.status.in_([JobStatus.PENDING, JobStatus.RUNNING])).count()
    
    jobs = db.query(Job).order_by(Job.created_at.desc() if hasattr(Job, 'created_at') else Job.job_id.desc()).offset(offset).limit(limit).all()
    for j in jobs:
        sync_job_status(j, db)
        
    return BaseDTO(
        success=True,
        data=[JobDTO.model_validate(j) for j in jobs],
        message="All background jobs retrieved successfully",
        metadata=create_pagination_metadata(
            limit=limit,
            offset=offset,
            total=total,
            count=len(jobs),
            completed=completed,
            failed=failed,
            processing=processing
        ),
    )


@router.post(
    "/{job_id}/cancel",
    response_model=BaseDTO[JobDTO],
    summary="Cancel / Stop a running Celery job",
    description="Revokes the Celery task, terminates the worker thread processing it, and updates the database state.",
)
def cancel_job(
    job_id: uuid.UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user),
):
    """Cancels/revokes a Celery task."""
    job = db.query(Job).filter(Job.job_id == job_id).first()
    if not job:
        raise NotFoundException(message=f"Job with ID {job_id} not found")

    # Verify ownership of the video linked to job (or check if admin)
    from app.core.constants import UserRole
    video = db.query(Video).filter(Video.video_id == job.video_id).first()
    if not video:
        raise NotFoundException(message=f"Video associated with job {job_id} not found")
        
    if video.user_id != current_user.user_id and current_user.role != UserRole.ADMIN:
        raise ForbiddenException(message="You do not have permission to cancel this job")

    from app.core.constants import JobStatus, VideoStatus
    import datetime as dt

    # Revoke task in Celery
    try:
        from app.core.celery_app import celery_app
        celery_app.control.revoke(str(job.job_id), terminate=True, signal="SIGKILL")
    except Exception as e:
        import logging
        logging.getLogger(__name__).warning(f"Failed to revoke task {job.job_id} directly: {e}")

    # Update job and video statuses
    job.status = JobStatus.FAILED
    job.error_log = "Tác vụ đã bị dừng bởi người dùng."
    job.completed_at = dt.datetime.utcnow()
    
    video.status = VideoStatus.FAILED
    
    db.commit()
    db.refresh(job)
    
    return BaseDTO(
        success=True,
        data=JobDTO.model_validate(job),
        message="Tác vụ đã được dừng thành công",
    )

