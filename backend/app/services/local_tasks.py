"""Work the backend runs itself, so no Celery worker has to run on this machine.

The remote GPU worker (Colab) cannot reach YouTube reliably (datacenter IPs get blocked) nor this
machine's database and Chroma index. So YouTube videos are downloaded and published to R2 here, and
the Q&A index is built here, each in a background thread of the backend process.
"""

import logging
from concurrent.futures import ThreadPoolExecutor

logger = logging.getLogger(__name__)

# One task at a time: downloads and indexing are heavy and rare, and this keeps them off the API threads.
_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="local-task")


def submit(fn, *args, **kwargs) -> None:
    def run():
        try:
            fn(*args, **kwargs)
        except Exception:
            logger.exception("Background task %s failed", getattr(fn, "__name__", fn))

    _executor.submit(run)


def index_video(video_id: str) -> None:
    """Build the Q&A index of a finished video; its rag_status ends READY or FAILED."""
    from ai_workers.core.rag_indexing import index_stored_summary

    index_stored_summary(video_id)


def _job_still_active(job_id: str) -> bool:
    from app.core.constants import JobStatus
    from app.core.database import SessionLocal
    from app.models.job import Job

    db = SessionLocal()
    try:
        job = db.query(Job).filter(Job.job_id == job_id).first()
        return job is not None and job.status in (JobStatus.PENDING, JobStatus.RUNNING)
    finally:
        db.close()


def _fail_job(job_id: str, message: str) -> None:
    import datetime as dt

    from app.core.constants import JobStatus, VideoStatus
    from app.core.database import SessionLocal
    from app.models.job import Job
    from app.models.video import Video

    db = SessionLocal()
    try:
        job = db.query(Job).filter(Job.job_id == job_id).first()
        if job is None:
            return
        job.status = JobStatus.FAILED
        job.completed_at = dt.datetime.utcnow()
        job.error_log = message
        job.runtime_meta_json = {"stage": "failed", "progress": 100, "logs": [message]}
        video = db.query(Video).filter(Video.video_id == job.video_id).first()
        if video is not None:
            video.status = VideoStatus.FAILED
        db.commit()
    finally:
        db.close()


def prepare_youtube_job(celery_app, job_id: str, youtube_url: str, queue: str, max_duration: int,
                        process_kwargs: dict) -> None:
    """Publish a YouTube video to R2, then hand the job to the GPU queue under the same task id."""
    from ai_workers.core.youtube_ingest import publish_youtube_video
    from app.services.worker_routing import PROCESS_VIDEO_TASK

    try:
        video_url = publish_youtube_video(job_id, youtube_url, max_duration)
    except Exception as exc:
        logger.warning("YouTube preparation failed for job %s: %s", job_id, exc)
        _fail_job(job_id, f"Không thể chuẩn bị video YouTube: {exc}")
        return
    if not _job_still_active(job_id):  # cancelled while downloading
        logger.info("Job %s was cancelled during YouTube preparation; not handing it off.", job_id)
        return
    logger.info("Handing job %s to queue '%s': %s", job_id, queue, video_url)
    celery_app.send_task(PROCESS_VIDEO_TASK, args=[job_id, video_url], kwargs=process_kwargs,
                         task_id=job_id, queue=queue)
