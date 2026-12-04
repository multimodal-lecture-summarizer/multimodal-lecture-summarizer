"""Rebuild a video's Q&A (Chroma) index from its saved summary. Does not rerun ASR or visual models.

Runs where the database and Chroma are reachable: in the backend process, or on a worker of the
local 'celery' queue.
"""

from __future__ import annotations

import json
import os
import sys


def load_stored_utterances(transcript_text: str) -> list:
    if not transcript_text:
        return []
    try:
        parsed = json.loads(transcript_text)
    except Exception:
        return []
    if isinstance(parsed, list):
        return [item for item in parsed if isinstance(item, dict)]
    if isinstance(parsed, dict):
        segments = parsed.get("segments") or parsed.get("utterances") or []
        if isinstance(segments, list):
            return [item for item in segments if isinstance(item, dict)]
    return []


def index_stored_summary(video_id: str, final_attempt: bool = True) -> bool:
    """Index one video and set its rag_status. A failed final attempt marks the video FAILED."""
    backend_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../backend"))
    if backend_dir not in sys.path:
        sys.path.insert(0, backend_dir)

    from app.core.database import SessionLocal
    from app.models.summary import Summary
    from app.models.video import Video
    from app.core.constants import RagStatus
    from ai_workers.modules.fusion.summarizer import Summarizer

    db = SessionLocal()
    try:
        db.query(Video).filter(Video.video_id == video_id).update({"rag_status": RagStatus.PROCESSING})
        db.commit()

        summary = db.query(Summary).filter(Summary.video_id == video_id).first()
        if not summary:
            raise ValueError(f"No summary found for video {video_id}")

        utterances = load_stored_utterances(summary.transcript_text or "")
        slides = summary.keyframes_json or []
        if not isinstance(slides, list):
            slides = []

        rag_success = Summarizer().build_rag_index(video_id, utterances, slides)
        next_status = RagStatus.READY if rag_success else RagStatus.FAILED
        db.query(Video).filter(Video.video_id == video_id).update({"rag_status": next_status})
        db.commit()
        return rag_success
    except Exception:
        db.rollback()
        if final_attempt:
            db.query(Video).filter(Video.video_id == video_id).update({"rag_status": RagStatus.FAILED})
            db.commit()
        raise
    finally:
        db.close()
