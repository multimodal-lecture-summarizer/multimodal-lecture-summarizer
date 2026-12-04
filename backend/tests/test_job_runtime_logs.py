"""Regression tests for job runtime status metadata."""

from __future__ import annotations

import unittest
import uuid
from unittest.mock import MagicMock, patch

from app.api.v1.jobs import sync_job_status
from app.core.constants import JobStatus


class _FakeAsyncResult:
    state = "SUCCESS"
    result = {
        "stage": "completed",
        "progress": 100,
        "logs": ["[10:00:00] Đang yêu cầu mô hình AI sinh bản tóm tắt.", "[10:00:10] Hoàn tất xử lý video và lưu kết quả."],
    }
    info = result


class _FakeJob:
    def __init__(self):
        self.job_id = uuid.uuid4()
        self.video_id = uuid.uuid4()
        self.status = JobStatus.COMPLETED
        self.progress = None
        self.stage = None
        self.logs = ["old log"]


class JobRuntimeLogsTests(unittest.TestCase):
    def test_completed_job_keeps_logs_from_celery_success_result(self):
        job = _FakeJob()

        with patch("celery.result.AsyncResult", return_value=_FakeAsyncResult()):
            sync_job_status(job, db=None)

        self.assertEqual(job.stage, "completed")
        self.assertEqual(job.progress, 100)
        self.assertEqual(job.logs, _FakeAsyncResult.result["logs"])

    def test_finished_job_with_stored_meta_does_not_read_redis(self):
        job = _FakeJob()
        job.runtime_meta_json = {"stage": "completed_partial", "progress": 100, "logs": ["saved log"]}
        async_res = MagicMock()

        with patch("celery.result.AsyncResult", return_value=async_res):
            sync_job_status(job, db=MagicMock())

        self.assertEqual((job.stage, job.logs), ("completed_partial", ["saved log"]))
        self.assertEqual(async_res.mock_calls, [], "no Redis read or delete for a stored job")

    def test_legacy_finished_job_is_read_once_then_stored_and_forgotten(self):
        job = _FakeJob()
        job.runtime_meta_json = None
        async_res = MagicMock(state="SUCCESS", result=_FakeAsyncResult.result)
        db = MagicMock()

        with patch("celery.result.AsyncResult", return_value=async_res):
            sync_job_status(job, db=db)

        self.assertEqual(job.runtime_meta_json["logs"], _FakeAsyncResult.result["logs"])
        db.commit.assert_called_once()
        async_res.forget.assert_called_once()

    def test_success_transition_stores_meta_and_forgets_result(self):
        job = _FakeJob()
        job.status = JobStatus.RUNNING
        result = {**_FakeAsyncResult.result, "stage": "completed_partial"}
        async_res = MagicMock(state="SUCCESS", result=result)
        video = MagicMock(rag_status="ready")
        db = MagicMock()
        db.query.return_value.filter.return_value.first.side_effect = [video, None, None]

        with patch("celery.result.AsyncResult", return_value=async_res):
            sync_job_status(job, db=db)

        self.assertEqual(job.status, JobStatus.COMPLETED)
        self.assertEqual(job.runtime_meta_json["stage"], "completed_partial")
        async_res.forget.assert_called_once()


if __name__ == "__main__":
    unittest.main()
