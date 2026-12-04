"""Video jobs go to the GPU queue only when a GPU worker is online and can download the video."""

import unittest
from unittest.mock import MagicMock, patch

from app.services.worker_routing import (
    CPU_QUEUE,
    GPU_QUEUE,
    PREPARE_YOUTUBE_TASK,
    PROCESS_VIDEO_TASK,
    choose_video_queue,
    dispatch_video_job,
)


def _celery_with_queues(active_queues):
    celery = MagicMock()
    celery.control.inspect.return_value.active_queues.return_value = active_queues
    return celery


class ChooseVideoQueueTest(unittest.TestCase):
    def test_gpu_worker_online_with_remote_video_uses_gpu_queue(self):
        celery = _celery_with_queues({"colab@host": [{"name": GPU_QUEUE}]})
        self.assertEqual(choose_video_queue(celery, "https://pub-x.r2.dev/videos/a.mp4"), GPU_QUEUE)

    def test_only_cpu_worker_online_uses_cpu_queue(self):
        celery = _celery_with_queues({"local@pc": [{"name": CPU_QUEUE}]})
        self.assertEqual(choose_video_queue(celery, "https://youtu.be/abc"), CPU_QUEUE)

    def test_no_worker_reply_uses_cpu_queue(self):
        celery = _celery_with_queues(None)
        self.assertEqual(choose_video_queue(celery, "https://youtu.be/abc"), CPU_QUEUE)

    def test_local_file_never_goes_to_gpu_queue(self):
        celery = _celery_with_queues({"colab@host": [{"name": GPU_QUEUE}]})
        self.assertEqual(choose_video_queue(celery, "C:/storage/mock_r2_bucket/videos/a.mp4"), CPU_QUEUE)
        celery.control.inspect.assert_not_called()

    def test_broker_error_uses_cpu_queue(self):
        celery = MagicMock()
        celery.control.inspect.side_effect = ConnectionError("redis down")
        self.assertEqual(choose_video_queue(celery, "https://youtu.be/abc"), CPU_QUEUE)


class DispatchVideoJobTest(unittest.TestCase):
    YOUTUBE_URL = "https://www.youtube.com/watch?v=abc"
    R2_URL = "https://pub-x.r2.dev/videos/a.mp4"
    PROCESS_KWARGS = {"output_language": "en"}

    def _dispatch(self, celery, video_path, r2_enabled=True):
        return dispatch_video_job(
            celery, "job-1", video_path, self.PROCESS_KWARGS, max_duration=3600, r2_enabled=r2_enabled
        )

    def test_youtube_with_gpu_worker_is_downloaded_locally_first(self):
        celery = _celery_with_queues({"colab@host": [{"name": GPU_QUEUE}]})

        self.assertEqual(self._dispatch(celery, self.YOUTUBE_URL), CPU_QUEUE)

        celery.send_task.assert_called_once_with(
            PREPARE_YOUTUBE_TASK,
            args=["job-1", self.YOUTUBE_URL, GPU_QUEUE],
            kwargs={"output_language": "en", "max_duration": 3600},
            task_id="job-1",
            queue=CPU_QUEUE,
        )

    def test_youtube_on_cpu_worker_keeps_direct_processing(self):
        celery = _celery_with_queues({"local@pc": [{"name": CPU_QUEUE}]})

        self.assertEqual(self._dispatch(celery, self.YOUTUBE_URL), CPU_QUEUE)

        self.assertEqual(celery.send_task.call_args.args[0], PROCESS_VIDEO_TASK)

    def test_youtube_without_r2_keeps_direct_processing(self):
        celery = _celery_with_queues({"colab@host": [{"name": GPU_QUEUE}]})

        self.assertEqual(self._dispatch(celery, self.YOUTUBE_URL, r2_enabled=False), GPU_QUEUE)

        self.assertEqual(celery.send_task.call_args.args[0], PROCESS_VIDEO_TASK)

    def test_r2_video_goes_straight_to_gpu_worker(self):
        celery = _celery_with_queues({"colab@host": [{"name": GPU_QUEUE}]})

        self.assertEqual(self._dispatch(celery, self.R2_URL), GPU_QUEUE)

        celery.send_task.assert_called_once_with(
            PROCESS_VIDEO_TASK,
            args=["job-1", self.R2_URL],
            kwargs=self.PROCESS_KWARGS,
            task_id="job-1",
            queue=GPU_QUEUE,
        )


class DispatchWithoutCpuWorkerTest(unittest.TestCase):
    """No worker on this machine: videos wait for Colab, YouTube is downloaded by the backend."""

    YOUTUBE_URL = "https://www.youtube.com/watch?v=abc"
    R2_URL = "https://pub-x.r2.dev/videos/a.mp4"
    PROCESS_KWARGS = {"output_language": "en"}

    def _dispatch(self, celery, video_path, r2_enabled=True):
        return dispatch_video_job(
            celery, "job-1", video_path, self.PROCESS_KWARGS, max_duration=3600, r2_enabled=r2_enabled,
            cpu_worker=False,
        )

    def test_r2_video_goes_to_gpu_queue_even_when_colab_is_offline(self):
        celery = _celery_with_queues(None)

        self.assertEqual(self._dispatch(celery, self.R2_URL), GPU_QUEUE)

        celery.control.inspect.assert_not_called()
        celery.send_task.assert_called_once_with(
            PROCESS_VIDEO_TASK, args=["job-1", self.R2_URL], kwargs=self.PROCESS_KWARGS,
            task_id="job-1", queue=GPU_QUEUE,
        )

    def test_youtube_is_prepared_in_the_backend(self):
        celery = MagicMock()
        with patch("app.services.local_tasks.submit") as submit:
            self.assertEqual(self._dispatch(celery, self.YOUTUBE_URL), GPU_QUEUE)

        celery.send_task.assert_not_called()
        self.assertEqual(submit.call_args.args[1:], (celery, "job-1", self.YOUTUBE_URL, GPU_QUEUE, 3600,
                                                      self.PROCESS_KWARGS))

    def test_local_file_is_refused_since_colab_cannot_read_it(self):
        celery = MagicMock()
        with self.assertRaisesRegex(RuntimeError, "R2"):
            self._dispatch(celery, "C:/storage/mock_r2_bucket/videos/a.mp4")
        celery.send_task.assert_not_called()


class PrepareYoutubeJobTest(unittest.TestCase):
    def _run(self, celery, publish, active=True):
        from app.services import local_tasks

        with patch("ai_workers.core.youtube_ingest.publish_youtube_video", side_effect=publish), \
                patch.object(local_tasks, "_job_still_active", return_value=active), \
                patch.object(local_tasks, "_fail_job") as fail:
            local_tasks.prepare_youtube_job(celery, "job-1", "https://youtu.be/abc", GPU_QUEUE, 3600,
                                            {"output_language": "en"})
        return fail

    def test_hands_published_video_to_gpu_queue_under_job_id(self):
        celery = MagicMock()
        fail = self._run(celery, lambda *_: "https://pub-x.r2.dev/videos/youtube_job-1.mp4")

        fail.assert_not_called()
        celery.send_task.assert_called_once_with(
            PROCESS_VIDEO_TASK, args=["job-1", "https://pub-x.r2.dev/videos/youtube_job-1.mp4"],
            kwargs={"output_language": "en"}, task_id="job-1", queue=GPU_QUEUE,
        )

    def test_download_failure_fails_the_job(self):
        celery = MagicMock()

        def publish(*_):
            raise RuntimeError("Sign in to confirm")

        fail = self._run(celery, publish)

        celery.send_task.assert_not_called()
        self.assertIn("Sign in to confirm", fail.call_args.args[1])

    def test_cancelled_job_is_not_handed_off(self):
        celery = MagicMock()
        self._run(celery, lambda *_: "https://pub-x.r2.dev/v.mp4", active=False)
        celery.send_task.assert_not_called()


if __name__ == "__main__":
    unittest.main()
