"""Worker configuration — shared settings for AI workers."""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class WorkerSettings(BaseSettings):
    """AI Worker settings loaded from environment variables."""

    # Celery / Redis
    CELERY_BROKER_URL: str = "redis://localhost:6379/0"
    CELERY_RESULT_BACKEND: str = "redis://localhost:6379/1"
    # Celery remote control (inspect/revoke/ping) costs one extra Redis client per worker. Keep it on
    # for any worker the backend inspects (the GPU/Colab worker); the all-in-one container turns it
    # off when it shares a client-capped Redis.
    WORKER_REMOTE_CONTROL: bool = True

    # GPU
    CUDA_VISIBLE_DEVICES: str = "0"
    PROCESS_MIN_AVAILABLE_MEMORY_MB: int = 1024
    PROCESS_SOFT_MIN_AVAILABLE_MEMORY_MB: int = 700
    PROCESS_MEMORY_RETRY_SECONDS: int = 30
    PROCESS_MEMORY_RETRY_INTERVAL_SECONDS: int = 5
    # Videos longer than this (seconds) are refused at preflight; 0 turns the check off.
    # Same value as the backend's MAX_DURATION_CEILING_SECONDS.
    MAX_VIDEO_DURATION_SECONDS: int = 3600

    # Run the audio branch (ASR + diarization) and visual branch (scenes + semantic) of one job
    # concurrently. Needs enough VRAM/RAM for both model sets; on OOM the failed branch re-runs
    # sequentially. Off by default; the Colab notebook turns it on.
    ENABLE_PARALLEL_BRANCHES: bool = False

    # Audio module. ASR is Faster-Whisper. WHISPERX_* is unused and kept so old env files still load.
    FASTER_WHISPER_MODEL: str = "small"
    WHISPERX_MODEL: str = "large-v3"
    WHISPERX_BATCH_SIZE: int = 16
    WHISPERX_COMPUTE_TYPE: str = "float16"
    # "qwen3" (default) or "whisper". qwen3 applies only when source_language == "en";
    # vi/auto always use Faster-Whisper (the Qwen aligner has no Vietnamese).
    ASR_ENGLISH_BACKEND: str = "qwen3"
    QWEN_ASR_MODEL: str = "Qwen/Qwen3-ASR-0.6B"
    QWEN_ALIGNER_MODEL: str = "Qwen/Qwen3-ForcedAligner-0.6B"
    QWEN_ASR_MAX_NEW_TOKENS: int = 1024
    # Download model weights in the background at worker start: "auto" (only on Colab), "true", "false".
    PREFETCH_MODELS: str = "auto"
    # Load Qwen3-ASR onto the GPU once (at worker start) and keep it for every job instead of
    # reloading it each time (~2 min on Colab): "auto" (only on Colab), "true", "false".
    QWEN_KEEP_RESIDENT: str = "auto"
    # Same for the visual models (CLIP, Florence-2, PaddleOCR): "auto" (only on Colab), "true", "false".
    VISUAL_KEEP_RESIDENT: str = "auto"
    # Same for the LED summarizer (~1 GB of VRAM in fp16): "auto" (only on Colab), "true", "false".
    LED_KEEP_RESIDENT: str = "auto"
    # Audio chunks transcribed per forward pass. 1 = one chunk at a time (original behavior);
    # raise on GPUs with spare VRAM (Colab T4: 4) since decoding is memory-bound.
    QWEN_ASR_BATCH_SIZE: int = 1
    # DeepFilterNet device: "cpu" (original) or "cuda". Colab has 2 vCPU, so cuda is much faster.
    DENOISE_DEVICE: str = "cpu"

    # Visual module
    SCENE_THRESHOLD: float = 27.0
    # "content" (default): PySceneDetect ContentDetector on the whole frame.
    # "slide": block comparison on the static slide area; falls back to "content" when it cannot
    # judge a video. "slide" also keeps every segment through the filter and sprint stages.
    SCENE_SEGMENTER: str = "content"
    # Safety cap on segments in "slide" mode (an embedded video can otherwise blow up the count).
    SLIDE_MAX_SEGMENTS: int = 80
    KEYFRAME_STRATEGY: str = "sharpest"
    # Candidate frames sampled per scene when picking the sharpest keyframe. Each is a video seek,
    # so fewer candidates extract faster (Colab notebook: 3); 7 keeps the original behavior.
    KEYFRAME_CANDIDATES: int = 7
    FLORENCE_DEVICE: str = "cpu"
    ENABLE_FLORENCE_CAPTIONING: bool = True
    FLORENCE_MAX_BATCH_SIZE: int = 4
    FLORENCE_MIN_AVAILABLE_MEMORY_MB: int = 1024
    FLORENCE_MIN_AVAILABLE_VRAM_MB: int = 1024
    FLORENCE_CPU_NUM_BEAMS: int = 1
    FLORENCE_CUDA_NUM_BEAMS: int = 1
    SEMANTIC_CLIP_DEVICE: str = "auto"
    PADDLEOCR_USE_GPU: bool = False
    # Slide text language; English by default for the English-lecture scope ("vi" for Vietnamese slides).
    PADDLEOCR_LANG: str = "en"
    OCR_MAX_BLOCKS_PER_SCENE: int = 200

    # Object Detection & Tracking module: RT-DETR-R18vd (detector) + BoT-SORT (tracker), the models
    # the benchmark selected (benchmark/docs/BENCHMARK.md, 03a detection and 03b tracking). On by
    # default; the detector weights are fetched and loaded at worker start-up (resident with the
    # other visual models) so no job pays for them. Known cost: COCO classes can mislabel slide
    # frames (book, stop sign, tv...) and the stage took about 60% of a job's time on slide
    # lectures. Set ENABLE_OBJECT_TRACKING=false to skip it.
    ENABLE_OBJECT_TRACKING: bool = True
    OBJECT_DETECTOR_MODEL: str = "PekingU/rtdetr_r18vd"
    # Boxes reported downstream need this confidence (some classes need more, see HIGH_CONF_CLASSES).
    OBJECT_CONF_THRESHOLD: float = 0.40
    # Floor for the boxes handed to the tracker: BoT-SORT's second association pass uses
    # low-confidence boxes (it ignores anything at or below 0.1).
    OBJECT_DETECTOR_MIN_SCORE: float = 0.15
    # Frames per second fed to the detector and tracker. Lectures change slowly, so 1 is enough and
    # costs a third of 3; raise it for fast-moving footage.
    OBJECT_TRACKING_SAMPLE_FPS: int = 1
    # BoT-SORT camera-motion compensation runs on frames shrunk by this factor (benchmark: 2).
    # Larger is faster; it is the main per-frame tracker cost on 1080p video.
    OBJECT_TRACKING_CMC_DOWNSCALE: int = 2
    OBJECT_TRACKING_DEVICE: str = "auto"

    # Slide-element detection: YOLO11n fine-tuned on LVVO (table, chart, photo, illustration), the
    # model the fine-tune benchmark selected (lvvo-ft-261115-v1, test mAP 0.519 vs 0.085 zero-shot).
    # Runs on the kept slide keyframes, alongside the COCO tracker. Path to the fine-tuned
    # `selected.pt` (seed 1, best validation mAP); empty = stage off. The Colab notebook sets it to
    # the Drive copy when that file exists.
    SLIDE_ELEMENT_DETECTOR_WEIGHTS: str = ""
    # Boxes reported downstream need this confidence (not benchmarked: mAP is threshold-free; 0.25 is
    # the benchmark's precision/recall diagnostic threshold).
    SLIDE_ELEMENT_CONF_THRESHOLD: float = 0.25
    SLIDE_ELEMENT_DEVICE: str = "auto"

    # English summaries: "led" (default) runs the benchmarked LED map-reduce summarizer when
    # output_language == "en" and a CUDA GPU exists; "llm" keeps the Groq/OpenRouter path only.
    SUMMARIZER_ENGLISH_BACKEND: str = "led"
    # Set false to never call OpenRouter/Groq; non-English output then uses the extractive summary.
    ENABLE_LLM_SUMMARIZER: bool = True
    LED_MODEL: str = "allenai/led-large-16384-arxiv"
    LED_MODEL_REVISION: str = "0f8b26971c44af9d4e21edd17ccb5e000f22dac1"
    # Interleave cleaned slide OCR into the LED input; false restores transcript-only input.
    LED_INCLUDE_OCR: bool = True
    # With LED_INCLUDE_OCR: group the OCR lines inside each detected slide element (table, chart,
    # photo, illustration) into one labelled unit ("Table: ..."). Needs SLIDE_ELEMENT_DETECTOR_WEIGHTS;
    # without elements the input is the flat OCR. false restores the flat OCR for ablation runs.
    LED_OCR_LAYOUT: bool = True
    # Minimum new tokens for LED's final note only (map/reduce notes unchanged); 0 = benchmarked v1 profile.
    # 128 chosen on the 10-shortest batch: with 0, 3/10 summaries stopped under 60 words; the arXiv
    # padding that a forced length adds is removed by led_cleanup.
    LED_MIN_NEW_TOKENS: int = 128
    # true: cut LED output with summary_delivery.deliver (the tib-summ-v2 rule); false: legacy sentence_prefix.
    SUMMARY_DELIVERY_V2: bool = False

    # Fusion module
    LLM_PROVIDER: str = "openai"
    LLM_MODEL: str = "gpt-4o-mini"
    CHROMADB_PERSIST_DIR: str = "./cache/chroma"

    # Quality post-process (sprint stack after summarizer)
    # recommended = S1+S3+S4v2+S7; sprint10/full = +S5+S8soft+S9+S10
    ENABLE_SPRINT_STACK: bool = True
    SPRINT_STACK: str = "recommended"
    MIN_CHAPTER_SEC: float = 25.0

    # API Keys (injected from .env)
    OPENAI_API_KEY: str = ""
    ANTHROPIC_API_KEY: str = ""
    GROQ_API_KEY: str = ""
    OPENROUTER_API_KEY: str = ""
    OPENROUTER_MODEL: str = "meta-llama/llama-3.3-70b-instruct"
    OPENROUTER_BASE_URL: str = "https://openrouter.ai/api/v1"
    HF_TOKEN: str = ""
    ASSEMBLYAI_API_KEY: str = ""
    DEEPGRAM_API_KEY: str = ""

    # Cloudflare R2 (injected from .env)
    CF_R2_ACCOUNT_ID: str = ""
    CF_R2_ACCESS_KEY_ID: str = ""
    CF_R2_SECRET_ACCESS_KEY: str = ""
    CF_R2_BUCKET_NAME: str = "lecture-summarizer-assets"
    CF_R2_PUBLIC_URL: str = "https://pub-your-bucket-id.r2.dev"

    # Paths
    OUTPUT_DIR: str = "./outputs"
    CACHE_DIR: str = "./cache"

    model_config = SettingsConfigDict(
        env_file=["backend/.env", ".env"],
        case_sensitive=True,
        extra="ignore",
    )


worker_settings = WorkerSettings()


def flag_enabled(value: str | None) -> bool:
    """Interpret a "auto" | "true" | "false" setting; "auto" means on only inside Colab."""
    import os

    text = (value or "auto").strip().lower()
    if text == "auto":
        return "COLAB_RELEASE_TAG" in os.environ or "COLAB_GPU" in os.environ
    return text in ("1", "true", "yes", "on")
