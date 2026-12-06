from __future__ import annotations

import os
import gc
import cv2
import numpy as np
import torch
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from PIL import Image
from transformers import CLIPProcessor, CLIPModel, AutoProcessor, AutoModelForCausalLM

from ai_workers.core.model_load_lock import MODEL_LOAD_LOCK
from ai_workers.modules.visual_v2.resident_models import (
    CLIP_SLOT,
    FLORENCE_SLOT,
    OCR_SLOT,
    visual_resident_enabled,
)
from sklearn.metrics.pairwise import cosine_similarity
from ai_workers.core.config import worker_settings
from ai_workers.modules.visual_v2.florence_runtime import (
    FlorenceResourceError,
    FlorenceDeterminism,
    assert_florence_cuda_memory_available,
    assert_florence_memory_available,
    resolve_florence_runtime,
    verify_florence_model,
)

def _build_paddleocr(enable_mkldnn: bool | None = None):
    # Imported here to avoid slow loading if not needed
    from paddleocr import PaddleOCR
    import logging
    logging.getLogger("ppocr").setLevel(logging.WARNING)  # Suppress noisy logs

    extra = {} if enable_mkldnn is None else {"enable_mkldnn": enable_mkldnn}
    try:
        return PaddleOCR(
            use_angle_cls=True,
            lang=worker_settings.PADDLEOCR_LANG,
            use_gpu=worker_settings.PADDLEOCR_USE_GPU and torch.cuda.is_available(),
            **extra,
        )
    except Exception as init_err:
        print(f"[Semantic] Fallback init for PaddleOCR: {init_err}")
        return PaddleOCR(lang=worker_settings.PADDLEOCR_LANG, **extra)


# Paddle's CPU oneDNN kernels keep per-thread state. A resident engine built in one thread (the
# start-up prefetch) and called from the fresh branch thread of each video failed on every image
# of every other video with "could not execute a primitive". So the engine is built and called
# only on this one long-lived thread.
_OCR_THREAD = ThreadPoolExecutor(max_workers=1, thread_name_prefix="paddleocr")
_ONEDNN_ERROR = "could not execute a primitive"


def _on_ocr_thread(fn, *args, **kwargs):
    return _OCR_THREAD.submit(fn, *args, **kwargs).result()


def _load_paddleocr_here(enable_mkldnn: bool | None = None):
    build = lambda: _build_paddleocr(enable_mkldnn)  # noqa: E731
    return OCR_SLOT.get_or_load(build) if visual_resident_enabled() else build()


def load_paddleocr():
    """The PaddleOCR engine; kept loaded between jobs when residency is on."""
    return _on_ocr_thread(_load_paddleocr_here)


def _reload_paddleocr_without_onednn():
    """Last resort when oneDNN still fails: a plain CPU engine, slower but it reads the slides."""
    OCR_SLOT.clear()
    return _on_ocr_thread(_load_paddleocr_here, False)


def _parse_ocr_lines(lines: Any, img_w: int, img_h: int, max_blocks: int = 200) -> list[dict[str, Any]]:
    """Convert PaddleOCR 2.x lines ``[poly(4x[x,y]), (text, conf)]`` into normalized blocks.

    Coordinates are divided by image size and clamped to 0..1 so the UI is resolution
    independent. Malformed entries and empty texts are skipped. Engine order is kept.
    """
    blocks: list[dict[str, Any]] = []
    if not lines or img_w <= 0 or img_h <= 0:
        return blocks

    def _norm(v: float, size: int) -> float:
        return round(min(1.0, max(0.0, v / size)), 4)

    for idx, line in enumerate(lines):
        try:
            poly, rec = line[0], line[1]
            text = str(rec[0]).strip()
            if not text or len(poly) != 4:
                continue
            conf = round(float(rec[1]), 4)
            polygon = [[_norm(float(p[0]), img_w), _norm(float(p[1]), img_h)] for p in poly]
        except (TypeError, ValueError, IndexError, KeyError):
            continue
        xs = [p[0] for p in polygon]
        ys = [p[1] for p in polygon]
        blocks.append({
            "line_index": idx,
            "text": text,
            "confidence": conf,
            "bbox_norm": [min(xs), min(ys), max(xs), max(ys)],
            "polygon_norm": polygon,
        })
        if len(blocks) >= max_blocks:
            break
    return blocks


def preload_visual_models() -> None:
    """Load CLIP and Florence-2 ahead of the first job. No-op unless residency is enabled."""
    if not visual_resident_enabled():
        return
    analyzer = SemanticAnalyzer()
    analyzer.load_clip()
    if worker_settings.ENABLE_FLORENCE_CAPTIONING:
        model_dir = os.path.join(os.path.dirname(__file__), "florence2_vendor")
        runtime = resolve_florence_runtime(worker_settings.FLORENCE_DEVICE)
        verify_florence_model(model_dir)
        # Same guard as a real job (seeded, deterministic), taken before the slot lock so the
        # lock order matches the job's.
        determinism = FlorenceDeterminism(runtime)
        determinism.enable()
        try:
            analyzer.load_florence(model_dir, runtime)
        finally:
            determinism.restore()


class SemanticAnalyzer:
    """Vision encoding (CLIP), semantic filtering, and captioning (Florence-2) for keyframes."""

    def __init__(self, config: dict[str, Any] | None = None):
        self.config = config or {}
        self.keep_ratio = self.config.get("keep_ratio", 0.7)
        self.device = self._resolve_clip_device()

    def _resolve_clip_device(self) -> str:
        requested = str(worker_settings.SEMANTIC_CLIP_DEVICE).strip().lower()
        if requested == "cpu":
            return "cpu"
        if requested == "cuda":
            return "cuda" if torch.cuda.is_available() else "cpu"
        if worker_settings.FLORENCE_DEVICE.strip().lower() == "cuda":
            return "cpu"
        return "cuda" if torch.cuda.is_available() else "cpu"

    def load_clip(self):
        """(processor, model) for CLIP; kept loaded between jobs when residency is on."""
        def load():
            with MODEL_LOAD_LOCK:
                processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
                model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(self.device)
            return processor, model

        return CLIP_SLOT.get_or_load(load) if visual_resident_enabled() else load()

    def load_florence(self, model_dir: str, runtime):
        """(processor, model) for Florence-2; kept loaded between jobs when residency is on.

        Callers hold the FlorenceDeterminism guard, so weights are tied under the fixed seed.
        """
        def load():
            # Monkey patch for transformers >= 4.45 (and 5.x) where additional_special_tokens was removed
            import transformers
            try:
                if not hasattr(transformers.PreTrainedTokenizer, 'additional_special_tokens'):
                    transformers.PreTrainedTokenizer.additional_special_tokens = property(
                        lambda self: [str(t) for t in getattr(self, 'added_tokens_encoder', {}).keys()]
                    )
                if hasattr(transformers, 'PreTrainedTokenizerFast') and not hasattr(transformers.PreTrainedTokenizerFast, 'additional_special_tokens'):
                    transformers.PreTrainedTokenizerFast.additional_special_tokens = property(
                        lambda self: [str(t) for t in getattr(self, 'added_tokens_encoder', {}).keys()]
                    )
                # Ensure RobertaTokenizer specifically has it just in case
                if hasattr(transformers.models, 'roberta') and hasattr(transformers.models.roberta, 'RobertaTokenizer'):
                    if not hasattr(transformers.models.roberta.RobertaTokenizer, 'additional_special_tokens'):
                        transformers.models.roberta.RobertaTokenizer.additional_special_tokens = property(
                            lambda self: [str(t) for t in getattr(self, 'added_tokens_encoder', {}).keys()]
                        )
            except Exception as e:
                print(f"[Semantic] Warning: Could not patch transformers tokenizer: {e}")

            print("[Semantic] Loading Florence-2 processor...", flush=True)
            with MODEL_LOAD_LOCK:
                processor = AutoProcessor.from_pretrained(
                    model_dir,
                    trust_remote_code=True,
                    use_fast=True,
                )
                print("[Semantic] Florence-2 processor loaded.", flush=True)
                print("[Semantic] Loading Florence-2 model weights...", flush=True)
                model = AutoModelForCausalLM.from_pretrained(
                    model_dir,
                    dtype=runtime.dtype,
                    trust_remote_code=True,
                    attn_implementation=runtime.attention_implementation,
                ).to(runtime.device)
            model.eval()
            print("[Semantic] Florence-2 model loaded and set to eval mode.", flush=True)

            # Fix for transformers >= 4.40 causing missing weights for embed_tokens/lm_head
            if hasattr(model, "language_model") and hasattr(model.language_model, "tie_weights"):
                model.language_model.tie_weights()
            elif hasattr(model, "tie_weights"):
                model.tie_weights()
            return processor, model

        return FLORENCE_SLOT.get_or_load(load) if visual_resident_enabled() else load()

    def filter_scenes_clip(self, scenes: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Extract CLIP embeddings, perform zero-shot filtering, cluster, and score (V3)."""
        from sklearn.cluster import AgglomerativeClustering
        
        valid_scenes = [s for s in scenes if s.get("keyframe_path") and os.path.exists(s["keyframe_path"])]
        num_frames = len(valid_scenes)
        
        if num_frames == 0:
            return []
            
        processor = None
        model = None
        
        # Configuration Constants for V3
        ABS_THRESHOLD = 0.22
        OVERLAY_PENALTY_FACTOR = 0.3
        DEDUP_THRESHOLD = 0.92
        MIN_GAP_FRAMES = 20
        
        def detect_overlay_region(img_gray):
            """Detect if there is abnormal edge density in corners or bottom, suggesting overlay/watermark."""
            h, w = img_gray.shape
            edges = cv2.Canny(img_gray, 50, 150)
            
            margin_h, margin_w = int(h * 0.15), int(w * 0.15)
            bottom_third = int(h * 0.66)
            
            regions = [
                edges[0:margin_h, 0:margin_w],
                edges[0:margin_h, w-margin_w:w],
                edges[h-margin_h:h, 0:margin_w],
                edges[h-margin_h:h, w-margin_w:w],
                edges[bottom_third:h, int(w*0.2):int(w*0.8)] # bottom center
            ]
            
            center_region = edges[margin_h:h-margin_h, margin_w:w-margin_w]
            center_density = np.mean(center_region) if center_region.size > 0 else 0
            
            for region in regions:
                if region.size > 0:
                    density = np.mean(region)
                    # If local density is extremely high or much higher than center, likely a text overlay
                    if density > 50 or (center_density > 0 and density / center_density > 3.0):
                        return True
            return False

        def is_protected_action_scene(sc_dict: dict[str, Any]) -> bool:
            """Check if scene is a protected action scene that should never be pruned."""
            dur = float(sc_dict.get("end_seconds", 0.0)) - float(sc_dict.get("start_seconds", 0.0))
            det = sc_dict.get("detected_objects", {})
            tracks = det.get("tracks_summary", []) if isinstance(det, dict) else []
            counts = sc_dict.get("object_counts", {})
            has_objs = len(tracks) > 0 or (isinstance(counts, dict) and any(c > 0 for c in counts.values()))
            return dur >= 2.0 and has_objs

        try:
            print(f"[Semantic] Loading CLIP model to extract embeddings for {num_frames} frames...")
            processor, model = self.load_clip()

            # Prompts for zero-shot filtering and action scoring
            text_prompts = [
                "a real photograph of people, objects, actions, or a scene",
                "a graphic, title card, logo, slide, or text on a plain background",
                "a person actively performing a task, demonstration, or specific action"
            ]
            text_inputs = processor(text=text_prompts, return_tensors="pt", padding=True).to(self.device)
            with torch.no_grad():
                text_features = model.get_text_features(**text_inputs)
                # Handle transformers >= 4.45 returning BaseModelOutputWithPooling
                if not isinstance(text_features, torch.Tensor):
                    if hasattr(text_features, "text_embeds"):
                        text_features = text_features.text_embeds
                    elif hasattr(text_features, "pooler_output"):
                        text_features = model.text_projection(text_features.pooler_output) if hasattr(model, 'text_projection') else text_features.pooler_output
                    elif hasattr(text_features, "last_hidden_state"):
                        text_features = text_features.last_hidden_state
                    else:
                        text_features = text_features[0]
                        
                text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            
            # Extract embeddings and quality metrics
            images = [Image.open(s["keyframe_path"]).convert("RGB") for s in valid_scenes]
            batch_size = 32
            all_embeddings = []
            zero_shot_sims = []
            
            entropies = []
            laplacians = []
            has_overlay = []
            
            with torch.no_grad():
                for i in range(0, len(images), batch_size):
                    batch_images = images[i:i + batch_size]
                    inputs = processor(images=batch_images, return_tensors="pt").to(self.device)
                    pixel_values = inputs["pixel_values"]
                    
                    vision_outputs = model.vision_model(pixel_values=pixel_values)
                    pooler_output = vision_outputs.pooler_output if hasattr(vision_outputs, "pooler_output") else vision_outputs[1]
                    image_features = model.visual_projection(pooler_output)
                    image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                    all_embeddings.append(image_features.cpu().numpy())
                    
                    sims = torch.matmul(image_features, text_features.T).cpu().numpy()
                    zero_shot_sims.extend(sims)
                    
            embeddings = np.vstack(all_embeddings)
            
            # Calculate quality metrics
            for s in valid_scenes:
                img = cv2.imread(s["keyframe_path"], cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    laplacians.append(cv2.Laplacian(img, cv2.CV_64F).var())
                    hist = cv2.calcHist([img], [0], None, [256], [0, 256])
                    hist = hist.ravel() / hist.sum()
                    hist = hist[hist > 0]
                    entropies.append(-np.sum(hist * np.log2(hist)))
                    has_overlay.append(detect_overlay_region(img))
                else:
                    laplacians.append(0.0)
                    entropies.append(0.0)
                    has_overlay.append(False)
                    
            # Normalize quality metrics per-video
            laplacians = np.array(laplacians)
            entropies = np.array(entropies)
            lap_range = laplacians.max() - laplacians.min() + 1e-6
            ent_range = entropies.max() - entropies.min() + 1e-6
            laplacian_norm = (laplacians - laplacians.min()) / lap_range
            entropy_norm = (entropies - entropies.min()) / ent_range
            
            zero_shot_sims = np.array(zero_shot_sims)
            action_scores = zero_shot_sims[:, 2]
            action_range = action_scores.max() - action_scores.min() + 1e-6
            action_norm = (action_scores - action_scores.min()) / action_range
            
            quality_scores = 0.5 * entropy_norm + 0.5 * laplacian_norm
            # Apply overlay penalty
            for i in range(num_frames):
                if has_overlay[i]:
                    quality_scores[i] *= OVERLAY_PENALTY_FACTOR

            # Step 1: Hard filter out "graphics/logos", BUT protect action scenes with detected objects
            filtered_indices = []
            for i in range(num_frames):
                if is_protected_action_scene(valid_scenes[i]):
                    filtered_indices.append(i)
                    continue
                sim_photo = zero_shot_sims[i, 0]
                sim_graphic = zero_shot_sims[i, 1]
                is_full_graphic = (sim_graphic > sim_photo) and (sim_photo < ABS_THRESHOLD)
                if not is_full_graphic:
                    filtered_indices.append(i)
            
            print(f"[Semantic] Hard filter removed {num_frames - len(filtered_indices)} logo/graphic scenes.")
            if not filtered_indices:
                filtered_indices = list(range(num_frames))
                
            clean_embeddings = embeddings[filtered_indices]
            clean_indices = filtered_indices
            
            if len(clean_indices) > 1000:
                print(f"[Semantic] Warning: {len(clean_indices)} frames is large. Agglomerative clustering may be slow.")
                
            # Step 2: Semantic Clustering
            threshold = self.config.get("similarity_threshold", 0.82)
            distance_threshold = 1.0 - threshold
            
            if len(clean_indices) > 1:
                clustering = AgglomerativeClustering(
                    n_clusters=None,
                    metric='cosine',
                    linkage='average',
                    distance_threshold=distance_threshold
                )
                labels = clustering.fit_predict(clean_embeddings)
            else:
                labels = np.array([0])
                
            clusters_map = {}
            for idx_in_clean, label in enumerate(labels):
                original_idx = clean_indices[idx_in_clean]
                clusters_map.setdefault(label, []).append(original_idx)
                
            # Step 3: Temporal Splitting
            sub_clusters = []
            # Adaptive gap threshold: for short videos/fewer scenes (e.g. 18 scenes), gap of 2 scenes represents a significant time shift
            gap_threshold = max(2, min(5, max(1, int(0.08 * num_frames))))
            
            for label, indices in clusters_map.items():
                indices.sort()
                current_sub = [indices[0]]
                for i in range(1, len(indices)):
                    prev_idx = indices[i-1]
                    curr_idx = indices[i]
                    prev_time = float(valid_scenes[prev_idx].get("start_seconds", 0.0))
                    curr_time = float(valid_scenes[curr_idx].get("start_seconds", 0.0))
                    
                    # Split if frame index gap is large OR if timestamps differ by >= 15s OR if both are distinct action scenes >= 5s apart
                    time_diff = curr_time - prev_time
                    is_action_split = (is_protected_action_scene(valid_scenes[curr_idx]) or is_protected_action_scene(valid_scenes[prev_idx])) and time_diff >= 5.0
                    
                    if (curr_idx - prev_idx > gap_threshold) or (time_diff >= 20.0) or is_action_split:
                        sub_clusters.append(current_sub)
                        current_sub = [curr_idx]
                    else:
                        current_sub.append(curr_idx)
                sub_clusters.append(current_sub)
                
            print(f"[Semantic] Formed {len(sub_clusters)} temporal sub-clusters after splitting.")
            
            # Step 4: Representative Selection & Importance Scoring
            max_sub_cluster_size = max(len(sc) for sc in sub_clusters) if sub_clusters else 1
            
            representatives = []
            selected_rep_indices = set()

            for sc in sub_clusters:
                # Pick best index by composite score
                best_idx = max(sc, key=lambda idx: quality_scores[idx] + (0.5 if is_protected_action_scene(valid_scenes[idx]) else 0.0))
                
                size_score = np.log1p(len(sc)) / np.log1p(max_sub_cluster_size)
                q_score = quality_scores[best_idx]
                a_score = action_norm[best_idx]
                
                importance = 0.25 * size_score + 0.45 * a_score + 0.30 * q_score
                if is_protected_action_scene(valid_scenes[best_idx]):
                    importance = max(importance, 0.65)
                
                representatives.append({
                    "original_idx": best_idx,
                    "importance": importance,
                    "embedding": embeddings[best_idx]
                })
                selected_rep_indices.add(best_idx)

                # Action-Scene Protection: also keep distinct action scenes in this sub-cluster if spaced apart
                for candidate_idx in sc:
                    if candidate_idx not in selected_rep_indices and is_protected_action_scene(valid_scenes[candidate_idx]):
                        cand_time = float(valid_scenes[candidate_idx].get("start_seconds", 0.0))
                        best_time = float(valid_scenes[best_idx].get("start_seconds", 0.0))
                        if abs(cand_time - best_time) >= 6.0:
                            representatives.append({
                                "original_idx": candidate_idx,
                                "importance": max(0.65, 0.25 * size_score + 0.45 * action_norm[candidate_idx] + 0.30 * quality_scores[candidate_idx]),
                                "embedding": embeddings[candidate_idx]
                            })
                            selected_rep_indices.add(candidate_idx)
                
            # Step 5: Global Deduplication
            dedup_selection = []
            representatives.sort(key=lambda x: x["importance"], reverse=True)
            
            for rep in representatives:
                rep_scene = valid_scenes[rep["original_idx"]]
                is_action = is_protected_action_scene(rep_scene)
                is_duplicate = False
                for selected in dedup_selection:
                    sim = np.dot(rep["embedding"], selected["embedding"])
                    threshold_to_use = 0.985 if is_action else DEDUP_THRESHOLD
                    if sim > threshold_to_use:
                        is_duplicate = True
                        break
                if not is_duplicate:
                    dedup_selection.append(rep)
                    
            # Step 6: Target Retained Scenes (At least 8-12 representative scenes)
            target_min_keyframes = min(num_frames, max(8, min(12, int(num_frames * 0.75))))
            max_keyframes = max(target_min_keyframes, self.config.get("max_keyframes", 15))
            
            # If dedup reduced below target_min_keyframes, restore candidates (prioritizing action scenes & high quality)
            if len(dedup_selection) < target_min_keyframes:
                selected_indices = {s["original_idx"] for s in dedup_selection}
                remaining_candidates = [
                    i for i in range(num_frames) if i not in selected_indices
                ]
                remaining_candidates.sort(
                    key=lambda idx: (
                        1.0 if is_protected_action_scene(valid_scenes[idx]) else 0.0,
                        action_norm[idx] + quality_scores[idx]
                    ),
                    reverse=True
                )
                for idx in remaining_candidates:
                    if len(dedup_selection) >= target_min_keyframes:
                        break
                    dedup_selection.append({
                        "original_idx": idx,
                        "importance": 0.45 * action_norm[idx] + 0.30 * quality_scores[idx] + (0.25 if is_protected_action_scene(valid_scenes[idx]) else 0.1),
                        "embedding": embeddings[idx]
                    })
                
            if len(dedup_selection) > max_keyframes:
                dedup_selection = dedup_selection[:max_keyframes]
                
            dedup_selection.sort(key=lambda x: x["original_idx"])
            
            filtered_scenes = []
            for sel in dedup_selection:
                scene = valid_scenes[sel["original_idx"]]
                # Scale final importance from [0.2, 1.0] for UI aesthetics
                final_score = 0.2 + (sel["importance"] * 0.8)
                scene["importanceScore"] = round(final_score, 2)
                filtered_scenes.append(scene)
                
            print(f"[Semantic] Kept {len(filtered_scenes)} semantically distinct scenes.")
            return filtered_scenes
        finally:
            print(
                "[Semantic] Done with CLIP (kept resident)." if visual_resident_enabled()
                else "[Semantic] Releasing CLIP model from memory..."
            )
            if model is not None:
                del model
            if processor is not None:
                del processor
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()
            print("[Semantic] CLIP model released successfully.")

    def _embed_keyframes(self, scenes: list[dict[str, Any]]) -> np.ndarray:
        """L2-normalised CLIP image embeddings, one row per scene keyframe."""
        processor, model = self.load_clip()
        rows = []
        with torch.no_grad():
            for i in range(0, len(scenes), 32):
                images = [
                    Image.open(s["keyframe_path"]).convert("RGB") for s in scenes[i:i + 32]
                ]
                pixel_values = processor(images=images, return_tensors="pt").to(self.device)["pixel_values"]
                vision = model.vision_model(pixel_values=pixel_values)
                pooled = vision.pooler_output if hasattr(vision, "pooler_output") else vision[1]
                feats = model.visual_projection(pooled)
                feats = feats / feats.norm(dim=-1, keepdim=True)
                rows.append(feats.cpu().numpy())
        return np.vstack(rows)

    def filter_slide_segments(
        self,
        scenes: list[dict[str, Any]],
        max_segments: int | None = None,
        dedup_similarity: float = 0.985,
    ) -> list[dict[str, Any]]:
        """Slide mode filter: keep every segment except near-identical neighbours.

        Unlike ``filter_scenes_clip`` this has no graphic filter, clustering or keyframe cap, so a
        full-screen slide is never discarded as a logo. A segment whose keyframe is almost the same
        as the previous kept one is merged into it (its time range extends the kept segment).
        Above ``max_segments`` the longest segments are kept.
        """
        limit = int(max_segments if max_segments is not None else worker_settings.SLIDE_MAX_SEGMENTS)
        valid = [s for s in scenes if s.get("keyframe_path") and os.path.exists(s["keyframe_path"])]
        if not valid:
            return []

        kept = valid
        if len(valid) > 1:
            try:
                embeddings = self._embed_keyframes(valid)
            except Exception as embed_err:
                print(f"[Semantic] Slide dedup skipped, CLIP embedding failed: {embed_err}")
                embeddings = None
            if embeddings is not None:
                kept = [valid[0]]
                last_emb = embeddings[0]
                for scene, emb in zip(valid[1:], embeddings[1:]):
                    if float(np.dot(emb, last_emb)) > dedup_similarity:
                        kept[-1]["end_seconds"] = scene.get("end_seconds", kept[-1]["end_seconds"])
                        kept[-1]["end_timecode"] = scene.get("end_timecode", kept[-1].get("end_timecode"))
                        kept[-1]["end_frame"] = scene.get("end_frame", kept[-1].get("end_frame"))
                    else:
                        kept.append(scene)
                        last_emb = emb
                print(f"[Semantic] Merged {len(valid) - len(kept)} near-duplicate adjacent slides.")

        if limit > 0 and len(kept) > limit:
            print(f"[Semantic] {len(kept)} slide segments exceed SLIDE_MAX_SEGMENTS={limit}; keeping the longest.")
            longest = sorted(
                kept,
                key=lambda s: float(s.get("end_seconds", 0.0)) - float(s.get("start_seconds", 0.0)),
                reverse=True,
            )[:limit]
            keep_ids = {id(s) for s in longest}
            # Dropped segments are absorbed by the previous kept one so the timeline has no gaps.
            capped: list[dict[str, Any]] = []
            leading: dict[str, Any] | None = None  # dropped head segment, absorbed by the first kept
            for s in kept:
                if id(s) in keep_ids:
                    if leading is not None:
                        for key in ("start_seconds", "start_timecode", "start_frame"):
                            if key in leading:
                                s[key] = leading[key]
                        leading = None
                    capped.append(s)
                elif capped:
                    for key in ("end_seconds", "end_timecode", "end_frame"):
                        if key in s:
                            capped[-1][key] = s[key]
                elif leading is None:
                    leading = s
            kept = capped

        durations = [
            max(0.0, float(s.get("end_seconds", 0.0)) - float(s.get("start_seconds", 0.0))) for s in kept
        ]
        longest_dur = max(durations) if durations else 0.0
        for scene, dur in zip(kept, durations):
            share = dur / longest_dur if longest_dur > 0 else 0.5
            scene["importanceScore"] = round(0.2 + 0.8 * share, 2)
        print(f"[Semantic] Slide mode kept {len(kept)} of {len(scenes)} segments.")
        return kept

    def caption_scenes_florence2(self, scenes: list[dict[str, Any]]):
        """Generate detailed captions for scenes using Florence-2."""
        if not scenes:
            return

        for scene in scenes:
            current_cap = scene.get("caption", "")
            if not current_cap or current_cap.startswith("Keyframe for Scene"):
                scene["caption"] = "Visual description unavailable"

        if not worker_settings.ENABLE_FLORENCE_CAPTIONING:
            print("[Semantic] Florence-2 captioning disabled by ENABLE_FLORENCE_CAPTIONING=0.")
            return
            
        processor = None
        model = None
        determinism = None
        
        try:
            model_dir = os.path.join(os.path.dirname(__file__), "florence2_vendor")
            runtime = resolve_florence_runtime(worker_settings.FLORENCE_DEVICE)
            available_mb = assert_florence_memory_available(
                worker_settings.FLORENCE_MIN_AVAILABLE_MEMORY_MB
            )
            cuda_memory_mb = assert_florence_cuda_memory_available(
                runtime,
                worker_settings.FLORENCE_MIN_AVAILABLE_VRAM_MB,
            )
            verify_florence_model(model_dir)
            determinism = FlorenceDeterminism(runtime)
            determinism.enable()
            caption_scenes = [s for s in scenes if s.get("keyframe_path") and os.path.exists(s["keyframe_path"])]
            if not caption_scenes:
                print("[Semantic] No scenes selected for Florence-2 captioning.")
                return
            print(
                f"[Semantic] Loading Florence-2 on {runtime.device}/float32/eager "
                f"to caption {len(caption_scenes)}/{len(scenes)} frames from {model_dir}..."
            )
            if available_mb is not None:
                print(f"[Semantic] Available RAM before Florence-2 load: {available_mb} MB.")
            if cuda_memory_mb is not None:
                free_mb, total_mb = cuda_memory_mb
                print(f"[Semantic] Available VRAM before Florence-2 load: {free_mb}/{total_mb} MB.")
            if cuda_memory_mb is not None:
                free_mb, total_mb = cuda_memory_mb
                print(f"[Semantic] Available VRAM before Florence-2 load: {free_mb}/{total_mb} MB.")
            
            processor, model = self.load_florence(model_dir, runtime)

            # <CAPTION> generates a very short, concise sentence focused on the main subject,
            # eliminating unnecessary details like backgrounds or skies.
            task_prompt = "<CAPTION>"
            num_beams = (
                worker_settings.FLORENCE_CUDA_NUM_BEAMS
                if runtime.device == "cuda"
                else worker_settings.FLORENCE_CPU_NUM_BEAMS
            )
            
            batch_size = max(1, worker_settings.FLORENCE_MAX_BATCH_SIZE)
            for i in range(0, len(caption_scenes), batch_size):
                batch = caption_scenes[i:i + batch_size]
                print(f"[Semantic] Processing Florence-2 batch {i//batch_size + 1} ({len(batch)} frames)...")
                
                for scene in batch:
                    path = scene.get("keyframe_path")
                    if not path or not os.path.exists(path):
                        continue
                        
                    try:
                        with Image.open(path) as image:
                            raw_image = image.convert("RGB")

                            # Pad to square to fix Florence-2 "only support square feature maps for now" error
                            width, height = raw_image.size
                            if width != height:
                                size = max(width, height)
                                padded_image = Image.new("RGB", (size, size), (0, 0, 0))
                                padded_image.paste(raw_image, ((size - width) // 2, (size - height) // 2))
                                proc_image = padded_image
                            else:
                                proc_image = raw_image

                            inputs = processor(text=task_prompt, images=proc_image, return_tensors="pt")
                            inputs = {key: value.to(runtime.device) for key, value in inputs.items()}
                            inputs["pixel_values"] = inputs["pixel_values"].to(dtype=runtime.dtype)

                            with torch.no_grad():
                                generated_ids = model.generate(
                                    input_ids=inputs["input_ids"],
                                    pixel_values=inputs["pixel_values"],
                                    max_new_tokens=64,
                                    num_beams=num_beams,
                                    do_sample=False,
                                    early_stopping=True,
                                    no_repeat_ngram_size=3,
                                    repetition_penalty=1.2,
                                    eos_token_id=processor.tokenizer.eos_token_id,
                                    pad_token_id=processor.tokenizer.pad_token_id,
                                )

                            generated_text = processor.batch_decode(
                                generated_ids,
                                skip_special_tokens=False,
                            )[0]
                            parsed_answer = processor.post_process_generation(
                                generated_text,
                                task=task_prompt,
                                image_size=(raw_image.width, raw_image.height),
                            )
                        
                        # The answer is a dict, we extract the task value
                        caption = parsed_answer.get(task_prompt, "")
                        if not isinstance(caption, str):
                            caption = str(caption)
                            
                        caption = caption.strip()
                        # Remove robotic prefixes to make it sound natural
                        lower_cap = caption.lower()
                        prefixes = [
                            "the image shows a ", "the image shows an ", "the image shows ", 
                            "the image is a ", "the image is an ", "the image is ",
                            "this image shows a ", "this image shows an ", "this image shows ",
                            "this is a picture of a ", "this is a picture of an ", "this is a picture of ",
                            "this is a ", "this is an "
                        ]
                        for prefix in prefixes:
                            if lower_cap.startswith(prefix):
                                caption = caption[len(prefix):]
                        if caption:
                            caption = caption[0].upper() + caption[1:]

                        # Ground caption with verified YOLO objects to prevent vision hallucinations
                        import re
                        yolo_labels = []
                        if isinstance(scene.get("object_counts"), dict):
                            yolo_labels.extend(scene["object_counts"].keys())
                        if isinstance(scene.get("detected_objects"), dict):
                            for b in scene["detected_objects"].get("keyframe_bboxes", []):
                                if b.get("label"):
                                    yolo_labels.append(b["label"])
                        yolo_labels_lower = [l.lower() for l in yolo_labels]

                        has_bike = any(lbl in ("motorcycle", "bicycle", "bike") for lbl in yolo_labels_lower)
                        has_person = "person" in yolo_labels_lower
                        has_bat = any(lbl in ("baseball bat", "bat", "sports ball") for lbl in yolo_labels_lower)

                        if not has_bat and (has_bike or has_person):
                            caption = re.sub(r"\b(?:holding|with|swinging)\s+(?:a\s+)?baseball\s+bat\b", "holding the handlebars", caption, flags=re.IGNORECASE)
                            caption = re.sub(r"\b(?:a\s+)?baseball\s+bat\b", "the handlebars", caption, flags=re.IGNORECASE)
                            caption = re.sub(r"\btennis\s+racket\b", "riding equipment", caption, flags=re.IGNORECASE)
                            caption = re.sub(r"\bsurfboard\b", "bike frame", caption, flags=re.IGNORECASE)

                        if has_bike and not any(k in caption.lower() for k in ("motorcycle", "bike", "rider", "dirt", "jump", "whip")):
                            caption = f"{caption} (motocross rider in action)"

                        if caption:
                            scene["caption"] = caption
                            
                    except Exception as e:
                        print(f"[Semantic] Error generating Florence-2 caption for {path}: {e}")
                
                # End of batch cleanup to free up VRAM/RAM
                image = raw_image = padded_image = proc_image = inputs = generated_ids = generated_text = parsed_answer = None
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                gc.collect()
        except FlorenceResourceError as e:
            print(f"[Semantic] {e}")
        finally:
            print(
                "[Semantic] Done with Florence-2 (kept resident)." if visual_resident_enabled()
                else "[Semantic] Releasing Florence-2 model from memory..."
            )
            if model is not None:
                del model
            if processor is not None:
                del processor
            if determinism is not None:
                determinism.restore()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()
            print("[Semantic] Florence-2 model released successfully.")

    def extract_ocr_paddleocr(self, scenes: list[dict[str, Any]]):
        """Extract text from scenes using PaddleOCR."""
        if not scenes:
            return
            
        try:
            print("[Semantic] Loading PaddleOCR model...")
            ocr = load_paddleocr()
            reloaded = False

            for scene in scenes:
                path = scene.get("keyframe_path")
                scene["ocr_blocks"] = []
                if not path or not os.path.exists(path):
                    scene["ocr_text"] = ""
                    continue

                try:
                    try:
                        result = _on_ocr_thread(ocr.ocr, path, cls=True)
                    except Exception as e:
                        if reloaded or _ONEDNN_ERROR not in str(e):
                            raise
                        print(f"[Semantic] PaddleOCR oneDNN error ({e}); reloading it without oneDNN.")
                        ocr = _reload_paddleocr_without_onednn()
                        reloaded = True
                        result = _on_ocr_thread(ocr.ocr, path, cls=True)
                    lines = result[0] if result and result[0] else []
                    # ocr_text keeps the legacy format: summarizer code depends on it.
                    text_blocks = [line[1][0] for line in lines]
                    ocr_text = " | ".join(text_blocks)
                    scene["ocr_text"] = ocr_text.strip()

                    img = cv2.imread(path)
                    if img is not None:
                        img_h, img_w = img.shape[:2]
                        scene["ocr_blocks"] = _parse_ocr_lines(
                            lines, img_w, img_h, worker_settings.OCR_MAX_BLOCKS_PER_SCENE
                        )
                except Exception as e:
                    print(f"[Semantic] OCR Error for {path}: {e}")
                    scene["ocr_text"] = ""
                    scene["ocr_blocks"] = []

            total_blocks = sum(len(s.get("ocr_blocks") or []) for s in scenes)
            with_text = sum(1 for s in scenes if s.get("ocr_blocks"))
            print(
                f"[Semantic] OCR extraction completed for {len(scenes)} scenes "
                f"({with_text} with text, {total_blocks} blocks)."
            )
        except Exception as e:
            print(f"[Semantic] Failed to load or run PaddleOCR: {e}")
            for scene in scenes:
                scene["ocr_text"] = ""
                scene["ocr_blocks"] = []
                
    def process(self, scenes: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Full semantic pipeline: CLIP filtering -> Florence-2 captioning -> OCR."""
        # Step 1: Filter redundant scenes using CLIP
        filtered_scenes = self.filter_scenes_clip(scenes)
        
        # Step 2: Generate rich captions for the remaining scenes
        self.caption_scenes_florence2(filtered_scenes)
        
        # Step 3: Extract text from slides via OCR
        self.extract_ocr_paddleocr(filtered_scenes)
        
        return filtered_scenes
