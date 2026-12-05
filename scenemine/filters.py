"""Two-stage verification of mined candidates.

Stage 1 (CLIP): cosine similarity between each candidate frame and the scenario description.
  Cheap, runs over everything, and drops obvious mismatches. Needs the `vision` extra.
Stage 2 (VLM): Qwen2.5-VL served by vLLM (OpenAI-compatible API) answers a yes/no question
  about each frame against the spec. Needs the `vlm` extra and a running vLLM server.

Precision is measured against a hand-labeled file (see evaluate.py), never estimated.
"""
from __future__ import annotations

import base64
import json
import os
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Verdict:
    scene_token: str
    clip_score: float | None
    vlm_match: bool | None
    vlm_reason: str | None


def clip_scores(image_paths: list[str], description: str, model: str = "ViT-B-32",
                pretrained: str = "laion2b_s34b_b79k") -> list[float]:
    """Max-over-frames cosine similarity per candidate. Imports lazily: heavy deps."""
    import open_clip
    import torch
    from PIL import Image

    net, _, preprocess = open_clip.create_model_and_transforms(model, pretrained=pretrained)
    tok = open_clip.get_tokenizer(model)
    net.eval()
    with torch.no_grad():
        text = net.encode_text(tok([description]))
        text = text / text.norm(dim=-1, keepdim=True)
        out = []
        for p in image_paths:
            img = preprocess(Image.open(p).convert("RGB")).unsqueeze(0)
            feat = net.encode_image(img)
            feat = feat / feat.norm(dim=-1, keepdim=True)
            out.append(float((feat @ text.T).item()))
    return out


VLM_PROMPT = (
    "You are checking a driving scene against a scenario specification.\n"
    "Specification: {description}\n"
    "Answer with a JSON object only: {{\"match\": true|false, \"reason\": \"<one sentence>\"}}."
)


def vlm_verify(image_path: str, description: str, *, base_url: str | None = None,
               model: str | None = None) -> tuple[bool, str]:
    """Ask the served VLM whether one frame matches the spec. Returns (match, reason)."""
    from openai import OpenAI

    client = OpenAI(
        base_url=base_url or os.environ.get("VLLM_BASE_URL", "http://localhost:8000/v1"),
        api_key=os.environ.get("VLLM_API_KEY", "EMPTY"),
    )
    b64 = base64.b64encode(Path(image_path).read_bytes()).decode()
    resp = client.chat.completions.create(
        model=model or os.environ.get("VLM_MODEL", "Qwen/Qwen2.5-VL-7B-Instruct"),
        temperature=0,
        messages=[{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                {"type": "text", "text": VLM_PROMPT.format(description=description)},
            ],
        }],
    )
    return parse_vlm_json(resp.choices[0].message.content or "")


def parse_vlm_json(text: str) -> tuple[bool, str]:
    """Tolerant parser: models sometimes wrap JSON in prose or code fences."""
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        return False, f"unparseable: {text[:120]}"
    try:
        obj = json.loads(text[start:end + 1])
        return bool(obj.get("match")), str(obj.get("reason", ""))
    except json.JSONDecodeError:
        return False, f"unparseable: {text[:120]}"


def two_stage(candidates: list[dict], description: str, clip_threshold: float,
              frame_of: dict[str, str]) -> list[Verdict]:
    """candidates: [{scene_token, ...}], frame_of: scene_token -> representative image path."""
    paths = [frame_of[c["scene_token"]] for c in candidates]
    scores = clip_scores(paths, description)
    results: list[Verdict] = []
    for c, path, s in zip(candidates, paths, scores):
        if s < clip_threshold:
            results.append(Verdict(c["scene_token"], s, None, None))
            continue
        match, reason = vlm_verify(path, description)
        results.append(Verdict(c["scene_token"], s, match, reason))
    return results
