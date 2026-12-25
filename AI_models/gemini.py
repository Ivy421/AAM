"""Gemini rough inspection and hit-frame segmentation prompt generation."""

import json
import os


def load_instruction(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))["system_instruction"]


def create_two_stage_screener(args):
    import cv2
    from google import genai
    from google.genai import types
    from pydantic import BaseModel, Field

    class RoughHit(BaseModel):
        frame_id: int
        object_name: str
        description: str
        confidence: int = Field(ge=1, le=10)

    class SegmentationPrompts(BaseModel):
        short_prompt: str
        long_prompt: str
        point_prompt: list[int] = Field(min_length=2, max_length=2)

    rough_config = types.GenerateContentConfig(
        system_instruction=load_instruction(args.prompt), response_mime_type="application/json",
        response_schema=list[RoughHit],
    )
    refine_config = types.GenerateContentConfig(
        system_instruction=load_instruction(args.refine_prompt), response_mime_type="application/json",
        response_schema=SegmentationPrompts,
    )
    client = genai.Client(
        api_key=os.getenv("GEMINI_API_KEY") or os.environ["GOOGLE_API_KEY"],
        http_options=types.HttpOptions(timeout=int(args.timeout * 1000)),
    )

    def image_part(sample):
        ok, encoded = cv2.imencode(".jpg", sample.color, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if not ok:
            raise RuntimeError(f"JPEG encoding failed for {sample.stem}")
        return types.Part.from_bytes(data=encoded.tobytes(), mime_type="image/jpeg")

    def request(parts, config):
        response = client.models.generate_content(
            model=args.model, contents=[types.Content(role="user", parts=parts)], config=config,
        )
        return json.loads(response.text or "")

    def screen(samples):
        parts = []
        for sample in samples:
            parts.extend([
                types.Part.from_text(text=f"frame_id: {sample.frame_id}"),
                image_part(sample),
            ])
        data = request(parts, rough_config)
        if not isinstance(data, list):
            raise ValueError("Gemini rough screening must return a JSON array.")
        if not data:
            return None
        return RoughHit.model_validate(data[0], strict=True).model_dump()

    def refine(sample, hit):
        height, width = sample.color.shape[:2]
        data = request([
            types.Part.from_text(text=(
                f"frame_id: {sample.frame_id}. Original image size is width={width}, "
                f"height={height}. Object: {hit['object_name']}. "
                f"Suspected defect: {hit['description']}. "
                f"Pixel bounds are 0 <= x < {width}, 0 <= y < {height}."
            )),
            image_part(sample),
        ], refine_config)
        result = SegmentationPrompts.model_validate(data, strict=True).model_dump()
        validate_prompts(result, width, height)
        return {"image_width": width, "image_height": height, **result}

    return client, screen, refine


def validate_prompts(prompts, width, height):
    for key, words in (("short_prompt", 3), ("long_prompt", 6)):
        if len(prompts[key].split()) != words:
            raise ValueError(f"{key} must have exactly {words} words.")
    x, y = prompts["point_prompt"]
    if type(x) is not int or type(y) is not int or not (0 <= x < width and 0 <= y < height):
        raise ValueError(f"Point {[x, y]} is outside the {width}x{height} source image.")
