import asyncio
import gc
import os
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(os.environ.get("PODCAST_LTX_ROOT", "/workspace/podcast_ltx_service"))
MODEL_ROOT = Path(os.environ.get("PODCAST_LTX_MODEL_ROOT", "/workspace/models"))
OUTPUT_ROOT = ROOT / "outputs"
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

DISTILLED_CHECKPOINT = Path(
    os.environ.get(
        "LTX_DISTILLED_CHECKPOINT",
        str(MODEL_ROOT / "ltx-2.3" / "ltx-2.3-22b-distilled-1.1.safetensors"),
    )
)
SPATIAL_UPSCALER = Path(
    os.environ.get(
        "LTX_SPATIAL_UPSCALER",
        str(MODEL_ROOT / "ltx-2.3" / "ltx-2.3-spatial-upscaler-x2-1.1.safetensors"),
    )
)
GEMMA_ROOT = Path(os.environ.get("GEMMA_ROOT", str(MODEL_ROOT / "gemma-3-12b-it-qat-q4_0-unquantized")))
GEMMA_REQUIRED_FILES = ("config.json", "tokenizer.model", "preprocessor_config.json")
PipelineMode = Literal["distilled"]
JobStatus = Literal["queued", "running", "completed", "failed"]

DEFAULT_VISUAL_DIRECTION = (
    "Show documentary-style supporting footage, symbolic visuals, locations, objects, charts without readable text, "
    "and atmospheric B-roll that follows the meaning of the hosts' conversation. Keep two podcast hosts visible in "
    "a clean picture-in-picture frame in the lower corner for most of the video, both seated at microphones, reacting "
    "naturally and taking turns speaking. Occasionally transition to a full modern studio wide shot with both hosts at "
    "a desk, soft key lighting, cameras, acoustic panels, and subtle motion. Use smooth editorial cuts, gentle push-ins, "
    "natural gestures, realistic lip movement, consistent host identities, professional broadcast composition, and no "
    "on-screen captions or readable text."
)


class GenerateRequest(BaseModel):
    script: str = Field(..., min_length=10)
    title: str = Field(default="Podcast video")
    theme: str = Field(default="")
    visual_direction: str = Field(default=DEFAULT_VISUAL_DIRECTION, min_length=10)
    seed: int = Field(default=10)
    width: int = Field(default=768, ge=256)
    height: int = Field(default=512, ge=256)
    num_frames: int = Field(default=121, ge=9)
    frame_rate: float = Field(default=24.0, gt=0)
    enhance_prompt: bool = Field(default=False)
    mode: PipelineMode = Field(default="distilled")


class SuggestDirectionRequest(BaseModel):
    script: str = Field(..., min_length=10)
    title: str = Field(default="Podcast video")
    theme: str = Field(default="")
    visual_direction: str = Field(default=DEFAULT_VISUAL_DIRECTION)


@dataclass
class Job:
    id: str
    request: GenerateRequest
    status: JobStatus = "queued"
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    output_file: str | None = None
    error: str | None = None
    prompt: str | None = None


app = FastAPI(title="Podcast LTX-2.3 Studio", version="1.0.0")
app.mount("/outputs", StaticFiles(directory=str(OUTPUT_ROOT)), name="outputs")
jobs: dict[str, Job] = {}
queue: asyncio.Queue[str] = asyncio.Queue()
pipeline = None
pipeline_lock = asyncio.Lock()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def clear_cuda_memory(*, unload_pipeline: bool) -> dict[str, object]:
    global pipeline
    if unload_pipeline:
        pipeline = None
    gc.collect()
    info: dict[str, object] = {"cuda_available": torch.cuda.is_available(), "pipeline_unloaded": unload_pipeline}
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        free, total = torch.cuda.mem_get_info()
        info["cuda_free_bytes"] = int(free)
        info["cuda_total_bytes"] = int(total)
    return info


def normalize_dimensions(width: int, height: int, num_frames: int) -> tuple[int, int, int]:
    width = max(256, (width // 32) * 32)
    height = max(256, (height // 32) * 32)
    frames = max(9, num_frames)
    remainder = (frames - 1) % 8
    if remainder:
        frames += 8 - remainder
    return width, height, frames


def gemma_model_shards() -> list[Path]:
    return sorted(GEMMA_ROOT.glob("model*.safetensors"))


def assert_assets() -> None:
    missing = [path for path in (DISTILLED_CHECKPOINT, SPATIAL_UPSCALER, GEMMA_ROOT) if not path.exists()]
    missing.extend(GEMMA_ROOT / name for name in GEMMA_REQUIRED_FILES if not (GEMMA_ROOT / name).exists())
    if not gemma_model_shards():
        missing.append(GEMMA_ROOT / "model*.safetensors")
    if missing:
        joined = "\n".join(str(path) for path in missing)
        raise RuntimeError(f"Missing required model assets:\n{joined}\nRun /workspace/podcast_ltx_service/download_assets.py first.")


def build_prompt(request: GenerateRequest) -> str:
    script = " ".join(request.script.split())
    theme = request.theme.strip() or "the central topic and emotional arc of the conversation"
    direction = " ".join(request.visual_direction.split()) or DEFAULT_VISUAL_DIRECTION
    return (
        f"A polished cinematic podcast video titled {request.title!r}. The main video supports the theme: {theme}. "
        f"{direction} Conversation script to portray: {script}"
    )[:4000]


def suggest_visual_direction(request: SuggestDirectionRequest) -> str:
    from ltx_pipelines.utils.helpers import generate_enhanced_prompt

    theme = (request.theme.strip() or "the central topic and emotional arc of the conversation")[:200]
    script = " ".join(request.script.split())[:1200]
    base_direction = (" ".join(request.visual_direction.split()) or DEFAULT_VISUAL_DIRECTION)[:700]
    seed_prompt = (
        "Rewrite the VISUAL DIRECTION only. Return one paragraph with concrete cinematic instructions. "
        "No labels, no bullets, no explanation. "
        f"Title: {request.title[:120]}. Theme: {theme}. "
        f"Current direction: {base_direction} "
        f"Script excerpt: {script}"
    )

    pipe = get_pipeline()
    with pipe.prompt_encoder._text_encoder_ctx() as text_encoder:  # noqa: SLF001
        suggested = generate_enhanced_prompt(text_encoder, seed_prompt, seed=42)
    return suggested[:1800]


def get_pipeline():
    global pipeline
    from ltx_pipelines.distilled import DistilledPipeline
    from ltx_pipelines.utils.types import OffloadMode
    from ltx_core.quantization import QuantizationPolicy

    assert_assets()
    if pipeline is None:
        offload_raw = os.environ.get("LTX_OFFLOAD_MODE", "disk").strip().upper()
        quant_raw = os.environ.get("LTX_QUANTIZATION", "fp8_cast").strip().lower()
        try:
            offload_mode = OffloadMode[offload_raw]
        except KeyError as exc:
            valid_modes = ", ".join(mode.name.lower() for mode in OffloadMode)
            raise RuntimeError(f"Invalid LTX_OFFLOAD_MODE={offload_raw!r}. Valid values: {valid_modes}") from exc
        if quant_raw in {"", "none"}:
            quantization = None
        elif quant_raw == "fp8_cast":
            quantization = QuantizationPolicy.fp8_cast()
        else:
            raise RuntimeError("Invalid LTX_QUANTIZATION. Valid values: none, fp8_cast")
        pipeline = DistilledPipeline(
            distilled_checkpoint_path=str(DISTILLED_CHECKPOINT),
            gemma_root=str(GEMMA_ROOT),
            spatial_upsampler_path=str(SPATIAL_UPSCALER),
            loras=[],
            quantization=quantization,
            offload_mode=offload_mode,
        )
    return pipeline


def run_generation(job: Job) -> None:
    from ltx_core.model.video_vae import TilingConfig, get_video_chunks_number
    from ltx_pipelines.utils.media_io import encode_video
    import av
    import numpy as np

    width, height, frames = normalize_dimensions(job.request.width, job.request.height, job.request.num_frames)
    prompt = build_prompt(job.request)
    output_path = OUTPUT_ROOT / f"{job.id}.mp4"
    if os.environ.get("PODCAST_LTX_TEST_VIDEO", "0").strip() == "1":
        container = av.open(str(output_path), mode="w")
        stream = container.add_stream("libx264", rate=int(max(1, round(job.request.frame_rate))))
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"
        for idx in range(frames):
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            frame[:, :, 0] = (idx * 7) % 255
            frame[:, :, 1] = (idx * 3) % 255
            frame[:, :, 2] = 40
            video_frame = av.VideoFrame.from_ndarray(frame, format="rgb24")
            for packet in stream.encode(video_frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
        container.close()
        job.output_file = output_path.name
        job.prompt = "Synthetic test clip generated (PODCAST_LTX_TEST_VIDEO=1)."
        return
    pipe = get_pipeline()
    tiling_config = TilingConfig.default()
    video_chunks_number = get_video_chunks_number(frames, tiling_config)
    with torch.no_grad():
        video, audio = pipe(
            prompt=prompt,
            seed=job.request.seed,
            height=height,
            width=width,
            num_frames=frames,
            frame_rate=job.request.frame_rate,
            images=[],
            tiling_config=tiling_config,
            enhance_prompt=job.request.enhance_prompt,
        )
    encode_video(video=video, fps=job.request.frame_rate, audio=audio, output_path=str(output_path), video_chunks_number=video_chunks_number)
    job.output_file = output_path.name
    job.prompt = prompt


async def worker() -> None:
    while True:
        job_id = await queue.get()
        job = jobs[job_id]
        job.status = "running"
        job.updated_at = utc_now()
        try:
            async with pipeline_lock:
                await asyncio.to_thread(run_generation, job)
            job.status = "completed"
        except Exception as exc:
            job.status = "failed"
            job.error = str(exc)
        finally:
            reset_each_job = os.environ.get("PODCAST_LTX_RESET_EACH_JOB", "0").strip() == "1"
            if job.status == "failed" or reset_each_job:
                clear_cuda_memory(unload_pipeline=True)
            job.updated_at = utc_now()
            queue.task_done()


@app.on_event("startup")
async def startup() -> None:
    asyncio.create_task(worker())


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return HTML


@app.get("/health")
def health() -> dict[str, object]:
    return {
        "ok": True,
        "assets": {
            "distilled_checkpoint": DISTILLED_CHECKPOINT.exists(),
            "spatial_upscaler": SPATIAL_UPSCALER.exists(),
            "gemma_root": GEMMA_ROOT.exists(),
            "gemma_required_files": {name: (GEMMA_ROOT / name).exists() for name in GEMMA_REQUIRED_FILES},
            "gemma_model_shards": len(gemma_model_shards()),
            "gemma_path": str(GEMMA_ROOT),
        },
    }


@app.post("/generate")
async def generate(request: GenerateRequest) -> dict[str, str]:
    job_id = uuid.uuid4().hex
    jobs[job_id] = Job(id=job_id, request=request)
    await queue.put(job_id)
    return {"job_id": job_id, "status_url": f"/jobs/{job_id}"}


@app.post("/suggest-direction")
async def suggest_direction(request: SuggestDirectionRequest) -> dict[str, str]:
    async with pipeline_lock:
        visual_direction = await asyncio.to_thread(suggest_visual_direction, request)
    return {"visual_direction": visual_direction}


@app.post("/reset")
async def reset() -> dict[str, object]:
    async with pipeline_lock:
        result = await asyncio.to_thread(clear_cuda_memory, unload_pipeline=True)
    return {"ok": True, **result}


@app.get("/jobs/{job_id}")
def get_job(job_id: str) -> dict[str, object]:
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return {
        "id": job.id,
        "status": job.status,
        "created_at": job.created_at,
        "updated_at": job.updated_at,
        "output_url": f"/outputs/{job.output_file}" if job.output_file else None,
        "error": job.error,
        "prompt": job.prompt,
    }


@app.get("/download/{job_id}")
def download(job_id: str) -> FileResponse:
    job = jobs.get(job_id)
    if job is None or not job.output_file:
        raise HTTPException(status_code=404, detail="Output not found")
    return FileResponse(OUTPUT_ROOT / job.output_file, media_type="video/mp4", filename=job.output_file)


HTML = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Podcast LTX-2.3 Studio</title>
  <style>
    body { margin: 0; font-family: Inter, system-ui, sans-serif; background: #09090b; color: #f4f4f5; }
    main { max-width: 1100px; margin: 0 auto; padding: 40px 20px; }
    h1 { font-size: clamp(32px, 5vw, 64px); margin: 0; letter-spacing: -0.05em; }
    p { color: #a1a1aa; line-height: 1.6; }
    form, .panel { background: linear-gradient(180deg, #18181b, #111113); border: 1px solid #27272a; border-radius: 24px; padding: 24px; box-shadow: 0 20px 80px #0008; }
    label { display: block; font-weight: 700; margin: 18px 0 8px; }
    textarea, input { width: 100%; box-sizing: border-box; border: 1px solid #3f3f46; border-radius: 14px; padding: 14px; background: #09090b; color: #fafafa; font: inherit; }
    textarea { min-height: 260px; resize: vertical; }
    .grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; }
    button { margin-top: 22px; border: 0; border-radius: 14px; padding: 14px 18px; background: #8b5cf6; color: white; font-weight: 800; cursor: pointer; }
    button:disabled { opacity: .5; cursor: not-allowed; }
    video { width: 100%; margin-top: 18px; border-radius: 18px; background: #000; }
    code { white-space: pre-wrap; color: #c4b5fd; }
    @media (max-width: 800px) { .grid { grid-template-columns: 1fr 1fr; } }
  </style>
</head>
<body>
  <main>
    <h1>Podcast LTX-2.3 Studio</h1>
    <p>Paste a two-host podcast script. The local LTX-2.3 model generates a supporting video with host picture-in-picture and studio transitions.</p>
    <form id="form">
      <label>Title</label><input id="title" value="AI Podcast Episode" />
      <label>Main theme</label><input id="theme" placeholder="Example: how AI agents are changing software teams" />
      <label>Visual direction</label><textarea id="direction">Show documentary-style supporting footage, symbolic visuals, locations, objects, charts without readable text, and atmospheric B-roll that follows the meaning of the hosts' conversation. Keep two podcast hosts visible in a clean picture-in-picture frame in the lower corner for most of the video, both seated at microphones, reacting naturally and taking turns speaking. Occasionally transition to a full modern studio wide shot with both hosts at a desk, soft key lighting, cameras, acoustic panels, and subtle motion. Use smooth editorial cuts, gentle push-ins, natural gestures, realistic lip movement, consistent host identities, professional broadcast composition, and no on-screen captions or readable text.</textarea>
      <button id="suggestDirection" type="button" style="margin-top:10px;background:#3f3f46">Auto from script (Gemma)</button>
      <label style="margin-top:14px"><input id="enhancePrompt" type="checkbox" /> Enhance full prompt with Gemma</label>
      <label>Conversation script</label><textarea id="script" placeholder="Host A: ...&#10;Host B: ..."></textarea>
      <div class="grid">
        <div><label>Width</label><input id="width" type="number" value="768" /></div>
        <div><label>Height</label><input id="height" type="number" value="512" /></div>
        <div><label>Frames</label><input id="frames" type="number" value="121" /></div>
        <div><label>Seed</label><input id="seed" type="number" value="10" /></div>
      </div>
      <button id="submit" type="submit">Generate video</button>
      <button id="reset" type="button" style="margin-left:10px;background:#27272a">Reset memory</button>
    </form>
    <section class="panel" style="margin-top:24px">
      <h2>Status</h2><p id="status">Idle</p><video id="video" controls hidden></video><p><code id="prompt"></code></p>
    </section>
  </main>
<script>
const form = document.getElementById('form');
const titleInput = document.getElementById('title');
const themeInput = document.getElementById('theme');
const directionInput = document.getElementById('direction');
const suggestDirectionBtn = document.getElementById('suggestDirection');
const enhancePromptInput = document.getElementById('enhancePrompt');
const scriptInput = document.getElementById('script');
const widthInput = document.getElementById('width');
const heightInput = document.getElementById('height');
const framesInput = document.getElementById('frames');
const seedInput = document.getElementById('seed');
const statusEl = document.getElementById('status');
const promptEl = document.getElementById('prompt');
const video = document.getElementById('video');
const submit = document.getElementById('submit');
const reset = document.getElementById('reset');

async function readApiResponse(res) {
  const contentType = res.headers.get('content-type') || '';
  if (contentType.includes('application/json')) {
    try {
      return { data: await res.json(), rawText: '' };
    } catch {
      return { data: null, rawText: '' };
    }
  }
  return { data: null, rawText: await res.text() };
}

function trimErrorText(text) {
  return (text || '').replace(/\s+/g, ' ').trim().slice(0, 280);
}

async function poll(jobId) {
  const res = await fetch(`jobs/${jobId}`);
  const { data: job, rawText } = await readApiResponse(res);
  if (!res.ok || !job) {
    statusEl.textContent = `Status check failed: ${trimErrorText(rawText) || res.status}`;
    submit.disabled = false;
    return;
  }
  statusEl.textContent = `Job ${job.id}: ${job.status}${job.error ? ' - ' + job.error : ''}`;
  if (job.prompt) promptEl.textContent = job.prompt;
  if (job.status === 'completed') {
    const outputPath = (job.output_url || '').replace(/^\//, '');
    video.src = outputPath ? new URL(outputPath, window.location.href).toString() : '';
    video.hidden = false;
    submit.disabled = false;
    return;
  }
  if (job.status === 'failed') { submit.disabled = false; return; }
  setTimeout(() => poll(jobId), 5000);
}
form.addEventListener('submit', async (event) => {
  event.preventDefault(); submit.disabled = true; video.hidden = true; promptEl.textContent = ''; statusEl.textContent = 'Submitting job...';
  const body = { title: titleInput.value, theme: themeInput.value, visual_direction: directionInput.value, script: scriptInput.value, width: Number(widthInput.value), height: Number(heightInput.value), num_frames: Number(framesInput.value), seed: Number(seedInput.value), enhance_prompt: enhancePromptInput.checked };
  const res = await fetch('generate', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  const { data, rawText } = await readApiResponse(res);
  if (!res.ok || !data?.job_id) {
    statusEl.textContent = `Generate failed: ${JSON.stringify(data?.detail || data) || trimErrorText(rawText) || res.status}`;
    submit.disabled = false;
    return;
  }
  poll(data.job_id);
});

suggestDirectionBtn.addEventListener('click', async () => {
  suggestDirectionBtn.disabled = true;
  statusEl.textContent = 'Generating script-aware visual direction with Gemma...';
  try {
    const body = { title: titleInput.value, theme: themeInput.value, visual_direction: directionInput.value, script: scriptInput.value };
    const res = await fetch('suggest-direction', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
    const { data, rawText } = await readApiResponse(res);
    if (!res.ok || !data.visual_direction) {
      statusEl.textContent = `Direction generation failed: ${JSON.stringify(data?.detail || data) || trimErrorText(rawText) || res.status}`;
      return;
    }
    directionInput.value = data.visual_direction;
    statusEl.textContent = 'Visual direction updated from script.';
  } catch (error) {
    statusEl.textContent = `Direction generation failed: ${error}`;
  } finally {
    suggestDirectionBtn.disabled = false;
  }
});

reset.addEventListener('click', async () => {
  reset.disabled = true;
  statusEl.textContent = 'Resetting model and CUDA memory...';
  try {
    const res = await fetch('reset', { method: 'POST' });
    const { data, rawText } = await readApiResponse(res);
    if (!res.ok || !data.ok) {
      statusEl.textContent = `Reset failed: ${JSON.stringify(data?.detail || data) || trimErrorText(rawText) || res.status}`;
      return;
    }
    statusEl.textContent = 'Memory reset complete. You can generate again.';
    promptEl.textContent = '';
    video.hidden = true;
  } catch (error) {
    statusEl.textContent = `Reset failed: ${error}`;
  } finally {
    reset.disabled = false;
  }
});
</script>
</body>
</html>
"""


if __name__ == "__main__":
    uvicorn.run("server:app", host="0.0.0.0", port=8998, reload=False)
